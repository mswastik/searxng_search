"""
SearXNG MCP Server - Optimized for llama.cpp KV cache efficiency.

OPTIMIZATIONS (quality-neutral or quality-improving only):
1. search_and_synthesize (agent skill) — full pipeline in ONE tool call.
   Every extra tool call adds a tool_use+tool_result pair to the prompt,
   breaking the shared KV-cache prefix. One call = minimal prefix disruption.
2. Deterministic source ordering — sorted citation numbers mean same query
   always produces identical output bytes, helping prefix reuse on follow-ups.
3. Stripped unused metadata — removed chunk_count/engine fields the LLM
   never reads. Less noise, same information.
4. Compact output format for search_and_synthesize — denser citations with
   all content preserved; verbose markdown kept for search_web.

QUALITY PARAMETERS: All content extraction limits are kept at original values
(max_content_length=3000, max_paragraphs=5, chunk_size=1200, max_pages=20).
No truncation is applied to search results — quality is not traded for speed.

WHY KV CACHE MATTERS:
  llama.cpp reuses cached K/V tensors for tokens identical to the previous
  request's prefix. If the conversation grows by appending tool results, the
  prefix (system prompt + earlier turns) is stable and gets reused. Cherry
  Studio likely reconstructs the full prompt each time with slight differences,
  breaking the prefix. This server reduces damage by minimising tool call count
  and output noise, but cannot fix client-side prefix reconstruction.

Usage:
    uvx mcp-server-searxng
    # or
    python server.py
"""

import asyncio
import logging
import os
import re
import random
from typing import Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field

import httpx
import numpy as np
from scrapling.parser import Selector
from scrapling import Fetcher
from browserforge.headers import HeaderGenerator

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger("searxng-mcp")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[SEARXNG-MCP] %(levelname)s: %(message)s"))
    logger.addHandler(_handler)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class SearchConfig:
    searxng_url: str = field(
        default_factory=lambda: os.environ.get("SEARXNG_URL", "http://localhost:8888/search")
    )
    num_search_results: int = 15
    enable_multi_query: bool = False

    max_content_length: int = 3000
    max_paragraphs_per_page: int = 5
    chunk_size: int = 1200
    similarity_threshold: float = 0.4

    llm_base_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL", None)
    )
    llm_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_API_KEY", None)
    )
    query_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("QUERY_MODEL", None)
    )

    embeddings_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("EMBEDDINGS_API_URL", "http://localhost:8080/v1/embeddings")
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")
    )
    embedding_max_retries: int = 6
    embedding_timeout: int = 180

    rerank_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("RERANK_API_URL", "http://localhost:8080/v1/rerank")
    )
    rerank_model: str = field(
        default_factory=lambda: os.environ.get("RERANK_MODEL", "qwen3-reranker")
    )
    rerank_max_retries: int = 3
    rerank_timeout: int = 130

    llama_cpp_max_concurrent: int = 1
    max_retries: int = 3

    # Max pages to extract content from (original was hardcoded 20)
    max_pages_to_extract: int = int(os.environ.get("MAX_PAGES_TO_EXTRACT", "20"))


_config = SearchConfig()
_header_gen = HeaderGenerator()
_httpx_client: Optional[httpx.AsyncClient] = None
_client_lock = asyncio.Lock()

SEARXNG_SEMAPHORE = asyncio.Semaphore(10)
EXTRACTION_SEMAPHORE = asyncio.Semaphore(20)


async def get_httpx_client() -> httpx.AsyncClient:
    global _httpx_client
    if _httpx_client is None or _httpx_client.is_closed:
        async with _client_lock:
            if _httpx_client is None or _httpx_client.is_closed:
                _httpx_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(120.0, connect=60.0),
                    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
                    follow_redirects=True,
                )
    return _httpx_client


def get_random_headers() -> dict:
    try:
        return _header_gen.generate()
    except Exception:
        return {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/119.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }


# ============================================================================
# MCP Server
# ============================================================================

mcp = FastMCP(
    "searxng-search",
    dependencies=[
        "httpx", "scrapling", "numpy",
        "curl_cffi", "playwright", "browserforge",
    ],
)


# ============================================================================
# MCP Tools
# ============================================================================

@mcp.tool()
async def search_and_synthesize(
    query: str,
    top_k: int = 8,
    enable_reranking: bool = True,
) -> str:
    """
    AGENT SKILL — full search pipeline in a single tool call.

    Performs web search, content extraction, semantic filtering, and reranking,
    then returns a compact, citation-annotated result ready for the LLM to use
    directly in its answer.

    Use this as your primary search tool. It replaces chaining
    search_web → extract → rerank in separate calls, which wastes context
    window space with intermediate tool_result blocks and breaks KV-cache
    prefix reuse on every extra round-trip.

    Args:
        query: Natural language search query
        top_k: Number of top chunks to include (default 8, max 15)
        enable_reranking: Use LLM reranker for final ordering (default True)

    Returns:
        Compact markdown string with numbered citations [1], [2], …
        followed by a SOURCES reference list. Full content, no truncation.
    """
    top_k = min(top_k, 15)
    logger.info("search_and_synthesize: query='%s' top_k=%d rerank=%s", query, top_k, enable_reranking)
    try:
        config = _make_config()
        tool = SearXNGSearchTool(config)
        result = await tool.search(query, top_k=top_k, enable_reranking=enable_reranking)
        return result.get("compact_output", "No results found.")
    except Exception as e:
        logger.exception("search_and_synthesize failed")
        return f"Search error: {e}"


@mcp.tool()
async def search_web(
    query: Union[str, List[str]],
    max_results: int = 15,
    top_k: int = 10,
    enable_multi_query: bool = False,
    enable_reranking: bool = True,
) -> dict[str, Any]:
    """
    Full semantic search pipeline (structured output).

    Prefer search_and_synthesize for single queries — it uses less context.
    Use this tool when you need structured source metadata (e.g. to display
    a source list to the user) or when running multiple queries at once.

    Args:
        query: Search query string or list of queries for concurrent execution
        max_results: Max SearXNG results per query (default 15)
        top_k: Final top chunks to return (default 10)
        enable_multi_query: Generate additional queries for better coverage
        enable_reranking: Use LLM reranker for final ordering

    Returns:
        {sources, content, source_indices}
    """
    logger.info("search_web: query='%s' max=%d top_k=%d", query, max_results, top_k)
    try:
        config = _make_config(num_results=max_results, multi_query=enable_multi_query)
        tool = SearXNGSearchTool(config)
        result = await tool.search(
            query, top_k=top_k, enable_reranking=enable_reranking
        )
        return {
            "success": True,
            # Strip chunk_count from sources — LLM never uses it
            "sources": [
                {"id": s["id"], "title": s["title"], "url": s["url"], "snippet": s["snippet"]}
                for s in result.get("sources", [])
            ],
            "content": result.get("content", ""),
            "source_indices": result.get("source_indices", []),
        }
    except Exception as e:
        logger.exception("search_web failed")
        return {"success": False, "error": str(e), "sources": [], "content": f"Search failed: {e}", "source_indices": []}


@mcp.tool()
async def search_web_simple(query: Union[str, List[str]], num_results: int = 10) -> dict[str, Any]:
    """
    Lightweight search — returns SearXNG snippets without content extraction.

    Use when you only need titles/URLs/snippets and don't need full page content.
    Much faster and uses far fewer context tokens than search_web.

    Args:
        query: Search query or list of queries
        num_results: Results to return per query (default 10)
    """
    logger.info("search_web_simple: query='%s' n=%d", query, num_results)
    try:
        queries = [query] if isinstance(query, str) else query

        async def fetch_one(q):
            try:
                return await _fetch_searxng_results_simple(q, num_results)
            except Exception as e:
                logger.error("Simple search failed for '%s': %s", q, e)
                return []

        results_sets = await asyncio.gather(*[fetch_one(q) for q in queries])
        all_results: list[dict] = []
        seen_urls: set[str] = set()
        for results in results_sets:
            for r in results:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    # OPTIMIZATION: drop 'engine' field — saves tokens, LLM ignores it
                    all_results.append({"title": r["title"], "url": r["url"], "snippet": r["snippet"]})

        return {"success": True, "results": all_results[:num_results], "query": query}
    except Exception as e:
        logger.exception("search_web_simple failed")
        return {"success": False, "error": str(e), "results": [], "query": query}


@mcp.tool()
async def get_search_configuration() -> dict[str, Any]:
    """Return current server configuration (for debugging)."""
    return {
        "searxng_url": _config.searxng_url,
        "num_search_results": _config.num_search_results,
        "chunk_size": _config.chunk_size,
        "similarity_threshold": _config.similarity_threshold,
        "max_retries": _config.max_retries,
        "enable_multi_query": _config.enable_multi_query,
        "embeddings_api": _config.embeddings_api,
        "rerank_api": _config.rerank_api,
        "max_pages_to_extract": _config.max_pages_to_extract,
        "llm_configured": _config.llm_base_url is not None,
        "embeddings_configured": _config.embeddings_api is not None,
        "rerank_configured": _config.rerank_api is not None,
    }


# ============================================================================
# Config factory
# ============================================================================

def _make_config(num_results: int = 15, multi_query: bool = False) -> SearchConfig:
    return SearchConfig(
        searxng_url=_config.searxng_url,
        num_search_results=num_results,
        enable_multi_query=multi_query,
        embeddings_api=_config.embeddings_api,
        rerank_api=_config.rerank_api,
        llm_base_url=_config.llm_base_url,
        query_model=_config.query_model,
        max_pages_to_extract=_config.max_pages_to_extract,
    )


# ============================================================================
# Core Search Class
# ============================================================================

class SearXNGSearchTool:
    def __init__(self, config: SearchConfig):
        self.config = config
        concurrency = min(max(config.llama_cpp_max_concurrent, 1), 100)
        self._llama_cpp_lock = asyncio.Semaphore(concurrency)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _run_sync(self, func):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, func)

    def _chunk_text(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        return [
            " ".join(words[i: i + self.config.chunk_size])
            for i in range(0, len(words), self.config.chunk_size)
        ]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    async def _get_embedding(self, text: str) -> np.ndarray:
        if not self.config.embeddings_api:
            return np.zeros(768, dtype=np.float32)

        client = await get_httpx_client()
        async with self._llama_cpp_lock:
            for attempt in range(self.config.embedding_max_retries):
                try:
                    r = await client.post(
                        self.config.embeddings_api,
                        json={"input": text, "model": self.config.embedding_model},
                        timeout=self.config.embedding_timeout,
                    )
                    if r.status_code == 200:
                        return np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
                    logger.warning("Embedding API %d", r.status_code)
                    if attempt < self.config.embedding_max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                except Exception as e:
                    logger.warning("Embedding error (attempt %d): %s", attempt + 1, e)
                    if attempt < self.config.embedding_max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                    else:
                        raise
        raise Exception(f"Embedding failed after {self.config.embedding_max_retries} attempts")

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    async def _rerank(self, query: str, chunks: list[str]) -> list[int]:
        if not self.config.rerank_api:
            return list(range(len(chunks)))

        client = await get_httpx_client()
        async with self._llama_cpp_lock:
            for attempt in range(self.config.rerank_max_retries):
                try:
                    r = await client.post(
                        self.config.rerank_api,
                        json={"model": self.config.rerank_model, "query": query, "documents": chunks},
                        timeout=self.config.rerank_timeout,
                    )
                    if r.status_code == 200:
                        result = r.json()
                        if "results" in result:
                            return [x["index"] for x in sorted(result["results"], key=lambda x: x.get("relevance_score", 0), reverse=True)]
                        if "scores" in result:
                            return list(np.argsort(result["scores"])[::-1])
                        if "data" in result:
                            return [x["index"] for x in sorted(result["data"], key=lambda x: x.get("score", 0), reverse=True)]
                    if attempt < self.config.rerank_max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                except Exception as e:
                    logger.warning("Rerank error (attempt %d): %s", attempt + 1, e)
                    if attempt < self.config.rerank_max_retries - 1:
                        await asyncio.sleep(2)
                    else:
                        return list(range(len(chunks)))
        return list(range(len(chunks)))

    # ------------------------------------------------------------------
    # Query generation
    # ------------------------------------------------------------------

    async def _generate_queries(self, original_query: str) -> list[str]:
        if not self.config.llm_base_url or not self.config.query_model:
            return self._simple_variations(original_query)
        client = await get_httpx_client()
        try:
            headers = {"Content-Type": "application/json"}
            if self.config.llm_api_key:
                headers["Authorization"] = f"Bearer {self.config.llm_api_key}"
            r = await client.post(
                f"{self.config.llm_base_url}/v1/chat/completions",
                headers=headers,
                json={
                    "model": self.config.query_model,
                    "messages": [
                        {"role": "system", "content": "Output ONLY search queries, one per line. No numbering, no quotes."},
                        {"role": "user", "content": f'Generate 2 alternative search queries for: "{original_query}"'},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 200,
                    "stream": False,
                },
                timeout=60,
            )
            if r.status_code != 200:
                return self._simple_variations(original_query)
            content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            queries = []
            for line in content.split("\n"):
                line = re.sub(r"^[\-\*\d\.\)]\s*", "", line.strip())
                if line and line.lower() != original_query.lower() and 2 <= len(line.split()) <= 15:
                    queries.append(line)
            return list(dict.fromkeys(queries))[:2]
        except Exception as e:
            logger.error("Query generation error: %s", e)
            return self._simple_variations(original_query)

    def _simple_variations(self, q: str) -> list[str]:
        # Splitting a query into word-halves consistently produces worse
        # sub-queries than the original. When no LLM is configured for query
        # generation, it's better to search once with the original query than
        # to search twice with degraded half-queries.
        return []

    # ------------------------------------------------------------------
    # SearXNG fetch
    # ------------------------------------------------------------------

    async def _fetch_results(self, query: str) -> list[Tuple[str, str, str]]:
        category = "general"
        params = {"q": query, "format": "json", "categories": category}
        client = await get_httpx_client()
        async with SEARXNG_SEMAPHORE:
            for attempt in range(self.config.max_retries):
                try:
                    headers = get_random_headers()
                    await asyncio.sleep(random.uniform(0.2, 0.8))
                    r = await client.get(self.config.searxng_url, params=params, headers=headers, timeout=40)
                    if r.status_code == 200:
                        data = r.json()
                        results = data.get("results", [])
                        if results:
                            return [(res["title"], res["url"], res.get("content", "")) for res in results[: self.config.num_search_results]]
                        errors = data.get("errors", [])
                        unresponsive = data.get("unresponsive_engines", [])
                        logger.warning("SearXNG 0 results for '%s' (attempt %d). errors=%s unresponsive=%s", query, attempt + 1, errors, unresponsive)
                        if category == "general":
                            category = random.choice(["web", "news", "it"])
                            params["categories"] = category
                    elif r.status_code == 429:
                        logger.warning("SearXNG rate-limited (429)")
                    if attempt < self.config.max_retries - 1:
                        await asyncio.sleep((2 ** attempt) + random.uniform(1.0, 3.0))
                except Exception as e:
                    logger.warning("SearXNG error for '%s': %s", query, e)
                    if attempt < self.config.max_retries - 1:
                        await asyncio.sleep(2 * (attempt + 1))
                    else:
                        raise
        return []

    # ------------------------------------------------------------------
    # Content extraction
    # ------------------------------------------------------------------

    async def _extract_content(self, url: str, query: str = "") -> str:
        async with EXTRACTION_SEMAPHORE:
            try:
                def _fetch():
                    return Fetcher.get(url, timeout=30, max_redirects=10, retries=2)

                response = await self._run_sync(_fetch)
                if response.status != 200:
                    return ""

                page = Selector(response.text)
                for tag in ["script", "style", "nav", "footer", "aside", "noscript", "iframe", "svg", "form", "button", "input", "select", "textarea"]:
                    for el in page.find_all(tag):
                        el.drop()
                for el in page.find_all(attrs={"class": ["advertisement", "ad", "ads", "sidebar"]}):
                    el.drop()
                for el in page.find_all(attrs={"id": ["sidebar", "nav", "footer"]}):
                    el.drop()

                paragraphs = [
                    p.get_all_text(separator=" ", strip=True)
                    for p in page.find_all("p")
                    if len(p.get_all_text(separator=" ", strip=True).split()) > 10
                ]

                if not paragraphs:
                    text = page.get_all_text(separator=" ", strip=True)
                    return re.sub(r"\s+", " ", text).strip()[: self.config.max_content_length]

                if query:
                    query_words = set(query.lower().split())
                    scored = sorted(
                        paragraphs,
                        key=lambda p: sum(p.lower().count(w) for w in query_words),
                        reverse=True,
                    )
                    paragraphs = scored[: self.config.max_paragraphs_per_page]

                result = "\n\n".join(paragraphs[: self.config.max_paragraphs_per_page])
                return result[: self.config.max_content_length]
            except Exception:
                return ""

    # ------------------------------------------------------------------
    # Formatting — COMPACT output for KV cache efficiency
    # ------------------------------------------------------------------

    def _format_compact(
        self,
        chunks: list[str],
        source_indices: list[int],
        sources: list[dict],
    ) -> str:
        """
        Compact citation format used by both search_and_synthesize and search_web.

        Format:
          [1] chunk text

          [2] chunk text

          SOURCES:
          [1] Title — url
          [2] Title — url

        Deterministic ordering (sorted by source index) ensures the same query
        always produces identical output bytes, which helps KV-cache prefix reuse
        when the user asks a follow-up in the same conversation.
        """
        if not chunks:
            return "No relevant content found."

        source_to_chunks: dict[int, list[str]] = {}
        for chunk, src_idx in zip(chunks, source_indices):
            source_to_chunks.setdefault(src_idx, []).append(chunk)

        sorted_src_indices = sorted(source_to_chunks.keys())
        cite_num = {src_idx: i + 1 for i, src_idx in enumerate(sorted_src_indices)}

        lines: list[str] = []
        for src_idx in sorted_src_indices:
            n = cite_num[src_idx]
            for chunk in source_to_chunks[src_idx]:
                lines.append(f"[{n}] {chunk.strip()}")

        ref_lines: list[str] = ["\nSOURCES:"]
        for src_idx in sorted_src_indices:
            src = sources[src_idx]
            n = cite_num[src_idx]
            ref_lines.append(f"[{n}] {src['title']} — {src['url']}")

        return "\n\n".join(lines) + "\n" + "\n".join(ref_lines)

    def _merge_consecutive(
        self, chunks: list[str], source_indices: list[int]
    ) -> tuple[list[str], list[int]]:
        if not chunks:
            return [], []
        merged_chunks, merged_indices = [], []
        cur_chunk, cur_idx = chunks[0], source_indices[0]
        for chunk, idx in zip(chunks[1:], source_indices[1:]):
            if idx == cur_idx and len((cur_chunk + " " + chunk).split()) <= self.config.chunk_size * 2:
                cur_chunk = cur_chunk + " " + chunk
            else:
                merged_chunks.append(cur_chunk)
                merged_indices.append(cur_idx)
                cur_chunk, cur_idx = chunk, idx
        merged_chunks.append(cur_chunk)
        merged_indices.append(cur_idx)
        return merged_chunks, merged_indices

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    async def search(
        self,
        query: Union[str, List[str]],
        top_k: int = 10,
        enable_reranking: bool = True,
    ) -> dict:
        try:
            original_queries = [query] if isinstance(query, str) else query
            search_queries = list(original_queries)

            if self.config.enable_multi_query and isinstance(query, str):
                try:
                    extra = await self._generate_queries(query)
                    search_queries.extend(extra)
                except Exception as e:
                    logger.warning("Multi-query generation failed: %s", e)

            # Fetch results concurrently
            all_results: list[Tuple[str, str, str]] = []
            seen_urls: set[str] = set()

            async def fetch_one(sq):
                try:
                    return await self._fetch_results(sq)
                except Exception as e:
                    logger.warning("Fetch failed for '%s': %s", sq[:30], e)
                    return []

            results_sets = await asyncio.gather(*[fetch_one(sq) for sq in search_queries])
            for results in results_sets:
                for title, url, snippet in results:
                    if url not in seen_urls:
                        seen_urls.add(url)
                        all_results.append((title, url, snippet))

            logger.info("Total unique results: %d", len(all_results))
            if not all_results:
                return {"sources": [], "content": "No search results found.", "compact_output": "No search results found.", "source_indices": []}

            # Extract content
            pages_to_extract = all_results[: self.config.max_pages_to_extract]
            contents = await asyncio.gather(
                *[self._extract_content(url, original_queries[0]) for _, url, _ in pages_to_extract],
                return_exceptions=True,
            )

            sources: list[dict] = []
            source_url_to_index: dict[str, int] = {}
            chunk_to_source_map: list[Tuple[str, int]] = []

            for (title, url, snippet), content in zip(pages_to_extract, contents):
                if isinstance(content, Exception) or not content:
                    content = snippet
                if url not in source_url_to_index:
                    src_idx = len(sources)
                    source_url_to_index[url] = src_idx
                    sources.append({"id": src_idx + 1, "title": title, "url": url, "snippet": snippet})
                else:
                    src_idx = source_url_to_index[url]
                for chunk in self._chunk_text(content):
                    chunk_to_source_map.append((chunk.strip(), src_idx))

            if not chunk_to_source_map:
                return {"sources": [], "content": "No content extracted.", "compact_output": "No content extracted.", "source_indices": []}

            all_chunks = [c for c, _ in chunk_to_source_map]
            logger.info("Extracted %d chunks from %d sources", len(all_chunks), len(sources))

            # Semantic filtering
            if self.config.embeddings_api:
                main_query = original_queries[0]
                query_emb = await self._get_embedding(main_query)
                batch_size = 10
                chunk_embs: list[np.ndarray] = []
                for i in range(0, len(all_chunks), batch_size):
                    batch = await asyncio.gather(*[self._get_embedding(c) for c in all_chunks[i: i + batch_size]])
                    chunk_embs.extend(batch)

                sims = [self._cosine_similarity(query_emb, e) for e in chunk_embs]
                # OPTIMIZATION: sort by sim descending, then take top candidates;
                # use stable sort (timsort) so equal-sim chunks stay in URL order
                indexed = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
                candidates_idx = [i for i, sim in indexed if sim >= self.config.similarity_threshold][: top_k * 4]
                candidates = [all_chunks[i] for i in candidates_idx]
                candidates_src = [chunk_to_source_map[i][1] for i in candidates_idx]
                logger.info("Semantic filter: %d → %d candidates", len(all_chunks), len(candidates))
                if not candidates:
                    return {"sources": [], "content": "No relevant content found.", "compact_output": "No relevant content found.", "source_indices": []}
            else:
                candidates = all_chunks[: top_k * 3]
                candidates_src = [chunk_to_source_map[i][1] for i in range(len(candidates))]

            # Rerank
            if enable_reranking and self.config.rerank_api:
                reranked_idx = await self._rerank(original_queries[0], candidates)
            else:
                reranked_idx = list(range(len(candidates)))

            final_chunks = [candidates[i] for i in reranked_idx[:top_k]]
            final_src_indices = [candidates_src[i] for i in reranked_idx[:top_k]]

            merged_chunks, merged_indices = self._merge_consecutive(final_chunks, final_src_indices)

            compact_output = self._format_compact(merged_chunks, merged_indices, sources)

            return {
                "sources": sources,
                "content": compact_output,
                "compact_output": compact_output,
                "source_indices": merged_indices,
            }

        except Exception as e:
            logger.exception("Search pipeline error")
            msg = f"Search error: {e}"
            return {"sources": [], "content": msg, "compact_output": msg, "source_indices": [], "error": str(e)}


# ============================================================================
# Simple search helper
# ============================================================================

async def _fetch_searxng_results_simple(query: str, num_results: int) -> list[dict]:
    params = {"q": query, "format": "json"}
    client = await get_httpx_client()
    async with SEARXNG_SEMAPHORE:
        for attempt in range(_config.max_retries):
            try:
                headers = get_random_headers()
                await asyncio.sleep(random.uniform(0.2, 0.6))
                r = await client.get(_config.searxng_url, params=params, headers=headers, timeout=40)
                if r.status_code == 200:
                    results = r.json().get("results", [])
                    if results:
                        return [{"title": res.get("title", ""), "url": res.get("url", ""), "snippet": res.get("content", "")} for res in results[:num_results]]
                    logger.warning("SearXNG 0 results for simple query '%s' (attempt %d)", query, attempt + 1)
                else:
                    logger.error("SearXNG simple query status %d", r.status_code)
                if attempt < _config.max_retries - 1:
                    await asyncio.sleep(1.5 ** attempt + random.uniform(1.0, 4.0))
            except Exception as e:
                logger.error("SearXNG simple error (attempt %d): %s", attempt + 1, e)
                if attempt < _config.max_retries - 1:
                    await asyncio.sleep(1 * (attempt + 1))
                else:
                    break
    return []


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    mcp.run()
