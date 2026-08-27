"""
Multi-Source Search MCP Server
================================
Replaces SearXNG with direct API calls to three reliable sources that work
reliably for personal use without CAPTCHAs, suspensions, or proxies:

  1. DuckDuckGo  — free, no API key, uses duckduckgo-search library
  2. Brave       — free tier 2,000 req/month, needs BRAVE_API_KEY env var
                   get key at: https://brave.com/search/api/
  3. Tavily      — free tier 1,000 req/month, needs TAVILY_API_KEY env var
                   get key at: https://app.tavily.com/

All configured sources run concurrently for every query. Results are
deduplicated by URL then passed through the same semantic embedding +
reranking pipeline as before. The server works with just DuckDuckGo alone
if no API keys are set — add keys for more coverage and better quality.

Environment variables:
  BRAVE_API_KEY         Brave Search API key (optional but recommended)
  TAVILY_API_KEY        Tavily API key (optional but recommended)
  EMBEDDINGS_API_URL    local embedding server (default: http://localhost:8080/v1/embeddings)
  RERANK_API_URL        local reranker server  (default: http://localhost:8080/v1/rerank)
  EMBEDDING_MODEL       embedding model name   (default: qwen3-embedding)
  RERANK_MODEL          reranker model name    (default: qwen3-reranker)
  LLM_BASE_URL          base URL for optional query-expansion LLM
  LLM_API_KEY           API key for query-expansion LLM
  QUERY_MODEL           model name for query expansion
  MAX_PAGES_TO_EXTRACT  max pages to fetch full content from (default: 20)

Install:
  pip install duckduckgo-search httpx scrapling trafilatura numpy browserforge mcp

Run:
  python server.py
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import random
from typing import Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field

import httpx
from ddgs import DDGS
from scrapling.parser import Selector
from scrapling import Fetcher
from browserforge.headers import HeaderGenerator
import trafilatura

from mcp.server.fastmcp import FastMCP

# numpy is optional — only needed for embedding/reranking (disabled by default)
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

logger = logging.getLogger("search-mcp")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[SEARCH-MCP] %(levelname)s: %(message)s"))
    logger.addHandler(_h)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class SearchConfig:
    # Source API keys
    brave_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("BRAVE_API_KEY")
    )
    tavily_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("TAVILY_API_KEY")
    )

    # Result limits
    num_results_per_source: int = 10
    max_pages_to_extract: int = int(os.environ.get("MAX_PAGES_TO_EXTRACT", "20"))

    # Content extraction
    max_content_length: int = 10000
    max_paragraphs_per_page: int = 10

    # Chunking
    chunk_size: int = 1200  # words per chunk

    # Semantic filtering & reranking (enabled by default for quality)
    similarity_threshold: float = 0.4
    enable_embeddings: bool = False
    enable_reranking: bool = False

    # Embedding
    embeddings_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("EMBEDDINGS_API_URL", "http://localhost:8081/v1/embeddings")
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")
    )
    embedding_max_retries: int = 6
    embedding_timeout: int = 180

    # Reranking
    rerank_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("RERANK_API_URL", "http://localhost:8081/v1/rerank")
    )
    rerank_model: str = field(
        default_factory=lambda: os.environ.get("RERANK_MODEL", "qwen3-reranker")
    )
    rerank_max_retries: int = 3
    rerank_timeout: int = 130

    # Query expansion LLM (all optional)
    llm_base_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL")
    )
    llm_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_API_KEY")
    )
    query_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("QUERY_MODEL")
    )

    # Serialize llama.cpp embedding/rerank calls (set to 1 for single-GPU)
    llama_cpp_max_concurrent: int = 1
    max_retries: int = 3


_config = SearchConfig()
_header_gen = HeaderGenerator()
_httpx_client: Optional[httpx.AsyncClient] = None
_client_lock = asyncio.Lock()

# Limit concurrent page extractions to avoid overwhelming target sites
EXTRACTION_SEMAPHORE = asyncio.Semaphore(10)


async def get_httpx_client() -> httpx.AsyncClient:
    global _httpx_client
    if _httpx_client is None or _httpx_client.is_closed:
        async with _client_lock:
            if _httpx_client is None or _httpx_client.is_closed:
                _httpx_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(60.0, connect=15.0),
                    limits=httpx.Limits(max_connections=50, max_keepalive_connections=10),
                    follow_redirects=True,
                )
    return _httpx_client


def _random_headers() -> dict:
    try:
        return _header_gen.generate()
    except Exception:
        return {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }


# ============================================================================
# MCP Server
# ============================================================================

mcp = FastMCP(
    "web-search",
    dependencies=["duckduckgo-search", "httpx", "scrapling", "numpy", "browserforge"],
)


# ============================================================================
# MCP Tools
# ============================================================================

@mcp.tool()
async def search_and_synthesize(
    query: str,
    top_k: int = 15,
    enable_embeddings: bool | None = None,
    enable_reranking: bool | None = None,
) -> str:
    """
    PRIMARY TOOL — search, extract, and return page content with numbered citations.

    Queries DuckDuckGo, Brave, and Tavily concurrently (whichever are
    configured), deduplicates results, extracts full page content, and returns
    compact numbered citations ready to use directly in your answer.

    Args:
        query: Natural language search query
        top_k: Number of top chunks to return (default 15, max 15)
        enable_embeddings: Override config — set True to use semantic embedding filter
        enable_reranking: Override config — set True to use LLM reranker

    Returns:
        Numbered chunks [1]..[N] followed by a SOURCES list.
    """
    top_k = min(top_k, 15)
    emb = enable_embeddings if enable_embeddings is not None else _config.enable_embeddings
    rerank = enable_reranking if enable_reranking is not None else _config.enable_reranking
    logger.info("search_and_synthesize: '%s' top_k=%d emb=%s rerank=%s", query, top_k, emb, rerank)
    try:
        tool = SearchTool(_make_config())
        result = await tool.search(query, top_k=top_k, enable_embeddings=emb, enable_reranking=rerank)
        return result.get("compact_output", "No results found.")
    except Exception as e:
        logger.exception("search_and_synthesize failed")
        return f"Search error: {e}"





@mcp.tool()
async def search_web_simple(query: Union[str, List[str]], num_results: int = 10) -> dict[str, Any]:
    """
    Lightweight search — titles, URLs, and snippets only. No content extraction.

    Use for quick fact checks or when you just need URLs. Much faster than
    search_and_synthesize since it skips page fetching and embedding.

    Args:
        query: Search query or list of queries (run concurrently)
        num_results: Total results to return (default 10)
    """
    logger.info("search_web_simple: '%s'", query)
    try:
        queries = [query] if isinstance(query, str) else query
        tool = SearchTool(_make_config())

        results_sets = await asyncio.gather(
            *[tool.fetch_all_sources(q) for q in queries],
            return_exceptions=True,
        )

        all_results: list[dict] = []
        seen_urls: set[str] = set()
        for res in results_sets:
            if isinstance(res, Exception):
                continue
            for title, url, snippet in res:
                if url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append({"title": title, "url": url, "snippet": snippet})

        return {"success": True, "results": all_results[:num_results], "query": query}
    except Exception as e:
        logger.exception("search_web_simple failed")
        return {"success": False, "error": str(e), "results": [], "query": query}


@mcp.tool()
async def fetch_url(
    url: str,
    output_format: str = "text",
    max_length: int = 50000,
) -> dict[str, Any]:
    """
    Fetch and clean a single URL — removes navbars, ads, sidebars, footers, etc.

    Uses the same extraction pipeline as search: scrapling (stealth) → httpx fallback
    → trafilatura for main-content extraction. Returns clean article/page text.

    Args:
        url: The URL to fetch
        output_format: "text" for plain text, "markdown" for markdown output
        max_length: Maximum content length in characters (default 50000)

    Returns:
        dict with keys: success, url, title, content, content_length
    """
    logger.info("fetch_url: %s format=%s max_length=%d", url, output_format, max_length)
    try:
        # Validate URL
        if not url.startswith(("http://", "https://")):
            return {"success": False, "error": "URL must start with http:// or https://", "url": url}

        # Fetch HTML with same fallback chain as search
        html_content = None
        fetch_errors = []

        # Attempt 1: scrapling Fetcher (stealth headers, bypasses basic bot detection)
        try:
            def _fetch_scrapling():
                return Fetcher.get(url, timeout=30, max_redirects=10, retries=2)

            response = await SearchTool(_make_config())._run_sync(_fetch_scrapling)
            if response.status == 200:
                html_content = response.body.decode('utf-8', errors='replace')
        except Exception as e:
            fetch_errors.append(f"scrapling: {e}")

        # Attempt 2: httpx fallback
        if html_content is None:
            try:
                client = await get_httpx_client()
                r = await client.get(url, headers=_random_headers(), timeout=30, follow_redirects=True)
                if r.status_code == 200:
                    html_content = r.text
            except Exception as e:
                fetch_errors.append(f"httpx: {e}")

        if not html_content:
            return {"success": False, "error": f"Failed to fetch URL: {'; '.join(fetch_errors)}", "url": url}

        # Extract main content with trafilatura
        md = output_format == "markdown"
        extracted = trafilatura.extract(
            html_content,
            url=url,
            include_tables=True,
            include_comments=False,
            favor_precision=False,
            include_links=True,
            output_format="html" if md else "txt",
        )

        if not extracted:
            return {"success": False, "error": "Could not extract content from page", "url": url}

        # Extract title from metadata or HTML
        title = ""
        try:
            metadata = trafilatura.extract(
                html_content, url=url, output_format="json", include_tables=False,
                include_comments=False, include_links=False,
            )
            if metadata:
                import json
                meta = json.loads(metadata) if isinstance(metadata, str) else metadata
                title = meta.get("title", "")
        except Exception:
            pass

        if not title:
            # Fallback: extract <title> tag from HTML
            import re as _re
            title_match = _re.search(r"<title[^>]*>(.*?)</title>", html_content, _re.IGNORECASE | _re.DOTALL)
            if title_match:
                title = title_match.group(1).strip()

        content = extracted[:max_length]

        return {
            "success": True,
            "url": url,
            "title": title,
            "content": content,
            "content_length": len(content),
        }
    except Exception as e:
        logger.exception("fetch_url failed for %s", url)
        return {"success": False, "error": str(e), "url": url}


# ============================================================================
# Config factory
# ============================================================================

def _make_config(num_results: int = 10) -> SearchConfig:
    return SearchConfig(
        brave_api_key=_config.brave_api_key,
        tavily_api_key=_config.tavily_api_key,
        num_results_per_source=num_results,
        max_pages_to_extract=_config.max_pages_to_extract,
        enable_embeddings=_config.enable_embeddings,
        enable_reranking=_config.enable_reranking,
    )


# ============================================================================
# Search Sources
# ============================================================================

async def _fetch_duckduckgo(query: str, num_results: int) -> list[Tuple[str, str, str]]:
    """
    DuckDuckGo via the duckduckgo-search library.
    Free, no key required, works reliably for personal use.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=num_results):
                url = r.get("href", "")
                if url:
                    results.append((r.get("title", ""), url, r.get("body", "")))
        logger.info("DDG: %d results for '%s'", len(results), query[:50])
        return results
    except Exception as e:
        logger.warning("DDG failed for '%s': %s", query[:50], e)
        return []


async def _fetch_brave(query: str, num_results: int, api_key: str) -> list[Tuple[str, str, str]]:
    """
    Brave Search API.
    Free tier: 2,000 queries/month. Sign up at https://brave.com/search/api/
    Independent index — not Google or Bing — so it adds genuinely different results.
    """
    try:
        client = await get_httpx_client()
        r = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": api_key,
            },
            params={"q": query, "count": num_results, "search_lang": "en"},
            timeout=15,
        )
        if r.status_code != 200:
            logger.warning("Brave returned %d for '%s'", r.status_code, query[:50])
            return []
        results = []
        for item in r.json().get("web", {}).get("results", []):
            url = item.get("url", "")
            if url:
                results.append((item.get("title", ""), url, item.get("description", "")))
        logger.info("Brave: %d results for '%s'", len(results), query[:50])
        return results
    except Exception as e:
        logger.warning("Brave failed for '%s': %s", query[:50], e)
        return []


async def _fetch_tavily(query: str, num_results: int, api_key: str) -> list[Tuple[str, str, str]]:
    """
    Tavily Search API.
    Free tier: 1,000 queries/month. Sign up at https://app.tavily.com/
    Built specifically for LLM/AI use — returns pre-filtered, clean results.
    """
    try:
        client = await get_httpx_client()
        r = await client.post(
            "https://api.tavily.com/search",
            headers={"Content-Type": "application/json"},
            json={
                "api_key": api_key,
                "query": query,
                "max_results": num_results,
                "search_depth": "basic",      # "advanced" for harder queries but costs more quota
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=20,
        )
        if r.status_code != 200:
            logger.warning("Tavily returned %d for '%s'", r.status_code, query[:50])
            return []
        results = []
        for item in r.json().get("results", []):
            url = item.get("url", "")
            if url:
                results.append((item.get("title", ""), url, item.get("content", "")))
        logger.info("Tavily: %d results for '%s'", len(results), query[:50])
        return results
    except Exception as e:
        logger.warning("Tavily failed for '%s': %s", query[:50], e)
        return []


# ============================================================================
# Core Search Class
# ============================================================================

class SearchTool:
    def __init__(self, config: SearchConfig):
        self.config = config
        concurrency = min(max(config.llama_cpp_max_concurrent, 1), 100)
        self._llama_lock = asyncio.Semaphore(concurrency)

    # ------------------------------------------------------------------
    # Multi-source fetch
    # ------------------------------------------------------------------

    async def fetch_all_sources(self, query: str) -> list[Tuple[str, str, str]]:
        """
        Fetch from all configured sources concurrently, deduplicate by URL.
        DuckDuckGo always runs. Brave and Tavily run if their key is set.
        A source failure never breaks the others — each is isolated.
        """
        tasks = [_fetch_duckduckgo(query, self.config.num_results_per_source)]
        if self.config.brave_api_key:
            tasks.append(_fetch_brave(query, self.config.num_results_per_source, self.config.brave_api_key))
        if self.config.tavily_api_key:
            tasks.append(_fetch_tavily(query, self.config.num_results_per_source, self.config.tavily_api_key))

        source_batches = await asyncio.gather(*tasks, return_exceptions=True)

        seen: set[str] = set()
        merged: list[Tuple[str, str, str]] = []
        for batch in source_batches:
            if isinstance(batch, Exception):
                logger.warning("Source raised exception: %s", batch)
                continue
            for title, url, snippet in batch:
                if url and url not in seen:
                    seen.add(url)
                    merged.append((title, url, snippet))

        logger.info("fetch_all_sources: %d unique results for '%s'", len(merged), query[:50])
        return merged

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _run_sync(self, func):
        return await asyncio.get_event_loop().run_in_executor(None, func)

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
        if np is None:  # type: ignore[truthy-function]
            raise ImportError("numpy is required for embedding/reranking. Install: pip install numpy")
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    async def _get_embedding(self, text: str) -> np.ndarray:
        if np is None:  # type: ignore[truthy-function]
            raise ImportError("numpy is required for embedding/reranking. Install: pip install numpy")
        if not self.config.embeddings_api:
            return np.zeros(768, dtype=np.float32)
        client = await get_httpx_client()
        async with self._llama_lock:
            for attempt in range(self.config.embedding_max_retries):
                try:
                    r = await client.post(
                        self.config.embeddings_api,
                        json={"input": text, "model": self.config.embedding_model},
                        timeout=self.config.embedding_timeout,
                    )
                    if r.status_code == 200:
                        return np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
                    logger.warning("Embedding API %d (attempt %d)", r.status_code, attempt + 1)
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
        async with self._llama_lock:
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
                            if np is None:  # type: ignore[truthy-function]
                                raise ImportError("numpy is required for embedding/reranking. Install: pip install numpy")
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
    # Query expansion (optional, only when LLM is configured)
    # ------------------------------------------------------------------

    async def _generate_queries(self, original_query: str) -> list[str]:
        if not self.config.llm_base_url or not self.config.query_model:
            return []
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
                        {"role": "system", "content": "Output ONLY search queries, one per line. No numbering, no quotes, no explanations."},
                        {"role": "user", "content": f'Generate 2 alternative search queries for: "{original_query}"'},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 200,
                    "stream": False,
                },
                timeout=60,
            )
            if r.status_code != 200:
                return []
            content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            queries = []
            for line in content.split("\n"):
                line = re.sub(r"^[\-\*\d\.\)]\s*", "", line.strip())
                if line and line.lower() != original_query.lower() and 2 <= len(line.split()) <= 15:
                    queries.append(line)
            return list(dict.fromkeys(queries))[:2]
        except Exception as e:
            logger.error("Query expansion error: %s", e)
            return []

    # ------------------------------------------------------------------
    # Content extraction
    # ------------------------------------------------------------------

    async def _extract_content(self, url: str, query: str = "") -> str:
        async with EXTRACTION_SEMAPHORE:
            try:
                # Fetch with fallback chain:
                # 1. scrapling Fetcher (curl_cffi with stealth headers, bypasses basic bot detection)
                # 2. httpx with random browser headers (fallback if scrapling is blocked)
                html_content = None
                fetch_errors = []

                # Attempt 1: scrapling Fetcher
                try:
                    def _fetch_scrapling():
                        return Fetcher.get(url, timeout=30, max_redirects=10, retries=2)

                    response = await self._run_sync(_fetch_scrapling)
                    if response.status == 200:
                        # scrapling .text is a TextHandler (empty); use .body for raw HTML
                        html_content = response.body.decode('utf-8', errors='replace')
                except Exception as e:
                    fetch_errors.append(f"scrapling: {e}")

                # Attempt 2: httpx fallback (if scrapling failed or returned non-200)
                if html_content is None:
                    try:
                        client = await get_httpx_client()
                        r = await client.get(url, headers=_random_headers(), timeout=30, follow_redirects=True)
                        if r.status_code == 200:
                            html_content = r.text
                    except Exception as e:
                        fetch_errors.append(f"httpx: {e}")

                if not html_content:
                    logger.debug("All fetch attempts failed for %s: %s", url, "; ".join(fetch_errors))
                    return ""

                # Use trafilatura for robust main-content extraction.
                # Handles: tables, code blocks, headings, lists, blockquotes,
                # metadata, and sophisticated boilerplate removal via a multi-stage
                # fallback chain (scoring → Readability → jusText).
                extracted = trafilatura.extract(
                    html_content,
                    url=url,
                    include_tables=True,          # Preserve tabular data
                    include_comments=False,       # Skip comments
                    favor_precision=False,        # Extract as much content as possible
                    include_links=True,           # Keep URLs in text
                    output_format="txt",          # Plain text for chunking
                )

                if not extracted or len(extracted.strip()) < 50:
                    return ""  # Too little content — fall back to snippet in caller

                # Return full extracted content, capped at max_content_length.
                # Relevance filtering is handled by embeddings/reranking at the chunk level.
                return extracted[: self.config.max_content_length]
            except Exception:
                return ""

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    def _format_compact(
        self,
        chunks: list[str],
        source_indices: list[int],
        sources: list[dict],
    ) -> str:
        """
        Compact numbered citation format. Deterministic source ordering means
        same query always produces identical output bytes, which helps
        KV-cache prefix reuse on follow-up questions.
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

        ref_lines = ["\nSOURCES:"]
        for src_idx in sorted_src_indices:
            src = sources[src_idx]
            ref_lines.append(f"[{cite_num[src_idx]}] {src['title']} — {src['url']}")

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
        top_k: int = 8,
        enable_embeddings: bool = False,
        enable_reranking: bool = False,
    ) -> dict:
        try:
            original_queries = [query] if isinstance(query, str) else query
            search_queries = list(original_queries)

            # Optional: expand single query with LLM-generated alternatives
            if isinstance(query, str):
                try:
                    extra = await self._generate_queries(query)
                    if extra:
                        search_queries.extend(extra)
                        logger.info("Query expansion: +%d queries", len(extra))
                except Exception as e:
                    logger.warning("Query expansion failed: %s", e)

            # Fetch from all sources concurrently for each query
            all_results: list[Tuple[str, str, str]] = []
            seen_urls: set[str] = set()

            results_sets = await asyncio.gather(
                *[self.fetch_all_sources(q) for q in search_queries],
                return_exceptions=True,
            )
            for res in results_sets:
                if isinstance(res, Exception):
                    logger.warning("Fetch task raised: %s", res)
                    continue
                for title, url, snippet in res:
                    if url not in seen_urls:
                        seen_urls.add(url)
                        all_results.append((title, url, snippet))

            logger.info("Total unique results: %d", len(all_results))

            if not all_results:
                msg = "No search results found from any source."
                return {"sources": [], "content": msg, "compact_output": msg, "source_indices": []}

            # Extract full page content concurrently
            pages = all_results[: self.config.max_pages_to_extract]
            contents = await asyncio.gather(
                *[self._extract_content(url, original_queries[0]) for _, url, _ in pages],
                return_exceptions=True,
            )

            sources: list[dict] = []
            source_url_to_index: dict[str, int] = {}
            chunk_to_source_map: list[Tuple[str, int]] = []

            for (title, url, snippet), content in zip(pages, contents):
                if isinstance(content, Exception) or not content:
                    content = snippet  # fall back to snippet on extraction failure
                if url not in source_url_to_index:
                    src_idx = len(sources)
                    source_url_to_index[url] = src_idx
                    sources.append({"id": src_idx + 1, "title": title, "url": url, "snippet": snippet})
                else:
                    src_idx = source_url_to_index[url]
                for chunk in self._chunk_text(content):
                    chunk_to_source_map.append((chunk.strip(), src_idx))

            if not chunk_to_source_map:
                msg = "No content could be extracted."
                return {"sources": [], "content": msg, "compact_output": msg, "source_indices": []}

            all_chunks = [c for c, _ in chunk_to_source_map]
            logger.info("Chunks: %d from %d sources", len(all_chunks), len(sources))

            # Semantic filtering via embeddings (disabled by default)
            if enable_embeddings and self.config.embeddings_api:
                main_query = original_queries[0]
                query_emb = await self._get_embedding(main_query)

                chunk_embs: list[np.ndarray] = []
                for i in range(0, len(all_chunks), 10):
                    batch_embs = await asyncio.gather(
                        *[self._get_embedding(c) for c in all_chunks[i: i + 10]]
                    )
                    chunk_embs.extend(batch_embs)

                sims = [self._cosine_similarity(query_emb, e) for e in chunk_embs]
                indexed = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
                candidates_idx = [i for i, sim in indexed if sim >= self.config.similarity_threshold][: top_k * 4]
                candidates = [all_chunks[i] for i in candidates_idx]
                candidates_src = [chunk_to_source_map[i][1] for i in candidates_idx]
                logger.info("Semantic filter: %d → %d candidates", len(all_chunks), len(candidates))

                if not candidates:
                    msg = "No content passed the relevance threshold."
                    return {"sources": [], "content": msg, "compact_output": msg, "source_indices": []}
            else:
                # No embeddings — use top chunks by position
                candidates = all_chunks[: top_k * 3]
                candidates_src = [chunk_to_source_map[i][1] for i in range(len(candidates))]
                logger.info("No embedding filter — using top %d chunks", len(candidates))

            # Rerank (disabled by default)
            if enable_reranking and self.config.rerank_api:
                reranked_idx = await self._rerank(original_queries[0], candidates)
            else:
                reranked_idx = list(range(len(candidates)))
                logger.info("No reranker — using position-based ordering")

            final_chunks = [candidates[i] for i in reranked_idx[:top_k]]
            final_src_indices = [candidates_src[i] for i in reranked_idx[:top_k]]

            merged_chunks, merged_indices = self._merge_consecutive(final_chunks, final_src_indices)
            output = self._format_compact(merged_chunks, merged_indices, sources)

            return {
                "sources": sources,
                "content": output,
                "compact_output": output,
                "source_indices": merged_indices,
            }

        except Exception as e:
            logger.exception("Search pipeline error")
            msg = f"Search error: {e}"
            return {"sources": [], "content": msg, "compact_output": msg, "source_indices": [], "error": str(e)}


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    # TRANSPORT=sse → standalone HTTP server for direct Open WebUI connections
    if os.environ.get("TRANSPORT") == "sse":
        import uvicorn
        from contextlib import asynccontextmanager
        from starlette.applications import Starlette
        from starlette.routing import Mount, Route
        from starlette.responses import Response
        from mcp.server.sse import SseServerTransport
        from mcp.server.fastmcp.server import StreamableHTTPASGIApp

        # SSE transport (standard MCP)
        sse_transport = SseServerTransport("/messages/")

        async def handle_sse(request):
            async with sse_transport.connect_sse(
                request.scope, request.receive, request._send
            ) as streams:
                await mcp._mcp_server.run(
                    streams[0], streams[1], mcp._mcp_server.create_initialization_options()
                )
            return Response()

        # Initialize streamable HTTP session manager (needed for Open WebUI)
        mcp.streamable_http_app()  # creates mcp._session_manager
        streamable_handler = StreamableHTTPASGIApp(mcp._session_manager)

        @asynccontextmanager
        async def lifespan(app):
            async with mcp._session_manager.run():
                yield

        routes = [
            # SSE — GET /sse establishes SSE stream
            Route("/sse", endpoint=handle_sse, methods=["GET"]),
            # Streamable HTTP — POST /sse (Open WebUI sends POST here)
            Route("/sse", endpoint=streamable_handler, methods=["POST"]),
            # Standard MCP message endpoint
            Mount("/messages/", app=sse_transport.handle_post_message),
            # Compat: Open WebUI also sends POST to /
            Mount("/", app=sse_transport.handle_post_message),
        ]

        app = Starlette(routes=routes, lifespan=lifespan)
        uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
    else:
        # Default: stdio transport — works with mcpo, Claude Desktop, etc.
        mcp.run()