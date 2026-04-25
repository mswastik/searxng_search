"""
SearXNG MCP Server - Standalone search server using SearXNG.

This MCP server provides web search capabilities using SearXNG,
a privacy-respecting metasearch engine. It can be used independently
in any UI that supports MCP servers.

Features:
- Multi-query generation for better coverage
- Adaptive query generation based on initial results
- Content extraction from web pages
- Semantic search with embeddings and reranking
- Real-time progress updates

Full Pipeline (default):
  1. Generate multiple search queries (optional, multi-query mode)
  2. Fetch results from SearXNG
  3. Generate adaptive follow-up queries based on initial results
  4. Extract and chunk content from pages
  5. Compute embeddings for query + chunks -> filter by cosine similarity
  6. Rerank filtered chunks via LLM reranker
  7. Return top-K chunks with source citations

Usage:
    # Using uvx (recommended)
    uvx mcp-server-searxng

    # Or run directly
    python server.py

    # With custom configuration
    SEARXNG_URL="http://your-searxng-instance.com/search" \
    EMBEDDINGS_API_URL="http://localhost:8080/v1/embeddings" \
    RERANK_API_URL="http://localhost:8080/v1/rerank" \
    python server.py
"""

import asyncio
import json
import logging
import os
import re
import warnings
from typing import Any, List, Optional, Tuple
from dataclasses import dataclass, field

import requests
import numpy as np
from scrapling.parser import Selector
from scrapling import Fetcher

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger("searxng-mcp")
logger.setLevel(logging.INFO)
# Ensure logs go to stdout even if no handler is configured by the framework
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[SEARXNG-MCP] %(levelname)s: %(message)s"))
    logger.addHandler(_handler)


# ============================================================================
# Configuration
# ============================================================================


@dataclass
class SearchConfig:
    """Configuration for SearXNG search with full pipeline support."""

    # SearXNG settings
    searxng_url: str = field(
        default_factory=lambda: os.environ.get(
            "SEARXNG_URL", "http://localhost:8888/search"
        )
    )
    num_search_results: int = 15
    enable_multi_query: bool = False  # Off by default — LLM can also iterate manually

    # Content extraction settings
    extraction_mode: str = "smart"  # "snippets_only", "smart", "full"
    max_content_length: int = 3000
    max_paragraphs_per_page: int = 5

    # Chunking settings
    chunk_size: int = 1200

    # Semantic filtering settings
    similarity_threshold: float = 0.4

    # LLM configuration for query generation
    llm_base_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL", None)
    )
    llm_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", None)
    )
    llm_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLM_API_KEY", None)
    )
    query_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("QUERY_MODEL", None)
    )

    # Embedding settings
    embeddings_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("EMBEDDINGS_API_URL", "http://localhost:8080/v1/embeddings")
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")
    )
    embedding_max_retries: int = 3
    embedding_timeout: int = 120

    # Reranking settings
    rerank_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("RERANK_API_URL", "http://localhost:8080/v1/rerank")
    )
    rerank_model: str = field(
        default_factory=lambda: os.environ.get("RERANK_MODEL", "qwen3-reranker")
    )
    rerank_max_retries: int = 3
    rerank_timeout: int = 130

    # General
    max_retries: int = 3


# Global config instance
_config = SearchConfig()


# ============================================================================
# MCP Server Setup
# ============================================================================

mcp = FastMCP(
    "searxng-search",
    dependencies=["requests", "scrapling", "numpy", "curl_cffi", "playwright", "browserforge"],
)


# ============================================================================
# MCP Tools
# ============================================================================


@mcp.tool()
async def search_web(
    query: str,
    max_results: int = 15,
    top_k: int = 10,
    enable_multi_query: bool = False,
    enable_reranking: bool = True,
) -> dict[str, Any]:
    """
    Search the web using SearXNG with the full semantic pipeline.

    Pipeline:
      1. Generate multiple/adaptive queries (if enabled)
      2. Fetch results from SearXNG
      3. Extract and chunk page content
      4. Embed query + chunks -> filter by cosine similarity
      5. Rerank filtered chunks (if enabled)
      6. Return top-K chunks with source citations

    Use this when you need high-quality, contextually relevant results
    with minimal token waste.

    Args:
        query: The search query string
        max_results: Maximum initial results per query (default: 15)
        top_k: Final number of top chunks to return (default: 10)
        enable_multi_query: Generate additional queries for better coverage
        enable_reranking: Use LLM reranker for final ordering

    Returns:
        Dictionary with:
        - sources: List of source metadata (title, URL, snippet)
        - content: Formatted search results with citations
        - source_indices: Maps each chunk back to its source
    """
    logger.info("search_web called: query='%s', max_results=%d, top_k=%d, multi_query=%s, rerank=%s",
                query, max_results, top_k, enable_multi_query, enable_reranking)
    try:
        config = SearchConfig(
            searxng_url=_config.searxng_url,
            num_search_results=max_results,
            enable_multi_query=enable_multi_query,
            embeddings_api=_config.embeddings_api,
            rerank_api=_config.rerank_api,
            llm_base_url=_config.llm_base_url,
            query_model=_config.query_model,
        )

        logger.info("Config: searxng_url=%s, embeddings_api=%s, rerank_api=%s, llm=%s",
                     config.searxng_url, config.embeddings_api, config.rerank_api, config.llm_base_url)

        tool = SearXNGSearchTool(config)
        result = await tool.search(query, max_results=max_results, top_k=top_k, enable_reranking=enable_reranking)

        logger.info("search_web completed: %d sources, content length=%d",
                     len(result.get("sources", [])), len(result.get("content", "")))

        return {
            "success": True,
            "sources": result.get("sources", []),
            "content": result.get("content", ""),
            "source_indices": result.get("source_indices", []),
        }

    except Exception as e:
        logger.exception("search_web failed with exception")
        return {
            "success": False,
            "error": str(e),
            "sources": [],
            "content": f"Search failed: {str(e)}",
            "source_indices": [],
        }


@mcp.tool()
async def search_web_simple(query: str, num_results: int = 10) -> dict[str, Any]:
    """
    Simple web search - returns basic SearXNG results without content extraction.

    Use this for quick searches when you just need titles, URLs, and snippets.
    Much faster and uses far fewer tokens than the full pipeline.

    Args:
        query: The search query string
        num_results: Number of results to return (default: 10)

    Returns:
        Dictionary with:
        - results: List of search results (title, URL, snippet)
        - query: The search query used
    """
    logger.info("search_web_simple called: query='%s', num_results=%d", query, num_results)
    try:
        results = await _fetch_searxng_results_simple(query, num_results)
        logger.info("search_web_simple completed: %d results", len(results))
        return {"success": True, "results": results, "query": query}

    except Exception as e:
        logger.exception("search_web_simple failed")
        return {"success": False, "error": str(e), "results": [], "query": query}


@mcp.tool()
async def get_search_configuration() -> dict[str, Any]:
    """
    Get the current SearXNG server configuration.

    Returns:
        Dictionary with current configuration settings
    """
    return {
        "searxng_url": _config.searxng_url,
        "num_search_results": _config.num_search_results,
        "chunk_size": _config.chunk_size,
        "similarity_threshold": _config.similarity_threshold,
        "max_retries": _config.max_retries,
        "enable_multi_query": _config.enable_multi_query,
        "embeddings_api": _config.embeddings_api,
        "rerank_api": _config.rerank_api,
        "llm_configured": _config.llm_base_url is not None,
        "embeddings_configured": _config.embeddings_api is not None,
        "rerank_configured": _config.rerank_api is not None,
    }


# ============================================================================
# SearXNG Search Tool Class (Full Pipeline)
# ============================================================================


class SearXNGSearchTool:
    """
    SearXNG-based web search tool with semantic reranking.

    Full pipeline:
      1. Multi-query generation (optional)
      2. Fetch SearXNG results
      3. Adaptive follow-up queries based on initial results
      4. Extract and chunk content
      5. Embed query + chunks -> filter by cosine similarity
      6. Rerank filtered chunks
      7. Return top-K with source citations
    """

    def __init__(self, config: SearchConfig):
        self.config = config
        self._model_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _run_sync_request(self, func):
        """Helper to run sync requests asynchronously."""
        loop = asyncio.get_event_loop()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return await loop.run_in_executor(None, func)

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into chunks of ~chunk_size words."""
        words = text.split()
        if not words:
            return []
        return [
            " ".join(words[i : i + self.config.chunk_size])
            for i in range(0, len(words), self.config.chunk_size)
        ]

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    async def _get_embedding_async(self, text: str) -> np.ndarray:
        """Get embedding vector for text with retry logic."""
        if not self.config.embeddings_api:
            # Fallback: return a zero vector (shouldn't happen if pipeline is used)
            logger.warning("embeddings_api not configured, skipping embedding.")
            return np.zeros(768, dtype=np.float32)

        for attempt in range(self.config.embedding_max_retries):
            try:
                payload = {"input": text, "model": self.config.embedding_model}

                def _do_request():
                    return requests.post(
                        self.config.embeddings_api,
                        json=payload,
                        timeout=self.config.embedding_timeout,
                    )

                logger.debug("  POST %s (attempt %d/%d)", self.config.embeddings_api, attempt + 1, self.config.embedding_max_retries)
                response = await self._run_sync_request(_do_request)

                if response.status_code == 200:
                    emb_data = response.json()["data"][0]["embedding"]
                    logger.debug("  Embedding received, dim=%d", len(emb_data))
                    return np.array(emb_data, dtype=np.float32)

                if attempt < self.config.embedding_max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
            except Exception:
                logger.warning("Embedding request error (attempt %d/%d)", attempt + 1, self.config.embedding_max_retries)
                if attempt < self.config.embedding_max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise

        raise Exception(
            f"Embedding failed after {self.config.embedding_max_retries} attempts"
        )

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    async def _rerank_async_with_indices(
        self, query: str, chunks: list[str]
    ) -> list[int]:
        """Rerank chunks via LLM reranker and return indices in new order."""
        if not self.config.rerank_api:
            logger.warning("rerank_api not configured, skipping reranking.")
            return list(range(len(chunks)))

        logger.info("  POST %s (model=%s, docs=%d)", self.config.rerank_api, self.config.rerank_model, len(chunks))
        async with self._model_lock:
            for attempt in range(self.config.rerank_max_retries):
                try:
                    payload = {
                        "model": self.config.rerank_model,
                        "query": query,
                        "documents": chunks,
                    }

                    def _do_rerank():
                        return requests.post(
                            self.config.rerank_api,
                            json=payload,
                            timeout=self.config.rerank_timeout,
                        )

                    response = await self._run_sync_request(_do_rerank)

                    if response.status_code == 200:
                        logger.info("  Reranker response received")
                        result = response.json()
                        if "results" in result:
                            sorted_results = sorted(
                                result["results"],
                                key=lambda x: x.get("relevance_score", 0),
                                reverse=True,
                            )
                            return [r["index"] for r in sorted_results]
                        elif "scores" in result:
                            return list(np.argsort(result["scores"])[::-1])
                        elif "data" in result:
                            sorted_data = sorted(
                                result["data"],
                                key=lambda x: x.get("score", 0),
                                reverse=True,
                            )
                            return [d["index"] for d in sorted_data]

                    if attempt < self.config.rerank_max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                except Exception:
                    logger.warning("Reranker request error (attempt %d/%d)", attempt + 1, self.config.rerank_max_retries)
                    if attempt < self.config.rerank_max_retries - 1:
                        await asyncio.sleep(2)
                    else:
                        logger.warning("Reranking failed after all retries, returning original order")
                        return list(range(len(chunks)))

            return list(range(len(chunks)))

    # ------------------------------------------------------------------
    # Query generation
    # ------------------------------------------------------------------

    async def _generate_search_queries(self, original_query: str) -> list[str]:
        """Generate alternative search queries using LLM."""
        if not self.config.llm_base_url or not self.config.query_model:
            return self._generate_simple_query_variations(original_query)

        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You generate search engine queries.\n"
                        "Return ONLY the queries, one per line.\n"
                        "No numbering, no quotes, no explanations."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f'Original query: "{original_query}"\n\n'
                        "Generate 2 alternative search queries that:\n"
                        "- Explore different angles\n"
                        "- Use different wording\n"
                        "- Are 3-8 words long\n"
                        "- Are not the same as the original"
                    ),
                },
            ]

            payload = {
                "model": self.config.query_model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 1580,
                "stream": False,
            }

            headers = {"Content-Type": "application/json"}
            if self.config.llm_api_key:
                headers["Authorization"] = f"Bearer {self.config.llm_api_key}"

            response = await self._run_sync_request(
                lambda: requests.post(
                    f"{self.config.llm_base_url}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=360,
                )
            )

            if response.status_code != 200:
                logger.error("Query LLM error: %s", response.text)
                return self._generate_simple_query_variations(original_query)

            content = (
                response.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            lines = [l.strip() for l in content.split("\n") if l.strip()]
            queries = []
            for line in lines:
                line = re.sub(r"^[\-\*\d\.\)]\s*", "", line)
                if line.lower() != original_query.lower() and 2 <= len(line.split()) <= 15:
                    queries.append(line)

            return list(dict.fromkeys(queries))[:2]

        except Exception as e:
            logger.error("Query generation exception: %s", e)
            return self._generate_simple_query_variations(original_query)

    def _generate_simple_query_variations(self, original_query: str) -> list[str]:
        """Generate simple query variations without LLM."""
        variations = []
        words = original_query.split()
        if len(words) >= 2:
            variations.append(" ".join(words[: len(words) // 2 + 1]))
            variations.append(" ".join(words[len(words) // 2 :]))
        return variations[:2]

    async def _generate_adaptive_queries_from_results(
        self,
        original_query: str,
        search_results: list[Tuple[str, str, str]],
    ) -> list[str]:
        """Generate follow-up queries based on initial search results."""
        if not self.config.llm_base_url or not self.config.query_model:
            return []

        context_lines = []
        for title, _, snippet in search_results[:8]:
            line = f"- {title}: {snippet[:180]}"
            context_lines.append(line)

        context = "\n".join(context_lines)

        messages = [
            {
                "role": "system",
                "content": (
                    "You improve web search coverage.\n"
                    "Generate follow-up search queries ONLY.\n"
                    "One query per line. No numbering. No explanations."
                ),
            },
            {
                "role": "user",
                "content": (
                    f'Original query: "{original_query}"\n\n'
                    "Here are summaries of the initial search results:\n"
                    f"{context}\n\n"
                    "Generate 2 NEW search queries that:\n"
                    "- Cover missing angles or deeper aspects\n"
                    "- Use different terminology\n"
                    "- Are not already answered by the above results\n"
                    "- Are 3-8 words long"
                ),
            },
        ]

        payload = {
            "model": self.config.query_model,
            "messages": messages,
            "temperature": 0.6,
            "max_tokens": 1080,
            "stream": False,
        }

        headers = {"Content-Type": "application/json"}
        if self.config.llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.llm_api_key}"

        try:
            response = await self._run_sync_request(
                lambda: requests.post(
                    f"{self.config.llm_base_url}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=160,
                )
            )

            if response.status_code != 200:
                logger.error("Adaptive query LLM error: %s", response.text)
                return []

            content = (
                response.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            queries = []
            for line in content.split("\n"):
                line = re.sub(r"^[\-\*\d\.\)]\s*", "", line.strip())
                if line and line.lower() != original_query.lower() and 2 <= len(line.split()) <= 15:
                    queries.append(line)
            return list(dict.fromkeys(queries))[:2]

        except Exception as e:
            logger.error("Adaptive query generation exception: %s", e)
            return []

    # ------------------------------------------------------------------
    # SearXNG fetch + content extraction
    # ------------------------------------------------------------------

    async def _fetch_searxng_results(self, query: str) -> list[Tuple[str, str, str]]:
        """Fetch search results from SearXNG."""
        params = {"q": query, "format": "json", "categories": "general"}
        logger.debug("  GET %s params=%s", self.config.searxng_url, params)
        response = await self._run_sync_request(
            lambda: requests.get(self.config.searxng_url, params=params, timeout=40)
        )

        if response.status_code == 200:
            results = response.json().get("results", [])[: self.config.num_search_results]
            return [(r["title"], r["url"], r.get("content", "")) for r in results]

        raise Exception(f"SearXNG query failed: {response.status_code}")

    async def _extract_page_content(self, url: str, query: str = "") -> str:
        """Extract main content from a webpage with query-focused filtering."""
        try:
            response = await self._run_sync_request(
                lambda: Fetcher.get(
                    url,
                    timeout=30,
                    max_redirects=10,
                    retries=3,
                )
            )

            if response.status != 200:
                return ""

            page = Selector(response.text)

            # Remove unwanted elements
            for tag_name in [
                "script", "style", "nav", "footer", "aside",
                "noscript", "iframe", "svg", "form", "button",
                "input", "select", "textarea",
            ]:
                for element in page.find_all(tag_name):
                    element.drop()

            for element in page.find_all(attrs={"class": ["advertisement", "ad", "ads", "sidebar"]}):
                element.drop()
            for element in page.find_all(attrs={"id": ["sidebar", "nav", "footer"]}):
                element.drop()

            if self.config.extraction_mode == "snippets_only":
                return ""

            # Extract paragraphs
            paragraphs = []
            for p in page.find_all("p"):
                text = p.get_all_text(separator=" ", strip=True)
                if text and len(text.split()) > 10:
                    paragraphs.append(text)

            if not paragraphs:
                text = page.get_all_text(separator=" ", strip=True)
                text = re.sub(r"\s+", " ", text).strip()
                return text[: self.config.max_content_length]

            # Query-focused scoring
            if query:
                query_words = set(query.lower().split())
                scored_paragraphs = []
                for para in paragraphs:
                    score = 0
                    para_lower = para.lower()
                    for word in query_words:
                        if word in para_lower:
                            score += para_lower.count(word)
                    scored_paragraphs.append((score, para))

                scored_paragraphs.sort(reverse=True)
                top_paragraphs = scored_paragraphs[: self.config.max_paragraphs_per_page]
                top_paragraphs.sort(key=lambda x: paragraphs.index(x[1]))
                paragraphs = [p for _, p in top_paragraphs]

            result = "\n\n".join(paragraphs[: self.config.max_paragraphs_per_page])
            return result[: self.config.max_content_length]

        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def _merge_consecutive_chunks(
        self, chunks: list[str], source_indices: list[int]
    ) -> tuple[list[str], list[int]]:
        """
        Merge consecutive chunks from the same source to reduce token count.
        Merges if combined size is under 2x chunk_size (2400 words).
        """
        if not chunks:
            return [], []

        merged_chunks = []
        merged_indices = []

        current_chunk = chunks[0]
        current_idx = source_indices[0]

        for chunk, idx in zip(chunks[1:], source_indices[1:]):
            if idx == current_idx:
                combined = f"{current_chunk} {chunk}"
                if len(combined.split()) <= self.config.chunk_size * 2:
                    current_chunk = combined
                else:
                    merged_chunks.append(current_chunk)
                    merged_indices.append(current_idx)
                    current_chunk = chunk
                    current_idx = idx
            else:
                merged_chunks.append(current_chunk)
                merged_indices.append(current_idx)
                current_chunk = chunk
                current_idx = idx

        merged_chunks.append(current_chunk)
        merged_indices.append(current_idx)

        return merged_chunks, merged_indices

    def _format_results(
        self,
        chunks: list[str],
        source_indices: list[int],
        sources: list[dict],
        query: str,
    ) -> str:
        """Format search results with citations."""
        output = "# 🔍 Search Results\n\n"
        findings = ""

        source_to_chunks = {}
        for chunk, src_idx in zip(chunks, source_indices):
            source_to_chunks.setdefault(src_idx, []).append(chunk)

        findings += "## Key Findings (by Source)\n\n"

        citation_counter = 1
        source_citation_map = {}

        for src_idx, src_chunks in source_to_chunks.items():
            source = sources[src_idx]
            source_id = citation_counter
            source_citation_map[src_idx] = source_id
            citation_counter += 1

            output += f"[{source_id}] - [{source['title']}]({source['url']})\n\n"

            for i, chunk in enumerate(src_chunks, 1):
                findings += f"**[{source_id}]** - [{source['title']}]({source['url']})\n\n"
                findings += f"- {chunk}\n"

            output += "\n"
            findings += "\n"

        return output + "\n\n" + findings

    # ------------------------------------------------------------------
    # Main search pipeline
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        max_results: int = 15,
        top_k: int = 10,
        enable_reranking: bool = True,
    ) -> dict:
        """
        Perform semantic web search with the full pipeline:
          1. Multi-query generation (if enabled)
          2. Fetch SearXNG results
          3. Adaptive follow-up queries based on initial results
          4. Extract and chunk content
          5. Embed query + chunks -> filter by cosine similarity
          6. Rerank filtered chunks (if enabled)
          7. Return top-K with source citations
        """
        try:
            # Step 1: Generate multiple search queries
            search_queries = [query]
            if self.config.enable_multi_query:
                logger.info("[Step 1] Generating additional queries for: '%s'", query)
                try:
                    additional_queries = await self._generate_search_queries(query)
                    if additional_queries:
                        search_queries.extend(additional_queries)
                        logger.info("Generated %d additional queries", len(additional_queries))
                except Exception as e:
                    logger.warning("Query generation failed: %s", e)
            else:
                logger.info("[Step 1] Multi-query disabled, using original query only")

            # Step 2: Fetch search results for all queries
            all_results = []
            seen_urls = set()

            for sq in search_queries:
                logger.info("[Step 2] Fetching SearXNG results for: '%s'", sq)
                try:
                    results = await self._fetch_searxng_results(sq)
                    logger.info("[Step 2] Fetched %d results for '%s'", len(results), sq)

                    # Step 2b: Adaptive follow-up queries based on initial results
                    adaptive_queries = []
                    if self.config.enable_multi_query and results:
                        logger.info("[Step 2b] Generating adaptive queries from results")
                        try:
                            adaptive_queries = await self._generate_adaptive_queries_from_results(
                                query, results
                            )
                            logger.info("Generated %d adaptive queries", len(adaptive_queries))
                        except Exception as e:
                            logger.warning("Adaptive query generation failed: %s", e)

                    for aq in adaptive_queries:
                        try:
                            adaptive_results = await self._fetch_searxng_results(aq)
                            logger.info("  Adaptive query '%s...': %d results", aq[:30], len(adaptive_results))
                            for title, url, snippet in adaptive_results[:max_results]:
                                if url not in seen_urls:
                                    seen_urls.add(url)
                                    all_results.append((title, url, snippet))
                        except Exception as e:
                            logger.warning("Adaptive search failed for '%s...': %s", aq[:30], e)

                    # Add results from original query
                    for title, url, snippet in results[:max_results]:
                        if url not in seen_urls:
                            seen_urls.add(url)
                            all_results.append((title, url, snippet))

                except Exception as e:
                    logger.warning("Search failed for query '%s...': %s", sq[:30], e)

            logger.info("[Step 2] Total unique results collected: %d", len(all_results))

            if not all_results:
                return {
                    "sources": [],
                    "content": "No search results found.",
                    "source_indices": [],
                }

            # Step 3: Extract and chunk content with source tracking
            chunk_to_source_map = []
            sources = []
            source_url_to_index = {}

            logger.info("[Step 3] Extracting and chunking content from %d pages", len(all_results))
            extraction_tasks = [
                self._extract_page_content(url, query) for _, url, _ in all_results
            ]
            contents = await asyncio.gather(*extraction_tasks, return_exceptions=True)

            for (title, url, snippet), content in zip(all_results, contents):
                if isinstance(content, Exception):
                    content = snippet
                elif not content:
                    content = snippet

                if url not in source_url_to_index:
                    source_idx = len(sources)
                    source_url_to_index[url] = source_idx
                    sources.append(
                        {
                            "id": source_idx + 1,
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                            "chunk_count": 0,
                        }
                    )
                else:
                    source_idx = source_url_to_index[url]

                chunks = self._chunk_text(content)
                for chunk in chunks:
                    chunk_to_source_map.append((chunk.strip(), source_idx))
                    sources[source_idx]["chunk_count"] += 1

            if not chunk_to_source_map:
                return {
                    "sources": [],
                    "content": "No content could be extracted from search results.",
                    "source_indices": [],
                }

            all_chunks = [chunk for chunk, _ in chunk_to_source_map]
            logger.info("[Step 3] Extracted %d chunks from %d sources", len(all_chunks), len(sources))

            # Step 4: Semantic filtering via embeddings
            # Check if embeddings are configured
            if self.config.embeddings_api:
                logger.info("[Step 4] Embedding query: '%s'", query)
                query_emb = await self._get_embedding_async(query)
                logger.info("Query embedding obtained")

                # Process embeddings in batches
                batch_size = 10
                logger.info("[Step 4] Embedding %d chunks in batches of %d", len(all_chunks), batch_size)
                chunk_embs = []
                for i in range(0, len(all_chunks), batch_size):
                    batch = all_chunks[i : i + batch_size]
                    batch_embs = await asyncio.gather(
                        *[self._get_embedding_async(c) for c in batch]
                    )
                    chunk_embs.extend(batch_embs)
                    logger.info("  Embedded batch %d-%d/%d", i, min(i + batch_size, len(all_chunks)), len(all_chunks))

                # Calculate similarities and filter
                logger.info("[Step 4] Calculating cosine similarities and filtering...")
                similarities = [
                    self._cosine_similarity(query_emb, emb) for emb in chunk_embs
                ]

                indexed_sims = sorted(
                    enumerate(similarities), key=lambda x: x[1], reverse=True
                )
                top_sims = [(i, similarities[i]) for i, _ in indexed_sims[:5]]
                logger.info("  Top 5 similarities: %s", top_sims)

                candidates_idx = [
                    i for i, sim in indexed_sims if sim >= self.config.similarity_threshold
                ][: top_k * 3]

                candidates = [all_chunks[i] for i in candidates_idx]
                candidates_source_idx = [chunk_to_source_map[i][1] for i in candidates_idx]

                logger.info("[Step 4] Filtered to %d candidates (threshold=%.2f)", len(candidates_idx), self.config.similarity_threshold)

                if not candidates:
                    logger.warning("No candidates passed similarity threshold")

                if not candidates:
                    return {
                        "sources": [],
                        "content": "No relevant content found matching your query.",
                        "source_indices": [],
                    }
            else:
                # Fallback: no embedding, use all chunks (capped)
                logger.info("[Step 4] Embeddings not configured, skipping semantic filtering")
                candidates = all_chunks[: top_k * 3]
                candidates_source_idx = [
                    chunk_to_source_map[i][1] for i in range(len(candidates))
                ]

            # Step 5: Rerank
            if enable_reranking and self.config.rerank_api:
                logger.info("[Step 5] Reranking %d candidates via LLM reranker", len(candidates))
                reranked_indices = await self._rerank_async_with_indices(
                    query, candidates
                )
                logger.info("[Step 5] Reranking complete")
            else:
                reason = "disabled by caller" if not enable_reranking else "rerank_api not configured"
                logger.info("[Step 5] Reranking skipped (%s)", reason)
                reranked_indices = list(range(len(candidates)))

            final_chunks = []
            final_source_indices = []
            for idx in reranked_indices[:top_k]:
                final_chunks.append(candidates[idx])
                final_source_indices.append(candidates_source_idx[idx])

            # Step 6: Merge consecutive chunks and format
            merged_chunks, merged_indices = self._merge_consecutive_chunks(
                final_chunks, final_source_indices
            )
            output = self._format_results(merged_chunks, merged_indices, sources, query)

            return {
                "sources": sources,
                "content": output,
                "source_indices": merged_indices,
            }

        except Exception as e:
            import traceback

            error_details = traceback.format_exc()
            logger.error("Error during search: %s\n%s", e, error_details)
            return {
                "sources": [],
                "content": f"Error during search: {str(e)}",
                "source_indices": [],
                "error": str(e),
            }


# ============================================================================
# Helper Functions (for simple search)
# ============================================================================


async def _fetch_searxng_results_simple(query: str, num_results: int) -> list[dict]:
    """Fetch basic search results from SearXNG."""
    params = {"q": query, "format": "json"}

    def sync_request():
        return requests.get(_config.searxng_url, params=params, timeout=40)

    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, sync_request)

    if response.status_code == 200:
        results = response.json().get("results", [])[:num_results]
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("content", ""),
                "engine": r.get("engine", ""),
            }
            for r in results
        ]

    raise Exception(f"SearXNG query failed: {response.status_code}")


# ============================================================================
# Server Entry Point
# ============================================================================

if __name__ == "__main__":
    mcp.run()
