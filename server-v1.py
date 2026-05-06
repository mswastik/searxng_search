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
import random
import warnings
from typing import Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field

import requests
import httpx
import numpy as np
from scrapling.parser import Selector
from scrapling import Fetcher
from browserforge.headers import HeaderGenerator

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger("searxng-mcp")
logger.setLevel(logging.INFO)
# Ensure logs go to stdout even if no handler is configured by the framework
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[SEARXNG-MCP] %(levelname)s: %(message)s"))
    logger.addHandler(_handler)


# ============================================================================
# Configuration & Global State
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
    embedding_max_retries: int = 6
    embedding_timeout: int = 180

    # Reranking settings
    rerank_api: Optional[str] = field(
        default_factory=lambda: os.environ.get("RERANK_API_URL", "http://localhost:8080/v1/rerank")
    )
    rerank_model: str = field(
        default_factory=lambda: os.environ.get("RERANK_MODEL", "qwen3-reranker")
    )
    rerank_max_retries: int = 3
    rerank_timeout: int = 130

    # llama.cpp concurrency settings
    llama_cpp_max_concurrent: int = 1

    # General
    max_retries: int = 3


# Global config instance
_config = SearchConfig()

# Header generator for rotation
_header_gen = HeaderGenerator()

# Global state for concurrency and connection pooling
_httpx_client: Optional[httpx.AsyncClient] = None
_client_lock = asyncio.Lock()

# Semaphore to prevent overloading SearXNG during concurrent tool calls
SEARXNG_SEMAPHORE = asyncio.Semaphore(10)

# Semaphore to prevent overloading web extraction during concurrent tool calls
EXTRACTION_SEMAPHORE = asyncio.Semaphore(20)


async def get_httpx_client() -> httpx.AsyncClient:
    """Get or create a shared httpx.AsyncClient for connection pooling."""
    global _httpx_client
    if _httpx_client is None or _httpx_client.is_closed:
        async with _client_lock:
            if _httpx_client is None or _httpx_client.is_closed:
                _httpx_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(120.0, connect=60.0),
                    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
                    follow_redirects=True
                )
    return _httpx_client


def get_random_headers() -> dict:
    """Generate authentic browser headers to bypass bot detection."""
    try:
        return _header_gen.generate()
    except Exception:
        # Fallback to a basic realistic header if generator fails
        return {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }


# ============================================================================
# MCP Server Setup
# ============================================================================

mcp = FastMCP(
    "searxng-search",
    dependencies=["requests", "httpx", "scrapling", "numpy", "curl_cffi", "playwright", "browserforge"],
)


# ============================================================================
# MCP Tools
# ============================================================================


@mcp.tool()
async def search_web(
    query: Union[str, List[str]],
    max_results: int = 15,
    top_k: int = 10,
    enable_multi_query: bool = False,
    enable_reranking: bool = True,
) -> dict[str, Any]:
    """
    Search the web using SearXNG with the full semantic pipeline.

    Supports single query string or a list of query strings for concurrent execution.

    Pipeline:
      1. Generate/Process multiple queries
      2. Fetch results from SearXNG (concurrently)
      3. Extract and chunk page content (concurrently)
      4. Embed query + chunks -> filter by cosine similarity
      5. Rerank filtered chunks (if enabled)
      6. Return top-K chunks with source citations

    Args:
        query: The search query string or a list of search queries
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

        logger.debug("Config: searxng_url=%s, embeddings_api=%s, rerank_api=%s, llm=%s",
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
async def search_web_simple(query: Union[str, List[str]], num_results: int = 10) -> dict[str, Any]:
    """
    Simple web search - returns basic SearXNG results without content extraction.

    Supports single query string or a list of query strings for concurrent execution.

    Args:
        query: The search query string or list of query strings
        num_results: Number of results to return (default: 10)

    Returns:
        Dictionary with:
        - results: List of search results (title, URL, snippet)
        - query: The search query used
    """
    logger.info("search_web_simple called: query='%s', num_results=%d", query, num_results)
    try:
        queries = [query] if isinstance(query, str) else query
        
        async def fetch_one(q):
            try:
                return await _fetch_searxng_results_simple(q, num_results)
            except Exception as e:
                logger.error("Simple search failed for '%s': %s", q, e)
                return []

        results_sets = await asyncio.gather(*[fetch_one(q) for q in queries])
        
        # Flatten and deduplicate by URL
        all_results = []
        seen_urls = set()
        for results in results_sets:
            for r in results:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    all_results.append(r)
        
        logger.info("search_web_simple completed: %d results", len(all_results))
        return {"success": True, "results": all_results[:num_results], "query": query}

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
        # Per-instance semaphore to serialize llama.cpp requests across concurrent tool calls.
        # Set via LLAMA_CPP_MAX_CONCURRENT env var — default 1 for single-concurrent-model setups.
        concurrency = min(max(config.llama_cpp_max_concurrent, 1), 100)
        self._llama_cpp_lock = asyncio.Semaphore(concurrency)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _run_sync_request(self, func):
        """Helper to run sync functions in an executor."""
        loop = asyncio.get_event_loop()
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
            logger.warning("embeddings_api not configured, skipping embedding.")
            return np.zeros(768, dtype=np.float32)

        client = await get_httpx_client()

        # Use per-instance lock to serialize llama.cpp requests across concurrent tool calls
        async with self._llama_cpp_lock:
            for attempt in range(self.config.embedding_max_retries):
                try:
                    payload = {"input": text, "model": self.config.embedding_model}
                    logger.debug("  POST %s (attempt %d/%d)", self.config.embeddings_api, attempt + 1, self.config.embedding_max_retries)
                    
                    response = await client.post(
                        self.config.embeddings_api,
                        json=payload,
                        timeout=self.config.embedding_timeout,
                    )

                    if response.status_code == 200:
                        emb_data = response.json()["data"][0]["embedding"]
                        return np.array(emb_data, dtype=np.float32)

                    logger.warning("Embedding API error: %d - %s", response.status_code, response.text)
                    if attempt < self.config.embedding_max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                except Exception as e:
                    logger.warning("Embedding request error (attempt %d/%d): %s", attempt + 1, self.config.embedding_max_retries, e)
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

        client = await get_httpx_client()

        # Use per-instance lock to serialize llama.cpp requests across concurrent tool calls
        async with self._llama_cpp_lock:
            for attempt in range(self.config.rerank_max_retries):
                try:
                    payload = {
                        "model": self.config.rerank_model,
                        "query": query,
                        "documents": chunks,
                    }

                    logger.info("  POST %s (model=%s, docs=%d)", self.config.rerank_api, self.config.rerank_model, len(chunks))
                    response = await client.post(
                        self.config.rerank_api,
                        json=payload,
                        timeout=self.config.rerank_timeout,
                    )

                    if response.status_code == 200:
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
                except Exception as e:
                    logger.warning("Reranker request error (attempt %d/%d): %s", attempt + 1, self.config.rerank_max_retries, e)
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

        client = await get_httpx_client()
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
                "max_tokens": 500,
                "stream": False,
            }

            headers = {"Content-Type": "application/json"}
            if self.config.llm_api_key:
                headers["Authorization"] = f"Bearer {self.config.llm_api_key}"

            response = await client.post(
                f"{self.config.llm_base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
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

        client = await get_httpx_client()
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
            "max_tokens": 500,
            "stream": False,
        }

        headers = {"Content-Type": "application/json"}
        if self.config.llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.llm_api_key}"

        try:
            response = await client.post(
                f"{self.config.llm_base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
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
        """Fetch search results from SearXNG with semaphore, retries, headers, and jitter."""
        category = "general"
        params = {"q": query, "format": "json", "categories": category}
        client = await get_httpx_client()
        
        async with SEARXNG_SEMAPHORE:
            for attempt in range(self.config.max_retries):
                try:
                    # Rotation and Jitter
                    headers = get_random_headers()
                    # Initial jitter to break the "machine-gun" tool call pattern
                    await asyncio.sleep(random.uniform(0.2, 0.8))
                    
                    logger.debug("  GET %s category=%s (attempt %d/%d)", self.config.searxng_url, category, attempt + 1, self.config.max_retries)
                    response = await client.get(
                        self.config.searxng_url, 
                        params=params, 
                        headers=headers,
                        timeout=40
                    )

                    if response.status_code == 200:
                        data = response.json()
                        results = data.get("results", [])
                        if results:
                            return [(r["title"], r["url"], r.get("content", "")) for r in results[: self.config.num_search_results]]
                        
                        # Detect total block or empty results
                        errors = data.get("errors", [])
                        unresponsive = data.get("unresponsive_engines", [])
                        logger.warning(
                            "SearXNG returned 0 results for query '%s' (Attempt %d/%d). Errors: %s, Unresponsive: %s",
                            query, attempt + 1, self.config.max_retries, errors, unresponsive
                        )
                        
                        # Category failover: If 'general' is blocked, try 'web' or 'news'
                        if category == "general" and (errors or unresponsive or not results):
                            category = random.choice(["web", "news", "it"])
                            params["categories"] = category
                            logger.info("Switching to category '%s' due to empty/blocked results in general", category)
                    
                    elif response.status_code == 429:
                        logger.warning("SearXNG instance itself is rate-limiting (429)")

                    if attempt < self.config.max_retries - 1:
                        # Exponential backoff with randomness
                        wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                        await asyncio.sleep(wait_time)
                except Exception as e:
                    logger.warning("SearXNG request exception for query '%s': %s", query, e)
                    if attempt < self.config.max_retries - 1:
                        await asyncio.sleep(2 * (attempt + 1))
                    else:
                        raise

        return []  # Return empty if all retries fail instead of raising

    async def _extract_page_content(self, url: str, query: str = "") -> str:
        """Extract main content from a webpage with query-focused filtering."""
        async with EXTRACTION_SEMAPHORE:
            try:
                def _do_fetch():
                    return Fetcher.get(
                        url,
                        timeout=30,
                        max_redirects=10,
                        retries=2,
                    )

                response = await self._run_sync_request(_do_fetch)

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
        query: Union[str, List[str]],
        max_results: int = 15,
        top_k: int = 10,
        enable_reranking: bool = True,
    ) -> dict:
        """
        Perform semantic web search with the full pipeline.
        Supports multiple concurrent queries.
        """
        try:
            # Step 1: Generate/Prepare multiple search queries
            original_queries = [query] if isinstance(query, str) else query
            search_queries = list(original_queries)
            
            if self.config.enable_multi_query and isinstance(query, str):
                logger.info("[Step 1] Generating additional queries for: '%s'", query)
                try:
                    additional_queries = await self._generate_search_queries(query)
                    if additional_queries:
                        search_queries.extend(additional_queries)
                        logger.info("Generated %d additional queries", len(additional_queries))
                except Exception as e:
                    logger.warning("Query generation failed: %s", e)

            # Step 2: Fetch search results for all queries concurrently
            all_results = []
            seen_urls = set()

            async def fetch_one(sq):
                try:
                    return await self._fetch_searxng_results(sq)
                except Exception as e:
                    logger.warning("Search failed for query '%s...': %s", sq[:30], e)
                    return []

            logger.info("[Step 2] Fetching SearXNG results for %d queries", len(search_queries))
            results_sets = await asyncio.gather(*[fetch_one(sq) for sq in search_queries])
            
            for results in results_sets:
                for title, url, snippet in results[:max_results]:
                    if url not in seen_urls:
                        seen_urls.add(url)
                        all_results.append((title, url, snippet))

            # Step 2b: Adaptive follow-up queries
            if self.config.enable_multi_query and all_results:
                logger.info("[Step 2b] Generating adaptive queries from results")
                try:
                    # Use the first query as the base for adaptive queries
                    base_query = original_queries[0]
                    adaptive_queries = await self._generate_adaptive_queries_from_results(
                        base_query, all_results[:10]
                    )
                    if adaptive_queries:
                        logger.info("Generated %d adaptive queries", len(adaptive_queries))
                        adaptive_results_sets = await asyncio.gather(*[fetch_one(aq) for aq in adaptive_queries])
                        for results in adaptive_results_sets:
                            for title, url, snippet in results[:max_results]:
                                if url not in seen_urls:
                                    seen_urls.add(url)
                                    all_results.append((title, url, snippet))
                except Exception as e:
                    logger.warning("Adaptive query generation failed: %s", e)

            logger.info("[Step 2] Total unique results collected: %d", len(all_results))

            if not all_results:
                return {
                    "sources": [],
                    "content": "No search results found.",
                    "source_indices": [],
                }

            # Step 3: Extract and chunk content concurrently
            chunk_to_source_map = []
            sources = []
            source_url_to_index = {}

            logger.info("[Step 3] Extracting content from %d pages", len(all_results))
            # Limit number of pages to extract from to prevent excessive resource usage
            pages_to_extract = all_results[:20] 
            extraction_tasks = [
                self._extract_page_content(url, original_queries[0]) for _, url, _ in pages_to_extract
            ]
            contents = await asyncio.gather(*extraction_tasks, return_exceptions=True)

            for (title, url, snippet), content in zip(pages_to_extract, contents):
                if isinstance(content, Exception) or not content:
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
            if self.config.embeddings_api:
                # Use the first query for semantic filtering
                main_query = original_queries[0]
                logger.info("[Step 4] Embedding query: '%s'", main_query)
                query_emb = await self._get_embedding_async(main_query)

                # Process embeddings in batches
                batch_size = 10
                chunk_embs = []
                for i in range(0, len(all_chunks), batch_size):
                    batch = all_chunks[i : i + batch_size]
                    batch_embs = await asyncio.gather(
                        *[self._get_embedding_async(c) for c in batch]
                    )
                    chunk_embs.extend(batch_embs)

                similarities = [
                    self._cosine_similarity(query_emb, emb) for emb in chunk_embs
                ]

                indexed_sims = sorted(
                    enumerate(similarities), key=lambda x: x[1], reverse=True
                )
                
                candidates_idx = [
                    i for i, sim in indexed_sims if sim >= self.config.similarity_threshold
                ][: top_k * 4]

                candidates = [all_chunks[i] for i in candidates_idx]
                candidates_source_idx = [chunk_to_source_map[i][1] for i in candidates_idx]

                logger.info("[Step 4] Filtered to %d candidates", len(candidates))

                if not candidates:
                    return {
                        "sources": [],
                        "content": "No relevant content found matching your query.",
                        "source_indices": [],
                    }
            else:
                logger.info("[Step 4] Embeddings not configured, skipping semantic filtering")
                candidates = all_chunks[: top_k * 3]
                candidates_source_idx = [
                    chunk_to_source_map[i][1] for i in range(len(candidates))
                ]

            # Step 5: Rerank
            if enable_reranking and self.config.rerank_api:
                logger.info("[Step 5] Reranking %d candidates", len(candidates))
                main_query = original_queries[0]
                reranked_indices = await self._rerank_async_with_indices(
                    main_query, candidates
                )
            else:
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
            output = self._format_results(merged_chunks, merged_indices, sources, str(query))

            return {
                "sources": sources,
                "content": output,
                "source_indices": merged_indices,
            }

        except Exception as e:
            logger.exception("Error during search")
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
    """Fetch basic search results from SearXNG with semaphore and retries."""
    params = {"q": query, "format": "json"}
    client = await get_httpx_client()
    
    async with SEARXNG_SEMAPHORE:
        for attempt in range(_config.max_retries):
            try:
                # Rotation and Jitter
                headers = get_random_headers()
                await asyncio.sleep(random.uniform(0.2, 0.6))

                logger.debug("  GET %s params=%s (attempt %d/%d)", _config.searxng_url, params, attempt + 1, _config.max_retries)
                response = await client.get(_config.searxng_url, params=params, headers=headers, timeout=40)
                
                if response.status_code == 200:
                    data = response.json()
                    results = data.get("results", [])
                    if results:
                        return [
                            {
                                "title": r.get("title", ""),
                                "url": r.get("url", ""),
                                "snippet": r.get("content", ""),
                                "engine": r.get("engine", ""),
                            }
                            for r in results[:num_results]
                        ]
                    
                    logger.warning("SearXNG simple query returned 0 results for '%s' (Attempt %d/%d)", query, attempt + 1, _config.max_retries)
                else:
                    logger.error("SearXNG simple query failed with status %d: %s", response.status_code, response.text)
                
                if attempt < _config.max_retries - 1:
                    wait_time = 1.5 ** attempt + random.uniform(1.0,4.0)
                    await asyncio.sleep(wait_time)
            except Exception as e:
                logger.error("SearXNG simple query exception (Attempt %d/%d): %s", attempt + 1, _config.max_retries, e)
                if attempt < _config.max_retries - 1:
                    await asyncio.sleep(1 * (attempt + 1))
                else:
                    break
        
        return []


# ============================================================================
# Server Entry Point
# ============================================================================

if __name__ == "__main__":
    mcp.run()
