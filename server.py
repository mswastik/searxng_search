"""
Multi-Source Search MCP Server
================================
Replaces SearXNG with direct API calls to reliable sources that work for
personal, local use without CAPTCHAs, suspensions, or proxies:

  1. DuckDuckGo  — free, no API key, scraped via the `ddgs` library with
                   retries, backend rotation, and an HTML-endpoint fallback
  2. Exa         — needs EXA_API_KEY env var; get key at https://exa.ai/
  3. Brave       — free tier 2,000 req/month, needs BRAVE_API_KEY env var
                   get key at: https://brave.com/search/api/
  4. Tavily      — free tier 1,000 req/month, needs TAVILY_API_KEY env var
                   get key at: https://app.tavily.com/

All configured sources run concurrently for every query. Results are
deduplicated by URL then passed through the embedding + reranking pipeline.
The server works with just DuckDuckGo alone if no API keys are set — add keys
for more coverage and better quality.

Keys are read from the process environment, or from a `.env` file sitting
next to this script (real environment variables win over the file).

When a search comes back empty, the tool returns per-source diagnostics
(who answered, who errored, how long each took) instead of a bare
"no results" string, and appends one JSON line per search to a log file
(`~/.local/state/search-mcp/searches.jsonl`, override with
SEARCH_MCP_LOG_FILE / SEARCH_MCP_LOG_DIR).

Environment variables:
  EXA_API_KEY           Exa Search API key (optional but recommended)
  BRAVE_API_KEY         Brave Search API key (optional but recommended)
  TAVILY_API_KEY        Tavily API key (optional but recommended)
  DDG_TIMEOUT           per-engine timeout for `ddgs`, seconds (default: 8)
  DDG_MAX_ATTEMPTS      DuckDuckGo attempts before the HTML fallback (default: 3)
  DDG_BACKENDS          comma list, first is primary (default: duckduckgo,startpage,mojeek,yahoo)
  SEARCH_MCP_LOG_FILE   JSONL search log path (default: ~/.local/state/search-mcp/searches.jsonl)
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
import io
import json
import logging
import os
import re
import random
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, unquote, urlparse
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


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from a `.env` next to this script.

    Existing environment variables always win, so the same file works for a
    manual run and for the MCP server launched by llm_ui.
    """
    path = os.environ.get("SEARCH_MCP_ENV_FILE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), ".env"
    )
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class SearchConfig:
    # Source API keys
    exa_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("EXA_API_KEY")
    )
    brave_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("BRAVE_API_KEY")
    )
    tavily_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("TAVILY_API_KEY")
    )

    # DuckDuckGo scraping behaviour (keyless, so make the free source resilient)
    ddg_timeout: int = int(os.environ.get("DDG_TIMEOUT", "8"))
    ddg_max_attempts: int = int(os.environ.get("DDG_MAX_ATTEMPTS", "3"))
    ddg_backends: Tuple[str, ...] = field(
        default_factory=lambda: tuple(
            b.strip()
            for b in os.environ.get(
                "DDG_BACKENDS", "duckduckgo,startpage,mojeek,yahoo"
            ).split(",")
            if b.strip()
        )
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

# DuckDuckGo scrapes are serialized: parallel scrapes are what get us throttled.
DDG_SEMAPHORE = asyncio.Semaphore(1)


# ============================================================================
# Source diagnostics
# ============================================================================

class SourceError(Exception):
    """A source failed (HTTP error, blocked, unreachable) rather than returning zero hits."""


@dataclass
class SourceOutcome:
    """What one search source did for one query — surfaced to the caller on empty results."""

    name: str
    count: int = 0
    ok: bool = True
    detail: str = ""
    elapsed_ms: int = 0
    skipped: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "ok": self.ok,
            "detail": self.detail,
            "elapsed_ms": self.elapsed_ms,
            "skipped": self.skipped,
        }

    def render(self) -> str:
        if self.skipped:
            status = "skipped"
        elif not self.ok:
            status = "failed"
        else:
            status = "ok"
        line = f"  - {self.name:<10} {status:<7} {self.count:>2} results, {self.elapsed_ms} ms"
        if self.detail:
            line += f" ({self.detail})"
        return line


def _search_log_path() -> str:
    explicit = os.environ.get("SEARCH_MCP_LOG_FILE")
    if explicit:
        return os.path.expanduser(explicit)
    base = os.environ.get("SEARCH_MCP_LOG_DIR") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
        "search-mcp",
    )
    return os.path.join(os.path.expanduser(base), "searches.jsonl")


def _log_search_record(record: dict[str, Any]) -> None:
    """Append one JSON line per search so empty runs can be diagnosed after the fact."""
    path = _search_log_path()
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:  # a broken log must never break a search
        logger.debug("Could not write search log %s: %s", path, e)


def _backoff_delay(attempt: int) -> float:
    """Jittered exponential backoff: ~0.8s, ~1.6s, ~3.2s, capped at 5s."""
    return min(5.0, 0.8 * (2 ** attempt)) + random.uniform(0.0, 0.6)


async def _timed_source(
    name: str, coro: Any
) -> tuple[SourceOutcome, list[Tuple[str, str, str]]]:
    """Run one source coroutine, never letting its failure escape."""
    started = time.monotonic()
    try:
        results, detail = await coro
        ok = True
    except SourceError as e:
        results, detail, ok = [], str(e)[:300], False
    except Exception as e:
        results, detail, ok = [], f"{type(e).__name__}: {e}"[:200], False
    return (
        SourceOutcome(
            name=name,
            count=len(results),
            ok=ok,
            detail=detail,
            elapsed_ms=int((time.monotonic() - started) * 1000),
        ),
        results,
    )


SOURCE_ORDER = ("duckduckgo", "exa", "brave", "tavily")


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


# ---------------------------------------------------------------------------
# File-type aware extraction helpers (for fetch_url / _extract_content)
# ---------------------------------------------------------------------------
_TEXT_EXTENSIONS: set[str] = {
    "js", "jsx", "ts", "tsx", "mts", "cts",
    "py", "pyi", "rb", "go", "rs", "java", "c", "cpp", "h", "hpp", "cs", "php",
    "css", "scss", "less",
    "json", "jsonl", "xml", "yaml", "yml", "toml", "ini", "cfg", "conf", "env",
    "md", "markdown", "rst", "txt", "text", "csv", "tsv", "log",
    "sh", "bash", "zsh", "sql", "graphql", "gql", "proto", "tf", "dockerfile",
}


def _get_url_extension(url: str) -> str:
    """Extension from URL path without query/fragment, lowercased, no dot."""
    try:
        path = urlparse(url).path.rstrip("/")
        fname = path.rsplit("/", 1)[-1]
        if "." not in fname:
            return ""
        return fname.rsplit(".", 1)[-1].lower()
    except Exception:
        return ""


def _is_pdf(content_type: str, ext: str) -> bool:
    if ext == "pdf":
        return True
    if content_type and "application/pdf" in content_type.lower():
        return True
    return False


def _is_text_like(content_type: str, ext: str) -> bool:
    """True if response should be returned as raw text (bypass trafilatura)."""
    if ext in _TEXT_EXTENSIONS:
        return True
    if not content_type:
        return False
    ct = content_type.lower().split(";")[0].strip()
    if "application/pdf" in ct:
        return False
    if ct.startswith("text/") and "html" not in ct:
        return True
    if ct in {
        "application/json", "application/javascript", "application/x-javascript",
        "application/xml", "application/x-yaml", "application/yaml",
        "application/toml", "application/x-sh",
    }:
        return True
    return False


def _extract_pdf_text(data: bytes) -> str:
    """Extract text from PDF bytes via pypdf. Returns '' on failure/missing dep."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore[import-not-found, no-redef]
        except ImportError:
            logger.warning("PDF extraction requested but pypdf/PyPDF2 not installed")
            return ""
    try:
        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        for page in reader.pages:
            try:
                t = page.extract_text()
            except Exception:
                t = None
            if t:
                parts.append(t)
        return "\n\n".join(parts)
    except Exception as e:
        logger.warning("PDF extraction failed: %s", e)
        return ""


def _header_content_type(headers: Any) -> str:
    """Case-insensitive Content-Type lookup from dict-like headers."""
    if not headers:
        return ""
    try:
        v = headers.get("content-type", "")
        if v:
            return str(v)
        v = headers.get("Content-Type", "")
        if v:
            return str(v)
    except Exception:
        pass
    try:
        for k, v in dict(headers).items():  # type: ignore[arg-type]
            if str(k).lower() == "content-type":
                return str(v)
    except Exception:
        pass
    try:
        for k, v in headers.items():  # type: ignore[union-attr]
            if str(k).lower() == "content-type":
                return str(v)
    except Exception:
        pass
    return ""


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

    Queries DuckDuckGo, Exa, Brave, and Tavily concurrently (whichever are
    configured), deduplicates results, extracts full page content, and returns
    compact numbered citations ready to use directly in your answer.

    If no source returns anything, the response is not a bare "no results"
    line: it lists what each source did (count, error, latency) so the failure
    is actionable.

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
    On an empty result set the response also carries `message` and
    `diagnostics` explaining what each source returned or why it failed.

    Args:
        query: Search query or list of queries (run concurrently)
        num_results: Total results to return (default 10)
    """
    logger.info("search_web_simple: '%s'", query)
    try:
        queries = [query] if isinstance(query, str) else query
        tool = SearchTool(_make_config())

        results_sets = await asyncio.gather(
            *[tool.fetch_all_sources_detailed(q) for q in queries],
            return_exceptions=True,
        )

        all_results: list[dict] = []
        seen_urls: set[str] = set()
        merged_outcomes: dict[str, SourceOutcome] = {}
        for res in results_sets:
            if isinstance(res, Exception):
                logger.warning("Source fetch raised: %s", res)
                continue
            batch, outcomes = res
            for outcome in outcomes:
                prev = merged_outcomes.get(outcome.name)
                if prev is None:
                    merged_outcomes[outcome.name] = SourceOutcome(**outcome.as_dict())
                else:
                    prev.count += outcome.count
                    prev.elapsed_ms = max(prev.elapsed_ms, outcome.elapsed_ms)
                    if not outcome.ok:
                        prev.ok = False
                        prev.detail = outcome.detail
            for title, url, snippet in batch:
                if url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append({"title": title, "url": url, "snippet": snippet})

        tool.last_outcomes = sorted(
            merged_outcomes.values(),
            key=lambda o: SOURCE_ORDER.index(o.name) if o.name in SOURCE_ORDER else 99,
        )

        response: dict[str, Any] = {
            "success": True,
            "results": all_results[:num_results],
            "query": query,
        }
        if not all_results:
            first_query = queries[0] if queries else ""
            response["message"] = tool.diagnostics_text(first_query)
            response["diagnostics"] = tool.outcome_dicts()
        return response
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
    Fetch and clean a single URL — file-type aware.

    HTML: trafilatura main-content extraction (nav/ads removed).
    Text files (.js/.ts/.tsx/.py/.md/.json/.csv/.txt etc.): raw text bypass.
    PDF: pypdf text extraction.
    Other binaries: error with hint.

    Uses scrapling (stealth) → httpx fallback, Content-Type + extension sniffing.

    Args:
        url: The URL to fetch
        output_format: "text" for plain text, "markdown" for markdown output
        max_length: Maximum content length in characters (default 50000)

    Returns:
        dict with keys: success, url, title, content, content_length
    """
    logger.info("fetch_url: %s format=%s max_length=%d", url, output_format, max_length)
    try:
        if not url.startswith(("http://", "https://")):
            return {"success": False, "error": "URL must start with http:// or https://", "url": url}

        raw_bytes: bytes | None = None
        content_type = ""
        fetch_errors: list[str] = []
        ext = _get_url_extension(url)

        # Attempt 1: scrapling Fetcher
        try:
            def _fetch_scrapling():
                return Fetcher.get(url, timeout=30, max_redirects=10, retries=2)

            response = await SearchTool(_make_config())._run_sync(_fetch_scrapling)
            if response.status == 200:
                raw_bytes = response.body  # bytes
                content_type = _header_content_type(getattr(response, "headers", {}))
        except Exception as e:
            fetch_errors.append(f"scrapling: {e}")

        # Attempt 2: httpx fallback
        if raw_bytes is None:
            try:
                client = await get_httpx_client()
                r = await client.get(url, headers=_random_headers(), timeout=30, follow_redirects=True)
                if r.status_code == 200:
                    raw_bytes = r.content
                    content_type = _header_content_type(r.headers)
                else:
                    fetch_errors.append(f"httpx: HTTP {r.status_code}")
            except Exception as e:
                fetch_errors.append(f"httpx: {e}")

        if not raw_bytes:
            return {"success": False, "error": f"Failed to fetch URL: {'; '.join(fetch_errors) or 'empty response'}", "url": url}

        # --- PDF branch ---
        if _is_pdf(content_type, ext):
            pdf_text = _extract_pdf_text(raw_bytes)
            if not pdf_text or len(pdf_text.strip()) < 20:
                hint = "Install pypdf (`pip install pypdf`) for PDF support. " if not pdf_text else ""
                return {"success": False, "error": f"{hint}Could not extract text from PDF (scanned image PDF may need OCR).", "url": url}
            fname = urlparse(url).path.rsplit("/", 1)[-1] or url
            title = fname
            content = pdf_text[:max_length]
            return {"success": True, "url": url, "title": title, "content": content, "content_length": len(content)}

        # --- Raw-text bypass for code / markdown / data files ---
        if _is_text_like(content_type, ext):
            try:
                text = raw_bytes.decode("utf-8", errors="replace")
            except Exception:
                text = raw_bytes.decode("latin-1", errors="replace")
            if not text.strip():
                return {"success": False, "error": "File is empty or could not be decoded as text.", "url": url}
            fname = urlparse(url).path.rsplit("/", 1)[-1] or url
            title = fname
            content = text[:max_length]
            return {"success": True, "url": url, "title": title, "content": content, "content_length": len(content)}

        # --- Binary guard (xlsx, docx, etc.) ---
        if content_type:
            ct_low = content_type.lower().split(";")[0].strip()
            binary_cts = {
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "application/vnd.ms-excel",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/msword",
                "application/zip", "application/octet-stream",
                "application/vnd.ms-powerpoint",
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            }
            if ct_low in binary_cts or ct_low.startswith("image/") or ct_low.startswith("video/") or ct_low.startswith("audio/"):
                return {"success": False, "error": f"Unsupported binary content-type {ct_low} for URL. For spreadsheets/documents, download and parse locally.", "url": url}
        if ext in {"xlsx", "xls", "docx", "doc", "pptx", "ppt", "zip", "gz", "tar", "rar", "7z", "png", "jpg", "jpeg", "gif", "webp", "mp4", "mp3"}:
            return {"success": False, "error": f"Unsupported binary file extension .{ext}. This URL points to a binary file, not a page or text file.", "url": url}

        # --- HTML path (trafilatura) ---
        try:
            html_str = raw_bytes.decode("utf-8", errors="replace")
        except Exception:
            html_str = raw_bytes.decode("latin-1", errors="replace")

        md = output_format == "markdown"
        extracted = trafilatura.extract(
            html_str,
            url=url,
            include_tables=True,
            include_comments=False,
            favor_precision=False,
            include_links=True,
            output_format="html" if md else "txt",
        )

        if not extracted:
            stripped = re.sub(r"<[^>]+>", " ", html_str)
            stripped = re.sub(r"\s+", " ", stripped).strip()
            if len(stripped) > 200:
                logger.info("fetch_url: trafilatura empty, falling back to stripped HTML for %s", url)
                content = stripped[:max_length]
                title = ""
                m = re.search(r"<title[^>]*>(.*?)</title>", html_str, re.IGNORECASE | re.DOTALL)
                if m:
                    title = m.group(1).strip()
                return {"success": True, "url": url, "title": title, "content": content, "content_length": len(content)}
            return {"success": False, "error": "Could not extract content from page", "url": url}

        title = ""
        try:
            metadata = trafilatura.extract(
                html_str, url=url, output_format="json", include_tables=False,
                include_comments=False, include_links=False,
            )
            if metadata:
                import json
                meta = json.loads(metadata) if isinstance(metadata, str) else metadata
                title = meta.get("title", "")
        except Exception:
            pass

        if not title:
            m = re.search(r"<title[^>]*>(.*?)</title>", html_str, re.IGNORECASE | re.DOTALL)
            if m:
                title = m.group(1).strip()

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
    # Re-read keys at call time so a key added to .env/pyproject env does not
    # require restarting a long-lived MCP server process.
    _load_dotenv()
    return SearchConfig(
        exa_api_key=os.environ.get("EXA_API_KEY") or _config.exa_api_key,
        brave_api_key=os.environ.get("BRAVE_API_KEY") or _config.brave_api_key,
        tavily_api_key=os.environ.get("TAVILY_API_KEY") or _config.tavily_api_key,
        num_results_per_source=num_results,
        max_pages_to_extract=_config.max_pages_to_extract,
        ddg_timeout=_config.ddg_timeout,
        ddg_max_attempts=_config.ddg_max_attempts,
        ddg_backends=_config.ddg_backends,
        enable_embeddings=_config.enable_embeddings,
        enable_reranking=_config.enable_reranking,
    )


# ============================================================================
# Search Sources
# ============================================================================

def _unwrap_ddg_url(href: str) -> str:
    """DuckDuckGo HTML results link through /l/?uddg=<encoded>; return the target."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/" in href:
        uddg = parse_qs(urlparse(href).query).get("uddg")
        if uddg:
            return unquote(uddg[0])
    return href


def _normalise_ddg(raw: list[dict]) -> list[Tuple[str, str, str]]:
    results: list[Tuple[str, str, str]] = []
    for r in raw or []:
        url = r.get("href") or r.get("url") or ""
        if not url:
            continue
        snippet = r.get("body") or r.get("snippet") or r.get("description") or ""
        results.append((r.get("title") or "", url, snippet))
    return results


def _ddg_search_sync(query: str, num_results: int, backend: str, timeout: int) -> list[dict]:
    """Blocking `ddgs` call — always run through asyncio.to_thread()."""
    with DDGS(timeout=timeout) as ddgs:
        return ddgs.text(
            query,
            max_results=num_results,
            backend=backend,
            region="us-en",
            safesearch="moderate",
        ) or []


def _ddg_attempt_sequence(config: SearchConfig) -> list[str]:
    """Backend rotation: primary engine, then the other keyless engines, then all."""
    backends = list(config.ddg_backends) or ["duckduckgo"]
    attempts = [backends[0]]
    if len(backends) > 1:
        attempts.append(",".join(backends[1:]))
        attempts.append(",".join(backends))
    return attempts[: max(1, config.ddg_max_attempts)]


async def _ddg_html_fetch(
    query: str, num_results: int, endpoint: str
) -> list[Tuple[str, str, str]]:
    """Scrape a DuckDuckGo HTML endpoint — used when the `ddgs` library path fails."""
    client = await get_httpx_client()
    r = await client.get(endpoint, params={"q": query}, headers=_random_headers(), timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    sel = Selector(r.text)
    results: list[Tuple[str, str, str]] = []
    if "lite" in endpoint:
        links = sel.css("a.result-link")
        snippets = sel.css("td.result-snippet")
        for i, a in enumerate(links[:num_results]):
            url = _unwrap_ddg_url(a.attrib.get("href", ""))
            snippet = snippets[i].text.strip() if i < len(snippets) else ""
            if url:
                results.append((a.text.strip(), url, snippet))
    else:
        for block in sel.css("div.result")[:num_results]:
            link = block.css("a.result__a")
            if not link:
                continue
            url = _unwrap_ddg_url(link[0].attrib.get("href", ""))
            if not url:
                continue
            snippet_el = block.css(".result__snippet")
            snippet = snippet_el[0].text.strip() if snippet_el else ""
            results.append((link[0].text.strip(), url, snippet))
    return results


async def _fetch_duckduckgo(
    query: str, num_results: int, config: SearchConfig
) -> tuple[list[Tuple[str, str, str]], str]:
    """
    DuckDuckGo — free, no key required.

    Runs the blocking `ddgs` call off the event loop, retries with jittered
    backoff across rotating engines, then falls back to scraping DDG's own
    HTML/lite endpoints. Returns (results, detail); raises SourceError when
    every attempt failed, with a note per attempt so the failure is diagnosable.
    """
    notes: list[str] = []
    attempts = _ddg_attempt_sequence(config)

    async with DDG_SEMAPHORE:
        for i, backend in enumerate(attempts):
            try:
                raw = await asyncio.to_thread(
                    _ddg_search_sync, query, num_results, backend, config.ddg_timeout
                )
            except Exception as e:
                raw = []
                notes.append(f"{backend}: {type(e).__name__}: {e}"[:200])
            results = _normalise_ddg(raw)
            if results:
                detail = f"backend={backend}"
                if notes:
                    detail += "; earlier: " + " | ".join(notes)
                logger.info("DDG: %d results (%s) for '%s'", len(results), backend, query[:50])
                return results, detail
            if not notes or not notes[-1].startswith(backend):
                notes.append(f"{backend}: empty")

            # The library path is the one that gets throttled most often, and
            # DDG's own lite endpoint answers in one fast request — try it
            # before burning time on backoff + engine rotation.
            if i == 0:
                try:
                    results = await _ddg_html_fetch(
                        query, num_results, "https://lite.duckduckgo.com/lite/"
                    )
                except Exception as e:
                    results = []
                    notes.append(f"lite: {type(e).__name__}: {e}"[:200])
                if results:
                    logger.info("DDG lite fallback: %d results for '%s'", len(results), query[:50])
                    return results, "html fallback lite.duckduckgo.com; earlier: " + " | ".join(notes[:3])
                notes.append("lite: empty")

            if i < len(attempts) - 1:
                delay = _backoff_delay(i)
                logger.info("DDG attempt %d (%s) empty, retrying in %.1fs", i + 1, backend, delay)
                await asyncio.sleep(delay)

        for endpoint in ("https://html.duckduckgo.com/html/", "https://lite.duckduckgo.com/lite/"):
            host = urlparse(endpoint).netloc
            try:
                results = await _ddg_html_fetch(query, num_results, endpoint)
            except Exception as e:
                results = []
                notes.append(f"{host}: {type(e).__name__}: {e}"[:200])
            if results:
                logger.info("DDG html fallback: %d results (%s)", len(results), host)
                return results, f"html fallback {host}; earlier: " + " | ".join(notes[:4])
            notes.append(f"{host}: empty")

    logger.warning("DDG failed for '%s': %s", query[:50], " | ".join(notes))
    raise SourceError(" | ".join(notes)[:500])


async def _fetch_exa(
    query: str, num_results: int, api_key: str
) -> tuple[list[Tuple[str, str, str]], str]:
    """
    Exa Search API — neural web search aimed at LLMs.
    Needs EXA_API_KEY. Sign up at https://exa.ai/
    """
    client = await get_httpx_client()
    r = await client.post(
        "https://api.exa.ai/search",
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        json={
            "query": query,
            "numResults": min(num_results, 25),
            "type": "auto",
            "contents": {"highlights": {"numSentences": 2, "highlightsPerUrl": 1}},
        },
        timeout=25,
    )
    if r.status_code != 200:
        detail = f"HTTP {r.status_code}: {r.text[:150]}"
        logger.warning("Exa returned %s for '%s'", detail, query[:50])
        raise SourceError(detail)
    results: list[Tuple[str, str, str]] = []
    for item in r.json().get("results", []):
        url = item.get("url", "")
        if not url:
            continue
        snippet = " ".join(item.get("highlights") or []).strip()
        if not snippet:
            snippet = (item.get("text") or "")[:300]
        results.append((item.get("title") or url, url, snippet))
    logger.info("Exa: %d results for '%s'", len(results), query[:50])
    return results, "ok"


async def _fetch_brave(
    query: str, num_results: int, api_key: str
) -> tuple[list[Tuple[str, str, str]], str]:
    """
    Brave Search API.
    Free tier: 2,000 queries/month. Sign up at https://brave.com/search/api/
    Independent index — not Google or Bing — so it adds genuinely different results.
    """
    client = await get_httpx_client()
    detail = ""
    for attempt in range(2):
        r = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": api_key,
            },
            params={"q": query, "count": num_results, "search_lang": "en"},
            timeout=20,
        )
        if r.status_code == 200:
            results: list[Tuple[str, str, str]] = []
            for item in r.json().get("web", {}).get("results", []):
                url = item.get("url", "")
                if url:
                    results.append((item.get("title", ""), url, item.get("description", "")))
            logger.info("Brave: %d results for '%s'", len(results), query[:50])
            return results, detail or "ok"
        detail = f"HTTP {r.status_code}: {r.text[:150]}"
        if r.status_code in (429, 500, 502, 503, 504) and attempt == 0:
            await asyncio.sleep(1.5)
            continue
        break
    logger.warning("Brave failed for '%s': %s", query[:50], detail)
    raise SourceError(detail)


async def _fetch_tavily(
    query: str, num_results: int, api_key: str
) -> tuple[list[Tuple[str, str, str]], str]:
    """
    Tavily Search API.
    Free tier: 1,000 queries/month. Sign up at https://app.tavily.com/
    Built specifically for LLM/AI use — returns pre-filtered, clean results.
    """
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
        timeout=25,
    )
    if r.status_code != 200:
        detail = f"HTTP {r.status_code}: {r.text[:150]}"
        logger.warning("Tavily failed for '%s': %s", query[:50], detail)
        raise SourceError(detail)
    results: list[Tuple[str, str, str]] = []
    for item in r.json().get("results", []):
        url = item.get("url", "")
        if url:
            results.append((item.get("title", ""), url, item.get("content", "")))
    logger.info("Tavily: %d results for '%s'", len(results), query[:50])
    return results, "ok"


# ============================================================================
# Core Search Class
# ============================================================================

class SearchTool:
    def __init__(self, config: SearchConfig):
        self.config = config
        concurrency = min(max(config.llama_cpp_max_concurrent, 1), 100)
        self._llama_lock = asyncio.Semaphore(concurrency)
        # Per-source status of the most recent fetch — used for diagnostics.
        self.last_outcomes: list[SourceOutcome] = []

    # ------------------------------------------------------------------
    # Multi-source fetch
    # ------------------------------------------------------------------

    def outcome_dicts(self) -> list[dict[str, Any]]:
        return [o.as_dict() for o in self.last_outcomes]

    async def fetch_all_sources(self, query: str) -> list[Tuple[str, str, str]]:
        """Fetch from all configured sources, deduplicate by URL, remember status."""
        merged, outcomes = await self.fetch_all_sources_detailed(query)
        self.last_outcomes = outcomes
        return merged

    async def fetch_all_sources_detailed(
        self, query: str
    ) -> tuple[list[Tuple[str, str, str]], list[SourceOutcome]]:
        """
        Fetch from all configured sources concurrently, deduplicate by URL.
        DuckDuckGo always runs; Exa/Brave/Tavily run if their key is set.
        A source failure never breaks the others — each is isolated and its
        outcome (count, error, latency) is recorded for the caller.
        """
        num = self.config.num_results_per_source
        started = time.monotonic()

        specs: list[tuple[str, Any]] = [
            ("duckduckgo", _fetch_duckduckgo(query, num, self.config))
        ]
        skipped: list[SourceOutcome] = []
        optional = (
            ("exa", self.config.exa_api_key, "EXA_API_KEY"),
            ("brave", self.config.brave_api_key, "BRAVE_API_KEY"),
            ("tavily", self.config.tavily_api_key, "TAVILY_API_KEY"),
        )
        for name, key, env_name in optional:
            if not key:
                skipped.append(
                    SourceOutcome(name=name, skipped=True, detail=f"{env_name} not set")
                )
            elif name == "exa":
                specs.append((name, _fetch_exa(query, num, key)))
            elif name == "brave":
                specs.append((name, _fetch_brave(query, num, key)))
            else:
                specs.append((name, _fetch_tavily(query, num, key)))

        timed = await asyncio.gather(*(_timed_source(name, coro) for name, coro in specs))

        seen: set[str] = set()
        merged: list[Tuple[str, str, str]] = []
        outcomes: list[SourceOutcome] = []
        for outcome, results in timed:
            outcomes.append(outcome)
            for title, url, snippet in results:
                if url and url not in seen:
                    seen.add(url)
                    merged.append((title, url, snippet))
        outcomes.extend(skipped)
        outcomes.sort(key=lambda o: SOURCE_ORDER.index(o.name) if o.name in SOURCE_ORDER else 99)

        elapsed_ms = int((time.monotonic() - started) * 1000)
        logger.info(
            "fetch_all_sources: %d unique results for '%s' in %d ms [%s]",
            len(merged),
            query[:50],
            elapsed_ms,
            ", ".join(f"{o.name}={o.count}{'' if o.ok else '!'}" for o in outcomes),
        )
        _log_search_record(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": "fetch_all_sources",
                "query": query,
                "total_unique": len(merged),
                "duration_ms": elapsed_ms,
                "sources": [o.as_dict() for o in outcomes],
            }
        )
        return merged, outcomes

    # ------------------------------------------------------------------
    # Diagnostics text
    # ------------------------------------------------------------------

    def diagnostics_text(self, query: str) -> str:
        """Human/model readable explanation of why a search came back empty."""
        lines = [f'No search results for "{query}".']
        if self.last_outcomes:
            lines.append("Source diagnostics:")
            lines.extend(o.render() for o in self.last_outcomes)

        failures = [o for o in self.last_outcomes if not o.ok and not o.skipped]
        details = " ".join(o.detail for o in failures)
        hints: list[str] = []
        if any(o.skipped for o in self.last_outcomes):
            hints.append(
                "Set EXA_API_KEY / BRAVE_API_KEY / TAVILY_API_KEY in the environment "
                "or in a .env file next to server.py to add independent sources."
            )
        if "401" in details or "403" in details or "invalid" in details.lower():
            hints.append("A source rejected its API key (401/403) — verify the key value.")
        if "429" in details:
            hints.append("A source is rate-limited (429) — retry shortly or use other sources.")
        if not hints:
            hints.append("All sources answered but returned nothing; try a shorter or reworded query.")
        lines.append("Hints:")
        lines.extend(f"  - {h}" for h in hints)
        return "\n".join(lines)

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
                raw_bytes: bytes | None = None
                content_type = ""
                fetch_errors: list[str] = []
                ext = _get_url_extension(url)

                # Attempt 1: scrapling Fetcher
                try:
                    def _fetch_scrapling():
                        return Fetcher.get(url, timeout=30, max_redirects=10, retries=2)

                    response = await self._run_sync(_fetch_scrapling)
                    if response.status == 200:
                        raw_bytes = response.body  # bytes
                        content_type = _header_content_type(getattr(response, "headers", {}))
                except Exception as e:
                    fetch_errors.append(f"scrapling: {e}")

                # Attempt 2: httpx fallback
                if raw_bytes is None:
                    try:
                        client = await get_httpx_client()
                        r = await client.get(url, headers=_random_headers(), timeout=30, follow_redirects=True)
                        if r.status_code == 200:
                            raw_bytes = r.content
                            content_type = _header_content_type(r.headers)
                    except Exception as e:
                        fetch_errors.append(f"httpx: {e}")

                if not raw_bytes:
                    logger.debug("All fetch attempts failed for %s: %s", url, "; ".join(fetch_errors))
                    return ""

                # PDF branch
                if _is_pdf(content_type, ext):
                    pdf_text = _extract_pdf_text(raw_bytes)
                    if not pdf_text or len(pdf_text.strip()) < 20:
                        return ""  # caller falls back to snippet
                    return pdf_text[: self.config.max_content_length]

                # Text-file bypass (js/ts/md/json/csv/txt etc.)
                if _is_text_like(content_type, ext):
                    try:
                        text = raw_bytes.decode("utf-8", errors="replace")
                    except Exception:
                        text = raw_bytes.decode("latin-1", errors="replace")
                    if not text.strip():
                        return ""
                    return text[: self.config.max_content_length]

                # Binary guard — don't waste trafilatura on binaries, fall back to snippet
                if content_type:
                    ct_low = content_type.lower().split(";")[0].strip()
                    if ct_low.startswith("image/") or ct_low.startswith("video/") or ct_low.startswith("audio/"):
                        return ""
                    if ct_low in {
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        "application/vnd.ms-excel",
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        "application/msword",
                        "application/zip", "application/octet-stream",
                    }:
                        return ""
                if ext in {"xlsx", "xls", "docx", "doc", "pptx", "ppt", "zip", "gz", "tar", "rar", "7z", "png", "jpg", "jpeg", "gif", "webp", "mp4", "mp3"}:
                    return ""

                # HTML path
                try:
                    html_str = raw_bytes.decode("utf-8", errors="replace")
                except Exception:
                    html_str = raw_bytes.decode("latin-1", errors="replace")

                extracted = trafilatura.extract(
                    html_str,
                    url=url,
                    include_tables=True,
                    include_comments=False,
                    favor_precision=False,
                    include_links=True,
                    output_format="txt",
                )

                if not extracted or len(extracted.strip()) < 50:
                    stripped = re.sub(r"<[^>]+>", " ", html_str)
                    stripped = re.sub(r"\s+", " ", stripped).strip()
                    if len(stripped) > 100:
                        return stripped[: self.config.max_content_length]
                    return ""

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
                *[self.fetch_all_sources_detailed(q) for q in search_queries],
                return_exceptions=True,
            )
            merged_outcomes: dict[str, SourceOutcome] = {}
            for res in results_sets:
                if isinstance(res, Exception):
                    logger.warning("Fetch task raised: %s", res)
                    continue
                batch, outcomes = res
                for outcome in outcomes:
                    prev = merged_outcomes.get(outcome.name)
                    if prev is None:
                        merged_outcomes[outcome.name] = SourceOutcome(**outcome.as_dict())
                    else:
                        prev.count += outcome.count
                        prev.elapsed_ms = max(prev.elapsed_ms, outcome.elapsed_ms)
                        if not outcome.ok:
                            prev.ok = False
                            prev.detail = outcome.detail
                for title, url, snippet in batch:
                    if url not in seen_urls:
                        seen_urls.add(url)
                        all_results.append((title, url, snippet))

            self.last_outcomes = sorted(
                merged_outcomes.values(),
                key=lambda o: SOURCE_ORDER.index(o.name) if o.name in SOURCE_ORDER else 99,
            )
            logger.info("Total unique results: %d", len(all_results))

            if not all_results:
                msg = self.diagnostics_text(original_queries[0])
                _log_search_record(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "event": "search",
                        "query": original_queries[0],
                        "result": "no_results",
                        "sources": self.outcome_dicts(),
                    }
                )
                return {
                    "sources": [],
                    "content": msg,
                    "compact_output": msg,
                    "source_indices": [],
                    "diagnostics": self.outcome_dicts(),
                }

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
                counts = ", ".join(f"{o.name}={o.count}" for o in self.last_outcomes)
                msg = f"No content could be extracted. Result counts per source: {counts}."
                logger.warning("No extractable content for '%s' (%s)", original_queries[0], counts)
                return {
                    "sources": [],
                    "content": msg,
                    "compact_output": msg,
                    "source_indices": [],
                    "diagnostics": self.outcome_dicts(),
                }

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