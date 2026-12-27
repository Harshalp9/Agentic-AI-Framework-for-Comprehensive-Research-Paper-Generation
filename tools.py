import json
import os
import random
import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain.tools import tool

if os.getenv("PAPERFORGE_MCP_SERVER") != "1":
    load_dotenv()

SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")


_MIN_INTERVAL = float(
    os.getenv(
        "SEMANTIC_SCHOLAR_MIN_INTERVAL",
        "3.0" if SEMANTIC_SCHOLAR_API_KEY else "10.0",
    )
)
_rate_lock = threading.Lock()
_last_call_at = 0.0
_arxiv_rate_lock = threading.Lock()
_arxiv_last_call_at = 0.0


def _throttle() -> None:
    global _last_call_at
    with _rate_lock:
        wait = _last_call_at + _MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call_at = time.monotonic()



# RETRY WITH BACKOFF ON 429 / 500

_MAX_RETRIES = 5
_BASE_BACKOFF = 8.0  # seconds


def _request_with_retry(url: str, params: dict, headers: dict) -> requests.Response:
    """
    GET with retry-with-backoff on 429 (rate limited) and 500 (Semantic
    Scholar's docs note this fires almost as often as 429 under load).
    Honors a Retry-After header when the server sends one. Backoff includes
    random jitter so multiple parallel callers hitting 429 together don't
    retry in lockstep and re-collide.

    400s are NOT retried (they're not transient), but the response body is
    logged so a bad param or an exhausted shared-pool rejection is visible
    instead of just "400 Client Error: Bad Request" with no context.
    """
    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        _throttle()
        try:
            response = requests.get(url, params=params, headers=headers, timeout=10)
        except requests.RequestException as e:
            last_exc = e
            if attempt == _MAX_RETRIES:
                raise
            delay = _BASE_BACKOFF * (2 ** (attempt - 1)) + random.uniform(0, 2)
            time.sleep(delay)
            continue

        if response.status_code in (429, 500):
            if attempt == _MAX_RETRIES:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After")
            delay = (
                float(retry_after)
                if retry_after
                else _BASE_BACKOFF * (2 ** (attempt - 1)) + random.uniform(0, 2)
            )
            print(
                f"[search_semantic_scholar] {response.status_code} on attempt "
                f"{attempt}/{_MAX_RETRIES} — retrying in {delay:.1f}s"
            )
            time.sleep(delay)
            continue

        if response.status_code == 400:
            print(f"[search_semantic_scholar] 400 body: {response.text[:500]}")

        response.raise_for_status()
        return response

    if last_exc:
        raise last_exc
    raise RuntimeError("Semantic Scholar request failed after all retries.")


@tool
def search_semantic_scholar(query: str) -> str:
    """
    Search Semantic Scholar for relevant academic research papers.
    Returns a JSON object containing verifiable paper metadata. The JSON shape
    is deliberately preserved for the collector in paper.py; prose summaries
    cannot be safely turned into citations.
    """

    if os.getenv("PAPERFORGE_MCP_SERVER") != "1" and os.getenv("PAPERFORGE_MCP_ENABLED", "true").lower() in {"1", "true", "yes"}:
        try:
            from mcp_client import call_tool_sync

            return call_tool_sync("literature", "search_semantic_scholar", {"query": query})
        except Exception as error:  # Preserve the established direct-HTTP fallback.
            print(f"Semantic Scholar MCP unavailable; using the HTTP client: {type(error).__name__}")

    url = "https://api.semanticscholar.org/graph/v1/paper/search"

    params = {
        "query": query,
        # Ten results per query gives the collector enough headroom to reach
        # the 15-source target after duplicates are removed across searches.
        "limit": 10,
        "fields": (
            "paperId,title,authors,abstract,year,url,externalIds,venue,"
            "publicationVenue,journal,publicationDate,"
            "citationCount,referenceCount,fieldsOfStudy,openAccessPdf"
        ),
    }

    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY

    try:
        response = _request_with_retry(url, params, headers)
        data = response.json()
        # Return original API fields instead of a lossy text rendering. This
        # lets the literature collector deduplicate by paperId/DOI and lets
        # the exporter produce real IEEE reference entries.
        return json.dumps({"data": data.get("data", [])}, ensure_ascii=False)

    except requests.RequestException as error:
        note = (
            " Consider requesting a free Semantic Scholar API key "
            "(https://www.semanticscholar.org/product/api#api-key-form) — "
            "unauthenticated search shares a very small global rate-limit "
            "pool, while a key gives you a dedicated 1 request/second."
            if not SEMANTIC_SCHOLAR_API_KEY
            else ""
        )
        return json.dumps(
            {"data": [], "error": f"Semantic Scholar search failed: {error}.{note}"}
        )


@tool
def search_arxiv(query: str) -> str:
    """Search arXiv for research papers and return citation-ready metadata as JSON.

    The result shape is compatible with the literature collector in paper.py.
    Each record includes title, authors, abstract, year, arXiv identifier, DOI
    when supplied, and a stable abstract-page URL.
    """
    if os.getenv("PAPERFORGE_MCP_SERVER") != "1" and os.getenv("PAPERFORGE_MCP_ENABLED", "true").lower() in {"1", "true", "yes"}:
        try:
            from mcp_client import call_tool_sync

            return call_tool_sync("literature", "search_arxiv", {"query": query})
        except Exception as error:  # Preserve the established direct-HTTP fallback.
            print(f"arXiv MCP unavailable; using the HTTP client: {type(error).__name__}")

    global _arxiv_last_call_at
    query = (query or "").strip()
    if not query:
        return json.dumps({"data": [], "error": "An arXiv search query is required."})

    # arXiv asks API clients to leave at least three seconds between requests.
    with _arxiv_rate_lock:
        wait = _arxiv_last_call_at + 3.0 - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _arxiv_last_call_at = time.monotonic()

    atom_ns = "http://www.w3.org/2005/Atom"
    arxiv_ns = "http://arxiv.org/schemas/atom"
    namespaces = {"atom": atom_ns, "arxiv": arxiv_ns}
    safe_query = query[:250].replace('"', "")
    search_expression = f'all:"{safe_query}"'
    try:
        response = requests.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": search_expression, "start": 0, "max_results": 10, "sortBy": "relevance"},
            headers={"User-Agent": "PaperForgeAI/1.0 (research literature search)"},
            timeout=20,
        )
        response.raise_for_status()
        feed = ET.fromstring(response.content)
        papers = []
        for entry in feed.findall("atom:entry", namespaces):
            entry_url = (entry.findtext("atom:id", default="", namespaces=namespaces) or "").strip()
            arxiv_id = re.sub(r"v\d+$", "", entry_url.rsplit("/abs/", 1)[-1])
            published = (entry.findtext("atom:published", default="", namespaces=namespaces) or "").strip()
            doi = (entry.findtext("arxiv:doi", default="", namespaces=namespaces) or "").strip()
            journal_ref = (entry.findtext("arxiv:journal_ref", default="", namespaces=namespaces) or "").strip()
            papers.append({
                "paperId": arxiv_id,
                "title": " ".join((entry.findtext("atom:title", default="", namespaces=namespaces) or "").split()),
                "authors": [
                    (author.findtext("atom:name", default="", namespaces=namespaces) or "").strip()
                    for author in entry.findall("atom:author", namespaces)
                ],
                "abstract": " ".join((entry.findtext("atom:summary", default="", namespaces=namespaces) or "").split()),
                "year": published[:4],
                "doi": doi,
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else entry_url,
                "venue": journal_ref,
                "journal": {"name": journal_ref} if journal_ref else {},
                "publicationDate": published,
                "fieldsOfStudy": [
                    category.get("term", "") for category in entry.findall("atom:category", namespaces)
                    if category.get("term")
                ],
            })
        return json.dumps({"data": papers}, ensure_ascii=False)
    except (requests.RequestException, ET.ParseError, ValueError) as error:
        return json.dumps({"data": [], "error": f"arXiv search failed: {error}"}, ensure_ascii=False)


@tool
def generate_napkin_visual(content: str, context: str, output_path: str) -> str:
    """Create and download a Napkin AI visual from supplied system details.

    Requires NAPKIN_API_KEY. Returns a JSON object containing `ok` and either
    the downloaded file path or a non-sensitive error description.
    """
    if os.getenv("PAPERFORGE_MCP_SERVER") != "1" and os.getenv("PAPERFORGE_MCP_ENABLED", "true").lower() in {"1", "true", "yes"}:
        try:
            from mcp_client import call_tool_sync

            return call_tool_sync("writing", "generate_napkin_visual", {
                "content": content,
                "context": context,
                "output_path": output_path,
            })
        except Exception as error:  # Preserve the established direct-HTTP fallback.
            print(f"Napkin MCP unavailable; using the HTTP client: {type(error).__name__}")

    token = os.getenv("NAPKIN_API_KEY", "").strip()
    if not token:
        return json.dumps({"ok": False, "error": "NAPKIN_API_KEY is not configured."})
    if not content.strip():
        return json.dumps({"ok": False, "error": "Visual content is empty."})

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        response = requests.post(
            "https://api.napkin.ai/v1/visual",
            headers=headers,
            json={
                "format": "png",
                "content": content[:12000],
                "context": context[:3000],
                "number_of_visuals": 1,
                "orientation": "horizontal",
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        request_id = payload.get("request_id") or payload.get("id")
        if not request_id:
            return json.dumps({"ok": False, "error": "Napkin response omitted the request identifier."})

        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            status_response = requests.get(
                f"https://api.napkin.ai/v1/visual/{request_id}/status",
                headers=headers,
                timeout=20,
            )
            status_response.raise_for_status()
            status = status_response.json()
            if status.get("status") == "failed":
                return json.dumps({"ok": False, "error": "Napkin visual generation failed."})
            if status.get("status") == "completed":
                generated_files = status.get("generated_files") or []
                file_url = generated_files[0].get("url") if generated_files else None
                if not file_url:
                    return json.dumps({"ok": False, "error": "Napkin completed without a file URL."})
                image_response = requests.get(file_url, headers=headers, timeout=30)
                image_response.raise_for_status()
                target = Path(output_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(image_response.content)
                return json.dumps({"ok": True, "path": str(target)})
            time.sleep(3)

        return json.dumps({"ok": False, "error": "Napkin visual generation timed out."})
    except requests.RequestException as error:
        # Do not include request headers or credentials in the returned error.
        status_code = error.response.status_code if error.response is not None else None
        detail = f"Napkin API request failed (HTTP {status_code})." if status_code else "Napkin API request failed."
        return json.dumps({"ok": False, "error": detail})
    except (OSError, ValueError) as error:
        return json.dumps({"ok": False, "error": f"Could not save/read Napkin response: {error}"})
