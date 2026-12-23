from __future__ import annotations

import ast
import html
import http.client
import ipaddress
import json
import logging
import math
import os
import re
import select
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("sixeyes.research_tools")

USER_AGENT = "SixEyes-9B5.1-ResearchAgent/1.0 (+https://github.com/natedogshort-cloud/SixEyes_9B_prod)"
MAX_HTTP_BYTES = 512 * 1024  # 512 KB cap on any single fetched page/API response
HTTP_TIMEOUT_SEC = 10.0
MAX_REDIRECTS = 3

VALID_SOURCES = ("wiki", "arxiv", "search", "local", "python")

SOURCE_ALIAS_MAP: dict[str, str] = {
    "wikipedia": "wiki",
    "wiki": "wiki",
    "arxiv": "arxiv",
    "paper": "arxiv",
    "search": "search",
    "web": "search",
    "ddg": "search",
    "local": "local",
    "docs": "local",
    "python": "python",
    "py": "python",
    "code": "python",
}

# Pure math/algorithmic stdlib modules allowed in the verification sandbox.
# Every imported module is wrapped in a sanitized read-only proxy that strips
# submodules (e.g. sys, os) and underscore-prefixed internals.
ALLOWED_PYTHON_MODULES = frozenset(
    {
        "math",
        "cmath",
        "decimal",
        "fractions",
        "statistics",
        "itertools",
        "heapq",
        "bisect",
        "json",
        "string",
        "array",
        "numbers",
    }
)

FORBIDDEN_PYTHON_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "memoryview",
        "type",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "help",
        "exit",
        "quit",
    }
)

# Non-dunder attributes capable of frame/code/format sandbox traversal
FORBIDDEN_PYTHON_ATTRS = frozenset(
    {
        "format",
        "format_map",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
        "im_func",
        "im_self",
        "mro",
        "subclasses",
    }
)

MAX_PY_OUTPUT_BYTES = 32 * 1024  # 32 KB hard streaming cap per pipe (prevents parent RAM DoS)


@dataclass
class ToolResult:
    source: str  # "wiki" | "arxiv" | "search" | "local" | "python"
    query: str
    ok: bool
    title: str = ""
    evidence_text: str = ""
    urls: list[str] = field(default_factory=list)
    held_out_setup: Optional[str] = None
    held_out_target: Optional[str] = None
    python_exit_code: Optional[int] = None
    python_stdout: str = ""
    python_stderr: str = ""
    error: str = ""
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_global_ip(ip_str: str) -> bool:
    """Strictly require globally routable unicast IPs (blocks RFC1918, loopback, link-local, CGNAT 100.64/10, etc.)."""
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_global) and not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _resolve_and_validate_url(url: str) -> tuple[urllib.parse.ParseResult, str, int]:
    """Validate URL scheme/host and resolve a verified globally-routable IP (defeats CGNAT & DNS rebinding)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Blocked non-http(s) URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError(f"Blocked local hostname: {host!r}")
    port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    if not infos:
        raise ValueError(f"Failed to resolve host: {host!r}")
    verified_ip: Optional[str] = None
    for info in infos:
        ip_str = info[4][0]
        if not _is_global_ip(ip_str):
            raise ValueError(f"Blocked non-global IP {ip_str} for host {host!r}")
        if verified_ip is None:
            verified_ip = ip_str
    if verified_ip is None:
        raise ValueError(f"No valid IP resolved for {host!r}")
    return parsed, verified_ip, port


def _is_safe_public_url(url: str) -> bool:
    """Boolean SSRF check helper."""
    try:
        _resolve_and_validate_url(url)
        return True
    except Exception:
        return False


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connects directly to a pre-validated IP while preserving TLS SNI & hostname verification."""

    def __init__(self, host: str, port: int, *, pinned_ip: str, timeout: float, context: ssl.SSLContext) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Connects directly to a pre-validated IP without re-resolving DNS."""

    def __init__(self, host: str, port: int, *, pinned_ip: str, timeout: float) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)


def _http_get_text(url: str, timeout: float = HTTP_TIMEOUT_SEC, max_bytes: int = MAX_HTTP_BYTES) -> str:
    """
    Fetch bounded UTF-8 text over HTTPS/HTTP with:
    - Strict global-IP SSRF guard (blocks RFC1918, loopback, link-local, CGNAT 100.64.0.0/10, IPv4-mapped IPv6)
    - Pinned-IP connections (defeats DNS rebinding TOCTOU)
    - No proxy env-var bypass
    - Total monotonic wall-clock deadline across redirects and chunked reads (defeats slow-drip DoS)
    """
    deadline = time.monotonic() + float(timeout)
    cur_url = url
    ssl_ctx = ssl.create_default_context()

    for _ in range(MAX_REDIRECTS + 1):
        rem = deadline - time.monotonic()
        if rem <= 0.1:
            raise TimeoutError(f"HTTP request exceeded total wall-clock timeout ({timeout}s)")
        parsed, pinned_ip, port = _resolve_and_validate_url(cur_url)
        host = parsed.hostname or ""
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        conn: http.client.HTTPConnection
        if parsed.scheme == "https":
            conn = _PinnedHTTPSConnection(host, port, pinned_ip=pinned_ip, timeout=rem, context=ssl_ctx)
        else:
            conn = _PinnedHTTPConnection(host, port, pinned_ip=pinned_ip, timeout=rem)

        try:
            host_hdr = host if (port in (80, 443)) else f"{host}:{port}"
            conn.request(
                "GET",
                path,
                headers={
                    "Host": host_hdr,
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json, application/atom+xml, text/html, text/plain;q=0.9, */*;q=0.5",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if not loc:
                    raise ValueError(f"HTTP {resp.status} redirect missing Location header")
                cur_url = urllib.parse.urljoin(cur_url, loc)
                continue
            if resp.status < 200 or resp.status >= 300:
                raise urllib.error.HTTPError(cur_url, resp.status, resp.reason, resp.headers, None)

            chunks: list[bytes] = []
            total = 0
            while total < max_bytes:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"HTTP response read exceeded total timeout ({timeout}s)")
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.1, rem))
                chunk = resp.read(min(8192, max_bytes - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            charset = resp.headers.get_content_charset() or "utf-8"
            return b"".join(chunks).decode(charset, errors="replace")
        finally:
            try:
                conn.close()
            except Exception:
                pass
    raise ValueError(f"Too many HTTP redirects (> {MAX_REDIRECTS})")


def _split_setup_and_conclusion(text: str) -> tuple[Optional[str], Optional[str]]:
    """Split a paragraph/abstract into (setup, held_out_conclusion) for objective NLL prediction checks."""
    clean = " ".join((text or "").split())
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) >= 20]
    if len(sents) < 4:
        return None, None
    mid = max(2, len(sents) // 2)
    setup = " ".join(sents[:mid])
    target = " ".join(sents[mid:])
    if len(setup) < 80 or len(target) < 60:
        return None, None
    return setup[:700], target[:500]


def _truncate_clean(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars]
    last_dot = cut.rfind(". ")
    if last_dot > max_chars // 2:
        return cut[: last_dot + 1]
    return cut.rstrip() + "..."


# ---------------- 1. Wikipedia ----------------
def tool_wikipedia(query: str, max_chars: int = 1200) -> ToolResult:
    t0 = time.time()
    q = " ".join((query or "").strip().split())[:200]
    if not q:
        return ToolResult(source="wiki", query=q, ok=False, error="Empty Wikipedia query.")
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srlimit": 2,
                    "format": "json",
                    "utf8": 1,
                }
            )
        )
        sdata = json.loads(_http_get_text(search_url))
        hits = sdata.get("query", {}).get("search", [])
        if not hits:
            return ToolResult(
                source="wiki",
                query=q,
                ok=False,
                error=f"No Wikipedia articles matched '{q}'.",
                elapsed_sec=round(time.time() - t0, 2),
            )
        title = str(hits[0].get("title", "")).strip()
        extract_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "inprop": "url",
                    "explaintext": 1,
                    "exintro": 1,
                    "exchars": max(600, min(max_chars * 2, 2400)),
                    "titles": title,
                    "format": "json",
                    "utf8": 1,
                }
            )
        )
        edata = json.loads(_http_get_text(extract_url))
        pages = edata.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        extract = str(page.get("extract", "")).strip()
        fullurl = str(
            page.get("fullurl")
            or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        )
        if not fullurl.startswith(("http://", "https://")):
            fullurl = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        if not extract:
            snippet = re.sub(r"<[^>]+>", "", str(hits[0].get("snippet", "")))
            extract = html.unescape(snippet).strip()
        setup, target = _split_setup_and_conclusion(extract)
        ev = f"[Wikipedia: {title}]\n{_truncate_clean(extract, max_chars)}"
        return ToolResult(
            source="wiki",
            query=q,
            ok=bool(extract),
            title=title,
            evidence_text=ev,
            urls=[fullurl],
            held_out_setup=setup,
            held_out_target=target,
            elapsed_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        return ToolResult(
            source="wiki",
            query=q,
            ok=False,
            error=f"Wikipedia fetch failed: {exc}",
            elapsed_sec=round(time.time() - t0, 2),
        )


# ---------------- 2. arXiv ----------------
def _safe_parse_atom_xml(xml_text: str) -> ET.Element:
    """Reject DTD/ENTITY declarations in XML prolog before parsing Atom feed."""
    feed_idx = xml_text.lower().find("<feed")
    prolog = xml_text[:feed_idx] if feed_idx >= 0 else xml_text[:1024]
    prolog_up = prolog.upper()
    if "<!DOCTYPE" in prolog_up or "<!ENTITY" in prolog_up:
        raise ValueError("Rejected XML containing DOCTYPE/ENTITY declaration in prolog")
    return ET.fromstring(xml_text)


def tool_arxiv(query: str, max_chars: int = 1200) -> ToolResult:
    t0 = time.time()
    q = " ".join((query or "").strip().split())[:200]
    if not q:
        return ToolResult(source="arxiv", query=q, ok=False, error="Empty arXiv query.")
    try:
        terms = [t for t in re.findall(r"[A-Za-z0-9_-]{2,}", q)][:8]
        if not terms:
            return ToolResult(source="arxiv", query=q, ok=False, error="No searchable arXiv terms.")
        search_q = " AND ".join(f"all:{t}" for t in terms[:5])
        url = (
            "https://export.arxiv.org/api/query?"
            + urllib.parse.urlencode(
                {
                    "search_query": search_q,
                    "start": 0,
                    "max_results": 2,
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                }
            )
        )
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = _safe_parse_atom_xml(_http_get_text(url, timeout=12.0))
        entries = root.findall("atom:entry", ns)
        if not entries and len(terms) > 2:
            search_q2 = " OR ".join(f"all:{t}" for t in terms[:5])
            url2 = (
                "https://export.arxiv.org/api/query?"
                + urllib.parse.urlencode({"search_query": search_q2, "start": 0, "max_results": 2})
            )
            entries = _safe_parse_atom_xml(_http_get_text(url2, timeout=12.0)).findall("atom:entry", ns)

        if not entries:
            return ToolResult(
                source="arxiv",
                query=q,
                ok=False,
                error=f"No arXiv papers matched '{q}'.",
                elapsed_sec=round(time.time() - t0, 2),
            )

        blocks: list[str] = []
        urls: list[str] = []
        primary_title = ""
        primary_summary = ""
        per_paper_budget = max(450, max_chars // max(len(entries), 1))
        for idx, entry in enumerate(entries[:2]):
            title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
            summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
            published = (entry.findtext("atom:published", "", ns) or "")[:10]
            aid = (entry.findtext("atom:id", "", ns) or "").strip()
            authors = [
                " ".join((a.findtext("atom:name", "", ns) or "").split())
                for a in entry.findall("atom:author", ns)[:3]
            ]
            if idx == 0:
                primary_title = title
                primary_summary = summary
            if aid.startswith(("http://", "https://")):
                urls.append(aid)
            auth_str = ", ".join(authors) + (" et al." if len(entry.findall("atom:author", ns)) > 3 else "")
            blocks.append(
                f"[arXiv ({published}) {title} — {auth_str}]\n{_truncate_clean(summary, per_paper_budget)}"
            )

        setup, target = _split_setup_and_conclusion(primary_summary)
        return ToolResult(
            source="arxiv",
            query=q,
            ok=True,
            title=primary_title,
            evidence_text=_truncate_clean("\n\n".join(blocks), max_chars),
            urls=urls,
            held_out_setup=setup,
            held_out_target=target,
            elapsed_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        return ToolResult(
            source="arxiv",
            query=q,
            ok=False,
            error=f"arXiv fetch failed: {exc}",
            elapsed_sec=round(time.time() - t0, 2),
        )


# ---------------- 3. Live Web Search (DuckDuckGo HTML) ----------------
def tool_web_search(query: str, max_chars: int = 1200) -> ToolResult:
    t0 = time.time()
    q = " ".join((query or "").strip().split())[:200]
    if not q:
        return ToolResult(source="search", query=q, ok=False, error="Empty web search query.")
    try:
        url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q})
        body = _http_get_text(url, timeout=10.0)
        link_re = re.compile(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        snip_re = re.compile(
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>',
            re.IGNORECASE | re.DOTALL,
        )
        links = link_re.findall(body)
        snips = [a or b for a, b in snip_re.findall(body)]

        results: list[tuple[str, str, str]] = []
        for idx, (raw_href, raw_title) in enumerate(links[:4]):
            href = html.unescape(raw_href)
            if "uddg=" in href:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                if qs.get("uddg"):
                    href = qs["uddg"][0]
            if not href.startswith(("http://", "https://")):
                continue
            title = re.sub(r"<[^>]+>", "", html.unescape(raw_title)).strip()
            snip_raw = snips[idx] if idx < len(snips) else ""
            snip = re.sub(r"<[^>]+>", "", html.unescape(snip_raw)).strip()
            snip = " ".join(snip.split())
            if title and (snip or href):
                results.append((title, href, snip))

        if not results:
            return ToolResult(
                source="search",
                query=q,
                ok=False,
                error=f"No web search snippets extracted for '{q}'.",
                elapsed_sec=round(time.time() - t0, 2),
            )

        urls: list[str] = []
        chunks: list[str] = []
        for title, href, snip in results[:3]:
            urls.append(href)
            chunks.append(f"[Web: {title}] {snip}")
        joined = _truncate_clean("\n".join(chunks), max_chars)
        return ToolResult(
            source="search",
            query=q,
            ok=True,
            title=results[0][0],
            evidence_text=joined,
            urls=urls,
            elapsed_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        return ToolResult(
            source="search",
            query=q,
            ok=False,
            error=f"Web search failed: {exc}",
            elapsed_sec=round(time.time() - t0, 2),
        )


# ---------------- 4. Local Docs / Papers ----------------
_LOCAL_EXTS = {".md", ".txt", ".rst", ".tex", ".json", ".py", ".pdf"}
_MAX_LOCAL_FILE_BYTES = 2 * 1024 * 1024
_MAX_PDF_EXTRACTED_CHARS = 200_000
_MAX_LOCAL_SCAN_FILES = 200
_MAX_LOCAL_SCAN_SEC = 3.0

_LOCAL_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "what",
        "when", "where", "which", "how", "why", "does", "are", "was", "were",
        "have", "has", "can", "not", "all", "its", "their", "about", "between",
    }
)


def _walk_safe_local_files(root: Path, max_files: int) -> list[Path]:
    """Walk `root` without following symlinks, pruning hidden directories in-place."""
    found: list[Path] = []
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            p = Path(dirpath) / fname
            if p.is_symlink():
                continue
            if p.suffix.lower() not in _LOCAL_EXTS:
                continue
            try:
                rp = p.resolve()
                if not rp.is_file() or not rp.is_relative_to(root):
                    continue
                if rp.stat().st_size > _MAX_LOCAL_FILE_BYTES:
                    continue
                found.append(rp)
                if len(found) >= max_files:
                    return found
            except OSError:
                continue
    return found


def _read_local_file_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        for mod_name in ("pypdf", "PyPDF2"):
            try:
                mod = __import__(mod_name)
                reader = mod.PdfReader(str(path))
                pages: list[str] = []
                total_chars = 0
                for p in reader.pages[:25]:
                    txt = p.extract_text() or ""
                    pages.append(txt)
                    total_chars += len(txt)
                    if total_chars >= _MAX_PDF_EXTRACTED_CHARS:
                        break
                return "\n".join(pages)[:_MAX_PDF_EXTRACTED_CHARS]
            except Exception:
                continue
        return ""
    with open(path, "rb") as f:
        raw = f.read(_MAX_LOCAL_FILE_BYTES)
    return raw.decode("utf-8", errors="replace")


def list_local_docs(docs_dir: Path, max_files: int = 100) -> list[dict[str, Any]]:
    """List indexable files inside `docs_dir` safely (prunes hidden dirs & blocks symlink escapes)."""
    root = Path(docs_dir).resolve()
    files = _walk_safe_local_files(root, max_files=max_files)
    out: list[dict[str, Any]] = []
    for rp in files:
        try:
            st = rp.stat()
            out.append(
                {
                    "path": str(rp.relative_to(root)),
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": float(st.st_mtime),
                }
            )
        except OSError:
            continue
    return out


def tool_local_docs(query: str, docs_dir: Path, max_chars: int = 1200) -> ToolResult:
    t0 = time.time()
    deadline = time.monotonic() + _MAX_LOCAL_SCAN_SEC
    q = " ".join((query or "").strip().split())[:200]
    root = Path(docs_dir).resolve()
    if not root.is_dir():
        return ToolResult(
            source="local",
            query=q,
            ok=False,
            error=f"Local docs directory does not exist: {root}",
            elapsed_sec=round(time.time() - t0, 2),
        )
    all_terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", q)]
    terms = [t for t in all_terms if t not in _LOCAL_STOPWORDS] or all_terms
    if not terms:
        return ToolResult(source="local", query=q, ok=False, error="Empty local docs query.")

    candidates: list[tuple[float, str, str]] = []
    for rp in _walk_safe_local_files(root, max_files=_MAX_LOCAL_SCAN_FILES):
        if time.monotonic() > deadline:
            break
        try:
            text = _read_local_file_text(rp)
            if not text.strip():
                continue
            paragraphs = [blk.strip() for blk in re.split(r"\n\s*\n", text) if len(blk.strip()) >= 40]
            if not paragraphs:
                paragraphs = [text[:1000]]
            rel = str(rp.relative_to(root))
            for pidx, para in enumerate(paragraphs[:120]):
                low = para.lower()
                uniq_hits = sum(1 for t in set(terms) if t in low)
                if uniq_hits == 0:
                    continue
                tf_score = sum(min(5, low.count(t)) for t in set(terms))
                score = uniq_hits * 2.5 + math.log1p(tf_score)
                passage = para
                if len(passage) < 260 and pidx + 1 < len(paragraphs):
                    passage = passage + "\n" + paragraphs[pidx + 1]
                candidates.append((score, rel, passage))
        except Exception:
            continue

    if not candidates:
        return ToolResult(
            source="local",
            query=q,
            ok=False,
            error=f"No matching passages in local docs ({root}) for '{q}'.",
            elapsed_sec=round(time.time() - t0, 2),
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    top = candidates[:2]
    blocks = [f"[Local: {rel}]\n{_truncate_clean(para, max_chars // len(top))}" for _, rel, para in top]
    setup, target = _split_setup_and_conclusion(top[0][2])
    if setup is None and len(top) > 1:
        setup, target = _split_setup_and_conclusion(" ".join(para for _, _, para in top))
    return ToolResult(
        source="local",
        query=q,
        ok=True,
        title=top[0][1],
        evidence_text=_truncate_clean("\n\n".join(blocks), max_chars),
        urls=[f"local://{rel}" for _, rel, _ in top],
        held_out_setup=setup,
        held_out_target=target,
        elapsed_sec=round(time.time() - t0, 2),
    )


# ---------------- 5. Strictly Sandboxed Python Verification Runner ----------------
def _validate_python_ast(code: str) -> Optional[str]:
    """Static AST security check: allow pure math/algorithmic verification only."""
    if len(code) > 4000:
        return "Python snippet exceeds 4000-character safety limit."
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod not in ALLOWED_PYTHON_MODULES:
                    return f"Disallowed import: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return "Relative imports are disallowed."
            root_mod = (node.module or "").split(".", 1)[0]
            if root_mod not in ALLOWED_PYTHON_MODULES:
                return f"Disallowed import from: {node.module!r}"
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    return f"Disallowed import symbol: {alias.name!r}"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_PYTHON_NAMES or node.id.startswith("_"):
                return f"Disallowed identifier: {node.id!r}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_PYTHON_ATTRS:
                return f"Disallowed attribute access: {node.attr!r}"
    return None


def analyze_python_verification_quality(code: str) -> dict[str, bool]:
    """Check whether a Python snippet performs real computation/assertions rather than a trivial literal print."""
    clean = (code or "").strip()
    m = re.match(r"^```(?:python|py)?\s*\n([\s\S]*?)```$", clean, re.IGNORECASE)
    if m:
        clean = m.group(1).strip()
    try:
        tree = ast.parse(clean, mode="exec")
    except SyntaxError:
        return {"has_assert": False, "has_computation": False}

    has_assert = False
    has_computation = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            # Ignore trivial `assert True` / `assert 1`
            if not isinstance(node.test, ast.Constant):
                has_assert = True
        elif isinstance(node, (ast.BinOp, ast.Compare, ast.ListComp, ast.GeneratorExp, ast.For, ast.While, ast.FunctionDef)):
            has_computation = True
    return {"has_assert": has_assert, "has_computation": has_computation}


def _read_bounded_pipes(proc: subprocess.Popen[bytes], timeout_sec: float, max_bytes: int) -> tuple[int, str, str, bool]:
    """Read stdout/stderr incrementally with strict byte caps and process-group kill on timeout."""
    deadline = time.monotonic() + float(timeout_sec)
    out_buf = bytearray()
    err_buf = bytearray()
    timed_out = False
    assert proc.stdout is not None and proc.stderr is not None
    streams = {proc.stdout.fileno(): (proc.stdout, out_buf), proc.stderr.fileno(): (proc.stderr, err_buf)}
    open_fds = set(streams.keys())
    try:
        while open_fds:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                timed_out = True
                break
            rlist, _, _ = select.select(list(open_fds), [], [], min(0.1, rem))
            for fd in rlist:
                chunk = os.read(fd, 4096)
                if not chunk:
                    open_fds.discard(fd)
                    continue
                buf = streams[fd][1]
                if len(buf) < max_bytes:
                    buf.extend(chunk[: max_bytes - len(buf)])

        if timed_out:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
            return 124, out_buf.decode("utf-8", errors="replace"), f"Timed out after {timeout_sec}s", True

        rem = max(0.1, deadline - time.monotonic())
        try:
            rc = proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=1.0)
            return 124, out_buf.decode("utf-8", errors="replace"), f"Timed out after {timeout_sec}s", True

        return int(rc), out_buf.decode("utf-8", errors="replace"), err_buf.decode("utf-8", errors="replace"), False
    finally:
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except Exception:
                pass


def _build_child_sandbox_script(clean_code: str) -> str:
    """
    Child entrypoint executed in an isolated Python subprocess:
    1. Applies hard POSIX resource limits inside the child (no unsafe preexec_fn in multi-threaded parent).
    2. Wraps whitelisted pure-math stdlib modules in read-only proxies stripped of submodules & _internals.
    3. Scrubs runner module globals BEFORE executing user code so no frame walk can recover `builtins` or `os`.
    """
    return (
        "def _run_sandbox():\n"
        "    import builtins as _b\n"
        "    import os as _os\n"
        "    import types as _types\n"
        "    if _os.name == 'posix':\n"
        "        import resource as _res\n"
        "        def _cap(kind, limit):\n"
        "            soft, hard = _res.getrlimit(kind)\n"
        "            val = limit if hard < 0 else min(limit, hard)\n"
        "            _res.setrlimit(kind, (val, val))\n"
        "        _cap(_res.RLIMIT_CPU, 5)\n"
        "        _cap(_res.RLIMIT_FSIZE, 0)\n"
        "        try:\n"
        "            _cap(_res.RLIMIT_AS, 512 * 1024 * 1024)\n"
        "        except Exception:\n"
        "            pass\n"
        "        try:\n"
        "            _cap(_res.RLIMIT_NOFILE, 48)\n"
        "        except Exception:\n"
        "            pass\n"
        "        try:\n"
        "            _cap(_res.RLIMIT_NPROC, 1)\n"
        "        except Exception:\n"
        "            pass\n"
        "    _allowed = " + repr(sorted(ALLOWED_PYTHON_MODULES)) + "\n"
        "    _orig_import = _b.__import__\n"
        "    _cache = {}\n"
        "    for _mname in _allowed:\n"
        "        try:\n"
        "            _mod = _orig_import(_mname, None, None, (), 0)\n"
        "        except Exception:\n"
        "            continue\n"
        "        _safe_attrs = {}\n"
        "        for _k, _v in _mod.__dict__.items():\n"
        "            if _k.startswith('_') or isinstance(_v, _types.ModuleType):\n"
        "                continue\n"
        "            _safe_attrs[_k] = _v\n"
        "        _cache[_mname] = _types.SimpleNamespace(**_safe_attrs)\n"
        "    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "        if level != 0 or name not in _cache:\n"
        "            raise ImportError(f'Module {name!r} is blocked in sandbox')\n"
        "        return _cache[name]\n"
        "    _safe_builtins = {\n"
        "        k: getattr(_b, k) for k in (\n"
        "            'abs', 'all', 'any', 'bin', 'bool', 'bytes', 'callable', 'chr', 'complex',\n"
        "            'dict', 'divmod', 'enumerate', 'filter', 'float', 'frozenset',\n"
        "            'hash', 'hex', 'int', 'isinstance', 'issubclass', 'iter', 'len', 'list',\n"
        "            'map', 'max', 'min', 'next', 'oct', 'ord', 'pow', 'print', 'range', 'repr',\n"
        "            'reversed', 'round', 'set', 'slice', 'sorted', 'str', 'sum', 'tuple', 'zip',\n"
        "            'Exception', 'ValueError', 'TypeError', 'AssertionError', 'ZeroDivisionError',\n"
        "            'IndexError', 'KeyError', 'RuntimeError', 'StopIteration', 'ArithmeticError',\n"
        "        ) if hasattr(_b, k)\n"
        "    }\n"
        "    _safe_builtins['__import__'] = _safe_import\n"
        "    _code = _b.compile(" + repr(clean_code) + ", '<sandbox>', 'exec')\n"
        "    _exec = _b.exec\n"
        "    _g = {'__builtins__': _safe_builtins, '__name__': '__main__'}\n"
        "    del _b, _os, _types, _orig_import, _allowed\n"
        "    _exec(_code, _g)\n"
        "_run_sandbox()\n"
    )


def tool_python_sandbox(code: str, timeout_sec: float = 6.0, max_chars: int = 1200) -> ToolResult:
    t0 = time.time()
    clean = (code or "").strip()
    m = re.match(r"^```(?:python|py)?\s*\n([\s\S]*?)```$", clean, re.IGNORECASE)
    if m:
        clean = m.group(1).strip()
    if not clean:
        return ToolResult(source="python", query="", ok=False, error="Empty Python verification snippet.")

    ast_err = _validate_python_ast(clean)
    if ast_err is not None:
        return ToolResult(
            source="python",
            query=clean[:400],
            ok=False,
            python_exit_code=1,
            python_stderr=ast_err,
            error=f"Sandbox AST check blocked snippet: {ast_err}",
            elapsed_sec=round(time.time() - t0, 2),
        )

    runner_script = _build_child_sandbox_script(clean)
    env = {
        "PATH": "",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    try:
        with tempfile.TemporaryDirectory(prefix="sixeyes_py_") as tmpdir:
            cmd = [sys.executable, "-I", "-c", runner_script]
            # Opportunistically isolate network namespace via bubblewrap if available on host
            bwrap = shutil.which("bwrap")
            if bwrap:
                probe_cmd = [
                    bwrap,
                    "--unshare-net",
                    "--die-with-parent",
                    "--ro-bind", "/", "/",
                    "--bind", tmpdir, tmpdir,
                    "--chdir", tmpdir,
                    sys.executable, "-I", "-c", "pass",
                ]
                try:
                    pr = subprocess.run(probe_cmd, env=env, capture_output=True, timeout=2.0)
                    if pr.returncode == 0:
                        cmd = probe_cmd[:-1] + [runner_script]
                except Exception:
                    pass

            proc = subprocess.Popen(
                cmd,
                cwd=tmpdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            rc, raw_out, raw_err, timed_out = _read_bounded_pipes(
                proc, timeout_sec=timeout_sec, max_bytes=MAX_PY_OUTPUT_BYTES
            )

        stdout = raw_out.strip()[:2000]
        stderr = raw_err.strip()[:1000]
        ok = (rc == 0) and (not timed_out)
        ev_body = stdout if stdout else ("(executed cleanly with exit code 0)" if ok else stderr)
        ev = f"[Python Sandbox exit={rc}]\n{_truncate_clean(ev_body, max_chars)}"
        return ToolResult(
            source="python",
            query=clean[:400],
            ok=ok,
            title="Python Sandbox Verification",
            evidence_text=ev,
            urls=["sandbox://python"],
            python_exit_code=rc,
            python_stdout=stdout,
            python_stderr=stderr,
            error="" if ok else (stderr or f"Exited with code {rc}"),
            elapsed_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        return ToolResult(
            source="python",
            query=clean[:400],
            ok=False,
            python_exit_code=1,
            python_stderr=str(exc),
            error=f"Python sandbox error: {exc}",
            elapsed_sec=round(time.time() - t0, 2),
        )


def dispatch_research_tool(
    action_type: str,
    action_query: str,
    *,
    enabled_sources: list[str] | tuple[str, ...],
    local_docs_dir: Path,
    max_chars: int = 1200,
) -> ToolResult:
    """Execute one enabled research source safely, with clean fallback reporting."""
    src = (action_type or "").strip().lower()
    norm = SOURCE_ALIAS_MAP.get(src, src)
    enabled_set = {s.strip().lower() for s in enabled_sources}
    if norm not in VALID_SOURCES:
        return ToolResult(source=norm or "unknown", query=action_query, ok=False, error=f"Unknown tool: {action_type!r}")
    if norm not in enabled_set:
        return ToolResult(source=norm, query=action_query, ok=False, error=f"Source '{norm}' is disabled in config.")

    if norm == "wiki":
        return tool_wikipedia(action_query, max_chars=max_chars)
    if norm == "arxiv":
        return tool_arxiv(action_query, max_chars=max_chars)
    if norm == "search":
        return tool_web_search(action_query, max_chars=max_chars)
    if norm == "local":
        return tool_local_docs(action_query, docs_dir=local_docs_dir, max_chars=max_chars)
    return tool_python_sandbox(action_query, max_chars=max_chars)
