"""Small, polite helpers for the Gaia ESA Archive (anonymous).

- one request at a time (module lock plus a minimum interval between requests),
- retries with exponential backoff on network errors, HTTP 429 and 5xx,
- generic User-Agent ``research-probe/0.1``,
- every response can be recorded as a manifest line
  (url, bytes, Last-Modified, sha256, utc) in a TSV file.

Facts used (docs/DATA.md): TAP sync caps silently at 50,000 rows; anonymous
DataLink takes at most 50 sources per call; EPOCH_PHOTOMETRY with FORMAT=csv
fails (HTTP 500), FORMAT=votable with DATAMODEL_GAIA works.

Only stdlib networking (urllib) is used.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

USER_AGENT = "research-probe/0.1"
TAP_URL = "https://gea.esac.esa.int/tap-server/tap"
DATALINK_DATA_URL = "https://gea.esac.esa.int/data-server/data"
TAP_ROW_CAP = 50_000
DATALINK_MAX_IDS = 50
RELEASE_PREFIX = "Gaia DR4"

MANIFEST_HEADER = "url\tbytes\tlast_modified\tsha256\tutc\n"

_lock = threading.Lock()
_last_request_end = 0.0


@dataclass
class Response:
    url: str                    # request description written to the manifest
    status: int
    content: bytes
    headers: dict = field(default_factory=dict)

    @property
    def last_modified(self) -> str:
        return self.headers.get("Last-Modified", "")


class ArchiveError(RuntimeError):
    pass


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def request(url: str, data: dict | None = None, *, timeout: float = 900.0,
            retries: int = 5, backoff: float = 15.0, min_interval: float = 2.0,
            describe: str | None = None, _opener=None) -> Response:
    """GET (data None) or form POST, serialised and retried.

    Retries on URLError/timeouts, HTTP 429 and 5xx with waits backoff, 2*backoff, ...
    Other HTTP errors raise ArchiveError at once.
    """
    global _last_request_end
    body = urllib.parse.urlencode(data).encode("utf-8") if data is not None else None
    desc = describe or url
    opener = _opener or urllib.request.urlopen
    last_err = None
    with _lock:
        for attempt in range(retries + 1):
            wait = min_interval - (time.monotonic() - _last_request_end)
            if wait > 0:
                time.sleep(wait)
            req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
            try:
                with opener(req, timeout=timeout) as r:
                    content = r.read()
                    resp = Response(desc, getattr(r, "status", 200), content, dict(r.headers.items()))
                _last_request_end = time.monotonic()
                return resp
            except urllib.error.HTTPError as e:
                _last_request_end = time.monotonic()
                msg = e.read()[:500] if hasattr(e, "read") else b""
                if e.code == 429 or e.code >= 500:
                    last_err = ArchiveError(f"HTTP {e.code}: {msg!r}")
                else:
                    raise ArchiveError(f"HTTP {e.code}: {msg!r}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                _last_request_end = time.monotonic()
                last_err = ArchiveError(f"network error: {e}")
            if attempt < retries:
                time.sleep(backoff * 2**attempt)
    raise last_err


# ------------------------------------------------------------- bulk streaming
class DownloadError(RuntimeError):
    """A failed transfer: status other than 200, or a body length differing from
    Content-Length."""


def stream_body(url: str, write, *, opener, timeout: float, chunk_bytes: int,
                clock=time.perf_counter, before_read=None, account=None) -> dict:
    """Stream the body of ``url`` to ``write`` in reads of at most ``chunk_bytes``, timed
    from the request to the last byte written (shared by the F3 run loop and the pool's
    fetch_reduce entry point).

    ``before_read(n)`` is called with the bytes received so far before every read and may
    raise to stop the transfer. ``account(k)`` is called once, in a ``finally``, with the
    bytes received plus a full chunk if a read was in progress when an error occurred
    (upper bound: a failed read may have received bytes it does not report).
    Raises DownloadError on a status other than 200 or a body length differing from
    Content-Length; any other error of the opener or a read passes through."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    n = 0
    pending = 0  # a full chunk is charged while a read is in progress
    t0 = clock()
    try:
        with opener(req, timeout=timeout) as resp:
            if int(getattr(resp, "status", 200)) != 200:
                raise DownloadError("status other than 200")
            headers = {k.lower(): v for k, v in resp.headers.items()}
            while True:
                if before_read is not None:
                    before_read(n)
                pending = chunk_bytes
                b = resp.read(chunk_bytes)
                pending = 0
                if not b:
                    break
                n += len(b)
                write(b)
        t1 = clock()
    finally:
        if account is not None:
            account(n + pending)
    clen = headers.get("content-length", "")
    if clen.isdigit() and int(clen) != n:
        raise DownloadError("body length differs from Content-Length")
    return {"bytes": n, "seconds": t1 - t0, "t0": t0, "t1": t1,
            "last_modified": headers.get("last-modified", ""),
            "content_length": int(clen) if clen.isdigit() else None}


# --------------------------------------------------------------------- manifest
def write_manifest_line(manifest_path: str, url: str, content: bytes,
                        last_modified: str = "", utc: str | None = None) -> str:
    """Append one manifest line (url, bytes, Last-Modified, sha256, utc); returns sha256."""
    sha = hashlib.sha256(content).hexdigest()
    clean_url = " ".join(str(url).split())          # no tabs/newlines inside a field
    line = "\t".join([clean_url, str(len(content)), last_modified or "", sha, utc or _utc_now()])
    d = os.path.dirname(os.path.abspath(manifest_path))
    os.makedirs(d, exist_ok=True)
    new = not os.path.exists(manifest_path) or os.path.getsize(manifest_path) == 0
    with open(manifest_path, "a", encoding="utf-8", newline="\n") as f:
        if new:
            f.write(MANIFEST_HEADER)
        f.write(line + "\n")
    return sha


def record(resp: Response, manifest_path: str) -> str:
    return write_manifest_line(manifest_path, resp.url, resp.content, resp.last_modified)


# -------------------------------------------------------------------------- TAP
def tap_sync_raw(query: str, *, maxrec: int | None = None, **kw) -> Response:
    data = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    if maxrec is not None:
        data["MAXREC"] = str(maxrec)
    return request(TAP_URL + "/sync", data=data,
                   describe=f"POST {TAP_URL}/sync QUERY={query}", **kw)


class TapFormatError(ArchiveError):
    """A TAP response body that is not the expected CSV table."""


def parse_tap_csv(content: bytes, expected_cols=None):
    """Parse a TAP CSV body.

    With ``expected_cols`` (list of names) the body must start with exactly that header
    line; anything else (empty body, HTML or VOTable error page, other columns) raises
    TapFormatError, so a faulty response can never be read as an empty result.
    A body with no data rows is a valid empty result only if it is exactly the header
    line followed by one line end (a header without line end may be truncated; blank or
    other trailing lines are not a CSV the server writes): otherwise TapFormatError.
    Response-level checks for empty results are in ``check_empty_tap_response``.
    """
    import pandas as pd
    if expected_cols is None:
        if not content.strip():
            return pd.DataFrame()
        return pd.read_csv(io.BytesIO(content))
    body = content.lstrip(b"\xef\xbb\xbf")
    first, sep, rest = body.partition(b"\n")
    first = first.strip()
    got = [c.strip().strip('"') for c in first.decode("utf-8", "replace").split(",")]
    if got != list(expected_cols):
        raise TapFormatError(f"TAP response without the expected CSV header {list(expected_cols)} "
                             f"({len(content)} bytes, first line {first[:120]!r})")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:                      # malformed body after a good header
        raise TapFormatError(f"TAP CSV body not parseable: {e}") from e
    if list(df.columns) != list(expected_cols):
        raise TapFormatError(f"TAP CSV columns {list(df.columns)} != {list(expected_cols)}")
    if len(df) == 0 and (sep != b"\n" or rest != b""):
        raise TapFormatError(f"header-only TAP response is not well formed ({len(content)} bytes: "
                             f"{'no line end after the header' if not sep else 'trailing content'})")
    return df


def check_empty_tap_response(resp: Response) -> None:
    """For a TAP reply that parsed to zero rows: raise TapFormatError unless the response
    itself is well formed (HTTP 200 and no HTML/XML content type), so an error page or a
    cut-off reply is never taken for an empty result."""
    if int(resp.status) != 200:
        raise TapFormatError(f"header-only TAP response with HTTP status {resp.status}")
    ctype = ""
    for k, v in (resp.headers or {}).items():
        if k.lower() == "content-type":
            ctype = str(v).lower()
    if "html" in ctype or "xml" in ctype:
        raise TapFormatError(f"header-only TAP response with content type {ctype!r}")


# tables and columns of the archive that are computed from the light curves
DERIVED = re.compile(r"\bvari_\w+|all_source_flags|all_source_photometry|alert|phot_variable", re.I)


def tap_sync(query: str, *, maxrec: int | None = None, manifest_path: str | None = None,
             **kw) -> tuple["pd.DataFrame", Response, bool]:
    """Run a sync ADQL query. Returns (DataFrame, Response, capped).

    ``capped`` is True when the row count reached the TAP row cap (50,000, enforced
    silently by the server), i.e. the result may be incomplete.

    A query on values derived from light curves must return ``source_id``; sources of the test
    files of the sample are refused (``testlock``).
    """
    derived = DERIVED.search(query)
    resp = tap_sync_raw(query, maxrec=maxrec, **kw)
    if manifest_path:
        record(resp, manifest_path)
    df = parse_tap_csv(resp.content)
    if derived:
        from . import testlock
        if "source_id" not in df.columns:
            raise ValueError(f"{derived.group()}: derived from light curves, the query must return source_id")
        testlock.require_open_ids(df["source_id"])
    cap = TAP_ROW_CAP if maxrec is None else min(maxrec, TAP_ROW_CAP)
    return df, resp, len(df) >= cap


# --------------------------------------------------------------------- DataLink
def datalink_epoch_url(source_ids) -> str:
    ids = [int(s) for s in source_ids]
    if not 1 <= len(ids) <= DATALINK_MAX_IDS:
        raise ValueError(f"DataLink anonymous calls take 1..{DATALINK_MAX_IDS} ids, got {len(ids)}")
    # same literal form as the working phase-0 probe ('+' = space in the query string)
    id_part = ",".join("Gaia+DR4+" + str(s) for s in ids)
    return (f"{DATALINK_DATA_URL}?ID={id_part}&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY"
            f"&DATA_STRUCTURE=DATAMODEL_GAIA&FORMAT=votable")


def datalink_epoch(source_ids, *, manifest_path: str | None = None, **kw) -> Response:
    """Fetch EPOCH_PHOTOMETRY (VOTable, DATAMODEL_GAIA) for <=50 sources.

    The raw bytes are returned in memory only; callers decide what reaches disk. Sources of the
    test files of the sample are refused (``testlock``).
    """
    from . import testlock
    source_ids = [int(s) for s in source_ids]
    testlock.require_open_ids(source_ids)
    url = datalink_epoch_url(source_ids)
    resp = request(url, data=None, **kw)
    if manifest_path:
        record(resp, manifest_path)
    return resp
