"""S0 file index of the Gaia DR4 epoch-photometry bulk archive, from Parquet footers only.

For every archive file the index holds: path, region, sector, file number, bytes (sizes
list, checked against the HTTP Content-Range total), md5 (``_MD5SUM.txt``), footer size
and sha256, rows, row groups, per row group rows and source_id min/max (column
statistics), file source_id min/max, level-8 cell min/max (cell = source_id // 2**43, as
in ``holdout``), the number of level-8 cells spanned, and how many cells of that span are
held out (a count only).

Only the Parquet footer is fetched (HTTP range requests on the tail of each file); data
pages are never requested. A server reply that ignores the range is closed unread.

Hold-out rule: held-out membership enters only as per-file counts. Nothing in this module
prints or returns held-out cell ids.

Region names encode nested HEALPix pixels: the first character is the base pixel
(0-9, A=10, B=11), each further character a base-4 child digit, so a name with k child
digits is the level-k pixel ``base * 4**k + int(digits, 4)``. A level-k pixel covers the
source_id range ``[p * 2**35 * 4**(12-k), (p+1) * 2**35 * 4**(12-k))``.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import threading
import time

import numpy as np

from .holdout import CELL_SHIFT, N_CELLS_L8, cell_is_held_out

BASE_URL = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
USER_AGENT = "research-probe/0.1"
L12_SHIFT = 2**35                      # source_id // 2**35 = HEALPix level-12 (nested)
MAGIC = b"PAR1"

_PATH_RE = re.compile(
    r"^data/region=(?P<region>[0-9AB][0-3]*)/sector_(?P<sector>\d{3})/"
    r"EpochPhotometry_(?P=region)_(?P=sector)_(?P<num>\d{3})\.parquet$")


# ------------------------------------------------------------------ text lists
def _norm(rel: str) -> str:
    rel = rel.strip()
    return rel[2:] if rel.startswith("./") else rel


def parse_sizes(text: str) -> dict[str, int]:
    """``_data_file_sizes.txt``: '<./path>\\t<bytes>' per line -> {path: bytes}."""
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        path, size = line.rsplit(None, 1)
        p = _norm(path)
        if p in out:
            raise ValueError(f"duplicate path in sizes list: {p}")
        out[p] = int(size)
    return out


def parse_md5(text: str) -> dict[str, str]:
    """``_MD5SUM.txt``: '<md5>  <./path>' per line -> {path: md5}."""
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        md5, path = line.split(None, 1)
        p = _norm(path.lstrip("*"))
        if not re.fullmatch(r"[0-9a-f]{32}", md5):
            raise ValueError(f"bad md5 line: {line[:80]!r}")
        if p in out:
            raise ValueError(f"duplicate path in md5 list: {p}")
        out[p] = md5
    return out


def parse_path(rel: str) -> tuple[str, int, int]:
    m = _PATH_RE.match(_norm(rel))
    if not m:
        raise ValueError(f"unexpected archive path: {rel}")
    return m["region"], int(m["sector"]), int(m["num"])


def region_pixel(region: str) -> tuple[int, int]:
    """Region name -> (HEALPix level, nested pixel index at that level)."""
    base = int(region[0], 16)
    if base > 11 or any(c not in "0123" for c in region[1:]):
        raise ValueError(f"bad region name {region!r}")
    k = len(region) - 1
    return k, base * 4**k + (int(region[1:], 4) if k else 0)


def region_sid_range(region: str) -> tuple[int, int]:
    """Half-open source_id range [lo, hi) covered by a region."""
    k, p = region_pixel(region)
    width = L12_SHIFT * 4**(12 - k)
    return p * width, (p + 1) * width


# ----------------------------------------------------------------- hold-out count
class HeldOutCounter:
    """Counts held-out level-8 cells in closed cell ranges; never exposes cell ids."""

    def __init__(self):
        flags = np.fromiter((cell_is_held_out(c) for c in range(N_CELLS_L8)),
                            dtype=bool, count=N_CELLS_L8)
        self._cum = np.concatenate([[0], np.cumsum(flags, dtype=np.int64)])

    def count(self, cell_lo: int, cell_hi: int) -> int:
        if cell_lo > cell_hi:
            return 0
        return int(self._cum[cell_hi + 1] - self._cum[cell_lo])

    @property
    def total(self) -> int:
        return int(self._cum[-1])


# ------------------------------------------------------------------- footer parse
def footer_length(tail8: bytes) -> int:
    if len(tail8) != 8 or tail8[4:] != MAGIC:
        raise ValueError("file does not end with a Parquet footer")
    return struct.unpack("<I", tail8[:4])[0]


def metadata_from_footer(footer: bytes):
    """pyarrow FileMetaData from the raw Thrift footer, without any data pages."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    buf = MAGIC + footer + struct.pack("<I", len(footer)) + MAGIC
    return pq.read_metadata(pa.BufferReader(buf))


def summarise_metadata(meta, column: str = "source_id") -> dict:
    """Row counts and source_id statistics per row group from FileMetaData."""
    names = [meta.schema.column(i).path for i in range(meta.num_columns)]
    if column not in names:
        raise ValueError(f"column {column!r} not in file schema")
    ci = names.index(column)
    rg_rows, rg_min, rg_max = [], [], []
    stats_ok = True
    for r in range(meta.num_row_groups):
        rg = meta.row_group(r)
        rg_rows.append(int(rg.num_rows))
        st = rg.column(ci).statistics
        if st is None or not st.has_min_max:
            stats_ok = False
            rg_min.append(None)
            rg_max.append(None)
        else:
            rg_min.append(int(st.min))
            rg_max.append(int(st.max))
    rec = {
        "num_rows": int(meta.num_rows),
        "num_row_groups": int(meta.num_row_groups),
        "rg_num_rows": rg_rows,
        "rg_sid_min": rg_min,
        "rg_sid_max": rg_max,
        "stats_ok": stats_ok,
        "created_by": meta.created_by or "",
        "num_columns": int(meta.num_columns),
    }
    known = [(a, b) for a, b, n in zip(rg_min, rg_max, rg_rows) if a is not None and n > 0]
    if stats_ok and known:
        rec["sid_min"] = min(a for a, _ in known)
        rec["sid_max"] = max(b for _, b in known)
    else:
        rec["sid_min"] = None
        rec["sid_max"] = None
    return rec


def add_cells(rec: dict, counter: HeldOutCounter) -> dict:
    """Level-8 cell span and its held-out count (count only)."""
    if rec.get("sid_min") is None:
        rec.update(cell_min=None, cell_max=None, n_cells=0, n_heldout_cells=0)
        return rec
    lo, hi = rec["sid_min"] // CELL_SHIFT, rec["sid_max"] // CELL_SHIFT
    if not (0 <= lo <= hi < N_CELLS_L8):
        raise ValueError("source_id statistics outside the valid range")
    rec.update(cell_min=int(lo), cell_max=int(hi), n_cells=int(hi - lo + 1),
               n_heldout_cells=counter.count(lo, hi))
    return rec


# -------------------------------------------------------------------- HTTP fetch
class FetchError(RuntimeError):
    pass


_tls = threading.local()


def _session():
    import requests
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        _tls.s = s
    return s


def _range_get(url: str, rng: str, retries: int = 6, backoff: float = 2.0,
               timeout: float = 60.0) -> tuple[bytes, dict]:
    """GET with a Range header; only HTTP 206 is accepted (a 200 is closed unread)."""
    import requests
    last = None
    for attempt in range(retries + 1):
        try:
            with _session().get(url, headers={"Range": rng}, stream=True, timeout=timeout) as r:
                if r.status_code == 206:
                    body = r.raw.read(decode_content=False)
                    return body, dict(r.headers)
                if r.status_code == 200:
                    raise FetchError("server ignored the range request (HTTP 200); not read")
                if r.status_code == 429 or r.status_code >= 500:
                    last = FetchError(f"HTTP {r.status_code}")
                else:
                    raise FetchError(f"HTTP {r.status_code}")
        except requests.RequestException as e:
            last = FetchError(f"network error: {e}")
        if attempt < retries:
            time.sleep(backoff * 2**attempt)
    raise last


def _content_range_total(headers: dict) -> int:
    cr = headers.get("Content-Range", "")
    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr.strip())
    if not m:
        raise FetchError(f"bad Content-Range {cr!r}")
    return int(m[3])


def fetch_footer(rel: str, size: int, guess: int = 65536, base_url: str = BASE_URL) -> dict:
    """Fetch the footer of one file with one or two range requests on its tail.

    The first request takes the last ``guess`` bytes (one request when the footer fits);
    if the footer is longer, a second request fetches the rest of it.
    """
    url = base_url + rel
    n = min(guess, size)
    t0 = time.monotonic()
    tail, h = _range_get(url, f"bytes={size - n}-{size - 1}")
    if len(tail) != n:
        raise FetchError(f"short read {len(tail)} != {n}")
    total = _content_range_total(h)
    flen = footer_length(tail[-8:])
    if flen + 8 > size:
        raise FetchError("footer length exceeds file size")
    nreq = 1
    if flen + 8 <= n:
        footer = tail[n - 8 - flen: n - 8]
    else:
        start = size - 8 - flen
        head, h2 = _range_get(url, f"bytes={start}-{size - n - 1}")
        nreq = 2
        footer = head + tail[:-8]
        if len(footer) != flen:
            raise FetchError("footer assembly length mismatch")
    return {
        "footer": footer,
        "footer_bytes": flen,
        "footer_sha256": hashlib.sha256(footer).hexdigest(),
        "http_total_bytes": total,
        "last_modified": h.get("Last-Modified", ""),
        "etag": h.get("ETag", "").strip('"'),
        "n_requests": nreq,
        "fetch_s": round(time.monotonic() - t0, 3),
    }


def index_one(rel: str, size: int, md5: str | None, counter: HeldOutCounter,
              guess: int = 65536, base_url: str = BASE_URL) -> dict:
    region, sector, num = parse_path(rel)
    f = fetch_footer(rel, size, guess=guess, base_url=base_url)
    meta = metadata_from_footer(f.pop("footer"))
    rec = {"path": rel, "region": region, "sector": sector, "file_num": num,
           "bytes": size, "md5": md5 or ""}
    rec.update(f)
    rec.update(summarise_metadata(meta))
    add_cells(rec, counter)
    return rec


# ------------------------------------------------------------- boundary checks
def boundary_checks(recs: list[dict], sizes: dict | None = None,
                    md5s: dict | None = None) -> dict:
    """Counts only. ``recs`` are index records (any order)."""
    out = {}
    recs = sorted(recs, key=lambda r: (r["region"], r["sector"], r["file_num"]))
    ok = [r for r in recs if r.get("sid_min") is not None]
    out["files"] = len(recs)
    out["files_without_stats"] = len(recs) - len(ok)
    out["files_zero_rows"] = sum(1 for r in recs if r["num_rows"] == 0)
    out["files_rowgroup_rows_mismatch"] = sum(
        1 for r in recs if sum(r["rg_num_rows"]) != r["num_rows"])
    out["files_size_vs_http_mismatch"] = sum(
        1 for r in recs if r.get("http_total_bytes") not in (None, r["bytes"]))

    # row groups within a file
    sorted_strict = sorted_touch = unsorted = 0
    for r in ok:
        mins, maxs = r["rg_sid_min"], r["rg_sid_max"]
        pairs = [(a, b) for a, b, n in zip(mins, maxs, r["rg_num_rows"]) if n > 0]
        bad = any(a > b for a, b in pairs)
        nxt = [(pairs[i][1], pairs[i + 1][0]) for i in range(len(pairs) - 1)]
        if bad or any(pmax > nmin for pmax, nmin in nxt):
            unsorted += 1
        elif any(pmax == nmin for pmax, nmin in nxt):
            sorted_touch += 1
        else:
            sorted_strict += 1
    out["files_rg_sorted_disjoint"] = sorted_strict
    out["files_rg_sorted_shared_source"] = sorted_touch
    out["files_rg_unsorted_or_overlap"] = unsorted

    # consecutive files in (region, sector, number) order
    pairs = ok_pairs = 0
    disjoint = shared_source = overlap = cell_cont = 0
    same_region = {"pairs": 0, "overlap": 0, "shared_source": 0, "cell_cont": 0}
    region_change = {"pairs": 0, "overlap": 0, "shared_source": 0, "cell_cont": 0}
    sector_change = {"pairs": 0, "overlap": 0, "shared_source": 0, "cell_cont": 0}
    nonzero = [r for r in ok if r["num_rows"] > 0]
    for a, b in zip(nonzero, nonzero[1:]):
        pairs += 1
        kind = (region_change if a["region"] != b["region"]
                else sector_change if a["sector"] != b["sector"] else same_region)
        kind["pairs"] += 1
        if b["sid_min"] < a["sid_max"] or b["sid_min"] < a["sid_min"]:
            overlap += 1
            kind["overlap"] += 1
        elif b["sid_min"] == a["sid_max"]:
            shared_source += 1
            kind["shared_source"] += 1
        else:
            disjoint += 1
        if b["cell_min"] <= a["cell_max"]:
            cell_cont += 1
            kind["cell_cont"] += 1
    out["consecutive_pairs"] = pairs
    out["consecutive_disjoint"] = disjoint
    out["consecutive_overlap"] = overlap
    out["consecutive_shared_edge_source"] = shared_source
    out["consecutive_cell_continues"] = cell_cont
    for name, d in (("within_sector", same_region), ("sector_change", sector_change),
                    ("region_change", region_change)):
        for k, v in d.items():
            out[f"{name}_{k}"] = v

    # any overlap at all between files (not only neighbours): sweep over sorted ranges
    rngs = sorted((r["sid_min"], r["sid_max"]) for r in nonzero)
    out["files_overlapping_any_other"] = sum(
        1 for i in range(len(rngs) - 1) if rngs[i + 1][0] < rngs[i][1])

    # region range
    outside = 0
    for r in nonzero:
        lo, hi = region_sid_range(r["region"])
        if not (lo <= r["sid_min"] and r["sid_max"] < hi):
            outside += 1
    out["files_outside_region_range"] = outside

    # cells
    cells = sorted((r["cell_min"], r["cell_max"]) for r in nonzero)
    merged = []
    for lo, hi in cells:
        if merged and lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out["distinct_cells_in_spans"] = sum(h - l + 1 for l, h in merged)
    out["_merged_spans"] = merged          # internal; removed before printing
    out["total_rows"] = sum(r["num_rows"] for r in recs)
    out["total_bytes"] = sum(r["bytes"] for r in recs)
    out["total_footer_bytes"] = sum(r["footer_bytes"] for r in recs)

    if sizes is not None and md5s is not None:
        out["paths_in_sizes_not_md5"] = len(set(sizes) - set(md5s))
        out["paths_in_md5_not_sizes"] = len(set(md5s) - set(sizes))
    etag_cmp = [r for r in recs if re.fullmatch(r"[0-9a-f]{32}", r.get("etag", "") or "")]
    out["files_etag_md5like"] = len(etag_cmp)
    out["files_etag_ne_md5"] = sum(1 for r in etag_cmp if r["etag"] != r["md5"])
    return out


def heldout_in_spans(merged: list, counter: HeldOutCounter) -> int:
    return sum(counter.count(lo, hi) for lo, hi in merged)


# ---------------------------------------------------------------------- storage
def load_records(jsonl_path: str) -> dict[str, dict]:
    out = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[r["path"]] = r
    return out


def records_to_table(recs: list[dict]):
    import pyarrow as pa
    recs = sorted(recs, key=lambda r: (r["region"], r["sector"], r["file_num"]))
    i64 = pa.int64()
    schema = pa.schema([
        ("path", pa.string()), ("region", pa.string()), ("sector", pa.int16()),
        ("file_num", pa.int16()), ("bytes", i64), ("md5", pa.string()),
        ("http_total_bytes", i64), ("last_modified", pa.string()), ("etag", pa.string()),
        ("footer_bytes", i64), ("footer_sha256", pa.string()),
        ("num_rows", i64), ("num_row_groups", pa.int32()),
        ("rg_num_rows", pa.list_(i64)), ("rg_sid_min", pa.list_(i64)),
        ("rg_sid_max", pa.list_(i64)), ("stats_ok", pa.bool_()),
        ("sid_min", i64), ("sid_max", i64), ("cell_min", i64), ("cell_max", i64),
        ("n_cells", i64), ("n_heldout_cells", i64),
        ("num_columns", pa.int32()), ("created_by", pa.string()),
    ])
    cols = {f.name: [r.get(f.name) for r in recs] for f in schema}
    return pa.table(cols, schema=schema)
