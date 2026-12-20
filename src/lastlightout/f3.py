"""F3 throughput: pure helpers (no network).

- parsing of the bulk file listings (``_data_file_sizes.txt``, ``_MD5SUM.txt``, S3 XML),
- the size-stratified file sampler and the list hash,
- ``read_drop_holdout``: the only reader of bulk Parquet files in F3. Rows of sources in
  held-out cells (``holdout.is_held_out``) are counted and dropped right after decoding;
  nothing else is computed on them and only the count leaves the function,
- the fixed reference reduction (per-source summary) and peak-memory measurement,
- per-window download rates, their first-versus-last trend and the per-row metrics.

No per-source value is returned to callers that write output: the run loop keeps only
the number of reduced sources.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .holdout import is_held_out

FILE_RE = re.compile(r"EpochPhotometry_([A-Za-z0-9]+)_(\d+)_(\d+)\.parquet$")
MD5_RE = re.compile(r"^[0-9a-fA-F]{32}$")


class ListingError(ValueError):
    """A bulk listing that cannot be read unambiguously."""


class DataError(RuntimeError):
    """A downloaded file that fails a check (size, checksum, schema, row count)."""


class HoldoutViolation(RuntimeError):
    """A held-out source reached code after the hold-out drop."""


# --------------------------------------------------------------------- listings
def canonical_relpath(token: str) -> str:
    """Path of a bulk file below the EpochPhotometry base, ``data/region=R/sector_S/<file>``.

    A token containing ``region=`` is taken from there on; a bare file name is mapped with
    the layout of docs/DATA.md (``EpochPhotometry_<region>_<sector>_<NNN>.parquet`` lies in
    ``region=<region>/sector_<sector>/``)."""
    token = token.strip().replace("\\", "/")
    base = token.rsplit("/", 1)[-1]
    m = FILE_RE.search(base)
    if not m:
        raise ListingError(f"not an epoch-photometry file name: {token!r}")
    i = token.find("region=")
    if i >= 0:
        rel = "data/" + token[i:]
        parts = rel.split("/")
        if parts[1] != f"region={m.group(1)}" or parts[-1] != base:
            raise ListingError(f"path and file name disagree: {token!r}")
        return rel
    return f"data/region={m.group(1)}/sector_{m.group(2)}/{base}"


_SPLIT = re.compile(r"[\s,;|]+")


def parse_size_listing(text: str) -> list[tuple[str, int]]:
    """(relpath, bytes) for every line naming a ``.parquet`` file, sorted by relpath.

    A line with a Parquet name must carry exactly one name and at least one plain integer
    token; the last integer token is the byte count. Lines without a Parquet name
    (headers, totals) are ignored. Duplicates raise ListingError."""
    out: dict[str, int] = {}
    for k, line in enumerate(text.splitlines(), 1):
        toks = [t for t in _SPLIT.split(line.strip()) if t]
        names = [t for t in toks if t.endswith(".parquet")]
        if not names:
            continue
        if len(names) != 1:
            raise ListingError(f"line {k}: {len(names)} file names")
        ints = [t for t in toks if t.isdigit()]
        if not ints:
            raise ListingError(f"line {k}: no byte count")
        rel = canonical_relpath(names[0])
        if rel in out:
            raise ListingError(f"line {k}: duplicate file {rel}")
        out[rel] = int(ints[-1])
    return sorted(out.items())


def check_listing(files, expected_files: int, expected_bytes: float, rel_tol: float) -> dict:
    """Raise ListingError unless the listing has the documented file count and total size."""
    n = len(files)
    total = int(sum(b for _, b in files))
    if n != expected_files:
        raise ListingError(f"listing has {n} files, expected {expected_files}")
    if abs(total - expected_bytes) > rel_tol * expected_bytes:
        raise ListingError(f"listing totals {total} bytes, expected {expected_bytes:.6g} "
                           f"(rel. tolerance {rel_tol})")
    if any(b <= 0 for _, b in files):
        raise ListingError("listing has a file of zero bytes")
    return {"n_files": n, "total_bytes": total}


def parse_md5_listing(text: str) -> dict[str, str]:
    """File name -> md5 (lower case) from an md5sum-style listing."""
    out: dict[str, str] = {}
    for k, line in enumerate(text.splitlines(), 1):
        toks = [t.lstrip("*") for t in _SPLIT.split(line.strip()) if t]
        names = [t for t in toks if t.endswith(".parquet")]
        sums = [t for t in toks if MD5_RE.match(t)]
        if not names:
            continue
        if len(names) != 1 or len(sums) != 1:
            raise ListingError(f"md5 line {k} not understood")
        base = names[0].replace("\\", "/").rsplit("/", 1)[-1]
        if base in out and out[base] != sums[0].lower():
            raise ListingError(f"md5 line {k}: conflicting sums for {base}")
        out[base] = sums[0].lower()
    return out


def parse_s3_listing(content: bytes, prefix: str) -> tuple[list[tuple[str, int]], bool, str]:
    """(files, is_truncated, next_marker) from one S3 ListObjects (v1) XML page."""
    root = ET.fromstring(content)
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    files, last = [], ""
    for c in root.iter(f"{ns}Contents"):
        key = c.findtext(f"{ns}Key", "")
        size = c.findtext(f"{ns}Size", "")
        last = key or last
        if key.endswith(".parquet") and key.startswith(prefix):
            files.append((canonical_relpath(key), int(size)))
    trunc = (root.findtext(f"{ns}IsTruncated", "false") or "").strip().lower() == "true"
    nxt = root.findtext(f"{ns}NextMarker") or last
    return files, trunc, nxt


# ---------------------------------------------------------------------- sampler
def list_sha256(relpaths) -> str:
    """sha256 of the sorted relpaths, one per line, each line ending in a newline."""
    return hashlib.sha256("".join(p + "\n" for p in sorted(relpaths)).encode("utf-8")).hexdigest()


def size_strata(files, n_strata: int) -> np.ndarray:
    """Stratum (0 = smallest) per file: equal-count groups of the files ranked by
    (bytes, relpath). Computed on the full listing, so the boundaries never move."""
    if n_strata < 1 or n_strata > len(files):
        raise ValueError("n_strata must be between 1 and the number of files")
    order = sorted(range(len(files)), key=lambda i: (files[i][1], files[i][0]))
    strata = np.empty(len(files), dtype=np.int64)
    for s, grp in enumerate(np.array_split(np.asarray(order, dtype=np.int64), n_strata)):
        strata[grp] = s
    return strata


def stratum_edges(files, strata) -> list[list[int]]:
    """[min bytes, max bytes] per stratum."""
    b = np.asarray([x[1] for x in files], dtype=np.int64)
    return [[int(b[strata == s].min()), int(b[strata == s].max())] for s in range(int(strata.max()) + 1)]


def sample_batch(files, strata, n: int, seed: int, batch: int, exclude=()) -> list[dict]:
    """``n`` files, equal numbers per size stratum (remainder to the smallest strata),
    without files in ``exclude``; drawn with ``default_rng([seed, batch])`` and returned in
    a random processing order. ``files`` must be sorted by relpath (parse_* do this)."""
    if [f[0] for f in files] != sorted(f[0] for f in files):
        raise ValueError("files must be sorted by relpath")
    rng = np.random.default_rng([int(seed), int(batch)])
    n_strata = int(strata.max()) + 1
    quota = [n // n_strata + (1 if s < n % n_strata else 0) for s in range(n_strata)]
    excl = set(exclude)
    picked: list[int] = []
    for s in range(n_strata):
        cand = [int(i) for i in np.flatnonzero(strata == s) if files[i][0] not in excl]
        k = min(quota[s], len(cand))
        if k:
            picked += [cand[j] for j in rng.choice(len(cand), size=k, replace=False)]
    order = rng.permutation(len(picked))
    return [{"relpath": files[picked[j]][0], "listed_bytes": int(files[picked[j]][1]),
             "stratum": int(strata[picked[j]]), "batch": int(batch)} for j in order]


# ------------------------------------------------------------ hold-out reading
@dataclass
class ReadResult:
    kept: object            # pyarrow.Table, rows of non-held-out sources only
    n_rows: int             # all rows decoded (count)
    n_held_out: int         # rows dropped as held out (count only)
    decode_cpu_s: float
    decode_wall_s: float
    holdout_cpu_s: float


def _dense_type(t):
    """``t`` with every dictionary type, nested ones included, replaced by its value type."""
    import pyarrow as pa

    if pa.types.is_dictionary(t):
        return _dense_type(t.value_type)
    if pa.types.is_struct(t):
        return pa.struct([t.field(i).with_type(_dense_type(t.field(i).type)) for i in range(t.num_fields)])
    if pa.types.is_map(t):
        return pa.map_(t.key_field.with_type(_dense_type(t.key_type)),
                       t.item_field.with_type(_dense_type(t.item_type)))
    if pa.types.is_large_list(t):
        return pa.large_list(t.value_field.with_type(_dense_type(t.value_type)))
    if pa.types.is_fixed_size_list(t):
        return pa.list_(t.value_field.with_type(_dense_type(t.value_type)), t.list_size)
    if pa.types.is_list(t):
        return pa.list_(t.value_field.with_type(_dense_type(t.value_type)))
    return t


def read_drop_holdout(path: str, columns=None) -> ReadResult:
    """Decode a Parquet file (all columns if ``columns`` is None) and drop the rows of
    held-out sources at once. Dictionary-encoded columns are decoded to dense arrays first,
    so no dictionary of the returned table holds a value of a dropped row. Only the number
    of dropped rows is kept; the full table is released before returning."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if columns is not None and "source_id" not in columns:
        columns = ["source_id", *columns]
    c0, w0 = time.process_time(), time.perf_counter()
    table = pq.read_table(path, columns=columns, use_threads=True)
    table = table.cast(pa.schema([f.with_type(_dense_type(f.type)) for f in table.schema],
                                 metadata=table.schema.metadata))
    c1, w1 = time.process_time(), time.perf_counter()
    try:
        n_rows = table.num_rows
        if "source_id" not in table.column_names:
            raise DataError("no source_id column")
        sid = table.column("source_id")
        if sid.null_count:
            raise DataError("null source_id")
        if not pa.types.is_integer(sid.type):
            raise DataError(f"source_id has type {sid.type}")
        held = is_held_out(sid.to_numpy())
        n_held = int(np.count_nonzero(held))
        kept = table.filter(pa.array(~held))
        del sid, held
    finally:
        del table
    c2 = time.process_time()
    return ReadResult(kept, int(n_rows), n_held, c1 - c0, w1 - w0, c2 - c1)


def check_no_holdout(table) -> None:
    """Guard after the drop: raise HoldoutViolation if any held-out source is present."""
    if table.num_rows and bool(np.any(is_held_out(np.unique(table.column("source_id").to_numpy())))):
        raise HoldoutViolation("held-out source present after the hold-out drop")


# ----------------------------------------------------------- reference reduction
def _values(col, n_rows: int):
    """(float64 values, row index) of a column; list columns are flattened, nulls -> NaN."""
    import pyarrow as pa
    import pyarrow.compute as pc

    arr = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        vals = pc.list_flatten(arr)
        rows = np.asarray(pc.list_parent_indices(arr).to_numpy(), dtype=np.int64)
    else:
        vals = arr
        rows = np.arange(n_rows, dtype=np.int64)
    x = pc.fill_null(vals.cast(pa.float64()), float("nan")).to_numpy(zero_copy_only=False)
    return np.asarray(x, dtype=np.float64), rows


def _sorted_groups(g: np.ndarray, x: np.ndarray, n_groups: int):
    m = np.isfinite(x)
    g, x = g[m], x[m]
    order = np.lexsort((x, g))
    g, x = g[order], x[order]
    cnt = np.bincount(g, minlength=n_groups)
    start = np.zeros(cnt.size, dtype=np.int64)          # same length as cnt, also for 0 groups
    start[1:] = np.cumsum(cnt)[:-1]
    return g, x, cnt, start


def _group_median(x_sorted, cnt, start):
    med = np.full(cnt.size, np.nan)
    ok = cnt > 0
    lo = start[ok] + (cnt[ok] - 1) // 2
    hi = start[ok] + cnt[ok] // 2
    med[ok] = 0.5 * (x_sorted[lo] + x_sorted[hi])
    return med


def reduce_reference(table, flag_columns=("transit_acq_flags", "transit_proc_flags")) -> dict:
    """Fixed reference reduction, per source: number of transit rows, time span of finite
    g_obs_time, median and MAD (unscaled) of finite g_flux, fraction of transit rows with a
    non-zero value in any flag column (null = not flagged; list flags: any element).
    A table without rows (e.g. every row held out) gives an empty result."""
    n = table.num_rows
    if n == 0:
        e = np.zeros(0, dtype=np.float64)
        return {"source_id": np.zeros(0, dtype=np.int64), "n_transits": np.zeros(0, dtype=np.int64),
                "time_span": e, "g_flux_median": e.copy(), "g_flux_mad": e.copy(),
                "frac_flagged": e.copy(), "n_sources": 0}
    sid = table.column("source_id").to_numpy()
    uniq, inv, n_tr = np.unique(sid, return_inverse=True, return_counts=True)
    inv = inv.ravel().astype(np.int64)
    ng = uniq.size

    t, trow = _values(table.column("g_obs_time"), n)
    _, ts, tc, tst = _sorted_groups(inv[trow], t, ng)
    span = np.full(ng, np.nan)
    ok = tc > 0
    span[ok] = ts[tst[ok] + tc[ok] - 1] - ts[tst[ok]]

    f, frow = _values(table.column("g_flux"), n)
    gf, fs, fc, fst = _sorted_groups(inv[frow], f, ng)
    med = _group_median(fs, fc, fst)
    _, ds, dc, dst = _sorted_groups(gf, np.abs(fs - med[gf]), ng)
    mad = _group_median(ds, dc, dst)

    flagged = np.zeros(n, dtype=bool)
    for c in flag_columns:
        v, vrow = _values(table.column(c), n)
        nz = np.isfinite(v) & (v != 0)
        flagged[vrow[nz]] = True
    frac = np.bincount(inv, weights=flagged.astype(np.float64), minlength=ng) / np.maximum(n_tr, 1)
    return {"source_id": uniq, "n_transits": n_tr, "time_span": span, "g_flux_median": med,
            "g_flux_mad": mad, "frac_flagged": frac, "n_sources": int(ng)}


# ----------------------------------------------------------------- peak memory
def _rss_bytes_now() -> int | None:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        pass
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    return _rss_windows()


def _rss_windows() -> int | None:
    """Working-set size of this process on Windows (GetProcessMemoryInfo); else None."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None
        return int(pmc.WorkingSetSize)
    except Exception:
        return None


def _vmhwm_bytes() -> int | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


class PeakRSS:
    """Peak resident memory inside a ``with`` block.

    Linux: the kernel high-water mark is reset on entry (``/proc/self/clear_refs`` = 5) and
    read on exit (VmHWM). Otherwise a thread samples the RSS every ``interval`` s.
    ``peak_bytes`` is None if neither works; ``method`` says which was used."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak_bytes = None
        self.before_bytes = None
        self.method = "none"
        self._stop = threading.Event()
        self._thread = None
        self._poll_max = 0

    def _poll(self):
        while not self._stop.is_set():
            r = _rss_bytes_now()
            if r is not None and r > self._poll_max:
                self._poll_max = r
            self._stop.wait(self.interval)

    def __enter__(self):
        self.before_bytes = _rss_bytes_now()
        try:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            self.method = "vmhwm_reset"
        except OSError:
            if self.before_bytes is not None:
                self.method = "poll"
                self._thread = threading.Thread(target=self._poll, daemon=True)
                self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.method == "vmhwm_reset":
            self.peak_bytes = _vmhwm_bytes()
            if self.peak_bytes is None:
                self.method = "none"
        elif self.method == "poll":
            self._stop.set()
            self._thread.join()
            now = _rss_bytes_now()
            self.peak_bytes = max(self._poll_max, now or 0, self.before_bytes or 0)
        return False


# ------------------------------------------------------------ rates and summary
def window_rates(intervals, window_s: float) -> list[dict]:
    """Download rate per wall-clock window. ``intervals``: (start_s, end_s, bytes) of the
    successful downloads, seconds since the run start; the bytes of a download are spread
    uniformly over its interval. Per window: seconds spent downloading, bytes, MB/s while
    downloading and MB/s over the window's wall time (last window: up to the last end)."""
    if not intervals:
        return []
    t_end = max(e for _, e, _ in intervals)
    out = []
    for w in range(max(int(math.ceil(t_end / window_s)), 1)):
        ws, we = w * window_s, min((w + 1) * window_s, t_end)
        dl = by = 0.0
        for s, e, b in intervals:
            ov = min(e, we) - max(s, ws)
            if ov > 0:
                dl += ov
                by += b * ov / (e - s)
        out.append({"window": w, "start_s": ws, "end_s": we, "download_s": round(dl, 3),
                    "bytes": int(round(by)),
                    "mb_per_s_downloading": round(by / dl / 1e6, 3) if dl > 0 else None,
                    "mb_per_s_wall": round(by / (we - ws) / 1e6, 3) if we > ws else None})
    return out


def rate_trend(windows, window_s: float) -> dict:
    """First versus last window of ``window_rates``. Complete windows are used when there are
    at least two; otherwise all windows with downloads (the last may then be partial)."""
    have = [w for w in windows if w["mb_per_s_downloading"] is not None]
    full = [w for w in have if w["end_s"] - w["start_s"] >= window_s - 1e-9]
    basis = "complete windows"
    if len(full) < 2:
        full, basis = have, "all windows with downloads (fewer than two complete windows)"
    if len(full) < 2:
        return {"basis": "fewer than two windows with downloads", "n_windows": len(windows),
                "ratio_last_to_first": None}
    a, b = full[0], full[-1]
    return {"basis": basis, "n_windows": len(windows), "first_window": a["window"],
            "last_window": b["window"],
            "first_mb_per_s_downloading": a["mb_per_s_downloading"],
            "last_mb_per_s_downloading": b["mb_per_s_downloading"],
            "first_mb_per_s_wall": a["mb_per_s_wall"], "last_mb_per_s_wall": b["mb_per_s_wall"],
            "ratio_last_to_first": (round(b["mb_per_s_downloading"] / a["mb_per_s_downloading"], 3)
                                    if a["mb_per_s_downloading"] else None)}


def _stats(v) -> dict | None:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if not a.size:
        return None
    return {"n": int(a.size), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "min": float(a.min()), "max": float(a.max()),
            "mean": float(a.mean())}


def _ratio(rows, num: str, den: str) -> float | None:
    """sum(num) / sum(den) over the records where both are present."""
    pairs = [(r[num], r[den]) for r in rows if r.get(num) is not None and r.get(den) is not None]
    d = float(sum(p[1] for p in pairs))
    return float(sum(p[0] for p in pairs)) / d if d > 0 else None


def per_row_metrics(rows) -> dict:
    """Per-row costs over successful file records: ratio estimators (sum of costs over sum
    of rows) and per-file distributions. Decode and hold-out costs are per decoded row,
    reduction costs per kept (non-held-out) row."""
    def col(k):
        return [r[k] for r in rows if r.get(k) is not None]

    def per(k, d):
        return [r[k] / r[d] for r in rows if r.get(k) is not None and r.get(d)]

    def diff(k, d):
        return [r[k] - r[d] for r in rows if r.get(k) is not None and r.get(d) is not None]

    return {
        "n_files": len(rows),
        "rows_per_file": _stats(col("rows")),
        "kept_rows_per_file": _stats(col("kept_rows")),
        "bytes_per_file": _stats(col("bytes")),
        "rows_per_byte": _ratio(rows, "rows", "bytes"),
        "decode_subset_cpu_s_per_row": _ratio(rows, "decode_subset_cpu_s", "rows"),
        "decode_subset_cpu_s_per_row_by_file": _stats(per("decode_subset_cpu_s", "rows")),
        "decode_subset_wall_s_per_row": _ratio(rows, "decode_subset_wall_s", "rows"),
        "decode_full_cpu_s_per_row": _ratio(rows, "decode_full_cpu_s", "rows"),
        "decode_full_cpu_s_per_row_by_file": _stats(per("decode_full_cpu_s", "rows")),
        "decode_full_wall_s_per_row": _ratio(rows, "decode_full_wall_s", "rows"),
        "holdout_cpu_s_per_row": _ratio(rows, "holdout_cpu_s", "rows"),
        "reduce_wall_s_per_kept_row": _ratio(rows, "reduce_wall_s", "kept_rows"),
        "reduce_cpu_s_per_kept_row": _ratio(rows, "reduce_cpu_s", "kept_rows"),
        "reduce_wall_s_per_kept_row_by_file": _stats(per("reduce_wall_s", "kept_rows")),
        "peak_rss_reduce_mb": _stats(col("peak_rss_reduce_mb")),
        "peak_rss_reduce_increase_mb": _stats(diff("peak_rss_reduce_mb", "rss_before_reduce_mb")),
        "peak_rss_full_decode_mb": _stats(col("peak_rss_full_mb")),
        "peak_rss_full_decode_increase_mb": _stats(diff("peak_rss_full_mb", "rss_before_full_mb")),
        "download_mb_per_s_by_file": _stats(col("mb_per_s")),
        "download_s_per_byte": _ratio(rows, "download_s", "bytes"),
    }


def extrapolate(m: dict, total_bytes: float, n_files: int, total_rows: float, n_cpus: int) -> dict:
    """Scale per-row and per-byte costs to the full archive."""
    def mul(a, b):
        return a * b if a is not None and b is not None else None

    rpf = (m.get("rows_per_file") or {}).get("median")
    dec = m.get("decode_full_cpu_s_per_row")
    red = m.get("reduce_cpu_s_per_kept_row")
    hold = m.get("holdout_cpu_s_per_row")
    out = {
        "total_bytes": total_bytes, "n_files": n_files, "documented_total_rows": total_rows,
        "estimated_total_rows_from_rows_per_byte": mul(m.get("rows_per_byte"), total_bytes),
        "estimated_total_rows_from_median_rows_per_file": mul(rpf, n_files),
        "download_hours_extrapolated_at_measured_rate": mul(m.get("download_s_per_byte"),
                                                             total_bytes / 3600.0),
        "_download_note": ("EXTRAPOLATION: download seconds per byte of the continuous (burst) "
                           "download of this run, times total_bytes. It assumes the measured rate "
                           "holds for the whole archive; no sustained rate beyond the measured "
                           "duration was observed."),
        "decode_full_cpu_hours": mul(dec, total_rows / 3600.0),
        "decode_subset_cpu_hours": mul(m.get("decode_subset_cpu_s_per_row"), total_rows / 3600.0),
        "holdout_check_cpu_hours": mul(hold, total_rows / 3600.0),
        "reduce_cpu_hours_all_rows": mul(red, total_rows / 3600.0),
        "n_cpus": n_cpus,
        "_note": ("CPU hours use the documented row count; CPU time sums all threads, so wall "
                  "time on n_cpus is at least cpu_hours / n_cpus. decode_full = all columns, "
                  "decode_subset = the reduction columns. The reduction ran on non-held-out "
                  "rows only and is scaled to all rows."),
    }
    sub = m.get("decode_subset_cpu_s_per_row")
    dl_h = out["download_hours_extrapolated_at_measured_rate"]
    if sub is not None and red is not None and dl_h is not None:
        cpu_h = (sub + red + (hold or 0.0)) * total_rows / 3600.0
        out["serial_hours_download_plus_subset_decode_reduce_cpu_over_n_cpus_extrapolated"] = (
            dl_h + cpu_h / max(n_cpus, 1))
    return out
