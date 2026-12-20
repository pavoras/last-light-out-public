"""F3 throughput run loop (PLAN.md F3): download, hash, decode with hold-out drop,
reference reduction, per-file metrics, summary.

Downloads run back to back (no pacing) until a stop condition: max_files, max_wall_s,
max_total_bytes (every byte received, listings, partial reads and failed attempts
included; a read is not made if one more chunk could cross the cap) or
max_consecutive_file_errors (fail-fast). The download rate is therefore a continuous
(burst) measurement over the run's actual duration, reported per window_s window with the
first-versus-last trend; it is not a sustained two-hour rate.

Output (all in ``outdir``; nothing per source):
  f3_files.csv     one line per attempted file: status ("ok" or "error:<stage>:<type>") and
                   the counts, timings and memory measured up to the point of failure
  f3_errors.csv    every network or data error (stage, file, exception type; never the
                   exception message, here or in the log)
  f3_manifest.tsv  url, bytes, Last-Modified, sha256, utc per download (listings included)
  f3_batches.json  sampled file lists per batch with their sha256 and the stratum edges
  f3_summary.json  medians, per-row costs, rates per window and trend, extrapolation

Downloaded files go to a scratch directory outside ``outdir`` that is also the working
directory during the run, and are deleted after use. Core dumps are disabled where the
platform allows. The only reader of bulk files is ``f3.read_drop_holdout``.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import http.client
import json
import os
import platform
import shutil
import sys
import time
import urllib.request

from . import f3
from .archive import MANIFEST_HEADER, USER_AGENT

FILE_FIELDS = [
    "seq", "batch", "stratum", "relpath", "status", "listed_bytes", "attempts",
    "failed_attempt_bytes", "failed_attempt_s", "bytes", "last_modified", "sha256",
    "md5_checked", "t_start_s", "download_s", "mb_per_s", "hash_s", "row_groups", "rows",
    "held_out_rows", "kept_rows", "kept_sources",
    "decode_subset_cpu_s", "decode_subset_wall_s", "holdout_cpu_s", "reduce_cpu_s",
    "reduce_wall_s", "rss_before_reduce_mb", "peak_rss_reduce_mb",
    "decode_full_cpu_s", "decode_full_wall_s", "rss_before_full_mb", "peak_rss_full_mb",
    "rss_method", "utc",
]
ERROR_FIELDS = ["utc", "seq", "stage", "relpath", "url", "error"]   # no exception message
PEAK_RSS_METHOD = (
    "Per file, two phases in one process, each in its own PeakRSS block: (1) reduction "
    "columns decode + hold-out drop + reference reduction, (2) afterwards the all-column "
    "decode. Linux: VmHWM after a clear_refs=5 reset at the phase start; otherwise RSS "
    "polled every 0.05 s. Unused Arrow pool memory is released after each phase. Peaks are "
    "process RSS including the baseline at the phase start (rss_before_*); *_increase_mb "
    "is peak minus that baseline.")


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DownloadError(RuntimeError):
    """A failed transfer: status other than 200, or a body length differing from
    Content-Length."""


class ByteCapReached(DownloadError):
    """The next read could take the bytes received past max_total_bytes."""


def disable_core_dumps() -> str:
    """Set RLIMIT_CORE to (0, 0) where the resource module exists; returns what was done."""
    try:
        import resource
    except ImportError:
        return "unavailable (no resource module on this platform)"
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError) as e:
        return f"failed: {type(e).__name__}"
    return "disabled (RLIMIT_CORE = 0, 0)"


def release_arrow_memory() -> None:
    try:
        import pyarrow as pa
        pool = pa.default_memory_pool()
        if hasattr(pool, "release_unused"):
            pool.release_unused()
    except Exception:
        pass


def hash_file(path: str, chunk: int = 1 << 22) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            sha.update(b)
            md5.update(b)
    return sha.hexdigest(), md5.hexdigest()


def _rm(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# ------------------------------------------------------------------- the run
class F3Run:
    def __init__(self, cfg: dict, outdir: str, *, scratch: str | None = None, opener=None,
                 clock=time.perf_counter, sleep=time.sleep, log=print):
        self.cfg = cfg
        self.outdir = os.path.abspath(outdir)
        os.makedirs(self.outdir, exist_ok=True)
        self.scratch = os.path.abspath(scratch or os.path.join(self.outdir, "..", "f3_scratch"))
        out_norm = os.path.normcase(self.outdir) + os.sep
        if os.path.normcase(self.scratch + os.sep).startswith(out_norm):
            raise ValueError("scratch directory must not lie inside the output directory")
        os.makedirs(self.scratch, exist_ok=True)
        self.opener = opener or urllib.request.urlopen
        self.clock, self.sleep, self.log = clock, sleep, log
        self.t_start = clock()
        self.utc_start = utc_now()
        self.p = {k: os.path.join(self.outdir, f"f3_{k}") for k in
                  ("files.csv", "errors.csv", "manifest.tsv", "batches.json", "summary.json")}
        for k, fields in (("files.csv", FILE_FIELDS), ("errors.csv", ERROR_FIELDS)):
            with open(self.p[k], "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
        with open(self.p["manifest.tsv"], "w", encoding="utf-8", newline="\n") as f:
            f.write(MANIFEST_HEADER)
        self.rows: list[dict] = []              # files processed without error
        self.failed_rows: list[dict] = []       # files with an error (partial measurements)
        self.n_errors: dict[str, int] = {}
        self.intervals: list[tuple[float, float, int]] = []
        self.failed_download_s = 0.0
        self.bytes_received = 0                 # every body byte received, listings included
        self.failed_bytes = 0                   # of which in failed attempts
        self.cap_reached = False
        self.consecutive_file_errors = 0
        self.core_dumps = ""
        self.batches: list[dict] = []
        self.listing: dict = {}
        self.md5: dict[str, str] | None = None
        self.n_attempted = 0
        self.held_out_rows_total = 0
        self.status = "running"
        self.stop_reason = ""
        self.schema = None

    # ---------------------------------------------------------------- records
    def elapsed(self) -> float:
        return self.clock() - self.t_start

    def error(self, stage: str, exc: BaseException, relpath: str = "", url: str = "",
              seq: int | None = None) -> None:
        """Record an error by processing step and exception type only; the exception message
        is never written or logged."""
        self.n_errors[stage] = self.n_errors.get(stage, 0) + 1
        name = type(exc).__name__
        rec = {"utc": utc_now(), "seq": "" if seq is None else seq, "stage": stage,
               "relpath": relpath, "url": url, "error": name}
        with open(self.p["errors.csv"], "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=ERROR_FIELDS).writerow(rec)
        self.log(f"ERROR [{stage}] {relpath or url}: {name}")

    def manifest(self, url: str, nbytes: int, last_modified: str, sha: str) -> None:
        line = "\t".join([url, str(nbytes), last_modified or "", sha, utc_now()])
        with open(self.p["manifest.tsv"], "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    # ---------------------------------------------------------------- network
    def transfer(self, url: str, write) -> dict:
        """Stream the body of ``url`` to ``write`` in chunks of chunk_bytes, timed from the
        request to the last byte written. Every byte received is added to bytes_received in a ``finally``;
        a read that fails counts as a full chunk (upper bound: a failed read may have received
        bytes it does not report).
        Raises ByteCapReached before a read that could exceed max_total_bytes, DownloadError
        on a status other than 200 or a body length differing from Content-Length; any other
        error of the opener or a read passes through to the caller."""
        r = self.cfg["run"]
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        n = 0
        pending = 0  # a full chunk is charged while a read is in progress
        t0 = self.clock()
        try:
            with self.opener(req, timeout=r["timeout_s"]) as resp:
                if int(getattr(resp, "status", 200)) != 200:
                    raise DownloadError("status other than 200")
                headers = {k.lower(): v for k, v in resp.headers.items()}
                while True:
                    if n > self.byte_room():
                        self.cap_reached = True
                        raise ByteCapReached("next read could exceed max_total_bytes")
                    pending = r["chunk_bytes"]
                    b = resp.read(r["chunk_bytes"])
                    pending = 0
                    if not b:
                        break
                    n += len(b)
                    write(b)
            t1 = self.clock()
        finally:
            self.bytes_received += n + pending
        clen = headers.get("content-length", "")
        if clen.isdigit() and int(clen) != n:
            raise DownloadError("body length differs from Content-Length")
        return {"bytes": n, "seconds": t1 - t0, "t0": t0, "t1": t1,
                "last_modified": headers.get("last-modified", "")}

    def download(self, url: str, path: str) -> dict:
        """``transfer`` into the file ``path``; the file is removed on any error."""
        try:
            with open(path, "wb") as f:
                return self.transfer(url, f.write)
        except BaseException:
            _rm(path)
            raise

    def _get(self, url: str) -> bytes:
        buf = bytearray()
        dl = self.transfer(url, buf.extend)
        body = bytes(buf)
        self.manifest(url, len(body), dl["last_modified"], hashlib.sha256(body).hexdigest())
        return body

    # ---------------------------------------------------------------- listing
    def load_listing(self) -> list[tuple[str, int]]:
        a = self.cfg["archive"]
        url = a["base_url"] + a["size_listing"]
        try:
            body = self._get(url)
            files = f3.parse_size_listing(body.decode("utf-8", "replace"))
            info = f3.check_listing(files, a["expected_files"], a["expected_total_bytes"], a["listing_rel_tol"])
            self.listing = dict(info, source=url, sha256=hashlib.sha256(body).hexdigest())
            return files
        except Exception as e:  # any read or listing error: fall back to the S3 listing
            self.error("listing", e, url=url)
        files = self._s3_listing()
        info = f3.check_listing(files, a["expected_files"], a["expected_total_bytes"], a["listing_rel_tol"])
        self.listing = dict(info, source="s3 listing " + a["s3_list_url"],
                            sha256=f3.list_sha256([f"{p}\t{b}" for p, b in files]))
        return files

    def _s3_listing(self) -> list[tuple[str, int]]:
        import urllib.parse
        a = self.cfg["archive"]
        files, marker = [], ""
        for _ in range(a.get("s3_max_pages", 200)):
            q = {"prefix": a["s3_prefix"]}
            if marker:
                q["marker"] = marker
            url = a["s3_list_url"] + "?" + urllib.parse.urlencode(q)
            got, trunc, marker = f3.parse_s3_listing(self._get(url), a["s3_prefix"])
            files += got
            if not trunc:
                break
        else:
            raise f3.ListingError("S3 listing did not end within s3_max_pages")
        seen = set()
        for p, _ in files:
            if p in seen:
                raise f3.ListingError(f"S3 listing repeats {p}")
            seen.add(p)
        return sorted(files)

    def load_md5(self) -> None:
        a = self.cfg["archive"]
        url = a["base_url"] + a["md5_listing"]
        try:
            self.md5 = f3.parse_md5_listing(self._get(url).decode("utf-8", "replace"))
        except Exception as e:  # any read or listing error: run without md5 checks
            self.md5 = None
            self.error("md5_listing", e, url=url)

    # ---------------------------------------------------------------- stopping
    def byte_room(self) -> int:
        """Bytes a transfer may still receive: max_total_bytes minus the bytes received minus
        one chunk, so that a read of at most chunk_bytes never crosses the cap."""
        r = self.cfg["run"]
        return int(r["max_total_bytes"]) - int(r["chunk_bytes"]) - self.bytes_received

    def stop_now(self, next_bytes: int = 0) -> str:
        """Reason to stop before a file of ``next_bytes`` listed bytes, or ''."""
        r = self.cfg["run"]
        if self.consecutive_file_errors >= r["max_consecutive_file_errors"]:
            return f"fail-fast: {self.consecutive_file_errors} consecutive file errors"
        if self.elapsed() >= r["max_wall_s"]:
            return "max_wall_s reached"
        if self.n_attempted >= r["max_files"]:
            return "max_files reached"
        if self.cap_reached or next_bytes > self.byte_room():
            self.cap_reached = True
            return "max_total_bytes reached"
        return ""

    # ---------------------------------------------------------------- one file
    def _finish(self, rec: dict, ok: bool) -> None:
        (self.rows if ok else self.failed_rows).append(rec)
        self.consecutive_file_errors = 0 if ok else self.consecutive_file_errors + 1
        if rec.get("held_out_rows") is not None:
            self.held_out_rows_total += rec["held_out_rows"]
        with open(self.p["files.csv"], "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FILE_FIELDS).writerow(rec)

    def process(self, item: dict) -> bool:
        """Download, verify, decode and reduce one file; True if no error. The file record
        (with every measurement taken before a failure) goes to f3_files.csv either way."""
        r, m = self.cfg["run"], self.cfg["measure"]
        seq = self.n_attempted
        self.n_attempted += 1
        rel = item["relpath"]
        url = self.cfg["archive"]["base_url"] + rel
        path = os.path.join(self.scratch, rel.rsplit("/", 1)[-1])
        rec = {"seq": seq, "batch": item["batch"], "stratum": item["stratum"], "relpath": rel,
               "status": "", "listed_bytes": item["listed_bytes"], "attempts": 0,
               "failed_attempt_bytes": 0, "failed_attempt_s": 0.0}
        dl = err = None
        for attempt in range(r["retries"] + 1):
            if item["listed_bytes"] > self.byte_room():
                self.cap_reached = True
                err = ByteCapReached("attempt not made")
                self.error("download", err, rel, url, seq)
                break
            rec["attempts"] += 1
            a0, b0 = self.clock(), self.bytes_received
            try:
                dl = self.download(url, path)
                break
            except Exception as e:  # every read error (IncompleteRead included) is retried
                err = e
                dt, got = self.clock() - a0, self.bytes_received - b0   # counted by transfer
                self.failed_download_s += dt
                self.failed_bytes += got
                rec["failed_attempt_bytes"] += got
                rec["failed_attempt_s"] = round(rec["failed_attempt_s"] + dt, 4)
                last = attempt == r["retries"] or self.cap_reached
                self.error("download" if last else "download_attempt", e, rel, url, seq)
                if last:
                    break
                self.sleep(r["backoff_s"] * 2**attempt)
        if dl is None:
            rec.update(status=f"error:download:{type(err).__name__}", utc=utc_now())
            self._finish(rec, ok=False)
            return False
        stage = "verify"
        try:
            start = dl["t0"] - self.t_start
            self.intervals.append((start, dl["t1"] - self.t_start, dl["bytes"]))
            rec.update(bytes=dl["bytes"], last_modified=dl["last_modified"],
                       t_start_s=round(start, 3), download_s=round(dl["seconds"], 4),
                       mb_per_s=(round(dl["bytes"] / dl["seconds"] / 1e6, 3)
                                 if dl["seconds"] > 0 else None))
            h0 = time.perf_counter()
            sha, md5 = hash_file(path)
            rec.update(sha256=sha, hash_s=round(time.perf_counter() - h0, 4))
            self.manifest(url, dl["bytes"], dl["last_modified"], sha)
            if dl["bytes"] != item["listed_bytes"]:
                raise f3.DataError(f"size {dl['bytes']} differs from listing {item['listed_bytes']}")
            base = rel.rsplit("/", 1)[-1]
            if self.md5 is not None:
                if base not in self.md5:
                    raise f3.DataError("file missing from the md5 listing")
                if self.md5[base] != md5:
                    raise f3.DataError("md5 differs from the md5 listing")
            rec["md5_checked"] = self.md5 is not None
            stage = "decode"
            import pyarrow.parquet as pq
            meta = pq.ParquetFile(path).metadata
            rec["row_groups"] = meta.num_row_groups
            if self.schema is None:
                self.schema = [f"{c.name}:{c.type}" for c in pq.read_schema(path)]
            mb = 1024 * 1024

            def _mb(x):
                return round(x / mb, 1) if x else None

            # phase 1: reduction columns decode + hold-out drop + reference reduction
            with f3.PeakRSS() as pk:
                sub = f3.read_drop_holdout(path, m["reduction_columns"])
                if sub.n_rows != meta.num_rows:
                    raise f3.DataError(f"decoded {sub.n_rows} rows, footer says {meta.num_rows}")
                rec.update(rows=sub.n_rows, held_out_rows=sub.n_held_out, kept_rows=sub.kept.num_rows,
                           decode_subset_cpu_s=round(sub.decode_cpu_s, 4),
                           decode_subset_wall_s=round(sub.decode_wall_s, 4),
                           holdout_cpu_s=round(sub.holdout_cpu_s, 4))
                stage = "reduce"
                kept = sub.kept
                del sub
                f3.check_no_holdout(kept)
                c0, w0 = time.process_time(), time.perf_counter()
                red = f3.reduce_reference(kept, tuple(m["flag_columns"]))
                rec.update(reduce_cpu_s=round(time.process_time() - c0, 4),
                           reduce_wall_s=round(time.perf_counter() - w0, 4))
                rec["kept_sources"] = red["n_sources"]
                del red, kept
            rec.update(rss_before_reduce_mb=_mb(pk.before_bytes), peak_rss_reduce_mb=_mb(pk.peak_bytes),
                       rss_method=pk.method)
            release_arrow_memory()
            # phase 2: all-column decode (hold-out drop included), measured separately
            if m["decode_full"]:
                stage = "decode_full"
                with f3.PeakRSS() as pk2:
                    full = f3.read_drop_holdout(path, None)
                    rec.update(decode_full_cpu_s=round(full.decode_cpu_s, 4),
                               decode_full_wall_s=round(full.decode_wall_s, 4))
                    n_full, h_full = full.n_rows, full.n_held_out
                    del full
                rec.update(rss_before_full_mb=_mb(pk2.before_bytes), peak_rss_full_mb=_mb(pk2.peak_bytes))
                release_arrow_memory()
                if (n_full, h_full) != (rec["rows"], rec["held_out_rows"]):
                    raise f3.DataError("full and subset reads disagree in row counts")
        except f3.HoldoutViolation:
            raise
        except Exception as e:  # recorded with the measurements so far; file skipped
            self.error(stage, e, rel, url, seq)
            rec.update(status=f"error:{stage}:{type(e).__name__}", utc=utc_now())
            self._finish(rec, ok=False)
            return False
        finally:
            _rm(path)
        rec.update(status="ok", utc=utc_now())
        self._finish(rec, ok=True)
        self.log(f"[{seq + 1}] b{item['batch']} s{item['stratum']} {dl['bytes'] / 1e6:.1f} MB "
                 f"{rec['download_s']:.1f} s ({rec['mb_per_s']} MB/s) rows {rec['rows']} "
                 f"held-out rows {rec['held_out_rows']} decode {rec['decode_subset_cpu_s']:.2f} cpu-s "
                 f"reduce {rec['reduce_wall_s']:.2f} s peak reduce {rec['peak_rss_reduce_mb']} MB "
                 f"full decode {rec.get('peak_rss_full_mb')} MB")
        return True

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict:
        x = self.cfg["extrapolate"]
        ok = self.rows
        b0 = [r for r in ok if r["batch"] == 0]
        m_all = f3.per_row_metrics(ok)
        dl_s = sum(e - s for s, e, _ in self.intervals)
        total_b = sum(b for _, _, b in self.intervals)
        r = self.cfg["run"]
        span = (max((e for _, e, _ in self.intervals), default=0.0)
                - min((s for s, _, _ in self.intervals), default=0.0))
        windows = f3.window_rates(self.intervals, r["window_s"])
        out = {
            "experiment": self.cfg.get("experiment"), "status": self.status,
            "stop_reason": self.stop_reason, "utc_start": self.utc_start, "utc_now": utc_now(),
            "wall_s": round(self.elapsed(), 1), "config_sha256": self.cfg.get("_sha256"),
            "bundle_sha256": self.cfg.get("_bundle_sha256"),
            "platform": {"python": sys.version.split()[0], "platform": platform.platform(),
                         "cpus": os.cpu_count(), "versions": _versions()},
            "listing": self.listing, "md5_listing_used": self.md5 is not None,
            "batches": [{k: b[k] for k in ("batch", "n", "list_sha256")} for b in self.batches],
            "files_attempted": self.n_attempted, "files_ok": len(ok),
            "files_failed": len(self.failed_rows),
            "files_failed_by_status": _count(r_["status"] for r_ in self.failed_rows),
            "consecutive_file_errors_at_end": self.consecutive_file_errors,
            "errors_by_stage": self.n_errors,
            "held_out_rows_total": self.held_out_rows_total,
            "process": {"working_directory": "scratch directory (outside the output)",
                        "core_dumps": self.core_dumps},
            "download": {
                "measurement": (
                    f"CONTINUOUS (burst) download without pacing over {span:.0f} s of wall time "
                    f"(the actual duration of this run). This is NOT the sustained rate over two "
                    f"hours asked by PLAN F3; that is measured on the first production run. No "
                    f"rate beyond the measured duration is claimed."),
                "bytes_total": total_b, "download_s_total": round(dl_s, 2),
                "bytes_received_total": self.bytes_received,
                "failed_attempt_bytes_total": self.failed_bytes,
                "max_total_bytes": r["max_total_bytes"],
                "max_total_bytes_reached": self.cap_reached,
                "failed_download_s_total": round(self.failed_download_s, 2),
                "mb_per_s_overall": round(total_b / dl_s / 1e6, 3) if dl_s > 0 else None,
                "mb_per_s_over_wall_span": round(total_b / span / 1e6, 3) if span > 0 else None,
                "wall_span_s": round(span, 1),
                "window_s": r["window_s"],
                "windows": windows,
                "trend_first_vs_last_window": f3.rate_trend(windows, r["window_s"]),
            },
            "peak_rss_method": PEAK_RSS_METHOD,
            "schema": self.schema,
            "metrics_all": m_all,
            "metrics_batch0": f3.per_row_metrics(b0),
            "extrapolation": f3.extrapolate(m_all, x["total_bytes"], x["n_files"], x["total_rows"],
                                            os.cpu_count() or 1),
        }
        try:
            import pyarrow as pa
            out["arrow_pool_max_bytes"] = int(pa.default_memory_pool().max_memory() or 0)
        except Exception:
            pass
        return out

    def write_summary(self) -> dict:
        s = self.summary()
        tmp = self.p["summary.json"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, self.p["summary.json"])
        return s

    def write_batches(self, edges) -> None:
        with open(self.p["batches.json"], "w", encoding="utf-8") as f:
            json.dump({"stratum_edges_bytes": edges, "batches": self.batches}, f, indent=1)

    # ---------------------------------------------------------------- main loop
    def run(self) -> dict:
        s = self.cfg["sample"]
        self.core_dumps = disable_core_dumps()
        cwd = os.getcwd()
        os.chdir(self.scratch)               # a stray file (core, temp) lands in scratch
        try:
            files = self.load_listing()
            self.log(f"listing: {self.listing['n_files']} files, {self.listing['total_bytes']} bytes, "
                     f"sha256 {self.listing['sha256']}")
            self.load_md5()
            strata = f3.size_strata(files, s["n_strata"])
            edges = f3.stratum_edges(files, strata)
            used: set[str] = set()
            k = 0
            while not (reason := self.stop_now()):
                batch = f3.sample_batch(files, strata, s["n_files"], s["seed"], k, exclude=used)
                if not batch:
                    reason = "listing exhausted"
                    break
                used.update(b["relpath"] for b in batch)
                lsha = f3.list_sha256(b["relpath"] for b in batch)
                self.batches.append({"batch": k, "seed": [s["seed"], k], "n": len(batch),
                                     "list_sha256": lsha, "files": batch})
                self.write_batches(edges)
                self.log(f"batch {k}: {len(batch)} files, list sha256 {lsha}")
                for item in batch:
                    if (reason := self.stop_now(item["listed_bytes"])):
                        break
                    self.process(item)
                    if self.n_attempted % self.cfg["run"]["summary_every"] == 0:
                        self.write_summary()
                if reason:
                    break
                k += 1
            self.stop_reason = reason
            self.status = "aborted: fail-fast" if reason.startswith("fail-fast") else "done"
        except f3.HoldoutViolation:
            self.status = "aborted: hold-out guard"
            raise
        except Exception as e:
            self.status = f"aborted: {type(e).__name__}"
            self.error("run", e)
        finally:
            os.chdir(cwd)
            shutil.rmtree(self.scratch, ignore_errors=True)
            summ = self.write_summary()
        return summ


def _count(values) -> dict:
    out: dict = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


def _versions() -> dict:
    v = {}
    for mod in ("numpy", "pyarrow"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    cfg = json.loads(raw.decode("utf-8"))
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    return cfg
