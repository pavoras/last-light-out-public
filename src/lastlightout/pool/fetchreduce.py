"""Trusted pool entry ``fetch_reduce``: Gaia DR4 epoch-photometry archive files to
hold-out-free, lossless Parquet copies.

Per archive file named in the job arguments (validated by ``protocol.validate_args``:
archive-relative paths of a strict pattern, byte count, md5):

1. stream the file from the fixed ``BASE_URL`` into memory (never to disk), retries with
   backoff, generic User-Agent; the size must equal the listed size and the md5 the listed
   md5 (the md5 travels in the job arguments, which the job digest covers);
2. decode all columns with the locked reader ``f3.read_drop_holdout``, which drops every row
   of a held-out source right after decoding and returns only their count, then assert
   rows = open rows + held-out rows and the footer row count, and run ``f3.check_no_holdout``;
3. write the open rows with every original column, type and nullability unchanged as
   Parquet (zstd level 3, no dictionary pages), row order unchanged (the archive files are
   ordered by source_id), into an in-memory buffer. Of the footer key-value metadata only
   the schema descriptions in ``FOOTER_KEYS`` are copied, after a structural check (the
   VOTable header may describe fields and parameters but carry no table data, row count or
   statistics); anything else of the original footer is dropped and only counted. Re-read
   the buffer and check schema, row count, bit-identical values against the open rows and
   zero held-out rows with the same locked reader the pool ingest uses; only then write it
   to the job output as ``<archive file name>``;
4. record relpath, bytes, md5 check, row counts (held-out rows as a count only), output
   bytes and sha256 in ``fetch_reduce.json``. While the job runs, the records of finished
   files are kept in ``fetch_reduce.partial.json``; a later attempt of the same job on the
   same worker (``resume``, set by the worker, never by job arguments) takes over finished
   files whose sha256 still matches, after re-checking them for held-out rows.

Concurrency. Files are independent, so the job runs them as a pipeline: up to ``downloads``
files are fetched while up to ``reducers`` earlier files are reduced, each by its own thread
(Arrow and hashlib release the interpreter lock), and Arrow's own thread pool is sized to the
cores the worker grants. ``plan_concurrency`` picks both numbers at run time from the memory
cap and the cores the worker passes (``memory_bytes``, ``threads``; the worker enforces the
same cap on the process tree); with the job's declared minimum it is one reduction and one
download at a time. Every output depends only on the bytes of its own archive file, so the
outputs are byte-identical whatever the concurrency; records are kept in job order. After a
failure no new download starts; files already in memory are still reduced (and recorded for a
resume), then the job fails with the summary of the first failure.

The coordinator runs ``verify_result`` on every result before accepting it: it re-reads
each output with the locked reader and accepts only zero held-out rows and the row counts
of the record (a second barrier that does not trust the producing process).

Nothing derived from a held-out row other than its count is printed, logged or stored.
Errors leave this module as ``FetchReduceError`` carrying the file number, the stage and
the exception type only (plus the HTTP status code for HTTP errors) (never an exception message, which could hold row data). A failed
file aborts the job; the partly written output of that file is removed and the raw
download is only ever held in memory.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import queue
import re
import threading
import time
from pathlib import Path
import urllib.error
import urllib.request

from .. import f3
from ..archive import DownloadError, stream_body
from .protocol import (EPOCH_RELPATH, ERROR_SUMMARY, FETCH_RECORD, PoolError, plain_path, read_json, require,
                       validate_args, write_json)

BASE_URL = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
CHUNK_BYTES = 1 << 20
TIMEOUT_S = 60
RETRIES = 4                       # attempts per file = RETRIES + 1
BACKOFF_S = 15                    # waits 15, 30, 60, 120 s
FATAL_HTTP = {400, 401, 403, 404, 410}
COMPRESSION = "zstd"
COMPRESSION_LEVEL = 3              # measured: smaller and faster than level 1 here
PARTIAL = "fetch_reduce.partial.json"
PARTIAL_TMP = "fetch_reduce.partial.tmp"
RECORD_MAX_BYTES = 4_000_000

# Concurrency budget (plan_concurrency). Peak committed memory of one file in reduction, its
# raw download included: at most 2.71 GB process peak (interpreter baseline included) over the
# first 33 S1 jobs at one Arrow thread, about 2.2 GB on the largest file without held-out rows
# at four Arrow threads (2026-12-21); 4.24 GB for two reductions and two downloads at four
# Arrow threads. 3.0 GB leaves margin for reductions that share one Arrow pool; after a memory
# failure the worker passes memory_failures and the next attempt halves the reductions.
# BASE_BYTES: interpreter, numpy, pyarrow.
REDUCE_PEAK_BYTES = 3_000_000_000
BASE_BYTES = 350_000_000
DOWNLOADS_MAX = 2                  # parallel downloads; a second one hides latency and stalls
REDUCE_S_PER_BYTE = 5e-8           # first guess for the reduce ETA (about 11 s per 228 MB)
PROGRESS_S = 2.0
# Footer key-value metadata copied to the output: schema descriptions only. Checked on the
# archive (parquet-mr 1.17.0, 2026-12-21): these four keys, the VOTable header holds
# PARAM/FIELD/DESCRIPTION/TIMESYS/TABLE elements and no row data, row count or statistics.
FOOTER_KEYS = (b"parquet.avro.schema", b"writer.model.name", b"IVOA.VOTable-Parquet.version",
               b"IVOA.VOTable-Parquet.content")
VOTABLE_ELEMENTS = {"VOTABLE", "RESOURCE", "PARAM", "DESCRIPTION", "TIMESYS", "COOSYS", "TABLE",
                    "FIELD", "GROUP", "FIELDref", "PARAMref", "LINK"}
VOTABLE_TABLE_ATTRS = {"name", "ID", "ucd", "utype", "ref"}


class FetchReduceError(RuntimeError):
    """Job failure; the message holds file number, stage and exception type only."""


class ChecksumError(f3.DataError):
    """Size or md5 of a download differs from the listing."""


class _TooLarge(DownloadError):
    pass


class _Abort(Exception):
    """Another file of the job failed: stop this download (never reported)."""


def progress(step, steps, name, percent, rate, eta_step, eta_job):
    from .entrypoints import progress as emit
    emit(step, steps, name, round(min(max(percent, 0.0), 100.0), 1), round(max(rate, 0.0), 3),
         round(max(eta_step, 0.0), 1), round(max(eta_job, 0.0), 1))


# ------------------------------------------------------------------- download
def download(relpath, expected_bytes, expected_md5, *, opener, clock=time.perf_counter,
             sleep=time.sleep, on_bytes=None, stop=None):
    """Body of ``BASE_URL + relpath`` in memory (bytearray) after size and md5 checks.
    Network errors, a wrong size or md5 are retried RETRIES times with backoff; HTTP 400,
    401, 403, 404 and 410 are not. The buffer is allocated once at the listed size (no
    regrowth copies). ``stop`` (an Event) set: the transfer ends with ``_Abort``."""
    require(EPOCH_RELPATH.fullmatch(relpath) is not None, "invalid archive path")
    url = BASE_URL + relpath
    last = None
    for attempt in range(RETRIES + 1):
        buf = bytearray(expected_bytes)
        view = memoryview(buf)
        pos = [0]
        md5 = hashlib.md5()

        def write(b):
            end = pos[0] + len(b)
            if end > expected_bytes:
                raise _TooLarge("body longer than the listed size")
            view[pos[0]:end] = b
            pos[0] = end
            md5.update(b)
            if on_bytes is not None:
                on_bytes(end)

        def room(n):
            if stop is not None and stop.is_set():
                raise _Abort()
            if n > expected_bytes:
                raise _TooLarge("body longer than the listed size")

        try:
            dl = stream_body(url, write, opener=opener, timeout=TIMEOUT_S, chunk_bytes=CHUNK_BYTES,
                             clock=clock, before_read=room)
            if dl["bytes"] != expected_bytes:
                raise ChecksumError("size differs from the listing")
            if md5.hexdigest() != expected_md5:
                raise ChecksumError("md5 differs from the listing")
            dl["attempts"] = attempt + 1
            view.release()
            return buf, dl
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code in FATAL_HTTP:
                raise
            last = exc
        except (OSError, http.client.HTTPException, DownloadError, ChecksumError) as exc:
            last = exc
        view.release()
        del buf
        if attempt < RETRIES:
            sleep(BACKOFF_S * 2**attempt)
    raise last


# ------------------------------------------------------------- lossless check
def _bits_type(t):
    """``t`` with every floating-point type replaced by the unsigned integer of its width,
    nested types included, so that equality is bitwise (NaN payloads, signed zero)."""
    import pyarrow as pa

    if pa.types.is_floating(t):
        return {16: pa.uint16(), 32: pa.uint32(), 64: pa.uint64()}[t.bit_width]
    if pa.types.is_struct(t):
        return pa.struct([t.field(i).with_type(_bits_type(t.field(i).type)) for i in range(t.num_fields)])
    if pa.types.is_large_list(t):
        return pa.large_list(t.value_field.with_type(_bits_type(t.value_type)))
    if pa.types.is_fixed_size_list(t):
        return pa.list_(t.value_field.with_type(_bits_type(t.value_type)), t.list_size)
    if pa.types.is_list(t):
        return pa.list_(t.value_field.with_type(_bits_type(t.value_type)))
    if pa.types.is_map(t) or pa.types.is_dictionary(t) or pa.types.is_union(t):
        raise f3.DataError("column type not supported by the lossless check")
    return t


def _bitwise(column):
    import pyarrow as pa

    t = _bits_type(column.type)
    if t == column.type:
        return column
    return pa.chunked_array([c.view(t) for c in column.chunks], type=t)


def tables_identical(a, b) -> bool:
    """Same schema (metadata included) and bit-identical values, nulls in the same places."""
    if not a.schema.equals(b.schema, check_metadata=True) or a.num_rows != b.num_rows:
        return False
    return all(_bitwise(a.column(i)).equals(_bitwise(b.column(i))) for i in range(a.num_columns))


# ------------------------------------------------------------ footer metadata
def _votable_ok(value: bytes) -> bool:
    import xml.etree.ElementTree as ET

    if len(value) > 200_000 or b"<!DOCTYPE" in value or b"<!ENTITY" in value:
        return False
    try:
        root = ET.fromstring(value)
    except ET.ParseError:
        return False
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag not in VOTABLE_ELEMENTS:
            return False
        if tag == "TABLE" and not set(element.attrib) <= VOTABLE_TABLE_ATTRS:
            return False      # e.g. nrows
    return True


def _avro_ok(value: bytes) -> bool:
    try:
        schema = json.loads(value)
    except ValueError:
        return False
    return (len(value) <= 100_000 and isinstance(schema, dict) and schema.get("type") == "record"
            and isinstance(schema.get("fields"), list))


def footer_metadata(kv):
    """(copied, dropped count): the allowlisted schema descriptions of the source footer.
    A listed key whose value fails its structural check is dropped as well."""
    copied, dropped = {}, 0
    for key, value in (kv or {}).items():
        ok = key in FOOTER_KEYS and (
            _votable_ok(value) if key == b"IVOA.VOTable-Parquet.content" else
            _avro_ok(value) if key == b"parquet.avro.schema" else len(value) <= 64)
        if ok:
            copied[key] = value
        else:
            dropped += 1
    return copied, dropped


def write_parquet(table, kv, *, row_group_size, compression, compression_level):
    """Parquet bytes (pyarrow Buffer) of ``table`` with footer key-value metadata ``kv`` and
    no stored Arrow schema. Module level so that tests can inject a faulty writer."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    sink = pa.BufferOutputStream()
    # No dictionary pages: plain encoding compresses the float columns better (measured).
    with pq.ParquetWriter(sink, table.schema.remove_metadata(), compression=compression,
                          compression_level=compression_level, use_dictionary=False,
                          write_statistics=True, store_schema=False) as writer:
        writer.write_table(table.replace_schema_metadata(None), row_group_size=row_group_size)
        if kv:
            writer.add_key_value_metadata(kv)
    return sink.getvalue()


def verify_output(source, expected_rows):
    """The pool ingest contract on a written output: the locked reader finds no held-out
    row and ``expected_rows`` rows. Returns the held-out row count it computed (0)."""
    verify = f3.read_drop_holdout(source, columns=["source_id"])
    if verify.n_held_out != 0:
        raise f3.HoldoutViolation("held-out row in the output")
    if verify.n_rows != expected_rows:
        raise f3.DataError("output row count differs from the record")
    f3.check_no_holdout(verify.kept)
    return verify.n_held_out


# ------------------------------------------------------------------ one file
def reduce_file(raw, out_path, *, compression=COMPRESSION, compression_level=COMPRESSION_LEVEL):
    """Hold-out drop and lossless rewrite of one archive file held in memory (``raw``,
    bytes-like) to ``out_path``. Returns counts and output hash; ``out_path`` exists only
    after every check passed."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = pa.py_buffer(raw)
    meta = pq.ParquetFile(pa.BufferReader(source)).metadata
    schema = pq.read_schema(pa.BufferReader(source))
    rg_rows = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
    result = f3.read_drop_holdout(pa.BufferReader(source))
    del source
    if isinstance(raw, bytearray):
        try:
            raw.clear()           # the raw download is not needed after decoding
        except BufferError:       # still referenced by Arrow: kept until the caller drops it
            pass
    kept = result.kept
    n_rows, n_held, n_open = result.n_rows, result.n_held_out, kept.num_rows
    del result
    if n_rows != meta.num_rows:
        raise f3.DataError("decoded rows differ from the footer")
    if n_open + n_held != n_rows:
        raise f3.DataError("open plus held-out rows differ from all rows")
    f3.check_no_holdout(kept)
    if not kept.schema.equals(schema, check_metadata=True):
        raise f3.DataError("schema changed by the reader")
    sid = kept.column("source_id").to_numpy()
    ordered = bool(sid.size < 2 or np.all(sid[1:] >= sid[:-1]))
    del sid

    kv, kv_dropped = footer_metadata(meta.metadata)
    expected_schema = schema.with_metadata(kv)
    out = write_parquet(kept, kv, row_group_size=max(rg_rows + [1]), compression=compression,
                        compression_level=compression_level)
    check = pq.ParquetFile(pa.BufferReader(out))
    if not check.schema_arrow.equals(expected_schema, check_metadata=True):
        raise f3.DataError("output schema differs from the source schema")
    if (check.metadata.metadata or {}) != kv:
        raise f3.DataError("output key-value metadata differs from the copied footer")
    if check.metadata.num_rows != n_open:
        raise f3.DataError("output row count differs")
    reference = kept.replace_schema_metadata(kv)
    offset = 0
    for i in range(check.metadata.num_row_groups):
        part = check.read_row_group(i, use_threads=True)
        if not tables_identical(part, reference.slice(offset, part.num_rows)):
            raise f3.DataError("output values differ from the open rows")
        offset += part.num_rows
        del part
    if offset != n_open:
        raise f3.DataError("output row groups do not cover the open rows")
    out_rg = check.metadata.num_row_groups
    del check, kept, reference
    # The pool ingest contract, checked with the same locked reader the ingest uses.
    out_held = verify_output(pa.BufferReader(out), n_open)

    sha = hashlib.sha256(out).hexdigest()
    size = out.size
    try:
        with open(out_path, "xb") as stream:
            stream.write(out)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            os.remove(out_path)
        except FileNotFoundError:
            pass
        raise
    return {"rows": n_rows, "open_rows": n_open, "held_out_rows_dropped": n_held,
            "output_held_out_rows": out_held, "row_groups_in": len(rg_rows), "row_groups_out": out_rg,
            "footer_keys_copied": len(kv), "footer_keys_dropped": kv_dropped,
            "open_source_id_nondecreasing": ordered, "output_bytes": int(size),
            "output_sha256": sha}


def _release_arrow():
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def _peak_memory():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return {k: int(getattr(info, k)) for k in ("peak_wset", "peak_pagefile", "rss")
                if hasattr(info, k)}
    except Exception:
        return None


# ------------------------------------------------------------------ the entry
def _error_summary(i, n, stage, exc) -> str:
    """File number, stage, exception type and HTTP status: no message, no row data."""
    text = f"file {i} of {n} stage {stage}: {type(exc).__name__}"
    code = getattr(exc, "code", None) if isinstance(exc, urllib.error.HTTPError) else None
    if isinstance(code, int) and 100 <= code <= 599:
        text += f" {code}"
    return text if ERROR_SUMMARY.fullmatch(text) else f"file {i} of {n} stage {stage}: Error"


def _write_partial(output, records):
    tmp = os.path.join(output, PARTIAL_TMP)
    with open(tmp, "wb") as stream:
        stream.write(json.dumps({"files": records}, sort_keys=True).encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, os.path.join(output, PARTIAL))


def _resume_records(resume, output):
    """Records of finished files of an earlier attempt of this job, by relpath. ``resume``
    comes from the worker (an earlier staging directory beside ``output``), never from the
    job arguments; anything unexpected means no resume."""
    if not resume:
        return None, {}
    try:
        resume, output = Path(resume), Path(output)
        plain_path(resume)
        require(resume.is_dir() and resume.name != output.name
                and re.fullmatch(r"[0-9a-f]{32}", resume.name) is not None
                and resume.resolve().parent == output.resolve().parent, "invalid resume directory")
        record = resume / PARTIAL
        require(plain_path(record).st_size <= RECORD_MAX_BYTES, "partial record too large")
        files = read_json(record)["files"]
        require(isinstance(files, list), "invalid partial record")
        return resume, {r["relpath"]: r for r in files if isinstance(r, dict) and "relpath" in r}
    except (OSError, ValueError, KeyError, TypeError, PoolError):
        return None, {}


def _take_over(resume, output, item, old):
    """Move a finished output of an earlier attempt into ``output`` after checking that it
    is the file the record names (sha256) and still holds no held-out row. None if not."""
    name = item["relpath"].rsplit("/", 1)[1]
    if not (old.get("bytes") == item["bytes"] and old.get("md5") == item["md5"]
            and old.get("output") == name and isinstance(old.get("open_rows"), int)
            and isinstance(old.get("output_sha256"), str)):
        return None
    source = resume / name
    try:
        info = plain_path(source)
    except OSError:
        return None
    if info.st_size != old.get("output_bytes"):
        return None
    with open(source, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != old["output_sha256"]:
            return None
    verify_output(str(source), old["open_rows"])
    os.replace(source, os.path.join(output, name))
    return dict(old, resumed=True)


def plan_concurrency(memory_bytes, threads, n_files, max_file_bytes):
    """(reducers, downloads): files reduced at once and downloads at once, chosen so that
    ``BASE_BYTES + reducers * REDUCE_PEAK_BYTES + downloads * max_file_bytes`` stays within
    ``memory_bytes``, with reducers at most ``threads`` (the cores the worker grants) and at
    most the number of files. Without a memory figure, or below the budget of one reduction
    plus one download, it is (1, 1): what the job's declared ram_gb covers."""
    if not memory_bytes:
        return 1, 1
    for downloads in range(min(DOWNLOADS_MAX, n_files), 0, -1):
        reducers = (memory_bytes - BASE_BYTES - downloads * max_file_bytes) // REDUCE_PEAK_BYTES
        if reducers >= 1:
            return int(min(reducers, max(int(threads), 1), n_files)), downloads
    return 1, 1


class _Pipeline:
    """Downloads and reductions of one job in threads; records kept by job position."""

    def __init__(self, output, files, todo, reducers, downloads, opener, clock, sleep, done):
        self.output, self.files, self.todo = output, files, todo
        self.n = len(files)
        self.reducers, self.downloads = reducers, downloads
        self.opener, self.clock, self.sleep = opener, clock, sleep
        self.records = done                  # job position -> record (taken-over files)
        self.resumed = len(done)
        self.lock = threading.Lock()
        self.emit_lock = threading.Lock()
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.failure = None                  # summary of the first failure (text only)
        self.next = 0
        self.live_downloaders = downloads
        self.ready = queue.Queue()
        self.tokens = threading.Semaphore(reducers + downloads)   # raw files in memory
        self.state = {}                      # job position -> phase, bytes, times
        self.reduced = [0, 0.0]              # bytes, seconds of finished reductions
        self.fetched = 0
        self.started = clock()

    # ------------------------------------------------------------------ progress
    def _snapshot(self):
        now = self.clock()
        with self.lock:
            per_byte = (self.reduced[1] / self.reduced[0]) if self.reduced[0] else REDUCE_S_PER_BYTE
            units, fetching, reducing, left = 0.0, 0, 0, []
            fetched = self.fetched
            for i, st in self.state.items():
                size = self.files[i]["bytes"]
                expected = size * per_byte
                if st["phase"] == "download":
                    fetching += 1
                    fetched += st["got"]
                    units += 0.5 * st["got"] / size
                    rate = st["got"] / max(now - st["t0"], 1e-6)
                    left.append((size - st["got"]) / max(rate, 1e3) + expected)
                elif st["phase"] == "ready":
                    units += 0.5
                    left.append(expected)
                elif st["phase"] == "reduce":
                    reducing += 1
                    elapsed = now - st["t1"]
                    units += 0.5 + 0.5 * min(0.95, elapsed / max(expected, 1e-6))
                    left.append(max(expected - elapsed, 0.0))
            done = len(self.records)
            work = self.n - self.resumed
            frac = (done - self.resumed + units) / work if work else 1.0
        elapsed = max(now - self.started, 1e-6)
        rate = fetched / elapsed / 1e6
        if frac >= 0.01:
            eta_job = elapsed * (1.0 - frac) / frac
        else:
            todo_bytes = sum(self.files[i]["bytes"] for i in self.todo)
            eta_job = todo_bytes * (per_byte / self.reducers + 1 / max(rate * 1e6, 5e6))
        percent = 100.0 if done == self.n else min(99.9, 100.0 * (self.resumed + frac * work) / self.n)
        return {"done": done, "fetching": fetching, "reducing": reducing, "percent": percent,
                "rate": rate, "eta_step": min(left) if left else 0.0, "eta_job": eta_job}

    def tick(self, finished=None):
        """One progress line: the job state, or (``finished``) a file that just ended."""
        s = self._snapshot()
        with self.emit_lock:
            if finished is not None:
                progress(max(s["done"], 1), self.n, f"file {finished + 1} of {self.n}", 100.0,
                         s["rate"], 0.0, s["eta_job"])
            else:
                progress(min(s["done"] + 1, self.n), self.n,
                         f"{s['done']} of {self.n} done {s['reducing']} reducing {s['fetching']} fetching",
                         s["percent"], s["rate"], s["eta_step"], s["eta_job"])

    # ------------------------------------------------------------------ failures
    def _fail(self, i, stage, exc):
        summary = _error_summary(i + 1, self.n, stage, exc)     # text only, no exception kept
        with self.lock:
            if self.failure is None:
                self.failure = summary
        self.stop.set()

    def _sleep(self, seconds):
        if self.sleep is time.sleep:
            if self.stop.wait(seconds):
                raise _Abort()
        else:
            self.sleep(seconds)
            if self.stop.is_set():
                raise _Abort()

    # ------------------------------------------------------------------ workers
    def _downloader(self):
        try:
            while True:
                self.tokens.acquire()
                with self.lock:
                    if self.stop.is_set() or self.next >= len(self.todo):
                        self.tokens.release()
                        return
                    i = self.todo[self.next]
                    self.next += 1
                    self.state[i] = {"phase": "download", "got": 0, "t0": self.clock()}
                item = self.files[i]

                def on_bytes(got, i=i):
                    self.state[i]["got"] = got

                try:
                    raw, dl = download(item["relpath"], item["bytes"], item["md5"], opener=self.opener,
                                       clock=self.clock, sleep=self._sleep, on_bytes=on_bytes,
                                       stop=self.stop)
                except _Abort:
                    with self.lock:
                        del self.state[i]
                    self.tokens.release()
                    return
                except Exception as exc:
                    with self.lock:
                        del self.state[i]
                    self._fail(i, "download", exc)
                    self.tokens.release()
                    return
                with self.lock:
                    self.state[i] = {"phase": "ready"}
                    self.fetched += item["bytes"]
                self.ready.put((i, raw, dl))
                del raw
        finally:
            with self.lock:
                self.live_downloaders -= 1
                last = self.live_downloaders == 0
            if last:
                for _ in range(self.reducers):
                    self.ready.put(None)
            self.wake.set()

    def _reducer(self):
        try:
            while True:
                task = self.ready.get()
                if task is None:
                    return
                i, raw, dl = task
                del task
                item = self.files[i]
                name = item["relpath"].rsplit("/", 1)[1]
                stage = "reduce"
                try:
                    # Files already in memory are reduced even after a failure elsewhere
                    # (their records let a later attempt resume without a new download).
                    with self.lock:
                        self.state[i] = {"phase": "reduce", "t1": self.clock()}
                    t1 = self.clock()
                    reduced = reduce_file(raw, os.path.join(self.output, name))
                    del raw
                    seconds = self.clock() - t1
                    rec = {"relpath": item["relpath"], "bytes": dl["bytes"], "md5": item["md5"],
                           "md5_ok": True, "attempts": dl["attempts"],
                           "last_modified": dl["last_modified"],
                           "download_s": round(dl["seconds"], 3),
                           "reduce_s": round(seconds, 3), "output": name, "resumed": False,
                           **reduced}
                    stage = "record"
                    with self.lock:
                        self.records[i] = rec
                        del self.state[i]
                        self.reduced[0] += item["bytes"]
                        self.reduced[1] += seconds
                        _write_partial(self.output, [self.records[k] for k in sorted(self.records)])
                    self.tick(finished=i)
                except Exception as exc:
                    with self.lock:
                        self.state.pop(i, None)
                    self._fail(i, stage, exc)
                finally:
                    raw = None
                    _release_arrow()
                    self.tokens.release()
        finally:
            self.wake.set()

    def run(self):
        threads = ([threading.Thread(target=self._downloader, daemon=True) for _ in range(self.downloads)]
                   + [threading.Thread(target=self._reducer, daemon=True) for _ in range(self.reducers)])
        for thread in threads:
            thread.start()
        last = self.clock()
        while any(thread.is_alive() for thread in threads):
            self.wake.wait(min(0.25, PROGRESS_S))
            self.wake.clear()
            if self.clock() - last >= PROGRESS_S:
                last = self.clock()
                self.tick()
        for thread in threads:
            thread.join()
        return self.failure


def fetch_reduce(output, *, files, md5_listing_sha256, list_sha256=None, resume=None,
                 memory_bytes=None, threads=1, memory_failures=0, opener=None,
                 clock=time.perf_counter, sleep=time.sleep):
    """Process every file of the job; see the module docstring. ``memory_bytes``,
    ``threads`` and ``memory_failures`` come from the worker (its memory cap for this job,
    the cores it grants, earlier attempts of this job that failed for memory), never from
    the job arguments. Each memory failure halves the parallel reductions (at least one);
    with one reduction left, one download."""
    args = {"files": files, "md5_listing_sha256": md5_listing_sha256}
    if list_sha256 is not None:
        args["list_sha256"] = list_sha256
    validate_args("fetch_reduce", args)
    import pyarrow as pa

    opener = opener or urllib.request.build_opener().open
    n = len(files)
    threads = max(1, int(threads or 1))
    reducers, downloads = plan_concurrency(memory_bytes, threads, n, max(item["bytes"] for item in files))
    memory_failures = max(0, int(memory_failures or 0))
    if memory_failures:
        reducers >>= min(memory_failures, 16)
        if reducers < 1:            # halved below one reduction: one download as well
            reducers, downloads = 1, 1
    resume_dir, earlier = _resume_records(resume, output)
    started = clock()
    taken = {}
    for i, item in enumerate(files):
        if item["relpath"] not in earlier:
            continue
        try:
            rec = _take_over(resume_dir, output, item, earlier[item["relpath"]])
            if rec is not None:
                taken[i] = rec
                _write_partial(output, [taken[k] for k in sorted(taken)])
        except Exception as exc:
            raise FetchReduceError(_error_summary(i + 1, n, "resume", exc)) from None
    todo = [i for i in range(n) if i not in taken]
    arrow_threads = pa.cpu_count()
    pa.set_cpu_count(threads)
    try:
        pipeline = _Pipeline(output, files, todo, reducers, downloads, opener, clock, sleep, taken)
        pipeline.tick()
        failure = pipeline.run()
    finally:
        pa.set_cpu_count(arrow_threads)
    if failure is not None:
        raise FetchReduceError(failure) from None
    pipeline.tick()
    records = [pipeline.records[i] for i in range(n)]
    try:
        for leftover in (PARTIAL, PARTIAL_TMP):
            if os.path.exists(os.path.join(output, leftover)):
                os.remove(os.path.join(output, leftover))
        write_json(os.path.join(output, FETCH_RECORD), {
            "entry": "fetch_reduce", "base_url": BASE_URL, "md5_listing_sha256": md5_listing_sha256,
            "list_sha256": list_sha256,
            "writer": {"compression": COMPRESSION, "compression_level": COMPRESSION_LEVEL,
                       "use_dictionary": False, "pyarrow": pa.__version__,
                       "reader": "lastlightout.f3.read_drop_holdout",
                       "footer_keys": [k.decode("ascii") for k in FOOTER_KEYS]},
            "concurrency": {"reducers": reducers, "downloads": downloads, "arrow_threads": threads,
                            "memory_bytes": memory_bytes, "memory_failures": memory_failures},
            "files": records,
            "totals": {"files": n, "bytes": sum(r["bytes"] for r in records),
                       "rows": sum(r["rows"] for r in records),
                       "open_rows": sum(r["open_rows"] for r in records),
                       "held_out_rows_dropped": sum(r["held_out_rows_dropped"] for r in records),
                       "output_bytes": sum(r["output_bytes"] for r in records),
                       "resumed_files": sum(bool(r.get("resumed")) for r in records),
                       "wall_s": round(clock() - started, 3)},
            "process_memory": _peak_memory()})
    except Exception as exc:
        raise FetchReduceError(_error_summary(n, n, "record", exc)) from None


# --------------------------------------------------------- coordinator barrier
def verify_result(directory, args):
    """Second barrier, run by the coordinator on a staged result before accepting it.
    Re-reads every output with the locked reader (held-out rows are counted here, not taken
    from the record) and checks the record against the job arguments. Raises PoolError
    with a fixed message; never echoes row data."""
    directory = Path(directory)
    try:
        record_path = directory / FETCH_RECORD
        require(plain_path(record_path).st_size <= RECORD_MAX_BYTES, "record too large")
        record = read_json(record_path)
        require(record.get("entry") == "fetch_reduce" and record.get("base_url") == BASE_URL
                and record.get("md5_listing_sha256") == args["md5_listing_sha256"],
                "record does not match the job")
        recs = record.get("files")
        require(isinstance(recs, list) and len(recs) == len(args["files"]), "record file list")
        totals = {"rows": 0, "open_rows": 0, "held_out_rows_dropped": 0}
        for item, rec in zip(args["files"], recs):
            name = item["relpath"].rsplit("/", 1)[1]
            require(isinstance(rec, dict) and rec.get("relpath") == item["relpath"]
                    and rec.get("bytes") == item["bytes"] and rec.get("md5") == item["md5"]
                    and rec.get("output") == name, "record does not match the job files")
            counts = [rec.get(k) for k in totals]
            require(all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts)
                    and counts[0] == counts[1] + counts[2], "record row counts inconsistent")
            path = directory / name
            plain_path(path)
            held = verify_output(str(path), rec["open_rows"])
            require(held == 0 and rec.get("output_held_out_rows") == 0, "held-out rows in result")
            for k in totals:
                totals[k] += rec[k]
        return totals
    except PoolError:
        raise
    except Exception as exc:
        raise PoolError(f"result content check failed: {type(exc).__name__}") from None
