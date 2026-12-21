"""Trusted pool entry ``fetch_reduce``: Gaia DR4 epoch-photometry archive files to
hold-out-free, lossless Parquet copies.

Per archive file named in the job arguments (validated by ``protocol.validate_args``:
archive-relative paths of a strict pattern, byte count, md5):

1. stream the file from the fixed ``BASE_URL`` into memory (never to disk), one connection
   per job, retries with backoff, generic User-Agent; the size must equal the listed size and
   the md5 the listed md5 (the md5 travels in the job arguments, which the job digest covers);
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
import re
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


def progress(step, steps, name, percent, rate, eta_step, eta_job):
    from .entrypoints import progress as emit
    emit(step, steps, name, round(min(max(percent, 0.0), 100.0), 1), round(max(rate, 0.0), 3),
         round(max(eta_step, 0.0), 1), round(max(eta_job, 0.0), 1))


# ------------------------------------------------------------------- download
def download(relpath, expected_bytes, expected_md5, *, opener, clock=time.perf_counter,
             sleep=time.sleep, on_bytes=None):
    """Body of ``BASE_URL + relpath`` in memory (bytearray) after size and md5 checks.
    Network errors, a wrong size or md5 are retried RETRIES times with backoff; HTTP 400,
    401, 403, 404 and 410 are not."""
    require(EPOCH_RELPATH.fullmatch(relpath) is not None, "invalid archive path")
    url = BASE_URL + relpath
    last = None
    for attempt in range(RETRIES + 1):
        buf = bytearray()
        md5 = hashlib.md5()

        def write(b):
            buf.extend(b)
            md5.update(b)
            if on_bytes is not None:
                on_bytes(len(buf))

        def room(n):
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
            return buf, dl
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code in FATAL_HTTP:
                raise
            last = exc
        except (OSError, http.client.HTTPException, DownloadError, ChecksumError) as exc:
            last = exc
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


def fetch_reduce(output, *, files, md5_listing_sha256, resume=None, opener=None,
                 clock=time.perf_counter, sleep=time.sleep):
    """Process every file of the job in order; see the module docstring."""
    validate_args("fetch_reduce", {"files": files, "md5_listing_sha256": md5_listing_sha256})
    import pyarrow as pa

    opener = opener or urllib.request.build_opener().open
    n = len(files)
    total_bytes = sum(item["bytes"] for item in files)
    resume_dir, earlier = _resume_records(resume, output)
    records = []
    started = clock()
    done_bytes = 0
    for i, item in enumerate(files, 1):
        relpath, name = item["relpath"], item["relpath"].rsplit("/", 1)[1]
        out_path = os.path.join(output, name)
        t0 = clock()

        def report(got, percent=None, i=i, item=item, t0=t0):
            now = clock()
            rate = got / max(now - t0, 1e-6) / 1e6
            job_rate = (done_bytes + got) / max(now - started, 1e-6) / 1e6
            left_file = (item["bytes"] - got) / 1e6 / max(rate, 1e-3)
            left_job = (total_bytes - done_bytes - got) / 1e6 / max(job_rate, 1e-3)
            pct = 80.0 * got / item["bytes"] if percent is None else percent
            progress(i, n, f"file {i} of {n}", pct, rate, left_file, left_job)

        last = [0.0]

        def on_bytes(got):
            if clock() - last[0] >= 2.0:
                last[0] = clock()
                report(got)

        rec = None
        stage = "resume"
        try:
            report(0)
            if relpath in earlier:
                rec = _take_over(resume_dir, output, item, earlier[relpath])
            if rec is None:
                stage = "download"
                raw, dl = download(relpath, item["bytes"], item["md5"], opener=opener, clock=clock,
                                   sleep=sleep, on_bytes=on_bytes)
                report(item["bytes"], 80.0)
                stage = "reduce"
                t1 = clock()
                reduced = reduce_file(raw, out_path)
                del raw
                _release_arrow()
                rec = {"relpath": relpath, "bytes": dl["bytes"], "md5": item["md5"],
                       "md5_ok": True, "attempts": dl["attempts"],
                       "last_modified": dl["last_modified"],
                       "download_s": round(dl["seconds"], 3),
                       "reduce_s": round(clock() - t1, 3), "output": name, "resumed": False,
                       **reduced}
            records.append(rec)
            stage = "record"
            _write_partial(output, records)
        except Exception as exc:
            raise FetchReduceError(_error_summary(i, n, stage, exc)) from None
        done_bytes += item["bytes"]
        report(item["bytes"], 100.0)
    try:
        for leftover in (PARTIAL, PARTIAL_TMP):
            if os.path.exists(os.path.join(output, leftover)):
                os.remove(os.path.join(output, leftover))
        write_json(os.path.join(output, FETCH_RECORD), {
            "entry": "fetch_reduce", "base_url": BASE_URL, "md5_listing_sha256": md5_listing_sha256,
            "writer": {"compression": COMPRESSION, "compression_level": COMPRESSION_LEVEL,
                       "use_dictionary": False, "pyarrow": pa.__version__,
                       "reader": "lastlightout.f3.read_drop_holdout",
                       "footer_keys": [k.decode("ascii") for k in FOOTER_KEYS]},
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
