"""The one reader of sample content: archive files and everything computed from single files.

Every function checks the name before the first byte is read, then the source ids of what was
decoded (``testlock``), so that a file under a wrong name is refused too. ``lock``: path of a
committed lock, needed for test files only. ``sha``: expected sha256 of the bytes.

``total=True`` is for tables and models over a whole run, whose names hold no file of the
sample; a name that does hold one is checked all the same, and so are the source ids.
A static test (``tests/test_testlock.py``) refuses other ways to read such files.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

from . import testlock

CHUNK = 8 << 20
ID_COLUMNS = ("source_id", "sid")


class ChainError(RuntimeError):
    """An input is missing, incomplete or does not verify: the step refuses."""


def read_bytes_retry(path, retries=5, backoff_s=2.0, sleep=time.sleep) -> bytearray:
    """The whole file in memory, read in chunks. An OSError (e.g. a dropped network share)
    is retried up to ``retries`` times with backoff ``backoff_s * 2**k``, reopening the file
    and continuing at the offset reached; the size must not change between attempts."""
    buf = bytearray()
    size = None
    attempt = 0
    while True:
        try:
            with open(path, "rb") as f:
                st = os.fstat(f.fileno()).st_size
                if size is None:
                    size = st
                elif st != size:
                    raise ValueError("input size changed between read attempts")
                f.seek(len(buf))
                while True:
                    b = f.read(CHUNK)
                    if not b:
                        break
                    buf += b
            if len(buf) != size:
                raise OSError("short read")
            return buf
        except OSError:
            if attempt >= retries:
                raise
            sleep(backoff_s * 2 ** attempt)
            attempt += 1


def _check_name(path, lock, total) -> None:
    if not total or "EpochPhotometry" in str(path):
        testlock.require_open(path, lock)


def read(path, sha=None, *, lock=None, total=False, retries=5, backoff_s=2.0) -> bytearray:
    """Bytes of a file; the caller decodes them with a function of this module."""
    _check_name(path, lock, total)
    buf = read_bytes_retry(path, retries, backoff_s)
    if sha is not None and hashlib.sha256(buf).hexdigest() != sha:
        raise ChainError(f"input {Path(path).name.split('.', 1)[-1]} differs from its upstream stamp")
    return buf


def _table(buf, columns, lock):
    import pyarrow as pa
    import pyarrow.parquet as pq
    tab = pq.read_table(pa.BufferReader(pa.py_buffer(buf)), columns=columns)
    for name in ID_COLUMNS:
        if name in tab.column_names:
            testlock.require_open_ids(tab.column(name).to_numpy(), lock)
    return tab


def table(path, sha=None, *, columns=None, lock=None, total=False):
    """A Parquet table (V files, scores, rows)."""
    return _table(read(path, sha, lock=lock, total=total), columns, lock)


def arrays(path, sha=None, *, lock=None, total=False) -> tuple[dict, dict]:
    """(arrays, meta) of an npz file; ``meta`` is empty without ``_meta``."""
    from . import vproduct as VP
    a, meta = VP.load_npz(io.BytesIO(read(path, sha, lock=lock, total=total)))
    for name in ID_COLUMNS:
        if name in a:
            testlock.require_open_ids(a[name], lock)
    return a, meta


def doc(path, sha=None, *, lock=None, total=False):
    """A JSON file (counts)."""
    return json.loads(bytes(read(path, sha, lock=lock, total=total)))


def shard(path, sha=None, *, columns=None, lock=None, retries=5, backoff_s=2.0, stream=False,
          differs="input shard differs from its record"):
    """``f3.ReadResult`` of an archive file: held-out sources dropped, then the ids checked. The
    bytes that were hashed are the bytes decoded. ``stream``: hash and decode from the open file
    (less memory, no retry)."""
    from . import f3
    if stream:
        testlock.require_open(path, lock)
        with open(path, "rb") as f:
            if sha is not None and hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ChainError(differs)
            f.seek(0)
            return _decode(f, columns, lock)
    import pyarrow as pa
    buf = read(path, lock=lock, retries=retries, backoff_s=backoff_s)
    if sha is not None and hashlib.sha256(buf).hexdigest() != sha:
        raise ChainError(differs)
    return _decode(pa.BufferReader(pa.py_buffer(buf)), columns, lock)


def _decode(source, columns, lock):
    from . import f3
    res = f3.read_drop_holdout(source, columns=columns)
    f3.check_no_holdout(res.kept)
    testlock.require_open_ids(res.kept.column("source_id").to_numpy(), lock)
    return res


def decode_shard(buf, columns=None, lock=None):
    """``shard`` for bytes from ``read``, when the caller hashes them itself."""
    import pyarrow as pa
    return _decode(pa.BufferReader(pa.py_buffer(buf)), columns, lock)


def rows(path, lock=None):
    """``vproduct.Rows`` of a file of open rows, row group by row group."""
    from . import vproduct as VP
    testlock.require_open(path, lock)
    out = VP.read_table_rows(path)
    testlock.require_open_ids(out.sid, lock)
    return out
