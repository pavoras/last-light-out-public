"""Lock on the test files of the 10 % sample (S1X, D011).

Role of a file, from its archive path (``data/region=.../EpochPhotometry_....parquet``):

    s1     one of the 348 files of S1
    test   new file with int(sha256(SALT + ":" + path)) mod 8 < 3
    open   any other new file

``require_open(name)`` is called before the bytes of a shard, or of anything computed from one
shard, are read. It raises for a test file and for every name that does not name exactly one
file of the sample: unknown names, job folders, names of two files. ``require_open_ids(ids)``
does the same for source ids, by the id range of every file (``RANGES``, from the file index;
the ranges are disjoint). ``sample.py`` uses both and is the only reader of sample content.

A test file opens only with ``lock=PATH``, a JSON file of this repository, committed and
unmodified, with the keys of ``LOCK_KEYS``:

    format       LOCK_FORMAT
    commit       full hash of the commit that holds the frozen code, an ancestor of HEAD
    code_sha256  ``code_sha256`` of that commit; src/ and scripts/ must still equal it
    inputs       {path: sha256} of every frozen input. In the repository: relative path, sha256
                 with line ends as LF, the same in that commit, at HEAD and on disk. Outside:
                 absolute path, sha256 of the bytes

``open_lock`` checks all of it once per process and returns a ``Lock``. A run takes its settings
through ``Lock.check`` or ``Lock.read``: a file that is not in ``inputs``, or no longer equals
it, is refused at use. Every opening is written to ``LOG`` before the first byte is read, and
the calling program must lie in src/ or scripts/.

No other way exists: no environment variable, no default path. The download jobs (``pool``) do
not import this module; they write open rows and counts and show nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import sysconfig
import time
from functools import lru_cache
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SALT = "LLO-S1X-role-2026-12-22"
LISTS = {"s1": ("experiments/S1/files.txt",
                "662258f7878ba42793797ed26979af585db05ed16734fb850d1e638fc39ff130"),
         "all": ("experiments/S1X/files.txt",
                 "3283550bbb9cd2580cd4c03eef07c5ed43569fba7ac9d6d884eeed967d35cd90")}
RANGES = ("experiments/S1X/ranges.csv", "60d98c8a2a0e5f73beeb002add075404199477c62c766142a20a2ad31e586a67")
LOG = "experiments/S1X/openings.csv"
LOG_HEADER = "time_utc,path,lock_sha256,script\n"
LOCK_FORMAT = "llo-testlock/2"
LOCK_KEYS = ("format", "commit", "code_sha256", "inputs")
CODE_DIRS = ("src", "scripts")


class LockedFile(RuntimeError):
    """A test file without a valid lock."""


class UnknownFile(RuntimeError):
    """A name that does not name exactly one file of the sample."""


class LockError(RuntimeError):
    """A lock file that does not hold."""


def _lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ roles
def is_test_path(path: str) -> bool:
    return int(_sha(f"{SALT}:{path}".encode()), 16) % 8 < 3


def _pinned(rel: str, want: str) -> list[str]:
    try:
        data = _lf((ROOT / rel).read_bytes())
    except OSError:
        raise UnknownFile(f"{rel} is missing") from None
    if _sha(data) != want:
        raise UnknownFile(f"{rel} is not the pinned file")
    return data.decode("ascii").splitlines()


@lru_cache(maxsize=1)
def roles() -> dict[str, tuple[str, str]]:
    """File stem -> (archive path, role) for the whole sample."""
    s1, out = set(_pinned(*LISTS["s1"])), {}
    for path in _pinned(*LISTS["all"]):
        role_ = "s1" if path in s1 else "test" if is_test_path(path) else "open"
        out[PurePosixPath(path).stem] = (path, role_)
    return out


def file_of(name) -> tuple[str, str]:
    """(archive path, role) of the one file that ``name`` names: archive path, file name, stem,
    or the name or path of a file derived from it (``<stem>.dev.v.parquet``, ``parts/<stem>...``)."""
    text = os.fspath(name).replace("\\", "/")
    stems = set(re.findall(r"EpochPhotometry\w*", text))
    if not stems:
        raise UnknownFile(f"{PurePosixPath(text).name!r} names no file of the sample (a job folder holds several)")
    if len(stems) > 1:
        raise UnknownFile("the name holds more than one file")
    stem = stems.pop()
    if stem not in PurePosixPath(text).name:
        raise UnknownFile("the file is named by a folder only")
    if stem not in roles():
        raise UnknownFile(f"{stem} is not in the sample")
    path, role_ = roles()[stem]
    if "region=" in text and f"/{path}" != f"/{text}"[-len(path) - 1:]:
        raise UnknownFile(f"{stem} is not at this archive path")
    return path, role_


def role(path) -> str:
    """"s1", "open" or "test"."""
    return file_of(path)[1]


@lru_cache(maxsize=1)
def ranges():
    """(first id, last id, path, is a test file) of every file, sorted by id."""
    import numpy as np
    rows = [line.split(",") for line in _pinned(*RANGES)[1:]]
    lo, hi = (np.array([int(r[k]) for r in rows], np.int64) for k in (1, 2))
    if (lo > hi).any() or (hi[:-1] >= lo[1:]).any() or {r[0]: r[3] for r in rows} != dict(roles().values()):
        raise UnknownFile("the id ranges overlap or do not belong to the file list")
    return lo, hi, [r[0] for r in rows], np.array([r[3] == "test" for r in rows])


def require_open(name, lock=None) -> None:
    """Return if the file may be read, else raise (``LockedFile``, ``UnknownFile``, ``LockError``)."""
    names = [name]
    if os.path.islink(name):
        names.append(os.path.realpath(name))
    _open([path for path, role_ in map(file_of, names) if role_ == "test"], lock)


def require_open_ids(ids, lock=None) -> None:
    """The same for source ids. Ids outside the files of the sample pass."""
    import numpy as np
    ids = np.asarray(ids)
    if ids.size == 0:
        return
    if ids.dtype.kind not in "iu":
        raise UnknownFile("source ids must be integers")
    if ids.dtype.kind == "u" and ids.max() > np.iinfo(np.int64).max:
        raise UnknownFile("source id out of range")
    lo, hi, paths, test = ranges()
    ids = ids.astype(np.int64).ravel()
    k = np.searchsorted(lo, ids, side="right") - 1
    k = np.unique(k[(k >= 0) & (ids <= hi[k])])
    _open([paths[i] for i in k[test[k]]], lock)


def _open(test_paths, lock) -> None:
    if test_paths:
        if lock is None:
            raise LockedFile("test file of the sample: closed until the lock is committed")
        open_lock(lock).record(test_paths)


def skip_test(names, lock=None) -> tuple[list, int]:
    """For walks over folders that hold open and test files: the names that may be read without
    a lock and the number of test files left out. With a lock nothing is left out."""
    names = list(names)
    kept = names if lock is not None else [n for n in names if role(n) != "test"]
    return kept, len(names) - len(kept)


# ------------------------------------------------------------------ lock file
def _git(*args, data=None) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    try:
        return subprocess.run(["git", "--no-replace-objects", *args], cwd=ROOT, env=env, input=data, capture_output=True,
                              check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        raise LockError(f"git {args[0]} failed: not committed, or no repository") from None


def _blobs(specs) -> list[bytes]:
    """Contents (LF) of ``commit:path`` objects, in one call."""
    specs = list(specs)
    if any("\n" in s for s in specs):
        raise LockError("line end in a path")
    raw, out, at = _git("cat-file", "--batch", data="".join(f"{s}\n" for s in specs).encode()), [], 0
    for _ in specs:
        end = raw.index(b"\n", at)
        head = raw[at:end].split()
        if len(head) != 3 or head[1] != b"blob":
            raise LockError("a frozen file is not committed")
        out.append(_lf(raw[end + 1:end + 1 + int(head[2])]))
        at = end + 2 + int(head[2])
    return out


def _rel(path) -> str | None:
    """Path below ROOT with forward slashes; None for a file outside."""
    try:
        return Path(os.path.abspath(ROOT / path)).relative_to(ROOT).as_posix()
    except ValueError:
        return None


def _on_disk(rel: str, what: str) -> bytes:
    path = ROOT / rel
    try:
        data = _lf(path.read_bytes())
    except OSError:
        raise LockError(f"{what} is missing") from None
    if path.is_symlink() or path.resolve() != ROOT.resolve() / rel:
        raise LockError(f"{what} is a link")
    return data


def _code_hash(items) -> str:
    return _sha("".join(f"{p}\0{_sha(_lf(d))}\n" for p, d in sorted(items)).encode())


def code_sha256(commit: str) -> str:
    """One sha256 over all Python files below ``CODE_DIRS`` in ``commit``."""
    names = _git("ls-tree", "-r", "-z", "--name-only", commit, "--", *CODE_DIRS).decode().split("\0")
    names = [n for n in names if n.endswith(".py")]
    return _code_hash(zip(names, _blobs(f"{commit}:{n}" for n in names)))


def _code_on_disk() -> str:
    return _code_hash([(p.relative_to(ROOT).as_posix(), p.read_bytes())
                       for d in CODE_DIRS for p in (ROOT / d).rglob("*.py")])


def _key(path) -> str:
    return _rel(path) or os.path.normcase(os.path.abspath(path))


def _caller() -> str:
    """The program that opens a file. Every function on the way must be code of src/ or scripts/
    (or of Python and its packages), so that code outside the frozen files cannot use a lock."""
    lib = tuple(os.path.normcase(os.path.abspath(sysconfig.get_path(k))) + os.sep
                for k in ("stdlib", "platstdlib", "purelib", "platlib"))
    child = sys.modules.get("__mp_main__")
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename
        ours = (_rel(name) or "").startswith(tuple(f"{d}/" for d in CODE_DIRS))
        if not (ours or name.startswith("<frozen ") or (name == "<string>" and child)
                or os.path.normcase(os.path.abspath(name)).startswith(lib)):
            raise LockError("a lock is used only by programs of src/ and scripts/")
        frame = frame.f_back
    main = _rel(getattr(child or sys.modules.get("__main__"), "__file__", None) or "")
    if not (main or "").startswith(tuple(f"{d}/" for d in CODE_DIRS)):
        raise LockError("a lock is used only by programs of src/ and scripts/")
    return main


class Lock:
    """A lock file that holds. ``inputs``: {path: sha256} as in the file."""

    def __init__(self, path: str, sha256: str, doc: dict):
        self.path, self.sha256, self.commit, self.inputs = path, sha256, doc["commit"], doc["inputs"]
        self._by_key = {_key(p): h for p, h in self.inputs.items()}
        self._done: set[str] = set()

    def read(self, path) -> bytes:
        """The bytes of a frozen input (in the repository: with LF), equal to the lock."""
        want = self._by_key.get(_key(path)) if path is not None else None
        if want is None:
            raise LockError(f"{'a setting switched off' if path is None else Path(path).name} is not an input of the lock")
        rel = _rel(path)
        try:
            data = _on_disk(rel, rel) if rel else Path(path).read_bytes()
        except OSError:
            raise LockError(f"{Path(path).name} is missing") from None
        if _sha(data) != want:
            raise LockError(f"{Path(path).name} differs from the lock")
        return data

    def check(self, *paths) -> None:
        for p in paths:
            self.read(p)

    def record(self, paths) -> None:
        """One line of ``LOG`` per file and process; without it nothing opens."""
        script = _caller()
        new = [p for p in paths if p not in self._done]
        if new:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _append(ROOT / LOG, "".join(f"{now},{p},{self.sha256},{script}\n" for p in new))
            self._done.update(new)


def _append(path: Path, text: str) -> None:
    """Append under a lock shared by the worker processes."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as f:
            if os.name == "nt":
                import msvcrt
                f.seek(1 << 40)                        # a byte far beyond the text
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                empty = os.fstat(f.fileno()).st_size == 0
                f.write(((LOG_HEADER if empty else "") + text).encode())
                f.flush()
                os.fsync(f.fileno())
            finally:
                if os.name == "nt":
                    f.seek(1 << 40)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        raise LockError("the opening cannot be recorded") from None


def settings(lock, *paths) -> None:
    """The settings of a run (None: one that is switched off) must be inputs of its lock."""
    if lock is not None:
        open_lock(lock).check(*paths)


_CHECKED: dict = {}


def open_lock(lock) -> Lock:
    """The checked lock at ``lock`` (once per process); ``LockError`` if it does not hold."""
    _caller()
    if isinstance(lock, Lock):
        lock = lock.path
    key = (str(ROOT), os.path.normcase(os.path.abspath(ROOT / lock)))
    if key not in _CHECKED:
        _CHECKED[key] = _check(lock)
    return _CHECKED[key]


def _check(lock) -> Lock:
    rel = _rel(lock)
    if rel is None:
        raise LockError("lock file is outside the repository")
    data = _on_disk(rel, "lock file")
    try:
        doc = json.loads(data)
    except ValueError:
        raise LockError("lock file is not JSON") from None
    if not isinstance(doc, dict) or set(doc) != set(LOCK_KEYS):
        raise LockError("lock file has other keys")
    inputs = doc.pop("inputs")
    if not all(isinstance(v, str) for v in doc.values()) or not isinstance(inputs, dict) or not inputs or not all(
            isinstance(v, str) for v in inputs.values()):
        raise LockError("lock file has other keys")
    if doc["format"] != LOCK_FORMAT or not re.fullmatch(r"[0-9a-f]{40}", doc["commit"]):
        raise LockError("lock file of another format, or without a full commit hash")
    inside = [p for p in inputs if _rel(p)]
    if any(_rel(p) != p for p in inside) or not all(os.path.isabs(p) for p in inputs if p not in inside):
        raise LockError("inputs: relative path in the repository, absolute path outside")
    if len({_key(p) for p in inputs}) != len(inputs):
        raise LockError("an input is listed twice")
    commit = doc["commit"]
    _git("merge-base", "--is-ancestor", commit, "HEAD")
    now, *head = _blobs([f"HEAD:{rel}", *(f"HEAD:{p}" for p in inside)])
    if now != data or _git("status", "--porcelain", "--", rel, *inside):
        raise LockError("the lock file or an input differs from HEAD")
    if not doc["code_sha256"] == code_sha256(commit) == _code_on_disk():
        raise LockError("the code is not that of the lock")
    for p, a, b in zip(inside, head, _blobs(f"{commit}:{p}" for p in inside)):
        if not inputs[p] == _sha(a) == _sha(b):
            raise LockError(f"{p} is not that of the lock")
    out = Lock(rel, _sha(data), {**doc, "inputs": inputs})
    out.check(*inputs)
    return out
