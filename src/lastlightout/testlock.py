"""Lock on the test files of the 10 % sample (S1X, D011).

Role of a file, from its archive path (``data/region=.../EpochPhotometry_....parquet``):

    s1     one of the 348 files of S1
    test   new file with int(sha256(SALT + ":" + path)) mod 8 < 3
    open   any other new file

``require_open(name)`` is called before the bytes of a shard, or of anything computed from one
shard, are read. It raises for a test file and for every name that does not name exactly one
file of the sample: unknown names, job folders, names of two files.

A test file opens only with ``lock=PATH``, a JSON file of this repository, committed and
unmodified, with the keys of ``LOCK_KEYS``:

    format             LOCK_FORMAT
    commit             full hash of the commit that holds the frozen code, an ancestor of HEAD
    code_sha256        ``code_sha256`` of that commit; src/ and scripts/ must still equal it
    thresholds         path of the thresholds file in the repository
    thresholds_sha256  its sha256 (line ends as LF); the same in that commit, HEAD and on disk

No other way exists: no environment variable, no default path. The download jobs (``pool``) do
not import this module; they write open rows and counts and show nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SALT = "LLO-S1X-role-2026-12-22"
LISTS = {"s1": ("experiments/S1/files.txt",
                "662258f7878ba42793797ed26979af585db05ed16734fb850d1e638fc39ff130"),
         "all": ("experiments/S1X/files.txt",
                 "3283550bbb9cd2580cd4c03eef07c5ed43569fba7ac9d6d884eeed967d35cd90")}
LOCK_FORMAT = "llo-testlock/1"
LOCK_KEYS = ("format", "commit", "code_sha256", "thresholds", "thresholds_sha256")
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


def _list(key: str) -> list[str]:
    rel, want = LISTS[key]
    try:
        data = _lf((ROOT / rel).read_bytes())
    except OSError:
        raise UnknownFile(f"{rel} is missing") from None
    if _sha(data) != want:
        raise UnknownFile(f"{rel} is not the pinned list")
    return data.decode("ascii").splitlines()


@lru_cache(maxsize=1)
def roles() -> dict[str, tuple[str, str]]:
    """File stem -> (archive path, role) for the whole sample."""
    s1, out = set(_list("s1")), {}
    for path in _list("all"):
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


def require_open(name, lock=None) -> None:
    """Return if the file may be read, else raise (``LockedFile``, ``UnknownFile``, ``LockError``)."""
    names = [name]
    if os.path.islink(name):
        names.append(os.path.realpath(name))
    if any([role(n) == "test" for n in names]):
        if lock is None:
            raise LockedFile("test file of the sample: closed until the lock is committed")
        check_lock(lock)


# ------------------------------------------------------------------ lock file
def _git(*args) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    try:
        return subprocess.run(["git", "--no-replace-objects", *args], cwd=ROOT, env=env, capture_output=True, check=True,
                              timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        raise LockError(f"git {args[0]} failed: not committed, or no repository") from None


def _committed(path, what: str) -> bytes:
    """Content (LF) of a file of this repository that is the same on disk and at HEAD."""
    path = Path(os.path.abspath(ROOT / path))
    try:
        rel = path.relative_to(ROOT).as_posix()
        data = _lf(path.read_bytes())
    except (OSError, ValueError):
        raise LockError(f"{what} is missing or outside the repository") from None
    if path.is_symlink() or path.resolve() != ROOT.resolve() / rel:
        raise LockError(f"{what} is a link")
    if _lf(_git("show", f"HEAD:{rel}")) != data or _git("status", "--porcelain", "--", rel):
        raise LockError(f"{what} differs from HEAD")
    return data


def _code_hash(items) -> str:
    return _sha("".join(f"{p}\0{_sha(_lf(d))}\n" for p, d in sorted(items)).encode())


def code_sha256(commit: str) -> str:
    """One sha256 over all Python files below ``CODE_DIRS`` in ``commit``."""
    names = _git("ls-tree", "-r", "-z", "--name-only", commit, "--", *CODE_DIRS).decode().split("\0")
    return _code_hash([(n, _git("show", f"{commit}:{n}")) for n in names if n.endswith(".py")])


def _code_on_disk() -> str:
    return _code_hash([(p.relative_to(ROOT).as_posix(), p.read_bytes())
                       for d in CODE_DIRS for p in (ROOT / d).rglob("*.py")])


def check_lock(lock) -> dict:
    """The content of a lock file that holds; ``LockError`` otherwise."""
    try:
        doc = json.loads(_committed(lock, "lock file"))
    except ValueError:
        raise LockError("lock file is not JSON") from None
    if not isinstance(doc, dict) or set(doc) != set(LOCK_KEYS) or not all(isinstance(v, str) for v in doc.values()):
        raise LockError("lock file has other keys")
    if doc["format"] != LOCK_FORMAT or not re.fullmatch(r"[0-9a-f]{40}", doc["commit"]):
        raise LockError("lock file of another format, or without a full commit hash")
    _git("merge-base", "--is-ancestor", doc["commit"], "HEAD")
    if not doc["code_sha256"] == code_sha256(doc["commit"]) == _code_on_disk():
        raise LockError("the code is not that of the lock")
    data = _committed(doc["thresholds"], "thresholds file")
    rel = Path(os.path.abspath(ROOT / doc["thresholds"])).relative_to(ROOT).as_posix()
    if not doc["thresholds_sha256"] == _sha(data) == _sha(_lf(_git("show", f"{doc['commit']}:{rel}"))):
        raise LockError("the thresholds are not those of the lock")
    return doc
