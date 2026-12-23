"""J1 (S2/S3 spec 1.3, job table section 5): transit statistics of the S1 shards, run
locally as a plain batch (not as pool jobs).

    py scripts/s2_j1.py [--results F:/LastLightOut/pool/results] [--out F:/LastLightOut/s2/j1]
                        [--files-list F:/LastLightOut/s1/files.txt | --no-files-check]
                        [--partial] [--slice K/N]
                        [--cut-cells F:/LastLightOut/s1/cut_cells.csv | --no-cut-cells]
                        [--workers 3] [--limit K] [--min-free-gb 4] [--model unit]
                        [--allow-dirty] [--max-retries 2] [--shard-timeout-s 1800]

Inputs: the ``*.parquet`` files of every ``<results>/<job>`` directory with a
``result.json`` (jobs without one are unfinished and not read), sorted by path. The input
set is checked before anything runs: in each finished job the parquet files present must
equal the ones listed in result.json (and in fetch_reduce.json when present); across jobs
the shard names must equal the basenames of the S1 ``files.txt`` (spec 5: source of truth).
A file present but not listed is always an error; a listed file that is missing is an
error unless ``--partial``. ``--partial`` does not switch off the files-list check: the
list given (or the default, when present) is always checked, and a missing list is an
error unless ``--no-files-check`` (explicit; recorded in the manifest). Each shard's
sha256 must equal the one in result.json.

Several machines, one ``--out`` folder: ``--slice K/N`` (0 <= K < N) runs only the shards
whose stable key hash (sha256 of the shard stem, first 8 bytes, mod N) equals K. Each
slice writes its own manifest (``manifest.json`` for N = 1, else ``manifest.K-of-N.json``);
temporary names carry host name and process id. Manifest and output writes retry an
OSError (incl. PermissionError) with exponential backoff; a failed output write fails that
shard only, a failed manifest write is a warning (the next write retries; a failure of the
final write makes the exit code 1).

Reading: each shard is read once into memory (chunked; an OSError, e.g. a dropped SMB
share, is retried with exponential backoff, reopening at the offset reached), hashed from
that buffer and decoded from the same buffer.

Workers: each shard runs in its own fresh process (spawn; at most ``--workers`` at a time,
below-normal priority); a worker defers a shard while free RAM is below --min-free-gb.
A shard that exceeds ``--shard-timeout-s`` (a stalled read) is killed, only its own
process; the others keep running and are not charged. A worker process that dies without
a result (e.g. killed) is retried; the retry is charged to the shard if it ran alone,
otherwise the shard reruns alone first (a crash caused by the others' memory use is not
its fault). At most ``--max-retries`` charged retries. The timeout counts awake time only:
the driver loop ticks about once a second, and a gap of more than ``SUSPEND_GAP_S`` between
two ticks (system suspend, or the driver blocked that long) is not counted.

Code stamp: ``code_sha256`` hashes every file of the J1 computation: this script plus
every ``src/lastlightout`` module reachable from it in the import graph (``code_files``:
static, from the AST of each file, so imports inside functions count too). Each worker
recomputes the hash from disk before it reads its shard and again before it writes; a
difference from the stamp taken at start fails the shard ("code changed since the run
started"), and a ``lastlightout`` module imported during the shard that is not in the
hashed list fails it too. Numba: the kernels use ``cache=True``; numba checks only the
defining file of a kernel, so workers point ``NUMBA_CACHE_DIR`` at a directory keyed by the
code hash (``numba_cache_dir``; machine-local temp). Any change in any hashed file gives a
fresh cache; a cache dir that saw a code change mid-shard is deleted.

Cut edge cells (D009, ``cut_cells.csv``) are skipped. A missing cut list is an error unless
``--no-cut-cells``; such outputs carry the cut hash ``NO_CUTS_SHA`` and never merge with
outputs made with a cut list. Listed cut cells that match no cell of the inputs are a
warning with a count. Config: experiments/S2/config.json (canonical hash, vproduct).

Hold-out lock: shards are decoded only through ``f3.read_drop_holdout`` (held-out rows are
dropped at decode and counted), then ``f3.check_no_holdout``; ``transit_stats`` asserts
again. Nothing printed or stored names a source or a value; worker errors are reported as
the exception type and a fixed stage label only.

Model (``--model``, resolved by name in the worker via ``MODELS``): spec 1.3 defines the
mask-bit z with kappa sigma, but kappa (M2) needs J2, which needs the M1 parameters J1
produces. The only model available now is ``unit`` (``s2noise.unit_model``, kappa 1, c 0);
its flag counters are marked provisional and are to be recomputed with the M2 noise model
(second pass, ``transit_stats`` docstring). ``merge_j1`` / ``s2noise.merge_acc`` refuse
provisional flag counts unless ``allow_provisional=True``. Gap, duration,
transits-per-visit, flux-error and weighting histograms do not use the model.

Output, one file per shard: ``<out>/<stem>.j1.npz`` (deterministic npz, written to
a temporary name, then renamed). It holds five key spaces, each a merge_acc accumulator
(leading axis = its ``gid`` key); M1 uses ``merge_j1(paths, space)``:
  flags   gid = S2 group id          flag_counts (n, 4, 32, 2, 4)        provisional (unit)
  beta    gid = |beta| band 0..4     H_gap, H_dur (n, 400), H_ntr (n, 64)
  band    gid = band 0..2 (G,BP,RP)  H_flux_err (n, 5000)            s_b samples, dev only
  gbin    gid = G bin                H_weighting (n, 3 modes, 801), H_bias (n, 801)
  totals  gid = [0]                  COUNT_KEYS: shard_* = whole shard (all partitions,
                                     before the cut filter), dev_* = rows / sources /
                                     visits actually used (dev cells, cut cells removed)
The npz meta holds the key ``want`` (format, key spaces, code hash, config, cut-list and
input hashes, model, shard name) plus the record (commit, dirty flag), the provisional flag
and the counts. A shard whose output exists, opens, passes the zip CRC check and carries
the same ``want`` is skipped (resume); its counts come from the npz meta. The commit and
dirty flag are recorded, not keyed: a commit that leaves ``code_sha256`` unchanged (e.g.
of the logs) neither forces a redo nor blocks a merge. A full run (no ``--limit``) on a
dirty tree (uncommitted changes in ``code_files``) is refused unless ``--allow-dirty``.
The manifest is rewritten after every shard.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import multiprocessing
import multiprocessing.connection
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_RESULTS = Path("F:/LastLightOut/pool/results")
DEFAULT_OUT = Path("F:/LastLightOut/s2/j1")
DEFAULT_CUTS = Path("F:/LastLightOut/s1/cut_cells.csv")
DEFAULT_FILES = Path("F:/LastLightOut/s1/files.txt")
DEFAULT_CONFIG = ROOT / "experiments" / "S2" / "config.json"
FORMAT = "llo-s2-j1/3"
SPACES = ("flags", "beta", "band", "gbin", "totals")
# name -> (builder module attribute in s2noise, flag counts provisional)
MODELS = {"unit": ("unit_model", True)}
NO_CUTS_SHA = "none:no-cut-cells"          # = s2noise.NO_CUTS_SHA
COUNT_KEYS = ("shard_rows", "shard_open_rows", "held_out_rows_dropped", "dev_rows",
              "dev_sources", "dev_visits", "cut_cells_listed", "cut_cells_matched")
# entry points of the J1 computation; code_files() adds every package module they reach
CODE_ENTRY = ("scripts/s2_j1.py",)
PKG = "lastlightout"
NUMBA_CACHE_ROOT = Path(tempfile.gettempdir()) / "lastlightout-numba" / "j1"
SUSPEND_GAP_S = 30.0
CHUNK = 8 << 20


class DiscoveryError(RuntimeError):
    pass


class CutListError(RuntimeError):
    pass


class DirtyTreeError(RuntimeError):
    pass


# ------------------------------------------------------------------ small helpers
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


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


def retry_io(fn, retries=5, backoff_s=2.0, sleep=time.sleep):
    """``fn()``, retrying an OSError (PermissionError, a dropped share, a file held open by
    another process) up to ``retries`` times with backoff ``backoff_s * 2**k``."""
    attempt = 0
    while True:
        try:
            return fn()
        except OSError:
            if attempt >= retries:
                raise
            sleep(backoff_s * 2 ** attempt)
            attempt += 1


def tmp_tag() -> str:
    """Host name and process id, for temporary names that two machines (or two processes)
    writing into one folder never share."""
    host = re.sub(r"[^A-Za-z0-9_-]", "_", socket.gethostname()) or "host"
    return f"{host}.{os.getpid()}"


def _unlink_quiet(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass


def write_json_atomic(path: Path, obj, retries=5, backoff_s=2.0, sleep=time.sleep) -> None:
    """Write to a host- and process-unique temporary name, then rename; retried on OSError."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{tmp_tag()}.tmp")
    text = json.dumps(obj, indent=1, sort_keys=True) + "\n"

    def once():
        try:
            tmp.write_text(text, encoding="utf-8", newline="\n")
            os.replace(tmp, path)
        except OSError:
            _unlink_quiet(tmp)
            raise
    retry_io(once, retries, backoff_s, sleep)


def write_output(out: Path, arrays: dict, meta: dict, retries=5, backoff_s=2.0,
                 sleep=time.sleep) -> str:
    """Deterministic npz to a host- and process-unique temporary name, hashed there, then
    renamed to ``out``; retried on OSError. Returns the sha256 of the bytes written."""
    from lastlightout import vproduct as VP
    out = Path(out)
    tmp = out.with_name(f"{out.name}.{tmp_tag()}.tmp")

    def once():
        try:
            VP.save_npz_det(tmp, arrays, meta)       # itself via <tmp>.tmp, then rename
            sha = sha256_file(tmp)
            os.replace(tmp, out)
            return sha
        except OSError:
            for p in (tmp, tmp.with_name(tmp.name + ".tmp")):
                _unlink_quiet(p)
            raise
    return retry_io(once, retries, backoff_s, sleep)


# ------------------------------------------------------------------ code stamp
def _module_file(root: Path, mod: str) -> str | None:
    base = Path(root, "src", *mod.split("."))
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.is_file():
            return cand.relative_to(root).as_posix()
    return None


def _package_imports(root: Path, rel: str) -> set[str]:
    """Names of ``lastlightout`` modules (or candidates: ``from pkg import name`` may name
    an attribute) imported anywhere in ``rel``, including inside functions."""
    tree = ast.parse(Path(root, rel).read_bytes(), filename=rel)
    pkg_parts: tuple = ()
    if rel.startswith("src/"):
        pkg_parts = Path(rel[4:]).with_suffix("").parts[:-1]
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                if n.level > len(pkg_parts):
                    raise ValueError(f"relative import beyond the package in {rel}")
                mod = ".".join(pkg_parts[:len(pkg_parts) - n.level + 1])
                if n.module:
                    mod += "." + n.module
            else:
                mod = n.module or ""
            out.add(mod)
            out.update(f"{mod}.{a.name}" for a in n.names)
    found = set()
    for m in out:
        if m == PKG or m.startswith(PKG + "."):
            parts = m.split(".")
            found.update(".".join(parts[:k]) for k in range(1, len(parts) + 1))   # + parents
    return found


def code_files(root=ROOT, entry=CODE_ENTRY) -> tuple[str, ...]:
    """Relative paths (sorted) of the J1 entry files and of every package module reachable
    from them in the import graph (each module's own imports, also inside functions, and
    the package ``__init__`` of every module imported)."""
    root = Path(root)
    todo, seen = list(entry), set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        for m in _package_imports(root, rel):
            f = _module_file(root, m)
            if f is not None and f not in seen:
                todo.append(f)
    return tuple(sorted(seen))


def code_sha256(root=ROOT, files=None) -> str:
    """One sha256 over ``code_files`` (path, then content with CRLF -> LF, so that a
    Windows and a Linux checkout of the same commit agree)."""
    h = hashlib.sha256()
    for p in (files if files is not None else code_files(root)):
        data = Path(root, p).read_bytes().replace(b"\r\n", b"\n")
        h.update(p.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def modules_outside(files, before=frozenset(), root=ROOT) -> list[str]:
    """``lastlightout`` modules in sys.modules (not in ``before``) whose file is not one
    of ``files``: code that ran but is not covered by the code hash."""
    files, bad = set(files), []
    for name, mod in list(sys.modules.items()):
        if name in before or not (name == PKG or name.startswith(PKG + ".")):
            continue
        f = getattr(mod, "__file__", None)
        try:
            rel = Path(f).resolve().relative_to(Path(root).resolve()).as_posix() if f else None
        except ValueError:
            rel = None
        if rel not in files:
            bad.append(name)
    return sorted(bad)


def numba_cache_dir(code_sha: str, root=NUMBA_CACHE_ROOT) -> str:
    """Machine-local numba cache directory keyed by the code hash."""
    return str(Path(root) / code_sha[:16])


def numba_cache_paths() -> list[str]:
    """Cache directories of the cached kernels in kernels.py and detmath.py."""
    from lastlightout import detmath, kernels
    out = set()
    for m in (kernels, detmath):
        for v in vars(m).values():
            p = getattr(getattr(v, "_cache", None), "_cache_path", None)
            if p:
                out.add(os.path.normcase(os.path.abspath(p)))
    return sorted(out)


def git_state() -> dict:
    """commit (None without git), dirty (uncommitted or untracked changes in code_files;
    True when git is unavailable), code_sha256, files (the hashed list)."""
    files = code_files()

    def git(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30)
        if r.returncode:
            raise OSError("git failed")
        return r.stdout.strip()
    try:
        commit = git("rev-parse", "HEAD") or None
        dirty = bool(git("status", "--porcelain", "--untracked-files=all", "--", *files))
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, True
    return {"commit": commit, "dirty": dirty or commit is None,
            "code_sha256": code_sha256(ROOT, files), "code_files": list(files)}


def peak_rss() -> int:
    import psutil
    mi = psutil.Process().memory_info()
    return int(getattr(mi, "peak_wset", 0) or mi.rss)


def low_priority() -> None:
    import psutil
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except (OSError, AttributeError):
        pass


# ------------------------------------------------------------------ discovery
def _basename(p: str) -> str:
    return p.replace("\\", "/").rsplit("/", 1)[-1]


def read_files_list(path) -> tuple[set, str]:
    """Basenames of the S1 files.txt (one archive relpath per line) and its sha256."""
    raw = Path(path).read_bytes()
    names = [_basename(ln.strip()) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    if len(names) != len(set(names)):
        raise DiscoveryError("files list names a shard twice")
    return set(names), hashlib.sha256(raw).hexdigest()


def resolve_files_list(given=None, no_files_check=False, default=DEFAULT_FILES):
    """The files list to check against: the one given, else the default. A list that does
    not exist is an error (DiscoveryError) unless ``no_files_check``, which returns None and
    may not be combined with an explicit list."""
    if no_files_check:
        if given is not None:
            raise DiscoveryError("--files-list and --no-files-check contradict each other")
        return None
    p = Path(given) if given is not None else Path(default)
    if not p.is_file():
        raise DiscoveryError("files list missing; give --files-list PATH or --no-files-check")
    return p


def discover(results, files_list=None, partial=False, no_files_check=False
             ) -> tuple[list[dict], dict]:
    """Shards of finished jobs (sorted by path) with the sha256 recorded in result.json,
    and a report of counts. Raises DiscoveryError if the input set is not the expected one
    (module docstring); ``partial`` allows listed shards to be missing, nothing else. The
    files list is always checked when given; without one the call is refused unless
    ``no_files_check``."""
    if files_list is None and not no_files_check:
        raise DiscoveryError("no files list to check the input set; give --files-list or "
                             "--no-files-check")
    if files_list is not None and not Path(files_list).is_file():
        raise DiscoveryError("files list missing; give --files-list PATH or --no-files-check")
    rep = {"jobs_finished": 0, "jobs_unfinished": 0, "job_listed_missing": 0,
           "job_present_unlisted": 0, "job_record_mismatch": 0, "missing_from_files_list": 0,
           "not_in_files_list": 0, "files_list_sha256": None, "partial": bool(partial),
           "files_check": files_list is not None}
    out = []
    for job in sorted(p for p in Path(results).iterdir() if p.is_dir()):
        rj = job / "result.json"
        if not rj.is_file():
            rep["jobs_unfinished"] += 1
            continue
        rep["jobs_finished"] += 1
        files = json.loads(rj.read_text(encoding="utf-8")).get("files", {})
        listed = {n: i for n, i in files.items() if n.endswith(".parquet")}
        if not all(isinstance(i, dict) and isinstance(i.get("sha256"), str) for i in listed.values()):
            raise DiscoveryError("result.json entry without sha256")
        present = {p.name for p in job.glob("*.parquet")}
        rep["job_listed_missing"] += len(set(listed) - present)
        rep["job_present_unlisted"] += len(present - set(listed))
        fr = job / "fetch_reduce.json"
        if fr.is_file():
            recs = json.loads(fr.read_text(encoding="utf-8")).get("files", [])
            rec_names = {_basename(r.get("relpath", "")) for r in recs if isinstance(r, dict)}
            if rec_names != set(listed):
                rep["job_record_mismatch"] += 1
        for name in sorted(set(listed) & present):
            out.append({"path": str(job / name), "job": job.name, "name": name,
                        "expected_sha256": listed[name]["sha256"]})
    stems = [Path(s["name"]).stem for s in out]
    if len(stems) != len(set(stems)):
        raise DiscoveryError(f"{len(stems) - len(set(stems))} shard names occur in more than "
                             "one job; resolve before J1")
    if files_list is not None:
        expected, rep["files_list_sha256"] = read_files_list(files_list)
        names = {s["name"] for s in out}
        rep["not_in_files_list"] = len(names - expected)
        rep["missing_from_files_list"] = len(expected - names)
    errs = []
    if rep["job_present_unlisted"]:
        errs.append(f"{rep['job_present_unlisted']} parquet files present but not in their result.json")
    if rep["job_record_mismatch"]:
        errs.append(f"{rep['job_record_mismatch']} jobs whose fetch_reduce.json and result.json "
                    "list different files")
    if rep["not_in_files_list"]:
        errs.append(f"{rep['not_in_files_list']} shards not in the files list")
    if not partial and rep["job_listed_missing"]:
        errs.append(f"{rep['job_listed_missing']} files listed in result.json are missing")
    if not partial and rep["missing_from_files_list"]:
        errs.append(f"{rep['missing_from_files_list']} files of the files list are not among "
                    "the finished jobs (use --partial to run on a subset)")
    if errs:
        raise DiscoveryError("input set: " + "; ".join(errs))
    from lastlightout import testlock
    for s in out:
        testlock.require_open(s["name"])
    return out, rep


def load_cut_cells(path, no_cut_cells=False) -> tuple[dict, str]:
    """Shard file name -> sorted open cut cells (D009 list), and the list's sha256.
    Without a list (``no_cut_cells``) the hash is ``NO_CUTS_SHA``; a missing list is an
    error otherwise."""
    if no_cut_cells:
        return {}, NO_CUTS_SHA
    if path is None or not Path(path).is_file():
        raise CutListError("cut-cell list missing; give --cut-cells PATH or --no-cut-cells")
    out: dict[str, set] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.setdefault(_basename(row["path"]), set()).add(int(row["cell"]))
    return {k: sorted(v) for k, v in out.items()}, sha256_file(path)


def parse_slice(s: str) -> tuple[int, int]:
    """``"K/N"`` -> (K, N) with 0 <= K < N."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", s or "")
    if not m or not 0 <= int(m.group(1)) < int(m.group(2)):
        raise ValueError("--slice must be K/N with 0 <= K < N")
    return int(m.group(1)), int(m.group(2))


def slice_of(shard_name: str, n: int) -> int:
    """Stable slice of a shard: sha256 of its stem (first 8 bytes, big endian) mod n."""
    d = hashlib.sha256(Path(shard_name).stem.encode("utf-8")).digest()
    return int.from_bytes(d[:8], "big") % n


def manifest_name(slice_=(0, 1)) -> str:
    k, n = slice_
    return "manifest.json" if n == 1 else f"manifest.{k}-of-{n}.json"


# ------------------------------------------------------------------ output format
def output_name(shard_name: str) -> str:
    return Path(shard_name).stem + ".j1.npz"


def pack(st: dict, cfg, counts: dict) -> dict:
    """Flat npz members ``<space>.<key>`` (int64) from a transit_stats result."""
    import numpy as np
    from lastlightout import vproduct as VP
    a = {"flags.gid": st["gid"], "flags.flag_counts": st["flag_counts"],
         "beta.gid": np.arange(st["H_gap"].shape[0]),
         "beta.H_gap": st["H_gap"], "beta.H_dur": st["H_dur"], "beta.H_ntr": st["H_ntr"],
         "band.gid": np.arange(3), "band.H_flux_err": st["H_flux_err"],
         "gbin.gid": np.arange(VP.n_gbins(cfg)),
         "gbin.H_weighting": np.transpose(st["H_weighting"], (1, 0, 2)),
         "gbin.H_bias": st["H_bias"],
         "totals.gid": np.zeros(1)}
    for k in COUNT_KEYS:
        a[f"totals.{k}"] = np.asarray([counts[k]])
    return {k: np.ascontiguousarray(v, dtype=np.int64) for k, v in a.items()}


def load_j1(path) -> dict:
    """{space: (arrays, meta)} of one J1 output; each pair is a merge_acc input. Only the
    ``flags`` space is marked ``provisional`` (unit model); the others do not use the model."""
    from lastlightout import testlock, vproduct as VP
    testlock.require_open(path)
    arrays, meta = VP.load_npz(path)
    if meta.get("format") != FORMAT:
        raise ValueError("not a J1 output of this format")
    out = {}
    for s in SPACES:
        sub = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.split(".", 1)[0] == s}
        prov = bool(s == "flags" and meta.get("flag_counts_provisional", True))
        out[s] = (sub, {**meta, "space": s, "provisional": prov})
    return out


def merge_j1(paths, space, allow_provisional=False, allow_dirty=False, allow_no_cuts=False,
             extra=()):
    """The M1 loader: merge one key space of J1 outputs (plus ``extra`` (arrays, meta)
    pairs, e.g. an earlier merge result). ``s2noise.merge_acc`` refuses mixed format /
    space / config / cut-list / code / model hashes and a shard given twice (also across an
    earlier merge, via its ``shard_keys``); provisional flag counts need
    ``allow_provisional``, a set made only from dirty trees ``allow_dirty``, a set made
    without cut list ``allow_no_cuts``. Commits are recorded (``commits``), not compared."""
    from lastlightout import s2noise
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}")
    return s2noise.merge_acc([load_j1(p)[space] for p in paths] + list(extra),
                             allow_provisional=allow_provisional, allow_dirty=allow_dirty,
                             allow_no_cuts=allow_no_cuts)


def output_meta_if_complete(path: Path, want: dict) -> dict | None:
    """The meta of ``path`` iff it is a complete J1 output matching ``want`` (format, key
    spaces, code, config, input, cut list, model, shard; not the commit), else None. A
    truncated or partly written file fails the zip open or CRC check; an unreadable one
    (e.g. a network error) counts as incomplete."""
    from lastlightout import testlock
    testlock.require_open(path)
    if not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if "_meta.npy" not in names or not all(f"{s}.gid.npy" in names for s in SPACES):
                return None
            if z.testzip() is not None:
                return None
        from lastlightout import vproduct as VP
        _, meta = VP.load_npz(path)
    except Exception:          # noqa: BLE001 - any unreadable file counts as incomplete
        return None
    ok = meta.get("complete") is True and all(meta.get(k) == v for k, v in want.items())
    return meta if ok else None


def output_complete(path: Path, want: dict) -> bool:
    return output_meta_if_complete(path, want) is not None


# ------------------------------------------------------------------ worker
def _child(conn, fn_ref, job: dict, threads: int) -> None:
    """Entry of a worker process (spawn): environment first, then the worker function is
    imported (so that numba, imported with it or later, sees NUMBA_CACHE_DIR), then one
    shard. Sends one result dict."""
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    if job.get("numba_cache_dir"):
        os.environ["NUMBA_CACHE_DIR"] = job["numba_cache_dir"]
    low_priority()
    try:
        fn = getattr(importlib.import_module(fn_ref[0]), fn_ref[1])
        r = fn(job)
    except Exception as exc:   # noqa: BLE001 - type only (no values leave)
        r = {"status": "failed", "error": f"{type(exc).__name__} (worker process)"}
    try:
        conn.send(r)
    finally:
        conn.close()


CODE_CHANGED = "code changed since the run started (code_sha256 differs from the stamp)"


def process_shard(job: dict) -> dict:
    """One shard in a fresh process. Returns status, counts, hashes and timing only.
    The code on disk is hashed before the shard is read and again before the output is
    written; both must equal the stamp ``job["want"]["code_sha256"]``."""
    t0 = time.perf_counter()
    stage = "code check"
    try:
        before = frozenset(m for m in sys.modules if m == PKG or m.startswith(PKG + "."))
        stamp = job["want"]["code_sha256"]
        files = code_files()
        if code_sha256(ROOT, files) != stamp:
            return {"status": "failed", "error": CODE_CHANGED}
        stage = "memory check"
        import psutil
        avail = psutil.virtual_memory().available
        if avail < job["min_free_bytes"]:
            return {"status": "deferred", "free_bytes": int(avail)}
        stage = "test lock"
        from lastlightout import testlock
        testlock.require_open(job["path"])
        stage = "read bytes"
        buf = read_bytes_retry(job["path"], job.get("read_retries", 5),
                               job.get("read_backoff_s", 2.0))
        t_bytes = time.perf_counter() - t0
        stage = "hash"
        sha_in = hashlib.sha256(buf).hexdigest()
        if sha_in != job["expected_sha256"]:
            return {"status": "failed", "error": "input sha256 differs from result.json",
                    "input_sha256": sha_in, "seconds": round(time.perf_counter() - t0, 2)}
        stage = "import"
        import numpy as np
        import pyarrow as pa
        from lastlightout import f3, s2noise, vproduct as VP
        threads = int(os.environ.get("NUMBA_NUM_THREADS", "1"))
        pa.set_cpu_count(max(1, threads))
        cfg = VP.load_config(job["config"])
        if VP.config_sha256(cfg) != job["want"]["config_sha256"]:
            return {"status": "failed", "error": "config changed during the run"}
        builder, provisional = MODELS[job["want"]["model"]]
        model = getattr(s2noise, builder)(cfg)
        if job.get("numba_cache_dir"):
            want_dir = os.path.normcase(os.path.abspath(job["numba_cache_dir"]))
            got = numba_cache_paths()
            if not got or not all(p.startswith(want_dir) for p in got):
                return {"status": "failed", "error": "numba cache not in the code-keyed directory"}
        stage = "decode"
        # decoded from the very bytes that were hashed (no second read of the file)
        res = f3.read_drop_holdout(pa.BufferReader(pa.py_buffer(buf)), columns=list(VP.INPUT_COLS))
        del buf
        f3.check_no_holdout(res.kept)
        n_rows, n_held = res.n_rows, res.n_held_out
        rows = VP.extract_rows(res.kept)
        del res
        t_read = time.perf_counter() - t0
        stage = "cut cells"
        cut = np.asarray(job["cut_cells"], dtype=np.int64)
        matched = int(np.isin(cut, np.unique(rows.sid >> np.int64(43))).sum()) if cut.size else 0
        stage = "transit_stats"
        st = s2noise.transit_stats(rows, cfg, model, skip_cells=job["cut_cells"])
        counts = {"shard_rows": n_rows, "shard_open_rows": int(rows.n),
                  "held_out_rows_dropped": n_held, "dev_rows": st["rows"],
                  "dev_sources": st["sources"], "dev_visits": st["visits"],
                  "cut_cells_listed": int(cut.size), "cut_cells_matched": matched}
        del rows
        stage = "code check"
        # the code that ran (incl. modules imported lazily during the shard) is the stamp
        if code_sha256(ROOT, files) != stamp or code_files() != files:
            if job.get("numba_cache_dir"):
                # it may hold machine code of the changed sources under the old key
                shutil.rmtree(job["numba_cache_dir"], ignore_errors=True)
            return {"status": "failed", "error": CODE_CHANGED}
        if modules_outside(files, before):
            return {"status": "failed", "error": "a lastlightout module outside the code hash "
                                                 "was imported"}
        stage = "write"
        meta = {**job["want"], **job.get("record", {}), "part": "dev", "complete": True,
                "flag_counts_provisional": bool(provisional), "counts": counts}
        sha_out = write_output(Path(job["out"]), pack(st, cfg, counts), meta,
                               job.get("write_retries", 5), job.get("write_backoff_s", 2.0))
        return {"status": "done", "input_sha256": sha_in, "output_sha256": sha_out,
                **counts, "seconds": round(time.perf_counter() - t0, 2),
                "seconds_bytes": round(t_bytes, 2), "seconds_read": round(t_read, 2),
                "peak_rss_bytes": peak_rss(), "threads": threads}
    except Exception as exc:   # noqa: BLE001 - type and stage only (no values leave)
        return {"status": "failed", "error": f"{type(exc).__name__} in {stage}",
                "seconds": round(time.perf_counter() - t0, 2)}


# ------------------------------------------------------------------ driver
def fmt_eta(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


class AwakeClock:
    """Awake seconds between ticks of the driver loop (which ticks about once a second
    while shards run). A gap longer than ``max_gap_s`` is taken as a system suspend (or the
    driver blocked that long) and not counted, so that a suspended laptop does not time out
    every running shard on wake-up. Limit: a suspend shorter than ``max_gap_s`` counts."""

    def __init__(self, clock=time.monotonic, max_gap_s=SUSPEND_GAP_S):
        self.clock, self.max_gap_s = clock, max_gap_s
        self.last = clock()
        self.suspended_s, self.jumps = 0.0, 0

    def tick(self) -> float:
        now = self.clock()
        gap, self.last = max(0.0, now - self.last), now
        if gap > self.max_gap_s:
            self.suspended_s += gap
            self.jumps += 1
            return 0.0
        return gap


def _fn_ref(fn) -> tuple[str, str]:
    """(module, qualname) of a module-level function, imported by name in the worker."""
    if "<" in fn.__qualname__:
        raise ValueError("worker_fn must be a module-level function")
    return fn.__module__, fn.__qualname__


def _stop(proc, wait_s=10.0) -> None:
    try:
        if proc.is_alive():
            proc.kill()
        proc.join(wait_s)
    except Exception:          # noqa: BLE001 - already gone
        pass


def run(results=DEFAULT_RESULTS, out=DEFAULT_OUT, config=DEFAULT_CONFIG, workers=3,
        threads=None, cut_cells=DEFAULT_CUTS, model="unit", min_free_gb=4.0, retry_s=60.0,
        max_deferrals=60, limit=None, log=print, *, no_cut_cells=False,
        files_list=DEFAULT_FILES, no_files_check=False, partial=False, allow_dirty=False,
        max_retries=2, shard_timeout_s=1800.0, read_retries=5, read_backoff_s=2.0,
        write_retries=5, write_backoff_s=2.0, slice_=(0, 1), git_info=None, worker_fn=None,
        clock=time.monotonic, numba_cache_root=NUMBA_CACHE_ROOT) -> dict:
    if model not in MODELS:
        raise ValueError(f"model must be one of {tuple(MODELS)}")
    k_slice, n_slice = slice_
    if not 0 <= k_slice < n_slice:
        raise ValueError("slice must be (K, N) with 0 <= K < N")
    from lastlightout import vproduct as VP
    git = dict(git_info) if git_info is not None else git_state()
    if git["dirty"] and limit is None and not allow_dirty:
        raise DirtyTreeError("uncommitted changes in the J1 code (or no git); commit first or "
                             "pass --allow-dirty (outputs then carry dirty=True)")
    if no_files_check and files_list is not None:
        raise DiscoveryError("files_list and no_files_check contradict each other")
    cfg = VP.load_config(config)
    cfg_sha = VP.config_sha256(cfg)
    found, input_report = discover(results, files_list, partial, no_files_check)
    all_names = {s["name"] for s in found}
    cuts, cuts_sha = load_cut_cells(cut_cells, no_cut_cells)
    warnings = []
    cut_files_unmatched = len(set(cuts) - all_names)
    if cut_files_unmatched:
        warnings.append(f"cut list: {cut_files_unmatched} of {len(cuts)} listed shards are not "
                        "among the inputs")
    found = [s for s in found if slice_of(s["name"], n_slice) == k_slice]
    n_in_slice = len(found)
    if limit is not None:
        found = found[:limit]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    provisional = MODELS[model][1]
    threads = threads or max(1, ((os.cpu_count() or 2) - 2) // max(1, workers))
    fn_ref = _fn_ref(worker_fn or process_shard)
    cache_dir = numba_cache_dir(git["code_sha256"], numba_cache_root)
    host_tag = tmp_tag().rsplit(".", 1)[0]
    man_path = out / manifest_name(slice_)
    old = {}
    try:
        if man_path.is_file():
            old = {e["name"]: e for e in json.loads(man_path.read_text(encoding="utf-8"))["shards"]}
    except (OSError, ValueError, KeyError, TypeError):
        old = {}
    manifest = {"format": FORMAT, "job": "J1", "git": git, "config": str(config),
                "config_sha256": cfg_sha, "cut_cells_sha256": cuts_sha, "model": model,
                "flag_counts_provisional": provisional, "workers": workers,
                "threads_per_worker": threads, "min_free_gb": min_free_gb,
                "max_retries": max_retries, "shard_timeout_s": shard_timeout_s,
                "suspend_gap_s": SUSPEND_GAP_S, "numba_cache": "code-keyed NUMBA_CACHE_DIR",
                "slice": [k_slice, n_slice], "host": host_tag,
                "input_set": input_report, "limit": limit, "shards_found": len(all_names),
                "shards_in_slice": n_in_slice, "shards_selected": len(found),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "warnings": warnings,
                "manifest_write_failures": 0, "shards": []}
    entries, todo = {}, []
    record = {"commit": git["commit"], "dirty": bool(git["dirty"])}
    for i, s in enumerate(found):
        # resume key: code, config, cut list, model, key spaces, input; not the commit
        want = {"format": FORMAT, "spaces": list(SPACES), "code_sha256": git["code_sha256"],
                "config_sha256": cfg_sha, "model": model, "input_sha256": s["expected_sha256"],
                "cut_cells_sha256": cuts_sha, "shard": Path(s["name"]).stem}
        o = out / output_name(s["name"])
        base = {"name": s["name"], "job": s["job"], "path": s["path"], "output": o.name}
        meta = output_meta_if_complete(o, want)
        sha_o = None
        if meta is not None:
            try:
                sha_o = retry_io(lambda: sha256_file(o), write_retries, write_backoff_s)
            except OSError:
                sha_o = None              # unreadable now: redo it
        if sha_o is not None:
            prev = old.get(s["name"], {})
            e = {**base, "status": "skipped_complete", "input_sha256": s["expected_sha256"],
                 "output_sha256": sha_o, "output_commit": meta.get("commit"),
                 **meta.get("counts", {})}
            e.update({k: prev[k] for k in ("seconds", "peak_rss_bytes") if k in prev})
            entries[i] = e
            continue
        entries[i] = {**base, "status": "pending"}
        todo.append({"idx": i, "name": s["name"], "path": s["path"],
                     "expected_sha256": s["expected_sha256"], "config": str(config),
                     "cut_cells": cuts.get(s["name"], []), "want": want, "record": record,
                     "out": str(o), "min_free_bytes": int(min_free_gb * 2**30),
                     "read_retries": read_retries, "read_backoff_s": read_backoff_s,
                     "write_retries": write_retries, "write_backoff_s": write_backoff_s,
                     "numba_cache_dir": cache_dir})

    def save() -> bool:
        """Manifest write; a failure (after retries) is a warning, not the end of the run."""
        manifest["shards"] = [entries[i] for i in sorted(entries)]
        manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            write_json_atomic(man_path, manifest, write_retries, write_backoff_s)
            return True
        except OSError as exc:
            manifest["manifest_write_failures"] += 1
            log(f"WARNING manifest write failed ({type(exc).__name__}); retried at the next write")
            return False

    n_skip = len(found) - len(todo)
    for w in warnings:
        log(f"WARNING {w}")
    log(f"J1: {len(found)} shards (slice {k_slice}/{n_slice}), {n_skip} complete (skipped), "
        f"{len(todo)} to do; workers={workers} threads/worker={threads} model={model} "
        f"code={git['code_sha256'][:12]} commit={(git['commit'] or 'none')[:12]} "
        f"dirty={git['dirty']}")
    save()
    low_priority()
    t_start = time.perf_counter()
    stat = {"done": 0, "failed": 0, "retried": 0, "workers_lost": 0, "timeouts": 0}
    deferrals: dict[int, int] = {}
    retries: dict[int, int] = {}
    isolate: set[int] = set()     # shards whose worker died while others ran: rerun alone
    ready, waiting = list(todo), []
    running: dict = {}            # idx -> {job, proc, conn, awake, shared}
    ctx = multiprocessing.get_context("spawn")
    awake = AwakeClock(clock)

    def finish(j, r):
        i = j["idx"]
        if r["status"] == "deferred":
            deferrals[i] = deferrals.get(i, 0) + 1
            if deferrals[i] <= max_deferrals:
                waiting.append((time.monotonic() + retry_s, j))
                log(f"  shard {i + 1}: deferred ({r['free_bytes'] / 2**30:.1f} GB free), "
                    f"retry {deferrals[i]} in {retry_s:.0f}s")
                return
            r = {"status": "failed", "error": "free RAM below the limit (deferral limit)"}
        isolate.discard(i)
        entries[i].update(r)
        entries[i]["deferrals"] = deferrals.get(i, 0)
        entries[i]["retries"] = retries.get(i, 0)
        stat["done" if r["status"] == "done" else "failed"] += 1
        save()
        n = stat["done"] + stat["failed"]
        left = len(ready) + len(waiting) + len(running)
        eta = (time.perf_counter() - t_start) / n * left
        head = f"[{n_skip + n}/{len(found)}] shard {i + 1}"
        if r["status"] == "done":
            log(f"{head} in={r['input_sha256'][:12]} out={r['output_sha256'][:12]} "
                f"shard_rows={r['shard_rows']} held_out_dropped={r['held_out_rows_dropped']} "
                f"dev_rows={r['dev_rows']} dev_sources={r['dev_sources']} "
                f"dev_visits={r['dev_visits']} {r['seconds']:.1f}s "
                f"peak_rss={r['peak_rss_bytes'] / 2**30:.2f}GB ETA {fmt_eta(eta)}")
        else:
            log(f"{head} FAILED: {r.get('error')} ETA {fmt_eta(eta)}")

    def start(j) -> None:
        r_conn, w_conn = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_child, args=(w_conn, fn_ref, j, threads), daemon=True)
        try:
            p.start()
        except Exception as exc:      # noqa: BLE001 - type only
            r_conn.close()
            w_conn.close()
            finish(j, {"status": "failed", "error": f"{type(exc).__name__} starting the worker"})
            return
        w_conn.close()
        shared = bool(running)
        for rec in running.values():
            rec["shared"] = True
        running[j["idx"]] = {"job": j, "proc": p, "conn": r_conn, "awake": 0.0, "shared": shared}

    def lost(rec, why: str) -> None:
        """A worker that ended without a result (died, or killed after a timeout). Only
        that shard is affected. A timeout, or a death while the shard ran alone, is charged
        as a retry; a death while others ran is not, the shard reruns alone first."""
        j, i = rec["job"], rec["job"]["idx"]
        rec["conn"].close()
        # temporary files of the dead process (other hosts' and processes' names differ)
        for p in Path(j["out"]).parent.glob(f"{Path(j['out']).name}.{host_tag}.{rec['proc'].pid}.tmp*"):
            _unlink_quiet(p)
        charged = why == "timeout" or not rec["shared"]
        if charged:
            retries[i] = retries.get(i, 0) + 1
        else:
            isolate.add(i)
        if retries.get(i, 0) > max_retries:
            finish(j, {"status": "failed", "error": f"{why} (retry limit)"})
            return
        stat["retried"] += 1
        ready.insert(0, j)
        log(f"  shard {i + 1}: {why}; retry {retries.get(i, 0)}/{max_retries}"
            + ("" if charged else " (not charged: other shards were running; reruns alone)"))

    try:
        while ready or waiting or running:
            dt = awake.tick()
            for rec in running.values():
                rec["awake"] += dt
            now = time.monotonic()
            for item in [w for w in waiting if w[0] <= now]:
                waiting.remove(item)
                ready.append(item[1])
            while ready and len(running) < workers:
                # a shard whose worker died while others ran runs alone, so that a second
                # death is charged to the right shard (an OOM kill caused by the others not)
                if any(i in isolate for i in running):
                    break
                if ready[0]["idx"] in isolate and running:
                    break
                start(ready.pop(0))
            if not running:
                if waiting:
                    time.sleep(min(1.0, max(0.05, min(w[0] for w in waiting) - time.monotonic())))
                continue
            objs = [rec["conn"] for rec in running.values()] + \
                   [rec["proc"].sentinel for rec in running.values()]
            multiprocessing.connection.wait(objs, timeout=1.0)
            for i, rec in list(running.items()):
                r = None
                try:
                    if rec["conn"].poll():
                        r = rec["conn"].recv()
                except (EOFError, OSError):
                    r = None
                if r is not None:
                    del running[i]
                    rec["conn"].close()
                    _stop(rec["proc"], 30.0)      # it exits by itself after sending
                    finish(rec["job"], r)
                elif not rec["proc"].is_alive():
                    del running[i]
                    stat["workers_lost"] += 1
                    lost(rec, "worker process lost")
                elif rec["awake"] > shard_timeout_s:
                    # kill this shard's own process only; the others keep running
                    del running[i]
                    _stop(rec["proc"])
                    stat["timeouts"] += 1
                    lost(rec, "timeout")
    finally:
        for rec in running.values():
            _stop(rec["proc"], 5.0)
            rec["conn"].close()
    ok = [e for e in entries.values() if e["status"] in ("done", "skipped_complete")]
    counts = {k: sum(int(e.get(k, 0)) for e in ok) for k in COUNT_KEYS}
    if not no_cut_cells and counts["cut_cells_listed"] > counts["cut_cells_matched"]:
        w = (f"cut list: {counts['cut_cells_listed'] - counts['cut_cells_matched']} of "
             f"{counts['cut_cells_listed']} listed cells match no cell of their shard")
        warnings.append(w)
        log(f"WARNING {w}")
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["totals"] = {"done": stat["done"], "failed": stat["failed"], "skipped": n_skip,
                          "retried": stat["retried"], "workers_lost": stat["workers_lost"],
                          "timeouts": stat["timeouts"],
                          "suspend_gaps": awake.jumps, "suspended_s": round(awake.suspended_s, 1),
                          "wall_s": round(time.perf_counter() - t_start, 1)}
    manifest["counts"] = counts
    manifest["manifest_saved"] = save()
    log(f"J1 finished: {stat['done']} done, {n_skip} skipped, {stat['failed']} failed, "
        f"{stat['retried']} retried, {manifest['totals']['wall_s']}s")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="J1 transit statistics over the S1 shards (local batch)")
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None, help="numba/arrow threads per worker")
    ap.add_argument("--cut-cells", type=Path, default=DEFAULT_CUTS)
    ap.add_argument("--no-cut-cells", action="store_true",
                    help="do not skip D009 cut cells (outputs get a distinct cut hash)")
    ap.add_argument("--files-list", type=Path, default=None,
                    help=f"S1 files.txt (default {DEFAULT_FILES}); the finished shards must "
                         "match it, also with --partial")
    ap.add_argument("--no-files-check", action="store_true",
                    help="run without a files list (explicit; recorded in the manifest)")
    ap.add_argument("--partial", action="store_true",
                    help="allow shards of the files list / result.json to be missing")
    ap.add_argument("--slice", default="0/1",
                    help="K/N: only shards with stable hash mod N == K (several machines, one --out)")
    ap.add_argument("--model", choices=tuple(MODELS), default="unit")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="allow a full run with uncommitted changes in the J1 code")
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--retry-s", type=float, default=60.0)
    ap.add_argument("--max-deferrals", type=int, default=60)
    ap.add_argument("--max-retries", type=int, default=2,
                    help="retries of a shard whose worker was killed or timed out")
    ap.add_argument("--shard-timeout-s", type=float, default=1800.0)
    ap.add_argument("--read-retries", type=int, default=5)
    ap.add_argument("--read-backoff-s", type=float, default=2.0)
    ap.add_argument("--write-retries", type=int, default=5)
    ap.add_argument("--write-backoff-s", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=None, help="first K shards only (smoke runs)")
    a = ap.parse_args()
    try:
        slice_ = parse_slice(a.slice)
    except ValueError as exc:
        print(f"J1 refused: {exc}", file=sys.stderr)
        return 2
    try:
        files_list = resolve_files_list(a.files_list, a.no_files_check)
        m = run(a.results, a.out, a.config, a.workers, a.threads, a.cut_cells, a.model,
                a.min_free_gb, a.retry_s, a.max_deferrals, a.limit, no_cut_cells=a.no_cut_cells,
                files_list=files_list, no_files_check=a.no_files_check, partial=a.partial,
                allow_dirty=a.allow_dirty, max_retries=a.max_retries,
                shard_timeout_s=a.shard_timeout_s, read_retries=a.read_retries,
                read_backoff_s=a.read_backoff_s, write_retries=a.write_retries,
                write_backoff_s=a.write_backoff_s, slice_=slice_)
    except (DiscoveryError, CutListError, DirtyTreeError) as exc:
        print(f"J1 refused: {exc}", file=sys.stderr)
        return 2
    return 1 if m["totals"]["failed"] or not m["manifest_saved"] else 0


if __name__ == "__main__":
    sys.exit(main())
