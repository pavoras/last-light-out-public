"""J1 (S2/S3 spec 1.3, job table section 5): transit statistics of the S1 shards, run
locally as a plain batch (not as pool jobs).

    py scripts/s2_j1.py [--results F:/LastLightOut/pool/results] [--out F:/LastLightOut/s2/j1]
                        [--files-list F:/LastLightOut/s1/files.txt] [--partial]
                        [--cut-cells F:/LastLightOut/s1/cut_cells.csv | --no-cut-cells]
                        [--workers 3] [--limit K] [--min-free-gb 4] [--model unit]
                        [--allow-dirty] [--max-retries 2] [--shard-timeout-s 1800]

Inputs: the ``*.parquet`` files of every ``<results>/<job>`` directory with a
``result.json`` (jobs without one are unfinished and not read), sorted by path. The input
set is checked before anything runs: in each finished job the parquet files present must
equal the ones listed in result.json (and in fetch_reduce.json when present); across jobs
the shard names must equal the basenames of the S1 ``files.txt`` (spec 5: source of truth).
A file present but not listed is always an error; a listed file that is missing is an
error unless ``--partial``. Each shard's sha256 must equal the one in result.json.

Reading: each shard is read once into memory (chunked; an OSError, e.g. a dropped SMB
share, is retried with exponential backoff, reopening at the offset reached), hashed from
that buffer and decoded from the same buffer. The driver kills a shard that exceeds
``--shard-timeout-s`` (a stalled read) and retries it.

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
``.tmp`` then renamed). It holds five key spaces, each a merge_acc accumulator (leading
axis = its ``gid`` key); M1 uses ``merge_j1(paths, space)``:
  flags   gid = S2 group id          flag_counts (n, 4, 32, 2, 4)        provisional (unit)
  beta    gid = |beta| band 0..4     H_gap, H_dur (n, 400), H_ntr (n, 64)
  band    gid = band 0..2 (G,BP,RP)  H_flux_err (n, 5000)            s_b samples, dev only
  gbin    gid = G bin                H_weighting (n, 3 modes, 801), H_bias (n, 801)
  totals  gid = [0]                  COUNT_KEYS: shard_* = whole shard (all partitions,
                                     before the cut filter), dev_* = rows / sources /
                                     visits actually used (dev cells, cut cells removed)
The npz meta holds format, commit, dirty flag, code hash, model, provisional flag, config,
cut-list and input hashes, the shard name and the counts. A shard whose output exists,
opens, passes the zip CRC check and carries the same meta key (``want``) is skipped
(resume); its counts come from the npz meta. A full run (no ``--limit``) on a dirty tree
(uncommitted changes in ``CODE_FILES``) is refused unless ``--allow-dirty``.
``<out>/manifest.json`` is rewritten after every shard. Workers are fresh processes per
shard (so the peak RSS is per shard) at below-normal priority; a worker defers a shard
while free RAM is below --min-free-gb. A killed worker (BrokenProcessPool) does not stop
the run: the pool is recreated and the shards it held are retried up to --max-retries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_RESULTS = Path("F:/LastLightOut/pool/results")
DEFAULT_OUT = Path("F:/LastLightOut/s2/j1")
DEFAULT_CUTS = Path("F:/LastLightOut/s1/cut_cells.csv")
DEFAULT_FILES = Path("F:/LastLightOut/s1/files.txt")
DEFAULT_CONFIG = ROOT / "experiments" / "S2" / "config.json"
FORMAT = "llo-s2-j1/2"
SPACES = ("flags", "beta", "band", "gbin", "totals")
# name -> (builder module attribute in s2noise, flag counts provisional)
MODELS = {"unit": ("unit_model", True)}
NO_CUTS_SHA = "none:no-cut-cells"
COUNT_KEYS = ("shard_rows", "shard_open_rows", "held_out_rows_dropped", "dev_rows",
              "dev_sources", "dev_visits", "cut_cells_listed", "cut_cells_matched")
# code whose change invalidates J1 outputs (resume key, dirty check)
CODE_FILES = ("scripts/s2_j1.py", "src/lastlightout/__init__.py", "src/lastlightout/s2noise.py",
              "src/lastlightout/kernels.py", "src/lastlightout/vproduct.py",
              "src/lastlightout/detmath.py", "src/lastlightout/s1draw.py",
              "src/lastlightout/f3.py", "src/lastlightout/holdout.py")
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


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def code_sha256(root=ROOT) -> str:
    """One sha256 over CODE_FILES (path, then content with CRLF -> LF, so that a Windows
    and a Linux checkout of the same commit agree)."""
    h = hashlib.sha256()
    for p in CODE_FILES:
        f = Path(root) / p
        data = f.read_bytes().replace(b"\r\n", b"\n") if f.is_file() else b"<missing>"
        h.update(p.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def git_state() -> dict:
    """commit (None without git), dirty (uncommitted or untracked changes in CODE_FILES;
    True when git is unavailable), code_sha256."""
    def git(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30)
        if r.returncode:
            raise OSError("git failed")
        return r.stdout.strip()
    try:
        commit = git("rev-parse", "HEAD") or None
        dirty = bool(git("status", "--porcelain", "--untracked-files=all", "--", *CODE_FILES))
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, True
    return {"commit": commit, "dirty": dirty or commit is None, "code_sha256": code_sha256()}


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


def discover(results, files_list=None, partial=False) -> tuple[list[dict], dict]:
    """Shards of finished jobs (sorted by path) with the sha256 recorded in result.json,
    and a report of counts. Raises DiscoveryError if the input set is not the expected one
    (module docstring); ``partial`` allows listed shards to be missing, nothing else."""
    rep = {"jobs_finished": 0, "jobs_unfinished": 0, "job_listed_missing": 0,
           "job_present_unlisted": 0, "job_record_mismatch": 0, "missing_from_files_list": 0,
           "not_in_files_list": 0, "files_list_sha256": None, "partial": bool(partial)}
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
    elif not partial:
        raise DiscoveryError("no files list to check the input set; give --files-list or --partial")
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
    from lastlightout import vproduct as VP
    arrays, meta = VP.load_npz(path)
    if meta.get("format") != FORMAT:
        raise ValueError("not a J1 output of this format")
    out = {}
    for s in SPACES:
        sub = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.split(".", 1)[0] == s}
        prov = bool(s == "flags" and meta.get("flag_counts_provisional", True))
        out[s] = (sub, {**meta, "space": s, "provisional": prov})
    return out


def merge_j1(paths, space, allow_provisional=False):
    """The M1 loader: merge one key space of J1 outputs. ``s2noise.merge_acc`` refuses
    mixed format / config / cut-list / commit / code / model hashes and a shard given twice;
    provisional flag counts need ``allow_provisional=True`` and the result's meta keeps
    ``provisional`` True."""
    from lastlightout import s2noise
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}")
    return s2noise.merge_acc([load_j1(p)[space] for p in paths],
                             allow_provisional=allow_provisional)


def output_meta_if_complete(path: Path, want: dict) -> dict | None:
    """The meta of ``path`` iff it is a complete J1 output matching ``want`` (format,
    commit, dirty flag, code, config, input, cut list, model, shard), else None. A truncated
    or partly written file fails the zip open or CRC check."""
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
def _init_worker(threads: int) -> None:
    # set before numba is imported in this (fresh) process
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    low_priority()


def process_shard(job: dict) -> dict:
    """One shard in a fresh process. Returns status, counts, hashes and timing only."""
    t0 = time.perf_counter()
    stage = "memory check"
    try:
        import psutil
        avail = psutil.virtual_memory().available
        if avail < job["min_free_bytes"]:
            return {"status": "deferred", "free_bytes": int(avail)}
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
        stage = "write"
        meta = {**job["want"], "part": "dev", "complete": True,
                "flag_counts_provisional": bool(provisional), "counts": counts}
        out = Path(job["out"])
        VP.save_npz_det(out, pack(st, cfg, counts), meta)      # .tmp, then os.replace
        return {"status": "done", "input_sha256": sha_in, "output_sha256": sha256_file(out),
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


def _new_pool(workers, threads):
    return ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,),
                               max_tasks_per_child=1)


def _kill_pool(ex) -> None:
    """Stop a (possibly broken or stalled) pool without waiting for its workers."""
    for p in list((getattr(ex, "_processes", None) or {}).values()):
        try:
            p.kill()
        except Exception:      # noqa: BLE001 - already gone
            pass
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except Exception:          # noqa: BLE001
        pass


def run(results=DEFAULT_RESULTS, out=DEFAULT_OUT, config=DEFAULT_CONFIG, workers=3,
        threads=None, cut_cells=DEFAULT_CUTS, model="unit", min_free_gb=4.0, retry_s=60.0,
        max_deferrals=60, limit=None, log=print, *, no_cut_cells=False,
        files_list=DEFAULT_FILES, partial=False, allow_dirty=False, max_retries=2,
        shard_timeout_s=1800.0, read_retries=5, read_backoff_s=2.0, git_info=None,
        worker_fn=None) -> dict:
    if model not in MODELS:
        raise ValueError(f"model must be one of {tuple(MODELS)}")
    from lastlightout import vproduct as VP
    git = dict(git_info) if git_info is not None else git_state()
    if git["dirty"] and limit is None and not allow_dirty:
        raise DirtyTreeError("uncommitted changes in the J1 code (or no git); commit first or "
                             "pass --allow-dirty (outputs then carry dirty=True)")
    cfg = VP.load_config(config)
    cfg_sha = VP.config_sha256(cfg)
    found, input_report = discover(results, files_list, partial)
    all_names = {s["name"] for s in found}
    cuts, cuts_sha = load_cut_cells(cut_cells, no_cut_cells)
    warnings = []
    cut_files_unmatched = len(set(cuts) - all_names)
    if cut_files_unmatched:
        warnings.append(f"cut list: {cut_files_unmatched} of {len(cuts)} listed shards are not "
                        "among the inputs")
    if limit is not None:
        found = found[:limit]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    provisional = MODELS[model][1]
    threads = threads or max(1, ((os.cpu_count() or 2) - 2) // max(1, workers))
    worker_fn = worker_fn or process_shard
    man_path = out / "manifest.json"
    old = {}
    if man_path.is_file():
        try:
            old = {e["name"]: e for e in json.loads(man_path.read_text(encoding="utf-8"))["shards"]}
        except (ValueError, KeyError, TypeError):
            old = {}
    manifest = {"format": FORMAT, "job": "J1", "git": git, "config": str(config),
                "config_sha256": cfg_sha, "cut_cells_sha256": cuts_sha, "model": model,
                "flag_counts_provisional": provisional, "workers": workers,
                "threads_per_worker": threads, "min_free_gb": min_free_gb,
                "max_retries": max_retries, "shard_timeout_s": shard_timeout_s,
                "input_set": input_report, "limit": limit, "shards_found": len(all_names),
                "shards_selected": len(found), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "warnings": warnings, "shards": []}
    entries, todo = {}, []
    for i, s in enumerate(found):
        want = {"format": FORMAT, "commit": git["commit"], "dirty": bool(git["dirty"]),
                "code_sha256": git["code_sha256"], "config_sha256": cfg_sha, "model": model,
                "input_sha256": s["expected_sha256"], "cut_cells_sha256": cuts_sha,
                "shard": Path(s["name"]).stem}
        o = out / output_name(s["name"])
        base = {"name": s["name"], "job": s["job"], "path": s["path"], "output": o.name}
        meta = output_meta_if_complete(o, want)
        if meta is not None:
            prev = old.get(s["name"], {})
            e = {**base, "status": "skipped_complete", "input_sha256": s["expected_sha256"],
                 "output_sha256": sha256_file(o), **meta.get("counts", {})}
            e.update({k: prev[k] for k in ("seconds", "peak_rss_bytes") if k in prev})
            entries[i] = e
            continue
        entries[i] = {**base, "status": "pending"}
        todo.append({"idx": i, "name": s["name"], "path": s["path"],
                     "expected_sha256": s["expected_sha256"], "config": str(config),
                     "cut_cells": cuts.get(s["name"], []), "want": want, "out": str(o),
                     "min_free_bytes": int(min_free_gb * 2**30), "read_retries": read_retries,
                     "read_backoff_s": read_backoff_s})

    def save():
        manifest["shards"] = [entries[i] for i in sorted(entries)]
        manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_json_atomic(man_path, manifest)

    n_skip = len(found) - len(todo)
    for w in warnings:
        log(f"WARNING {w}")
    log(f"J1: {len(found)} shards, {n_skip} complete (skipped), {len(todo)} to do; "
        f"workers={workers} threads/worker={threads} model={model} "
        f"commit={(git['commit'] or 'none')[:12]} dirty={git['dirty']}")
    save()
    low_priority()
    t_start = time.perf_counter()
    stat = {"done": 0, "failed": 0, "retried": 0, "pool_restarts": 0}
    deferrals: dict[int, int] = {}
    retries: dict[int, int] = {}
    isolate: set[int] = set()     # shards lost in a crash together with others
    ready, waiting = list(todo), []
    running: dict = {}            # future -> [job, start (monotonic), timed out]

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

    ex = _new_pool(workers, threads)
    try:
        while ready or waiting or running:
            now = time.monotonic()
            for item in [w for w in waiting if w[0] <= now]:
                waiting.remove(item)
                ready.append(item[1])
            broken = timed_out = False
            while ready and len(running) < workers:
                # a shard lost together with others runs alone, so that a second loss is
                # charged to the right shard (and an OOM kill caused by the others is not)
                if any(rec[0]["idx"] in isolate for rec in running.values()):
                    break
                if ready[0]["idx"] in isolate and running:
                    break
                j = ready.pop(0)
                try:
                    running[ex.submit(worker_fn, j)] = [j, time.monotonic(), False]
                except (BrokenProcessPool, RuntimeError):
                    ready.insert(0, j)
                    broken = True
                    break
            if not running and not broken:
                time.sleep(max(0.05, min(w[0] for w in waiting) - time.monotonic()))
                continue
            lost = []                 # (job, reason, counts as a retry)
            if running:
                fin, _ = wait(list(running), timeout=1.0, return_when=FIRST_COMPLETED)
                now = time.monotonic()
                for fu, rec in running.items():
                    if fu not in fin and now - rec[1] > shard_timeout_s:
                        rec[2] = timed_out = True
                if timed_out:
                    _kill_pool(ex)
                    broken = True
                for fu in fin:
                    j = running.pop(fu)[0]
                    try:
                        r = fu.result()
                    except BrokenProcessPool:
                        lost.append((j, "worker process lost", True))
                        broken = True
                        continue
                    except Exception as exc:     # noqa: BLE001 - type only
                        r = {"status": "failed", "error": f"{type(exc).__name__} (worker process)"}
                    finish(j, r)
            if broken:
                # the pool is unusable: collect what the other workers finished, the rest is
                # lost; a new pool takes over
                _kill_pool(ex)
                if running:
                    wait(list(running), timeout=60)
                for fu, (j, _, tmo) in list(running.items()):
                    try:
                        r = fu.result(timeout=0)
                    except Exception:        # noqa: BLE001 - broken, cancelled or not done
                        # after a timeout kill only the timed-out shard is charged
                        lost.append((j, "timeout" if tmo else "worker process lost",
                                     tmo or not timed_out))
                        continue
                    finish(j, r)
                running.clear()
                stat["pool_restarts"] += 1
                ex = _new_pool(workers, threads)
                # a crash that took several shards cannot be attributed: none is charged,
                # all are rerun alone (a crash of a shard running alone is charged to it)
                n_crash = sum(1 for _, why, _ in lost if why != "timeout")
                for j, why, charged in lost:
                    i = j["idx"]
                    if why != "timeout" and n_crash > 1:
                        charged = False
                        isolate.add(i)
                    if charged:
                        retries[i] = retries.get(i, 0) + 1
                    if retries.get(i, 0) > max_retries:
                        finish(j, {"status": "failed", "error": f"{why} (retry limit)"})
                    else:
                        stat["retried"] += 1
                        ready.insert(0, j)
                        log(f"  shard {i + 1}: {why}; pool restarted, retry "
                            f"{retries.get(i, 0)}/{max_retries}")
    finally:
        _kill_pool(ex)
    ok = [e for e in entries.values() if e["status"] in ("done", "skipped_complete")]
    counts = {k: sum(int(e.get(k, 0)) for e in ok) for k in COUNT_KEYS}
    if not no_cut_cells and counts["cut_cells_listed"] > counts["cut_cells_matched"]:
        w = (f"cut list: {counts['cut_cells_listed'] - counts['cut_cells_matched']} of "
             f"{counts['cut_cells_listed']} listed cells match no cell of their shard")
        warnings.append(w)
        log(f"WARNING {w}")
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["totals"] = {"done": stat["done"], "failed": stat["failed"], "skipped": n_skip,
                          "retried": stat["retried"], "pool_restarts": stat["pool_restarts"],
                          "wall_s": round(time.perf_counter() - t_start, 1)}
    manifest["counts"] = counts
    save()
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
    ap.add_argument("--files-list", type=Path, default=DEFAULT_FILES,
                    help="S1 files.txt; the finished shards must match it")
    ap.add_argument("--partial", action="store_true",
                    help="allow shards of the files list / result.json to be missing")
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
    ap.add_argument("--limit", type=int, default=None, help="first K shards only (smoke runs)")
    a = ap.parse_args()
    files_list = a.files_list
    if not files_list.is_file():
        if not a.partial:
            print("files list missing; give --files-list PATH or --partial", file=sys.stderr)
            return 2
        files_list = None
    try:
        m = run(a.results, a.out, a.config, a.workers, a.threads, a.cut_cells, a.model,
                a.min_free_gb, a.retry_s, a.max_deferrals, a.limit, no_cut_cells=a.no_cut_cells,
                files_list=files_list, partial=a.partial, allow_dirty=a.allow_dirty,
                max_retries=a.max_retries, shard_timeout_s=a.shard_timeout_s,
                read_retries=a.read_retries, read_backoff_s=a.read_backoff_s)
    except (DiscoveryError, CutListError, DirtyTreeError) as exc:
        print(f"J1 refused: {exc}", file=sys.stderr)
        return 2
    return 1 if m["totals"]["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
