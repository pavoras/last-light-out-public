"""Shared driver of the S2/S3 steps after J1 (M1, J2, M2, J3, M3, J4; S2S3_impl section 5).

Every step is a list of *units* (one per shard for the J steps, one for a merge M), each
run in a fresh spawned worker process exactly like a J1 shard: code stamp checked before
and after the computation, code-keyed numba cache, free-RAM deferral, per-unit timeout,
retries of lost workers (charged only when the unit ran alone), below-normal priority,
manifest rewritten after every unit, ``--slice K/N`` for the J steps. The small helpers
(retried reads and writes, host-unique temporary names, discovery, cut list, slices,
the awake clock, the worker entry) are those of ``s2_j1``, imported, not copied; s2_j1
itself is unchanged.

Stamps and the hash chain. A unit writes its files under temporary names; the worker
moves them into place and then writes ``<unit>.<step>.json`` (the *stamp*): the unit's
``want`` (format, code hash, config hashes, the content hashes of the upstream stamps it
read, input hashes), the sha256 of every file it wrote, counts, and step results. The
stamp carries ``content_sha256`` = sha256 of its own canonical JSON without that key, so
a hand edit is detected. A unit is complete iff its stamp verifies, its ``want`` equals the
current one and every listed file has the listed sha256 (resume). Downstream steps accept
an upstream output only through its verified stamp, and workers re-hash every input file
from the very bytes they decode. Nothing printed names a source or a value: counts,
hashes, timings, and exception types with a fixed stage label.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import multiprocessing
import multiprocessing.connection
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_j1 as J  # noqa: E402

DEFAULT_ROOT = Path("F:/LastLightOut/s2")
DEFAULT_CHAIN_CONFIG = ROOT / "experiments" / "S2" / "chain.json"
DEFAULT_S3_CONFIG = ROOT / "experiments" / "S3" / "config.json"
STAMP_FORMAT = "llo-s2-stamp/1"
PKG = J.PKG
NUMBA_CACHE_ROOT = Path(tempfile.gettempdir()) / "lastlightout-numba"
NUMBA_MODULES = ("kernels", "detmath", "detect_kernels", "detect_post")
PARTS = ("dev", "val")


class ChainError(RuntimeError):
    """An upstream output is missing, incomplete or does not verify: the step refuses."""


# ------------------------------------------------------------------ hashing and stamps
def clean_json(x):
    """JSON-safe copy: numpy scalars and arrays to Python, NaN/inf to None."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if x == x and abs(x) != float("inf") else None
    return x


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def content_sha256(stamp: dict) -> str:
    body = {k: v for k, v in stamp.items() if k != "content_sha256"}
    return hashlib.sha256(b"llo-stamp/1\n" + canonical(body)).hexdigest()


def set_sha256(items) -> str:
    """sha256 of a canonical list (e.g. sorted (stem, stamp hash) pairs)."""
    return hashlib.sha256(b"llo-set/1\n" + canonical(clean_json(list(items)))).hexdigest()


def stamp_name(unit: str, step: str) -> str:
    return f"{unit}.{step.lower()}.json"


def read_stamp(path) -> dict:
    """The stamp at ``path`` after its content hash check (ChainError otherwise)."""
    path = Path(path)
    if not path.is_file():           # not retried: absence is an answer, not an I/O error
        raise ChainError(f"{path.name}: missing")
    try:
        st = json.loads(J.retry_io(lambda: path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise ChainError(f"{path.name}: missing") from None
    except (OSError, ValueError):
        raise ChainError(f"{path.name}: unreadable") from None
    if not isinstance(st, dict) or st.get("format") != STAMP_FORMAT:
        raise ChainError(f"{path.name}: not a stamp")
    if st.get("content_sha256") != content_sha256(st):
        raise ChainError(f"{path.name}: content hash does not verify (edited?)")
    if st.get("complete") is not True:
        raise ChainError(f"{path.name}: not complete")
    return st


def verify_files(folder, files: dict, what: str, sizes: dict | None = None) -> None:
    """Every listed file exists with the listed sha256 (``sizes`` given: with the listed
    size only; the resume check of per-shard units, whose readers re-hash every file)."""
    for name, sha in sorted(files.items()):
        p = Path(folder) / name
        if not p.is_file():
            raise ChainError(f"{what}: file missing")
        if sizes is not None:
            if p.stat().st_size != sizes.get(name):
                raise ChainError(f"{what}: file size differs from its stamp")
        elif J.retry_io(lambda: J.sha256_file(p)) != sha:
            raise ChainError(f"{what}: file differs from its stamp")


def stamp_if_complete(path, want: dict, full_hash=False) -> dict | None:
    """The stamp iff the unit is complete for ``want`` (resume), else None. Files are
    checked by size (``full_hash``: by sha256); a consumer re-hashes what it reads."""
    try:
        st = read_stamp(path)
        if st.get("want") != want:
            return None
        verify_files(Path(path).parent, st.get("files", {}), Path(path).name,
                     None if full_hash else st.get("sizes", {}))
        return st
    except (ChainError, OSError):
        return None


def new_tmp(job: dict, name: str) -> Path:
    """Temporary path of the output ``name`` of a unit, registered for the move into
    place (and for removal if the unit fails)."""
    t = tmp_path(Path(job["out_dir"]) / name)
    job.setdefault("_tmp_files", {})[name] = str(t)
    return t


def load_upstream(path, step: str, check_files=True) -> dict:
    """A verified upstream merge stamp (M1, M2, M3): content hash, completeness, files."""
    st = read_stamp(path)
    if st.get("step") != step:
        raise ChainError(f"{Path(path).name}: not an {step} stamp")
    if check_files:
        verify_files(Path(path).parent, st.get("files", {}), f"{step} output")
    return st


def read_verified(path, sha: str, retries=5, backoff_s=2.0) -> bytearray:
    """The bytes of ``path``; ChainError if their sha256 is not ``sha``."""
    buf = J.read_bytes_retry(path, retries, backoff_s)
    if hashlib.sha256(buf).hexdigest() != sha:
        raise ChainError(f"input {Path(path).name.split('.', 1)[-1]} differs from its "
                         "upstream stamp")
    return buf


def load_npz_bytes(buf) -> tuple[dict, dict]:
    from lastlightout import vproduct as VP
    return VP.load_npz(io.BytesIO(bytes(buf)))


def read_parquet_bytes(buf):
    import pyarrow as pa
    import pyarrow.parquet as pq
    return pq.read_table(pa.BufferReader(pa.py_buffer(bytes(buf))))


def v_names(stem: str, part: str) -> tuple[str, str]:
    return f"{stem}.{part}.src.parquet", f"{stem}.{part}.v.parquet"


def read_v_verified(folder, stem: str, part: str, files: dict):
    """(header, visits) of a V shard (J2 output), each file checked against its J2 sha256
    from the bytes read; the header must hold no held-out source (``f3.check_no_holdout``
    and ``vproduct.assert_open``; a V file is never filtered, it is refused)."""
    import numpy as np
    from lastlightout import f3, testlock, vproduct as VP
    names = v_names(stem, part)
    for n in names:
        testlock.require_open(n)
        if n not in files:
            raise ChainError("J2 stamp lacks a V file")
    ht = read_parquet_bytes(read_verified(Path(folder) / names[0], files[names[0]]))
    f3.check_no_holdout(ht)
    VP.assert_open(ht.column("source_id").to_numpy())
    h = {k: np.asarray(ht.column(k).to_numpy(), dtype=VP._EMPTY_DT[k]) for k in VP.HEADER_COLS}
    vt = read_parquet_bytes(read_verified(Path(folder) / names[1], files[names[1]]))
    v = {k: vt.column(k).to_numpy().astype(VP._EMPTY_DT[k]) for k in VP.VISIT_COLS}
    if int(h["n_visits"].astype(np.int64).sum()) != vt.num_rows:
        raise ChainError("V header and visits disagree")
    return h, v


def subset_v(h: dict, v: dict, keep):
    """Header and visit columns of the sources ``keep`` (bool per source)."""
    import numpy as np
    keep = np.asarray(keep, bool)
    vk = np.repeat(keep, h["n_visits"].astype(np.int64))
    return {k: a[keep] for k, a in h.items()}, {k: a[vk] for k, a in v.items()}


def modelled(h: dict, model) -> "np.ndarray":
    """Bool per source: ``s2noise.source_noise`` gives its gid a model (its own merged
    group or the fallback within ``max_fallback_mag``). Other sources are not passed to the
    S2/S3 kernels (which refuse them); they are counted."""
    import numpy as np
    from lastlightout import s2noise
    gid = h["gid"].astype(np.int64)
    ug, inv = np.unique(gid, return_inverse=True)
    ok = np.zeros(ug.size, bool)
    for i, g in enumerate(ug):
        try:
            s2noise.source_noise(np.array([g]), model)
            ok[i] = True
        except s2noise.NoiseModelError:
            pass
    return ok[inv]


def load_model_npz(buf) -> dict:
    """Noise model (M2) from the bytes of noise_model.npz."""
    arrays, _ = load_npz_bytes(buf)
    m = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.startswith("model.")}
    for k in ("n_groups", "max_fallback_bins"):     # scalars are stored with shape (1,)
        m[k] = int(m[k].reshape(-1)[0])
    return m


def tmp_path(final) -> Path:
    final = Path(final)
    return final.with_name(f"{final.name}.{J.tmp_tag()}.tmp")


# ------------------------------------------------------------------ code stamp
def entry_of(script: str, *uses: str) -> tuple[str, ...]:
    """Code entry of a step: its script, the step scripts it imports (``uses``), this
    module and s2_j1 (whose helpers it uses)."""
    return tuple(sorted({f"scripts/{s}" for s in (script, *uses)}
                        | {"scripts/s2_batch.py", "scripts/s2_j1.py"}))


def code_files(entry) -> tuple[str, ...]:
    return J.code_files(ROOT, tuple(entry))


def git_state(entry) -> dict:
    files = code_files(entry)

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
            "code_sha256": J.code_sha256(ROOT, files), "code_files": list(files)}


def numba_cache_paths() -> list[str]:
    out = set()
    for name in NUMBA_MODULES:
        m = sys.modules.get(f"{PKG}.{name}")
        if m is None:
            continue
        for v in vars(m).values():
            p = getattr(getattr(v, "_cache", None), "_cache_path", None)
            if p:
                out.add(os.path.normcase(os.path.abspath(p)))
    return sorted(out)


def config_sha(path) -> str:
    """Canonical hash of a config file plus its side tables (``vproduct.config_sha256``)."""
    from lastlightout import vproduct as VP
    return VP.config_sha256({"_path": str(path)})


def load_chain_config(path=DEFAULT_CHAIN_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def chain_config_sha(path) -> str:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return hashlib.sha256(b"llo-chain-config/1\n" + canonical(raw)).hexdigest()


# ------------------------------------------------------------------ worker
def process_unit(job: dict) -> dict:
    """One unit in a fresh process: code check, memory check, the step's ``compute(job)``
    (writes its files under temporary names, returns them with counts and results), code
    check again, files moved into place, stamp written last. Returns status, counts,
    hashes and timing only."""
    t0 = time.perf_counter()
    stage = "code check"
    res: dict = {}
    job["_tmp_files"] = {}
    try:
        before = frozenset(m for m in sys.modules if m == PKG or m.startswith(PKG + "."))
        stamp_code = job["want"]["code_sha256"]
        files = code_files(job["code_entry"])
        if J.code_sha256(ROOT, files) != stamp_code:
            return {"status": "failed", "error": J.CODE_CHANGED}
        stage = "memory check"
        import psutil
        avail = psutil.virtual_memory().available
        if avail < job.get("min_free_bytes", 0):
            return {"status": "deferred", "free_bytes": int(avail)}
        stage = "compute"
        fn = getattr(importlib.import_module(job["compute"][0]), job["compute"][1])
        res = fn(job)
        stage = "numba cache"
        if job.get("numba_cache_dir"):
            want_dir = os.path.normcase(os.path.abspath(job["numba_cache_dir"]))
            got = numba_cache_paths()
            if got and not all(p.startswith(want_dir) for p in got):
                return {"status": "failed", "error": "numba cache not in the code-keyed directory"}
        stage = "code check"
        if J.code_sha256(ROOT, files) != stamp_code or code_files(job["code_entry"]) != files:
            if job.get("numba_cache_dir"):
                shutil.rmtree(job["numba_cache_dir"], ignore_errors=True)
            return {"status": "failed", "error": J.CODE_CHANGED}
        if J.modules_outside(files, before):
            return {"status": "failed", "error": "a lastlightout module outside the code hash "
                                                 "was imported"}
        stage = "write"
        out = Path(job["out_dir"])
        stamp_path = out / job["stamp"]
        J._unlink_quiet(stamp_path)        # an old stamp never vouches for new files
        hashes, sizes = {}, {}
        for name, tmp in sorted(job["_tmp_files"].items()):
            hashes[name] = J.retry_io(lambda: J.sha256_file(tmp))
            sizes[name] = os.path.getsize(tmp)
        for name, tmp in sorted(job["_tmp_files"].items()):
            final = out / name
            J.retry_io(lambda: os.replace(tmp, final), job.get("write_retries", 5),
                       job.get("write_backoff_s", 2.0))
        job["_tmp_files"] = {}
        stamp = clean_json({"format": STAMP_FORMAT, "step": job["step"], "unit": job["unit"],
                            "want": job["want"], "record": job.get("record", {}),
                            "complete": True, "files": hashes, "sizes": sizes,
                            "counts": res.get("counts", {}), **res.get("extra", {})})
        stamp["content_sha256"] = content_sha256(stamp)
        J.write_json_atomic(stamp_path, stamp, job.get("write_retries", 5),
                            job.get("write_backoff_s", 2.0))
        return {"status": "done", "output_sha256": stamp["content_sha256"],
                **res.get("counts", {}), "seconds": round(time.perf_counter() - t0, 2),
                "peak_rss_bytes": J.peak_rss()}
    except ChainError as exc:      # fixed messages without values
        return {"status": "failed", "error": f"refused in {stage}: {exc}",
                "seconds": round(time.perf_counter() - t0, 2)}
    except Exception as exc:   # noqa: BLE001 - type and stage only (no values leave)
        return {"status": "failed", "error": f"{type(exc).__name__} in {stage}",
                "seconds": round(time.perf_counter() - t0, 2)}
    finally:
        for tmp in job.get("_tmp_files", {}).values():
            J._unlink_quiet(Path(tmp))
            J._unlink_quiet(Path(str(tmp) + ".tmp"))
        if job.get("_tmp_dir"):
            shutil.rmtree(job["_tmp_dir"], ignore_errors=True)


# ------------------------------------------------------------------ driver
def run_units(step: str, units: list[dict], out, *, workers=1, threads=None, log=print,
              slice_=(0, 1), git=None, min_free_gb=4.0, retry_s=60.0, max_deferrals=60,
              max_retries=2, unit_timeout_s=3600.0, write_retries=5, write_backoff_s=2.0,
              worker_fn=None, clock=time.monotonic, numba_cache_root=NUMBA_CACHE_ROOT,
              manifest_extra=None, count_keys=()) -> dict:
    """Run ``units`` (dicts with ``name``, ``stamp``, ``want``, ``job``) of one step: complete
    ones are skipped (their counts come from the stamp), the rest run in worker processes
    as in J1. Returns the manifest (also written to ``<out>/manifest[.K-of-N].json``)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    threads = threads or max(1, ((os.cpu_count() or 2) - 2) // max(1, workers))
    fn_ref = J._fn_ref(worker_fn or process_unit)
    # keyed by the hash of the package modules in the step's code (scripts do not hold
    # kernels): steps that run the same kernels share one compiled cache
    src_files = [f for f in git.get("code_files", []) if f.startswith("src/")]
    key = J.code_sha256(ROOT, src_files) if src_files else git["code_sha256"]
    cache_dir = str(Path(numba_cache_root) / key[:16])
    host_tag = J.tmp_tag().rsplit(".", 1)[0]
    man_path = out / J.manifest_name(slice_)
    record = {"commit": git.get("commit"), "dirty": bool(git.get("dirty"))}
    old = {}
    try:
        if man_path.is_file():
            old = {e["name"]: e for e in json.loads(man_path.read_text(encoding="utf-8"))["units"]}
    except (OSError, ValueError, KeyError, TypeError):
        old = {}
    manifest = {"format": f"llo-s2-{step.lower()}-manifest/1", "job": step, "git": git,
                "workers": workers, "threads_per_worker": threads, "min_free_gb": min_free_gb,
                "max_retries": max_retries, "unit_timeout_s": unit_timeout_s,
                "suspend_gap_s": J.SUSPEND_GAP_S, "slice": list(slice_), "host": host_tag,
                "units_selected": len(units), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "manifest_write_failures": 0, **(manifest_extra or {}), "units": []}
    entries, todo = {}, []
    for i, u in enumerate(units):
        base = {"name": u["name"], "stamp": u["stamp"]}
        st = stamp_if_complete(out / u["stamp"], u["want"])
        if st is not None:
            prev = old.get(u["name"], {})
            entries[i] = {**base, "status": "skipped_complete",
                          "output_sha256": st["content_sha256"], **st.get("counts", {})}
            entries[i].update({k: prev[k] for k in ("seconds", "peak_rss_bytes") if k in prev})
            continue
        entries[i] = {**base, "status": "pending"}
        todo.append({**u["job"], "idx": i, "name": u["name"], "unit": u["name"], "step": step,
                     "stamp": u["stamp"], "want": u["want"], "record": record,
                     "out_dir": str(out), "min_free_bytes": int(min_free_gb * 2**30),
                     "write_retries": write_retries, "write_backoff_s": write_backoff_s,
                     "numba_cache_dir": cache_dir})

    def save() -> bool:
        manifest["units"] = [entries[i] for i in sorted(entries)]
        manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            J.write_json_atomic(man_path, manifest, write_retries, write_backoff_s)
            return True
        except OSError as exc:
            manifest["manifest_write_failures"] += 1
            log(f"WARNING manifest write failed ({type(exc).__name__}); retried at the next write")
            return False

    n_skip = len(units) - len(todo)
    log(f"{step}: {len(units)} units (slice {slice_[0]}/{slice_[1]}), {n_skip} complete "
        f"(skipped), {len(todo)} to do; workers={workers} threads/worker={threads} "
        f"code={git['code_sha256'][:12]} commit={(git.get('commit') or 'none')[:12]} "
        f"dirty={git.get('dirty')}")
    save()
    J.low_priority()
    t_start = time.perf_counter()
    stat = {"done": 0, "failed": 0, "retried": 0, "workers_lost": 0, "timeouts": 0}
    deferrals: dict[int, int] = {}
    retries: dict[int, int] = {}
    isolate: set[int] = set()
    ready, waiting = list(todo), []
    running: dict = {}
    ctx = multiprocessing.get_context("spawn")
    awake = J.AwakeClock(clock)

    def finish(j, r):
        i = j["idx"]
        if r["status"] == "deferred":
            deferrals[i] = deferrals.get(i, 0) + 1
            if deferrals[i] <= max_deferrals:
                waiting.append((time.monotonic() + retry_s, j))
                log(f"  unit {i + 1}: deferred ({r['free_bytes'] / 2**30:.1f} GB free), "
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
        head = f"[{n_skip + n}/{len(units)}] {step} unit {i + 1}"
        if r["status"] == "done":
            cnt = " ".join(f"{k}={r[k]}" for k in count_keys if k in r)
            log(f"{head} out={r['output_sha256'][:12]} {cnt} {r['seconds']:.1f}s "
                f"peak_rss={r['peak_rss_bytes'] / 2**30:.2f}GB ETA {J.fmt_eta(eta)}")
        else:
            log(f"{head} FAILED: {r.get('error')} ETA {J.fmt_eta(eta)}")

    def start(j) -> None:
        r_conn, w_conn = ctx.Pipe(duplex=False)
        p = ctx.Process(target=J._child, args=(w_conn, fn_ref, j, threads), daemon=True)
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
        j, i = rec["job"], rec["job"]["idx"]
        rec["conn"].close()
        for p in out.glob(f"*.{host_tag}.{rec['proc'].pid}.tmp*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                J._unlink_quiet(p)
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
        log(f"  unit {i + 1}: {why}; retry {retries.get(i, 0)}/{max_retries}"
            + ("" if charged else " (not charged: other units were running; reruns alone)"))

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
                    J._stop(rec["proc"], 30.0)
                    finish(rec["job"], r)
                elif not rec["proc"].is_alive():
                    del running[i]
                    stat["workers_lost"] += 1
                    lost(rec, "worker process lost")
                elif rec["awake"] > unit_timeout_s:
                    del running[i]
                    J._stop(rec["proc"])
                    stat["timeouts"] += 1
                    lost(rec, "timeout")
    finally:
        for rec in running.values():
            J._stop(rec["proc"], 5.0)
            rec["conn"].close()
    good = [e for e in entries.values() if e["status"] in ("done", "skipped_complete")]
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["totals"] = {"done": stat["done"], "failed": stat["failed"], "skipped": n_skip,
                          "retried": stat["retried"], "workers_lost": stat["workers_lost"],
                          "timeouts": stat["timeouts"], "suspend_gaps": awake.jumps,
                          "suspended_s": round(awake.suspended_s, 1),
                          "wall_s": round(time.perf_counter() - t_start, 1)}
    manifest["counts"] = {k: sum(int(e.get(k, 0) or 0) for e in good) for k in count_keys}
    manifest["manifest_saved"] = save()
    log(f"{step} finished: {stat['done']} done, {n_skip} skipped, {stat['failed']} failed, "
        f"{stat['retried']} retried, {manifest['totals']['wall_s']}s")
    return manifest


def ok(manifest: dict) -> bool:
    units = manifest.get("units", manifest.get("shards", []))
    return (manifest["totals"]["failed"] == 0 and bool(manifest.get("manifest_saved", False))
            and all(e["status"] in ("done", "skipped_complete") for e in units))


def check_dirty(git: dict, smoke: bool, allow_dirty: bool, step: str) -> None:
    if git["dirty"] and not smoke and not allow_dirty:
        raise J.DirtyTreeError(f"uncommitted changes in the {step} code (or no git); commit "
                               "first or pass --allow-dirty (outputs then carry dirty=True)")


# ------------------------------------------------------------------ upstream J stamps
def shard_stamps(folder, step: str, shards: list[dict], check=None) -> dict:
    """Verified stamps of a J step for every shard of the M1 shard list (stem -> stamp).
    ``check(stem, stamp)`` raises ChainError for a stamp of another lineage. A missing,
    edited, incomplete or foreign stamp is a refusal (counted by reason)."""
    from lastlightout import testlock
    out, bad = {}, {}
    for s in shards:
        testlock.require_open(s["name"])
        stem = Path(s["name"]).stem
        try:
            st = read_stamp(Path(folder) / stamp_name(stem, step))
            if st.get("step") != step:
                raise ChainError("x: stamp of another step")
            if check is not None:
                check(stem, st)
            out[stem] = st
        except ChainError as exc:
            reason = str(exc).split(": ", 1)[-1]
            bad[reason] = bad.get(reason, 0) + 1
    if bad:
        raise ChainError(f"{step}: {sum(bad.values())} of {len(shards)} shards not usable ("
                         + "; ".join(f"{n}x {r}" for r, n in sorted(bad.items())) + ")")
    return out


def stamps_set_sha(stamps: dict) -> str:
    return set_sha256(sorted((k, v["content_sha256"]) for k, v in stamps.items()))


def m1_lineage(m1_dir) -> tuple[dict, Path]:
    """Verified M1 stamp and the path of its frozen S2 config (hash checked)."""
    m1 = load_upstream(Path(m1_dir) / stamp_name("m1", "M1"), "M1")
    cfg_path = Path(m1_dir) / m1["frozen_config_file"]
    if config_sha(cfg_path) != m1["frozen_config_sha256"]:
        raise ChainError("M1 frozen config does not match its stamp")
    return m1, cfg_path


def m2_lineage(m2_dir, m1_dir, j2_dir):
    """Verified M2 stamp, M1 stamp, frozen config, and the J2 stamps M2 was made from
    (refused if any J2 stamp changed since M2)."""
    m2 = load_upstream(Path(m2_dir) / stamp_name("m2", "M2"), "M2")
    m1, cfg_path = m1_lineage(m1_dir)
    if m2["want"]["m1_sha256"] != m1["content_sha256"]:
        raise ChainError("M2 was made from another M1")
    j2 = shard_stamps(j2_dir, "J2", m1["shards"], check=j2_check(m1))
    if stamps_set_sha(j2) != m2["want"]["j2_set_sha256"]:
        raise ChainError("J2 outputs changed since M2 (rerun M2)")
    return m2, m1, cfg_path, j2


def j2_check(m1: dict):
    sha = {Path(s["name"]).stem: s["input_sha256"] for s in m1["shards"]}

    def check(stem, st):
        w = st["want"]
        if w.get("m1_sha256") != m1["content_sha256"]:
            raise ChainError("x: J2 output of another M1")
        if w.get("input_sha256") != sha[stem]:
            raise ChainError("x: J2 output of another input")
    return check


def common_args(ap, j_step=True, results=True) -> None:
    """Flags shared by the step scripts (the style of s2_j1.py)."""
    if results:
        ap.add_argument("--results", type=Path, default=J.DEFAULT_RESULTS)
        ap.add_argument("--cut-cells", type=Path, default=J.DEFAULT_CUTS)
        ap.add_argument("--no-cut-cells", action="store_true")
        ap.add_argument("--files-list", type=Path, default=None)
        ap.add_argument("--no-files-check", action="store_true")
        ap.add_argument("--partial", action="store_true")
    ap.add_argument("--workers", type=int, default=3 if j_step else 1)
    ap.add_argument("--threads", type=int, default=None, help="numba/arrow threads per worker")
    if j_step:
        ap.add_argument("--slice", default="0/1",
                        help="K/N: only shards with stable hash mod N == K")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--unit-timeout-s", type=float, default=3600.0)
    ap.add_argument("--write-retries", type=int, default=5)
    ap.add_argument("--write-backoff-s", type=float, default=2.0)


def runner_kw(a) -> dict:
    return {"workers": a.workers, "threads": a.threads, "min_free_gb": a.min_free_gb,
            "max_retries": a.max_retries, "unit_timeout_s": a.unit_timeout_s,
            "write_retries": a.write_retries, "write_backoff_s": a.write_backoff_s}
