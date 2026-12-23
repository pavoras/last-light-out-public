"""The S2/S3 chain on one machine: J1, M1, J2, M2, J3, M3, J4 in the order of the spec's job
table, each step into ``<root>/<step>``.

    py scripts/s2_chain.py [--root F:/LastLightOut/s2] [--results ...]
                           [--files-list ... | --no-files-check] [--partial] [--limit K]
                           [--cut-cells ... | --no-cut-cells] [--workers 3] [--threads T]
                           [--allow-dirty] [--from STEP] [--to STEP] [--continue-on-failed-checks]

Every step is resumable on its own (complete units are skipped by their stamps or, for J1,
by the J1 resume rule), so a rerun after a crash skips the finished steps quickly and
continues inside the step that was interrupted. The chain stops at the first step that
refuses (an input that does not verify; exit code 2) or has a failed unit (exit code 1).
Failed M1 checks also stop the chain (exit code 1). Starting downstream of a failed
M1 is refused. Use --continue-on-failed-checks for a diagnostic run.
Printed: per step the counts, the output hash (merges: the stamp's content hash; per-shard
steps: hash of the sorted (unit, output hash) list) and seconds; the same goes to
``<root>/chain_manifest.json``. ``--limit K`` restricts J1 and M1 (hence all later steps) to
the first K shards (smoke runs). The slice option of the per-shard steps is not offered
here: the merges need every shard.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2_j2 as J2  # noqa: E402
import s2_j3 as J3  # noqa: E402
import s2_j4 as J4  # noqa: E402
import s2_m1 as M1  # noqa: E402
import s2_m2 as M2  # noqa: E402
import s2_m3 as M3  # noqa: E402
from lastlightout import testlock  # noqa: E402

STEPS = ("J1", "M1", "J2", "M2", "J3", "M3", "J4")
REFUSALS = (B.ChainError, J.DiscoveryError, J.CutListError, J.DirtyTreeError, testlock.LockError,
            testlock.LockedFile, testlock.UnknownFile)


def step_hash(m: dict) -> str | None:
    units = m.get("units", m.get("shards", []))
    if len(units) == 1 and "units" in m:
        return units[0].get("output_sha256")
    return B.set_sha256(sorted((u["name"], u.get("output_sha256")) for u in units))


def run_chain(root=B.DEFAULT_ROOT, results=J.DEFAULT_RESULTS, *, config=J.DEFAULT_CONFIG,
              s3_config=B.DEFAULT_S3_CONFIG, chain_config=B.DEFAULT_CHAIN_CONFIG,
              cut_cells=J.DEFAULT_CUTS, no_cut_cells=False, files_list=J.DEFAULT_FILES,
              no_files_check=False, partial=False, limit=None, workers=3, threads=None,
              allow_dirty=False, steps=STEPS, log=print, worker_fns=None, min_free_gb=4.0,
              max_retries=2, unit_timeout_s=3600.0, retry_s=60.0,
              continue_on_failed_checks=False, lock=None) -> tuple[int, dict]:
    """Runs ``steps`` (in chain order). Returns (exit code, chain manifest)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    d = {s: root / s.lower() for s in STEPS}
    wf = worker_fns or {}
    one = {"min_free_gb": min_free_gb, "max_retries": max_retries,
           "unit_timeout_s": unit_timeout_s, "retry_s": retry_s, "threads": threads, "lock": lock}
    per = {**one, "workers": workers}
    merge = {**one, "workers": 1}
    inp = {"cut_cells": cut_cells, "no_cut_cells": no_cut_cells, "files_list": files_list,
           "no_files_check": no_files_check, "partial": partial}
    calls = {
        "J1": lambda: J.run(results, d["J1"], config, workers, threads, cut_cells, "unit",
                            min_free_gb, retry_s, 60, limit, log, no_cut_cells=no_cut_cells,
                            files_list=files_list, no_files_check=no_files_check,
                            partial=partial, allow_dirty=allow_dirty, max_retries=max_retries,
                            worker_fn=wf.get("J1"), lock=lock),
        "M1": lambda: M1.run(results, d["J1"], d["M1"], config, chain_config, limit=limit,
                             allow_dirty=allow_dirty, log=log, worker_fn=wf.get("M1"),
                             **{k: v for k, v in inp.items()}, **merge),
        "J2": lambda: J2.run(results, d["M1"], d["J2"], allow_dirty=allow_dirty, log=log,
                             worker_fn=wf.get("J2"), **inp, **per),
        "M2": lambda: M2.run(d["M1"], d["J2"], d["M2"], allow_dirty=allow_dirty, log=log,
                             worker_fn=wf.get("M2"), **merge),
        "J3": lambda: J3.run(d["M1"], d["J2"], d["M2"], d["J3"], allow_dirty=allow_dirty,
                             log=log, worker_fn=wf.get("J3"), **per),
        "M3": lambda: M3.run(d["M1"], d["J2"], d["M2"], d["J3"], d["M3"], chain_config,
                             allow_dirty=allow_dirty, log=log, worker_fn=wf.get("M3"), **merge),
        "J4": lambda: J4.run(d["M1"], d["J2"], d["M2"], d["J4"], s3_config,
                             allow_dirty=allow_dirty, log=log, worker_fn=wf.get("J4"), **per),
    }
    man = {"format": "llo-s2-chain/1", "root": str(root), "limit": limit, "steps": [],
           "continue_on_failed_checks": continue_on_failed_checks,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    man_path = root / "chain_manifest.json"
    code = 0
    verify_prior_m1 = "M1" not in steps and not continue_on_failed_checks
    for step in STEPS:
        if step not in steps:
            continue
        t0 = time.perf_counter()
        e = {"step": step}
        try:
            if verify_prior_m1 and step != "J1":
                prior, _ = B.m1_lineage(d["M1"], lock)
                if prior["counts"]["checks_failed"]:
                    raise B.ChainError("previous M1 checks failed. Use "
                                       "--continue-on-failed-checks for diagnostics.")
                verify_prior_m1 = False
            m = calls[step]()
        except REFUSALS as exc:
            e.update(status="refused", error=str(exc), seconds=round(time.perf_counter() - t0, 1))
            man["steps"].append(e)
            log(f"CHAIN {step} REFUSED: {exc}")
            code = 2
            break
        t = m["totals"]
        e.update(status="ok" if B.ok(m) else "failed", done=t["done"], skipped=t["skipped"],
                 failed=t["failed"], output_sha256=step_hash(m), counts=m.get("counts", {}),
                 seconds=round(time.perf_counter() - t0, 1))
        if step == "M1" and e["status"] == "ok" and e["counts"]["checks_failed"]:
            reason = f"{e['counts']['checks_failed']} M1 checks failed"
            if continue_on_failed_checks:
                log(f"CHAIN {reason}, continuing for diagnostics")
            else:
                e.update(status="failed", error=reason)
                log(f"CHAIN {reason}. Use --continue-on-failed-checks for diagnostics.")
        man["steps"].append(e)
        log(f"CHAIN {step} {e['status']}: done={e['done']} skipped={e['skipped']} "
            f"failed={e['failed']} out={(e['output_sha256'] or 'none')[:12]} {e['seconds']}s")
        J.write_json_atomic(man_path, man)
        if e["status"] != "ok":
            code = 1
            break
    man["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    man["exit_code"] = code
    J.write_json_atomic(man_path, man)
    return code, man


def main() -> int:
    ap = argparse.ArgumentParser(description="S2/S3 chain J1 -> J4 on one machine")
    ap.add_argument("--root", type=Path, default=B.DEFAULT_ROOT)
    ap.add_argument("--results", type=Path, default=J.DEFAULT_RESULTS)
    ap.add_argument("--config", type=Path, default=J.DEFAULT_CONFIG)
    ap.add_argument("--s3-config", type=Path, default=B.DEFAULT_S3_CONFIG)
    ap.add_argument("--chain-config", type=Path, default=B.DEFAULT_CHAIN_CONFIG)
    ap.add_argument("--cut-cells", type=Path, default=J.DEFAULT_CUTS)
    ap.add_argument("--no-cut-cells", action="store_true")
    ap.add_argument("--files-list", type=Path, default=None)
    ap.add_argument("--no-files-check", action="store_true")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--lock", type=Path, default=None,
                    help="committed lock file; needed to read test files")
    ap.add_argument("--continue-on-failed-checks", action="store_true",
                    help="Continue after failed M1 checks for diagnostics")
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--unit-timeout-s", type=float, default=3600.0)
    ap.add_argument("--from", dest="first", choices=STEPS, default=STEPS[0])
    ap.add_argument("--to", dest="last", choices=STEPS, default=STEPS[-1])
    a = ap.parse_args()
    try:
        fl = J.resolve_files_list(a.files_list, a.no_files_check)
    except J.DiscoveryError as exc:
        print(f"chain refused: {exc}", file=sys.stderr)
        return 2
    steps = STEPS[STEPS.index(a.first):STEPS.index(a.last) + 1]
    code, _ = run_chain(a.root, a.results, config=a.config, s3_config=a.s3_config,
                        chain_config=a.chain_config, cut_cells=a.cut_cells,
                        no_cut_cells=a.no_cut_cells, files_list=fl,
                        no_files_check=a.no_files_check, partial=a.partial, limit=a.limit,
                        workers=a.workers, threads=a.threads, allow_dirty=a.allow_dirty,
                        steps=steps, min_free_gb=a.min_free_gb, max_retries=a.max_retries,
                        unit_timeout_s=a.unit_timeout_s,
                        continue_on_failed_checks=a.continue_on_failed_checks, lock=a.lock)
    return code


if __name__ == "__main__":
    sys.exit(main())
