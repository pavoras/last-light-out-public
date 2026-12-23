"""T015: first measurement with the run statistic, S1 development cells (design only).

    py scripts/t015_runs.py run     --chain DIR [--out DIR] [--files N]
    py scripts/t015_runs.py summary --chain DIR [--out DIR]

``--chain`` is the root of run 3 of T005 (folders m1, j2), as in T013. Only the ``*.dev.*``
files named in the verified stamps are opened; a source in a held-out or validation cell, and
any file list other than that of S1 (T004), is a refusal. Files are computed one after the
other, each in a fresh worker process; complete files are skipped when the run is started
again. ``--files N``: at most N files that are not complete yet. The outputs hold single
sources and stay in ``--out``, which must lie outside the repository:

    <file>.selected.parquet  one row per star with a run for the smallest number of visits
    <file>.counts.json       counts per group
    summary.json             counts only, all files
    selected.parquet         the rows of all files, for the look-up in the catalogue
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402

STEP, FORMAT = "T015", "llo-t015/1"
CONFIG = ROOT / "experiments" / "T015" / "config.json"
RULE = B.DEFAULT_S3_CONFIG
DEFAULT_OUT = Path("F:/LastLightOut/runs/T015")
ENTRY = B.entry_of("t015_runs.py", "t013.py", "t012.py")
COUNT_KEYS = ("dev_sources", "stars", "stars_scored", "stars_under_5_visits", "stars_selected",
              "visits_scored", "visits_merged")
N_FIRST = 3                                 # files before the expected total time is printed


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def settings():
    """Hashes of everything that is set outside the code."""
    return {"config_sha256": P.json_sha(CONFIG), "t013_config_sha256": P.json_sha(Q.CONFIG),
            "rule_sha256": B.config_sha(RULE), "model_sha256": P.json_sha(P.MODEL)}


def compute(job):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lastlightout import runstat as RS, t012 as T, t015 as V
    pa.set_cpu_count(1)
    if any(job["want"][k] != sha for k, sha in settings().items()):
        raise B.ChainError("config or model changed since the run started")
    stem = job["unit"]
    table = T.model_table(json.loads(P.MODEL.read_text(encoding="utf-8")))
    h, v = B.read_v_verified(job["j2_dir"], stem, "dev", job["j2_files"])
    P.check_dev(h["source_id"].astype(np.int64), job["devval_salt"])
    R, H, counts = V.survey(h, v, table, Q.load_config(), load_config(), RS.load_rule(RULE))
    pq.write_table(pa.table(R), B.new_tmp(job, f"{stem}.selected.parquet"), compression="zstd")
    B.new_tmp(job, f"{stem}.counts.json").write_text(
        json.dumps({"format": FORMAT, "counts": {k: a.tolist() for k, a in H.items()}}), encoding="ascii")
    return {"counts": counts}


def context(chain, git):
    """Verified J2 stamps of the S1 files, the lineage of this run and the salt of the split."""
    _, j2, lineage, salt = Q.context(chain, git)
    return j2, {"format": FORMAT, "code_sha256": git["code_sha256"], **settings(),
                "j2_set_sha256": lineage["j2_set_sha256"]}, salt


def want_of(lineage, j2, stem):
    return {**{k: a for k, a in lineage.items() if k != "j2_set_sha256"},
            "j2_sha256": j2[stem]["content_sha256"], "shard": stem}


def timed(log, todo, total, clock=time.perf_counter):
    """``log`` that adds the expected time after the first files; the first one is left out,
    as it may include the compilation."""
    done = []

    def f(line):
        log(line)
        if line.startswith("["):
            done.append(clock())
            if len(done) == min(N_FIRST, todo) > 1:
                each = (done[-1] - done[0]) / (len(done) - 1)
                log(f"expected: {each:.1f} s per file, {J.fmt_eta(each * total)} for all {total} files")
    return f


def run(chain, out, *, files=None, allow_dirty=False, log=print, **runner):
    Q.outside_repo(out)
    if files is not None and files < 1:
        raise B.ChainError("--files must be at least 1")
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    j2, lineage, salt = context(chain, git)
    P.lock(out, lineage, create=True)
    units, todo = [], 0
    for s in sorted(j2):
        want, stamp = want_of(lineage, j2, s), B.stamp_name(s, STEP)
        if B.stamp_if_complete(Path(out) / stamp, want) is None:
            if todo == files:
                continue
            todo += 1
        units.append({"name": s, "stamp": stamp, "want": want,
                      "job": {"compute": ("t015_runs", "compute"), "code_entry": ENTRY, "devval_salt": salt,
                              "j2_dir": str(Path(chain) / "j2"), "j2_files": j2[s]["files"]}})
    return B.run_units(STEP, units, out, git=git, count_keys=COUNT_KEYS, workers=1, threads=1,
                       log=timed(log, todo, len(j2)), **runner)


def summary(chain, out, *, allow_dirty=False):
    """summary.json and selected.parquet of a complete run."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lastlightout import runstat as RS, t015 as V, testlock
    Q.outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    j2, lineage, salt = context(chain, git)
    P.lock(out, lineage)
    cfg, rule = load_config(), RS.load_rule(RULE)
    H, totals, stamps, tabs = V.empty(cfg), dict.fromkeys(COUNT_KEYS, 0), {}, []
    for stem in sorted(j2):
        testlock.require_open(stem)
        st = stamps[stem] = B.read_stamp(Path(out) / B.stamp_name(stem, STEP))
        if st["step"] != STEP or st["want"] != want_of(lineage, j2, stem):
            raise B.ChainError("a stamp of another run")
        read = {k: B.read_verified(Path(out) / f"{stem}.{k}", st["files"][f"{stem}.{k}"])
                for k in ("selected.parquet", "counts.json")}
        doc = json.loads(bytes(read["counts.json"]))["counts"]
        for k, a in H.items():
            a += np.array(doc[k], a.dtype)
        tabs.append(B.read_parquet_bytes(read["selected.parquet"]))
        for k in COUNT_KEYS:
            totals[k] += st["counts"][k]
    tab = pa.concat_tables(tabs)
    if tab.num_rows != totals["stars_selected"] or tab.num_rows != H["status"][:, RS.RUN].sum() or \
            H["status"].sum() != totals["stars"] + totals["stars_under_5_visits"]:
        raise B.ChainError("rows, group counts and stamps disagree")
    R = {k: tab.column(k).to_numpy() for k in tab.column_names}
    P.check_dev(R["source_id"], salt)
    tmp = B.tmp_path(Path(out) / "selected.parquet")
    pq.write_table(tab, tmp, compression="zstd")
    tmp.replace(Path(out) / "selected.parquet")
    doc = B.clean_json({"format": FORMAT, "lineage": lineage, "files": len(stamps), "config": cfg,
                        "counts": totals, "stamps_sha256": B.stamps_set_sha(stamps),
                        **V.summarise(R, H, cfg, rule)})
    J.write_json_atomic(Path(out) / "summary.json", doc)
    return doc


def show(doc):
    a = doc["groups"]["all"]
    print("stars:", ", ".join(f"{k} {n}" for k, n in a["stars_by_status"].items()))
    print("side, depth, level: share of visits, probability that the next one deviates too, in random order")
    for side in ("fainter", "brighter"):
        for floor, d in a[side].items():
            for level, r in d.items():
                print(f"  {side:8s} {floor:9s} {level}: {r['share']} {r['p_next']} {r['p_next_random_order']}")
    print("selection: stars, per million, left without shared visits, recurrent, L_all; by depth; by duration")
    for name, d in doc["selected"].items():
        print(f"  {name}: {d['stars']} {d['by_group']['all']['per_million']} {d['left_without_shared']} "
              f"{d['recurrent']} {d['L_all_ok']}; {list(d['by_depth'].values())}; {list(d['by_duration'].values())}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="T015: run statistic on the S1 development cells")
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--chain", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--files", type=int, help="run: at most this many files that are not complete")
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--allow-dirty", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            return 0 if B.ok(run(a.chain, a.out, files=a.files, allow_dirty=a.allow_dirty,
                                 min_free_gb=a.min_free_gb)) else 1
        show(summary(a.chain, a.out, allow_dirty=a.allow_dirty))
    except (ValueError, KeyError, TypeError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"T015 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
