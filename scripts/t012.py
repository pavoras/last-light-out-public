"""T012: one-sided outlier runs and reference stars on the S1 development cells.

    py scripts/t012.py run     --chain DIR --out DIR [--workers N] [--threads N]
    py scripts/t012.py summary --chain DIR --out DIR

``--chain`` is the root of run 3 of T005 (folders m1, j2, j4). Only the ``*.dev.*`` files
named in the verified stamps are opened; a source in a held-out or validation cell, and any
file list other than that of S1 (T004), is a refusal. One fresh worker process per file;
complete files are skipped when the run is started again. Outputs are counts per group,
never source or cell numbers: <file>.counts.json, and summary.json with merged.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402

STEP, FORMAT = "T012", "llo-t012/1"
CONFIG = ROOT / "experiments" / "T012" / "config.json"
MODEL = ROOT / "experiments" / "S2P2" / "confirmation.json"
ENTRY = B.entry_of("t012.py")
LOCK = "run.lock"
COUNT_KEYS = ("dev_sources", "sources_counted", "visits_counted", "sources_too_few_visits",
              "sources_with_scores")


def json_sha(path):
    return hashlib.sha256(B.canonical(json.loads(Path(path).read_text(encoding="utf-8")))).hexdigest()


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def check_dev(sid, salt):
    """Refuse held-out and validation cells (no numbers in the message)."""
    import numpy as np
    from lastlightout import vproduct as VP
    VP.assert_open(sid)
    if VP.cell_partition(np.unique(sid >> 43), salt).any():
        raise B.ChainError("a source of a validation cell in a development file")


def read_scores(folder, stem, files, salt):
    import numpy as np
    from lastlightout import f3, t012 as T, testlock
    name = f"{stem}.dev.b.parquet"
    testlock.require_open(name)
    if name not in files:
        raise B.ChainError("J4 stamp lacks the development scores")
    import pyarrow as pa
    import pyarrow.parquet as pq
    buf = B.read_verified(Path(folder) / name, files[name])
    tab = pq.read_table(pa.BufferReader(pa.py_buffer(buf)), columns=["source_id", *T.SCORES])
    f3.check_no_holdout(tab)
    out = {k: tab.column(k).to_numpy() for k in tab.column_names}
    check_dev(out["source_id"].astype(np.int64), salt)
    return out


def compute(job):
    import numpy as np
    import pyarrow as pa
    from lastlightout import t012 as T, vproduct as VP
    pa.set_cpu_count(1)
    w = job["want"]
    if json_sha(CONFIG) != w["config_sha256"] or json_sha(MODEL) != w["model_sha256"]:
        raise B.ChainError("config or model changed since the run started")
    cfg = load_config()
    table = T.model_table(json.loads(MODEL.read_text(encoding="utf-8")))
    stem = job["unit"]
    h, v = B.read_v_verified(job["j2_dir"], stem, "dev", job["j2_files"])
    check_dev(h["source_id"].astype(np.int64), job["devval_salt"])
    scores = read_scores(job["j4_dir"], stem, job["j4_files"], job["devval_salt"])
    if not np.isin(scores["source_id"], h["source_id"]).all():
        raise B.ChainError("scores of sources that are not in the visit file")
    seed = int(hashlib.sha256(f"{cfg['seed']}:{stem}".encode()).hexdigest()[:16], 16)
    H, counts = T.file_counts(h, v, scores, table, cfg, seed)
    B.new_tmp(job, f"{stem}.counts.json").write_text(
        json.dumps({"format": FORMAT, "counts": T.pack(H)}, separators=(",", ":")), encoding="ascii")
    return {"counts": counts}


def context(chain, git):
    """Verified upstream stamps of the 348 S1 files and the lineage of this run."""
    chain = Path(chain)
    cfg = load_config()
    m1, frozen = B.m1_lineage(chain / "m1")
    names = sorted(s["name"] for s in m1["shards"])
    if hashlib.sha256("".join(f"{n}\n" for n in names).encode("ascii")).hexdigest() != cfg["files_sha256"]:
        raise B.ChainError("the file list is not that of S1 (T004)")
    j2 = B.shard_stamps(chain / "j2", "J2", m1["shards"], check=B.j2_check(m1))

    def same_j2(stem, st):
        if st["want"].get("j2_sha256") != j2[stem]["content_sha256"]:
            raise B.ChainError("x: scores of another J2 output")
    j4 = B.shard_stamps(chain / "j4", "J4", m1["shards"], check=same_j2)
    lineage = {"format": FORMAT, "code_sha256": git["code_sha256"], "config_sha256": json_sha(CONFIG),
               "model_sha256": json_sha(MODEL), "j2_set_sha256": B.stamps_set_sha(j2),
               "j4_set_sha256": B.stamps_set_sha(j4)}
    salt = json.loads(Path(frozen).read_text(encoding="utf-8"))["devval_salt"]
    return cfg, j2, j4, lineage, salt


def want_of(lineage, j2, j4, stem):
    keys = ("format", "code_sha256", "config_sha256", "model_sha256")
    return {**{k: lineage[k] for k in keys}, "j2_sha256": j2[stem]["content_sha256"],
            "j4_sha256": j4[stem]["content_sha256"], "shard": stem}


def lock(out, lineage, create=False):
    """One --out holds the results of one lineage."""
    path = Path(out) / LOCK
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "x", encoding="utf-8") as f:
                json.dump(lineage, f, indent=1)
        except FileExistsError:
            pass
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != lineage:
        raise B.ChainError(f"no {LOCK}, or --out belongs to another code, config or input")


def run(chain, out, *, only=None, allow_dirty=False, **runner):
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    _, j2, j4, lineage, salt = context(chain, git)
    stems = sorted(j2)
    if only is not None:
        if only not in j2:
            raise B.ChainError("--only names no S1 file")
        stems = [only]
    lock(out, lineage, create=True)
    units = [{"name": s, "stamp": B.stamp_name(s, STEP), "want": want_of(lineage, j2, j4, s),
              "job": {"compute": ("t012", "compute"), "code_entry": ENTRY, "devval_salt": salt,
                      "j2_dir": str(Path(chain) / "j2"), "j2_files": j2[s]["files"],
                      "j4_dir": str(Path(chain) / "j4"), "j4_files": j4[s]["files"]}}
             for s in stems]
    return B.run_units(STEP, units, out, git=git, count_keys=COUNT_KEYS, **runner)


def summary(chain, out, *, allow_dirty=False):
    import numpy as np
    from lastlightout import t012 as T, testlock
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    cfg, j2, j4, lineage, _ = context(chain, git)
    lock(out, lineage)
    H = {k: np.zeros(s, np.float64 if k == "ref_expected" else np.int64)
         for k, s in T.shapes(cfg).items()}
    totals, stamps = dict.fromkeys(COUNT_KEYS, 0), {}
    for stem in sorted(j2):
        st = stamps[stem] = B.read_stamp(Path(out) / B.stamp_name(stem, STEP))
        if st["step"] != STEP or st["want"] != want_of(lineage, j2, j4, stem):
            raise B.ChainError("a stamp of another run")
        name = f"{stem}.counts.json"
        testlock.require_open(name)
        doc = json.loads(bytes(B.read_verified(Path(out) / name, st["files"][name])))
        if doc["format"] != FORMAT:
            raise B.ChainError("counts of another format")
        T.add_packed(H, doc["counts"])
        for k in COUNT_KEYS:
            totals[k] += st["counts"][k]
    if H["n_hist"].sum() != totals["sources_counted"]:
        raise B.ChainError("group counts and stamps disagree")
    head = {"format": FORMAT, "lineage": lineage, "files": len(stamps), "config": cfg,
            "counts": totals, "stamps_sha256": B.stamps_set_sha(stamps)}
    doc = B.clean_json({**head, **T.summarise(H, cfg)})
    J.write_json_atomic(Path(out) / "merged.json", {**head, "merged": T.pack(H)})
    J.write_json_atomic(Path(out) / "summary.json", doc)
    return doc


def show(doc):
    print("group side floor: sources, share of deviating visits, sources with runs of 3+ (gap): "
          "observed / expected, not recurrent: observed / expected")
    for label, g in doc["groups"].items():
        if " " in label:
            continue
        for side in ("fainter", "brighter"):
            for floor, d in g[side].items():
                cols = [f"{sum(d[e]['gap']['longest'][3:])}/{sum(d[e]['gap']['expected'][3:]):.2f}"
                        for e in ("all", "not_recurrent")]
                share = d["all"]["share"] or 0.0
                print(f"{label:12s} {side:8s} {floor:5s} {g['sources']:9d} {share:.5f} {cols[0]:>18s} {cols[1]:>18s}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="T012: outlier runs and reference stars")
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--chain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--only", help="run: one file (timing test)")
    ap.add_argument("--allow-dirty", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            m = run(a.chain, a.out, only=a.only, allow_dirty=a.allow_dirty, workers=a.workers,
                    threads=a.threads, min_free_gb=a.min_free_gb)
            return 0 if B.ok(m) else 1
        show(summary(a.chain, a.out, allow_dirty=a.allow_dirty))
    except (ValueError, KeyError, TypeError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"T012 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
