"""J4 (S2S3_impl section 3 and job table): detector scores of every V shard under the M2
noise model: product B per source and, from dev cells, the score histograms of the
normalisation.

    py scripts/s2_j4.py [--m1 ...] [--j2 ...] [--m2 ...] [--out F:/LastLightOut/s2/j4]
                        [--s3-config experiments/S3/config.json] [--slice K/N] [--workers 3]

Inputs: as J3 (verified M2 lineage, J2 set unchanged since M2), plus the S3 config
(canonical hash in the ``want``). Each V file is re-hashed and checked for held-out
sources. Per source the noise model comes from ``s2noise.source_noise`` (kappa, c_g, merged
group, fallback / small-group flag into the status column); sources without a model are
left out and counted.

Computed: T1-T4 and colour from V (``detect.run_v``), D1-D3 from the decoded G series
(``detect.decode_v_float`` + ``detect.run_search``). Not computed: T3(c) missed-visit scores
(they need the expected epochs of each source's subpixel from D and P, a list the spec
defines but no code builds yet), D used as veto / annotation, and D6 (needs the per-group
reference sample over all files; job J6). Score histograms are the ``detect_norm``
TailAccumulator state (histogram + exact top scores per detector, group, visit class of
usable G visits) of the dev sources, stored for the groups present in the shard only.

Outputs per shard: ``<stem>.dev.b.parquet``, ``<stem>.val.b.parquet`` (B: source_id, gid,
group, noise_flag, n_visits, the rounded float columns and the integer columns of run_v and
of D1-D3), ``<stem>.dev.j4tail.npz`` (groups, hist, top_keys, top_off, top_val) and the stamp
``<stem>.j4.json``. The val B file is not opened by any merge.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2_j2 as J2  # noqa: E402
import s2_j3 as J3  # noqa: E402
import s2_m2 as M2  # noqa: E402

FORMAT = "llo-s2-j4/1"
TAIL_FORMAT = "llo-s2-j4tail/1"
SCRIPT = "s2_j4.py"
USES = ("s2_j2.py", "s2_j3.py", "s2_m2.py")
DEFAULT_OUT = B.DEFAULT_ROOT / "j4"
COUNT_KEYS = ("dev_sources", "dev_sources_no_model", "dev_sources_scored", "val_sources",
              "val_sources_no_model", "val_sources_scored", "tail_groups")


def b_name(stem: str, part: str) -> str:
    return f"{stem}.{part}.b.parquet"


def tail_name(stem: str) -> str:
    return f"{stem}.dev.j4tail.npz"


def score(hk: dict, vk: dict, model, s3):
    """(B columns, raw score matrix, group, n_g) of the modelled sources of one part."""
    import numpy as np
    from lastlightout import detect as D, s2noise as S2
    gid = hk["gid"].astype(np.int64)
    n = gid.size
    kap, cfl, grp, flag = S2.source_noise(gid, model) if n else (
        np.ones((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.uint8))
    vd = {**hk, **vk}
    if n:
        F, I = D.run_v(vd, kap, cfl, s3, noise_flag=flag)
        dcfg = D.d_settings(s3)
        Fd, Id = D.d_columns(*D.run_search(*D.decode_v_float(vd), kap, cfl, dcfg,
                                           noise_flag=flag), dcfg)
    else:
        F, I = np.zeros((0, len(D.F_NAMES))), np.zeros((0, len(D.I_NAMES)), np.int32)
        Fd, Id = np.zeros((0, len(D.D_F_NAMES))), np.zeros((0, len(D.D_I_NAMES)), np.int32)
    cols = {"source_id": hk["source_id"].astype(np.int64), "gid": hk["gid"].astype(np.uint16),
            "group": grp.astype(np.int32), "noise_flag": flag.astype(np.uint8),
            "n_visits": hk["n_visits"].astype(np.uint16)}
    Fr, Fdr = D.round_scores(F), D.round_scores(Fd)
    for i, name in enumerate(D.F_NAMES):
        cols[name] = Fr[:, i]
    for i, name in enumerate(D.I_NAMES):
        cols[name] = np.ascontiguousarray(I[:, i], np.int32)
    for i, name in enumerate(D.D_F_NAMES):
        cols[name] = Fdr[:, i]
    for i, name in enumerate(D.D_I_NAMES):
        cols[name if name not in cols else f"d_{name}"] = np.ascontiguousarray(Id[:, i], np.int32)
    return cols, D.score_matrix(F, Fd), grp, I[:, D.ICOL["n_g"]]


def tail_arrays(S, grp, n_g, s3, stem):
    """TailAccumulator of the dev scores over the groups present (dense local ids during
    accumulation, global merged-group ids in the stored arrays)."""
    import numpy as np
    from lastlightout import detect as D, detect_norm as DN
    groups = np.unique(grp)
    kw = {k: v for k, v in s3["norm"].items() if not k.startswith("_")}
    acc = DN.TailAccumulator(D.SCORE_NAMES, max(1, groups.size), layout=None, key=stem, **kw)
    if groups.size:
        acc.add(S, np.searchsorted(groups, grp), n_g)
    keys = sorted(acc.tops)
    top_keys = np.array([[d, groups[g], vc] for d, g, vc in keys], np.int64).reshape(-1, 3)
    vals = [np.asarray(acc.tops[k], np.float64) for k in keys]
    off = np.zeros(len(vals) + 1, np.int64)
    np.cumsum([v.size for v in vals], out=off[1:])
    return {"groups": groups.astype(np.int64), "hist": acc.hist[:, :groups.size],
            "top_keys": top_keys, "top_off": off,
            "top_val": np.concatenate(vals) if vals else np.zeros(0, np.float64)}


def compute(job: dict) -> dict:
    import numpy as np
    from lastlightout import detect as D, vproduct as VP
    w = job["want"]
    cfg = VP.load_config(job["config"])
    if VP.config_sha256(cfg) != w["config_sha256"]:
        raise B.ChainError("frozen config changed during the run")
    if B.config_sha(job["s3_config"]) != w["s3_config_sha256"]:
        raise B.ChainError("S3 config changed during the run")
    s3 = D.load_config(job["s3_config"])
    model = B.load_model(job["model_path"], job["model_sha256"])
    stem = job["unit"]
    counts = {}
    for p in B.PARTS:
        h, v = B.read_v_verified(job["j2_dir"], stem, p, job["j2_files"], job.get("lock"))
        keep = B.modelled(h, model)
        hk, vk = B.subset_v(h, v, keep)
        cols, S, grp, n_g = score(hk, vk, model, s3)
        VP._write_parquet(B.new_tmp(job, b_name(stem, p)), cols)
        counts[f"{p}_sources"] = int(keep.sum())
        counts[f"{p}_sources_no_model"] = int((~keep).sum())
        counts[f"{p}_sources_scored"] = int(np.isfinite(S).any(axis=1).sum())
        if p == "dev":
            ta = tail_arrays(S, grp, n_g, s3, stem)
            counts["tail_groups"] = int(ta["groups"].size)
            VP.save_npz_det(B.new_tmp(job, tail_name(stem)), ta,
                            {"format": TAIL_FORMAT, "key": stem, "part": "dev",
                             "names": list(D.SCORE_NAMES), "m2_sha256": w["m2_sha256"],
                             "s3_config_sha256": w["s3_config_sha256"],
                             "n_groups": int(model["n_groups"])})
    return {"counts": counts}


def run(m1=B.DEFAULT_ROOT / "m1", j2=J2.DEFAULT_OUT, m2=M2.DEFAULT_OUT, out=DEFAULT_OUT,
        s3_config=B.DEFAULT_S3_CONFIG, *, slice_=(0, 1), allow_dirty=False, git_info=None,
        log=print, lock=None, **runner) -> dict:
    from lastlightout import testlock, vproduct as VP
    git = dict(git_info) if git_info is not None else B.git_state(B.entry_of(SCRIPT, *USES))
    B.check_dirty(git, False, allow_dirty, "J4")
    testlock.settings(lock, *VP.config_files(s3_config))
    m2st, m1st, cfg_path, j2st = B.m2_lineage(m2, m1, j2, lock)
    s3_sha = B.config_sha(s3_config)
    k, n = slice_
    units = []
    for stem, st in sorted(j2st.items()):
        if J.slice_of(stem, n) != k:
            continue
        want = {"format": FORMAT, "code_sha256": git["code_sha256"],
                "m2_sha256": m2st["content_sha256"], "j2_sha256": st["content_sha256"],
                "config_sha256": m1st["frozen_config_sha256"], "s3_config_sha256": s3_sha,
                "shard": stem}
        job = {"compute": ("s2_j4", "compute"), "code_entry": B.entry_of(SCRIPT, *USES),
               "config": str(cfg_path), "s3_config": str(s3_config), "j2_dir": str(j2),
               "j2_files": st["files"], **J3.model_job(m2st, m2)}
        units.append({"name": stem, "stamp": B.stamp_name(stem, "J4"), "want": want, "job": job})
    return B.run_units("J4", units, out, slice_=slice_, git=git, log=log, lock=lock, count_keys=COUNT_KEYS,
                       manifest_extra={"m2_sha256": m2st["content_sha256"]}, **runner)


def main() -> int:
    ap = argparse.ArgumentParser(description="J4: detector scores (B) and score histograms")
    B.common_args(ap, results=False)
    ap.add_argument("--m1", type=Path, default=B.DEFAULT_ROOT / "m1")
    ap.add_argument("--j2", type=Path, default=J2.DEFAULT_OUT)
    ap.add_argument("--m2", type=Path, default=M2.DEFAULT_OUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--s3-config", type=Path, default=B.DEFAULT_S3_CONFIG)
    a = ap.parse_args()
    try:
        m = run(a.m1, a.j2, a.m2, a.out, a.s3_config, slice_=J.parse_slice(a.slice),
                allow_dirty=a.allow_dirty, **B.runner_kw(a))
    except (ValueError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"J4 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
