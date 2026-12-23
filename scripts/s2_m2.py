"""M2 (S2S3_impl section 2 and job table): kappa and the merge map from the dev H_s of
all J2 outputs: noise table v1.

    py scripts/s2_m2.py [--m1 F:/LastLightOut/s2/m1] [--j2 F:/LastLightOut/s2/j2]
                        [--out F:/LastLightOut/s2/m2] [--allow-dirty]

Inputs: the verified M1 stamp and frozen config; one verified J2 stamp per shard of the M1
list (same M1, same input hash; any missing or edited stamp refuses M2). The worker reads
only dev files: the ``s2acc`` accumulators (merged with ``s2noise.merge_acc``, which refuses
mixed code / config / cut-list hashes and a shard given twice) and the dev V files (floor
pass), each re-hashed against its J2 stamp from the bytes it decodes.

Steps (all in s2noise, no new statistic): first ``noise_model`` without floor, the
``floor_pass`` over dev V with its kappa_w, then ``noise_model`` with the floor statistic
(merge map = ``model.rep``), and ``noise_table`` (kappa, s range, fraction above 2 kappa).
Output ``noise_model.npz`` (members ``model.*``, ``acc.*``, ``hc.*``, ``table.*``) and the
stamp ``m2.m2.json``; its ``want`` holds the hash of the set of J2 stamps, so J3/J4 refuse
when a J2 output changed after M2. Run on one platform class (spec 5).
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

FORMAT = "llo-s2-m2/1"
MODEL_FORMAT = "llo-s2-m2model/1"
SCRIPT = "s2_m2.py"
USES = ("s2_j2.py",)
DEFAULT_OUT = B.DEFAULT_ROOT / "m2"
MODEL_NAME = "noise_model.npz"
FOLD = 32
MODEL_KEYS = ("kappa", "kappa_s", "cfloor", "kappa_w", "floor_used", "rep", "group",
              "n_sources", "small", "n_groups", "max_fallback_bins")
COUNT_KEYS = ("shards", "dev_gids", "dev_sources", "groups", "groups_small", "groups_floor")


def merge_dev_acc(job: dict):
    """merge_acc of the dev s2acc files, folded in batches (bounded memory)."""
    from lastlightout import s2noise as S2, sample
    acc, batch = None, []

    def fold(acc, batch):
        return S2.merge_acc(([acc] if acc is not None else []) + batch, "dev",
                            allow_dirty=True, allow_no_cuts=job["allow_no_cuts"])
    for s in job["shards"]:
        name = J2.acc_name(s["stem"], "dev")
        if name not in s["files"]:
            raise B.ChainError("J2 stamp lacks a dev accumulator")
        arrays, meta = sample.arrays(Path(job["j2_dir"]) / name, s["files"][name], lock=job.get("lock"))
        if meta.get("format") != J2.ACC_FORMAT or meta.get("config_sha256") != job["want"]["config_sha256"]:
            raise B.ChainError("dev accumulator of another format or config")
        batch.append((arrays, meta))
        if len(batch) >= FOLD:
            acc, batch = fold(acc, batch), []
    if batch or acc is None:
        acc = fold(acc, batch)
    return acc


def dev_v(job: dict):
    for s in job["shards"]:
        yield B.read_v_verified(job["j2_dir"], s["stem"], "dev", s["files"], job.get("lock"))


def compute(job: dict) -> dict:
    import numpy as np
    from lastlightout import s2noise as S2, vproduct as VP
    w = job["want"]
    cfg = VP.load_config(job["config"])
    if VP.config_sha256(cfg) != w["config_sha256"]:
        raise B.ChainError("frozen config changed during the run")
    arrays, meta = merge_dev_acc(job)
    if meta.get("dirty") and not job["allow_dirty"]:
        raise B.ChainError("every J2 output was made from uncommitted code; pass --allow-dirty")
    if arrays["gid"].size == 0:
        raise B.ChainError("no dev sources in the J2 outputs")
    acc = {k: arrays[k] for k in ("gid", "N", "H_s", "H_w", "P")}
    model0 = S2.noise_model(acc, cfg, None)
    hc = S2.floor_pass(dev_v(job), cfg, model0, "dev")
    model = S2.noise_model(acc, cfg, hc)
    table = S2.noise_table(acc, cfg)
    out = {f"model.{k}": np.asarray(model[k]) for k in MODEL_KEYS}
    out.update({f"acc.{k}": np.asarray(v) for k, v in acc.items()})
    out.update({"hc.gid": hc["gid"], "hc.H_c": hc["H_c"]})
    out.update({f"table.{k}": v for k, v in table.items()})
    VP.save_npz_det(B.new_tmp(job, MODEL_NAME), out,
                    {"format": MODEL_FORMAT, "m1_sha256": w["m1_sha256"],
                     "config_sha256": w["config_sha256"], "j2_set_sha256": w["j2_set_sha256"],
                     "n_inputs": meta["n_inputs"], "commits": meta["commits"],
                     "dirty": bool(meta["dirty"])})
    g = model["group"]
    used = g >= 0
    counts = {"shards": len(job["shards"]), "dev_gids": int(acc["gid"].size),
              "dev_sources": int(acc["N"].sum()), "groups": int(model["n_groups"]),
              "groups_small": int(np.unique(g[used & model["small"]]).size),
              "groups_floor": int(np.unique(g[used & model["floor_used"]]).size)}
    return {"counts": counts, "extra": {"model_file": MODEL_NAME}}


def run(m1=B.DEFAULT_ROOT / "m1", j2=J2.DEFAULT_OUT, out=DEFAULT_OUT, *, allow_dirty=False,
        git_info=None, log=print, lock=None, **runner) -> dict:
    git = dict(git_info) if git_info is not None else B.git_state(B.entry_of(SCRIPT, *USES))
    B.check_dirty(git, False, allow_dirty, "M2")
    m1st, cfg_path = B.m1_lineage(m1, lock)
    j2st = B.shard_stamps(j2, "J2", m1st["shards"], check=B.j2_check(m1st), lock=lock)
    want = {"format": FORMAT, "code_sha256": git["code_sha256"],
            "m1_sha256": m1st["content_sha256"], "config_sha256": m1st["frozen_config_sha256"],
            "j2_set_sha256": B.stamps_set_sha(j2st)}
    shards = [{"stem": k, "files": {n: h for n, h in v["files"].items() if ".dev." in n}}
              for k, v in sorted(j2st.items())]
    unit = {"name": "m2", "stamp": B.stamp_name("m2", "M2"), "want": want,
            "job": {"compute": ("s2_m2", "compute"), "code_entry": B.entry_of(SCRIPT, *USES),
                    "config": str(cfg_path), "j2_dir": str(j2), "shards": shards,
                    "allow_dirty": bool(allow_dirty),
                    "allow_no_cuts": m1st["cut_cells_sha256"] == J.NO_CUTS_SHA}}
    return B.run_units("M2", [unit], out, git=git, log=log, lock=lock, count_keys=COUNT_KEYS, **runner)


def main() -> int:
    ap = argparse.ArgumentParser(description="M2: noise model (kappa, merge map, floor)")
    B.common_args(ap, j_step=False, results=False)
    ap.add_argument("--m1", type=Path, default=B.DEFAULT_ROOT / "m1")
    ap.add_argument("--j2", type=Path, default=J2.DEFAULT_OUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    try:
        m = run(a.m1, a.j2, a.out, allow_dirty=a.allow_dirty, **B.runner_kw(a))
    except (B.ChainError, J.DirtyTreeError) as exc:
        print(f"M2 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
