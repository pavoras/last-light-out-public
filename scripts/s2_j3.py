"""J3 (S2S3_impl section 2 and job table): residual pass of every V shard under the M2
noise model: H_z (per gid, band, nclass) and H_zt (per 64 d time bin), the exit-report
inputs.

    py scripts/s2_j3.py [--m1 ...] [--j2 ...] [--m2 F:/LastLightOut/s2/m2]
                        [--out F:/LastLightOut/s2/j3] [--slice K/N] [--workers 3]

Inputs: verified M2 stamp and noise model, M1 stamp and frozen config, and the J2 stamps of
the M1 shard list; refused if the set of J2 stamps differs from the one M2 was made from.
Each V file is re-hashed against its J2 stamp from the bytes decoded and checked for
held-out sources. Sources whose gid has no noise model (``s2noise.source_noise`` refuses
it: no dev sources within the fallback distance) are left out and counted. H_w and P of
the job table are already in the J2 accumulators and are not repeated here.

Outputs per shard: ``<stem>.dev.j3.npz`` and ``<stem>.val.j3.npz`` (merge_acc inputs,
key space ``hz``; M3 opens dev only) and the stamp ``<stem>.j3.json``.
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
import s2_m2 as M2  # noqa: E402

FORMAT = "llo-s2-j3/1"
ACC_FORMAT = "llo-s2-j3acc/1"
SCRIPT = "s2_j3.py"
USES = ("s2_j2.py", "s2_m2.py")
DEFAULT_OUT = B.DEFAULT_ROOT / "j3"
COUNT_KEYS = ("dev_sources", "dev_sources_no_model", "val_sources", "val_sources_no_model")


def hz_name(stem: str, part: str) -> str:
    return f"{stem}.{part}.j3.npz"


def compute(job: dict) -> dict:
    import numpy as np
    from lastlightout import kernels as K, s2noise as S2, testlock, vproduct as VP
    testlock.require_open(job["unit"])
    w = job["want"]
    cfg = VP.load_config(job["config"])
    if VP.config_sha256(cfg) != w["config_sha256"]:
        raise B.ChainError("frozen config changed during the run")
    model = B.load_model_npz(B.read_verified(job["model_path"], job["model_sha256"]))
    stem = job["unit"]
    rec = job.get("record", {})
    counts = {}
    for p in B.PARTS:
        h, v = B.read_v_verified(job["j2_dir"], stem, p, job["j2_files"])
        keep = B.modelled(h, model)
        hk, vk = B.subset_v(h, v, keep)
        if keep.any():
            acc, _ = S2.residual_pass([(hk, vk)], cfg, model, p)
        else:
            nb = cfg["hist"]["z"]["nbin"]
            ntb = cfg["patch_epochs"]["n_time_bins"]
            acc = {"gid": np.zeros(0, np.int64), "H_z": np.zeros((0, 3, 3, nb), np.int64),
                   "H_zt": np.zeros((0, 3, ntb, K.ZT_EDGES.size + 1), np.int64)}
        meta = {"format": ACC_FORMAT, "space": "hz", "part": p, "model": w["m2_sha256"],
                "code_sha256": w["code_sha256"], "config_sha256": w["config_sha256"],
                "cut_cells_sha256": job["cut_cells_sha256"], "shard": stem,
                "input_sha256": job["input_sha256"], "commit": rec.get("commit"),
                "dirty": bool(rec.get("dirty"))}
        VP.save_npz_det(B.new_tmp(job, hz_name(stem, p)),
                        {k: np.ascontiguousarray(acc[k], np.int64) for k in ("gid", "H_z", "H_zt")},
                        meta)
        counts[f"{p}_sources"] = int(keep.sum())
        counts[f"{p}_sources_no_model"] = int((~keep).sum())
    return {"counts": counts}


def model_job(m2st: dict, m2_dir) -> dict:
    return {"model_path": str(Path(m2_dir) / M2.MODEL_NAME),
            "model_sha256": m2st["files"][M2.MODEL_NAME]}


def run(m1=B.DEFAULT_ROOT / "m1", j2=J2.DEFAULT_OUT, m2=M2.DEFAULT_OUT, out=DEFAULT_OUT, *,
        slice_=(0, 1), allow_dirty=False, git_info=None, log=print, **runner) -> dict:
    git = dict(git_info) if git_info is not None else B.git_state(B.entry_of(SCRIPT, *USES))
    B.check_dirty(git, False, allow_dirty, "J3")
    m2st, m1st, cfg_path, j2st = B.m2_lineage(m2, m1, j2)
    k, n = slice_
    units = []
    for stem, st in sorted(j2st.items()):
        if J.slice_of(stem, n) != k:
            continue
        want = {"format": FORMAT, "code_sha256": git["code_sha256"],
                "m2_sha256": m2st["content_sha256"], "j2_sha256": st["content_sha256"],
                "config_sha256": m1st["frozen_config_sha256"], "shard": stem}
        job = {"compute": ("s2_j3", "compute"), "code_entry": B.entry_of(SCRIPT, *USES),
               "config": str(cfg_path), "j2_dir": str(j2), "j2_files": st["files"],
               "input_sha256": st["want"]["input_sha256"],
               "cut_cells_sha256": st["want"]["cut_cells_sha256"], **model_job(m2st, m2)}
        units.append({"name": stem, "stamp": B.stamp_name(stem, "J3"), "want": want, "job": job})
    return B.run_units("J3", units, out, slice_=slice_, git=git, log=log, count_keys=COUNT_KEYS,
                       manifest_extra={"m2_sha256": m2st["content_sha256"]}, **runner)


def main() -> int:
    ap = argparse.ArgumentParser(description="J3: residual pass (H_z) under the M2 noise model")
    B.common_args(ap, results=False)
    ap.add_argument("--m1", type=Path, default=B.DEFAULT_ROOT / "m1")
    ap.add_argument("--j2", type=Path, default=J2.DEFAULT_OUT)
    ap.add_argument("--m2", type=Path, default=M2.DEFAULT_OUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    try:
        m = run(a.m1, a.j2, a.m2, a.out, slice_=J.parse_slice(a.slice),
                allow_dirty=a.allow_dirty, **B.runner_kw(a))
    except (ValueError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"J3 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
