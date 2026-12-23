"""M3: the S2 exit report (S2S3_impl section 2, "Exit criterion") from the dev J3 outputs.
The job table names the J3 outputs "exit report inputs"; this is the merge that reads them.

    py scripts/s2_m3.py [--m1 ...] [--j2 ...] [--m2 ...] [--j3 F:/LastLightOut/s2/j3]
                        [--out F:/LastLightOut/s2/m3] [--chain-config experiments/S2/chain.json]

Inputs: verified M2 lineage (as J3) and one verified J3 stamp per shard of the M1 list,
made from this M2 and the shard's current J2 stamp. Dev files only, each re-hashed.

``s2noise.exit_report`` per M2 group and band: width (q84 - q16)/2 of H_z, widths per
nclass, per 64 d time bin shift and width with flags, and the
bootstrap over files (``n_boot`` resamples of the file list, seeded). To bound memory the
bootstrap runs on chunks of representative gids (same resampling for every chunk).
Judge groups with at least min_visits by overlap of width +/- 2 SE with [0.9, 1.1].
Parameters in chain.json ``m3``. The report uses M2 representative gids, the saved
histograms retain the original gids.

Outputs: ``hz_merged.npz`` (dev H_z, H_zt), ``exit_report.json`` (rows and summary) and the
stamp ``m3.m3.json`` with the summary counts.
"""
from __future__ import annotations

import argparse
import json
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
from lastlightout import testlock  # noqa: E402

FORMAT = "llo-s2-m3/1"
SCRIPT = "s2_m3.py"
USES = ("s2_j2.py", "s2_j3.py", "s2_m2.py")
DEFAULT_OUT = B.DEFAULT_ROOT / "m3"
HZ_NAME = "hz_merged.npz"
REPORT_NAME = "exit_report.json"
FOLD = 32
COUNT_KEYS = ("files", "group_bands", "group_bands_pass", "group_bands_fail",
              "group_bands_unjudged", "time_bins_flagged", "exit_pass")


def _read(job, stem):
    from lastlightout import sample
    name = J3.hz_name(stem, "dev")
    files = job["j3_files"][stem]
    if name not in files:
        raise B.ChainError("J3 stamp lacks a dev output")
    arrays, meta = sample.arrays(Path(job["j3_dir"]) / name, files[name], lock=job.get("lock"))
    if meta.get("format") != J3.ACC_FORMAT or meta.get("model") != job["want"]["m2_sha256"]:
        raise B.ChainError("J3 output of another format or noise model")
    return arrays, meta


def compute(job: dict) -> dict:
    import numpy as np
    from lastlightout import s2noise as S2, vproduct as VP
    w = job["want"]
    cfg = VP.load_config(job["config"])
    if VP.config_sha256(cfg) != w["config_sha256"]:
        raise B.ChainError("frozen config changed during the run")
    if B.chain_config_sha(job["chain_config"]) != w["chain_config_sha256"]:
        raise B.ChainError("chain config changed during the run")
    mc = B.load_chain_config(job["chain_config"])["m3"]
    model = B.load_model(job["model_path"], job["model_sha256"])
    rep = model["rep"]
    stems = job["stems"]
    acc, batch = None, []
    for stem in stems:
        batch.append(_read(job, stem))
        if len(batch) >= FOLD:
            acc = S2.merge_acc(([acc] if acc else []) + batch, "dev", allow_dirty=True,
                               allow_no_cuts=job["allow_no_cuts"])
            batch = []
    if batch or acc is None:
        acc = S2.merge_acc(([acc] if acc else []) + batch, "dev", allow_dirty=True,
                           allow_no_cuts=job["allow_no_cuts"])
    arrays, meta = acc
    if meta.get("dirty") and not job["allow_dirty"]:
        raise B.ChainError("every J3 output was made from uncommitted code; pass --allow-dirty")
    hz = S2.group_hz(arrays, rep)
    gids = hz["gid"]
    if gids.size == 0:
        raise B.ChainError("no dev H_z")
    kw = {k: mc[k] for k in ("seed", "shift_sigma", "shift_min", "min_n")}
    kw["min_visits"] = int(mc.get("min_visits", 10_000))
    pooled = [r for r in S2.exit_report(hz, cfg, None, **kw) if r["gid"] is None]
    rows = []
    n_boot = int(mc["n_boot"])
    per_gid = len(stems) * int(np.prod(hz["H_z"].shape[1:])) * 8 * 2
    chunk = max(1, int(mc["max_stack_bytes"]) // max(1, per_gid))
    for a in range(0, gids.size, chunk):
        cg = gids[a:a + chunk]
        sub = {"gid": cg, "H_z": hz["H_z"][a:a + chunk], "H_zt": hz["H_zt"][a:a + chunk]}
        per_file = None
        if n_boot > 0:
            per_file = []
            for stem in stems:
                fa, _ = _read(job, stem)
                sel = np.isin(rep[fa["gid"]], cg)
                per_file.append(S2.group_hz({"gid": fa["gid"][sel], "H_z": fa["H_z"][sel]}, rep))
        rows += [r for r in S2.exit_report(sub, cfg, per_file, n_boot=n_boot, **kw)
                 if r["gid"] is not None]
    rows += pooled
    grp = [r for r in rows if "pass" in r]
    eligible = [r for r in grp if r["n"] >= kw["min_visits"]]
    judged = [r for r in eligible if r["pass"] is not None]
    summary = {"files": len(stems), "group_bands": len(grp),
               "group_bands_pass": sum(r["pass"] for r in judged),
               "group_bands_fail": sum(not r["pass"] for r in judged),
               "group_bands_unjudged": len(grp) - len(judged),
               "time_bins_flagged": sum(bool(r.get("flag")) for r in rows if "time_bin" in r),
               # A missing SE in an eligible group prevents certifying the run.
               "exit_pass": int(bool(eligible) and all(r["pass"] is True for r in eligible))}
    VP.save_npz_det(B.new_tmp(job, HZ_NAME), {k: np.ascontiguousarray(v, np.int64)
                                             for k, v in arrays.items()},
                    {"format": "llo-s2-m3hz/1", "m2_sha256": w["m2_sha256"],
                     "j3_set_sha256": w["j3_set_sha256"], "n_inputs": meta["n_inputs"],
                     "commits": meta["commits"], "dirty": bool(meta["dirty"])})
    doc = {"format": "llo-s2-exit/2", "gid_key": "M2 representative gid",
           "parameters": {**kw, "n_boot": n_boot},
           "summary": summary, "rows": B.clean_json(rows)}
    t = B.new_tmp(job, REPORT_NAME)
    t.write_text(json.dumps(doc, sort_keys=True, indent=0) + "\n", encoding="utf-8", newline="\n")
    return {"counts": summary, "extra": {"report_file": REPORT_NAME}}


def run(m1=B.DEFAULT_ROOT / "m1", j2=J2.DEFAULT_OUT, m2=M2.DEFAULT_OUT, j3=J3.DEFAULT_OUT,
        out=DEFAULT_OUT, chain_config=B.DEFAULT_CHAIN_CONFIG, *, allow_dirty=False,
        git_info=None, log=print, lock=None, **runner) -> dict:
    git = dict(git_info) if git_info is not None else B.git_state(B.entry_of(SCRIPT, *USES))
    B.check_dirty(git, False, allow_dirty, "M3")
    testlock.settings(lock, chain_config)
    m2st, m1st, cfg_path, j2st = B.m2_lineage(m2, m1, j2, lock)

    def check(stem, st):
        if st["want"].get("m2_sha256") != m2st["content_sha256"]:
            raise B.ChainError("x: J3 output of another M2")
        if st["want"].get("j2_sha256") != j2st[stem]["content_sha256"]:
            raise B.ChainError("x: J3 output of another J2 output")
    j3st = B.shard_stamps(j3, "J3", m1st["shards"], check=check, lock=lock)
    want = {"format": FORMAT, "code_sha256": git["code_sha256"],
            "m2_sha256": m2st["content_sha256"], "config_sha256": m1st["frozen_config_sha256"],
            "j3_set_sha256": B.stamps_set_sha(j3st),
            "chain_config_sha256": B.chain_config_sha(chain_config)}
    unit = {"name": "m3", "stamp": B.stamp_name("m3", "M3"), "want": want,
            "job": {"compute": ("s2_m3", "compute"), "code_entry": B.entry_of(SCRIPT, *USES),
                    "config": str(cfg_path), "chain_config": str(chain_config),
                    **J3.model_job(m2st, m2),
                    "j3_dir": str(j3), "stems": sorted(j3st),
                    "j3_files": {k: v["files"] for k, v in j3st.items()},
                    "allow_dirty": bool(allow_dirty),
                    "allow_no_cuts": m1st["cut_cells_sha256"] == J.NO_CUTS_SHA}}
    return B.run_units("M3", [unit], out, git=git, log=log, lock=lock, count_keys=COUNT_KEYS, **runner)


def main() -> int:
    ap = argparse.ArgumentParser(description="M3: S2 exit report from the dev J3 outputs")
    B.common_args(ap, j_step=False, results=False)
    ap.add_argument("--m1", type=Path, default=B.DEFAULT_ROOT / "m1")
    ap.add_argument("--j2", type=Path, default=J2.DEFAULT_OUT)
    ap.add_argument("--m2", type=Path, default=M2.DEFAULT_OUT)
    ap.add_argument("--j3", type=Path, default=J3.DEFAULT_OUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--chain-config", type=Path, default=B.DEFAULT_CHAIN_CONFIG)
    a = ap.parse_args()
    try:
        m = run(a.m1, a.j2, a.m2, a.j3, a.out, a.chain_config, allow_dirty=a.allow_dirty,
                **B.runner_kw(a))
    except (B.ChainError, J.DirtyTreeError) as exc:
        print(f"M3 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
