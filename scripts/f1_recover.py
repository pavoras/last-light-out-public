"""F1 (T001) recovery computation and verdict (PLAN.md v0.2, F1).

Usage:  py scripts/f1_recover.py SELECT_DIR FETCH_DIR OUTDIR [--config ...]

Reads SELECT_DIR/sources.parquet and FETCH_DIR/batches/*.parquet (times and flags only),
writes per-source results, per-stratum tables, the weighted table, verdict.txt and
run_meta.json to OUTDIR. Prints aggregate fractions and the verdict line only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from lastlightout import f1                       # noqa: E402
from lastlightout.holdout import is_held_out      # noqa: E402


def load_epochs(fetch_dir: str, require_g_valid: bool) -> tuple[pd.DataFrame, dict]:
    files = sorted(glob.glob(os.path.join(fetch_dir, "batches", "batch_*.parquet")))
    if not files:
        raise SystemExit("no fetched batches found")
    ep = pd.concat([pd.read_parquet(f, columns=None) for f in files], ignore_index=True)
    info = dict(n_batch_files=len(files), rows_total=int(len(ep)))
    ep = ep[np.isfinite(ep["g_obs_time"].to_numpy(dtype=float, na_value=np.nan))]
    info["rows_finite_time"] = int(len(ep))
    if require_g_valid and "g_valid" in ep.columns:
        ep = ep[ep["g_valid"].fillna(False).astype(bool)]
    info["g_valid_column_present"] = "g_valid" in ep.columns
    info["rows_used"] = int(len(ep))
    return ep, info


def load_weights(cfg_r: dict, config_dir: str):
    wf = cfg_r.get("weights_file")
    if not wf:
        return None, "EQUAL WEIGHTS (placeholder; population weights not yet computed)"
    p = wf if os.path.isabs(wf) else os.path.join(config_dir, wf)
    with open(p) as f:
        w = json.load(f)
    if w.get("equal", False):
        return None, w.get("label", "EQUAL WEIGHTS (placeholder)")
    return w["weights"], w.get("label", os.path.basename(p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("select_dir")
    ap.add_argument("fetch_dir")
    ap.add_argument("outdir")
    ap.add_argument("--config", default=os.path.join(REPO, "experiments", "T001", "config.json"))
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = json.load(f)
    rc = cfg["recover"]
    os.makedirs(a.outdir, exist_ok=True)

    src = pd.read_parquet(os.path.join(a.select_dir, "sources.parquet"))
    if is_held_out(src["source_id"].to_numpy(np.int64)).any():
        raise SystemExit("held-out sources in the source list; abort")
    ep, info = load_epochs(a.fetch_dir, rc["require_g_valid"])
    if len(ep) and is_held_out(ep["source_id"].to_numpy(np.int64)).any():
        raise SystemExit("held-out sources in the epoch data; abort")
    ep = ep[ep["source_id"].isin(src["source_id"])]

    start_jd, end_jd = f1.iso_to_jd(rc["mission_start"]), f1.iso_to_jd(rc["mission_end"])
    if rc["time_system"] == "auto":
        ts, fr = f1.detect_time_system(ep["g_obs_time"], start_jd, end_jd, rc["time_detect_margin_days"])
    else:
        ts, fr = rc["time_system"], None
    off = f1.TIME_SYSTEMS[ts]
    jd = ep["g_obs_time"].to_numpy(float) + off
    info.update(time_system=ts, time_offset_jd=off, time_fraction_in_window=fr,
                frac_rows_outside_mission=float(np.mean((jd < start_jd) | (jd > end_jd))),
                mission_start_jd=start_jd, mission_end_jd=end_jd)
    meta_p = os.path.join(a.fetch_dir, "votable_meta.json")
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            vm = json.load(f)
        info["votable_time_fields"] = [t.get("time_fields") for t in vm.get("tables", [])]
        info["votable_timesys"] = vm.get("timesys")
        info["votable_layout"] = vm.get("layout")

    res = f1.run_recovery(ep, src, start_jd=start_jd, end_jd=end_jd, time_offset_jd=off,
                          durations=rc["durations_days"], shapes=rc["shapes"],
                          n_starts=rc["n_starts"], seed=rc["seed"], depth=rc["depth_mag"],
                          faint_limit=rc["faint_limit_g"], visit_gap=rc["visit_gap_days"],
                          ks=tuple(rc["k_visits"]), missing_as_zero=rc["missing_sources_count_as_zero"])
    strata_cols = ["source_id", "pos_id", "beta_band", "lon_bin", "hemisphere", "mag_bin", "G",
                   "density_deg2"]
    res = res.merge(src[strata_cols], on="source_id", how="left")
    res["density_class"] = f1.density_class(res["density_deg2"], rc["density_class_edges_deg2"])
    res.to_parquet(os.path.join(a.outdir, "per_source.parquet"), index=False)
    info["n_sources_listed"] = int(len(src))
    info["n_sources_with_epochs"] = int(ep["source_id"].nunique())
    info["n_sources_in_results"] = int(res["source_id"].nunique())

    for name, by in [("overall", []), ("mag_bin", ["mag_bin"]),
                     ("band_x_mag", ["beta_band", "mag_bin"]), ("lon_bin", ["lon_bin", "mag_bin"]),
                     ("hemisphere", ["hemisphere", "mag_bin"]),
                     ("density_x_mag", ["density_class", "mag_bin"])]:
        f1.stratum_table(res, by).to_csv(os.path.join(a.outdir, f"strata_{name}.csv"), index=False)

    weights, wlabel = load_weights(rc, os.path.dirname(os.path.abspath(a.config)))
    provisional = weights is None
    target = rc["target_mag_bins"]
    wt = pd.concat([f1.weighted(res, weights, target, s) for s in f1.STAT_COLS], ignore_index=True)
    wt["weights"] = wlabel
    wt.to_csv(os.path.join(a.outdir, "weighted_target.csv"), index=False)

    vd = rc["verdict"]
    ev = (float(vd["duration_days"]), vd["shape"], int(vd["k"]))
    row = wt[(wt.duration == ev[0]) & (wt["shape"] == ev[1]) & (wt.k == ev[2]) & (wt.stat == vd["stat"])]
    value = float(row["value"].iloc[0]) if len(row) else float("nan")
    boot = f1.bootstrap_weighted(res, weights, target, ev, rc["n_boot"], rc["seed"] + 7, vd["stat"])
    lo, hi = np.nanpercentile(boot, [5, 95]) if np.isfinite(boot).any() else (np.nan, np.nan)
    v = f1.verdict(value, vd["pass_at"], vd["stop_below"])
    if abs(rc["depth_mag"] - vd["depth_mag"]) > 1e-9:
        v = f"not evaluated (PLAN threshold is for depth {vd['depth_mag']} mag)"
    passing = []
    if v == "restrict":
        bm = f1.stratum_table(res[res.mag_bin.isin(target)], ["beta_band", "mag_bin"])
        bm = bm[(bm.duration == ev[0]) & (bm["shape"] == ev[1]) & (bm.k == ev[2])]
        passing = [f"b{int(r.beta_band)}|m{int(r.mag_bin)}" for r in bm.itertuples()
                   if getattr(r, vd["stat"]) >= vd["pass_at"]]
    tag = "PROVISIONAL (equal weights) " if provisional else ""
    line = (f"{tag}F1 VERDICT: {v}; weighted fraction of {int(ev[0])}-d {ev[1]} dips (depth "
            f"{rc['depth_mag']} mag, G<=19) with >={ev[2]} in-dip visits and a visit outside = "
            f"{value:.3f} (90% position-bootstrap {lo:.3f}-{hi:.3f}); thresholds pass>={vd['pass_at']}, "
            f"stop<{vd['stop_below']}; weights: {wlabel}")
    if passing:
        line += f"; passing strata (band|mag): {', '.join(passing)}"
    with open(os.path.join(a.outdir, "verdict.txt"), "w") as f:
        f.write(line + "\n")
    info.update(verdict=v, verdict_value=value, bootstrap_90=[float(lo), float(hi)],
                provisional=provisional, weights_label=wlabel, config=cfg)
    with open(os.path.join(a.outdir, "run_meta.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"sources listed {info['n_sources_listed']}, with epochs {info['n_sources_with_epochs']}; "
          f"rows used {info['rows_used']} of {info['rows_total']}")
    print(f"time system: {ts} (JD offset {off}); fraction of rows outside mission window "
          f"{info['frac_rows_outside_mission']:.4f}")
    piv = wt.pivot_table(index=["duration", "shape"], columns=["stat", "k"], values="value")
    print(f"weighted, target G<=19 ({wlabel}):")
    print(piv.round(3).to_string())
    bym = f1.stratum_table(res, ["mag_bin"])
    bym = bym[(bym.duration == ev[0]) & (bym["shape"] == ev[1]) & (bym.k == ev[2])]
    print(f"unweighted {vd['stat']} per magnitude bin for the verdict event (bin 3 = 19<G<=20.5):",
          {int(r.mag_bin): round(float(getattr(r, vd['stat'])), 3) for r in bym.itertuples()})
    print(line)


if __name__ == "__main__":
    main()
