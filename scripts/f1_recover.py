"""F1 (T001) recovery computation and verdict (PLAN.md v0.2, F1).

Usage:  py scripts/f1_recover.py SELECT_DIR FETCH_DIR OUTDIR [--config ...] [--allow-partial]

Reads SELECT_DIR/sources.parquet, FETCH_DIR/plan.json and FETCH_DIR/batches/*
(times and flags only, plus the per-batch record with the ids that returned no epoch
rows after the retry), writes per-source results, per-stratum tables, the table of ids
without epoch rows, the weighted table, verdict.txt and run_meta.json to OUTDIR.
Prints aggregate fractions and the verdict line only.

Weighting strata are |ecliptic latitude| band x magnitude bin (D004); density is
reported, never weighted. Weights files: {"weights": {"b<band>|m<mag>": w, ...}}.

Ids without any epoch rows (``no_epoch_rows``: Gaia has no epoch photometry for them)
are part of the population fact and are reported per stratum, but are excluded from
the recoverability fractions. Sources with epoch rows but no usable transit score zero.

A verdict is given only if
  - every batch of the fetch plan is complete and the plan is for this source list;
  - at most recover.no_epoch_rows_max_fraction (5 %) of the requested ids have no
    epoch rows after the retry;
  - with a weights file: every weighted stratum has data and every sampled stratum
    has a positive weight.
Otherwise the run aborts. --allow-partial: an incomplete fetch, or too many ids
without epoch rows, gives results labelled PARTIAL / INCOMPLETE and no verdict; a
strata mismatch is then tolerated (the common strata are used, labelled PROVISIONAL).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from lastlightout import f1                       # noqa: E402
from lastlightout.f1fetch import batch_path       # noqa: E402
from lastlightout.f1select import source_list_sha256   # noqa: E402
from lastlightout.holdout import is_held_out      # noqa: E402


def check_plan(fetch_dir: str, src_ids: np.ndarray) -> dict:
    """Compare the fetch plan with the source list and the batch files on disk.
    Returns dict(n_batches, done, missing, batch_ids) (batch_ids: ids per planned batch)."""
    plan_p = os.path.join(fetch_dir, "plan.json")
    if not os.path.exists(plan_p):
        raise SystemExit(f"no fetch plan ({plan_p}); cannot tell whether the fetch is complete")
    with open(plan_p) as f:
        plan = json.load(f)
    ids = np.unique(np.asarray(src_ids, dtype=np.int64))
    if plan["source_list_sha256"] != source_list_sha256(ids) or plan["n_sources"] != len(ids):
        raise SystemExit("fetch plan is for a different source list; abort")
    bs = int(plan["batch_size"])
    n = math.ceil(len(ids) / bs)
    batch_ids = [ids[k * bs:(k + 1) * bs] for k in range(n)]
    done = [k for k in range(n) if os.path.exists(batch_path(fetch_dir, k))]
    missing = [k for k in range(n) if k not in set(done)]
    return dict(n_batches=n, done=done, missing=missing, batch_ids=batch_ids)


def batch_no_rows(fetch_dir: str, k: int, ids, df: pd.DataFrame) -> list[int]:
    """Ids of planned batch k without epoch rows, from the Parquet, checked against the
    batch record written by f1_fetch (which also proves the per-id retry was made)."""
    rec_p = os.path.join(fetch_dir, "batches", f"batch_{k:05d}.json")
    if not os.path.exists(rec_p):
        raise SystemExit(f"batch {k}: no batch record ({rec_p}); per-id completeness unknown; "
                         f"re-fetch the batch")
    with open(rec_p) as f:
        rec = json.load(f)
    if "no_epoch_rows" not in rec:
        raise SystemExit(f"batch {k}: record has no 'no_epoch_rows' (fetched before the per-id "
                         f"retry existed); re-fetch the batch")
    have = set(df["source_id"].astype("int64").tolist()) if len(df) else set()
    if have - {int(x) for x in ids}:
        raise SystemExit(f"batch {k}: rows for ids outside the planned batch; abort")
    derived = sorted(int(x) for x in ids if int(x) not in have)
    if derived != sorted(int(x) for x in rec["no_epoch_rows"]):
        raise SystemExit(f"batch {k}: ids without rows in the Parquet ({len(derived)}) do not match "
                         f"the batch record ({len(rec['no_epoch_rows'])}); abort")
    return derived


def load_epochs(fetch_dir: str, batches: list[int], require_g_valid: bool,
                batch_ids=None) -> tuple[pd.DataFrame, dict, list[int]]:
    """Read the planned batch files. With require_g_valid every non-empty batch must carry
    the g_valid column (else abort: a missing column must not pass every row).
    Returns (epochs, info, ids without epoch rows) (the last only with batch_ids)."""
    if not batches:
        raise SystemExit("no fetched batches found")
    frames, no_rows = [], []
    for k in batches:
        df = pd.read_parquet(batch_path(fetch_dir, k))
        if batch_ids is not None:
            no_rows += batch_no_rows(fetch_dir, k, batch_ids[k], df)
        if require_g_valid and len(df) and "g_valid" not in df.columns:
            cols_note = ""
            meta_p = os.path.join(fetch_dir, "votable_meta.json")
            if os.path.exists(meta_p):
                with open(meta_p) as f:
                    cols_note = f"; columns received: {json.load(f).get('columns_received')}"
            raise SystemExit(f"require_g_valid is true but batch {k} has no g_valid column "
                             f"(no g_flux in the DataLink response){cols_note}")
        frames.append(df)
    ep = pd.concat(frames, ignore_index=True)
    info = dict(n_batch_files=len(batches), rows_total=int(len(ep)))
    ep = ep[np.isfinite(ep["g_obs_time"].to_numpy(dtype=float, na_value=np.nan))]
    info["rows_finite_time"] = int(len(ep))
    if require_g_valid:
        ep = ep[ep["g_valid"].fillna(False).astype(bool)]
    info["g_valid_required"] = bool(require_g_valid)
    info["rows_g_valid"] = int(len(ep))
    return ep, info, no_rows


def no_rows_table(src: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Requested ids and ids without epoch rows per stratum (src has column no_epoch_rows)."""
    g = src.groupby(by, observed=True)["no_epoch_rows"]
    t = pd.DataFrame({"n_requested": g.size(), "n_no_epoch_rows": g.sum().astype(int)})
    t["frac_no_epoch_rows"] = t["n_no_epoch_rows"] / t["n_requested"]
    return t.reset_index()


def load_weights(cfg_r: dict, config_dir: str):
    wf = cfg_r.get("weights_file")
    if not wf:
        return None, "EQUAL WEIGHTS (placeholder; population weights not yet computed)"
    p = wf if os.path.isabs(wf) else os.path.join(config_dir, wf)
    with open(p) as f:
        w = json.load(f)
    if w.get("equal", False):
        return None, w.get("label", "EQUAL WEIGHTS (placeholder)")
    try:
        f1.parse_weights(w["weights"], target_bins=[])          # key form and values only
    except ValueError as e:
        raise SystemExit(f"weights file {p}: {e}")
    return w["weights"], w.get("label", os.path.basename(p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("select_dir")
    ap.add_argument("fetch_dir")
    ap.add_argument("outdir")
    ap.add_argument("--config", default=os.path.join(REPO, "experiments", "T001", "config.json"))
    ap.add_argument("--allow-partial", action="store_true",
                    help="incomplete fetch or too many ids without epoch rows: results labelled "
                         "PARTIAL / INCOMPLETE, no verdict")
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = json.load(f)
    rc = cfg["recover"]

    src = pd.read_parquet(os.path.join(a.select_dir, "sources.parquet"))
    if is_held_out(src["source_id"].to_numpy(np.int64)).any():
        raise SystemExit("held-out sources in the source list; abort")
    plan = check_plan(a.fetch_dir, src["source_id"].to_numpy(np.int64))
    partial = bool(plan["missing"])
    if partial and not a.allow_partial:
        raise SystemExit(f"fetch incomplete: {len(plan['done'])}/{plan['n_batches']} batches "
                         f"done; no verdict (use --allow-partial for PARTIAL results)")
    if partial:      # only sources of fetched batches; unfetched sources are unknown, not zero
        fetched = np.concatenate([plan["batch_ids"][k] for k in plan["done"]]) if plan["done"] \
            else np.zeros(0, np.int64)
        src = src[src["source_id"].isin(fetched)]
    ep, info, no_rows = load_epochs(a.fetch_dir, plan["done"], rc["require_g_valid"],
                                    plan["batch_ids"])
    info.update(n_batches_planned=plan["n_batches"], n_batches_done=len(plan["done"]),
                partial=partial)
    if len(ep) and is_held_out(ep["source_id"].to_numpy(np.int64)).any():
        raise SystemExit("held-out sources in the epoch data; abort")

    # ids without any epoch rows after the per-id retry: reported, excluded from fractions
    src = src.copy()
    src["density_class"] = f1.density_class(src["density_deg2"], rc["density_class_edges_deg2"])
    src["no_epoch_rows"] = src["source_id"].isin(no_rows)
    n_req, n_empty = int(len(src)), int(src["no_epoch_rows"].sum())
    frac_empty = n_empty / n_req if n_req else 0.0
    max_empty = float(rc["no_epoch_rows_max_fraction"])
    incomplete = frac_empty > max_empty
    info.update(n_ids_requested=n_req, n_no_epoch_rows=n_empty, frac_no_epoch_rows=frac_empty,
                no_epoch_rows_max_fraction=max_empty, incomplete=incomplete)
    if incomplete and not a.allow_partial:
        raise SystemExit(
            f"{n_empty} of {n_req} requested ids ({frac_empty:.1%}) returned no epoch rows even "
            f"after the per-id retry, more than the allowed {max_empty:.1%} "
            f"(recover.no_epoch_rows_max_fraction); no verdict. Check the fetch (service fault, "
            f"wrong release or ids) and re-fetch the affected batches, or use --allow-partial "
            f"for INCOMPLETE results without a verdict")
    nr_tabs = {name: no_rows_table(src, by) for name, by in
               [("band_x_mag", ["beta_band", "mag_bin"]), ("density_x_mag", ["density_class", "mag_bin"])]}
    src = src[~src["no_epoch_rows"]]
    ep = ep[ep["source_id"].isin(src["source_id"])]

    start_jd, end_jd = f1.iso_to_jd(rc["mission_start"]), f1.iso_to_jd(rc["mission_end"])
    if rc["time_system"] == "auto":
        ts, fr = f1.detect_time_system(ep["g_obs_time"], start_jd, end_jd, rc["time_detect_margin_days"])
    else:
        ts, fr = rc["time_system"], None
    off = f1.TIME_SYSTEMS[ts]
    inside = f1.in_window_mask(ep["g_obs_time"].to_numpy(float), off, start_jd, end_jd)
    info.update(time_system=ts, time_offset_jd=off, time_fraction_in_window=fr,
                rows_outside_mission_dropped=int((~inside).sum()),
                frac_rows_outside_mission=float(np.mean(~inside)) if len(ep) else 0.0,
                mission_start_jd=start_jd, mission_end_jd=end_jd)
    ep = ep[inside]                       # dropped before visits are formed
    info["rows_used"] = int(len(ep))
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
                          ks=tuple(rc["k_visits"]),
                          missing_as_zero=rc["sources_without_usable_transits_count_as_zero"])
    strata_cols = ["source_id", "pos_id", "beta_band", "lon_bin", "hemisphere", "mag_bin", "G",
                   "density_deg2", "density_class"]
    res = res.merge(src[strata_cols], on="source_id", how="left")

    # weighting strata = band x mag (D004); both directions must match for a verdict
    weights, wlabel = load_weights(rc, os.path.dirname(os.path.abspath(a.config)))
    target = rc["target_mag_bins"]
    labels = []
    if partial:
        labels.append(f"PARTIAL ({len(plan['done'])}/{plan['n_batches']} batches)")
    if incomplete:
        labels.append(f"INCOMPLETE ({n_empty}/{n_req} ids without epoch rows, {frac_empty:.1%} > "
                      f"{max_empty:.1%})")
    no_data, no_weight = [], []
    if weights is None:
        labels.append("PROVISIONAL (equal weights)")
    else:
        no_data, no_weight = f1.strata_mismatch(res, weights, target)
        if no_data or no_weight:
            msg = f1.mismatch_message(no_data, no_weight)
            if not (partial or incomplete):
                raise SystemExit(f"{msg}; no verdict (weights must be keyed b<band>|m<mag> and "
                                 f"cover exactly the sampled strata; nothing is imputed)")
            labels.append(f"PROVISIONAL (strata mismatch: {msg})")
    mismatch = bool(no_data or no_weight)
    provisional = any(l.startswith("PROVISIONAL") for l in labels)

    os.makedirs(a.outdir, exist_ok=True)
    for name, t in nr_tabs.items():
        t.to_csv(os.path.join(a.outdir, f"no_epoch_rows_{name}.csv"), index=False)
    res.to_parquet(os.path.join(a.outdir, "per_source.parquet"), index=False)
    info["n_sources_listed"] = int(n_req)
    info["n_sources_scored"] = int(len(src))
    info["n_sources_with_usable_epochs"] = int(ep["source_id"].nunique())
    info["n_sources_in_results"] = int(res["source_id"].nunique())
    info["no_epoch_rows_band_x_mag"] = nr_tabs["band_x_mag"].to_dict(orient="records")

    for name, by in [("overall", []), ("mag_bin", ["mag_bin"]),
                     ("band_x_mag", ["beta_band", "mag_bin"]), ("lon_bin", ["lon_bin", "mag_bin"]),
                     ("hemisphere", ["hemisphere", "mag_bin"]),
                     ("density_x_mag", ["density_class", "mag_bin"])]:
        f1.stratum_table(res, by).to_csv(os.path.join(a.outdir, f"strata_{name}.csv"), index=False)

    wt = pd.concat([f1.weighted(res, weights, target, s, allow_mismatch=mismatch)
                    for s in f1.STAT_COLS], ignore_index=True)
    wt["weights"] = wlabel
    wt["labels"] = "; ".join(labels)
    wt.to_csv(os.path.join(a.outdir, "weighted_target.csv"), index=False)

    vd = rc["verdict"]
    ev = (float(vd["duration_days"]), vd["shape"], int(vd["k"]))
    row = wt[(wt.duration == ev[0]) & (wt["shape"] == ev[1]) & (wt.k == ev[2]) & (wt.stat == vd["stat"])]
    value = float(row["value"].iloc[0]) if len(row) else float("nan")
    boot, invalid = f1.bootstrap_weighted(res, weights, target, ev, rc["n_boot"], rc["seed"] + 7,
                                          vd["stat"], allow_mismatch=mismatch)
    frac_invalid = float(invalid.mean()) if invalid.size else float("nan")
    good = boot[~invalid]
    lo, hi = np.percentile(good, [5, 95]) if good.size else (np.nan, np.nan)
    if partial or incomplete or mismatch:
        v = None
    elif abs(rc["depth_mag"] - vd["depth_mag"]) > 1e-9:
        v = f"not evaluated (PLAN threshold is for depth {vd['depth_mag']} mag)"
    else:
        v = f1.verdict(value, vd["pass_at"], vd["stop_below"])
    passing = []
    if v == "restrict":
        bm = f1.stratum_table(res[res.mag_bin.isin(target)], ["beta_band", "mag_bin"])
        bm = bm[(bm.duration == ev[0]) & (bm["shape"] == ev[1]) & (bm.k == ev[2])]
        passing = [f"b{int(r.beta_band)}|m{int(r.mag_bin)}" for r in bm.itertuples()
                   if getattr(r, vd["stat"]) >= vd["pass_at"]]
    tag = "".join(l + " " for l in labels)
    head = "F1 RESULT (no verdict)" if v is None else f"F1 VERDICT: {v}"
    line = (f"{tag}{head}; weighted fraction of {int(ev[0])}-d {ev[1]} dips (depth "
            f"{rc['depth_mag']} mag, G<=19) with >={ev[2]} in-dip visits and a visit outside = "
            f"{value:.3f} (90% stratified position-bootstrap {lo:.3f}-{hi:.3f}, invalid replicates "
            f"{frac_invalid:.1%}); thresholds pass>={vd['pass_at']}, stop<{vd['stop_below']}; "
            f"ids without epoch rows {n_empty}/{n_req} ({frac_empty:.1%}, excluded); weights: {wlabel}")
    if passing:
        line += f"; passing strata (band|mag): {', '.join(passing)}"
    with open(os.path.join(a.outdir, "verdict.txt"), "w") as f:
        f.write(line + "\n")
    info.update(verdict=v, verdict_value=value, bootstrap_90=[float(lo), float(hi)],
                bootstrap_n=int(invalid.size), bootstrap_invalid_fraction=frac_invalid,
                provisional=provisional, labels=labels, weighted_strata_without_data=no_data,
                sampled_strata_without_weight=no_weight, weights_label=wlabel, config=cfg)
    with open(os.path.join(a.outdir, "run_meta.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"sources listed {n_req}, without epoch rows after retry {n_empty} ({frac_empty:.1%}; "
          f"limit {max_empty:.1%}; excluded from fractions), scored {info['n_sources_scored']}, "
          f"with usable epochs {info['n_sources_with_usable_epochs']}; rows used {info['rows_used']} "
          f"of {info['rows_total']}; batches {info['n_batches_done']}/{info['n_batches_planned']}")
    nb = nr_tabs["band_x_mag"]
    print("ids without epoch rows per band|mag (n/requested):",
          {f"b{int(r.beta_band)}|m{int(r.mag_bin)}": f"{int(r.n_no_epoch_rows)}/{int(r.n_requested)}"
           for r in nb.itertuples() if r.n_no_epoch_rows})
    print(f"time system: {ts} (JD offset {off}); rows outside mission window dropped "
          f"{info['rows_outside_mission_dropped']} ({info['frac_rows_outside_mission']:.4f})")
    print(f"bootstrap: {invalid.size} replicates, invalid (a stratum empty) {frac_invalid:.1%}")
    if mismatch:
        print(f"strata mismatch (PROVISIONAL, no verdict): {f1.mismatch_message(no_data, no_weight)}")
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
