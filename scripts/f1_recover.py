"""F1 (T001) recovery computation and verdict (PLAN.md v0.2, F1).

Usage:  py scripts/f1_recover.py SELECT_DIR FETCH_DIR OUTDIR [--config ...] [--allow-partial]

Reads SELECT_DIR/sources.parquet, FETCH_DIR/plan.json and FETCH_DIR/batches/*
(times and flags only, plus the per-batch record with the ids that returned no epoch
rows after the retry), writes per-source results, per-stratum tables, the table of ids
without epoch rows, the weighted table, verdict.txt and run_meta.json to OUTDIR.
Prints aggregate fractions and the verdict line only.

Weighting strata are |ecliptic latitude| band x magnitude bin (D004); density is
reported, never weighted. Weights files: {"weights": {"b<band>|m<mag>": w, ...}}.

Ids without any epoch rows (``no_epoch_rows``: Gaia has no epoch photometry for them,
so a Gaia search cannot find a dip in them) count as NOT recoverable (every fraction
zero) in the population value on which the verdict is computed. The value over the ids
with epoch rows only is reported next to it as the conditional value
(weighted_target_conditional.csv). Ids without rows are also reported per stratum.
Sources with epoch rows but no usable transit score zero.

Input validation (any failure aborts, also with --allow-partial):
  - no duplicate source ids in the source list, the plan's batches or the batch records;
    no duplicate (source_id, transit_id) rows;
  - each batch record agrees with its Parquet and the plan: n_ids, rows,
    sources_with_rows, g_valid_present, no_epoch_rows, retried (contains every id
    without rows), recovered_on_retry (= retried minus no_epoch_rows, all with rows)
    and retry_calls (= ceil(len(retried) / retry_batch_size));
  - g_valid has no missing values (a response without g_flux concatenated with one
    that has it would leave gaps);
  - the stored magnitude bins equal the bins recomputed from G (select.mag_bin_edges);
  - no missing value reaches the scoring (checked again in f1.run_recovery).

A verdict is given only if
  - every batch of the fetch plan is complete and the plan is for this source list;
  - at most recover.no_epoch_rows_max_fraction (5 %) of the requested ids have no
    epoch rows after the retry (a data-quality limit: more suggests a fetch fault);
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

from lastlightout import f1, testlock                       # noqa: E402
from lastlightout.archive import DATALINK_MAX_IDS  # noqa: E402
from lastlightout.epoch import VALID_COL          # noqa: E402
from lastlightout.f1fetch import batch_path, duplicate_ids, duplicate_transits   # noqa: E402
from lastlightout.f1select import mag_bin, source_list_sha256   # noqa: E402
from lastlightout.holdout import is_held_out      # noqa: E402


def check_plan(fetch_dir: str, src_ids: np.ndarray) -> dict:
    """Compare the fetch plan with the source list and the batch files on disk.
    Returns dict(n_batches, done, missing, batch_ids) (batch_ids: ids per planned batch)."""
    plan_p = os.path.join(fetch_dir, "plan.json")
    if not os.path.exists(plan_p):
        raise SystemExit(f"no fetch plan ({plan_p}); cannot tell whether the fetch is complete")
    with open(plan_p) as f:
        plan = json.load(f)
    ids = np.asarray(src_ids, dtype=np.int64)
    dup = duplicate_ids(ids)
    if dup:
        raise SystemExit(f"source list has {len(dup)} duplicate source ids (e.g. {dup[:3]}); abort")
    ids = np.sort(ids)
    if plan["source_list_sha256"] != source_list_sha256(ids) or int(plan["n_sources"]) != len(ids):
        raise SystemExit("fetch plan is for a different source list; abort")
    bs = plan["batch_size"]
    if not isinstance(bs, int) or not 1 <= bs <= DATALINK_MAX_IDS:
        raise SystemExit(f"fetch plan batch_size {bs!r} is not an integer in 1..{DATALINK_MAX_IDS}; abort")
    n = math.ceil(len(ids) / bs)
    batch_ids = [ids[k * bs:(k + 1) * bs] for k in range(n)]
    planned = np.concatenate(batch_ids) if batch_ids else np.zeros(0, np.int64)
    if duplicate_ids(planned) or len(planned) != len(ids):
        raise SystemExit("planned batches repeat or miss source ids; abort")
    done = [k for k in range(n) if os.path.exists(batch_path(fetch_dir, k))]
    missing = [k for k in range(n) if k not in set(done)]
    return dict(n_batches=n, done=done, missing=missing, batch_ids=batch_ids, batch_size=bs)


REC_KEYS = ("n_ids", "rows", "sources_with_rows", "g_valid_present", "retry_batch_size",
            "retry_calls", "retried", "recovered_on_retry", "no_epoch_rows")


def _id_list(k: int, rec: dict, key: str, ids: set) -> list[int]:
    v = rec[key]
    if not isinstance(v, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        raise SystemExit(f"batch {k}: record field {key!r} is not a list of integer ids; abort")
    dup = duplicate_ids(v)
    if dup:
        raise SystemExit(f"batch {k}: record field {key!r} repeats source ids {dup[:3]}; abort")
    if set(v) - ids:
        raise SystemExit(f"batch {k}: record field {key!r} lists ids outside the planned batch; abort")
    return sorted(v)


def _int_field(k: int, rec: dict, key: str) -> int:
    v = rec[key]
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise SystemExit(f"batch {k}: record field {key!r} = {v!r} is not a non-negative integer; abort")
    return v


def validate_batch(fetch_dir: str, k: int, ids, df: pd.DataFrame) -> list[int]:
    """Check planned batch k: its Parquet ``df`` against the batch record written by
    f1_fetch and against the plan (``ids`` = the planned ids of the batch). Any mismatch
    aborts. Returns the ids of the batch without epoch rows."""
    rec_p = os.path.join(fetch_dir, "batches", f"batch_{k:05d}.json")
    if not os.path.exists(rec_p):
        raise SystemExit(f"batch {k}: no batch record ({rec_p}); per-id completeness unknown; "
                         f"re-fetch the batch")
    with open(rec_p) as f:
        rec = json.load(f)
    if "no_epoch_rows" not in rec:
        raise SystemExit(f"batch {k}: record has no 'no_epoch_rows' (fetched before the per-id "
                         f"retry existed); re-fetch the batch")
    absent = [key for key in REC_KEYS if key not in rec]
    if absent:
        raise SystemExit(f"batch {k}: record lacks {absent}; cannot check the batch; re-fetch it")
    idset = {int(x) for x in ids}
    for c in ("source_id", "g_obs_time"):
        if c not in df.columns:
            raise SystemExit(f"batch {k}: Parquet has no {c!r} column; abort")
    if len(df) and df["source_id"].isna().any():
        raise SystemExit(f"batch {k}: rows without a source_id; abort")
    have = set(df["source_id"].astype("int64").tolist()) if len(df) else set()
    if have - idset:
        raise SystemExit(f"batch {k}: rows for ids outside the planned batch; abort")
    n_dup = duplicate_transits(df)
    if n_dup:
        raise SystemExit(f"batch {k}: {n_dup} duplicate (source_id, transit_id) rows; abort")
    # counts against the Parquet and the plan
    checks = [("n_ids", _int_field(k, rec, "n_ids"), len(idset), "planned ids"),
              ("rows", _int_field(k, rec, "rows"), int(len(df)), "Parquet rows"),
              ("sources_with_rows", _int_field(k, rec, "sources_with_rows"), len(have),
               "ids with rows in the Parquet")]
    for key, got, want, what in checks:
        if got != want:
            raise SystemExit(f"batch {k}: record {key} = {got} but {what} = {want}; abort")
    if bool(rec["g_valid_present"]) != (VALID_COL in df.columns) or not isinstance(rec["g_valid_present"], bool):
        raise SystemExit(f"batch {k}: record g_valid_present = {rec['g_valid_present']!r} but the "
                         f"Parquet {'has' if VALID_COL in df.columns else 'has no'} g_valid column; abort")
    # ids without rows, retry and recovery lists
    derived = sorted(idset - have)
    no_rows = _id_list(k, rec, "no_epoch_rows", idset)
    retried = _id_list(k, rec, "retried", idset)
    recovered = _id_list(k, rec, "recovered_on_retry", idset)
    if derived != no_rows:
        raise SystemExit(f"batch {k}: ids without rows in the Parquet ({len(derived)}) do not match "
                         f"the batch record ({len(no_rows)}); abort")
    if set(no_rows) - set(retried):
        raise SystemExit(f"batch {k}: {len(set(no_rows) - set(retried))} ids without rows are not "
                         f"in the record's retried list (no per-id retry made); abort")
    if recovered != sorted(set(retried) - set(no_rows)):
        raise SystemExit(f"batch {k}: recovered_on_retry ({len(recovered)}) is not retried minus "
                         f"no_epoch_rows ({len(set(retried) - set(no_rows))}); abort")
    rbs = _int_field(k, rec, "retry_batch_size")
    if not 1 <= rbs <= DATALINK_MAX_IDS:
        raise SystemExit(f"batch {k}: record retry_batch_size = {rbs} outside 1..{DATALINK_MAX_IDS}; abort")
    calls = _int_field(k, rec, "retry_calls")
    if calls != math.ceil(len(retried) / rbs):
        raise SystemExit(f"batch {k}: record retry_calls = {calls} but {len(retried)} retried ids in "
                         f"calls of {rbs} need {math.ceil(len(retried) / rbs)}; abort")
    return derived


def load_epochs(fetch_dir: str, batches: list[int], require_g_valid: bool,
                batch_ids=None) -> tuple[pd.DataFrame, dict, list[int]]:
    """Read the planned batch files. With require_g_valid every non-empty batch must carry
    the g_valid column (else abort: a missing column must not pass every row); a g_valid
    with missing values always aborts (a response without g_flux was concatenated with
    one that had it). With batch_ids each batch is validated (``validate_batch``).
    Returns (epochs, info, ids without epoch rows) (the last only with batch_ids)."""
    if not batches:
        raise SystemExit("no fetched batches found")
    frames, no_rows = [], []
    for k in batches:
        df = pd.read_parquet(batch_path(fetch_dir, k))
        if len(df):
            testlock.require_open_ids(df["source_id"].to_numpy(np.int64))
        if batch_ids is not None:
            no_rows += validate_batch(fetch_dir, k, batch_ids[k], df)
        if require_g_valid and len(df) and VALID_COL not in df.columns:
            cols_note = ""
            meta_p = os.path.join(fetch_dir, "votable_meta.json")
            if os.path.exists(meta_p):
                with open(meta_p) as f:
                    cols_note = f"; columns received: {json.load(f).get('columns_received')}"
            raise SystemExit(f"require_g_valid is true but batch {k} has no g_valid column "
                             f"(no g_flux in the DataLink response){cols_note}")
        if VALID_COL in df.columns and df[VALID_COL].isna().any():
            raise SystemExit(f"batch {k}: g_valid missing for {int(df[VALID_COL].isna().sum())} rows "
                             f"(a DataLink response without g_flux was combined with one that had "
                             f"it); G validity unknown; re-fetch the batch")
        frames.append(df)
    if len({VALID_COL in f.columns for f in frames if len(f)}) > 1:
        raise SystemExit("some batches have a g_valid column and some do not; abort")
    dup = duplicate_ids(no_rows)
    if dup:
        raise SystemExit(f"ids without epoch rows listed by more than one batch: {dup[:3]}; abort")
    ep = pd.concat(frames, ignore_index=True)
    if len(ep) and ep["source_id"].isna().any():
        raise SystemExit("epoch rows without a source_id; abort")
    if duplicate_transits(ep):
        raise SystemExit(f"{duplicate_transits(ep)} duplicate (source_id, transit_id) rows across "
                         f"batches; abort")
    info = dict(n_batch_files=len(batches), rows_total=int(len(ep)))
    ep = ep[np.isfinite(ep["g_obs_time"].to_numpy(dtype=float, na_value=np.nan))]
    info["rows_finite_time"] = int(len(ep))
    if require_g_valid:
        ep = ep[ep[VALID_COL].to_numpy(dtype=bool)] if len(ep) else ep
    info["g_valid_required"] = bool(require_g_valid)
    info["rows_g_valid"] = int(len(ep))
    return ep, info, no_rows


def no_rows_table(src: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Requested ids and ids without epoch rows per stratum (src has column no_epoch_rows)."""
    g = src.groupby(by, observed=True)["no_epoch_rows"]
    t = pd.DataFrame({"n_requested": g.size(), "n_no_epoch_rows": g.sum().astype(int)})
    t["frac_no_epoch_rows"] = t["n_no_epoch_rows"] / t["n_requested"]
    return t.reset_index()


def check_mag_bins(src: pd.DataFrame, edges) -> None:
    """The stored magnitude bins must equal the bins recomputed from G with the
    selection's edges (right-closed); G must be finite and within the last edge."""
    g = src["G"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(g).all():
        raise SystemExit(f"{int((~np.isfinite(g)).sum())} sources without a finite G; abort")
    if src["mag_bin"].isna().any():
        raise SystemExit("sources without a stored magnitude bin; abort")
    stored = src["mag_bin"].to_numpy(dtype=float)
    recomputed = mag_bin(g, edges)
    bad = stored != recomputed
    if bad.any():
        ex = src.loc[bad, ["source_id", "G", "mag_bin"]].head(3).to_dict(orient="records")
        raise SystemExit(f"{int(bad.sum())} sources: stored mag_bin differs from the bin recomputed "
                         f"from G with edges {list(edges)} (e.g. {ex}); abort")


def event_value(wt: pd.DataFrame, ev, stat: str) -> tuple[float, float]:
    """(value, weight_coverage) of one event and statistic in a weighted table; NaN if absent."""
    if not len(wt):
        return float("nan"), float("nan")
    row = wt[(wt.duration == ev[0]) & (wt["shape"] == ev[1]) & (wt.k == ev[2]) & (wt.stat == stat)]
    if not len(row):
        return float("nan"), float("nan")
    return float(row["value"].iloc[0]), float(row["weight_coverage"].iloc[0])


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
    if src["source_id"].isna().any():
        raise SystemExit("source list has rows without a source_id; abort")
    if is_held_out(src["source_id"].to_numpy(np.int64)).any():
        raise SystemExit("held-out sources in the source list; abort")
    check_mag_bins(src, cfg["select"]["mag_bin_edges"])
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

    # ids without any epoch rows after the per-id retry: not recoverable in the population
    # value (verdict); excluded only from the conditional value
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
    src_rows = src[~src["no_epoch_rows"]]
    if len(ep) and not ep["source_id"].isin(src_rows["source_id"]).all():
        raise SystemExit("epoch rows for ids that are not listed or recorded without rows; abort")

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

    # nothing missing may reach the scoring (run_recovery checks again)
    f1.assert_no_missing(ep, ["source_id", "g_obs_time"]
                         + ([VALID_COL] if VALID_COL in ep.columns else []), "epochs to score")
    if rc["require_g_valid"] and len(ep) and not ep[VALID_COL].to_numpy(dtype=bool).all():
        raise AssertionError("transits without valid G reached the scoring")
    res = f1.run_recovery(ep, src_rows, start_jd=start_jd, end_jd=end_jd, time_offset_jd=off,
                          durations=rc["durations_days"], shapes=rc["shapes"],
                          n_starts=rc["n_starts"], seed=rc["seed"], depth=rc["depth_mag"],
                          faint_limit=rc["faint_limit_g"], visit_gap=rc["visit_gap_days"],
                          ks=tuple(rc["k_visits"]),
                          missing_as_zero=rc["sources_without_usable_transits_count_as_zero"])
    zero = f1.unrecoverable_rows(src.loc[src["no_epoch_rows"], "source_id"], rc["durations_days"],
                                 rc["shapes"], tuple(rc["k_visits"]))
    res = pd.concat([r for r in (res, zero) if len(r)], ignore_index=True) if len(res) or len(zero) \
        else zero
    strata_cols = ["source_id", "pos_id", "beta_band", "lon_bin", "hemisphere", "mag_bin", "G",
                   "density_deg2", "density_class", "no_epoch_rows"]
    res = res.merge(src[strata_cols], on="source_id", how="left", validate="many_to_one")
    if res.duplicated(subset=["source_id", "duration", "shape", "k"]).any():
        raise AssertionError("more than one result row per source and event")
    f1.assert_no_missing(res, [*f1.STAT_COLS, "pos_id", "beta_band", "mag_bin"], "results")
    res_cond = res[~res["no_epoch_rows"]]          # conditional: ids with epoch rows only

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
    info["n_sources_with_epoch_rows"] = int(len(src_rows))
    info["n_sources_with_usable_epochs"] = int(ep["source_id"].nunique())
    info["n_sources_in_results"] = int(res["source_id"].nunique())
    info["no_epoch_rows_band_x_mag"] = nr_tabs["band_x_mag"].to_dict(orient="records")

    # per-stratum tables: population (ids without epoch rows count as not recoverable);
    # band x mag also conditional (ids with epoch rows only)
    for name, by in [("overall", []), ("mag_bin", ["mag_bin"]),
                     ("band_x_mag", ["beta_band", "mag_bin"]), ("lon_bin", ["lon_bin", "mag_bin"]),
                     ("hemisphere", ["hemisphere", "mag_bin"]),
                     ("density_x_mag", ["density_class", "mag_bin"])]:
        f1.stratum_table(res, by).to_csv(os.path.join(a.outdir, f"strata_{name}.csv"), index=False)
    f1.stratum_table(res_cond, ["beta_band", "mag_bin"]).to_csv(
        os.path.join(a.outdir, "strata_band_x_mag_conditional.csv"), index=False)

    wt = pd.concat([f1.weighted(res, weights, target, s, allow_mismatch=mismatch)
                    for s in f1.STAT_COLS], ignore_index=True)
    wt["basis"] = "population (ids without epoch rows not recoverable)"
    wt["weights"] = wlabel
    wt["labels"] = "; ".join(labels)
    wt.to_csv(os.path.join(a.outdir, "weighted_target.csv"), index=False)
    # conditional: strata left without data (all ids without rows) are dropped and the
    # weight they carry is shown as weight_coverage < 1
    wc = pd.concat([f1.weighted(res_cond, weights, target, s, allow_mismatch=True)
                    for s in f1.STAT_COLS], ignore_index=True) if len(res_cond) else pd.DataFrame()
    wc["basis"] = "conditional (ids with epoch rows only)"
    wc["weights"] = wlabel
    wc["labels"] = "; ".join(labels)
    wc.to_csv(os.path.join(a.outdir, "weighted_target_conditional.csv"), index=False)

    vd = rc["verdict"]
    ev = (float(vd["duration_days"]), vd["shape"], int(vd["k"]))
    value, _ = event_value(wt, ev, vd["stat"])
    cond_value, cond_cov = event_value(wc, ev, vd["stat"])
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
            f"ids without epoch rows {n_empty}/{n_req} ({frac_empty:.1%}, counted as not "
            f"recoverable); conditional on ids with epoch rows {cond_value:.3f} (weight coverage "
            f"{cond_cov:.1%}); weights: {wlabel}")
    if passing:
        line += f"; passing strata (band|mag): {', '.join(passing)}"
    with open(os.path.join(a.outdir, "verdict.txt"), "w") as f:
        f.write(line + "\n")
    info.update(verdict=v, verdict_value=value, verdict_value_basis="population: ids without "
                "epoch rows count as not recoverable", conditional_value=cond_value,
                conditional_weight_coverage=cond_cov, bootstrap_90=[float(lo), float(hi)],
                bootstrap_n=int(invalid.size), bootstrap_invalid_fraction=frac_invalid,
                provisional=provisional, labels=labels, weighted_strata_without_data=no_data,
                sampled_strata_without_weight=no_weight, weights_label=wlabel, config=cfg)
    with open(os.path.join(a.outdir, "run_meta.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"sources listed {n_req}, without epoch rows after retry {n_empty} ({frac_empty:.1%}; "
          f"limit {max_empty:.1%}; counted as not recoverable, excluded only from the conditional "
          f"value), scored {info['n_sources_scored']}, "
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
