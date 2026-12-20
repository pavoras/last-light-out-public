"""F1 (PLAN.md v0.2; ledger T001): recoverability of long dips from the Gaia sampling.

Definitions (PLAN.md, with the choices the plan leaves open stated here):
  - transit: one field-of-view row (with a usable G time; by default g_valid must be True);
  - visit: transits grouped with gaps < 2 days (gap exactly 2 d starts a new visit);
  - event: duration D in {30, 100, 300, 600} d, start s uniform over
    [mission_start - D, mission_end] (events partly outside the mission are included);
  - box: in dip for s <= t < s + D, depth = peak depth;
  - triangular: depth(t) = peak * (1 - |t - c| / (D/2)), c = s + D/2; in dip only where
    depth > peak/2, i.e. s + D/4 < t < s + 3D/4 (boundary measure zero);
  - in-dip visit: a visit with >= 1 in-dip transit that is not lost;
  - visit before / after: a visit all of whose transits are at t < s / t >= s + D (full
    event extent, both shapes); a visit straddling an edge is not outside;
    "outside" = before or after; "both" = before and after;
  - transits outside the mission window [mission_start, mission_end] are dropped before
    visits are formed;
  - faint loss: an in-dip transit is lost if G + depth(t) > faint_limit (20.7), using the
    source's own G (its magnitude bin is the reporting stratum).
"""
from __future__ import annotations

import datetime as _dt
import re

import numpy as np

# The simulation core is numpy only; pandas is imported inside the aggregation functions.

GAIA_TIME_OFFSET_JD = 2455197.5     # Gaia DR1-DR3 epoch time: JD(TCB) - 2455197.5
TIME_SYSTEMS = {                    # name -> JD offset added to the stored time
    "gaia_jd_minus_2455197.5": GAIA_TIME_OFFSET_JD,
    "mjd": 2400000.5,
    "jd": 0.0,
}
SHAPES = ("box", "triangular")
VALID = "g_valid"                   # per-transit G validity column (epoch.VALID_COL)


# ------------------------------------------------------------------ time units
def iso_to_jd(date: str) -> float:
    """JD at 00:00 of an ISO date (YYYY-MM-DD). The UTC/TCB difference (~1 min) and the
    barycentric correction (<9 min) are negligible at the 2-day visit scale."""
    d = _dt.datetime.fromisoformat(date)
    if d.tzinfo is not None:
        d = d.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    return 2451545.0 + (d - _dt.datetime(2000, 1, 1, 12, 0, 0)).total_seconds() / 86400.0


def detect_time_system(times, start_jd: float, end_jd: float, margin_days: float = 30.0,
                       min_fraction: float = 0.99) -> tuple[str, dict]:
    """Pick the JD offset under which >= min_fraction of finite times fall inside the
    mission window +- margin. Raises if none or more than one convention fits."""
    t = np.asarray(times, dtype=float)
    t = t[np.isfinite(t)]
    if t.size == 0:
        raise ValueError("no finite times")
    fr = {}
    for name, off in TIME_SYSTEMS.items():
        jd = t + off
        fr[name] = float(np.mean((jd >= start_jd - margin_days) & (jd <= end_jd + margin_days)))
    fits = [n for n, f in fr.items() if f >= min_fraction]
    if len(fits) != 1:
        raise ValueError(f"time unit not identified: fraction inside window per convention {fr}")
    return fits[0], fr


# ---------------------------------------------------------------------- visits
def group_visits(times_sorted, gap: float = 2.0) -> np.ndarray:
    """Visit index per transit for ascending times: a new visit starts where the gap
    to the previous transit is >= gap."""
    t = np.asarray(times_sorted, dtype=float)
    if t.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.any(np.diff(t) < 0):
        raise ValueError("times must be sorted")
    return np.concatenate([[0], np.cumsum(np.diff(t) >= gap)]).astype(np.int64)


# ---------------------------------------------------------------------- events
def depth_profile(t, starts, duration: float, shape: str, peak: float) -> np.ndarray:
    """Depth (mag) at times t for each start; shape (n_starts, n_t)."""
    S = np.asarray(starts, dtype=float)[:, None]
    T = np.asarray(t, dtype=float)[None, :]
    if shape == "box":
        return np.where((T >= S) & (T < S + duration), peak, 0.0)
    if shape == "triangular":
        c = S + duration / 2
        return np.clip(peak * (1 - np.abs(T - c) / (duration / 2)), 0.0, None)
    raise ValueError(shape)


def in_dip_mask(t, starts, duration: float, shape: str) -> np.ndarray:
    S = np.asarray(starts, dtype=float)[:, None]
    T = np.asarray(t, dtype=float)[None, :]
    if shape == "box":
        return (T >= S) & (T < S + duration)
    if shape == "triangular":
        return (T > S + duration / 4) & (T < S + 3 * duration / 4)
    raise ValueError(shape)


def simulate(t_sorted, visit_ids, starts, duration: float, shape: str, *, G: float = 0.0,
             depth: float = 0.5, faint_limit: float = 20.7):
    """For each start: (number of in-dip visits, visit before, visit after)."""
    starts = np.asarray(starts, dtype=float)
    t = np.asarray(t_sorted, dtype=float)
    n = starts.size
    if t.size == 0:
        z = np.zeros(n, dtype=bool)
        return np.zeros(n, dtype=np.int64), z, z.copy()
    M = in_dip_mask(t, starts, duration, shape)
    if np.isfinite(G) and G + depth > faint_limit:          # some in-dip transits may be lost
        d = depth_profile(t, starts, duration, shape, depth)
        M &= (G + d) <= faint_limit
    elif not np.isfinite(G):
        raise ValueError("source G must be finite")
    vstart = np.flatnonzero(np.r_[True, np.diff(visit_ids) != 0])
    n_in = np.logical_or.reduceat(M, vstart, axis=1).sum(axis=1)
    # a visit is outside only if all its transits are outside the event extent [s, s+D):
    # some visit lies wholly before s  <=> the first visit ends before s;
    # some visit lies wholly after     <=> the last visit starts at or after s + D
    vend = np.r_[vstart[1:] - 1, t.size - 1]
    before = t[vend[0]] < starts
    after = t[vstart[-1]] >= starts + duration
    return n_in.astype(np.int64), before, after


def in_window_mask(times, time_offset_jd: float, start_jd: float, end_jd: float) -> np.ndarray:
    """True where a finite time, converted to JD, lies inside [start_jd, end_jd]."""
    jd = np.asarray(times, dtype=float) + time_offset_jd
    return np.isfinite(jd) & (jd >= start_jd) & (jd <= end_jd)


def draw_starts(rng, n: int, duration: float, start: float, end: float) -> np.ndarray:
    return rng.uniform(start - duration, end, size=n)


def source_rng(seed: int, source_id: int, event_index: int):
    sid = int(source_id)
    return np.random.default_rng([int(seed), sid & 0xFFFFFFFF, sid >> 32, int(event_index)])


def events(durations, shapes):
    return [(float(d), s) for d in durations for s in shapes]


def source_fractions(t_sorted, visit_ids, G, starts_by_event, evs, ks=(1, 2, 3), **kw) -> list[dict]:
    rows = []
    for (D, shape), starts in zip(evs, starts_by_event):
        n_in, bef, aft = simulate(t_sorted, visit_ids, starts, D, shape, G=G, **kw)
        out, both = bef | aft, bef & aft
        for k in ks:
            ge = n_in >= k
            rows.append(dict(duration=D, shape=shape, k=k, frac=float(ge.mean()),
                             frac_out=float((ge & out).mean()), frac_both=float((ge & both).mean())))
    return rows


def run_recovery(epochs: pd.DataFrame, sources: pd.DataFrame, *, start_jd: float, end_jd: float,
                 time_offset_jd: float, durations, shapes, n_starts: int, seed: int,
                 depth: float, faint_limit: float, visit_gap: float, ks=(1, 2, 3),
                 missing_as_zero: bool = True) -> "pd.DataFrame":
    """Per source x event x k fractions. ``epochs`` columns: source_id, g_obs_time
    (already filtered to usable transits; a missing or non-finite value raises).
    ``sources`` (unique ids, finite G) should hold only sources with epoch rows (ids
    without any rows get ``unrecoverable_rows``); a listed source without usable
    transits scores zero if missing_as_zero, else is skipped.
    Times are converted to JD with time_offset_jd;
    times outside [start_jd, end_jd] are dropped before visits are formed (callers that
    report the count use ``in_window_mask`` first)."""
    import pandas as pd
    # no missing value may reach the scoring: times, validity, ids and G are checked here
    assert_no_missing(epochs, ["source_id", "g_obs_time", *([VALID] if VALID in epochs.columns else [])],
                      "epochs passed to run_recovery")
    assert_no_missing(sources, ["source_id", "G"], "sources passed to run_recovery")
    if len(sources) and sources["source_id"].duplicated().any():
        raise ValueError("duplicate source ids passed to run_recovery")
    evs = events(durations, shapes)
    grouped = {sid: g["g_obs_time"].to_numpy(float) for sid, g in epochs.groupby("source_id")}
    rows = []
    for s in sources.itertuples():
        sid = int(s.source_id)
        t = grouped.get(sid)
        if t is None and not missing_as_zero:
            continue
        if t is not None:
            t = t + time_offset_jd
            t = np.sort(t[(t >= start_jd) & (t <= end_jd)])
        else:
            t = np.zeros(0)
        vid = group_visits(t, visit_gap)
        starts = [draw_starts(source_rng(seed, sid, i), n_starts, D, start_jd, end_jd)
                  for i, (D, _) in enumerate(evs)]
        for r in source_fractions(t, vid, float(s.G), starts, evs, ks, depth=depth,
                                  faint_limit=faint_limit):
            r.update(source_id=sid, n_transits=int(t.size),
                     n_visits=int(vid.max() + 1) if vid.size else 0, has_epochs=sid in grouped)
            rows.append(r)
    out = pd.DataFrame(rows)
    assert_no_missing(out, STAT_COLS if len(out) else [], "recovery results")
    return out


def unrecoverable_rows(source_ids, durations, shapes, ks=(1, 2, 3)) -> "pd.DataFrame":
    """Result rows (same columns as ``run_recovery``) for ids that Gaia cannot search
    because they have no epoch rows at all: every fraction is zero."""
    import pandas as pd
    rows = [dict(duration=D, shape=sh, k=k, frac=0.0, frac_out=0.0, frac_both=0.0,
                 source_id=int(sid), n_transits=0, n_visits=0, has_epochs=False)
            for sid in source_ids for D, sh in events(durations, shapes) for k in ks]
    return pd.DataFrame(rows, columns=["duration", "shape", "k", *STAT_COLS, "source_id",
                                       "n_transits", "n_visits", "has_epochs"])


def assert_no_missing(df, cols, what: str) -> None:
    """Raise AssertionError if any of ``cols`` is absent or holds a missing or non-finite
    value (an explicit raise, not ``assert``, so it holds under python -O)."""
    for c in cols:
        if c not in df.columns:
            raise AssertionError(f"{what}: column {c!r} missing")
        v = df[c]
        if v.isna().any():
            raise AssertionError(f"{what}: {int(v.isna().sum())} missing values in {c!r}")
        if v.dtype.kind == "f" and not np.isfinite(v.to_numpy(float)).all():
            raise AssertionError(f"{what}: non-finite values in {c!r}")


# ----------------------------------------------------------------- aggregation
STAT_COLS = ["frac", "frac_out", "frac_both"]


def density_class(density_deg2, edges) -> np.ndarray:
    return np.digitize(np.asarray(density_deg2, dtype=float), np.asarray(edges, dtype=float))


def stratum_table(res, by: list[str]):
    g = res.groupby(["duration", "shape", "k", *by], observed=True)
    t = g[STAT_COLS].mean()
    t["n_sources"] = g["source_id"].nunique()
    return t.reset_index()


# Weighting strata (D004): |ecliptic latitude| band x magnitude bin. Density is a
# reporting dimension only and never part of a weight key.
_KEY = re.compile(r"^b(\d+)\|m(\d+)$")


def stratum_key(band, mag) -> str:
    return f"b{int(band)}|m{int(mag)}"


def parse_weights(weights: dict, target_bins) -> dict:
    """Validate a weights mapping {"b<band>|m<mag>": weight} and return the entries in the
    target magnitude bins. Any other key form (e.g. with a density part) is an error."""
    tb = {int(b) for b in target_bins}
    out = {}
    for s, v in weights.items():
        m = _KEY.match(str(s))
        if not m:
            raise ValueError(f"weight key {s!r} is not of the form b<band>|m<mag> (strata are "
                             f"|ecliptic latitude| band x magnitude bin; density is not a weight, D004)")
        v = float(v)
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"weight for {s!r} must be finite and >= 0")
        if int(m.group(2)) in tb:
            out[s] = v
    return out


def sampled_strata(res, target_bins) -> set:
    """Strata (target magnitude bins) with at least one scored source in ``res``. Callers
    remove sources without any epoch rows beforehand (they are reported separately);
    a scored source without usable transits is data (recoverability zero)."""
    r = res[res["mag_bin"].isin(list(target_bins))]
    return {stratum_key(b, m) for b, m in zip(r.beta_band, r.mag_bin)}


def strata_mismatch(res, weights: dict, target_bins) -> tuple[list, list]:
    """Both directions: (weighted strata without data, sampled strata without a positive
    weight). A verdict needs both lists empty."""
    have = sampled_strata(res, target_bins)
    tw = parse_weights(weights, target_bins)
    no_data = sorted(s for s, v in tw.items() if v > 0 and s not in have)
    no_weight = sorted(s for s in have if tw.get(s, 0.0) <= 0)
    return no_data, no_weight


def mismatch_message(no_data, no_weight) -> str:
    parts = []
    if no_data:
        parts.append(f"{len(no_data)} weighted strata have no data: {', '.join(no_data)}")
    if no_weight:
        parts.append(f"{len(no_weight)} sampled strata have no weight: {', '.join(no_weight)}")
    return "; ".join(parts)


def _strata_weights(res, weights, target_bins, allow_mismatch: bool) -> dict:
    """{stratum: weight} used for the weighted mean: every sampled stratum (equal weights)
    or every weighted stratum (weights given; must match the sampled strata exactly
    unless allow_mismatch, in which case the intersection is used)."""
    have = sampled_strata(res, target_bins)
    if weights is None:
        return {s: 1.0 for s in sorted(have)}
    no_data, no_weight = strata_mismatch(res, weights, target_bins)
    if (no_data or no_weight) and not allow_mismatch:
        raise ValueError(mismatch_message(no_data, no_weight))
    tw = parse_weights(weights, target_bins)
    return {s: v for s, v in sorted(tw.items()) if v > 0 and s in have}


def weighted(res, weights: dict | None, target_bins, stat: str = "frac_out",
             allow_mismatch: bool = False):
    """Population-weighted mean over strata (beta_band x mag_bin) in the target magnitude
    bins; a stratum's value is the mean over its sources. weights None -> equal weight
    for every sampled stratum. With weights, a weighted stratum without data or a sampled
    stratum without weight raises ValueError; allow_mismatch=True (PROVISIONAL, no
    verdict) uses the strata that have both, and 'weight_coverage' gives the share of the
    target weight they carry."""
    import pandas as pd
    sw = _strata_weights(res, weights, target_bins, allow_mismatch)
    total = sum(parse_weights(weights, target_bins).values()) if weights is not None else None
    r = res[res["mag_bin"].isin(list(target_bins))].copy()
    assert_no_missing(r, [stat, "beta_band", "mag_bin"], "weighted")
    r["stratum"] = [stratum_key(b, m) for b, m in zip(r.beta_band, r.mag_bin)]
    st = r.groupby(["duration", "shape", "k", "stratum"])[stat].mean().reset_index()
    out = []
    for (D, sh, k), g in st.groupby(["duration", "shape", "k"]):
        w = np.array([sw.get(s, 0.0) for s in g["stratum"]], dtype=float)
        if weights is None:
            cov = 1.0
        else:
            cov = float(w.sum() / total) if total > 0 else 0.0
        val = float(np.sum(w * g[stat].to_numpy()) / w.sum()) if w.sum() > 0 else np.nan
        out.append(dict(duration=D, shape=sh, k=k, stat=stat, value=val, n_strata=int((w > 0).sum()),
                        weight_coverage=cov))
    return pd.DataFrame(out)


def verdict(value: float, pass_at: float = 0.30, stop_below: float = 0.10) -> str:
    if not np.isfinite(value):
        return "undetermined"
    if value >= pass_at:
        return "pass"
    if value < stop_below:
        return "stop"
    return "restrict"


def bootstrap_weighted(res, weights, target_bins, event, n_boot: int, seed: int,
                       stat: str = "frac_out", allow_mismatch: bool = False):
    """Weighted metric for one event (duration, shape, k) under a stratified position
    bootstrap: within each |beta| band, as many positions as the band has are drawn with
    replacement, so every band keeps its share (positions are the cluster unit; a drawn
    position brings all its sources).

    The strata of the point estimate (see ``weighted``) are fixed. A replicate in which
    one of them has no source is invalid (value NaN): it cannot be weighted without
    imputation. Returns (values, invalid) with ``invalid`` a boolean array; report
    ``invalid.mean()`` alongside any interval taken from the valid replicates.
    With every position drawn once the value equals ``weighted``."""
    D, sh, k = event
    r = res[(res.duration == D) & (res["shape"] == sh) & (res.k == k)]
    assert_no_missing(r, [stat, "pos_id", "beta_band", "mag_bin"], "bootstrap_weighted")
    sw = _strata_weights(r, weights, target_bins, allow_mismatch)
    strata = list(sw)
    w = np.array([sw[s] for s in strata], dtype=float)
    pos = np.unique(r["pos_id"].to_numpy())
    band_of = r.groupby("pos_id")["beta_band"].nunique()
    if (band_of > 1).any():
        raise ValueError("a position lies in more than one beta band")
    pband = r.groupby("pos_id")["beta_band"].first().reindex(pos).to_numpy()
    pidx = {p: i for i, p in enumerate(pos)}
    sidx = {s: j for j, s in enumerate(strata)}
    S = np.zeros((len(pos), len(strata)))           # per position x stratum: sum of stat
    N = np.zeros((len(pos), len(strata)))           # and number of sources
    rt = r[r["mag_bin"].isin(list(target_bins))]
    for p, b, m, v in zip(rt["pos_id"], rt["beta_band"], rt["mag_bin"], rt[stat].to_numpy(float)):
        j = sidx.get(stratum_key(b, m))
        if j is not None:
            S[pidx[p], j] += v
            N[pidx[p], j] += 1
    bands = [np.flatnonzero(pband == b) for b in np.unique(pband)]
    rng = np.random.default_rng(seed)
    vals = np.full(n_boot, np.nan)
    invalid = np.zeros(n_boot, dtype=bool)
    if not strata:
        invalid[:] = True
        return vals, invalid
    for i in range(n_boot):
        c = np.zeros(len(pos))
        for members in bands:                       # stratified: n_b draws within band b
            c += np.bincount(members[rng.integers(0, len(members), size=len(members))],
                             minlength=len(pos))
        n = c @ N
        if (n == 0).any():
            invalid[i] = True
            continue
        vals[i] = float(np.sum(w * (c @ S) / n) / w.sum())
    return vals, invalid
