"""Synthetic epoch-photometry shards with the archive schema (tests and benchmarks).

Sampling imitates the scanning law coarsely: the sources of a level-8 cell share the
cell's scan epochs; epochs come in visits (two fields of view 106.5 min apart, repeated
after the 6 h spin, 1-4 transits) separated by irregular gaps of days to weeks, with
occasional dense stretches; each source is seen in a random subset of the epochs.
Only open (not held-out) cells are used. Nothing here touches real data.
"""
from __future__ import annotations

import numpy as np

from .holdout import cell_is_held_out

ZP = (25.6874, 25.3385, 24.7479)


def open_cells(n: int, start: int = 10_000, step: int = 7) -> np.ndarray:
    out, c = [], start
    while len(out) < n:
        if not cell_is_held_out(c):
            out.append(c)
        c += step
    return np.asarray(out, dtype=np.int64)


def cell_epochs(rng, t_start=1666.0, t_end=3672.0):
    """(transit times, visit index) of one cell (days)."""
    t, out, vid, k = t_start + rng.uniform(0, 30), [], [], 0
    while t < t_end:
        n_fov = rng.choice([1, 2, 2, 3, 4], p=[0.2, 0.3, 0.2, 0.2, 0.1])
        offs = np.array([0.0, 0.0740, 0.25, 0.3240])[:n_fov]
        out.extend(t + offs + rng.normal(0, 0.002, n_fov))
        vid.extend([k] * n_fov)
        k += 1
        if rng.random() < 0.08:            # dense stretch (near the ecliptic poles)
            t += rng.uniform(0.3, 1.6)
        else:
            t += rng.exponential(28.0) + 2.0
    o = np.argsort(out, kind="stable")
    return np.asarray(out)[o], np.asarray(vid)[o]


def make_rows(n_sources=2000, rows_per_source=18.0, seed=1, n_cells=None, noise_bad=0.002,
              visit_floor_mag=0.0, step=None, bad_flag_bit=None):
    """Dict of numpy columns (row order: by source_id, then time).

    Test options: ``visit_floor_mag`` adds a G offset N(0, visit_floor_mag) common to all
    transits of a visit (an additive floor between visits); ``step = (t0, t1, dmag, gmin,
    gmax)`` makes G fainter by dmag for t0 <= t < t1 in sources with gmin <= G < gmax (a
    calibration step); ``bad_flag_bit`` sets this transit_acq_flags bit on the bad transits
    (an artefact flag that marks isolated outliers)."""
    rng = np.random.default_rng(seed)
    if n_cells is None:
        n_cells = max(1, n_sources // 700)
    cells = open_cells(n_cells)
    src_cell = np.sort(rng.integers(0, n_cells, n_sources))
    sub = rng.integers(0, 16, n_sources)
    low = rng.integers(0, 2**39, n_sources)
    sid = (cells[src_cell] << 43) | (sub << 39) | low
    order = np.argsort(sid)
    sid, src_cell = sid[order], src_cell[order]
    sid = np.unique(sid)
    n_sources = sid.size
    src_cell = np.searchsorted(cells << 43, sid, side="right") - 1
    eps = [cell_epochs(rng) for _ in range(n_cells)]
    g = 21.3 - rng.power(2.2, n_sources) * 9.0
    col = rng.normal(1.0, 0.4, n_sources)
    sid_l, t_l, tid_l, src_l, vis_l = [], [], [], [], []
    for s in range(n_sources):
        e, vid = eps[src_cell[s]]
        q = min(1.0, rows_per_source / (0.9 * e.size) * rng.lognormal(0.0, 0.5))
        seen = rng.random(vid[-1] + 1) < q
        keep = seen[vid] & (rng.random(e.size) < 0.9)
        k = e[keep]
        vis_l.append(vid[keep] + src_cell[s] * 1_000_000)
        sid_l.append(np.full(k.size, sid[s]))
        t_l.append(k)
        tid_l.append(np.round(k * 1e6).astype(np.int64) * 4096 + rng.integers(0, 4096, k.size))
        src_l.append(np.full(k.size, s))
    sidr = np.concatenate(sid_l)
    t = np.concatenate(t_l)
    tid = np.concatenate(tid_l)
    src = np.concatenate(src_l)
    vis = np.concatenate(vis_l)
    R = t.size
    mags = np.stack([g[src], g[src] + 0.5 * col[src] - 0.2, g[src] - 0.5 * col[src] - 0.1])
    out = {"source_id": sidr, "transit_id": tid}
    for b, name in enumerate(("g", "bp", "rp")):
        flux = 10 ** (-0.4 * (mags[b] - ZP[b]))
        bg = (40.0, 150.0, 150.0)[b]
        err = np.sqrt(flux / (8.0 if b == 0 else 2.0) + bg) * (1 + 0.1 * rng.random(R))
        obs = flux + rng.normal(0, 1, R) * err
        if b == 0 and visit_floor_mag > 0:
            uv, inv = np.unique(vis, return_inverse=True)
            obs *= 10 ** (-0.4 * rng.normal(0, visit_floor_mag, uv.size)[inv])
        if b == 0 and step is not None:
            t0, t1, dm, gmin, gmax = step
            sel = (t >= t0) & (t < t1) & (g[src] >= gmin) & (g[src] < gmax)
            obs[sel] *= 10 ** (-0.4 * dm)
        bad = rng.random(R) < noise_bad
        if b == 0:
            bad_g = bad
        obs[bad] += rng.normal(0, 30, bad.sum()) * err[bad]
        tb = t + (0.0 if b == 0 else 0.00002)
        miss = rng.random(R) < (0.01 if b == 0 else 0.05)
        obs = obs.astype(np.float32)
        err = err.astype(np.float32)
        obs[miss] = np.nan
        err[miss] = np.nan
        tb = tb.copy()
        tb[miss] = np.nan
        out[f"{name}_obs_time"] = tb
        out[f"{name}_flux"] = obs
        out[f"{name}_flux_error"] = err
    out["g_obs_time"][rng.random(R) < 0.001] = np.nan
    out["transit_acq_flags"] = np.where(rng.random(R) < 0.05, 1 << rng.integers(0, 8, R), 0).astype(np.int32)
    if bad_flag_bit is not None:
        out["transit_acq_flags"][bad_g] |= np.int32(1 << bad_flag_bit)
    out["transit_proc_flags"] = np.where(rng.random(R) < 0.05, 1 << rng.integers(0, 12, R), 0).astype(np.int32)
    out["_ccd_len"] = np.full(R, 9, dtype=np.int64)
    out["_ccd_val"] = np.where(rng.random(9 * R) < 0.01, 1 << rng.integers(0, 16, 9 * R), 0).astype(np.int32)
    out["_xp_len"] = np.full(R, 2, dtype=np.int64)
    out["_xp_val"] = np.where(rng.random(2 * R) < 0.01, 1 << rng.integers(0, 16, 2 * R), 0).astype(np.int32)
    return out


def to_table(d: dict):
    """pyarrow table with the archive epoch-file schema."""
    import pyarrow as pa
    cols = {"solution_id": pa.array(np.zeros(d["source_id"].size, np.int64))}
    for k in ("source_id", "transit_id"):
        cols[k] = pa.array(d[k])
    cols["g_n_obs"] = pa.array(np.full(d["source_id"].size, 9, np.int32))
    for b in ("g", "bp", "rp"):
        cols[f"{b}_obs_time"] = pa.array(d[f"{b}_obs_time"], from_pandas=True)
        cols[f"{b}_flux"] = pa.array(d[f"{b}_flux"], from_pandas=True)
        cols[f"{b}_flux_error"] = pa.array(d[f"{b}_flux_error"], from_pandas=True)
        with np.errstate(all="ignore"):
            cols[f"{b}_flux_over_error"] = pa.array((d[f"{b}_flux"] / d[f"{b}_flux_error"]).astype(np.float32),
                                                    from_pandas=True)
            cols[f"{b}_mag"] = pa.array((-2.5 * np.log10(d[f"{b}_flux"]) + 25).astype(np.float32),
                                        from_pandas=True)
    cols["transit_acq_flags"] = pa.array(d["transit_acq_flags"])
    cols["transit_proc_flags"] = pa.array(d["transit_proc_flags"])
    for name, key in (("phot_ccd_proc_flags", "_ccd"), ("xp_ccd_info_flags", "_xp")):
        off = np.zeros(d[key + "_len"].size + 1, np.int32)
        np.cumsum(d[key + "_len"], out=off[1:])
        cols[name] = pa.ListArray.from_arrays(pa.array(off), pa.array(d[key + "_val"]))
    return pa.table(cols)


def make_table(**kw):
    return to_table(make_rows(**kw))
