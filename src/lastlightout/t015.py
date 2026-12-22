"""T015: the run statistic on decoded V shards (counts per group; one row per selected star).

Taken over from T013 without change (``t013.Shard`` with its config): usable visits are those
with a G value (the flag mask was applied when the visits were formed), the source's median G,
the predicted width of a visit (T008: s and r per range of G, no group factor) and the
shared-epoch test with its reference stars.

The width of T008 is one of fluxes relative to the median. The run statistic needs an error in
magnitudes, p; it is defined by (G - median) / p = deviation in widths of T013, so that both
give a visit the same significance against the median.

Usable visits of a star at equal times are merged: mean weighted with 1 / p^2, error
(sum of 1 / p^2)^(-1/2).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import epochindex, runstat as RS, t012 as T, t013 as U
from .detect_kernels import _cn_of, _median_inplace

SIDES = ("fainter", "brighter")
FLOORS = ("any_depth", "faint_mag")     # without and with the least depth of the run statistic
DENSITIES = ("D1", "D2", "D3")
STATUS = {0: "fewer_than_5_visits", RS.TOO_FEW: "too_few_visits", RS.BAD_NOISE: "no_error",
          RS.NO_RUN: "no_run", RS.RUN: "run", RS.UNSORTED: "unsorted", RS.EQUAL_TIMES: "equal_times"}
SCORED = (RS.NO_RUN, RS.RUN)
SHARED_F, SHARED_I = ("L_unshared", "duration"), ("n_shared", "n_untestable", "n_tested", "refs_min")
_NB = dict(cache=True, error_model="numpy")


# ------------------------------------------------------------------ kernels
@njit(**_NB)
def visit_errors(off, dm, eg, ntr, med, table, edges):
    """Predicted error in magnitudes per visit; NaN without a deviation or a noise model."""
    p = np.full(dm.size, np.nan)
    for s in range(off.size - 1):
        k = np.searchsorted(edges, med[s], side="right") - 1
        if not np.isfinite(med[s]) or k < 0:
            continue
        a = off[s]
        use = a + np.flatnonzero(np.isfinite(dm[a:off[s + 1]]))
        d = dm[use]
        rel = 10.0 ** (-0.4 * d)
        e = eg[use] * rel
        w = ntr[use].astype(np.float64)
        st = T._weighted_median(e * np.sqrt(w), w)
        width = table[k, 0] * np.sqrt(e**2 + (table[k, 1] * st) ** 2)
        for i in range(use.size):
            f = d[i] / (T.A_MAG * (1.0 - rel[i])) if abs(d[i]) > 1e-9 else 1.0
            p[use[i]] = width[i] * f
    return p


@njit(**_NB)
def merge(off, t, x, p, src):
    """Usable visits of the sources ``src`` with equal times merged: (offsets, t, x, p)."""
    o = np.zeros(src.size + 1, np.int64)
    T2, X2, P2 = np.empty(t.size), np.empty(t.size), np.empty(t.size)
    n = 0
    for i, s in enumerate(src):
        v = off[s]
        while v < off[s + 1]:
            if not np.isfinite(x[v]):
                v += 1
                continue
            first, m, sw, sx = v, 0, 0.0, 0.0
            while v < off[s + 1] and (t[v] == t[first] or not np.isfinite(x[v])):
                if np.isfinite(x[v]):
                    w = 1.0 / p[v] ** 2
                    m, sw, sx = m + 1, sw + w, sx + w * x[v]
                v += 1
            T2[n] = t[first]
            X2[n], P2[n] = (x[first], p[first]) if m == 1 else (sx / sw, 1.0 / np.sqrt(sw))
            n += 1
        o[i + 1] = n
    return o, T2[:n], X2[:n], P2[:n]


@njit(**_NB)
def _without(a, r):
    """Median of the sorted array ``a`` without its element ``r``."""
    m = a.size - 1
    i, j = (m - 1) // 2, m // 2
    return 0.5 * (a[i + (i >= r)] + a[j + (j >= r)])


@njit(**_NB)
def visit_levels(x, p, s_min, cn):
    """Per visit of one star: magnitude above the median of the OTHER visits, and the same in
    units of s times its error, s from the other visits as in the run statistic."""
    n = x.size
    order = np.argsort(x)
    xs = x[order]
    d, r = np.empty(n), np.empty(n)
    c = _cn_of(cn, n - 1)
    rank = np.empty(n, np.int64)
    dev = np.empty(n)
    last = np.nan
    for i in range(n):                      # the median takes at most three values
        v = order[i]
        b = _without(xs, i)
        if b != last:
            last = b
            dev = np.abs(x - b) / p
            o = np.argsort(dev)
            rank[o] = np.arange(n)
            dev = dev[o]
        d[v] = x[v] - b
        r[v] = d[v] / (max(s_min, 1.4826 * _without(dev, rank[v]) / c) * p[v])
    return d, r


@njit(**_NB)
def tally(off, x, p, group, levels, faint_mag, factor, s_min, cn, N, E, visits, imprecise):
    """Adds the visits of the stars with ``group`` >= 0. N[group, side, floor, level]:
    deviating visits, those followed by a visit, those followed by a deviating one; E: the
    last two expected if each star's deviating visits were in random order."""
    for s in range(off.size - 1):
        g = group[s]
        if g < 0:
            continue
        a, b = off[s], off[s + 1]
        n = b - a
        d, r = visit_levels(x[a:b], p[a:b], s_min, cn)
        visits[g] += n
        imprecise[g] += (p[a:b] > factor * _median_inplace(p[a:b].copy(), n)).sum()
        for side in range(2):
            sign = 1 - 2 * side
            for f in range(2):
                for l in range(levels.size):
                    k = first = both = 0
                    prev = False
                    for v in range(n):
                        hit = sign * r[v] >= levels[l] and (f == 0 or sign * d[v] >= faint_mag)
                        k += hit
                        first += hit and v < n - 1
                        both += hit and prev
                        prev = hit
                    N[g, side, f, l, 0] += k
                    N[g, side, f, l, 1] += first
                    N[g, side, f, l, 2] += both
                    E[g, side, f, l, 0] += k * (n - 1) / n
                    E[g, side, f, l, 1] += k * (k - 1) / n


# ------------------------------------------------------------------ groups
def dims(cfg):
    return len(cfg["g_edges"]), len(cfg["visit_edges"]), len(DENSITIES)


def groups(g, n, dens, cfg):
    return np.ravel_multi_index((np.searchsorted(cfg["g_edges"], g, side="right") - 1,
                                 np.searchsorted(cfg["visit_edges"], n, side="right") - 1,
                                 np.asarray(dens, np.int64)), dims(cfg))


def empty(cfg):
    g, l = int(np.prod(dims(cfg))), len(cfg["levels"])
    return {"status": np.zeros((g, len(STATUS)), np.int64), "visits": np.zeros(g, np.int64),
            "imprecise": np.zeros(g, np.int64), "N": np.zeros((g, 2, 2, l, 3), np.int64),
            "E": np.zeros((g, 2, 2, l, 2))}


def columns(rule):
    """Types of the columns of the rows of selected stars."""
    c = {"source_id": np.int64, "g": np.float64, "density": np.int64, "beta": np.int64,
         "visits": np.int64, "group": np.int64}
    for k in rule.k_min:
        c.update({f"{n}_k{k}": np.float64 for n in RS.F_NAMES + SHARED_F})
        c.update({f"{n}_k{k}": np.int64 for n in RS.I_NAMES + SHARED_I})
    return c


# ------------------------------------------------------------------ one file
def survey(h, v, table, tcfg, cfg, rule):
    """(rows of the selected stars as columns, count arrays, counts) of one V file. ``tcfg``:
    config of T013, ``rule``: constants of the run statistic."""
    S = U.Shard(h, v, table, tcfg)
    H = empty(cfg)
    src = np.flatnonzero(S.inrange)
    err = visit_errors(S.off, S.dm, S.eg, S.ntr["g"], S.med, table, np.array(T.RANGE_EDGES))
    off, t, x, p = merge(S.off, S.t, S.g, err, src)
    F, I, status, nvis = RS.run_statistic(off, t, x, p, rule)
    n = np.diff(off)
    grp = groups(S.med[src], n, S.dens[src], cfg)
    np.add.at(H["status"], (grp, status), 1)
    few = np.flatnonzero((S.n < tcfg["min_visits"]) & (S.mag >= tcfg["g_min"]) & (S.mag < tcfg["g_max"]))
    np.add.at(H["status"], (groups(S.mag[few], S.n[few], S.dens[few], cfg), 0), 1)
    scored = np.isin(status, SCORED)
    tally(off, x, p, np.where(scored, grp, -1), np.array(cfg["levels"]), rule.faint_mag,
          cfg["imprecise_factor"], rule.s_min, rule.cn, H["N"], H["E"], H["visits"], H["imprecise"])

    sel = np.flatnonzero(status == RS.RUN)
    s = src[sel]
    R = {"source_id": S.sid[s], "g": S.med[s], "density": S.dens[s], "beta": S.beta[s],
         "visits": n[sel], "group": grp[sel]}
    for c, k in enumerate(rule.k_min):
        f = {name: F[sel, c, i] for i, name in enumerate(RS.F_NAMES)}
        f["duration"] = (f["t_last"] - f["t_first"] + f["t_after"] - f["t_before"]) / 2
        R.update({f"{name}_k{k}": a for name, a in f.items()})
        R.update({f"{name}_k{k}": I[sel, c, i] for i, name in enumerate(RS.I_NAMES)})
        R.update({f"{name}_k{k}": a for name, a in
                  _shared(S, src, sel, off, t, x, p, f, c, rule, tcfg["shared"]).items()})
    R = {name: np.asarray(R[name], typ) for name, typ in columns(rule).items()}
    return R, H, {"dev_sources": int(S.sid.size), "stars": int(src.size), "stars_scored": int(scored.sum()),
                  "stars_under_5_visits": int(few.size), "stars_selected": int(sel.size),
                  "visits_scored": int(H["visits"].sum()), "visits_merged": int(S.n[src].sum() - n.sum())}


def _shared(S, src, sel, off, t, x, p, f, c, rule, cfg):
    """Shared-epoch test of T013 on every faint visit of each star with a run (its judgement
    and reference stars), and the run statistic of the star without its shared visits."""
    out = {"L_unshared": np.full(sel.size, np.nan), **{k: np.full(sel.size, -1) for k in SHARED_I}}
    runs, keep = np.flatnonzero(np.isfinite(f["L"])), np.ones(t.size, bool)
    for q in runs:
        i = sel[q]
        s, a, b = src[i], off[i], off[i + 1]
        d = x[a:b] - f["level"][q]
        faint = a + np.flatnonzero((d >= rule.faint_mag) & (d / (f["s"][q] * p[a:b]) >= rule.l_min))
        refs = epochindex.test(S.index, s, t[faint], f["t_first"][q], f["t_last"][q], cfg)
        res = [U.judge(r, x[j] - S.med[s], cfg) for j, r in zip(faint, zip(*refs))]
        shared = np.array([r[1] for r in res], bool)
        keep[faint[shared]] = False
        out["n_shared"][q], out["n_tested"][q] = shared.sum(), faint.size
        out["n_untestable"][q] = sum(not r[0] for r in res)
        out["refs_min"][q] = min(r[2] for r in res)
    if runs.size:
        parts = [np.arange(off[i], off[i + 1]) for i in sel[runs]]
        parts = [j[keep[j]] for j in parts]
        j = np.concatenate(parts)
        F = RS.run_statistic(np.r_[0, np.cumsum([q.size for q in parts])], t[j], x[j], p[j], rule)[0]
        L = F[:, c, 0]
        out["L_unshared"][runs] = np.where(np.isfinite(L), L, 0.0)      # 0: no run is left
    return out


# ------------------------------------------------------------------ summary
def _ratio(a, b):
    return float(a) / float(b) if b else None


def _labels(edges, unit):
    e = [f"{x:g}" for x in edges]
    return [f"<{e[0]} {unit}"] + [f"{a}-{b} {unit}" for a, b in zip(e, e[1:])] + [f">={e[-1]} {unit}"]


def _visits(H, cfg):
    """Shares and clustering of one group (arrays summed over it)."""
    out = {"stars_by_status": {name: int(H["status"][i]) for i, name in STATUS.items()},
           "stars_scored": int(H["status"][list(SCORED)].sum()), "visits": int(H["visits"]),
           "share_imprecise": _ratio(H["imprecise"], H["visits"])}
    for i, side in enumerate(SIDES):
        out[side] = {}
        for j, floor in enumerate(FLOORS):
            out[side][floor] = d = {}
            for l, level in enumerate(cfg["levels"]):
                (k, first, both), (e_first, e_both) = H["N"][i, j, l], H["E"][i, j, l]
                d[f"{level:g}"] = {
                    "visits": int(k), "share": _ratio(k, H["visits"]), "with_next": int(first),
                    "next_too": int(both), "p_next": _ratio(both, first),
                    "next_too_expected_random_order": float(e_both),
                    "p_next_random_order": _ratio(e_both, e_first)}
    return out


def _selected(R, k, base, level, cfg):
    """Counts of the stars ``base`` selected at ``level``."""
    A = {n: R[f"{n}_k{k}"][base] for n in RS.F_NAMES + RS.I_NAMES + SHARED_F + SHARED_I}
    depth = np.searchsorted(cfg["depth_edges_mag"], A["depth"], side="right")
    dur = np.searchsorted(cfg["duration_edges_d"], A["duration"], side="right")
    rec = A["n_faint_out"] >= cfg["recurrent_min_outside"]
    lall = A["L_all"] >= cfg["l_all_min"]
    left = A["L_unshared"] >= level
    # ignored visits of the run against its depth; False without any (NaN)
    off = (A["ignored_depth"] - A["depth"]) / A["ignored_error"]
    lim = cfg["ignored_n_errors"]
    dn, tn = _labels(cfg["depth_edges_mag"], "mag"), _labels(cfg["duration_edges_d"], "d")
    table = []
    for i, j, r, a in np.ndindex(len(dn), len(tn), 2, 2):
        m = (depth == i) & (dur == j) & (rec == r) & (lall == a)
        if m.any():
            table.append({"depth": dn[i], "duration": tn[j], "recurrent": bool(r), "L_all_ok": bool(a),
                          "stars": int(m.sum()), "left_without_shared": int((m & left).sum())})

    def hist(x, top):
        c = np.bincount(np.minimum(x, top), minlength=top + 1)
        return {**{str(i): int(c[i]) for i in range(top)}, f">={top}": int(c[top])}
    gap = np.bincount(np.searchsorted(cfg["gap_edges_d"], A["max_gap"], side="right"),
                      minlength=len(cfg["gap_edges_d"]) + 1)
    return {"stars": int(base.sum()), "left_without_shared": int(left.sum()),
            "with_untestable_visits": int((A["n_untestable"] > 0).sum()),
            "recurrent": int(rec.sum()), "L_all_ok": int(lall.sum()),
            "with_ignored_visits": int((A["n_ignored_in"] > 0).sum()),
            "ignored_exclude_depth": {"shallower": int((off < -lim).sum()), "deeper": int((off > lim).sum())},
            "by_depth": {n: int((depth == i).sum()) for i, n in enumerate(dn)},
            "by_duration": {n: int((dur == i).sum()) for i, n in enumerate(tn)},
            "table": table, "n_ignored_in": hist(A["n_ignored_in"], 5), "n_groups": hist(A["n_groups"], 6),
            "max_gap": dict(zip(_labels(cfg["gap_edges_d"], "d"), gap.tolist()))}


def summarise(R, H, cfg, rule):
    """``R``: columns of all rows; ``H``: count arrays summed over the files."""
    shape = dims(cfg)
    idx = np.unravel_index(np.arange(int(np.prod(shape))), shape)
    ge, ve = [*cfg["g_edges"], 19.0], cfg["visit_edges"]
    names = [[f"G{a:g}-{b:g}" for a, b in zip(ge, ge[1:])],
             [f"n<{ve[1]}"] + [f"n{a}-{b - 1}" for a, b in zip(ve[1:], ve[2:])] + [f"n>={ve[-1]}"],
             list(DENSITIES)]
    visits, sets = {}, {}
    for cut in ((), (0,), (1,), (2,), (0, 1, 2)):
        for key in np.ndindex(*(shape[i] for i in cut)):
            m = np.ones(idx[0].size, bool)
            for i, q in zip(cut, key):
                m &= idx[i] == q
            label = " ".join(names[i][q] for i, q in zip(cut, key)) or "all"
            sets[label] = m
            visits[label] = _visits({k: a[m].sum(0) for k, a in H.items()}, cfg)
    selected = {}
    for k in rule.k_min.tolist():
        for level in cfg["levels"]:
            base = R[f"L_k{k}"] >= level
            d = selected[f"k={k} L>={level:g}"] = _selected(R, k, base, level, cfg)
            d["by_group"] = {}
            for label, m in sets.items():
                c, tot = int((base & m[R["group"]]).sum()), visits[label]["stars_scored"]
                d["by_group"][label] = {"stars": c, "per_million": _ratio(1e6 * c, tot)}
    return {"groups": visits, "selected": selected}
