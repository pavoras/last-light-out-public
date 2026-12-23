"""T016: sample, population share, dims planted in real visit series, limits.

Sample. Every source has the hash sha256(seed:source_id); the sample is the set with the n
smallest hashes. The hash does not depend on the file, the sky position or the data, so this is
a simple random sample without replacement: every source of all files has the same chance. One
pass over the files is enough, and only sources below a fixed hash need to be decoded.

Planted dim. Two shapes of the same total duration and peak depth: ``box``, and ``fast_fall``,
whose depth in mag grows linearly over the first tenth of the duration and returns linearly to
zero over the rest. Fluxes are relative to the star's median, f = 10^(-0.4 depth at the visit),
and A = 2.5 / ln 10. A visit with relative flux F, error e (of F, times A) and predicted width
w = s sqrt(e^2 + (r st)^2) (model of T008; st: typical error of one transit of the star) has the
residual z = A (1 - F) / w. Inside the dim::

    e' = e f q,   w' = s sqrt(e'^2 + (r st)^2),   F' = f - z w' / A

q is the ratio of the relative errors of one transit at G + depth and at G, taken from the
sample itself (median per bin of G, log-linear between the bins and beyond the last ones). The
residual thus keeps its size in units of the error predicted at the new brightness. Residuals
beyond ``outlier_widths`` are no noise: bright ones keep their excess flux, F' = f + F - 1, faint
ones their relative depth, F' = f F. As f F >= f + F - 1, such a visit is less deep, and its
level lower, than with the rule used for the bright ones. Median G, predicted errors, level and scatter are then
computed again from the changed series, as in T015.

A dim is recovered at a level if the described run reaches it and overlaps the dim in time, the
new median G is still in the range of the search, and the star has no run at that level without
the dim. The search can count its stars in two ways, and each has its own completeness: stars
selected with any measured depth and duration, and stars measured inside ``right_bin``.

Cells. ``headline``: depth and duration of every dim drawn log-uniform within the bin, separately
for each host. Over all starts a dim counts with weight T + duration, because a constant rate
gives that many more long dims that touch the data; the dims fully inside are drawn on their
own, so that their durations are log-uniform too. ``grid``: fixed depth and duration.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from numba import njit
from scipy import optimize, special, stats

from . import runstat as RS, t012 as T, t013 as U, t015 as V

COUNTED = (RS.TOO_FEW, RS.NO_RUN, RS.RUN)
CONVENTIONS = ("all_starts", "fully_inside")
SHAPES = ("box", "fast_fall")
GAUSSIAN = 2                                # shape number beside those of SHAPES, used by T020 only
TWO_MINIMA = 3                              # used by T021 only
KINDS = ("selected", "right_bin", "lost_median_outside")    # of the recovered dims, last axis of ``hits``
COUNTS = ("_any", "_in_bin")                # what k counts in the limits, order of KINDS
FALL = 0.1                                  # share of the duration in which fast_fall gets faint
EDGES = np.array(T.RANGE_EDGES)
BATCH = 20000                               # planted series per call of the run statistic
YEAR = 365.25


# ------------------------------------------------------------------ sample
def hashes(seed, sid):
    """Hash of every source as a number in [0, 1)."""
    return np.array([int.from_bytes(hashlib.sha256(f"{seed}:{s}".encode()).digest()[:8], "big") >> 11
                     for s in np.asarray(sid).tolist()], np.float64) / 2.0**53


def series(h, v, table, tcfg, rule):
    """The sources T015 counts, with their usable visits: ({column per source}, visits per
    source, {t, g, eg, ntr}). Usable visits at equal times would have to be merged; T015 found
    none, so that these are its merged series, and any such case is an error."""
    S = U.Shard(h, v, table, tcfg)
    src = np.flatnonzero(S.inrange)
    err = V.visit_errors(S.off, S.dm, S.eg, S.ntr["g"], S.med, table, EDGES)
    off, t, x, p = V.merge(S.off, S.t, S.g, err, src)
    if t.size != S.n[src].sum():
        raise ValueError("usable visits at equal times")
    status = RS.run_statistic(off, t, x, p, rule)[2]
    src = src[np.isin(status, COUNTED)]
    vis = np.concatenate([S.visits(s) for s in src]) if src.size else np.empty(0, np.int64)
    return ({"source_id": S.sid[src], "g": S.med[src], "density": np.asarray(S.dens[src], np.int64),
             "beta": np.asarray(S.beta[src], np.int64), "visits": S.n[src]}, S.n[src],
            {"t": S.t[vis], "g": S.g[vis], "eg": S.eg[vis], "ntr": S.ntr["g"][vis].astype(np.int64)})


# ------------------------------------------------------------------ population
def binomial(k, n, conf=0.95):
    """Exact two-sided interval of a share."""
    a = (1 - conf) / 2
    return (float(stats.beta.ppf(a, k, n - k + 1)) if k else 0.0,
            float(stats.beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0)


def ruwe_class(d, cfg):
    return np.where(d.ruwe.isna(), "missing", np.where(d.ruwe < cfg["max_ruwe"], "below", "above"))


def members(d, cfg):
    """(population, the same with missing RUWE allowed) as masks."""
    base = ((d.visits >= cfg["min_visits"]) & (d.snr > cfg["min_snr"]) & (d.kind == "main_sequence")).to_numpy()
    r = ruwe_class(d, cfg)
    return base & (r == "below"), base & (r != "above")


def population(d, cfg, total, conf=0.95):
    """Conditions one after the other; ``d``: sample with snr, kind, ruwe, bp_rp, g_cat."""
    n = len(d)

    def row(m):
        k = int(np.sum(m))
        lo, hi = binomial(k, n, conf)
        return {"sources": k, "share": k / n, "share_low": lo, "share_high": hi,
                "development_cells": k / n * total, "development_low": lo * total, "development_high": hi * total}

    def split(m, names):
        return {str(c): row(m & (names == c)) for c in sorted(set(names[m]))}
    p = cfg["population"]
    many = (d.visits >= p["min_visits"]).to_numpy()
    near = many & (d.snr > p["min_snr"]).to_numpy()
    main = near & (d.kind == "main_sequence").to_numpy()
    r, kind = ruwe_class(d, p), d.kind.to_numpy().astype(str)
    absent = d.g_cat.isna().to_numpy()
    snr = np.where(absent, "not_in_catalogue", np.where(d.snr.isna(), "missing",
                   np.where(d.snr > p["min_snr"], "above", "not_above")))
    one, two = members(d, p)
    colour = np.where(absent, "not_in_catalogue", np.where(d.bp_rp.isna(), "missing", "given"))
    return {"sample": n, "t015_sources": int(total),
            "conditions": {"all": row(np.ones(n, bool)), "visits": row(many), "and parallax ratio": row(near),
                           "and main sequence": row(main), "and RUWE": row(one)},
            "second_set_missing_ruwe_allowed": row(two),
            "parallax_ratio_after_visits": split(many, snr),
            "kind_after_parallax_ratio": split(near, kind),
            "ruwe_after_main_sequence": split(main, r),
            "ruwe_of_missing_bp_rp_after_parallax_ratio": split(near & (kind == "no_colour"), r),
            "whole_sample_ruwe": split(np.ones(n, bool), np.where(absent, "not_in_catalogue", r)),
            "whole_sample_bp_rp": split(np.ones(n, bool), colour)}


# ------------------------------------------------------------------ planted dims
def error_curve(g, e1, step, least=10):
    """(G, log10 of the median error of one transit) per bin of G with ``least`` stars."""
    b = np.floor(np.asarray(g) / step).astype(int)
    rows = [(np.median(g[b == i]), np.log10(np.median(e1[b == i]))) for i in np.unique(b) if (b == i).sum() >= least]
    if len(rows) < 2:
        raise ValueError("too few stars for the change of the error with G")
    return np.array(rows).T


@njit(cache=True, error_model="numpy")
def _log_error(x, y, q):
    i = min(max(np.searchsorted(x, q) - 1, 0), x.size - 2)
    return y[i] + (q - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i])


@njit(cache=True, error_model="numpy")
def _profile(shape, u, depth):
    """Depth in mag at the share ``u`` of the duration."""
    if shape == 0:
        return depth
    if shape == GAUSSIAN:                   # in flux; the duration is the full width at half maximum
        return -2.5 * np.log10(1.0 - (1.0 - 10.0 ** (-0.4 * depth)) * 0.5 ** (4.0 * (u - 0.5) ** 2))
    if shape == TWO_MINIMA:                 # two fast falls, half of the depth between them
        if u < 0.5:
            v = 2.0 * u
            return depth * (v / FALL if v < FALL else 1.0 - 0.5 * (v - FALL) / (1.0 - FALL))
        v = 2.0 * u - 1.0
        return depth * (0.5 + 0.5 * v / FALL if v < FALL else (1.0 - v) / (1.0 - FALL))
    return depth * (u / FALL if u < FALL else (1.0 - u) / (1.0 - FALL))


def error_ratio(curve, g, depth):
    """Relative error of a transit at G + depth over that at G."""
    return 10.0 ** (_log_error(*curve, float(g) + depth) - _log_error(*curve, float(g)))


@njit(cache=True, error_model="numpy")
def plant(off, t, g, eg, ntr, med, table, edges, host, start, dur, depth, shape, cx, cy, outlier, factor=None):
    """Series of the hosts ``host`` with one dim each: (offsets, t, g, eg, ntr). A Gaussian acts on
    the whole series; ``start`` and ``dur`` are the first half-depth time and the full width. ``factor``:
    multiplies the depth of every visit of the new series."""
    o = np.zeros(host.size + 1, np.int64)
    for i, s in enumerate(host):
        o[i + 1] = o[i] + off[s + 1] - off[s]
    T2, G2, E2, N2 = np.empty(o[-1]), np.empty(o[-1]), np.empty(o[-1]), np.empty(o[-1], np.int64)
    last, st, k = -1, 0.0, 0
    for i, s in enumerate(host):
        a, b = off[s], off[s + 1]
        if s != last:
            w = ntr[a:b].astype(np.float64)
            st = T._weighted_median(eg[a:b] * 10.0 ** (-0.4 * (g[a:b] - med[s])) * np.sqrt(w), w)
            k = np.searchsorted(edges, med[s], side="right") - 1
            last = s
        sw, sy = table[k, 0], table[k, 1] * st
        y0 = _log_error(cx, cy, med[s])
        for v in range(a, b):
            j = o[i] + v - a
            T2[j], G2[j], E2[j], N2[j] = t[v], g[v], eg[v], ntr[v]
            if shape != GAUSSIAN and not start[i] <= t[v] <= start[i] + dur[i]:
                continue
            m = _profile(shape, (t[v] - start[i]) / dur[i], depth[i])
            if factor is not None:
                m *= factor[j]
            f = 10.0 ** (-0.4 * m)
            q = 10.0 ** (_log_error(cx, cy, med[s] + m) - y0)
            F = 10.0 ** (-0.4 * (g[v] - med[s]))
            e = eg[v] * F
            z = T.A_MAG * (1.0 - F) / (sw * np.sqrt(e**2 + sy**2))
            e *= f * q
            new = f - z * sw * np.sqrt(e**2 + sy**2) / T.A_MAG
            if z < -outlier:
                new = f + F - 1.0
            elif z > outlier or new <= 0.0:
                new = f * F
            G2[j] = med[s] - 2.5 * np.log10(new)
            E2[j] = e / new
    return o, T2, G2, E2, N2


def described(off, t, g, eg, ntr, table, tcfg, rule, k_min):
    """(values of the described run by name, as in T015, with duration and the median G of the
    series; merged series (offsets, t, x, p) the run statistic was given)."""
    med, _, dm, _ = T.visit_widths(off, g, eg, ntr, table, EDGES, tcfg["min_visits"])
    p = V.visit_errors(off, dm, eg, ntr, med, table, EDGES)
    merged = V.merge(off, t, g, p, np.arange(off.size - 1))
    F, I, status, _ = RS.run_statistic(*merged, rule)
    if not np.isin(status, V.SCORED).all():
        raise ValueError("a host is not scored")
    k = rule.k_min.tolist().index(k_min)
    a = {**dict(zip(RS.F_NAMES, F[:, k].T)), **dict(zip(RS.I_NAMES, I[:, k].T)), "median": med}
    a["duration"] = (a["t_last"] - a["t_first"] + a["t_after"] - a["t_before"]) / 2
    return a, merged


def runs(*args):
    """(L, first, last faint visit, depth, duration) of the described run, as in T015 (NaN
    without a run), and the median G of the series."""
    a = described(*args)[0]
    return tuple(a[k] for k in ("L", "t_first", "t_last", "depth", "duration", "median"))


def starts(seed, sid, durations, n, window):
    """Start times (hosts, durations, n): one uniform value in each of n equal parts of the
    range from one duration before the window to its end. The same for all depths and shapes."""
    out = np.empty((len(sid), len(durations), n))
    for i, s in enumerate(np.asarray(sid).tolist()):
        key = hashlib.sha256(f"{seed}:starts:{s}".encode()).digest()
        u = np.random.default_rng(int.from_bytes(key[:16], "big")).random((len(durations), n))
        for j, d in enumerate(durations):
            out[i, j] = window[0] - d + (np.arange(n) + u[j]) / n * (window[1] - window[0] + d)
    return out


def headline_draws(seed, sid, cfg):
    """Per convention (depth, duration, start), each (hosts, headline_dims), of the headline cell."""
    n, win, rb = cfg["headline_dims"], cfg["data_window_d"], cfg["right_bin"]
    out = np.empty((2, 3, len(sid), n))
    for i, s in enumerate(np.asarray(sid).tolist()):
        key = hashlib.sha256(f"{seed}:headline:{s}".encode()).digest()
        u = np.random.default_rng(int.from_bytes(key[:16], "big")).random((2, 3, n))
        for c in range(2):
            for j, (lo, hi) in enumerate((rb["depth_mag"], rb["duration_d"])):
                out[c, j, i] = lo * (hi / lo) ** u[c, j]
            d = out[c, 1, i]
            lo, hi = (win[0] - d, win[1]) if c == 0 else (win[0], win[1] - d)
            out[c, 2, i] = lo + (np.arange(n) + u[c, 2]) / n * (hi - lo)
    return out


def cells(cfg):
    """The cells in the order of the count arrays. star_years: length of the range of starts;
    for the headline its mean over the durations."""
    span, (a, b) = np.diff(cfg["data_window_d"])[0], cfg["right_bin"]["duration_d"]
    out = []
    for shape in SHAPES:
        out.append({"shape": shape, "cell": "headline", "depth_mag": math.nan, "duration_d": math.nan,
                    "star_years": float(span + (b - a) / math.log(b / a)) / YEAR})
        out += [{"shape": shape, "cell": "grid", "depth_mag": m, "duration_d": d, "star_years": float(span + d) / YEAR}
                for m in cfg["depths_mag"] for d in cfg["durations_d"]]
    return out


def planted(off, vis, med, sid, curve, table, cfg, tcfg, rule, pick=None):
    """Batches of planted dims of the cells ``pick`` (default all): dict with the cell c and per
    dim host, start, duration, weight, ``use`` (convention, dim), run and series of
    ``described``, ``found`` (dim, level): the run reaches the level and overlaps the dim, and
    ``seen``: the new median G is in the range of the search. Dims do not depend on ``pick``."""
    t, g, eg, ntr = (vis[k] for k in ("t", "g", "eg", "ntr"))
    win, lev, n = cfg["data_window_d"], np.array(cfg["levels"]), cfg["starts"]
    if t.min() < win[0] - 2 or t.max() > win[1] + 2:       # the last visit can end after the window
        raise ValueError("visits outside the data window")
    nh = off.size - 1
    S, H = starts(cfg["seed"], sid, cfg["durations_d"], n, win), headline_draws(cfg["seed"], sid, cfg)

    def batches(c, shape, host, m, d, s, w, use):
        for a in range(0, host.size, BATCH):
            q = slice(a, a + BATCH)
            run, series = described(*plant(off, t, g, eg, ntr, med, table, EDGES, host[q], s[q], d[q], m[q],
                                           SHAPES.index(shape), *curve, cfg["outlier_widths"]), table, tcfg, rule, cfg["k_min"])
            yield {"c": c, "host": host[q], "start": s[q], "duration": d[q], "weight": w[q], "use": use[:, q],
                   "run": run, "series": series,
                   "found": (run["L"][:, None] >= lev) & ((run["t_first"] <= s[q] + d[q]) & (run["t_last"] >= s[q]))[:, None],
                   "seen": (run["median"] >= tcfg["g_min"]) & (run["median"] < tcfg["g_max"])}
    for c, cell in enumerate(cells(cfg)):
        if pick is not None and c not in pick:
            continue
        if cell["cell"] == "headline":
            for x in range(2):
                m, d, s = H[x].reshape(3, -1)
                w = (win[1] - win[0] + d) / YEAR if x == 0 else np.ones(d.size)
                yield from batches(c, cell["shape"], np.repeat(np.arange(nh), cfg["headline_dims"]), m, d, s, w,
                                   np.arange(2)[:, None] == np.full(d.size, x))
        else:
            d = cell["duration_d"]
            s = S[:, cfg["durations_d"].index(d)].ravel()
            one = np.ones(s.size)
            yield from batches(c, cell["shape"], np.repeat(np.arange(nh), n), cell["depth_mag"] * one, d * one, s, one,
                               np.stack([one > 0, (s >= win[0]) & (s + d <= win[1])]))


def inject(off, vis, med, sid, curve, table, cfg, tcfg, rule):
    """Per host: ``dims`` (host, cell, convention) number of dims, ``trials`` the sum of their
    weights, ``hits`` (host, cell, convention, level, kind) that of the recovered ones; ``before``
    (host, level): selected without a planted dim, no dim of the host is recovered then."""
    lev, nh, nc, rb = np.array(cfg["levels"]), off.size - 1, len(cells(cfg)), cfg["right_bin"]
    before = runs(off, *(vis[k] for k in ("t", "g", "eg", "ntr")), table, tcfg, rule, cfg["k_min"])[0][:, None] >= lev
    C = {"dims": np.zeros((nh, nc, 2), np.int64), "trials": np.zeros((nh, nc, 2)),
         "hits": np.zeros((nh, nc, 2, lev.size, len(KINDS))), "before": before}
    for b in planted(off, vis, med, sid, curve, table, cfg, tcfg, rule):
        c, h, w, run, seen = (b[k] for k in ("c", "host", "weight", "run", "seen"))
        right = (run["depth"] >= rb["depth_mag"][0]) & (run["depth"] < rb["depth_mag"][1]) & \
            (run["duration"] >= rb["duration_d"][0]) & (run["duration"] < rb["duration_d"][1])
        hit = (b["found"] & ~before[h])[:, :, None] & np.stack([seen, seen & right, ~seen], -1)[:, None]
        for x, u in enumerate(b["use"]):
            np.add.at(C["dims"], (h[u], c, x), 1)
            np.add.at(C["trials"], (h[u], c, x), w[u])
            np.add.at(C["hits"], (h[u], c, x), hit[u] * w[u][:, None, None])
    return C


# ------------------------------------------------------------------ intervals
def resample(n_sample, n_hosts, n, seed):
    """(n, hosts) times each host is drawn when the whole sample is drawn again; the sum over
    the hosts over ``n_sample`` is the share of the population in that draw."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:bootstrap".encode()).digest()[:16], "big"))
    p = np.full(n_hosts + 1, 1.0 / n_sample)
    p[-1] = max(0.0, 1 - n_hosts / n_sample)
    return rng.multinomial(n_sample, p, size=n)[:, :-1]


def ratio(hits, trials, W, conf=0.95):
    """(completeness, low, high, values of the bootstrap over hosts) from sums per host; further
    axes of ``hits`` and ``trials`` are kept. If no dim or every dim is recovered the bootstrap
    has no width: exact binomial interval with one trial per host."""
    shape = np.shape(hits)[1:]
    hits, trials = (np.asarray(a, float).reshape(len(hits), -1) for a in (hits, trials))
    k, n = hits.sum(0), trials.sum(0)
    with np.errstate(invalid="ignore"):
        x, v = (W @ hits) / (W @ trials), k / n
        lo, hi = np.full(n.size, math.nan), np.full(n.size, math.nan)
        if (n > 0).any():
            lo[n > 0], hi[n > 0] = np.nanquantile(x[:, n > 0], [(1 - conf) / 2, (1 + conf) / 2], axis=0)
    none, full = (n > 0) & (k == 0), (n > 0) & (np.abs(n - k) < 1e-9 * n)
    for i in np.flatnonzero(none | full):
        hosts = int((trials[:, i] > 0).sum())
        lo[i], hi[i] = binomial(hosts if full[i] else 0, hosts, conf)
    return (*(a.reshape(shape) if shape else float(a[0]) for a in (v, lo, hi)), x.reshape(len(x), *shape))


def least(value, cfg):
    """Index of the grid cell of each shape within the headline bin, edges included, at which
    ``value`` (one per cell) is smallest: {index of the cell}."""
    rb, meta = cfg["right_bin"], cells(cfg)
    out = set()
    for shape in SHAPES:
        c = [i for i, a in enumerate(meta) if a["shape"] == shape and a["cell"] == "grid"
             and rb["depth_mag"][0] <= a["depth_mag"] <= rb["depth_mag"][1]
             and rb["duration_d"][0] <= a["duration_d"] <= rb["duration_d"][1] and np.isfinite(value[i])]
        if c:
            out.add(min(c, key=lambda i: value[i]))
    return out


def host_groups(g, visits, tcfg15):
    """{label: mask}: all hosts, per range of G and per class of visits of T015."""
    ge, ve = [*tcfg15["g_edges"], 19.0], [v for v in tcfg15["visit_edges"] if v >= 32]
    out = {"all": np.ones(g.size, bool)}
    out.update({f"G{a:g}-{b:g}": (g >= a) & (g < b) for a, b in zip(ge, ge[1:])})
    for a, b in zip(ve, [*ve[1:], None]):
        out[f"n{a}-{b - 1}" if b else f"n>={a}"] = (visits >= a) & (visits < (b or np.inf))
    return out


def completeness(C, sets, groups, W, cfg):
    """Rows per host set, group, level, cell and convention; for a group with fewer than
    ``min_hosts`` hosts one row with their number only."""
    rows, meta = [], cells(cfg)
    for (name, m), (label, q) in ((a, b) for a in sets.items() for b in groups.items()):
        h = m & q
        if h.sum() < cfg["min_hosts"]:
            rows.append({"hosts_set": name, "group": label, "hosts": int(h.sum())})
            continue
        tr = np.broadcast_to(C["trials"][h][:, :, :, None, None], C["hits"][h].shape)
        val = ratio(C["hits"][h], tr, W[:, h], cfg["confidence"])[:3]
        dims = C["dims"][h].sum(0)
        for l, x in np.ndindex(len(cfg["levels"]), 2):
            low = [least(val[0][:, x, l, i], cfg) for i in range(2)]
            for c, cell in enumerate(meta):
                r = {"hosts_set": name, "group": label, "hosts": int(h.sum()), "level": cfg["levels"][l],
                     "hosts_with_own_run": int(C["before"][h, l].sum()), "shape": cell["shape"], "cell": cell["cell"],
                     "depth_mag": cell["depth_mag"], "duration_d": cell["duration_d"],
                     "convention": CONVENTIONS[x], "dims": int(dims[c, x])}
                for i, key in enumerate(KINDS[:2]):
                    r.update({key: val[0][c, x, l, i], f"{key}_low": val[1][c, x, l, i], f"{key}_high": val[2][c, x, l, i]})
                r[KINDS[2]] = val[0][c, x, l, 2]
                r["least_favourable_for"] = " ".join(k for k, s in zip(KINDS, low) if c in s)
                rows.append(r)
    return rows


# ------------------------------------------------------------------ limits
def upper_limit(k, E, conf=0.95):
    """Rate R at which a Poisson count of mean R E is k or less with probability 1 - conf,
    averaged over the values ``E``; infinite if too many of them are 0."""
    E = np.asarray(E, float)
    E = E[np.isfinite(E)]
    if E.size == 0 or np.mean(E <= 0) >= 1 - conf:
        return math.inf

    def f(x):
        return np.mean(special.gammaincc(k + 1, math.exp(x) * E)) - (1 - conf)
    x = math.log(special.gammainccinv(k + 1, 1 - conf) / E.mean())
    lo, hi = x - 0.1, x + 0.3
    while f(lo) < 0:
        lo -= 1
    while f(hi) > 0:
        hi += 1
    return math.exp(optimize.brentq(f, lo, hi, xtol=1e-7))


def limits(C, sets, W, n_sample, total, cfg):
    """Rows per host set, level, cell and number of stars: N x completeness and the limits for
    k = 0 .. k_max. (a) dims per million star-years, exposure N x completeness over all starts x
    star_years; (b) stars with a dim fully inside the data, per million stars. ``_in_bin``: k is the
    number of stars with a run measured inside right_bin; ``_any``: k is the number of all selected
    stars. Numbers of stars: the development cells (share of the sample x sources of T015); the
    planned ones; the planned ones times measured over planned number of the development cells.
    Where the measured number enters, it is drawn again together with the completeness."""
    rows, meta = [], cells(cfg)
    for name, h in sets.items():
        if h.sum() < cfg["min_hosts"]:
            rows.append({"hosts_set": name, "hosts": int(h.sum())})
            continue
        w, measured = W[:, h], h.sum() / n_sample * total
        drawn = w.sum(1) / n_sample * total
        numbers = {"development": (measured, True)}
        for k, v in cfg["stars"].items():
            numbers[f"{k} scaled"] = (v * measured / cfg["planned_development_stars"], True)
            numbers[f"{k} as planned"] = (float(v), False)
        tr = np.broadcast_to(C["trials"][h][:, :, :, None, None], (h.sum(), *C["hits"].shape[1:4], 2))
        val, _, _, draws = ratio(C["hits"][h][..., :2], tr, w)
        years = np.array([c["star_years"] for c in meta])
        for l in range(len(cfg["levels"])):
            low = {f"{'ab'[x]}{s}": least(val[:, x, l, i] * (years if x == 0 else 1), cfg)
                   for x in range(2) for i, s in enumerate(COUNTS)}
            for c, cell in enumerate(meta):
                # limits for one star, and for a number of stars with the relative scatter of the measured one
                one = {(x, i, k, u): upper_limit(k, draws[:, c, x, l, i] * (years[c] if x == 0 else 1)
                                                 * (drawn / measured if u else 1), cfg["confidence"])
                       for x, i, k, u in np.ndindex(2, 2, cfg["k_max"] + 1, 2)}
                for label, (n, uncertain) in numbers.items():
                    r = {"hosts_set": name, "hosts": int(h.sum()), "level": cfg["levels"][l], "shape": cell["shape"],
                         "cell": cell["cell"], "depth_mag": cell["depth_mag"], "duration_d": cell["duration_d"],
                         "stars_of": label, "stars": n,
                         "least_favourable_for": " ".join(k for k, s in low.items() if c in s)}
                    for i, s in enumerate(COUNTS):
                        r[f"a_star_years{s}"] = n * val[c, 0, l, i] * years[c]
                        r[f"b_stars_x_completeness{s}"] = n * val[c, 1, l, i]
                    for x, k, i in np.ndindex(2, cfg["k_max"] + 1, 2):
                        r[f"{'ab'[x]}_limit_k{k}{COUNTS[i]}"] = 1e6 * one[x, i, k, int(uncertain)] / n
                    rows.append(r)
    return rows
