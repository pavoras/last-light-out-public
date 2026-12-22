"""T016: sample, population share, box dims planted in real visit series, limits.

Sample. Every source has the hash sha256(seed:source_id); the sample is the set with the n
smallest hashes. The hash does not depend on the file, the sky position or the data, so this is
a simple random sample without replacement: every source of all files has the same chance. One
pass over the files is enough, and only sources below a fixed hash need to be decoded.

Planted dim. Fluxes are relative to the star's median, f = 10^(-0.4 depth), and
A = 2.5 / ln 10. A visit with relative flux F, error e (of F, times A) and predicted width
w = s sqrt(e^2 + (r st)^2) (model of T008; st: typical error of one transit of the star) has the
residual z = A (1 - F) / w. Inside the dim::

    e' = e f q,   w' = s sqrt(e'^2 + (r st)^2),   F' = f - z w' / A

q is the ratio of the relative errors of one transit at G + depth and at G, taken from the
sample itself (median per bin of G, log-linear between the bins and beyond the last ones). The
residual thus keeps its size in units of the error predicted at the new brightness. Residuals
beyond ``outlier_widths`` are no noise: bright ones keep their excess flux, F' = f + F - 1, faint
ones their relative depth, F' = f F. Median G, predicted errors, level and scatter are then
computed again from the changed series, as in T015.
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


def error_ratio(curve, g, depth):
    """Relative error of a transit at G + depth over that at G."""
    x, y = curve

    def f(q):
        i = np.clip(np.searchsorted(x, q) - 1, 0, x.size - 2)
        return y[i] + (q - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    return 10.0 ** (f(np.asarray(g) + depth) - f(np.asarray(g)))


@njit(cache=True, error_model="numpy")
def plant(off, t, g, eg, ntr, med, table, edges, host, start, dur, depth, q, outlier):
    """Series of the hosts ``host`` with one box dim each: (offsets, t, g, eg, ntr)."""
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
        f = 10.0 ** (-0.4 * depth[i])
        for v in range(a, b):
            j = o[i] + v - a
            T2[j], G2[j], E2[j], N2[j] = t[v], g[v], eg[v], ntr[v]
            if not start[i] <= t[v] <= start[i] + dur[i]:
                continue
            F = 10.0 ** (-0.4 * (g[v] - med[s]))
            e = eg[v] * F
            z = T.A_MAG * (1.0 - F) / (sw * np.sqrt(e**2 + sy**2))
            e *= f * q[i]
            new = f - z * sw * np.sqrt(e**2 + sy**2) / T.A_MAG
            if z < -outlier:
                new = f + F - 1.0
            elif z > outlier or new <= 0.0:
                new = f * F
            G2[j] = med[s] - 2.5 * np.log10(new)
            E2[j] = e / new
    return o, T2, G2, E2, N2


def runs(off, t, g, eg, ntr, table, tcfg, rule, k_min):
    """(L, first, last faint visit, depth, duration) of the described run, as in T015; NaN
    without a run."""
    med, _, dm, _ = T.visit_widths(off, g, eg, ntr, table, EDGES, tcfg["min_visits"])
    p = V.visit_errors(off, dm, eg, ntr, med, table, EDGES)
    F, _, status, _ = RS.run_statistic(*V.merge(off, t, g, p, np.arange(off.size - 1)), rule)
    if not np.isin(status, V.SCORED).all():
        raise ValueError("a host is not scored")
    a = dict(zip(RS.F_NAMES, F[:, rule.k_min.tolist().index(k_min)].T))
    return a["L"], a["t_first"], a["t_last"], a["depth"], (a["t_last"] - a["t_first"] + a["t_after"] - a["t_before"]) / 2


def starts(seed, sid, durations, n, window):
    """Start times (hosts, durations, n): one uniform value in each of n equal parts of the
    range from one duration before the window to its end. The same for all depths."""
    out = np.empty((len(sid), len(durations), n))
    for i, s in enumerate(np.asarray(sid).tolist()):
        key = hashlib.sha256(f"{seed}:starts:{s}".encode()).digest()
        u = np.random.default_rng(int.from_bytes(key[:16], "big")).random((len(durations), n))
        for j, d in enumerate(durations):
            out[i, j] = window[0] - d + (np.arange(n) + u[j]) / n * (window[1] - window[0] + d)
    return out


def inject(off, vis, med, sid, curve, table, cfg, tcfg, rule):
    """Counts per host: ``trials`` (host, duration, convention) and ``hits`` (host, depth,
    duration, convention, level, [selected and overlapping, also in the right bin]);
    ``before`` (host, level): selected without a planted dim."""
    t, g, eg, ntr = (vis[k] for k in ("t", "g", "eg", "ntr"))
    D, M, lev, win = cfg["durations_d"], cfg["depths_mag"], np.array(cfg["levels"]), cfg["data_window_d"]
    if t.min() < win[0] - 2 or t.max() > win[1] + 2:       # the last visit can end after the window
        raise ValueError("visits outside the data window")
    nh, n, rb = off.size - 1, cfg["starts"], cfg["right_bin"]
    before = runs(off, t, g, eg, ntr, table, tcfg, rule, cfg["k_min"])[0][:, None] >= lev
    S = starts(cfg["seed"], sid, D, n, win)
    trials = np.empty((nh, len(D), 2), np.int64)
    hits = np.zeros((nh, len(M), len(D), 2, lev.size, 2), np.int64)
    for j, d in enumerate(D):
        s = S[:, j].ravel()
        inside = (s >= win[0]) & (s + d <= win[1])
        trials[:, j] = np.c_[np.full(nh, n), inside.reshape(nh, n).sum(1)]
        host = np.repeat(np.arange(nh), n)
        for i, m in enumerate(M):
            q = error_ratio(curve, med, m)[host]
            for a in range(0, host.size, BATCH):
                c = slice(a, a + BATCH)
                h, one = host[c], np.ones(host[c].size)
                L, first, last, depth, dur = runs(*plant(off, t, g, eg, ntr, med, table, EDGES, h, s[c], d * one,
                                                         m * one, q[c], cfg["outlier_widths"]), table, tcfg, rule, cfg["k_min"])
                ok = (L[:, None] >= lev) & ((first <= s[c] + d) & (last >= s[c]))[:, None]
                right = (depth >= rb["depth_mag"][0]) & (depth < rb["depth_mag"][1]) & \
                    (dur >= rb["duration_d"][0]) & (dur < rb["duration_d"][1])
                hit = np.stack([ok, ok & right[:, None]], -1)
                np.add.at(hits, (h, i, j, 0), hit)
                np.add.at(hits, (h[inside[c]], i, j, 1), hit[inside[c]])
    return {"trials": trials, "hits": hits, "before": before}


# ------------------------------------------------------------------ intervals
def resample(n_sample, n_hosts, n, seed):
    """(n, hosts) times each host is drawn when the whole sample is drawn again; the sum over
    the hosts over ``n_sample`` is the share of the population in that draw."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:bootstrap".encode()).digest()[:16], "big"))
    p = np.full(n_hosts + 1, 1.0 / n_sample)
    p[-1] = max(0.0, 1 - n_hosts / n_sample)
    return rng.multinomial(n_sample, p, size=n)[:, :-1]


def ratio(hits, trials, W, conf=0.95):
    """(completeness, low, high, values of the bootstrap over hosts). If no dim or every dim is
    recovered the bootstrap has no width: exact binomial interval with one trial per host."""
    k, n = hits.sum(), trials.sum()
    if n == 0:
        return math.nan, math.nan, math.nan, np.full(len(W), math.nan)
    with np.errstate(invalid="ignore"):
        x = (W @ hits) / (W @ trials)
    if k in (0, n):
        hosts = int((trials > 0).sum())
        lo, hi = binomial(hosts if k else 0, hosts, conf)
    else:
        lo, hi = np.nanquantile(x, [(1 - conf) / 2, (1 + conf) / 2]).tolist()
    return float(k / n), lo, hi, x


def host_groups(g, visits, tcfg15):
    """{label: mask}: all hosts, per range of G and per class of visits of T015."""
    ge, ve = [*tcfg15["g_edges"], 19.0], [v for v in tcfg15["visit_edges"] if v >= 32]
    out = {"all": np.ones(g.size, bool)}
    out.update({f"G{a:g}-{b:g}": (g >= a) & (g < b) for a, b in zip(ge, ge[1:])})
    for a, b in zip(ve, [*ve[1:], None]):
        out[f"n{a}-{b - 1}" if b else f"n>={a}"] = (visits >= a) & (visits < (b or np.inf))
    return out


def completeness(C, sets, groups, W, cfg):
    """Rows per host set, group, level, depth, duration and convention."""
    rows = []
    for (name, m), (label, q) in ((a, b) for a in sets.items() for b in groups.items()):
        h = m & q
        if not h.any():
            continue
        for l, i, j, c in np.ndindex(len(cfg["levels"]), len(cfg["depths_mag"]), len(cfg["durations_d"]), 2):
            tr = C["trials"][h, j, c]
            r = {"hosts_set": name, "group": label, "level": cfg["levels"][l], "depth_mag": cfg["depths_mag"][i],
                 "duration_d": cfg["durations_d"][j], "convention": CONVENTIONS[c], "hosts": int(h.sum()),
                 "dims": int(tr.sum())}
            for x, key in enumerate(("completeness", "right_bin")):
                v = ratio(C["hits"][h, i, j, c, l, x], tr, W[:, h], cfg["confidence"])
                r.update({key: v[0], f"{key}_low": v[1], f"{key}_high": v[2]})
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
    x = math.log((k + 3) / E[E > 0].mean())
    lo, hi = x - 5, x + 5
    while f(hi) > 0:
        hi += 5
    return math.exp(optimize.brentq(f, lo, hi, xtol=1e-10))


def limits(C, sets, W, n_sample, total, cfg):
    """Rows per host set, level, depth, duration and number of stars: N x completeness and the
    limits for k = 0 .. k_max. (a) dims per million star-years, exposure N x completeness over all
    starts x (T + duration); (b) stars with a dim fully inside the data, per million stars. For the
    development cells the number of stars is drawn again together with the completeness."""
    span, rows = cfg["data_window_d"][1] - cfg["data_window_d"][0], []
    for name, h in sets.items():
        if not h.any():
            continue
        numbers = {"development": (h.sum() / n_sample * total, W[:, h].sum(1) / n_sample * total),
                   **{k: (float(v), float(v)) for k, v in cfg["stars"].items()}}
        for l, i, j in np.ndindex(len(cfg["levels"]), len(cfg["depths_mag"]), len(cfg["durations_d"])):
            val = [ratio(C["hits"][h, i, j, c, l, 0], C["trials"][h, j, c], W[:, h]) for c in (0, 1)]
            for label, (n, draws) in numbers.items():
                years = (span + cfg["durations_d"][j]) / YEAR
                r = {"hosts_set": name, "level": cfg["levels"][l], "depth_mag": cfg["depths_mag"][i],
                     "duration_d": cfg["durations_d"][j], "stars_of": label, "stars": n,
                     "a_stars_x_completeness": n * val[0][0], "a_star_years": n * val[0][0] * years,
                     "b_stars_x_completeness": n * val[1][0]}
                for k in range(cfg["k_max"] + 1):
                    r[f"a_limit_k{k}"] = 1e6 * upper_limit(k, draws * val[0][3] * years, cfg["confidence"])
                for k in range(cfg["k_max"] + 1):
                    r[f"b_limit_k{k}"] = 1e6 * upper_limit(k, draws * val[1][3], cfg["confidence"])
                rows.append(r)
    return rows
