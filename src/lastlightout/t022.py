"""T022: residuals of a star in random order, at unchanged times.

Input are the merged usable visits of T015: magnitude x and predicted error p, with (x - m) / p = z, the
deviation from the star's median m in widths of T008. The width is one of fluxes relative to the median,
F = 10^(-0.4 (x - m)), so that with A = 2.5 / ln 10::

    z = A (1 - F) / w,        w = p A (1 - F) / (x - m)

w hardly depends on the deviation of the visit and is what stays at its place. A residual z put on a visit of
width w gives F' = 1 - z w / A, and from it magnitude and p as in T015. The old order returns the old series.
F' is not let below ``min_flux`` (a deep eclipse on a visit of low precision); such visits are counted.

Order. A block is a longest chain of visits whose distance to the visit before is below ``block_gap_d``. The
blocks are put in random order, the visits within a block keep theirs, and the resulting sequence of residuals is
laid on the visits from the first to the last. Blocks have unequal lengths, so a block need not fall on a group of
visits: it can start within one and reach over a gap into the next. With ``single`` every visit is a block.
"""
from __future__ import annotations

import hashlib

import numpy as np
from numba import njit
from scipy import stats

from . import runstat as RS
from .t012 import A_MAG

MODES = ("blocks", "single")
_NB = dict(cache=True, error_model="numpy")


def seeds(seed, mode, sid):
    """One 64-bit seed per star; does not depend on the other stars or on the division into parts."""
    return np.array([int.from_bytes(hashlib.sha256(f"{seed}:{mode}:{s}".encode()).digest()[:8], "big")
                     for s in np.asarray(sid).tolist()], np.uint64)


@njit(**_NB)
def residuals(off, x, p):
    """(median per star, z, w) per visit."""
    med, z, w = np.empty(off.size - 1), np.empty(x.size), np.empty(x.size)
    for s in range(off.size - 1):
        a, b = off[s], off[s + 1]
        med[s] = np.median(x[a:b])
        for i in range(a, b):
            d = x[i] - med[s]
            z[i] = d / p[i]
            w[i] = p[i] * A_MAG * (1.0 - 10.0 ** (-0.4 * d)) / d if abs(d) > 1e-9 else p[i]
    return med, z, w


@njit(**_NB)
def blocks(off, t, gap):
    """Number of blocks per star."""
    n = np.empty(off.size - 1, np.int64)
    for s in range(off.size - 1):
        n[s] = 1 + (np.diff(t[off[s]:off[s + 1]]) >= gap).sum()
    return n


@njit(**_NB)
def _next(state):
    """splitmix64: (state, random number)."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    u = state
    u = (u ^ (u >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    u = (u ^ (u >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, u ^ (u >> np.uint64(31))


@njit(**_NB)
def shuffled(off, t, med, z, w, seed, repeats, gap, min_flux):
    """``repeats`` series of every star, star after star: (offsets, t, x, p, in the old order, visits at the least
    flux per series). ``gap``: 0 for single visits."""
    n = np.diff(off)
    m = n.size * repeats
    o = np.zeros(m + 1, np.int64)
    size = (n * repeats).sum()
    T, X, P = np.empty(size), np.empty(size), np.empty(size)
    same, low = np.zeros(m, np.bool_), np.zeros(m, np.int64)
    q = k = 0
    for s in range(n.size):
        a, b = off[s], off[s + 1]
        first = np.empty(n[s] + 1, np.int64)
        nb = 0
        for i in range(a, b):
            if i == a or t[i] - t[i - 1] >= gap:
                first[nb] = i
                nb += 1
        first[nb] = b
        state = seed[s]
        for _ in range(repeats):
            order = np.arange(nb)
            for i in range(nb - 1, 0, -1):
                state, u = _next(state)
                j = np.int64(u % np.uint64(i + 1))
                order[i], order[j] = order[j], order[i]
            same[q] = True
            v = a
            for i in range(nb):
                same[q] &= order[i] == i
                for j in range(first[order[i]], first[order[i] + 1]):
                    F = 1.0 - z[j] * w[v] / A_MAG
                    if F < min_flux:
                        F = min_flux
                        low[q] += 1
                    d = -2.5 * np.log10(F)
                    T[k], X[k] = t[v], med[s] + d
                    P[k] = w[v] * (d / (A_MAG * (1.0 - F)) if abs(d) > 1e-9 else 1.0)
                    k += 1
                    v += 1
            q += 1
            o[q] = k
    return o, T, X, P, same, low


@njit(**_NB)
def faint_visits(off, x, p, l_min, faint_mag, s_min, cn, min_outside, min_outside_frac):
    """Two counts per star. First, that of T019: visits faint against the median of all visits, errors widened by the
    scatter of all visits. Second, the largest m for which the m faintest visits (by z) are all faint against level
    and scatter of the others, as in a run: it finds visits that hide in the scatter they cause. At least 8 visits
    and a quarter (rule of the run statistic) stay outside."""
    N = np.zeros((off.size - 1, 2), np.int64)
    for s in range(off.size - 1):
        X, P = x[off[s]:off[s + 1]], p[off[s]:off[s + 1]]
        n = X.size
        d = X - np.median(X)
        w = max(s_min, 1.4826 * np.median(np.abs(d) / P) / RS._cn_of(cn, n))
        N[s, 0] = ((d >= faint_mag) & (d / (w * P) >= l_min)).sum()
        order = np.argsort(-d / P)
        X, P = X[order], P[order]
        for m in range(1, n):
            if n - m < max(min_outside, min_outside_frac * n):
                break
            b = np.median(X[m:])
            w = max(s_min, 1.4826 * np.median(np.abs(X[m:] - b) / P[m:]) / RS._cn_of(cn, n - m))
            e = X[:m] - b
            if ((e >= faint_mag) & (e / (w * P[:m]) >= l_min)).all():
                N[s, 1] = m
    return N


def select(off, t, x, p, rule, k_min, levels, max_faint_out):
    """(series, level, 2): selected without and with the rule on faint visits outside the run."""
    F, I = RS.run_statistic(off, t, x, p, rule)[:2]
    k = rule.k_min.tolist().index(k_min)
    hit = F[:, k, RS.F_NAMES.index("L")][:, None] >= np.asarray(levels)
    return np.stack([hit, hit & (I[:, k, RS.I_NAMES.index("n_faint_out")] <= max_faint_out)[:, None]], -1)


def count(off, t, x, p, seed, repeats, gap, min_flux, rule, k_min, levels, max_faint_out, batch):
    """Per star: selected series (star, level, 2), series in the old order, visits at the least flux."""
    n = off.size - 1
    hits, same, low = np.zeros((n, len(levels), 2), np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    med, z, w = residuals(off, x, p)
    each = max(1, batch // repeats)
    for a in range(0, n, each):
        b = min(n, a + each)
        v = slice(off[a], off[b])
        o, *S, eq, lo = shuffled(off[a:b + 1] - off[a], t[v], med[a:b], z[v], w[v], seed[a:b], repeats, gap, min_flux)
        hits[a:b] = select(o, *S, rule, k_min, levels, max_faint_out).reshape(b - a, repeats, len(levels), 2).sum(1)
        same[a:b], low[a:b] = eq.reshape(-1, repeats).sum(1), lo.reshape(-1, repeats).sum(1)
    return hits, same, low


def rate(hits, repeats, draws, rng, conf=0.95):
    """Selected series per million of the stars with ``hits`` (series per star): the exact Poisson interval of the
    series, and the interval of a bootstrap over the stars (none without a selected series), which holds for other
    stars of the same kind. Resampling many stars of which few have hits: Poisson weights of mean 1."""
    n, k, own, a = hits.size * repeats, int(hits.sum()), hits[hits > 0], (1 - conf) / 2
    out = {"stars": int(hits.size), "series": int(n), "selected": k, "stars_selected": int(own.size)}
    if n:
        f = 1e6 / n
        out.update(per_million=k * f, low=(stats.gamma.ppf(a, k) if k else 0.0) * f, high=stats.gamma.ppf(1 - a, k + 1) * f)
        if k:
            lo, hi = np.quantile(rng.poisson(1.0, (draws, own.size)) @ own, [a, 1 - a]) * f
            out.update(low_stars=lo, high_stars=hi)
    return out
