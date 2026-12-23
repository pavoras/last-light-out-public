"""T021: colour of a run and shared epochs as vetoes.

Colour. c is the mean depth in BP and RP over the run divided by the mean depth in G at the same
visits. The run is the described run of the run statistic, from its first to its last faint visit;
all visits in it count that have BP or RP. The depth in G refers to the level of the run, the depth
in a band to the median of the star's visits outside the run in that band. Every band visit has the
weight n / u: n its transits, u the variance of one transit of the band outside the run. The weights
do not depend on the measured value, as those from the quoted errors would, and they are the same
above and below the line, so that c does not depend on which visits have BP or RP if the depths in
the bands are proportional.

The quoted errors of BP and RP are too small (T008). They are multiplied by the star's own scatter
in the band outside the run, in units of the quoted errors, 1 at least. The error of c holds the
visits, the level of the band and the depth in G. The scatter comes from a median of few visits,
whose efficiency is 37 %: the bound uses Student's t with 0.37 (visits outside - 1) degrees of
freedom, combined over the bands after Welch.

A band without a visit in the run or with too few outside is not used; without a band there is no
bound and no veto.

Shared epochs. The numbers of the reference stars are taken once per visit of a host, from the
series without a planted dim, with the visit itself as the tested event (T013 leaves out the time of the
whole run when it judges how quiet a reference star is; the run is not known here). The judgement of
T013 compares the median shift of the references with the depth of the visit; that part is made with
the depth the visit has with the dim.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import stats

from . import epochindex, runstat as RS, t013 as U
from .detect_kernels import _cn_of

MAD_EFFICIENCY = 0.37
_NB = dict(cache=True, error_model="numpy")


# ------------------------------------------------------------------ colour
def scatter_factor(off, m, e, cn):
    """Scatter of every star in units of its errors, 1 at least and without a visit."""
    out = np.ones(off.size - 1)
    for i, (a, b) in enumerate(zip(off, off[1:])):
        if b - a > 1:
            out[i] = max(1.0, 1.4826 * np.median(np.abs(m[a:b] - np.median(m[a:b])) / e[a:b]) / _cn_of(cn, b - a))
    return out


@njit(**_NB)
def _band(t, g, m, e, n, first, last, least, cn, w):
    """(numerator, denominator, variance, degrees of freedom, visits in the run) of one band of one
    star; the visits of the run get their weight added in ``w``."""
    ok = np.isfinite(m)
    inside = ok & (t >= first) & (t <= last)
    outside = ok & ((t < first) | (t > last))
    k, o = inside.sum(), outside.sum()
    if k == 0 or o < least:
        return 0.0, 0.0, 0.0, 0.0, k
    base = np.median(m[outside])
    s = max(1.0, 1.4826 * np.median(np.abs(m[outside] - base) / e[outside]) / _cn_of(cn, o))
    u = np.median(n[outside] * e[outside] ** 2) * s**2
    top = bottom = var = total = 0.0
    for v in np.flatnonzero(inside):
        q = n[v] / u
        top += q * (m[v] - base)
        bottom += q * g[v]
        var += (q * s * e[v]) ** 2
        total += q
        w[v] += q
    var += total**2 * 0.5 * np.pi * np.median(e[outside] ** 2) * s**2 / o
    return top, bottom, var, MAD_EFFICIENCY * (o - 1), k


@njit(**_NB)
def _colour(off, t, x, p, level, s, first, last, bands, least, cn):
    """(c, its error, degrees of freedom, band visits in the run) per series; NaN without a band."""
    N = off.size - 1
    out = np.full((N, 4), np.nan)
    for i in range(N):
        if not np.isfinite(level[i]):
            continue
        a, b = off[i], off[i + 1]
        g, w = x[a:b] - level[i], np.zeros(b - a)
        top = bottom = var = low = 0.0
        visits = 0
        for m, e, n in bands:
            r = _band(t[a:b], g, m[a:b], e[a:b], n[a:b], first[i], last[i], least, cn, w)
            visits += r[4]
            if r[3] > 0:
                top += r[0]
                bottom += r[1]
                var += r[2]
                low += r[2] ** 2 / r[3]
        out[i, 3] = visits
        if not bottom > 0:
            continue
        c = top / bottom
        own = (c * s[i]) ** 2 * (w**2 * p[a:b] ** 2).sum()
        out[i, 0], out[i, 1], out[i, 2] = c, np.sqrt(var + own) / bottom, var**2 / low
    return out


def colour(series, run, bands, least, cn, conf=0.95):
    """(c, upper bound, band visits in the run, BP and RP counted separately) per series. ``series``:
    (offsets, t, x, p) as given to the run statistic, ``run``: its described run by name, ``bands``:
    (magnitude, error, transits) of BP and RP on the visits of ``series``, NaN where a band is missing."""
    bands = tuple(tuple(np.ascontiguousarray(a, float) for a in b) for b in bands)
    r = _colour(*series, *(run[k] for k in ("level", "s", "t_first", "t_last")), bands, least, cn)
    return r[:, 0], r[:, 0] + stats.t.ppf(conf, r[:, 2]) * r[:, 1], np.nan_to_num(r[:, 3]).astype(int)


# ------------------------------------------------------------------ shared epochs
def references(S, s, cfg):
    """(testable, many of the references faint, their median shift, their number) per usable visit."""
    t = S.t[S.visits(s)]
    out = [[], [], [], []]
    for v in t:
        r = next(zip(*epochindex.test(S.index, s, np.array([v]), v, v, cfg)))
        testable, many = U.judge(r, np.inf, cfg)[:2]
        for a, b in zip(out, (testable, many, r[3], r[0])):
            a.append(b)
    return tuple(np.array(a, k) for a, k in zip(out, (bool, bool, float, np.int64)))


def shared_visits(series, run, median, refs, rule, shift_share):
    """Mask of the faint visits (as in T015) of every series that are shared. ``refs``: (testable,
    many, shift) on the visits of ``series``."""
    off, _, x, p = series
    n = np.diff(off)
    d = x - np.repeat(run["level"], n)
    with np.errstate(invalid="ignore"):
        faint = (d >= rule.faint_mag) & (d / (np.repeat(run["s"], n) * p) >= rule.l_min)
        return faint & refs[0] & (refs[1] | (refs[2] >= shift_share * (x - np.repeat(median, n))))


def without(series, drop, rule, k_min):
    """(L, faint visits outside the run) of the series without the visits ``drop``; L is NaN without a run."""
    off, t, x, p = series
    n = np.r_[0, np.cumsum(~drop)]
    F, I = RS.run_statistic(n[off], t[~drop], x[~drop], p[~drop], rule)[:2]
    k = rule.k_min.tolist().index(k_min)
    return F[:, k, RS.F_NAMES.index("L")], I[:, k, RS.I_NAMES.index("n_faint_out")]
