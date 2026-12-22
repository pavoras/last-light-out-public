"""Run statistic: the largest significance level at which a star has a run of faint visits.

Notation: ``x`` magnitude (+ = fainter) and ``p`` predicted error of the ``n`` usable visits
in time order; a pair (i, j) is the first and the last visit of a possible run.

For every pair, from the visits OUTSIDE it (at least ``min_outside`` and
``min_outside_frac * n``)::

    b = median(x),   s = max(s_min, 1.4826 * median(|x - b| / p) / c(n_out))
    r_v = (x_v - b) / (s p_v)   if x_v - b >= faint_mag, else -inf

Visit v is faint at level L if r_v >= L. The pair is a run at L if its two ends are faint, it
holds at least ``k_min`` faint and at most ``max_other`` other visits, and there are at least
``n_side`` visits on each side of it of which the ``n_side`` nearest are not faint.

b and s do not depend on L, so the levels at which a pair is a run form one interval,
(largest r of the nearest outside visits, r of the weakest visit the run needs]. The
statistic of the star, ``L``, is the largest upper end of a non-empty interval, if it is at
least ``l_min``. It is exact; a grid of levels would only round it down and could miss
intervals shorter than its step. A run at L need not be one at a lower level, where a nearest
visit may become faint: L answers "at which highest level is there a run", not "is there a run
at all levels below".

The pair that reaches L is often a part of the event only: where all visits of a dim are far
above ``l_min``, L is highest for a few of them whose neighbours are slightly less faint. The
run that is described is therefore the longest pair (most visits; then larger upper end; then
earlier) that contains the pair of L and is a run at any level >= ``l_min``; ``L_run`` is its
own upper end. In the description "faint" means r >= ``l_min`` with the b and s of this pair.

Threads: none; the caller parallelises over blocks of stars.
"""
from __future__ import annotations

import json
import os
from typing import NamedTuple

import numpy as np
from numba import njit

from .detect_kernels import _cn_of, _max_len, _median_inplace
from .detect_post import _median_sorted

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "experiments", "S3", "config.json")

TOO_FEW = 1                # fewer than min_visits usable visits
BAD_NOISE = 2              # a visit with time and magnitude has no finite, positive error
NO_RUN = 3                 # scored, no run at any level >= l_min
RUN = 4                    # scored, a run for the smallest k_min at least
UNSORTED = 5               # times decrease

# per star and k_min; NaN and -1 without a run. t_before, t_after: nearest visits outside the
# run that are not faint, NaN if there is none
F_NAMES = ("L", "L_run", "t_first", "t_last", "t_before", "t_after", "depth", "level", "s")
I_NAMES = ("n_faint_in", "n_other_in", "n_faint_out")

_NB = dict(nogil=True, cache=True, fastmath=False, error_model="numpy")


class Rule(NamedTuple):
    k_min: np.ndarray
    l_min: float
    faint_mag: float
    max_other: int
    n_side: int
    min_visits: int
    min_outside: int
    min_outside_frac: float
    s_min: float
    cn: np.ndarray


def load_rule(path=CONFIG_PATH) -> Rule:
    from .vproduct import load_cn
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    c = {k: v for k, v in cfg["run"].items() if not k.startswith("_")}
    k_min = np.array(c.pop("k_min"), np.int64)
    if k_min.min() < 2 or c["n_side"] < 1 or c["l_min"] <= 0 or \
            c["min_visits"] < c["min_outside"] + k_min.max():
        raise ValueError("run rule: k_min >= 2, n_side >= 1, l_min > 0 and "
                         "min_visits >= min_outside + max(k_min) are required")
    cn = load_cn(os.path.join(os.path.dirname(path), cfg["cn_table"]))
    return Rule(k_min=k_min, cn=np.ascontiguousarray(cn, np.float64), **c)


@njit(**_NB)
def _pair(i, j, k, n, X, P, XS, ORD, q, TMP):
    """(upper end of the levels at which (i, j) is a run, b, s); -inf if there is none
    >= l_min."""
    none = (-np.inf, 0.0, 0.0)
    m = j - i + 1
    nout = n - m
    allow = min(q.max_other, m - k)        # visits inside that need not be faint
    # the median of the outside is at least this order statistic of all visits
    b = XS[(nout - 1) // 2]
    if X[i] - b < q.faint_mag or X[j] - b < q.faint_mag:
        return none
    miss = 0
    for v in range(i + 1, j):
        miss += X[v] - b < q.faint_mag
        if miss > allow:
            return none
    c = 0
    for u in range(n):
        TMP[c] = XS[u]
        c += (ORD[u] < i) | (ORD[u] > j)
    b = _median_sorted(TMP, nout)
    miss = 0                               # the same with b, and with s at its minimum
    for v in range(i, j + 1):
        d = X[v] - b
        if d < q.faint_mag or d / (q.s_min * P[v]) < q.l_min:
            miss += 1
            if miss > allow or v == i or v == j:
                return none
    c = 0
    for v in range(n):
        if v < i or v > j:
            TMP[c] = abs(X[v] - b) / P[v]
            c += 1
    s = max(q.s_min, 1.4826 * _median_inplace(TMP, nout) / _cn_of(q.cn, nout))
    for v in range(i, j + 1):
        d = X[v] - b
        TMP[v - i] = d / (s * P[v]) if d >= q.faint_mag else -np.inf
    top = min(TMP[0], TMP[m - 1])
    TMP[:m].sort()
    top = min(top, TMP[allow])
    if top < q.l_min:
        return none
    for h in range(1, q.n_side + 1):
        for v in (i - h, j + h):
            d = X[v] - b
            if d >= q.faint_mag and d / (s * P[v]) >= top:
                return none
    return top, b, s


@njit(**_NB)
def _describe(i, j, n, T, X, P, b, s, q, TMP, Fo, Io):
    nin = nout = 0
    before = after = np.nan
    for v in range(n):
        d = X[v] - b
        faint = d >= q.faint_mag and d / (s * P[v]) >= q.l_min
        if i <= v <= j:
            if faint:
                TMP[nin] = d
                nin += 1
        elif faint:
            nout += 1
        elif v < i:
            before = T[v]
        elif np.isnan(after):
            after = T[v]
    Fo[2] = T[i]
    Fo[3] = T[j]
    Fo[4] = before
    Fo[5] = after
    Fo[6] = _median_inplace(TMP, nin)
    Fo[7] = b
    Fo[8] = s
    Io[0] = nin
    Io[1] = j - i + 1 - nin
    Io[2] = nout


@njit(**_NB)
def _star(nall, t, x, p, q, S, ORD, Fo, Io):
    """(status, number of usable visits) of one star."""
    T = S[0]
    X = S[1]
    P = S[2]
    XS = S[3]
    TMP = S[4]
    n = 0
    bad = False
    prev = -np.inf
    for v in range(nall):
        if not np.isfinite(t[v]):
            continue
        if t[v] < prev:
            return UNSORTED, 0
        prev = t[v]
        if np.isfinite(x[v]):
            bad |= not (np.isfinite(p[v]) and p[v] > 0.0)
            T[n] = t[v]
            X[n] = x[v]
            P[n] = p[v]
            n += 1
    if bad:
        return BAD_NOISE, n
    if n < q.min_visits:
        return TOO_FEW, n
    for v in range(n):
        u = v
        while u > 0 and XS[u - 1] > X[v]:
            XS[u] = XS[u - 1]
            ORD[u] = ORD[u - 1]
            u -= 1
        XS[u] = X[v]
        ORD[u] = v
    mmax = min(n - q.min_outside, int(np.floor(n - q.min_outside_frac * n)))
    end = n - q.n_side                     # the last visit of a run lies before this one
    # no median of an outside lies below this value: a visit less faint than this against it
    # cannot end a run
    low = XS[(n - mmax - 1) // 2]
    status = NO_RUN
    for c in range(q.k_min.size):
        k = q.k_min[c]
        best = -np.inf
        i0 = j0 = 0
        for i in range(q.n_side, end - k + 1):
            if X[i] - low < q.faint_mag:
                continue
            for j in range(i + k - 1, min(end, i + mmax)):
                if X[j] - low < q.faint_mag:
                    continue
                top = _pair(i, j, k, n, X, P, XS, ORD, q, TMP)[0]
                if top > best or (top == best and top > 0.0 and j - i > j0 - i0):
                    best = top
                    i0 = i
                    j0 = j
        if best == -np.inf:
            continue
        status = RUN
        w = (-np.inf, 0.0, 0.0)
        i1 = j1 = 0
        for m in range(mmax, j0 - i0, -1):
            for i in range(max(q.n_side, j0 - m + 1), min(i0, end - m) + 1):
                r = _pair(i, i + m - 1, k, n, X, P, XS, ORD, q, TMP)
                if r[0] > w[0]:
                    w = r
                    i1 = i
                    j1 = i + m - 1
            if w[0] > 0.0:
                break
        Fo[c, 0] = best
        Fo[c, 1] = w[0]
        _describe(i1, j1, n, T, X, P, w[1], w[2], q, TMP, Fo[c], Io[c])
    return status, n


@njit(**_NB)
def _all(off, t, x, p, q, F, I, status, nvis):
    maxn = _max_len(off)
    S = np.empty((5, maxn))
    ORD = np.empty(maxn, np.int64)
    F[:] = np.nan
    I[:] = -1
    for s in range(off.size - 1):
        a = off[s]
        b = off[s + 1]
        status[s], nvis[s] = _star(b - a, t[a:b], x[a:b], p[a:b], q, S, ORD, F[s], I[s])


def run_statistic(off, t, x, p, rule: Rule):
    """Run statistic of all stars.

    ``off`` (n_star + 1) offsets into the visit arrays ``t`` (days, not decreasing within a
    star; the input order decides between equal times), ``x`` (mag; NaN = no visit) and
    ``p`` (predicted error, mag, noise model applied). Returns ``F`` (n_star, n_k, F_NAMES)
    float64, ``I`` (n_star, n_k, I_NAMES) int32, ``status`` and the number of usable visits
    per star (0 for unsorted times)."""
    off = np.ascontiguousarray(off, np.int64)
    t, x, p = (np.ascontiguousarray(a, np.float64) for a in (t, x, p))
    if off.size < 1 or off[0] != 0 or np.any(np.diff(off) < 0) or \
            not off[-1] == t.size == x.size == p.size:
        raise ValueError("offsets and visit arrays do not match")
    n = off.size - 1
    F = np.empty((n, rule.k_min.size, len(F_NAMES)))
    I = np.empty((n, rule.k_min.size, len(I_NAMES)), np.int32)
    status = np.empty(n, np.int8)
    nvis = np.empty(n, np.int32)
    _all(off, t, x, p, rule, F, I, status, nvis)
    return F, I, status, nvis
