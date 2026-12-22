"""Run statistic: the largest significance level at which a star has a run of faint visits.

Notation: ``x`` magnitude (+ = fainter) and ``p`` predicted error of the ``n`` usable visits
in time order; a pair (i, j) is the first and the last visit of a possible run.

For every pair, from the visits OUTSIDE it (at least ``min_outside`` and
``min_outside_frac * n``)::

    b = median(x),   s = max(s_min, 1.4826 * median(|x - b| / p) / c(n_out))
    r_v = (x_v - b) / (s p_v)   if x_v - b >= faint_mag, else -inf

Visits that could not show the dim are ignored. Let d be the median of x_v - b over the visits
of the pair with r_v >= ``normal_level`` (none: no run). A visit is informative if
normal_level * s * p_v <= d. The others take part in b and s only: for this pair they are
neither faint nor other visits, neither ends nor neighbours.

An informative visit is faint at level L if r_v >= L, and normal if r_v < ``normal_level``,
whatever L is. The pair is a run at L if its two ends are faint, it holds f >= ``k_min`` faint
and at most max(``max_other``, floor(f / ``faint_per_other``)) other informative visits, and
there are at least ``n_side`` informative visits on each side of it, the nearest ``n_side`` of
them normal. All levels, that of the neighbours included, are in units of the predicted error
times s: in a star with a scatter twice the predicted one, a neighbour is normal up to
2 * normal_level predicted errors.

b, s, d and the normal visits do not depend on L, so a pair is a run at every level up to r of
the weakest visit it needs. The statistic of the star, ``L``, is the largest of these values
over all pairs, if it is at least ``l_min``; it is exact, no grid of levels is needed.

The pair that reaches L can be a part of the event only. The run that is described is
therefore the longest pair (most visits; then larger upper level; then earlier) that contains
the pair of L and is a run at ``l_min``; ``L_run`` is its own upper level. In the description
"faint" means informative and r >= ``l_min``, with the b, s and d of this pair.

Labels of the described run, no conditions: ``level_all`` and ``s_all`` are b and s from ALL
visits of the star; ``L_all`` is the highest level at which the informative visits of the run
meet the conditions on ends and numbers against them (0 if none; neighbours not judged).
``n_groups`` counts the groups of faint visits in the run separated by more than
``group_gap_d``; ``max_gap`` is the longest time between consecutive faint visits.
``ignored_depth`` is the mean of x_v - b over the visits inside the run that are not informative,
weighted with 1 / (s p_v)^2, and ``ignored_error`` its error, (sum of 1 / (s p_v)^2)^(-1/2);
NaN if there are none.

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
NO_RUN = 3                 # scored, no run at l_min
RUN = 4                    # scored, a run for the smallest k_min at least
UNSORTED = 5               # times decrease
EQUAL_TIMES = 6            # usable visits with equal times: to be merged by the caller

# per star and k_min; NaN and -1 without a run. t_before, t_after: nearest visits outside the
# run that are informative and not faint, NaN if there is none; n_ignored_in: visits inside
# that are not informative
F_NAMES = ("L", "L_run", "t_first", "t_last", "t_before", "t_after", "depth", "level", "s",
           "level_all", "s_all", "L_all", "max_gap", "ignored_depth", "ignored_error")
I_NAMES = ("n_faint_in", "n_other_in", "n_faint_out", "n_ignored_in", "n_groups")

_NB = dict(nogil=True, cache=True, fastmath=False, error_model="numpy")


class Rule(NamedTuple):
    k_min: np.ndarray
    l_min: float
    normal_level: float
    faint_mag: float
    max_other: int
    faint_per_other: int
    n_side: int
    min_visits: int
    min_outside: int
    min_outside_frac: float
    s_min: float
    group_gap_d: float
    cn: np.ndarray


def load_rule(path=CONFIG_PATH) -> Rule:
    from .vproduct import load_cn
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    c = {k: v for k, v in cfg["run"].items() if not k.startswith("_")}
    k_min = np.array(c.pop("k_min"), np.int64)
    if k_min.min() < 2 or min(c["n_side"], c["faint_per_other"]) < 1 or min(c["l_min"], c["normal_level"]) <= 0 or \
            c["min_visits"] < c["min_outside"] + k_min.max():
        raise ValueError("run rule: k_min >= 2, n_side and faint_per_other >= 1, levels > 0 and "
                         "min_visits >= min_outside + max(k_min) are required")
    cn = load_cn(os.path.join(os.path.dirname(path), cfg["cn_table"]))
    return Rule(k_min=k_min, cn=np.ascontiguousarray(cn, np.float64), **c)


@njit(**_NB)
def _scatter(i, j, n, X, P, b, q, TMP):
    """s of the visits outside i..j about the level b."""
    c = 0
    for v in range(n):
        if v < i or v > j:
            TMP[c] = abs(X[v] - b) / P[v]
            c += 1
    return max(q.s_min, 1.4826 * _median_inplace(TMP, c) / _cn_of(q.cn, c))


@njit(**_NB)
def _top(i, j, k, X, P, b, s, pmax, q, TMP):
    """Highest level at which the visits i..j with error <= pmax meet the conditions on ends
    and numbers against level b and scatter s; -inf if there is none."""
    m = 0
    end = np.inf
    for v in range(i, j + 1):
        if P[v] > pmax:
            if v == i or v == j:
                return -np.inf
            continue
        d = X[v] - b
        r = d / (s * P[v]) if d >= q.faint_mag else -np.inf
        if v == i or v == j:
            end = min(end, r)
        TMP[m] = r
        m += 1
    if m < k:
        return -np.inf
    f = k                                  # least number of faint visits
    while m - f > max(q.max_other, f // q.faint_per_other):
        f += 1
    TMP[:m].sort()
    return min(end, TMP[m - f])


@njit(**_NB)
def _pair(i, j, k, lim, n, X, P, XS, ORD, q, TMP):
    """(highest level at which (i, j) is a run, b, s, largest informative error); -inf if the
    level is below ``lim`` >= l_min or there is none."""
    none = (-np.inf, 0.0, 0.0, 0.0)
    nout = n - (j - i + 1)
    # the median of the outside is at least this order statistic of all visits; with it and
    # the least s, r of every visit is bounded from above
    b = XS[(nout - 1) // 2]
    for v in (i, j):
        if X[v] - b < q.faint_mag or (X[v] - b) / (q.s_min * P[v]) < lim:
            return none
    c = 0
    for v in range(i, j + 1):
        c += X[v] - b >= q.faint_mag and (X[v] - b) / (q.s_min * P[v]) >= lim
    if c < k:
        return none
    c = 0
    for u in range(n):
        TMP[c] = XS[u]
        c += (ORD[u] < i) | (ORD[u] > j)
    b = _median_sorted(TMP, nout)
    for v in (i, j):
        if X[v] - b < q.faint_mag or (X[v] - b) / (q.s_min * P[v]) < lim:
            return none
    s = _scatter(i, j, n, X, P, b, q, TMP)
    c = 0
    for v in range(i, j + 1):
        d = X[v] - b
        if d >= q.faint_mag and d / (s * P[v]) >= q.normal_level:
            TMP[c] = d
            c += 1
    if c == 0:
        return none
    d = _median_inplace(TMP, c)
    pmax = 0.0
    for v in range(n):
        if q.normal_level * s * P[v] <= d:
            pmax = max(pmax, P[v])
    top = _top(i, j, k, X, P, b, s, pmax, q, TMP)
    if top < lim:
        return none
    for step in (-1, 1):
        v = i if step < 0 else j
        c = 0
        while c < q.n_side:
            v += step
            if v < 0 or v == n:
                return none
            if P[v] > pmax:
                continue
            d = X[v] - b
            if d >= q.faint_mag and d / (s * P[v]) >= q.normal_level:
                return none
            c += 1
    return top, b, s, pmax


@njit(**_NB)
def _describe(i, j, k, n, T, X, P, XS, run, q, TMP, Fo, Io):
    top, b, s, pmax = run
    nin = nother = nout = 0
    groups = 1
    gap = 0.0
    last = T[i]
    before = after = np.nan
    w = wd = 0.0
    for v in range(n):
        if P[v] > pmax:
            if i <= v <= j:
                u = 1.0 / (s * P[v]) ** 2
                w += u
                wd += u * (X[v] - b)
            continue
        d = X[v] - b
        faint = d >= q.faint_mag and d / (s * P[v]) >= q.l_min
        if i <= v <= j:
            if faint:
                TMP[nin] = d
                nin += 1
                gap = max(gap, T[v] - last)
                groups += T[v] - last > q.group_gap_d
                last = T[v]
            else:
                nother += 1
        elif faint:
            nout += 1
        elif v < i:
            before = T[v]
        elif np.isnan(after):
            after = T[v]
    Fo[1] = top
    Fo[2] = T[i]
    Fo[3] = T[j]
    Fo[4] = before
    Fo[5] = after
    Fo[6] = _median_inplace(TMP, nin)
    Fo[7] = b
    Fo[8] = s
    ball = _median_sorted(XS, n)
    sall = _scatter(n, n, n, X, P, ball, q, TMP)
    Fo[9] = ball
    Fo[10] = sall
    Fo[11] = max(0.0, _top(i, j, k, X, P, ball, sall, pmax, q, TMP))
    Fo[12] = gap
    if w > 0.0:
        Fo[13] = wd / w
        Fo[14] = 1.0 / np.sqrt(w)
    Io[0] = nin
    Io[1] = nother
    Io[2] = nout
    Io[3] = j - i + 1 - nin - nother
    Io[4] = groups


@njit(**_NB)
def _star(nall, t, x, p, q, S, ORD, Fo, Io):
    """(status, number of usable visits) of one star."""
    T = S[0]
    X = S[1]
    P = S[2]
    XS = S[3]
    TMP = S[4]
    n = 0
    bad = equal = False
    prev = -np.inf
    for v in range(nall):
        if not np.isfinite(t[v]):
            continue
        if t[v] < prev:
            return UNSORTED, 0
        prev = t[v]
        if np.isfinite(x[v]):
            bad |= not (np.isfinite(p[v]) and p[v] > 0.0)
            equal |= n > 0 and T[n - 1] == t[v]
            T[n] = t[v]
            X[n] = x[v]
            P[n] = p[v]
            n += 1
    if equal:
        return EQUAL_TIMES, n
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
    # no median of an outside lies below this value: a visit that is not faint against it
    # cannot end a run
    low = XS[(n - mmax - 1) // 2]
    status = NO_RUN
    for c in range(q.k_min.size):
        k = q.k_min[c]
        best = -np.inf
        i0 = j0 = 0
        for i in range(q.n_side, end - k + 1):
            if X[i] - low < q.faint_mag or (X[i] - low) / (q.s_min * P[i]) < q.l_min:
                continue
            for j in range(i + k - 1, min(end, i + mmax)):
                if X[j] - low < q.faint_mag or (X[j] - low) / (q.s_min * P[j]) < q.l_min:
                    continue
                top = _pair(i, j, k, max(best, q.l_min), n, X, P, XS, ORD, q, TMP)[0]
                if top > best or (top == best and top > 0.0 and j - i > j0 - i0):
                    best = top
                    i0 = i
                    j0 = j
        if best == -np.inf:
            continue
        status = RUN
        w = (-np.inf, 0.0, 0.0, 0.0)
        i1 = j1 = 0
        for m in range(mmax, j0 - i0, -1):
            for i in range(max(q.n_side, j0 - m + 1), min(i0, end - m) + 1):
                r = _pair(i, i + m - 1, k, q.l_min, n, X, P, XS, ORD, q, TMP)
                if r[0] > w[0]:
                    w = r
                    i1 = i
                    j1 = i + m - 1
            if w[0] > 0.0:
                break
        Fo[c, 0] = best
        _describe(i1, j1, k, n, T, X, P, XS, w, q, TMP, Fo[c], Io[c])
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

    ``off`` (n_star + 1) offsets into the visit arrays ``t`` (days, increasing within a
    star; visits at equal times are to be merged before), ``x`` (mag; NaN = no visit) and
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
