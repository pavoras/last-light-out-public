"""Search statistics on the stored visit series: window scores of dips and brightenings
(magnitude and colour) with the noise scale taken outside the tested window, split
statistics (step, change of scatter), monotonic trend, and the D6 neighbour distance. Same
conventions and threading rules as ``detect_kernels``.

Notation: ``x`` magnitude or colour of a usable visit (+ = fainter, redder), ``se`` its
error ``sqrt((kappa*sigma)^2 + c^2)``, ``n`` the number of usable visits, ``c(n)`` and
``v(n)`` the small-sample tables of the MAD scale and of the median's variance. All
lengths, bands, minimum counts and thresholds are fields of ``Settings``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from .detect_kernels import (ALPHA, BETA, SUP, MIN_SUPPORT, CHUNK, _max_len,
                             _median_inplace, _cn_of, _mv_of)

SQRT_HALF_PI = 1.2533141373155003
LOG_MAD_VAR = 1.35             # n Var(ln MAD) of white noise for large n: 1/(2*0.37)
MAX_SPLITS = 256

STATUS_SCORED = 1
STATUS_UNSORTED = 4

# fields of one window slot (one duration band and sign), of a step and of a regime change
WIN_F = ("S", "Sloo", "A", "base", "scale")
WIN_I = ("k", "a", "tpl", "nin", "ndeep")
REGIME_F = ("V", "sl", "sr", "range")

# The templates of ``detect_kernels`` as h = c0 + c1*u on each half of the window, u in
# [0, 4) the time since the window start in quarters: c0, c1 (first half), c0, c1 (second)
LIN = np.array([[1.0, 0.0, 1.0, 0.0],
                [0.0, 0.5, 2.0, -0.5],
                [1.0, -0.25, 1.0, -0.25],
                [0.0, 0.25, 0.0, 0.25]])

# numpy error model: no zero-division checks (every divisor is positive or guarded), so that
# the inner loops vectorise
_NB = dict(nogil=True, cache=True, fastmath=False, error_model="numpy")


class Settings(NamedTuple):
    """Settings in the form the kernels take (built by ``detect.search_settings``)."""
    window: bool               # families to compute
    split: bool
    colour: bool
    trend: bool
    min_visits: int
    min_outside: int
    min_outside_frac: float
    dof_per_visit: float
    dof_prior: float
    signs: np.ndarray          # +1 dip, -1 brightening
    templates: np.ndarray
    lengths: np.ndarray
    band: np.ndarray           # duration band of each length
    min_deep: np.ndarray       # per duration band, as the next three
    deep_mag: np.ndarray
    deep_sigma: np.ndarray
    min_span_frac: np.ndarray
    colour_lengths: np.ndarray
    colour_band: np.ndarray
    g_quiet: float
    g_quiet_mag: float
    min_left: int
    min_right: int
    regime_min: int
    regime_floor: float
    trend_max: int
    cn: np.ndarray
    mv: np.ndarray


@njit(**_NB)
def t_to_z(t, nu):
    """Normal deviate with the tail probability of Student t with ``nu`` degrees of freedom
    (Wallace 1959): sign(t) (8nu+1)/(8nu+3) sqrt(nu ln(1 + t^2/nu)); accurate to a few
    per cent far into the tail for nu >= 1."""
    z = (8.0 * nu + 1.0) / (8.0 * nu + 3.0) * np.sqrt(nu * np.log1p(t * t / nu))
    return z if t >= 0.0 else -z


# ---- sorted runs ----------------------------------------------------------------------
@njit(**_NB)
def _insert(A, m, x):
    """Insert ``x`` into the sorted run A[:m]."""
    j = m
    while j > 0 and A[j - 1] > x:
        A[j] = A[j - 1]
        j -= 1
    A[j] = x


@njit(**_NB)
def _remove(A, m, x):
    """Remove one element equal to ``x`` from the sorted run A[:m]."""
    lo = 0
    hi = m - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if A[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    for i in range(lo, m - 1):
        A[i] = A[i + 1]


@njit(**_NB)
def _median_sorted(A, m):
    return 0.5 * (A[(m - 1) // 2] + A[m // 2])


@njit(**_NB)
def _mad_sorted(A, m, med):
    """Median of ``|A - med|`` for the sorted run A[:m] with median ``med``.

    The r + 1 smallest deviations are those of r + 1 consecutive elements; their start is
    found by bisection."""
    r = m // 2
    lo = 0
    hi = m - 1 - r
    while lo < hi:
        mid = (lo + hi) >> 1
        if A[mid + r] - med >= med - A[mid]:
            hi = mid
        else:
            lo = mid + 1
    if lo > 0 and med - A[lo - 1] < A[lo + r] - med:
        lo -= 1
    left = med - A[lo]
    right = A[lo + r] - med
    if m % 2 == 1:
        return max(left, right)
    if left >= right:
        return 0.5 * (max(med - A[lo + 1], right) + left)
    return 0.5 * (max(left, A[lo + r - 1] - med) + right)


@njit(**_NB)
def _mad_pooled(A, na, ma, B, nb, mb):
    """Median of the deviations of two sorted runs, each from its own median."""
    r2 = (na + nb) // 2
    r1 = (na + nb - 1) // 2
    la = (na - 1) // 2
    ra = la + 1
    lb = (nb - 1) // 2
    rb = lb + 1
    inf = np.inf
    al = ma - A[la]
    ar = A[ra] - ma if ra < na else inf
    bl = mb - B[lb]
    br = B[rb] - mb if rb < nb else inf
    d = 0.0
    d1 = 0.0
    for i in range(r2 + 1):
        if min(al, ar) <= min(bl, br):
            if al <= ar:
                d = al
                la -= 1
                al = ma - A[la] if la >= 0 else inf
            else:
                d = ar
                ra += 1
                ar = A[ra] - ma if ra < na else inf
        elif bl <= br:
            d = bl
            lb -= 1
            bl = mb - B[lb] if lb >= 0 else inf
        else:
            d = br
            rb += 1
            br = B[rb] - mb if rb < nb else inf
        if i == r1:
            d1 = d
    return 0.5 * (d1 + d)


@njit(**_NB)
def _quantile_sorted(A, m, p):
    """Quantile with linear interpolation between order statistics (numpy default)."""
    h = p * (m - 1)
    i = int(h)
    return A[i] + (h - i) * (A[i + 1] - A[i]) if i + 1 < m else A[i]


# ---- windows --------------------------------------------------------------------------
@njit(**_NB)
def _deep(lo, hi, T, X, SE, D, a, tpl, sign, b, sc, dmag, dsig):
    """Number of deep visits in the template's support and their first-to-last span."""
    nd = 0
    first = 0.0
    last = 0.0
    for i in range(lo, hi):
        if SUP[tpl, int(D[i] - a)] and sign * (X[i] - b) >= max(dmag, dsig * max(sc, SE[i])):
            if nd == 0:
                first = T[i]
            last = T[i]
            nd += 1
    return nd, last - first


@njit(**_NB)
def _g_quiet(n, T, X, SE, sefl, start, q, minw, p, TMP):
    """True if the box score of the G series in [start, start + 4q) exists and is quiet."""
    nin = 0
    nout = 0
    for i in range(n):
        j = np.floor((T[i] - start) / q)
        if j >= 0.0 and j <= 3.0:
            nin += 1
        elif j < -1.0 or j > 4.0:
            TMP[nout] = X[i]
            nout += 1
    if nin < 2 or nout < minw:
        return False
    b = _median_inplace(TMP, nout)
    sc = 1.4826 * _mad_sorted(TMP, nout, b) / _cn_of(p.cn, nout)
    num = 0.0
    shd = 0.0
    numa = 0.0
    dena = 0.0
    for i in range(n):
        j = np.floor((T[i] - start) / q)
        if j >= 0.0 and j <= 3.0:
            w = 1.0 / max(sc, SE[i])
            num += (X[i] - b) * w
            shd += w
            numa += (X[i] - b) * w * w
            dena += w * w
    sb = max(sc, sefl)
    s = num / np.sqrt(nin + _mv_of(p.mv, nout) / nout * sb * sb * shd * shd)
    s = t_to_z(s, p.dof_per_visit * nout + p.dof_prior)
    return abs(s) <= p.g_quiet and abs(numa / dena) <= p.g_quiet_mag


@njit(**_NB)
def _scan(n, T, X, SE, lengths, band, p, ng, TG, XG, SEG, sefl_g, S, ORD, Fo, Io):
    """Window scores of one series: the best window per duration band and sign.

    Windows are four quarters of ``q = L/4`` on a grid anchored at the first visit, start
    quarters ``a = -3 .. jmax - 1``; templates and their support as in ``detect_kernels``.
    For each window the baseline ``b`` is the median and ``sc = 1.4826*MAD/c(n_out)`` the
    scale of the n_out visits OUTSIDE the window and one guard quarter on each side;
    n_out >= max(``min_outside``, ceil(``min_outside_frac``*n)), >= 2 visits inside and
    >= ``MIN_SUPPORT`` in the template's support::

        u_j = (x_j - b)/d_j,   d_j = max(sc, se_j)
        S = sum(h u) / sqrt(sum(h^2) + (v(n_out)/n_out) sb^2 (sum(h/d))^2)
        A = sum(h (x - b)/d^2) / sum(h^2/d^2)

    with ``sb = max(sc, median se)``: the second term is the variance of the baseline,
    which is common to all window visits and would otherwise grow with the window's weight.
    The scale is uncertain: ``sc`` is a MAD of n_out values, and the model floor ``se`` is
    a group value that a single source can exceed. S is therefore mapped to the normal
    deviate of Student t with ``nu = dof_per_visit*n_out + dof_prior`` degrees of freedom
    (``t_to_z``): 0.37 per visit is the asymptotic efficiency of the MAD, 10 the prior
    weight of the model floor (about +-22 % on a source's scale). The event does not enter
    its own baseline or scale; the floor ``se`` stops a quiet outside from inflating scores.

    Eligibility. With the rule of the band switched on, a window and template count for a
    sign only if >= ``min_deep`` visits of the template's support are deep,
    ``sign*(x - b) >= max(deep_mag, deep_sigma*d)``, and the first and the last of them
    are at least ``min_span_frac*L`` apart. The colour series (``ng`` > 0) in addition
    needs a G box score in the same time window with |S| <= ``g_quiet`` and |A| <=
    ``g_quiet_mag``; a window in which G has no score is not eligible.

    Stored per slot: S, S without the visit of largest contribution ``sign*h*u`` (same b
    and scale), A, b, sc; length index, start quarter, template, visits inside, deep visits
    in the support. First maximum in the order length, start, template.

    Null assumptions: visits independent with a common per-source scatter (or the quoted
    one where larger). ``sc`` comes from n_out visits, so a single S is heavier-tailed
    than N(0,1) before the t mapping; the empirical tails per visit-count class carry the
    rest. Null 99.9 % quantile of the maximum over all lengths and both signs without the
    rule, n = 8..200: 3.0-4.3 at the model scatter, 4.2-4.8 at twice the model scatter.
    False positives: variables whose scatter changes with time (the outside looks quiet:
    spotted or eruptive stars); periodic variables sampled so that the outside visits fall
    near one phase; any window when the remaining visits are few and happen to agree;
    calibration epochs shared by a patch.
    """
    XS = S[0]                  # all values, sorted
    OUT = S[1]                 # values outside the window and its guards, sorted
    D = S[2]                   # time since the first visit in quarters, and its floor
    J = S[3]
    ISE = S[4]
    W = S[5]                   # 1/d and (x - b)/d for the current window
    U = S[6]
    TMP = S[7]
    nsg = p.signs.size
    nslot = p.min_deep.size * nsg
    best = np.full(nslot, -np.inf)
    par = np.empty((nslot, 4))             # b, sc, variance factor of b, nu
    lim = np.empty(nsg)
    wtpl = np.empty(nsg, np.int64)
    scan = np.empty(nsg, np.bool_)
    for i in range(n):
        TMP[i] = SE[i]
        ISE[i] = 1.0 / SE[i]
        j = i
        while j > 0 and XS[j - 1] > X[i]:
            XS[j] = XS[j - 1]
            ORD[j] = ORD[j - 1]
            j -= 1
        XS[j] = X[i]
        ORD[j] = i
    sefl = _median_inplace(TMP, n)
    minw = max(p.min_outside, int(np.ceil(p.min_outside_frac * n)))
    t0 = T[0]
    for k in range(lengths.size):
        bd = band[k]
        q = lengths[k] * 0.25
        dmag = p.deep_mag[bd]
        dsig = p.deep_sigma[bd]
        min_span = p.min_span_frac[bd] * lengths[k]
        min_deep = max(p.min_deep[bd], 1 if min_span > 0.0 else 0)
        for i in range(n):
            D[i] = (T[i] - t0) / q
            J[i] = np.floor(D[i])
        jmax = J[n - 1]
        lo = hi = glo = ghi = 0            # visits of the window, and with its guards
        pglo = pghi = -1                   # guards of the current baseline
        a = -3.0
        while a < jmax:
            while J[lo] < a:
                lo += 1
            while hi < n and J[hi] <= a + 3.0:
                hi += 1
            if hi - lo < 2:                # next start that takes in another visit
                if hi == n:
                    break
                a = max(a + 1.0, J[hi] - 3.0)
                continue
            while J[glo] < a - 1.0:
                glo += 1
            while ghi < n and J[ghi] <= a + 4.0:
                ghi += 1
            nout = n - (ghi - glo)
            if nout < minw:
                a += 1.0
                continue
            if glo != pglo or ghi != pghi:
                pglo = glo
                pghi = ghi
                m = 0
                for i in range(n):
                    OUT[m] = XS[i]
                    m += (ORD[i] < glo) | (ORD[i] >= ghi)
                base = _median_sorted(OUT, nout)
                sc = 1.4826 * _mad_sorted(OUT, nout, base) / _cn_of(p.cn, nout)
                isc = 1.0 / sc
                sb = max(sc, sefl)
                vb = _mv_of(p.mv, nout) / nout * sb * sb
            up = 0.0                       # sums of u^2 of the fainter and brighter visits
            um = 0.0
            for i in range(lo, hi):
                w = isc if isc < ISE[i] else ISE[i]
                u = (X[i] - base) * w
                W[i] = w
                U[i] = u
                up += u * u if u > 0.0 else 0.0
                um += u * u if u < 0.0 else 0.0
            some = False
            for g in range(nsg):
                # h >= 0 and |S| <= |s|, so S^2 is at most the sum of u^2 on the side of the
                # sign; only windows that can beat a positive best are worked out
                m1 = best[bd * nsg + g]
                lim[g] = m1 if m1 > 0.0 else -np.inf
                wtpl[g] = -1
                scan[g] = m1 <= 0.0 or (up if p.signs[g] > 0 else um) > m1 * m1 * (1 - 1e-12)
                if scan[g] and min_deep > 0:
                    nd = 0
                    for i in range(lo, hi):
                        nd += p.signs[g] * (X[i] - base) >= max(dmag, dsig * max(sc, SE[i]))
                    scan[g] = nd >= min_deep
                some |= scan[g]
            if not some:
                a += 1.0
                continue
            # moments in u = D - a of the two halves of the window
            c0a = c1a = c2a = w0a = w1a = x0a = x1a = 0.0
            c0b = c1b = c2b = w0b = w1b = x0b = x1b = 0.0
            n0 = n3 = 0
            for i in range(lo, hi):
                v = D[i] - a
                if v < 2.0:
                    n0 += v < 1.0
                    c0a += 1.0
                    c1a += v
                    c2a += v * v
                    w0a += W[i]
                    w1a += v * W[i]
                    x0a += U[i]
                    x1a += v * U[i]
                else:
                    n3 += v >= 3.0
                    c0b += 1.0
                    c1b += v
                    c2b += v * v
                    w0b += W[i]
                    w1b += v * W[i]
                    x0b += U[i]
                    x1b += v * U[i]
            nin = hi - lo
            quiet = -1                     # G gate of a colour window: not yet computed
            for tpl in p.templates:
                if (nin - (n0 if SUP[tpl, 0] == 0 else 0)
                        - (n3 if SUP[tpl, 3] == 0 else 0)) < MIN_SUPPORT:
                    continue
                ha = LIN[tpl, 0]
                ka = LIN[tpl, 1]
                hb = LIN[tpl, 2]
                kb = LIN[tpl, 3]
                num = ha * x0a + ka * x1a + hb * x0b + kb * x1b
                shd = ha * w0a + ka * w1a + hb * w0b + kb * w1b
                var = (ha * ha * c0a + 2.0 * ha * ka * c1a + ka * ka * c2a
                       + hb * hb * c0b + 2.0 * hb * kb * c1b + kb * kb * c2b
                       + vb * shd * shd)
                for g in range(nsg):
                    if not scan[g]:
                        continue
                    s = p.signs[g] * num
                    if lim[g] > 0.0 and (s <= 0.0 or s * s < lim[g] * lim[g] * var * (1 - 1e-12)):
                        continue
                    s /= np.sqrt(var)
                    if s <= lim[g]:
                        continue
                    if min_deep > 0:
                        nd, span = _deep(lo, hi, T, X, SE, D, a, tpl, p.signs[g], base, sc,
                                         dmag, dsig)
                        if nd < min_deep or span < min_span:
                            continue
                    if ng > 0:
                        if quiet < 0:
                            quiet = _g_quiet(ng, TG, XG, SEG, sefl_g, t0 + a * q, q,
                                             max(p.min_outside,
                                                 int(np.ceil(p.min_outside_frac * ng))),
                                             p, TMP)
                        if quiet == 0:
                            continue
                    lim[g] = s
                    wtpl[g] = tpl
            nu = p.dof_per_visit * nout + p.dof_prior
            for g in range(nsg):
                if wtpl[g] >= 0:
                    z = t_to_z(lim[g], nu)
                    c = bd * nsg + g
                    if z > best[c]:
                        best[c] = z
                        par[c, 0] = base
                        par[c, 1] = sc
                        par[c, 2] = vb
                        par[c, 3] = nu
                        Io[c * 5] = k
                        Io[c * 5 + 1] = a
                        Io[c * 5 + 2] = wtpl[g]
            a += 1.0
    for c in range(nslot):
        if best[c] == -np.inf:
            continue
        bd = c // nsg
        sign = p.signs[c % nsg]
        q = lengths[Io[c * 5]] * 0.25
        a = Io[c * 5 + 1]
        tpl = Io[c * 5 + 2]
        base = par[c, 0]
        sc = par[c, 1]
        num = den = shd = numa = dena = 0.0
        cmax = -np.inf
        hm = wm = 0.0
        nin = nd = 0
        for i in range(n):
            d = (T[i] - t0) / q
            j = int(np.floor(d)) - a
            if j < 0 or j > 3:
                continue
            nin += 1
            h = ALPHA[tpl, j] + BETA[tpl, j] * (d - np.floor(d))
            w = 1.0 / max(sc, SE[i])
            r = sign * (X[i] - base)
            num += h * r * w
            den += h * h
            shd += h * w
            numa += h * r * w * w
            dena += h * h * w * w
            if h * r * w > cmax:
                cmax = h * r * w
                hm = h
                wm = w
            if SUP[tpl, j] and r >= max(p.deep_mag[bd], p.deep_sigma[bd] * max(sc, SE[i])):
                nd += 1
        shd -= hm * wm
        Fo[c * 5] = best[c]
        Fo[c * 5 + 1] = t_to_z((num - cmax) / np.sqrt(den - hm * hm + par[c, 2] * shd * shd),
                               par[c, 3])
        Fo[c * 5 + 2] = sign * numa / dena
        Fo[c * 5 + 3] = base
        Fo[c * 5 + 4] = sc
        Io[c * 5 + 3] = nin
        Io[c * 5 + 4] = nd


# ---- splits ---------------------------------------------------------------------------
@njit(**_NB)
def _step(n, X, sefl, min_left, min_right, S, Fo, Io):
    """D3, a step between visits k - 1 and k.

    For each split k (>= ``min_left`` visits before, >= ``min_right`` after; at most
    ``MAX_SPLITS``, evenly strided) ``D3 = (med_R - med_L) / (1.2533*s*sqrt(1/n_L + 1/n_R))``
    with ``s = max(1.4826*MAD of the residuals about each side's own median, median se)``;
    1.2533 = sqrt(pi/2) is the asymptotic efficiency factor of the median. Stored: max D3
    (fade, or redder), max -D3, the scale of each, and the first split that reaches each.
    The step itself is not in the scale.
    Null: visits independent with a common scatter; asymptotic in n per side, maxima over k
    not N(0,1). False positives: slow drifts and long-period variables (any monotonic
    change gives a large D3).
    """
    A = S[0]
    B = S[1]
    k = min_left
    if k > n - min_right:
        return
    stride = (n + MAX_SPLITS - 1) // MAX_SPLITS
    for i in range(k):
        A[i] = X[i]
    for i in range(k, n):
        B[i - k] = X[i]
    A[:k].sort()
    B[:n - k].sort()
    bf = -np.inf
    bb = -np.inf
    while True:
        ma = _median_sorted(A, k)
        mb = _median_sorted(B, n - k)
        e = np.sqrt(1.0 / k + 1.0 / (n - k))
        # the scale is at least sefl, so this bounds |D3|; most splits need no MAD
        c = (mb - ma) / (SQRT_HALF_PI * sefl * e)
        if c > bf or -c > bb or bf < 0.0 or bb < 0.0:
            s = max(1.4826 * _mad_pooled(A, k, ma, B, n - k, mb), sefl)
            c = (mb - ma) / (SQRT_HALF_PI * s * e)
            if c > bf:
                bf = c
                Fo[0] = c
                Fo[2] = s
                Io[0] = k
            if -c > bb:
                bb = -c
                Fo[1] = -c
                Fo[3] = s
                Io[1] = k
        if k + stride > n - min_right:
            return
        for i in range(k, k + stride):
            _insert(A, i, X[i])
            _remove(B, n - i, X[i])
        k += stride


@njit(**_NB)
def _regime(n, X, SE, p, S, Fo, Io):
    """Change of scatter between visits k - 1 and k.

    On ``z = (x - median x)/se``: ``s_L``, ``s_R`` = 1.4826 MAD/c(n) of each side about its
    own median, floored at ``regime_floor``, and
    ``V = ln(s_R/s_L)/sqrt(1.35*(1/n_L + 1/n_R))`` over the splits of ``_step`` with >=
    ``regime_min`` visits per side. Stored for the largest V (noisier afterwards) and the
    smallest (quieter): the score, s_L, s_R, the ratio right/left of the 10-90 % ranges of z
    (NaN if the left range is 0), and k = n_L. As for the other statistics a large score
    means a strong signal: the score is V for noisier and -V for quieter.
    Null: independent visits of constant scatter; the variance factor is asymptotic, V is
    broader than N(0,1) for few visits per side. False positives: errors whose size is
    wrong in part of the mission, changed cadence of a periodic variable, a step or drift
    in brightness if the errors are very unequal.
    """
    A = S[0]
    B = S[1]
    Z = S[2]
    stride = (n + MAX_SPLITS - 1) // MAX_SPLITS
    k = p.min_left
    while k < p.regime_min:
        k += stride
    last = n - max(p.min_right, p.regime_min)
    if k > last:
        return
    for i in range(n):
        A[i] = X[i]
    med = _median_inplace(A, n)
    for i in range(n):
        Z[i] = (X[i] - med) / SE[i]
    for i in range(k):
        A[i] = Z[i]
    for i in range(k, n):
        B[i - k] = Z[i]
    A[:k].sort()
    B[:n - k].sort()
    best0 = -np.inf
    best1 = -np.inf
    while True:
        nr = n - k
        sl = 1.4826 * _mad_sorted(A, k, _median_sorted(A, k)) / _cn_of(p.cn, k)
        sr = 1.4826 * _mad_sorted(B, nr, _median_sorted(B, nr)) / _cn_of(p.cn, nr)
        sl = max(sl, p.regime_floor)
        sr = max(sr, p.regime_floor)
        v = np.log(sr / sl) / np.sqrt(LOG_MAD_VAR * (1.0 / k + 1.0 / nr))
        for c in range(2):
            if (v > best0) if c == 0 else (-v > best1):
                if c == 0:
                    best0 = v
                else:
                    best1 = -v
                Fo[c * 4] = v if c == 0 else -v
                Fo[c * 4 + 1] = sl
                Fo[c * 4 + 2] = sr
                rl = _quantile_sorted(A, k, 0.9) - _quantile_sorted(A, k, 0.1)
                rr = _quantile_sorted(B, nr, 0.9) - _quantile_sorted(B, nr, 0.1)
                Fo[c * 4 + 3] = rr / rl if rl > 0.0 else np.nan
                Io[c] = k
        if k + stride > last:
            return
        for i in range(k, k + stride):
            _insert(A, i, Z[i])
            _remove(B, n - i, Z[i])
        k += stride


@njit(**_NB)
def _trend(n, T, X, max_visits, Fo):
    """Mann-Kendall Z (> 0 fading) and Theil-Sen slope (mag per day) over all pairs.

    ``K = sum(sign(x_j - x_i))``, j later than i; ``Z = (K - sign(K))/sqrt(Var K)`` with
    ``Var K = (n(n-1)(2n+5) - sum(u(u-1)(2u+5)))/18`` over groups of u equal values. More
    than ``max_visits`` visits: every second (third, ...) one.
    Null: exchangeable visits; correlated noise and any slow variability raise |Z|.
    """
    step = (n + max_visits - 1) // max_visits
    m = (n + step - 1) // step
    XT = np.empty(m)
    TT = np.empty(m)
    for i in range(m):
        XT[i] = X[i * step]
        TT[i] = T[i * step]
    SL = np.empty(m * (m - 1) // 2)
    ks = 0
    c = 0
    for i in range(m - 1):
        for j in range(i + 1, m):
            dx = XT[j] - XT[i]
            dt = TT[j] - TT[i]
            if dt > 0.0:
                ks += (dx > 0.0) - (dx < 0.0)
                SL[c] = dx / dt
                c += 1
    if c == 0:
        return
    Fo[1] = np.median(SL[:c])
    XT.sort()
    var = m * (m - 1.0) * (2.0 * m + 5.0)
    u = 1
    for i in range(1, m + 1):
        if i < m and XT[i] == XT[i - 1]:
            u += 1
        else:
            var -= u * (u - 1.0) * (2.0 * u + 5.0)
            u = 1
    Fo[0] = (ks - np.sign(ks)) / np.sqrt(var / 18.0) if var > 0.0 else 0.0


# ---- driver ---------------------------------------------------------------------------
@njit(**_NB)
def _search_one(nall, t, g, eg, bp, ebp, rp, erp, kap, cfl, p, S, ORD, Fo, Io):
    """All requested families of one source (rows sorted by time; layout: see
    ``detect.search_columns``)."""
    T = S[0]
    X = S[1]
    SE = S[2]
    TC = S[3]
    C = S[4]
    SC = S[5]
    R = S[6:]
    n = 0
    nc = 0
    prev = -np.inf
    for i in range(nall):
        if not np.isfinite(t[i]):
            continue
        if t[i] < prev:
            Io[0] = STATUS_UNSORTED
            return
        prev = t[i]
        if np.isfinite(g[i]) and np.isfinite(eg[i]) and eg[i] > 0.0:
            T[n] = t[i]
            X[n] = g[i]
            se = kap[0] * eg[i]
            SE[n] = np.sqrt(se * se + cfl[0] * cfl[0])
            n += 1
        if p.colour and (np.isfinite(bp[i]) and np.isfinite(ebp[i]) and ebp[i] > 0.0
                         and np.isfinite(rp[i]) and np.isfinite(erp[i]) and erp[i] > 0.0):
            TC[nc] = t[i]
            C[nc] = bp[i] - rp[i]
            sb = kap[1] * ebp[i]
            sr = kap[2] * erp[i]
            SC[nc] = np.sqrt((sb * sb + cfl[1] * cfl[1]) + (sr * sr + cfl[2] * cfl[2]))
            nc += 1
    Io[1] = n
    if p.colour:
        Io[2] = nc
    if n < p.min_visits:
        return
    Io[0] = STATUS_SCORED
    nw = 5 * p.min_deep.size * p.signs.size
    f = 2 * nw                             # first float and integer column of the splits
    j = 3 + 2 * nw
    R[0, :n] = SE[:n]
    sefl = _median_inplace(R[0], n)
    if p.window:
        _scan(n, T, X, SE, p.lengths, p.band, p, 0, T, X, SE, sefl, R, ORD, Fo[:nw],
              Io[3:3 + nw])
    if p.split:
        _step(n, X, sefl, p.min_left, p.min_right, R, Fo[f:f + 4], Io[j:j + 2])
        _regime(n, X, SE, p, R, Fo[f + 4:f + 12], Io[j + 2:j + 4])
    if p.colour and nc >= p.min_visits:
        _scan(nc, TC, C, SC, p.colour_lengths, p.colour_band, p, n, T, X, SE, sefl, R, ORD,
              Fo[nw:2 * nw], Io[3 + nw:3 + 2 * nw])
        R[0, :nc] = SC[:nc]
        _step(nc, C, _median_inplace(R[0], nc), p.min_left, p.min_right, R,
              Fo[f + 12:f + 16], Io[j + 4:j + 6])
    if p.trend:
        _trend(n, T, X, p.trend_max, Fo[f + 16:f + 18])


@njit(parallel=True, **_NB)
def search_float(off, t, g, eg, bp, ebp, rp, erp, kappa, cfloor, p, F, I):
    """All sources of a CSR block of decoded series (NaN = absent); ``kappa``, ``cfloor``
    (n_src, 3) per source and band. ``F`` float64 and ``I`` int32, one row per source."""
    nsrc = off.size - 1
    maxn = _max_len(off)
    nch = (nsrc + CHUNK - 1) // CHUNK
    for c in prange(nch):
        S = np.empty((14, maxn))
        ORD = np.empty(maxn, np.int64)
        for s in range(c * CHUNK, min(nsrc, (c + 1) * CHUNK)):
            a = off[s]
            b = off[s + 1]
            F[s, :] = np.nan
            I[s, :] = -1
            I[s, 0] = 0
            I[s, 1] = 0
            _search_one(b - a, t[a:b], g[a:b], eg[a:b], bp[a:b], ebp[a:b], rp[a:b],
                        erp[a:b], kappa[s], cfloor[s], p, S, ORD, F[s], I[s])


@njit(parallel=True, **_NB)
def knn_kth(query, ref, kth, out):
    """D6: Euclidean distance of every query row to its ``kth`` nearest row of ``ref``.

    Brute force with early abandoning (a partial squared distance above the current kth
    best stops the row). ``query`` and ``ref`` hold rank-normalised features of one noise
    group (``detect.rank_normalise``); ``ref`` is the fixed random reference sample of the
    group. A query that is itself a member of ``ref`` finds itself at distance 0: callers
    use kth+1 for those. No null distribution is assumed: the score is a density proxy,
    large for isolated sources. False positives: anything rare in feature space, first of
    all artefacts (edge-of-field sources, blends, saturated stars); groups whose reference
    sample is dominated by one file; ties in rank-normalised discrete features.

    GPU variant (design note, not built): an FP32 top-k preselection is not exact when many
    reference rows tie near the kth distance (rank-normalised discrete features); it must
    keep every candidate within FP32 rounding of the kth FP32 distance and rerank those in
    FP64, so that its output equals this kernel's.
    """
    nq = query.shape[0]
    nr = ref.shape[0]
    nf = query.shape[1]
    for i in prange(nq):
        best = np.empty(kth)
        best[:] = np.inf
        worst = np.inf
        for j in range(nr):
            d = 0.0
            for f in range(nf):
                x = np.float64(query[i, f]) - np.float64(ref[j, f])
                d += x * x
                if d >= worst:
                    break
            if d < worst:
                # insert into the sorted list of the kth smallest
                p = kth - 1
                while p > 0 and best[p - 1] > d:
                    best[p] = best[p - 1]
                    p -= 1
                best[p] = d
                worst = best[kth - 1]
        out[i] = np.sqrt(worst)
