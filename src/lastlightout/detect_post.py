"""Post-P detectors on the stored visit series: D1-D3 (noise scale outside the tested
window) and the D6 neighbour distance. Same conventions and threading rules as
``detect_kernels``.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .detect_kernels import (ALPHA, BETA, NTPL, SUP, MIN_SUPPORT, CHUNK, _max_len,
                             _median_inplace, _cn_of, _mv_of)

ND_F = 10
ND_I = 12
DF_D12 = 0     # + dir*3 : S, baseline, scale       (dir 0 dip = D1, 1 bump = D2)
DF_D3 = 6      # fade, bright, scale_fade, scale_bright
DI_STATUS, DI_N = 0, 1
DI_D12 = 2     # + dir*4 : k, start bin a, template, n_in
DI_D3 = 10     # split index fade, bright
SQRT_HALF_PI = 1.2533141373155003
D3_MAX_SPLITS = 256

_NB = dict(nogil=True, cache=True, fastmath=False)


@njit(**_NB)
def t_to_z(t, nu):
    """Normal deviate with the tail probability of Student t with ``nu`` degrees of freedom
    (Wallace 1959): sign(t) (8nu+1)/(8nu+3) sqrt(nu ln(1 + t^2/nu)); accurate to a few
    per cent far into the tail for nu >= 1."""
    z = (8.0 * nu + 1.0) / (8.0 * nu + 3.0) * np.sqrt(nu * np.log1p(t * t / nu))
    return z if t >= 0.0 else -z


@njit(**_NB)
def _d_one(nall, t, g, eg, kap, cfl, lengths, par, cn, mv, S, IS, Fo, Io):
    """D1/D2 scan and D3 change point of one source.

    D1/D2. Windows as in T1/T2 (four quarters of ``L/4``, start quarters -3..jmax-1, the
    template support rule of T1/T2), lengths from ``lengths`` (half-octave steps). For
    each window the baseline ``b`` is the median and the scale
    ``sigma_o = 1.4826*MAD/c(n_out)`` of the n_out visits OUTSIDE the window and one guard
    quarter on each side; n_out >= max(``par[1]``, ceil(``par[2]``*n)) and >= 2 inside::

        u_j = (x_j - b)/d_j,   d_j = max(sigma_o, sigma_eff_j)
        S = sum(h u) / sqrt(sum(h^2) + (v(n_out)/n_out) sigma_b^2 (sum(h/d))^2)

    with ``sigma_b = max(sigma_o, median sigma_eff)`` and ``v(n) = n Var(median)/sigma^2``
    (frozen table, -> pi/2): the second term is the variance of the baseline, which is
    common to all window visits and would otherwise grow with the window's weight
    (sqrt(n_in) times the baseline error). The scale is uncertain: ``sigma_o`` is a MAD
    of n_out values, and the model floor ``sigma_eff`` is a group value that a single
    source can exceed (a source with twice its model scatter made short series score up
    to 7 under the null). S is therefore mapped to the normal deviate of Student t with
    ``nu = par[3] n_out + par[4]`` degrees of freedom (``t_to_z``): par[3] = 0.37 is the
    asymptotic efficiency of the MAD, par[4] = 10 the prior weight of the model floor
    (about +-22 % on a source's scale). Null 99.9 % quantile of max(D1, D2), n = 8..200:
    3.0-4.3 at the model scatter, 4.2-4.8 at twice the model scatter. D1 = max S (dip), D2 = max(-S). The event does
    not enter its own baseline or scale; the floor ``sigma_eff`` (group model, from S2)
    stops a quiet outside from inflating scores.

    Null assumptions: visits independent with a common per-source scatter (or the quoted
    one where larger). ``sigma_o`` comes from n_out visits, so a single S is heavier-tailed
    than N(0,1) before the t mapping; the n_out >= n/4 rule keeps n_out from being
    small in long series, and the empirical tails per visit-count class carry the
    rest. False positives: variables whose scatter changes with time (the outside
    looks quiet: heteroscedastic sources, e.g. spotted or eruptive stars); periodic
    variables sampled so that the outside visits fall near one phase; any window when the
    remaining visits are few and happen to agree; calibration epochs shared by a patch.

    D3. For each split k (>= ``par[1]`` visits per side; at most 256 splits, evenly
    strided, for long series) ``D3 = (med_R - med_L) / (1.2533 * s * sqrt(1/n_L + 1/n_R))``
    with ``s = max(1.4826*MAD of the residuals about each side's own median, median
    sigma_eff)``; 1.2533 = sqrt(pi/2) is the asymptotic efficiency factor of the median.
    Fade = max, brightening = max of the negative. The step itself is not in the scale.
    Null: as above, asymptotic in n per side; maxima over k not N(0,1). False positives:
    slow drifts and long-period variables (any monotonic change gives a large D3).
    """
    T = S[0]
    X = S[1]
    SE = S[2]
    TMP = S[3]
    XS = S[4]
    J = IS[0]
    ORD = IS[1]
    n = 0
    prev = -np.inf
    for i in range(nall):
        if np.isfinite(t[i]):
            if t[i] < prev:
                Io[DI_STATUS] = 4
                return
            prev = t[i]
            if np.isfinite(g[i]) and np.isfinite(eg[i]) and eg[i] > 0.0:
                T[n] = t[i]
                X[n] = g[i]
                se = kap * eg[i]
                SE[n] = np.sqrt(se * se + cfl * cfl)
                n += 1
    Io[DI_N] = n
    if n < par[0]:
        Io[DI_STATUS] = 0
        return
    Io[DI_STATUS] = 1
    minout = int(par[1])
    mw = int(np.ceil(par[2] * n))
    minw = minout if minout > mw else mw
    for i in range(n):
        TMP[i] = SE[i]
    sefl = _median_inplace(TMP, n)
    # stable sort of the values (ties keep time order)
    order = np.argsort(X[:n], kind="mergesort")
    for i in range(n):
        ORD[i] = order[i]
        XS[i] = X[order[i]]
    t0 = T[0]
    bd = -np.inf
    bb = -np.inf
    for k in range(lengths.size):
        q = lengths[k] * 0.25
        for i in range(n):
            J[i] = int(np.floor((T[i] - t0) / q))
        jmax = J[n - 1]
        a = -3
        lo = 0
        hi = 0
        glo = 0
        ghi = 0
        pglo = -1          # outside set of the last computed baseline (reused if unchanged)
        pghi = -1
        base = 0.0
        sc = 0.0
        vb = 0.0
        while a < jmax:              # last start s = t_end - L/4 (spec): a <= jmax - 1
            while lo < n and J[lo] < a:
                lo += 1
            if J[lo] > a + 3:
                a = J[lo] - 3
                continue
            while hi < n and J[hi] <= a + 3:
                hi += 1
            while glo < n and J[glo] < a - 1:
                glo += 1
            while ghi < n and J[ghi] <= a + 4:
                ghi += 1
            nin = hi - lo
            nout = n - (ghi - glo)
            if nin >= 2 and nout >= minw and (glo != pglo or ghi != pghi):
                pglo = glo
                pghi = ghi
                # median of the outside values: ranks r1 <= r2 among outside
                r1 = (nout - 1) // 2
                r2 = nout // 2
                cnt = 0
                p1 = -1
                p2 = -1
                for p in range(n):
                    idx = ORD[p]
                    if idx < glo or idx >= ghi:
                        if cnt == r1:
                            p1 = p
                        if cnt == r2:
                            p2 = p
                            break
                        cnt += 1
                base = 0.5 * (XS[p1] + XS[p2])
                # MAD: merge deviations below (descending from p1) and above (from p1+1)
                l = p1
                r = p1 + 1
                while r < n and not (ORD[r] < glo or ORD[r] >= ghi):
                    r += 1
                cnt = 0
                d1 = 0.0
                d2 = 0.0
                while cnt <= r2:
                    dl = np.inf
                    dr = np.inf
                    if l >= 0:
                        dl = base - XS[l]
                    if r < n:
                        dr = XS[r] - base
                    if dl <= dr:
                        dv = dl
                        l -= 1
                        while l >= 0 and not (ORD[l] < glo or ORD[l] >= ghi):
                            l -= 1
                    else:
                        dv = dr
                        r += 1
                        while r < n and not (ORD[r] < glo or ORD[r] >= ghi):
                            r += 1
                    if cnt == r1:
                        d1 = dv
                    if cnt == r2:
                        d2 = dv
                    cnt += 1
                sc = 1.4826 * (0.5 * (d1 + d2)) / _cn_of(cn, nout)
                sb = sc if sc > sefl else sefl
                vb = _mv_of(mv, nout) / nout * sb * sb
            if nin >= 2 and nout >= minw:
                cp0 = 0
                cp1 = 0
                cp2 = 0
                cp3 = 0
                for i in range(lo, hi):
                    pos = J[i] - a
                    if pos == 0:
                        cp0 += 1
                    elif pos == 1:
                        cp1 += 1
                    elif pos == 2:
                        cp2 += 1
                    else:
                        cp3 += 1
                for tpl in range(NTPL):
                    nsup = (SUP[tpl, 0] * cp0 + SUP[tpl, 1] * cp1 + SUP[tpl, 2] * cp2
                            + SUP[tpl, 3] * cp3)
                    if nsup < MIN_SUPPORT:
                        continue
                    num = 0.0
                    den = 0.0
                    shd = 0.0
                    for i in range(lo, hi):
                        d = (T[i] - t0) / q
                        pos = J[i] - a
                        h = ALPHA[tpl, pos] + BETA[tpl, pos] * (d - J[i])
                        dd = sc if sc > SE[i] else SE[i]
                        num += h * (X[i] - base) / dd
                        den += h * h
                        shd += h / dd
                    if den > 1e-12 * nin:
                        s = num / np.sqrt(den + vb * shd * shd)
                        s = t_to_z(s, par[3] * nout + par[4])
                        if s > bd:
                            bd = s
                            Fo[DF_D12] = s
                            Fo[DF_D12 + 1] = base
                            Fo[DF_D12 + 2] = sc
                            Io[DI_D12] = k
                            Io[DI_D12 + 1] = a
                            Io[DI_D12 + 2] = tpl
                            Io[DI_D12 + 3] = nin
                        if -s > bb:
                            bb = -s
                            Fo[DF_D12 + 3] = -s
                            Fo[DF_D12 + 4] = base
                            Fo[DF_D12 + 5] = sc
                            Io[DI_D12 + 4] = k
                            Io[DI_D12 + 5] = a
                            Io[DI_D12 + 6] = tpl
                            Io[DI_D12 + 7] = nin
            a += 1
    # ---- D3
    stride = (n + D3_MAX_SPLITS - 1) // D3_MAX_SPLITS
    bf = -np.inf
    bb = -np.inf
    k = minout
    while k <= n - minout:
        for i in range(k):
            TMP[i] = X[i]
        ml = _median_inplace(TMP, k)
        nr = n - k
        for i in range(nr):
            TMP[i] = X[k + i]
        mr = _median_inplace(TMP, nr)
        for i in range(k):
            TMP[i] = abs(X[i] - ml)
        for i in range(k, n):
            TMP[i] = abs(X[i] - mr)
        s = 1.4826 * _median_inplace(TMP, n)
        if s < sefl:
            s = sefl
        c = (mr - ml) / (SQRT_HALF_PI * s * np.sqrt(1.0 / k + 1.0 / nr))
        if c > bf:
            bf = c
            Fo[DF_D3] = c
            Fo[DF_D3 + 2] = s
            Io[DI_D3] = k
        if -c > bb:
            bb = -c
            Fo[DF_D3 + 1] = -c
            Fo[DF_D3 + 3] = s
            Io[DI_D3 + 1] = k
        k += stride


@njit(parallel=True, **_NB)
def d123_float(off, t, g, eg, kappa, cfloor, lengths, par, cn, mv, F, I):
    """D1-D3 for all sources of a CSR block (G band; ``kappa``, ``cfloor`` 1-D per source).

    ``par = [min usable visits, min visits outside / per side, min outside fraction of n]``;
    ``cn``, ``mv`` the c(n) and v(n) tables. ``F`` (n_src, ND_F)
    float64, ``I`` (n_src, ND_I) int32.
    """
    nsrc = off.size - 1
    maxn = _max_len(off)
    nch = (nsrc + CHUNK - 1) // CHUNK
    for c in prange(nch):
        S = np.empty((5, maxn))
        IS = np.empty((2, maxn), np.int64)
        for s in range(c * CHUNK, min(nsrc, (c + 1) * CHUNK)):
            a = off[s]
            b = off[s + 1]
            F[s, :] = np.nan
            I[s, :] = -1
            I[s, DI_STATUS] = 0
            I[s, DI_N] = 0
            if b > a:
                _d_one(b - a, t[a:b], g[a:b], eg[a:b], kappa[s], cfloor[s], lengths, par,
                       cn, mv, S, IS, F[s], I[s])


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
