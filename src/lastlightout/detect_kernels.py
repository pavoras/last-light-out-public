"""Numba kernels of the per-source S3 detectors T1-T4 and the colour statistics.

One source is computed serially by ``_detect_one``; the two drivers (``detect_float`` on
decoded float columns, ``detect_v`` on the quantised columns of product V) run sources in
parallel over fixed blocks of ``CHUNK`` sources with one scratch area per block. Nothing is
summed across threads and every sum runs in time order, so the outputs do not depend on the
number of threads. Only + - * / sqrt, floor and comparisons are used (``fastmath=False``):
the scores are bit-identical on every IEEE-754 platform given identical inputs.

Conventions. Residual ``x = m - median(m)`` over the usable G visits of the source, positive
= fainter. Scaling (g): ``sigma_eff^2 = (kappa*sigma_quoted)^2 + c^2`` with ``kappa`` and
``c`` of the source's noise group from the S2 model; they are INPUTS, estimated on
development cells without any injected signal, and are never re-estimated here. Scaling
(s): the source's own ``s_src = 1.4826*MAD(x)/c(n)`` (``c(n)`` the frozen small-sample
correction of S2, so that s_src is median-unbiased for white noise), equal weights, floored at
``s_floor_frac * median(sigma_eff)`` (flag ``STATUS_SFLOOR``).

What the raw scores are and are not. Under the idealised null (independent Gaussian visit
residuals with exactly the errors ``sigma_eff``) every single template score of scaling (g)
is N(0,1). The stored values are maxima over hundreds of overlapping windows, so their null
distribution is NOT N(0,1); it depends on the number and spacing of visits and is taken
empirically per group and visit-count class (``detect_norm``), thresholds from surrogates
(S4). Departures from the idealised null that create false positives are listed with each
function below.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

CHUNK = 256

# ---- output columns -------------------------------------------------------------------
NF = 47
NI = 29
F_MED, F_SSRC = 0, 1
F_T12 = 2          # + (dir*2 + scaling)*3 : S, amplitude, S_loo   (dir 0 dip, 1 bump)
F_CP = 14          # fade_g, fade_s, bright_g, bright_s
F_TREND = 18       # z_g, z_s, zwins_g, zwins_s
F_SLOPE = 22       # weighted slope, mag/d (scaling g)
F_T4 = 23          # S_g, A_g, S_s, A_s
F_EPLUS = 27       # g, s
F_RHO = 29         # rho_g, rho_s
F_RHOZ = 31        # z_g, z_s
F_CSLOPE = 33      # colour slope, its error
F_CWIN = 35        # + win*4 : dBP, eBP, dRP, eRP   (win 0 best T1(g), 1 best T2(g), 2 best T4(g))
I_STATUS, I_N = 0, 1
I_T12 = 2          # + (dir*2 + scaling)*4 : k, start bin a, template, n_in
I_CP = 18          # split index of fade_g, fade_s, bright_g, bright_s
I_T4 = 22          # + scaling*3 : k, centre index, n_in
I_NCOL = 28

STATUS_SCORED = 1
STATUS_SFLOOR = 2
STATUS_UNSORTED = 4

# par vector
P_MINVIS, P_SFLOOR, P_WINS, P_MINCOL = 0, 1, 2, 3
NPAR = 4

# scratch rows
R_T, R_X, R_WG, R_SE, R_TMP, R_XF, R_XB, R_WB = 0, 1, 2, 3, 4, 5, 6, 7
R_BIN = 8          # 9 rows of bin sums
R_DEC = 17         # 7 rows of decoded V columns
NSCR = 24
NISCR = 2

# Templates on v = (t - s)/L in [0,1): h = ALPHA[tpl, b] + BETA[tpl, b]*v' in quarter b,
# v' in [0,1) the position inside the quarter. 0 box; 1 triangle 1-|2v-1|;
# 2 fast onset / slow return h = 1-v; 3 slow onset / fast return h = v.
ALPHA = np.array([[1.0, 1.0, 1.0, 1.0],
                  [0.0, 0.5, 1.0, 0.5],
                  [1.0, 0.75, 0.5, 0.25],
                  [0.0, 0.25, 0.5, 0.75]])
BETA = np.array([[0.0, 0.0, 0.0, 0.0],
                 [0.5, 0.5, -0.5, -0.5],
                 [-0.25, -0.25, -0.25, -0.25],
                 [0.25, 0.25, 0.25, 0.25]])
NTPL = 4
# Support of a template: quarters where h >= 1/4 everywhere (box: all; triangle: the two
# middle quarters; 1-v: the first three; v: the last three). A window is scored with a
# template only if >= MIN_SUPPORT visits lie in its support, so that a ramp or triangle
# window cannot rest on one visit plus visits of near-zero weight.
SUP = np.array([[1, 1, 1, 1],
                [0, 1, 1, 0],
                [1, 1, 1, 0],
                [0, 1, 1, 1]], np.int64)
MIN_SUPPORT = 2
HALF_PI = 1.5707963267948966
DEN_EPS = 1e-8
T4_DEN_EPS = 1e-6

_NB = dict(nogil=True, cache=True, fastmath=False)
# numpy error model (no zero-division checks, lets the inner loop vectorise) only for _t4:
# its divisors are 1 + tau^2 >= 1, the precomputed reciprocals, den > 0 by its guard, and
# s_src > 0 (floored); outputs are bytewise identical to the default error model
_NB_T4 = dict(_NB, error_model="numpy")


@njit(**_NB)
def _cn_of(cn, n):
    """c(n) of the MAD scale (median-unbiased for white noise); last entry above the table."""
    return cn[n] if n < cn.size else cn[cn.size - 1]


@njit(**_NB)
def _mv_of(mv, n):
    """v(n) = n Var(median of n)/sigma^2; pi/2 above the table."""
    return mv[n] if n < mv.size else HALF_PI


@njit(**_NB)
def _median_inplace(a, n):
    """Median of a[:n]; sorts a[:n] in place."""
    a[:n].sort()
    h = n // 2
    if n % 2 == 1:
        return a[h]
    return 0.5 * (a[h - 1] + a[h])


@njit(**_NB)
def _scan_t12(n, T, X, WG, s_src, lengths, B, BJ, BC, Fo, Io):
    """T1 (dip) and T2 (brightening) scan statistic.

    For every length ``L`` in ``lengths`` the time axis is cut into quarters of ``q = L/4``
    anchored at the first visit; a window is four consecutive quarters, start quarters
    ``a = -3 .. jmax - 1`` (last start t_end - L/4; windows overhang both ends of the series, so that events covered
    in part are matched). For each window and template ``h``::

        S = sum(w h x) / sqrt(sum(w h^2)),   A = sum(w h x) / sum(w h^2)

    with ``w = 1/sigma_eff^2`` (scaling g) or ``w = 1/s_src^2`` (scaling s). T1 = max S,
    T2 = max(-S), over windows with >= 2 visits inside, >= ``MIN_SUPPORT`` of them in the
    template's support (``SUP``) and >= 3 outside. The sums are exact
    from per-quarter moments because every template is linear inside a quarter.

    Null assumptions: visits independent, Gaussian, variance ``sigma_eff^2``; then each
    single S of scaling (g) is N(0,1) (the median baseline adds a correlation of order 1/n,
    not corrected). Scaling (s) divides by a scale estimated from the same series: for
    small n it is t-like, and an event covering more than about a quarter of the visits
    inflates ``s_src`` and lowers its own score (which is why (g) is always kept as well).
    False positives: under-estimated errors of the group (kappa too small for this source:
    intrinsic variables, blends, bright-end systematics); correlated visit noise (scan-angle
    signals, calibration epochs shared by a sky patch); one bad visit (compare ``S_loo``:
    the score of the best window without its largest contributing visit; stored, not
    applied); an event longer than half the series, which becomes the baseline and appears
    with reversed sign in the complementary windows.
    """
    t0 = T[0]
    # best window per c = dir*2 + scaling, kept as (signed squared numerator, denominator)
    # and compared by cross-multiplication: no sqrt or division inside the window loop
    bq = np.empty(4)
    bq[:] = -np.inf
    bd = np.ones(4)
    bn = np.zeros(4)
    for k in range(lengths.size):
        q = lengths[k] * 0.25
        nb = 0
        prev = -10
        for i in range(n):
            d = (T[i] - t0) / q
            j = int(np.floor(d))
            vp = d - j
            if j != prev:
                BJ[nb] = j
                BC[nb] = 0
                for r in range(9):
                    B[r, nb] = 0.0
                nb += 1
                prev = j
            b = nb - 1
            w = WG[i]
            x = X[i]
            BC[b] += 1
            B[0, b] += w
            B[1, b] += w * vp
            B[2, b] += w * vp * vp
            B[3, b] += w * x
            B[4, b] += w * x * vp
            B[5, b] += vp
            B[6, b] += vp * vp
            B[7, b] += x
            B[8, b] += x * vp
        jmax = BJ[nb - 1]
        a = -3
        p = 0
        while a < jmax:              # last start s = t_end - L/4 (spec): a <= jmax - 1
            while BJ[p] < a:
                p += 1
            if BJ[p] > a + 3:
                a = BJ[p] - 3
                continue
            nin = 0
            e = p
            while e < nb and BJ[e] <= a + 3:
                nin += BC[e]
                e += 1
            if nin < 2 or n - nin < 3:
                a += 1
                continue
            # moments of the window in u = 4v = pos + v', separately for its two halves
            w0a = w1a = w2a = x0a = x1a = 0.0
            w0b = w1b = w2b = x0b = x1b = 0.0
            c0a = c1a = c2a = y0a = y1a = 0.0
            c0b = c1b = c2b = y0b = y1b = 0.0
            cp0 = cp1 = cp2 = cp3 = 0
            for bi in range(p, e):
                pos = BJ[bi] - a
                fp = float(pos)
                cnt = BC[bi]
                if pos == 0:
                    cp0 += cnt
                elif pos == 1:
                    cp1 += cnt
                elif pos == 2:
                    cp2 += cnt
                else:
                    cp3 += cnt
                m1 = fp * B[0, bi] + B[1, bi]
                m2 = fp * fp * B[0, bi] + 2.0 * fp * B[1, bi] + B[2, bi]
                mx = fp * B[3, bi] + B[4, bi]
                u1 = fp * cnt + B[5, bi]
                u2 = fp * fp * cnt + 2.0 * fp * B[5, bi] + B[6, bi]
                ux = fp * B[7, bi] + B[8, bi]
                if pos < 2:
                    w0a += B[0, bi]
                    w1a += m1
                    w2a += m2
                    x0a += B[3, bi]
                    x1a += mx
                    c0a += cnt
                    c1a += u1
                    c2a += u2
                    y0a += B[7, bi]
                    y1a += ux
                else:
                    w0b += B[0, bi]
                    w1b += m1
                    w2b += m2
                    x0b += B[3, bi]
                    x1b += mx
                    c0b += cnt
                    c1b += u1
                    c2b += u2
                    y0b += B[7, bi]
                    y1b += ux
            if nin >= 2 and n - nin >= 3:
                w0 = w0a + w0b
                x0 = x0a + x0b
                c0 = c0a + c0b
                y0 = y0a + y0b
                for tpl in range(NTPL):
                    nsup = (SUP[tpl, 0] * cp0 + SUP[tpl, 1] * cp1 + SUP[tpl, 2] * cp2
                            + SUP[tpl, 3] * cp3)
                    if nsup < MIN_SUPPORT:
                        continue
                    if tpl == 0:
                        ng = x0
                        dg = w0
                        ns = y0
                        ds = c0
                    elif tpl == 1:
                        ng = 0.5 * x1a + 0.5 * (4.0 * x0b - x1b)
                        dg = 0.25 * w2a + 0.25 * (16.0 * w0b - 8.0 * w1b + w2b)
                        ns = 0.5 * y1a + 0.5 * (4.0 * y0b - y1b)
                        ds = 0.25 * c2a + 0.25 * (16.0 * c0b - 8.0 * c1b + c2b)
                    elif tpl == 2:
                        ng = 0.25 * (4.0 * x0 - (x1a + x1b))
                        dg = 0.0625 * (16.0 * w0 - 8.0 * (w1a + w1b) + (w2a + w2b))
                        ns = 0.25 * (4.0 * y0 - (y1a + y1b))
                        ds = 0.0625 * (16.0 * c0 - 8.0 * (c1a + c1b) + (c2a + c2b))
                    else:
                        ng = 0.25 * (x1a + x1b)
                        dg = 0.0625 * (w2a + w2b)
                        ns = 0.25 * (y1a + y1b)
                        ds = 0.0625 * (c2a + c2b)
                    if dg > DEN_EPS * w0:
                        qv = ng * abs(ng)
                        if qv * bd[0] > bq[0] * dg:
                            bq[0] = qv
                            bd[0] = dg
                            bn[0] = ng
                            Io[I_T12] = k
                            Io[I_T12 + 1] = a
                            Io[I_T12 + 2] = tpl
                            Io[I_T12 + 3] = nin
                        if -qv * bd[2] > bq[2] * dg:
                            bq[2] = -qv
                            bd[2] = dg
                            bn[2] = ng
                            Io[I_T12 + 8] = k
                            Io[I_T12 + 9] = a
                            Io[I_T12 + 10] = tpl
                            Io[I_T12 + 11] = nin
                    if ds > DEN_EPS * nin:
                        qv = ns * abs(ns)
                        if qv * bd[1] > bq[1] * ds:
                            bq[1] = qv
                            bd[1] = ds
                            bn[1] = ns
                            Io[I_T12 + 4] = k
                            Io[I_T12 + 5] = a
                            Io[I_T12 + 6] = tpl
                            Io[I_T12 + 7] = nin
                        if -qv * bd[3] > bq[3] * ds:
                            bq[3] = -qv
                            bd[3] = ds
                            bn[3] = ns
                            Io[I_T12 + 12] = k
                            Io[I_T12 + 13] = a
                            Io[I_T12 + 14] = tpl
                            Io[I_T12 + 15] = nin
            a += 1
    # leave-one-out score of the four best windows
    for c in range(4):
        if bq[c] == -np.inf:
            continue
        sv = bn[c] / np.sqrt(bd[c])
        if c >= 2:
            sv = -sv
        if (c % 2) == 1:
            sv = sv / s_src
        Fo[F_T12 + c * 3] = sv
        Fo[F_T12 + c * 3 + 1] = bn[c] / bd[c]
        k = Io[I_T12 + c * 4]
        a = Io[I_T12 + c * 4 + 1]
        tpl = Io[I_T12 + c * 4 + 2]
        sgn = 1.0 if c < 2 else -1.0
        gsc = (c % 2) == 0
        q = lengths[k] * 0.25
        num = 0.0
        den = 0.0
        cmax = -np.inf
        dmax = 0.0
        for i in range(n):
            d = (T[i] - t0) / q
            j = int(np.floor(d))
            if j < a or j > a + 3:
                continue
            h = ALPHA[tpl, j - a] + BETA[tpl, j - a] * (d - j)
            w = WG[i] if gsc else 1.0
            ci = sgn * w * h * X[i]
            di = w * h * h
            num += ci
            den += di
            if ci > cmax:
                cmax = ci
                dmax = di
        rest = den - dmax
        sl = 0.0
        if rest > DEN_EPS * den:
            sl = (num - cmax) / np.sqrt(rest)
            if not gsc:
                sl = sl / s_src
        Fo[F_T12 + c * 3 + 2] = sl


@njit(**_NB)
def _t3(n, T, X, WG, SE, s_src, wins, RW, RWX, RSX, Fo, Io):
    """T3 change point and trend.

    Change point: for every split k (left = visits 0..k-1, right = k..n-1, >= 3 per side)
    ``C_k = (mean_R - mean_L) / sqrt(1/W_L + 1/W_R)`` with weighted means (scaling g) or
    plain means over ``s_src`` (scaling s). Stored: max C (fade: fainter afterwards) and
    max(-C) (brightening), each with its k (the index of the first visit after the step).
    Trend: weighted least-squares slope over its error, intercept profiled,
    ``z = sum(w (t - tbar) x) / sqrt(sum(w (t - tbar)^2))``; once plain and once with the
    residuals winsorised at +-``wins`` sigma.

    Null assumptions: as T1/T2; a single C_k and the trend z are N(0,1) under them, the
    maximum over k is not. False positives: slow calibration drift shared by a group or a
    sky patch (the reason thresholds are per group and the patch-epoch table is a veto);
    long-period variables and secular proper-motion blending; the trend is pulled by one
    extreme visit at either end (hence the winsorised variant); in scaling (s) a real step
    inflates ``s_src`` and limits C near sqrt(n)/1.5.
    """
    # change point: left sums forward, right sums as independent suffix sums (RW, RWX,
    # RSX scratch rows), so W_R never comes from the cancellation W - W_L (weights can
    # differ by 10^16 between visits)
    acc_w = 0.0
    acc_wx = 0.0
    acc_sx = 0.0
    for i in range(n - 1, -1, -1):
        acc_w += WG[i]
        acc_wx += WG[i] * X[i]
        acc_sx += X[i]
        RW[i] = acc_w
        RWX[i] = acc_wx
        RSX[i] = acc_sx
    W = RW[0]
    bf = -np.inf
    bb = -np.inf
    bfs = -np.inf
    bbs = -np.inf
    wl = 0.0
    wxl = 0.0
    sxl = 0.0
    for k in range(1, n):
        wl += WG[k - 1]
        wxl += WG[k - 1] * X[k - 1]
        sxl += X[k - 1]
        if k < 3 or n - k < 3:
            continue
        wr = RW[k]
        c = (RWX[k] / wr - wxl / wl) / np.sqrt(1.0 / wl + 1.0 / wr)
        if c > bf:
            bf = c
            Io[I_CP] = k
        if -c > bb:
            bb = -c
            Io[I_CP + 2] = k
        nr = n - k
        cs = (RSX[k] / nr - sxl / k) / (s_src * np.sqrt(1.0 / k + 1.0 / nr))
        if cs > bfs:
            bfs = cs
            Io[I_CP + 1] = k
        if -cs > bbs:
            bbs = -cs
            Io[I_CP + 3] = k
    if bf > -np.inf:
        Fo[F_CP] = bf
        Fo[F_CP + 1] = bfs
        Fo[F_CP + 2] = bb
        Fo[F_CP + 3] = bbs
    # trend
    wt = 0.0
    st = 0.0
    for i in range(n):
        wt += WG[i] * T[i]
        st += T[i]
    tb = wt / W
    tbs = st / n
    stt = 0.0
    stx = 0.0
    stxw = 0.0
    utt = 0.0
    utx = 0.0
    utxw = 0.0
    lim = wins * s_src
    for i in range(n):
        dt = T[i] - tb
        x = X[i]
        stt += WG[i] * dt * dt
        stx += WG[i] * dt * x
        u = x / SE[i]
        if u > wins:
            u = wins
        elif u < -wins:
            u = -wins
        stxw += WG[i] * dt * (u * SE[i])
        du = T[i] - tbs
        utt += du * du
        utx += du * x
        xs = x
        if xs > lim:
            xs = lim
        elif xs < -lim:
            xs = -lim
        utxw += du * xs
    if stt > 0.0:
        r = np.sqrt(stt)
        Fo[F_TREND] = stx / r
        Fo[F_TREND + 2] = stxw / r
        Fo[F_SLOPE] = stx / stt
    if utt > 0.0:
        r = s_src * np.sqrt(utt)
        Fo[F_TREND + 1] = utx / r
        Fo[F_TREND + 3] = utxw / r


@njit(**_NB_T4)
def _t4(n, T, X, WG, s_src, widths, H, Fo, Io):
    """T4 smooth symmetric bump (stand-in for the microlensing bank) plus E+ and lag-1.

    Templates ``h(tau) = 1/(1 + tau^2)``, ``tau = (t - t_c)*(1/w)``, cut at
    ``t_c - 4w <= t <= t_c + 4w``;
    widths ``w`` from ``widths``; centres ``t_c = t_0 - w + i*w/2`` up to ``t_end + w``
    (peaks up to one width outside the series). The baseline is profiled over ALL visits:
    ``h~ = h - sum(w h)/sum(w)`` and ``S = -sum(w h~ x)/sqrt(sum(w h~^2))`` (positive =
    brightening); amplitude ``A = sum(w h~ x)/sum(w h~^2)`` (mag, negative = brighter).
    Needs >= 3 visits within ``t_c +- 2w`` or >= 5 within ``t_c +- 4w``.

    Null assumptions: as T1/T2; each single S is N(0,1) in scaling (g) (exactly, the
    profiled baseline removes the median). False positives: any smooth brightening
    (outbursts, long-period variables near maximum, Be stars), slow calibration drift when
    ``w`` is comparable to the series length (the template is then nearly a parabola),
    correlated visit noise. Template mismatch (blending, parallax, cut at 4 w) costs
    sensitivity and is measured by injections, not assumed.

    ``E+ = (sum(max(-u,0)^2) - n/2)/sqrt(5n/4)``: summed brightening excess, mean 0 and
    variance 1 for u ~ N(0,1) i.i.d., only asymptotically normal (right-skewed for small
    n) and squarely sensitive to wrong error scale: kappa off by 10 % shifts it by about
    0.1*sqrt(n). Lag-1: ``rho = sum(u_j u_j+1)/sum(u_j^2)``, ``z = (rho + 1/(n-1))*sqrt(n)``,
    approximately N(0,1) for white noise; it ignores the unequal visit spacing, so any
    variability on time scales above the visit spacing, periodic or not, raises it.
    """
    t0 = T[0]
    tend = T[n - 1]
    W = 0.0
    WX = 0.0
    SX = 0.0
    for i in range(n):
        W += WG[i]
        WX += WG[i] * X[i]
        SX += X[i]
    Winv = 1.0 / W
    ninv = 1.0 / n
    # best template per scaling as (signed squared numerator, denominator, numerator)
    bqg = -np.inf
    bdg = 1.0
    bng = 0.0
    bqs = -np.inf
    bds = 1.0
    bns = 0.0
    for k in range(widths.size):
        w = widths[k]
        half = 0.5 * w
        w4 = 4.0 * w
        w2 = 2.0 * w
        winv = 1.0 / w
        lo = 0
        hi = 0
        lo2 = 0
        hi2 = 0
        ci = 0
        while True:
            c = (t0 - w) + ci * half
            if c > tend + w:
                break
            while lo < n and T[lo] < c - w4:
                lo += 1
            while hi < n and T[hi] <= c + w4:
                hi += 1
            while lo2 < n and T[lo2] < c - w2:
                lo2 += 1
            while hi2 < n and T[hi2] <= c + w2:
                hi2 += 1
            nin = hi - lo
            if nin >= 5 or (nin >= 3 and hi2 - lo2 >= 3):
                Tv = T[lo:hi]
                Xv = X[lo:hi]
                Wv = WG[lo:hi]
                Hv = H[lo:hi]
                for i in range(nin):
                    tau = (Tv[i] - c) * winv
                    Hv[i] = 1.0 / (1.0 + tau * tau)
                a = 0.0
                b = 0.0
                cc = 0.0
                au = 0.0
                bu = 0.0
                cu = 0.0
                for i in range(nin):
                    h = Hv[i]
                    wh = Wv[i] * h
                    a += wh * Xv[i]
                    b += wh * h
                    cc += wh
                    au += h * Xv[i]
                    bu += h * h
                    cu += h
                den = b - cc * cc * Winv
                if den > T4_DEN_EPS * b:
                    num = a - cc * WX * Winv
                    qv = -num * abs(num)
                    if qv * bdg > bqg * den:
                        bqg = qv
                        bdg = den
                        bng = num
                        Io[I_T4] = k
                        Io[I_T4 + 1] = ci
                        Io[I_T4 + 2] = nin
                den = bu - cu * cu * ninv
                if den > T4_DEN_EPS * bu:
                    num = au - cu * SX * ninv
                    qv = -num * abs(num)
                    if qv * bds > bqs * den:
                        bqs = qv
                        bds = den
                        bns = num
                        Io[I_T4 + 3] = k
                        Io[I_T4 + 4] = ci
                        Io[I_T4 + 5] = nin
            ci += 1
    if bqg > -np.inf:
        Fo[F_T4] = -bng / np.sqrt(bdg)
        Fo[F_T4 + 1] = bng / bdg
    if bqs > -np.inf:
        Fo[F_T4 + 2] = -bns / (s_src * np.sqrt(bds))
        Fo[F_T4 + 3] = bns / bds


@njit(**_NB)
def _misc(n, X, SE, s_src, Fo):
    """E+ and lag-1 correlation in both scalings (definitions and caveats: ``_t4``)."""
    for sc in range(2):
        e = 0.0
        uu = 0.0
        ul = 0.0
        prev = 0.0
        for i in range(n):
            u = X[i] / SE[i] if sc == 0 else X[i] / s_src
            if u < 0.0:
                e += u * u
            uu += u * u
            if i > 0:
                ul += prev * u
            prev = u
        Fo[F_EPLUS + sc] = (e - 0.5 * n) / np.sqrt(1.25 * n)
        if uu > 0.0:
            rho = ul / uu
            Fo[F_RHO + sc] = rho
            Fo[F_RHOZ + sc] = (rho + 1.0 / (n - 1)) * np.sqrt(float(n))


@njit(**_NB)
def _band_resid(nall, t, m, e, kap, cfl, XB, WB, TMP):
    """Band residual about its own median and weights; returns the number of valid visits."""
    nv = 0
    for i in range(nall):
        if np.isfinite(m[i]) and np.isfinite(e[i]) and e[i] > 0.0 and np.isfinite(t[i]):
            TMP[nv] = m[i]
            nv += 1
    if nv == 0:
        return 0
    med = _median_inplace(TMP, nv)
    for i in range(nall):
        if np.isfinite(m[i]) and np.isfinite(e[i]) and e[i] > 0.0 and np.isfinite(t[i]):
            XB[i] = m[i] - med
            se = kap * e[i]
            WB[i] = 1.0 / (se * se + cfl * cfl)
        else:
            XB[i] = np.nan
            WB[i] = 0.0
    return nv


@njit(**_NB)
def _band_win(nall, t, XB, WB, t0, q, a, tpl, Fo, col):
    """Template amplitude of one band in a T1/T2 window: sum(w h x)/sum(w h^2) and error."""
    num = 0.0
    den = 0.0
    for i in range(nall):
        if WB[i] > 0.0:
            d = (t[i] - t0) / q
            j = int(np.floor(d))
            if j >= a and j <= a + 3:
                h = ALPHA[tpl, j - a] + BETA[tpl, j - a] * (d - j)
                num += WB[i] * h * XB[i]
                den += WB[i] * h * h
    if den > 0.0:
        Fo[col] = num / den
        Fo[col + 1] = 1.0 / np.sqrt(den)


@njit(**_NB)
def _band_t4(nall, t, XB, WB, c, w, Fo, col):
    """Profiled bump amplitude of one band for a T4 template and its error."""
    W = 0.0
    WX = 0.0
    a = 0.0
    b = 0.0
    cc = 0.0
    for i in range(nall):
        if WB[i] > 0.0:
            W += WB[i]
            WX += WB[i] * XB[i]
            if t[i] >= c - 4.0 * w and t[i] <= c + 4.0 * w:
                tau = (t[i] - c) * (1.0 / w)
                h = 1.0 / (1.0 + tau * tau)
                wh = WB[i] * h
                a += wh * XB[i]
                b += wh * h
                cc += wh
    if W > 0.0:
        den = b - cc * cc / W
        if den > T4_DEN_EPS * b:
            Fo[col] = (a - cc * WX / W) / den
            Fo[col + 1] = 1.0 / np.sqrt(den)


@njit(**_NB)
def _detect_one(nall, t, g, eg, bp, ebp, rp, erp, kap, cfl, lengths, widths, par, cn, S,
                IS, Fo, Io):
    """All T1-T4 and colour statistics of one source (rows sorted by time).

    Usable G visits: finite time, magnitude and error, error > 0 (callers pass NaN for
    visits without an unmasked transit). Fewer than ``par[P_MINVIS]`` usable visits: no
    scores (status 0). Unsorted times: no scores, status ``STATUS_UNSORTED``.

    Colour: slope of the (BP - RP) residual on the G residual (weighted by the colour
    error only; the G error attenuates the slope towards 0, so "grey" is favoured at low
    signal to noise), and the template amplitudes of BP and RP in the best T1, T2 and T4
    windows of scaling (g), each band about its own median, errors scaled by the band's
    kappa. A grey event has equal amplitudes in G, BP and RP. False colour signals:
    crowding (BP/RP are aperture-like and pick up neighbours), faint-end flux bias.
    """
    T = S[R_T]
    X = S[R_X]
    WG = S[R_WG]
    SE = S[R_SE]
    TMP = S[R_TMP]
    XF = S[R_XF]
    XB = S[R_XB]
    WB = S[R_WB]
    n = 0
    prev = -np.inf
    for i in range(nall):
        XF[i] = np.nan
        if np.isfinite(t[i]):
            if t[i] < prev:
                Io[I_STATUS] = STATUS_UNSORTED
                return
            prev = t[i]
            if np.isfinite(g[i]) and np.isfinite(eg[i]) and eg[i] > 0.0:
                n += 1
    Io[I_N] = n
    if n < par[P_MINVIS]:
        Io[I_STATUS] = 0
        return
    j = 0
    for i in range(nall):
        if np.isfinite(t[i]) and np.isfinite(g[i]) and np.isfinite(eg[i]) and eg[i] > 0.0:
            T[j] = t[i]
            X[j] = g[i]
            TMP[j] = g[i]
            se = kap[0] * eg[i]
            v = se * se + cfl[0] * cfl[0]
            SE[j] = np.sqrt(v)
            WG[j] = 1.0 / v
            j += 1
    med = _median_inplace(TMP, n)
    for i in range(n):
        X[i] = X[i] - med
        TMP[i] = abs(X[i])
    s_src = 1.4826 * _median_inplace(TMP, n) / _cn_of(cn, n)
    for i in range(n):
        TMP[i] = SE[i]
    floor = par[P_SFLOOR] * _median_inplace(TMP, n)
    status = STATUS_SCORED
    if s_src < floor:
        s_src = floor
        status |= STATUS_SFLOOR
    Io[I_STATUS] = status
    Fo[F_MED] = med
    Fo[F_SSRC] = s_src

    _scan_t12(n, T, X, WG, s_src, lengths, S[R_BIN:R_BIN + 9], IS[0], IS[1], Fo, Io)
    _t3(n, T, X, WG, SE, s_src, par[P_WINS], S[R_BIN], S[R_BIN + 1], S[R_BIN + 2], Fo, Io)
    _t4(n, T, X, WG, s_src, widths, TMP, Fo, Io)
    _misc(n, X, SE, s_src, Fo)

    # ---- colour
    t0 = T[0]
    j = 0
    for i in range(nall):
        if np.isfinite(t[i]) and np.isfinite(g[i]) and np.isfinite(eg[i]) and eg[i] > 0.0:
            XF[i] = X[j]
            j += 1
    # the colour residual needs both bands at once: the BP residuals and weights are kept
    # in the SE and WG rows, which are no longer needed (all rows have capacity >= nall).
    CB = SE
    CW = WG
    nbp = _band_resid(nall, t, bp, ebp, kap[1], cfl[1], XB, WB, TMP)
    mincol = par[P_MINCOL]
    if nbp >= mincol:
        for dr in range(2):
            c = dr * 2
            if Io[I_T12 + c * 4] >= 0:
                _band_win(nall, t, XB, WB, t0, lengths[Io[I_T12 + c * 4]] * 0.25,
                          Io[I_T12 + c * 4 + 1], Io[I_T12 + c * 4 + 2], Fo, F_CWIN + dr * 4)
        if Io[I_T4] >= 0:
            w = widths[Io[I_T4]]
            _band_t4(nall, t, XB, WB, (t0 - w) + Io[I_T4 + 1] * (0.5 * w), w, Fo, F_CWIN + 8)
    for i in range(nall):
        CB[i] = XB[i]
        CW[i] = WB[i]
    nrp = _band_resid(nall, t, rp, erp, kap[2], cfl[2], XB, WB, TMP)
    if nrp >= mincol:
        for dr in range(2):
            c = dr * 2
            if Io[I_T12 + c * 4] >= 0:
                _band_win(nall, t, XB, WB, t0, lengths[Io[I_T12 + c * 4]] * 0.25,
                          Io[I_T12 + c * 4 + 1], Io[I_T12 + c * 4 + 2], Fo,
                          F_CWIN + dr * 4 + 2)
        if Io[I_T4] >= 0:
            w = widths[Io[I_T4]]
            _band_t4(nall, t, XB, WB, (t0 - w) + Io[I_T4 + 1] * (0.5 * w), w, Fo,
                     F_CWIN + 10)
    if nbp >= mincol and nrp >= mincol:
        sw = 0.0
        sx = 0.0
        sy = 0.0
        nc = 0
        for i in range(nall):
            if CW[i] > 0.0 and WB[i] > 0.0 and np.isfinite(XF[i]):
                w = 1.0 / (1.0 / CW[i] + 1.0 / WB[i])
                sw += w
                sx += w * XF[i]
                sy += w * (CB[i] - XB[i])
                nc += 1
        Io[I_NCOL] = nc
        if nc >= mincol:
            xb = sx / sw
            yb = sy / sw
            sxx = 0.0
            sxy = 0.0
            for i in range(nall):
                if CW[i] > 0.0 and WB[i] > 0.0 and np.isfinite(XF[i]):
                    w = 1.0 / (1.0 / CW[i] + 1.0 / WB[i])
                    dx = XF[i] - xb
                    sxx += w * dx * dx
                    sxy += w * dx * ((CB[i] - XB[i]) - yb)
            if sxx > 0.0:
                Fo[F_CSLOPE] = sxy / sxx
                Fo[F_CSLOPE + 1] = 1.0 / np.sqrt(sxx)


@njit(**_NB)
def _max_len(off):
    m = 1
    for s in range(off.size - 1):
        d = off[s + 1] - off[s]
        if d > m:
            m = d
    return m


@njit(parallel=True, **_NB)
def detect_float(off, t, g, eg, bp, ebp, rp, erp, kappa, cfloor, lengths, widths, par, cn,
                 F, I):
    """T1-T4 for all sources of a CSR block of decoded visit series.

    ``off`` (n_src+1) CSR offsets; ``t`` days; magnitudes and errors per band (NaN =
    absent or no unmasked transit); ``kappa``, ``cfloor`` (n_src, 3) noise-model values of
    the source's group per band. ``F`` (n_src, NF) float64 and ``I`` (n_src, NI) int32 are
    filled (NaN / -1 where a statistic does not exist).
    """
    nsrc = off.size - 1
    maxn = _max_len(off)
    nch = (nsrc + CHUNK - 1) // CHUNK
    for c in prange(nch):
        S = np.empty((NSCR, maxn))
        IS = np.empty((NISCR, maxn), np.int64)
        for s in range(c * CHUNK, min(nsrc, (c + 1) * CHUNK)):
            a = off[s]
            b = off[s + 1]
            F[s, :] = np.nan
            I[s, :] = -1
            I[s, I_STATUS] = 0
            I[s, I_N] = 0
            if b > a:
                _detect_one(b - a, t[a:b], g[a:b], eg[a:b], bp[a:b], ebp[a:b], rp[a:b],
                            erp[a:b], kappa[s], cfloor[s], lengths, widths, par, cn, S,
                            IS, F[s], I[s])


@njit(parallel=True, **_NB)
def detect_v(off, t_q, g_q, bp_q, rp_q, eg_q, ebp_q, erp_q, n_g, n_xp, ref, kq, sig_table,
             kappa, cfloor, lengths, widths, par, cn, F, I):
    """As ``detect_float`` but straight from the quantised columns of product V.

    Decoding per source into thread-local scratch (spec 1.2): ``t = 1660 + t_q/32``;
    ``m = ref*2^-16 + q*2^-k`` (exact in float64); ``sigma = sig_table[e]`` (255 absent).
    A band value is used only if its count of unmasked transits is > 0 (``n_g`` low
    nibble; ``n_xp`` low nibble BP, high nibble RP). Working memory is 14 B per visit plus
    the scratch of one block per thread; no float copy of the shard exists.
    """
    nsrc = off.size - 1
    maxn = _max_len(off)
    nch = (nsrc + CHUNK - 1) // CHUNK
    rs = 1.0 / 65536.0
    for c in prange(nch):
        S = np.empty((NSCR, maxn))
        IS = np.empty((NISCR, maxn), np.int64)
        for s in range(c * CHUNK, min(nsrc, (c + 1) * CHUNK)):
            a = off[s]
            b = off[s + 1]
            F[s, :] = np.nan
            I[s, :] = -1
            I[s, I_STATUS] = 0
            I[s, I_N] = 0
            if b <= a:
                continue
            m = b - a
            # k > 16 marks a band that the source does not have (all its q are absent)
            sg = 1.0 / (1 << np.int64(kq[s, 0])) if kq[s, 0] <= 16 else 0.0
            sb = 1.0 / (1 << np.int64(kq[s, 1])) if kq[s, 1] <= 16 else 0.0
            sr = 1.0 / (1 << np.int64(kq[s, 2])) if kq[s, 2] <= 16 else 0.0
            rg = ref[s, 0] * rs
            rb = ref[s, 1] * rs
            rr = ref[s, 2] * rs
            D = S[R_DEC:R_DEC + 7]
            for i in range(m):
                r = a + i
                D[0, i] = 1660.0 + t_q[r] * 0.03125
                if g_q[r] == -32768 or eg_q[r] == 255 or (n_g[r] & 15) == 0 or sg == 0.0:
                    D[1, i] = np.nan
                    D[2, i] = np.nan
                else:
                    D[1, i] = rg + g_q[r] * sg
                    D[2, i] = sig_table[eg_q[r]]
                if bp_q[r] == -32768 or ebp_q[r] == 255 or (n_xp[r] & 15) == 0 or sb == 0.0:
                    D[3, i] = np.nan
                    D[4, i] = np.nan
                else:
                    D[3, i] = rb + bp_q[r] * sb
                    D[4, i] = sig_table[ebp_q[r]]
                if rp_q[r] == -32768 or erp_q[r] == 255 or (n_xp[r] >> 4) == 0 or sr == 0.0:
                    D[5, i] = np.nan
                    D[6, i] = np.nan
                else:
                    D[5, i] = rr + rp_q[r] * sr
                    D[6, i] = sig_table[erp_q[r]]
            _detect_one(m, D[0], D[1], D[2], D[3], D[4], D[5], D[6], kappa[s], cfloor[s],
                        lengths, widths, par, cn, S, IS, F[s], I[s])


@njit(parallel=True, **_NB)
def miss_stats(off, p, lnq, present, lnq_max, F, I):
    """T3(c): visits missed relative to the expectation from neighbours.

    Per source a time-ordered list of expected scan epochs (CSR ``off``) with the
    probability ``p_e`` that a source like it is detected in epoch e, ``lnq_e =
    -ln(1 - p_e)`` (computed by the caller with the deterministic log; clipped here at
    ``lnq_max``) and ``present`` (1 if the source has a transit in the epoch). Outputs:
    ``F[:,0] = Z_miss = (N_miss - sum(1-p))/sqrt(sum(p(1-p)))``; ``F[:,1] = R``, the
    largest ``sum(lnq)`` over a run of consecutive missed epochs; ``F[:,2]`` the same for
    the run that ends at the last expected epoch (disappearance; 0 if the last epoch is
    present). ``I[:,0] = N_exp``, ``I[:,1] = N_miss``.

    Null assumptions: detections in different epochs are independent Bernoulli(p_e) and
    p_e is right for this source. Then R and the tail score are minus the natural log of
    the probability of that particular run; the maximum over runs is not corrected here.
    ``p_e`` must come from neighbours of similar brightness, EXCLUDING the source itself
    (otherwise its own fading lowers p and hides it). False positives: field-edge epochs
    (the source's subpixel only partly scanned), crowding and windowing conflicts that
    depend on scan angle (misses then recur with the scan pattern and are not
    independent), epochs lost for a whole patch, sources near the detection limit whose
    p is lower than their neighbours' (magnitude bin too wide), high proper motion.
    """
    nsrc = off.size - 1
    for s in prange(nsrc):
        a = off[s]
        b = off[s + 1]
        F[s, :] = np.nan
        I[s, 0] = b - a
        I[s, 1] = 0
        if b <= a:
            continue
        nm = 0
        em = 0.0
        var = 0.0
        run = 0.0
        best = 0.0
        for e in range(a, b):
            pe = p[e]
            em += 1.0 - pe
            var += pe * (1.0 - pe)
            if present[e] == 0:
                nm += 1
                l = lnq[e]
                if l > lnq_max:
                    l = lnq_max
                run += l
                if run > best:
                    best = run
            else:
                run = 0.0
        I[s, 1] = nm
        if var > 0.0:
            F[s, 0] = (nm - em) / np.sqrt(var)
        F[s, 1] = best
        F[s, 2] = run
