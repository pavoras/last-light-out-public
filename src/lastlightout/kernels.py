"""numba kernels for product V and the S2 noise model (S2/S3 spec sections 1, 2, 4).

Layout ("CSR"): rows are sorted by (source_id, t, transit_id) with rows of non-finite t
last within each source. Source s owns rows ``r0[s] .. r1[s]-1``, of which
``r0[s] .. r1v[s]-1`` have a finite time; its visits are ``voff[s] .. voff[s+1]-1``.
Band arrays are (3, n) with band 0 = G, 1 = BP, 2 = RP. ``mflag`` per row: bit 0 = the
G value is masked, bit 1 = the BP/RP values are masked.

Determinism: every kernel is compiled with ``fastmath=False``; a source is always
computed by one thread, sums run in time order, medians come from sorted copies, and
log/asinh come from ``detmath``. Parallel kernels split sources into a fixed number of
chunks (independent of the thread count) and write to per-source slots; histograms are
filled serially. Every kernel has a pure-numpy reference in ``vref`` (tests assert
equality).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .detmath import A_MAG, det_asinh_nb, det_log2_nb, det_log10_nb, exp2_twelfths_nb

_NB = dict(nogil=True, cache=True, fastmath=False)
NCHUNK = 512                 # fixed number of source chunks per parallel call
T0 = 1660.0                  # time origin of t_q (days)
QABSENT = -32768             # q of an absent band
EABSENT = 255                # e_q of an absent band
KABSENT = 255                # k of an absent band
REFABSENT = -2147483648      # ref of an absent band
DGABSENT = -128              # dg_q of a visit without G
MEDIAN_SIGMA_FACTOR = 1.2533141373155003   # sqrt(pi/2): error of a median of n normals


# --------------------------------------------------------------------- helpers
@njit(**_NB)
def _isort(a, n):
    """In-place insertion sort of a[0:n]."""
    for i in range(1, n):
        x = a[i]
        j = i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x


@njit(**_NB)
def _sort_prefix(a, n):
    if n <= 32:
        _isort(a, n)
    else:
        a[:n] = np.sort(a[:n])


@njit(**_NB)
def _median_sorted(a, n):
    if n % 2 == 1:
        return a[n // 2]
    return 0.5 * (a[n // 2 - 1] + a[n // 2])


@njit(**_NB)
def _valid(fv, ev):
    return math.isfinite(fv) and math.isfinite(ev) and ev > 0.0


# --------------------------------------------------------------------- rows
@njit(**_NB)
def or_lists(offsets, values, out):
    """out[i] = bitwise OR of values[offsets[i]:offsets[i+1]] (0 for an empty list)."""
    for i in range(out.size):
        acc = 0
        for j in range(offsets[i], offsets[i + 1]):
            acc |= values[j]
        out[i] = acc


@njit(**_NB)
def rows_sorted(sid, t, tid):
    """True iff rows are ordered by (sid, t with non-finite last, tid)."""
    for i in range(1, sid.size):
        if sid[i] < sid[i - 1]:
            return False
        if sid[i] > sid[i - 1]:
            continue
        a = t[i - 1]
        b = t[i]
        fa = math.isfinite(a)
        fb = math.isfinite(b)
        if fa and not fb:
            continue
        if fb and not fa:
            return False
        if fa and fb:
            if b < a:
                return False
            if b > a:
                continue
        if tid[i] < tid[i - 1]:
            return False
    return True


@njit(**_NB)
def csr_sources(sid, t):
    """(starts, ends, ends_valid) of the runs of equal source_id; rows must be sorted."""
    n = sid.size
    ns = 0
    for i in range(n):
        if i == 0 or sid[i] != sid[i - 1]:
            ns += 1
    r0 = np.empty(ns, np.int64)
    r1 = np.empty(ns, np.int64)
    r1v = np.empty(ns, np.int64)
    k = -1
    for i in range(n):
        if i == 0 or sid[i] != sid[i - 1]:
            k += 1
            r0[k] = i
            r1v[k] = i
        r1[k] = i + 1
        if math.isfinite(t[i]):
            r1v[k] = i + 1
    return r0, r1, r1v


# --------------------------------------------------------------------- visits
@njit(parallel=True, **_NB)
def count_visits(r0, r1v, t, gap, tmax, nv):
    S = r0.size
    for s in prange(S):
        a = r0[s]
        b = r1v[s]
        if b <= a:
            nv[s] = 0
            continue
        n = 1
        tf = t[a]
        tp = t[a]
        for r in range(a + 1, b):
            ti = t[r]
            if ti - tp >= gap or ti - tf >= tmax:
                n += 1
                tf = ti
            tp = ti
        nv[s] = n


@njit(**_NB)
def _band_mean(ra, rb, b, bit, use_all, mode, wcap, t, tb, f, e, mflag, wbuf, sbuf, ibuf):
    """Mean of the valid band-b values of rows ra..rb-1 (unmasked only unless use_all).
    Returns (fbar, sigma_f, tbar, n, W, Q); buffers keep the used rows (ibuf) and
    weights (wbuf) of mode 0. Q = sum w^2 sigma^2."""
    n = 0
    for r in range(ra, rb):
        fv = f[b, r]
        ev = e[b, r]
        if not _valid(fv, ev):
            continue
        if (not use_all) and (mflag[r] & bit) != 0:
            continue
        ibuf[n] = r
        wbuf[n] = 1.0 / (np.float64(ev) * np.float64(ev))
        n += 1
    if mode == 0:
        for i in range(n):
            sbuf[i] = wbuf[i]
        _isort(sbuf, n)
        cap = wcap * _median_sorted(sbuf, n)
        W = 0.0
        F = 0.0
        T = 0.0
        Q = 0.0
        for i in range(n):
            r = ibuf[i]
            w = wbuf[i]
            if w > cap:
                w = cap
                wbuf[i] = w
            ev = np.float64(e[b, r])
            tt = tb[b, r]
            if not math.isfinite(tt):
                tt = t[r]
            W += w
            F += w * np.float64(f[b, r])
            T += w * tt
            Q += w * w * ev * ev
        return F / W, 1.0 / math.sqrt(W), T / W, n, W, Q
    S2 = 0.0
    F = 0.0
    T = 0.0
    for i in range(n):
        r = ibuf[i]
        ev = np.float64(e[b, r])
        tt = tb[b, r]
        if not math.isfinite(tt):
            tt = t[r]
        S2 += ev * ev
        F += np.float64(f[b, r])
        T += tt
        sbuf[i] = np.float64(f[b, r])
    sf = math.sqrt(S2) / n
    if mode == 2:
        _isort(sbuf, n)
        return _median_sorted(sbuf, n), MEDIAN_SIGMA_FACTOR * sf, T / n, n, 0.0, 0.0
    return F / n, sf, T / n, n, 0.0, 0.0


@njit(**_NB)
def _visit(ra, rb, v, mode, wcap, t, tb, f, e, mflag, zpc, sb, tv, mv, sm, mall, nu, nmk, wres,
           wbuf, sbuf, ibuf):
    t_set = False
    for b in range(3):
        bit = 1 if b == 0 else 2
        n_un = 0
        n_mk = 0
        for r in range(ra, rb):
            if _valid(f[b, r], e[b, r]):
                if (mflag[r] & bit) != 0:
                    n_mk += 1
                else:
                    n_un += 1
        nu[b, v] = n_un
        if b == 0:
            nmk[v] = n_mk
        if n_un + n_mk == 0:
            mv[b, v] = np.nan
            sm[b, v] = np.nan
            if b == 0:
                mall[v] = np.nan
            continue
        use_all = n_un == 0
        fbar, sf, tbar, n, W, Q = _band_mean(ra, rb, b, bit, use_all, mode, wcap, t, tb, f, e, mflag,
                                             wbuf, sbuf, ibuf)
        two_s = 2.0 * sb[b]
        m = zpc[b] - A_MAG * det_asinh_nb(fbar / two_s)
        mv[b, v] = m
        sm[b, v] = A_MAG * sf / math.sqrt(fbar * fbar + two_s * two_s)
        if not t_set:
            tv[v] = tbar
            t_set = True
        if b == 0:
            if mode == 0 and n >= 2:
                W2 = W * W
                for i in range(n):
                    r = ibuf[i]
                    ev = np.float64(e[0, r])
                    var = ev * ev * (1.0 - 2.0 * wbuf[i] / W) + Q / W2
                    if var > 0.0:
                        wres[r] = (np.float64(f[0, r]) - fbar) / math.sqrt(var)
            if n_un > 0 and n_mk > 0:
                fa, _sa, _ta, _na, _wa, _qa = _band_mean(ra, rb, 0, 1, True, mode, wcap, t, tb, f, e,
                                                         mflag, wbuf, sbuf, ibuf)
                mall[v] = zpc[0] - A_MAG * det_asinh_nb(fa / two_s)
            else:
                mall[v] = m
    if not t_set:
        T = 0.0
        for r in range(ra, rb):
            T += t[r]
        tv[v] = T / (rb - ra)


@njit(parallel=True, **_NB)
def build_visits(r0, r1v, voff, t, tb, f, e, mflag, gap, tmax, mode, wcap, zpc, sb,
                 tv, mv, sm, mall, nu, nmk, wres):
    """Visit means of every source (spec 1.1 steps 3-5). Outputs per visit: tv, mv[3], sm[3],
    mall (G mean of all valid transits), nu[3] (unmasked valid transits), nmk (masked valid G);
    per row: wres (within-visit G residual over its exact error; NaN where undefined)."""
    S = r0.size
    nch = min(S, NCHUNK)
    for c in prange(nch):
        s0 = c * S // nch
        s1 = (c + 1) * S // nch
        maxn = 1
        for s in range(s0, s1):
            if r1v[s] - r0[s] > maxn:
                maxn = r1v[s] - r0[s]
        wbuf = np.empty(maxn, np.float64)
        sbuf = np.empty(maxn, np.float64)
        ibuf = np.empty(maxn, np.int64)
        for s in range(s0, s1):
            a = r0[s]
            b = r1v[s]
            if b <= a:
                continue
            v = voff[s]
            va = a
            tf = t[a]
            tp = t[a]
            for r in range(a + 1, b + 1):
                close = r == b
                if not close:
                    ti = t[r]
                    close = (ti - tp >= gap) or (ti - tf >= tmax)
                if close:
                    _visit(va, r, v, mode, wcap, t, tb, f, e, mflag, zpc, sb, tv, mv, sm, mall, nu, nmk,
                           wres, wbuf, sbuf, ibuf)
                    v += 1
                    if r < b:
                        va = r
                        tf = t[r]
                if r < b:
                    tp = t[r]


# --------------------------------------------------------------------- quantisation
@njit(parallel=True, **_NB)
def encode_sources(voff, tv, mv, sm, mall, nu, nmk, tq, q, eq, dg, ng, nxp, ref, kk):
    """Quantise the visit means of every source (spec 1.1 step 6 and the 1.2 layout)."""
    S = voff.size - 1
    nch = min(S, NCHUNK)
    for c in prange(nch):
        s0 = c * S // nch
        s1 = (c + 1) * S // nch
        maxn = 1
        for s in range(s0, s1):
            if voff[s + 1] - voff[s] > maxn:
                maxn = voff[s + 1] - voff[s]
        buf = np.empty(maxn, np.float64)
        for s in range(s0, s1):
            va = voff[s]
            vb = voff[s + 1]
            for b in range(3):
                n = 0
                for j in range(va, vb):
                    if math.isfinite(mv[b, j]):
                        buf[n] = mv[b, j]
                        n += 1
                if n == 0:
                    ref[b, s] = REFABSENT
                    kk[b, s] = KABSENT
                    for j in range(va, vb):
                        q[b, j] = QABSENT
                        eq[b, j] = EABSENT
                    continue
                _sort_prefix(buf, n)
                refi = np.rint(_median_sorted(buf, n) * 65536.0)
                if refi > 2147483647.0:
                    refi = 2147483647.0
                if refi < -2147483647.0:
                    refi = -2147483647.0
                ref[b, s] = np.int32(refi)
                refm = refi / 65536.0
                n = 0
                for j in range(va, vb):
                    if math.isfinite(mv[b, j]):
                        buf[n] = sm[b, j]
                        n += 1
                _sort_prefix(buf, n)
                ms = _median_sorted(buf, n)
                k = 16
                if ms > 0.0:
                    kf = math.floor(det_log2_nb(16.0 / ms))
                    if kf < k:
                        k = int(kf)
                if k < 0:
                    k = 0
                maxdev = 0.0
                for j in range(va, vb):
                    if math.isfinite(mv[b, j]):
                        d = abs(mv[b, j] - refm)
                        if d > maxdev:
                            maxdev = d
                while k > 0 and maxdev > 32767.0 * math.ldexp(1.0, -k):
                    k -= 1
                kk[b, s] = k
                scale = math.ldexp(1.0, k)
                for j in range(va, vb):
                    if math.isfinite(mv[b, j]):
                        x = np.rint((mv[b, j] - refm) * scale)
                        if x > 32767.0:
                            x = 32767.0
                        if x < -32767.0:
                            x = -32767.0
                        q[b, j] = np.int16(x)
                        y = np.rint(12.0 * det_log2_nb(sm[b, j] / 1e-5))
                        if not (y >= 0.0):
                            y = 0.0
                        if y > 254.0:
                            y = 254.0
                        eq[b, j] = np.uint8(y)
                    else:
                        q[b, j] = QABSENT
                        eq[b, j] = EABSENT
            for j in range(va, vb):
                x = np.rint((tv[j] - T0) * 32.0)
                if not (x >= 0.0):
                    x = 0.0
                if x > 65535.0:
                    x = 65535.0
                tq[j] = np.uint16(x)
                if math.isfinite(mv[0, j]):
                    y = np.rint(4.0 * (mall[j] - mv[0, j]) / sm[0, j])
                    if y > 127.0:
                        y = 127.0
                    if y < -127.0:
                        y = -127.0
                    dg[j] = np.int8(y)
                else:
                    dg[j] = DGABSENT
                a0 = min(nu[0, j], 15)
                a1 = min(nmk[j], 15)
                ng[j] = np.uint8(a0 | (a1 << 4))
                b1 = min(nu[1, j], 15)
                b2 = min(nu[2, j], 15)
                nxp[j] = np.uint8(b1 | (b2 << 4))


@njit(parallel=True, **_NB)
def decode_visits(voff, ref, kk, q, eq, m, sig):
    """m = ref*2^-16 + q*2^-k (exact), sig = 1e-5 * 2^(eq/12); NaN for absent bands."""
    S = voff.size - 1
    for s in prange(S):
        for b in range(3):
            if kk[b, s] == KABSENT:
                for j in range(voff[s], voff[s + 1]):
                    m[b, j] = np.nan
                    sig[b, j] = np.nan
                continue
            refm = ref[b, s] / 65536.0
            step = math.ldexp(1.0, -np.int64(kk[b, s]))
            for j in range(voff[s], voff[s + 1]):
                if q[b, j] == QABSENT:
                    m[b, j] = np.nan
                    sig[b, j] = np.nan
                else:
                    m[b, j] = refm + q[b, j] * step
                    sig[b, j] = 1e-5 * exp2_twelfths_nb(int(eq[b, j]))


# --------------------------------------------------------------------- S2 per source
@njit(parallel=True, **_NB)
def source_scatter(voff, m, sig, nused, cn, s_out, med_out, n_out):
    """Per source and band, over visits with the band present and n_used > 0:
    med = median(m), r = (m - med)/sig, s = 1.4826 MAD(r) / c(n) (NaN if n < 3)."""
    S = voff.size - 1
    nch = min(S, NCHUNK)
    ncn = cn.size
    for c in prange(nch):
        s0 = c * S // nch
        s1 = (c + 1) * S // nch
        maxn = 1
        for s in range(s0, s1):
            if voff[s + 1] - voff[s] > maxn:
                maxn = voff[s + 1] - voff[s]
        buf = np.empty(maxn, np.float64)
        rbuf = np.empty(maxn, np.float64)
        for s in range(s0, s1):
            for b in range(3):
                n = 0
                for j in range(voff[s], voff[s + 1]):
                    if math.isfinite(m[b, j]) and nused[b, j] > 0:
                        buf[n] = m[b, j]
                        n += 1
                n_out[b, s] = n
                if n == 0:
                    med_out[b, s] = np.nan
                    s_out[b, s] = np.nan
                    continue
                _sort_prefix(buf, n)
                med = _median_sorted(buf, n)
                med_out[b, s] = med
                if n < 3:
                    s_out[b, s] = np.nan
                    continue
                n = 0
                for j in range(voff[s], voff[s + 1]):
                    if math.isfinite(m[b, j]) and nused[b, j] > 0:
                        rbuf[n] = (m[b, j] - med) / sig[b, j]
                        n += 1
                for i in range(n):
                    buf[i] = rbuf[i]
                _sort_prefix(buf, n)
                mr = _median_sorted(buf, n)
                for i in range(n):
                    buf[i] = abs(rbuf[i] - mr)
                _sort_prefix(buf, n)
                mad = _median_sorted(buf, n)
                cc = cn[n] if n < ncn else cn[ncn - 1]
                s_out[b, s] = 1.4826 * mad / cc


@njit(**_NB)
def _log_bin(x, lo, inv_w, nbin):
    if not (x > 0.0):
        return 0
    y = math.floor((det_log10_nb(x) - lo) * inv_w)
    if y < 0.0:
        return 0
    if y > nbin - 1:
        return nbin - 1
    return int(y)


@njit(**_NB)
def _lin_bin(x, lo, inv_w, nbin):
    y = np.rint((x - lo) * inv_w)
    if y < 0.0:
        return 0
    if y > nbin - 1:
        return nbin - 1
    return int(y)


@njit(**_NB)
def acc_hs(loc, s, H, lo, inv_w):
    """H[loc, band, bin] += 1 for every source and band with finite s (log10 bins)."""
    nbin = H.shape[2]
    for i in range(loc.size):
        for b in range(3):
            x = s[b, i]
            if x == x:
                H[loc[i], b, _log_bin(x, lo, inv_w, nbin)] += 1


@njit(**_NB)
def acc_hw(r0, r1, loc, wres, H, lo, inv_w):
    """H[loc, bin] += 1 for every row with a finite within-visit residual."""
    nbin = H.shape[1]
    for s in range(r0.size):
        g = loc[s]
        for r in range(r0[s], r1[s]):
            x = wres[r]
            if x == x:
                H[g, _lin_bin(x, lo, inv_w, nbin)] += 1


# Edges of the coarse per-group time-bin histogram of z (quantiles q16/q50/q84 are read off
# it by probit interpolation; see s2noise.exit_report).
ZT_EDGES = np.array([-10.0, -5.0, -3.0, -2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25,
                     0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0])


@njit(**_NB)
def _edge_bin(x, edges):
    k = 0
    while k < edges.size and x >= edges[k]:
        k += 1
    return k


@njit(**_NB)
def _usable(voff, i, b, m, nused, buf, jj):
    n = 0
    for j in range(voff[i], voff[i + 1]):
        if math.isfinite(m[b, j]) and nused[b, j] > 0:
            buf[n] = m[b, j]
            jj[n] = j
            n += 1
    return n


@njit(**_NB)
def acc_hz(voff, loc, tq, m, sig, nused, kappa, cfloor, mv, nmin, H, HT, lo, inv_w, tbin_q,
           edges):
    """Second pass (spec 2, H_z) over ALL sources with >= ``nmin`` usable visits in a band:

        z_j = (m_j - med_{-j}) / sqrt(se_j^2 + v(n-1) se~^2 / (n-1)),
        se_j = sqrt((kappa sig_j)^2 + c^2),

    ``med_{-j}`` the median of the source's other visits (so the visit does not pull its own
    reference), ``se~`` the source's median se and ``v(n) = n Var(median)/sigma^2`` (``mv``,
    -> pi/2): the reference's own variance, so z is N(0,1) for white noise with the model's
    errors at any n. H[g, band, nclass, bin] with nclass = min(n_used, 3) - 1, and the
    per-group time-resolved coarse histogram HT[g, band, tbin, edge bin] (tbin = t_q //
    tbin_q, clipped)."""
    nbin = H.shape[3]
    ntb = HT.shape[2]
    maxn = 1
    for i in range(voff.size - 1):
        if voff[i + 1] - voff[i] > maxn:
            maxn = voff[i + 1] - voff[i]
    buf = np.empty(maxn)
    jj = np.empty(maxn, np.int64)
    se = np.empty(maxn)
    tmp = np.empty(maxn)
    srt = np.empty(maxn)
    rank = np.empty(maxn, np.int64)
    for i in range(voff.size - 1):
        g = loc[i]
        for b in range(3):
            n = _usable(voff, i, b, m, nused, buf, jj)
            if n < nmin or n < 3:
                continue
            k = kappa[g, b]
            c = cfloor[g, b]
            for p in range(n):
                x = k * sig[b, jj[p]]
                se[p] = math.sqrt(x * x + c * c)
                tmp[p] = se[p]
            _sort_prefix(tmp, n)
            st = _median_sorted(tmp, n)
            order = np.argsort(buf[:n], kind="mergesort")
            for r in range(n):
                srt[r] = buf[order[r]]
                rank[order[r]] = r
            vm = mv[n - 1] if n - 1 < mv.size else 0.5 * math.pi
            vmed = vm * st * st / (n - 1)
            k1 = (n - 2) // 2
            k2 = (n - 1) // 2
            for p in range(n):
                r = rank[p]
                a1 = srt[k1] if k1 < r else srt[k1 + 1]
                a2 = srt[k2] if k2 < r else srt[k2 + 1]
                z = (buf[p] - 0.5 * (a1 + a2)) / math.sqrt(se[p] * se[p] + vmed)
                j = jj[p]
                nc = min(nused[b, j], 3) - 1
                H[g, b, nc, _lin_bin(z, lo, inv_w, nbin)] += 1
                tb = min(np.int64(tq[j]) // tbin_q, ntb - 1)
                HT[g, b, tb, _edge_bin(z, edges)] += 1


@njit(**_NB)
def acc_hc(voff, loc, m, sig, nused, s, kappa_w, nmin, H, lo, inv_w):
    """Additive-floor statistic (G band): per source with >= ``nmin`` usable visits and
    finite s, v = se~^2 (s^2 - kappa_w^2) with se~ the median quoted error, binned as
    x = sign(v) log10(1 + |v|/1e-8) (monotone, so the median of x gives the median of v).
    H[g, bin]."""
    nbin = H.shape[1]
    maxn = 1
    for i in range(voff.size - 1):
        if voff[i + 1] - voff[i] > maxn:
            maxn = voff[i + 1] - voff[i]
    buf = np.empty(maxn)
    jj = np.empty(maxn, np.int64)
    for i in range(voff.size - 1):
        si = s[0, i]
        kw = kappa_w[loc[i]]
        if not (si == si) or not (kw == kw):
            continue
        n = _usable(voff, i, 0, m, nused, buf, jj)
        if n < nmin:
            continue
        for p in range(n):
            buf[p] = sig[0, jj[p]]
        _sort_prefix(buf, n)
        st = _median_sorted(buf, n)
        v = st * st * (si * si - kw * kw)
        x = det_log10_nb(1.0 + abs(v) / 1e-8)
        if v < 0.0:
            x = -x
        H[loc[i], _lin_bin(x, lo, inv_w, nbin)] += 1


@njit(parallel=True, **_NB)
def transit_z(r0, r1v, f, e, zpc, sb, kap, cfl, z, med):
    """Per transit and band: z = (m_i - med_src)/sqrt((kappa sigma_i)^2 + c^2) (the S2
    error model of the detection kernels; kappa, c per source and band), med_src = median
    of the source's valid transit magnitudes of that band (masked ones included)."""
    S = r0.size
    nch = min(S, NCHUNK)
    for c in prange(nch):
        s0 = c * S // nch
        s1 = (c + 1) * S // nch
        maxn = 1
        for s in range(s0, s1):
            if r1v[s] - r0[s] > maxn:
                maxn = r1v[s] - r0[s]
        buf = np.empty(maxn, np.float64)
        for s in range(s0, s1):
            for b in range(3):
                two_s = 2.0 * sb[b]
                n = 0
                for r in range(r0[s], r1v[s]):
                    fv = np.float64(f[b, r])
                    if _valid(f[b, r], e[b, r]):
                        buf[n] = zpc[b] - A_MAG * det_asinh_nb(fv / two_s)
                        n += 1
                if n == 0:
                    med[b, s] = np.nan
                    for r in range(r0[s], r1v[s]):
                        z[b, r] = np.nan
                    continue
                _sort_prefix(buf, n)
                md = _median_sorted(buf, n)
                med[b, s] = md
                k = kap[b, s]
                c2 = cfl[b, s] * cfl[b, s]
                for r in range(r0[s], r1v[s]):
                    fv = np.float64(f[b, r])
                    ev = np.float64(e[b, r])
                    if _valid(f[b, r], e[b, r]):
                        mi = zpc[b] - A_MAG * det_asinh_nb(fv / two_s)
                        si = A_MAG * ev / math.sqrt(fv * fv + two_s * two_s)
                        ks = k * si
                        z[b, r] = (mi - md) / math.sqrt(ks * ks + c2)
                    else:
                        z[b, r] = np.nan


# --------------------------------------------------------------------- D table and P
@njit(**_NB)
def _xy(p):
    return (p & 1) | (((p >> 2) & 1) << 1), ((p >> 1) & 1) | (((p >> 3) & 1) << 1)


@njit(**_NB)
def cover_components(cover):
    """Number of 4-connected components of the set bits of a 16-bit subpixel bitmap
    (nested order inside a level-8 cell)."""
    seen = 0
    ncomp = 0
    stack = np.empty(16, np.int64)
    for p0 in range(16):
        if not (cover >> p0) & 1 or (seen >> p0) & 1:
            continue
        ncomp += 1
        seen |= 1 << p0
        top = 0
        stack[0] = p0
        top = 1
        while top > 0:
            top -= 1
            p = stack[top]
            x, y = _xy(p)
            for p2 in range(16):
                if not (cover >> p2) & 1 or (seen >> p2) & 1:
                    continue
                x2, y2 = _xy(p2)
                if abs(x2 - x) + abs(y2 - y) == 1:
                    seen |= 1 << p2
                    stack[top] = p2
                    top += 1
    return ncomp


@njit(**_NB)
def _med_i1(buf, n):
    if n == 0:
        return np.int8(-128)
    _sort_prefix(buf, n)
    y = np.rint(16.0 * _median_sorted(buf, n))
    if y > 127.0:
        y = 127.0
    if y < -127.0:
        y = -127.0
    return np.int8(y)


@njit(**_NB)
def cell_epochs(csoff, cells, r0, r1v, t, z, bright, elig, sp, loc, crowd, P,
                gap, n_src_min, tbin_w,
                d_cell, d_tq, d_nsrc, d_cover, d_medz, d_fhi, d_flo, d_nexp, d_nmiss,
                d_medbp, d_medrp, d_nbright, d_flags):
    """Patch-epoch table D and presence counts P (spec 2) for the cells of one block.
    Cell c owns sources csoff[c] .. csoff[c+1]-1. Returns the number of D records."""
    nd = 0
    ntb = P.shape[2]
    for c in range(csoff.size - 1):
        sa = csoff[c]
        sb_ = csoff[c + 1]
        ns = sb_ - sa
        nrow = 0
        for s in range(sa, sb_):
            nrow += r1v[s] - r0[s]
        if nrow == 0:
            continue
        tt = np.empty(nrow, np.float64)
        rr = np.empty(nrow, np.int64)
        ss = np.empty(nrow, np.int64)
        k = 0
        for s in range(sa, sb_):
            for r in range(r0[s], r1v[s]):
                tt[k] = t[r]
                rr[k] = r
                ss[k] = s - sa
                k += 1
        order = np.argsort(tt, kind="mergesort")
        # eligible sources per subpixel
        n_elig = np.zeros(16, np.int64)
        for s in range(sa, sb_):
            if elig[s]:
                n_elig[sp[s]] += 1
        sp_off = np.zeros(17, np.int64)
        for p in range(16):
            sp_off[p + 1] = sp_off[p] + n_elig[p]
        sp_list = np.empty(sp_off[16], np.int64)
        fill = sp_off[:16].copy()
        for s in range(sa, sb_):
            if elig[s]:
                sp_list[fill[sp[s]]] = s - sa
                fill[sp[s]] += 1
        stamp = np.full(ns, -1, np.int64)
        zb0 = np.empty(nrow, np.float64)
        zb1 = np.empty(nrow, np.float64)
        zb2 = np.empty(nrow, np.float64)
        cnt_b = np.zeros(16, np.int64)
        k0 = 0
        ep = 0
        while k0 < nrow:
            k1 = k0 + 1
            while k1 < nrow and tt[order[k1]] - tt[order[k1 - 1]] <= gap:
                k1 += 1
            ta = tt[order[k0]]
            tz = tt[order[k1 - 1]]
            n_src = 0
            n_bright = 0
            for p in range(16):
                cnt_b[p] = 0
            n0 = 0
            n1 = 0
            n2 = 0
            nhi = 0
            nlo = 0
            for kk in range(k0, k1):
                o = order[kk]
                r = rr[o]
                sl = ss[o]
                s = sl + sa
                if stamp[sl] != ep:
                    stamp[sl] = ep
                    n_src += 1
                    if bright[s]:
                        n_bright += 1
                        cnt_b[sp[s]] += 1
                x = z[0, r]
                if x == x:
                    zb0[n0] = x
                    n0 += 1
                    if x > 3.0:
                        nhi += 1
                    elif x < -3.0:
                        nlo += 1
                x = z[1, r]
                if x == x:
                    zb1[n1] = x
                    n1 += 1
                x = z[2, r]
                if x == x:
                    zb2[n2] = x
                    n2 += 1
            cover = 0
            for p in range(16):
                if cnt_b[p] >= 2:
                    cover |= 1 << p
            tmid = 0.5 * (ta + tz)
            tbf = math.floor((tmid - T0) / tbin_w)
            tbi = 0 if tbf < 0.0 else (ntb - 1 if tbf > ntb - 1 else int(tbf))
            n_exp = 0
            n_pres = 0
            for p in range(16):
                if (cover >> p) & 1:
                    for i in range(sp_off[p], sp_off[p + 1]):
                        sl = sp_list[i]
                        s = sl + sa
                        n_exp += 1
                        P[loc[s], crowd[s], tbi, 0] += 1
                        if stamp[sl] == ep:
                            n_pres += 1
                            P[loc[s], crowd[s], tbi, 1] += 1
            d_cell[nd] = cells[c]
            y = np.rint((tmid - T0) * 32.0)
            d_tq[nd] = 0 if not (y >= 0.0) else (65535 if y > 65535.0 else int(y))
            d_nsrc[nd] = min(n_src, 65535)
            d_cover[nd] = cover
            d_medz[nd] = _med_i1(zb0, n0)
            d_medbp[nd] = _med_i1(zb1, n1)
            d_medrp[nd] = _med_i1(zb2, n2)
            if n0 > 0:
                d_fhi[nd] = int(np.rint(255.0 * nhi / n0))
                d_flo[nd] = int(np.rint(255.0 * nlo / n0))
            else:
                d_fhi[nd] = 0
                d_flo[nd] = 0
            d_nexp[nd] = min(n_exp, 65535)
            d_nmiss[nd] = min(n_exp - n_pres, 65535)
            d_nbright[nd] = min(n_bright, 65535)
            fl = 0
            if cover_components(cover) > 1:
                fl |= 1
            if n_src < n_src_min:
                fl |= 2
            d_flags[nd] = fl
            nd += 1
            ep += 1
            k0 = k1
    return nd


# --------------------------------------------------------------------- J1 transit statistics
@njit(**_NB)
def flag_counts(r0, r1v, voff_rows, nvis, z, flags, loc, C):
    """Spec 1.3 mask-bit counters from lossless rows (G band). For every valid G transit,
    flag column c (0..3) and bit (0..31), set/clear: C[loc, c, bit, set, k] with
    k = 0 n, 1 isolated, 2 confirmed, 3 single. ``voff_rows`` holds, per visit in row
    order, the first row of the visit; visits of source s are vstart[s]..vstart[s]+nvis[s]."""
    vs = 0
    buf = np.empty(4096, np.float64)
    for s in range(r0.size):
        g = loc[s]
        for v in range(vs, vs + nvis[s]):
            ra = voff_rows[v]
            rb = voff_rows[v + 1] if v + 1 < vs + nvis[s] else r1v[s]
            for r in range(ra, rb):
                zi = z[0, r]
                if zi != zi:
                    continue
                iso = False
                conf = False
                single = False
                if abs(zi) > 5.0:
                    n = 0
                    for r2 in range(ra, rb):
                        if r2 != r and z[0, r2] == z[0, r2] and n < 4096:
                            buf[n] = z[0, r2]
                            n += 1
                    if n == 0:
                        single = True
                    else:
                        sg = 1.0 if zi > 0.0 else -1.0
                        for i in range(n):
                            buf[i] = abs(buf[i])
                        _sort_prefix(buf, n)
                        if _median_sorted(buf, n) < 2.0:
                            iso = True
                        n = 0
                        for r2 in range(ra, rb):
                            if r2 != r and z[0, r2] == z[0, r2] and n < 4096:
                                buf[n] = sg * z[0, r2]
                                n += 1
                        _sort_prefix(buf, n)
                        if _median_sorted(buf, n) > 3.0:
                            conf = True
                for cidx in range(4):
                    val = flags[cidx, r]
                    for bit in range(32):
                        st = (val >> bit) & 1
                        C[g, cidx, bit, st, 0] += 1
                        if iso:
                            C[g, cidx, bit, st, 1] += 1
                        if conf:
                            C[g, cidx, bit, st, 2] += 1
                        if single:
                            C[g, cidx, bit, st, 3] += 1
        vs += nvis[s]


@njit(**_NB)
def visit_starts(r0, r1v, t, gap, tmax, nvis, out):
    """First row of every visit (in source order); nvis[s] visits of source s."""
    k = 0
    for s in range(r0.size):
        a = r0[s]
        b = r1v[s]
        if b <= a:
            continue
        out[k] = a
        k += 1
        tf = t[a]
        tp = t[a]
        for r in range(a + 1, b):
            ti = t[r]
            if ti - tp >= gap or ti - tf >= tmax:
                out[k] = r
                k += 1
                tf = ti
            tp = ti
    return k


@njit(**_NB)
def gap_hists(r0, r1v, t, vstart, nvis, beta_src, Hgap, Hdur, Hnt, lo, inv_w):
    """Consecutive-transit gaps (log10 bins), visit durations (log10 bins, 0 -> bin 0) and
    transits per visit (0..Hnt.shape[1]-1, saturating), per |beta| band."""
    nbin = Hgap.shape[1]
    nmax = Hnt.shape[1] - 1
    vs = 0
    for s in range(r0.size):
        bb = beta_src[s]
        for r in range(r0[s] + 1, r1v[s]):
            Hgap[bb, _log_bin(t[r] - t[r - 1], lo, inv_w, nbin)] += 1
        for v in range(vs, vs + nvis[s]):
            ra = vstart[v]
            rb = vstart[v + 1] if v + 1 < vs + nvis[s] else r1v[s]
            Hdur[bb, _log_bin(t[rb - 1] - t[ra], lo, inv_w, nbin)] += 1
            Hnt[bb, min(rb - ra, nmax)] += 1
        vs += nvis[s]
