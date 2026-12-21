"""Pure-numpy reference implementations of the numba kernels (tests only; slow).

Written independently of ``kernels`` (per-source Python loops over numpy slices) but
with the same arithmetic order where the spec requires bit-identical results: sums are
sequential (``np.cumsum(...)[-1]``), medians come from sorted arrays, log/asinh from the
numpy versions of ``detmath``.
"""
from __future__ import annotations

import math

import numpy as np

from .detmath import A_MAG, det_asinh, det_log2, det_log10, exp2_twelfths
from .kernels import (DGABSENT, EABSENT, KABSENT, MEDIAN_SIGMA_FACTOR, QABSENT, REFABSENT, T0)


def _seqsum(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.cumsum(x)[-1]) if x.size else 0.0


def _median(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    return float(x[n // 2]) if n % 2 else float(0.5 * (x[n // 2 - 1] + x[n // 2]))


def or_lists(offsets, values):
    return np.array([np.bitwise_or.reduce(values[a:b]) if b > a else 0
                     for a, b in zip(offsets[:-1], offsets[1:])], dtype=np.int32)


def rows_sorted(sid, t, tid):
    tkey = np.where(np.isfinite(t), t, np.inf)
    return bool(np.array_equal(np.lexsort((tid, tkey, sid)), np.arange(sid.size)))


def csr_sources(sid, t):
    u, start, cnt = np.unique(sid, return_index=True, return_counts=True)
    r1 = start + cnt
    nfin = np.array([np.isfinite(t[a:b]).sum() for a, b in zip(start, r1)], dtype=np.int64)
    return start.astype(np.int64), r1.astype(np.int64), (start + nfin).astype(np.int64)


def visit_slices(t, gap, tmax):
    out, a = [], 0
    for i in range(1, t.size):
        if t[i] - t[i - 1] >= gap or t[i] - t[a] >= tmax:
            out.append((a, i))
            a = i
    if t.size:
        out.append((a, t.size))
    return out


def _band_mean(f, e, tt, mode, wcap):
    f = f.astype(np.float64)
    e = e.astype(np.float64)
    n = f.size
    if mode == 0:
        w = 1.0 / (e * e)
        w = np.minimum(w, wcap * _median(w))
        W = _seqsum(w)
        F = _seqsum(w * f)
        T = _seqsum(w * tt)
        Q = _seqsum(w * w * e * e)
        return F / W, 1.0 / math.sqrt(W), T / W, w, W, Q
    sf = math.sqrt(_seqsum(e * e)) / n
    T = _seqsum(tt) / n
    if mode == 2:
        return _median(f), MEDIAN_SIGMA_FACTOR * sf, T, None, 0.0, 0.0
    return _seqsum(f) / n, sf, T, None, 0.0, 0.0


def visits(r0, r1v, rows, mflag, gap, tmax, mode, wcap, zpc, sb):
    """Same outputs as kernels.build_visits (voff, tv, mv, sm, mall, nu, nmk, wres)."""
    tv, mv, sm, mall, nu, nmk, nvis = [], [[], [], []], [[], [], []], [], [[], [], []], [], []
    wres = np.full(rows.t.size, np.nan)
    for a, b in zip(r0, r1v):
        sl = visit_slices(rows.t[a:b], gap, tmax)
        nvis.append(len(sl))
        for va, vb in sl:
            ra, rb = a + va, a + vb
            t_set = None
            for band in range(3):
                bit = 1 if band == 0 else 2
                f = rows.f[band, ra:rb]
                e = rows.e[band, ra:rb]
                valid = np.isfinite(f) & np.isfinite(e) & (e > 0)
                masked = (mflag[ra:rb] & bit) != 0
                un = valid & ~masked
                nu[band].append(int(un.sum()))
                if band == 0:
                    nmk.append(int((valid & masked).sum()))
                if not valid.any():
                    mv[band].append(np.nan)
                    sm[band].append(np.nan)
                    if band == 0:
                        mall.append(np.nan)
                    continue
                use = un if un.any() else valid
                tb = rows.tb[band, ra:rb]
                tt = np.where(np.isfinite(tb), tb, rows.t[ra:rb])
                fbar, sf, tbar, w, W, Q = _band_mean(f[use], e[use], tt[use], mode, wcap)
                two_s = 2.0 * sb[band]
                m = float(zpc[band] - A_MAG * det_asinh(np.array([fbar / two_s]))[0])
                mv[band].append(m)
                sm[band].append(A_MAG * sf / math.sqrt(fbar * fbar + two_s * two_s))
                if t_set is None:
                    t_set = tbar
                if band == 0:
                    idx = np.flatnonzero(use) + ra
                    if mode == 0 and idx.size >= 2:
                        ee = rows.e[0, idx].astype(np.float64)
                        var = ee * ee * (1.0 - 2.0 * w / W) + Q / (W * W)
                        ok = var > 0
                        wres[idx[ok]] = (rows.f[0, idx[ok]].astype(np.float64) - fbar) / np.sqrt(var[ok])
                    if un.any() and (valid & masked).any():
                        fa = _band_mean(f[valid], e[valid], tt[valid], mode, wcap)[0]
                        mall.append(float(zpc[0] - A_MAG * det_asinh(np.array([fa / two_s]))[0]))
                    else:
                        mall.append(m)
            tv.append(t_set if t_set is not None else _seqsum(rows.t[ra:rb]) / (rb - ra))
    voff = np.zeros(len(nvis) + 1, np.int64)
    np.cumsum(nvis, out=voff[1:])
    return (voff, np.array(tv, dtype=np.float64), np.array(mv, dtype=np.float64).reshape(3, -1),
            np.array(sm, dtype=np.float64).reshape(3, -1), np.array(mall, dtype=np.float64),
            np.array(nu, dtype=np.int32).reshape(3, -1), np.array(nmk, dtype=np.int32), wres)


def encode(voff, tv, mv, sm, mall, nu, nmk):
    S, V = voff.size - 1, tv.size
    ref = np.empty((3, S), np.int32)
    kk = np.empty((3, S), np.uint8)
    q = np.empty((3, V), np.int16)
    eq = np.empty((3, V), np.uint8)
    for s in range(S):
        a, b = voff[s], voff[s + 1]
        for band in range(3):
            m = mv[band, a:b]
            ok = np.isfinite(m)
            if not ok.any():
                ref[band, s] = REFABSENT
                kk[band, s] = KABSENT
                q[band, a:b] = QABSENT
                eq[band, a:b] = EABSENT
                continue
            refi = float(np.clip(np.rint(_median(m[ok]) * 65536.0), -2147483647.0, 2147483647.0))
            ref[band, s] = int(refi)
            refm = refi / 65536.0
            ms = _median(sm[band, a:b][ok])
            k = 16
            if ms > 0:
                k = min(k, int(math.floor(det_log2(np.array([16.0 / ms]))[0])))
            k = max(k, 0)
            maxdev = float(np.max(np.abs(m[ok] - refm)))
            while k > 0 and maxdev > 32767.0 * 2.0 ** -k:
                k -= 1
            kk[band, s] = k
            qq = np.clip(np.rint((m - refm) * math.ldexp(1.0, k)), -32767, 32767)
            ee = np.clip(np.rint(12.0 * det_log2(sm[band, a:b] / 1e-5)), 0, 254)
            q[band, a:b] = np.where(ok, np.nan_to_num(qq), QABSENT).astype(np.int16)
            eq[band, a:b] = np.where(ok, np.nan_to_num(ee), EABSENT).astype(np.uint8)
    tq = np.clip(np.nan_to_num(np.rint((tv - T0) * 32.0), nan=0.0), 0, 65535).astype(np.uint16)
    with np.errstate(invalid="ignore"):
        dgv = np.clip(np.rint(4.0 * (mall - mv[0]) / sm[0]), -127, 127)
    dg = np.where(np.isfinite(mv[0]), np.nan_to_num(dgv), DGABSENT).astype(np.int8)
    ng = (np.minimum(nu[0], 15) | (np.minimum(nmk, 15) << 4)).astype(np.uint8)
    nxp = (np.minimum(nu[1], 15) | (np.minimum(nu[2], 15) << 4)).astype(np.uint8)
    return {"t_q": tq, "q": q, "eq": eq, "dg_q": dg, "n_g": ng, "n_xp": nxp, "ref": ref, "k": kk}


def decode(voff, ref, kk, q, eq):
    V = q.shape[1]
    m = np.full((3, V), np.nan)
    sig = np.full((3, V), np.nan)
    for s in range(voff.size - 1):
        a, b = voff[s], voff[s + 1]
        for band in range(3):
            if kk[band, s] == KABSENT:
                continue
            ok = q[band, a:b] != QABSENT
            mm = ref[band, s] / 65536.0 + q[band, a:b].astype(np.float64) * 2.0 ** -int(kk[band, s])
            ss = 1e-5 * exp2_twelfths(eq[band, a:b])
            m[band, a:b] = np.where(ok, mm, np.nan)
            sig[band, a:b] = np.where(ok, ss, np.nan)
    return m, sig


def scatter(voff, m, sig, nused, cn):
    S = voff.size - 1
    s_out = np.full((3, S), np.nan)
    med_out = np.full((3, S), np.nan)
    n_out = np.zeros((3, S), np.int64)
    for s in range(S):
        a, b = voff[s], voff[s + 1]
        for band in range(3):
            ok = np.isfinite(m[band, a:b]) & (nused[band, a:b] > 0)
            n = int(ok.sum())
            n_out[band, s] = n
            if n == 0:
                continue
            x = m[band, a:b][ok]
            med = _median(x)
            med_out[band, s] = med
            if n < 3:
                continue
            r = (x - med) / sig[band, a:b][ok]
            mad = _median(np.abs(r - _median(r)))
            s_out[band, s] = 1.4826 * mad / (cn[n] if n < cn.size else cn[-1])
    return s_out, med_out, n_out


def log_bin(x, lo, inv_w, nbin):
    if not x > 0:
        return 0
    return int(np.clip(math.floor((det_log10(np.array([x]))[0] - lo) * inv_w), 0, nbin - 1))


def lin_bin(x, lo, inv_w, nbin):
    return int(np.clip(np.rint((x - lo) * inv_w), 0, nbin - 1))


def transit_z(r0, r1v, f, e, zpc, sb, kap, cfl=None):
    z = np.full(f.shape, np.nan)
    med = np.full((3, r0.size), np.nan)
    for s, (a, b) in enumerate(zip(r0, r1v)):
        for band in range(3):
            fv = f[band, a:b].astype(np.float64)
            ev = e[band, a:b].astype(np.float64)
            ok = np.isfinite(f[band, a:b]) & np.isfinite(e[band, a:b]) & (e[band, a:b] > 0)
            if not ok.any():
                continue
            two_s = 2.0 * sb[band]
            mi = zpc[band] - A_MAG * det_asinh(np.where(ok, fv, 0.0) / two_s)
            md = _median(mi[ok])
            med[band, s] = md
            si = A_MAG * ev / np.sqrt(fv * fv + two_s * two_s)
            with np.errstate(invalid="ignore"):
                c = 0.0 if cfl is None else cfl[band, s]
                zz = (mi - md) / np.sqrt((kap[band, s] * si) ** 2 + c * c)
            z[band, a:b] = np.where(ok, zz, np.nan)
    return z, med


def cell_epochs(csoff, cells, r0, r1v, t, z, bright, elig, sp, loc, crowd, P_shape,
                gap, n_src_min, tbin_w):
    """Reference of kernels.cell_epochs: (list of D dicts, P array)."""
    P = np.zeros(P_shape, np.int64)
    recs = []
    for c in range(csoff.size - 1):
        srcs = np.arange(csoff[c], csoff[c + 1])
        rows = [(t[r], r, s) for s in srcs for r in range(r0[s], r1v[s])]
        if not rows:
            continue
        rows.sort(key=lambda x: x[0])
        tt = np.array([x[0] for x in rows])
        breaks = np.flatnonzero(np.diff(tt) > gap) + 1
        for seg in np.split(np.arange(len(rows)), breaks):
            rr = np.array([rows[i][1] for i in seg])
            ss = np.array([rows[i][2] for i in seg])
            present = np.unique(ss)
            cnt_b = np.bincount(sp[present[bright[present]]], minlength=16)
            cover = int(sum(1 << p for p in range(16) if cnt_b[p] >= 2))
            ta, tz = tt[seg[0]], tt[seg[-1]]
            tmid = 0.5 * (ta + tz)
            tbi = int(np.clip(math.floor((tmid - T0) / tbin_w), 0, P_shape[2] - 1))
            n_exp = n_pres = 0
            for s in srcs:
                if elig[s] and (cover >> sp[s]) & 1:
                    n_exp += 1
                    P[loc[s], crowd[s], tbi, 0] += 1
                    if s in set(present.tolist()):
                        n_pres += 1
                        P[loc[s], crowd[s], tbi, 1] += 1

            def med_i1(x):
                x = x[np.isfinite(x)]
                if x.size == 0:
                    return -128
                return int(np.clip(np.rint(16.0 * _median(x)), -127, 127))

            zg = z[0, rr]
            zg = zg[np.isfinite(zg)]
            from .kernels import cover_components
            recs.append({"cell": int(cells[c]),
                         "t_q": int(np.clip(np.rint((tmid - T0) * 32.0), 0, 65535)),
                         "n_src": int(present.size), "cover": cover,
                         "med_z": med_i1(z[0, rr]), "f_hi": int(np.rint(255.0 * (zg > 3).sum() / zg.size)) if zg.size else 0,
                         "f_lo": int(np.rint(255.0 * (zg < -3).sum() / zg.size)) if zg.size else 0,
                         "n_exp": n_exp, "n_miss": n_exp - n_pres,
                         "med_z_bp": med_i1(z[1, rr]), "med_z_rp": med_i1(z[2, rr]),
                         "n_bright": int(bright[present].sum()),
                         "flags": (1 if cover_components(cover) > 1 else 0) | (2 if present.size < n_src_min else 0)})
    return recs, P
