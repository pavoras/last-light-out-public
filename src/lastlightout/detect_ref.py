"""Pure-numpy reference implementations of the S3 kernels (brute force, one source).

Written independently of the binned / two-pointer kernels: every window, split or
template is evaluated directly from the visits, O(windows x visits). Used by the tests
(agreement to 1e-9) and by the benchmark cross-check; far too slow for production.
The window grids, validity rules and tie-breaking (first maximum in the order length,
start, template) are the definitions of ``detect_kernels`` and ``detect_post``.
"""
from __future__ import annotations

import numpy as np

from . import detect_kernels as K
from . import detect_post as DP


# Float columns that do not depend on which of several exactly tied windows is reported
# (different windows holding the same visits, or proportional templates, give the same
# score up to rounding; the amplitude, S_loo and the window indices then differ).
TIE_FREE_F = ([K.F_MED, K.F_SSRC] + [K.F_T12 + c * 3 for c in range(4)]
              + list(range(K.F_CP, K.F_T4)) + [K.F_T4, K.F_T4 + 2]
              + list(range(K.F_EPLUS, K.F_CSLOPE)))


_TAB = {}


def tables():
    """(c(n), v(n)) of the default S3 config."""
    if not _TAB:
        from .detect import load_config
        cfg = load_config()
        _TAB["cn"], _TAB["mv"] = cfg["_cn"], cfg["_medvar"]
    return _TAB["cn"], _TAB["mv"]


def cn_of(n):
    cn = tables()[0]
    return cn[n] if n < cn.size else cn[-1]


def mv_of(n):
    mv = tables()[1]
    return mv[n] if n < mv.size else np.pi / 2


def supported(tpl, pos):
    """Number of visits (quarter positions ``pos``) in the support of template ``tpl``."""
    return int(K.SUP[tpl][np.asarray(pos, np.int64)].sum())


def prep(t, g, eg, kap, cfl, par):
    """Usable visits, residual, effective error and source scale; None if not scored."""
    t = np.asarray(t, float)
    g = np.asarray(g, float)
    eg = np.asarray(eg, float)
    ok = np.isfinite(t) & np.isfinite(g) & np.isfinite(eg) & (eg > 0)
    n = int(ok.sum())
    if n < par[K.P_MINVIS]:
        return None
    T = t[ok]
    med = np.median(g[ok])
    X = g[ok] - med
    SE = np.sqrt((kap * eg[ok]) ** 2 + cfl * cfl)
    s = 1.4826 * np.median(np.abs(X)) / cn_of(n)
    floor = par[K.P_SFLOOR] * np.median(SE)
    floored = s < floor
    return dict(T=T, X=X, SE=SE, W=1.0 / SE ** 2, med=med, s=max(s, floor), floored=floored,
                ok=ok, n=n)


def template(tpl, v):
    """Template value at v in [0,1) straight from its formula."""
    if tpl == 0:
        return np.ones_like(v)
    if tpl == 1:
        return 1.0 - np.abs(2.0 * v - 1.0)
    if tpl == 2:
        return 1.0 - v
    return v


def scan_all(T, X, W, s, lengths):
    """All window scores. Rows: (k, a, tpl, n_in, S_g, A_g, S_s, A_s), NaN if undefined."""
    n = T.size
    rows = []
    for k, L in enumerate(lengths):
        q = L * 0.25
        d = (T - T[0]) / q
        j = np.floor(d).astype(np.int64)
        vp = d - j
        for a in range(-3, int(j[-1])):          # last start t_end - L/4
            m = (j >= a) & (j <= a + 3)
            nin = int(m.sum())
            if nin < 2 or n - nin < 3:
                continue
            v = ((j[m] - a) + vp[m]) / 4.0
            for tpl in range(4):
                if supported(tpl, j[m] - a) < K.MIN_SUPPORT:
                    continue
                h = template(tpl, v)
                dg = np.sum(W[m] * h * h)
                ds = np.sum(h * h)
                sg = ag = ss = as_ = np.nan
                if dg > K.DEN_EPS * W[m].sum():
                    ng = np.sum(W[m] * h * X[m])
                    sg, ag = ng / np.sqrt(dg), ng / dg
                if ds > K.DEN_EPS * nin:
                    ns = np.sum(h * X[m])
                    ss, as_ = ns / (s * np.sqrt(ds)), ns / ds
                rows.append((k, a, tpl, nin, sg, ag, ss, as_))
    return np.array(rows, float).reshape(-1, 8)


def loo(T, X, W, s, lengths, k, a, tpl, sign, gscale):
    q = lengths[k] * 0.25
    d = (T - T[0]) / q
    j = np.floor(d).astype(np.int64)
    m = (j >= a) & (j <= a + 3)
    h = template(tpl, ((j[m] - a) + (d - j)[m]) / 4.0)
    w = W[m] if gscale else np.ones(int(m.sum()))
    c = sign * w * h * X[m]
    dd = w * h * h
    i = int(np.argmax(c))
    rest = dd.sum() - dd[i]
    if not rest > K.DEN_EPS * dd.sum():
        return 0.0
    out = (c.sum() - c[i]) / np.sqrt(rest)
    return out if gscale else out / s


def scan_best(T, X, W, s, lengths):
    """Best window per (direction, scaling) -> dict c -> (S, A, S_loo, k, a, tpl, n_in)."""
    R = scan_all(T, X, W, s, lengths)
    out = {}
    for dr in range(2):
        for sc in range(2):
            col = 4 + 2 * sc
            if R.shape[0] == 0 or np.all(np.isnan(R[:, col])):
                continue
            v = R[:, col] if dr == 0 else -R[:, col]
            v = np.where(np.isnan(v), -np.inf, v)
            i = int(np.argmax(v))
            k, a, tpl, nin = (int(z) for z in R[i, :4])
            sl = loo(T, X, W, s, lengths, k, a, tpl, 1.0 if dr == 0 else -1.0, sc == 0)
            out[dr * 2 + sc] = (v[i], R[i, col + 1], sl, k, a, tpl, nin)
    return out


def t3(T, X, W, SE, s, wins):
    n = T.size
    cg = np.full(n, np.nan)
    cs = np.full(n, np.nan)
    for k in range(3, n - 2):
        wl, wr = W[:k].sum(), W[k:].sum()
        cg[k] = ((W[k:] * X[k:]).sum() / wr - (W[:k] * X[:k]).sum() / wl) / np.sqrt(1 / wl + 1 / wr)
        cs[k] = (X[k:].mean() - X[:k].mean()) / (s * np.sqrt(1.0 / k + 1.0 / (n - k)))
    out = dict(fade_g=np.nanmax(cg), k_fade_g=int(np.nanargmax(cg)),
               bright_g=np.nanmax(-cg), k_bright_g=int(np.nanargmax(-cg)),
               fade_s=np.nanmax(cs), k_fade_s=int(np.nanargmax(cs)),
               bright_s=np.nanmax(-cs), k_bright_s=int(np.nanargmax(-cs)))
    tb = (W * T).sum() / W.sum()
    dt = T - tb
    stt = (W * dt * dt).sum()
    xw = np.clip(X / SE, -wins, wins) * SE
    out.update(z_g=(W * dt * X).sum() / np.sqrt(stt), zw_g=(W * dt * xw).sum() / np.sqrt(stt),
               slope=(W * dt * X).sum() / stt)
    du = T - T.mean()
    utt = (du * du).sum()
    out.update(z_s=(du * X).sum() / (s * np.sqrt(utt)),
               zw_s=(du * np.clip(X, -wins * s, wins * s)).sum() / (s * np.sqrt(utt)))
    return out


def t4_all(T, X, W, s, widths):
    """All T4 template scores. Rows: (k, ci, n_in, S_g, A_g, S_s, A_s)."""
    n = T.size
    rows = []
    for k, w in enumerate(widths):
        ci = 0
        while True:
            c = (T[0] - w) + ci * (0.5 * w)
            if c > T[-1] + w:
                break
            m = (T >= c - 4.0 * w) & (T <= c + 4.0 * w)
            nin = int(m.sum())
            tau = (T[m] - c) * (1.0 / w)
            n2 = int(((T >= c - 2.0 * w) & (T <= c + 2.0 * w)).sum())
            if nin >= 3 and (n2 >= 3 or nin >= 5):
                h = np.zeros(n)
                h[m] = 1.0 / (1.0 + tau * tau)
                sg = ag = ss = as_ = np.nan
                b = (W * h * h).sum()
                hb = (W * h).sum() / W.sum()
                den = b - (W * h).sum() ** 2 / W.sum()
                if den > K.T4_DEN_EPS * b:
                    ht = h - hb
                    num = (W * ht * X).sum()
                    den = (W * ht * ht).sum()
                    sg, ag = -num / np.sqrt(den), num / den
                bu = (h * h).sum()
                den = bu - h.sum() ** 2 / n
                if den > K.T4_DEN_EPS * bu:
                    ht = h - h.mean()
                    num = (ht * X).sum()
                    den = (ht * ht).sum()
                    ss, as_ = -num / (s * np.sqrt(den)), num / den
                rows.append((k, ci, nin, sg, ag, ss, as_))
            ci += 1
    return np.array(rows, float).reshape(-1, 7)


def misc(X, SE, s):
    out = {}
    n = X.size
    for name, u in (("g", X / SE), ("s", X / s)):
        out["eplus_" + name] = ((np.minimum(u, 0) ** 2).sum() - n / 2) / np.sqrt(1.25 * n)
        rho = (u[:-1] * u[1:]).sum() / (u * u).sum()
        out["rho_" + name] = rho
        out["rhoz_" + name] = (rho + 1.0 / (n - 1)) * np.sqrt(n)
    return out


def detect_source(t, g, eg, kap, cfl, lengths, widths, par):
    """Reference F and I rows (G-band statistics only; colour columns stay NaN / -1)."""
    F = np.full(K.NF, np.nan)
    I = np.full(K.NI, -1, np.int64)
    I[K.I_STATUS] = 0
    p = prep(t, g, eg, kap, cfl, par)
    I[K.I_N] = int((np.isfinite(t) & np.isfinite(g) & np.isfinite(eg) & (np.asarray(eg) > 0)).sum())
    if p is None:
        return F, I
    T, X, W, SE, s = p["T"], p["X"], p["W"], p["SE"], p["s"]
    I[K.I_STATUS] = K.STATUS_SCORED | (K.STATUS_SFLOOR if p["floored"] else 0)
    F[K.F_MED], F[K.F_SSRC] = p["med"], s
    for c, r in scan_best(T, X, W, s, lengths).items():
        F[K.F_T12 + c * 3:K.F_T12 + c * 3 + 3] = r[:3]
        I[K.I_T12 + c * 4:K.I_T12 + c * 4 + 4] = r[3:]
    r = t3(T, X, W, SE, s, par[K.P_WINS])
    F[K.F_CP:K.F_CP + 4] = r["fade_g"], r["fade_s"], r["bright_g"], r["bright_s"]
    I[K.I_CP:K.I_CP + 4] = r["k_fade_g"], r["k_fade_s"], r["k_bright_g"], r["k_bright_s"]
    F[K.F_TREND:K.F_TREND + 4] = r["z_g"], r["z_s"], r["zw_g"], r["zw_s"]
    F[K.F_SLOPE] = r["slope"]
    R = t4_all(T, X, W, s, widths)
    for sc in range(2):
        col = 3 + 2 * sc
        if R.shape[0] and not np.all(np.isnan(R[:, col])):
            i = int(np.nanargmax(R[:, col]))
            F[K.F_T4 + 2 * sc:K.F_T4 + 2 * sc + 2] = R[i, col:col + 2]
            I[K.I_T4 + 3 * sc:K.I_T4 + 3 * sc + 3] = R[i, :3]
    m = misc(X, SE, s)
    F[K.F_EPLUS:K.F_EPLUS + 2] = m["eplus_g"], m["eplus_s"]
    F[K.F_RHO:K.F_RHO + 2] = m["rho_g"], m["rho_s"]
    F[K.F_RHOZ:K.F_RHOZ + 2] = m["rhoz_g"], m["rhoz_s"]
    return F, I


def colour_source(t, g, eg, bp, ebp, rp, erp, kap, cfl, lengths, widths, par, Fg, Ig):
    """Reference colour columns, given the G-band rows ``Fg``, ``Ig`` of the same source."""
    out = np.full(14, np.nan)
    t = np.asarray(t, float)
    okg = np.isfinite(t) & np.isfinite(g) & np.isfinite(eg) & (np.asarray(eg) > 0)
    t0 = t[okg][0]
    xg = np.where(okg, np.asarray(g, float) - Fg[K.F_MED], np.nan)
    res = []
    for bi, (m, e) in enumerate(((bp, ebp), (rp, erp))):
        m = np.asarray(m, float)
        e = np.asarray(e, float)
        ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
        if ok.sum() < par[K.P_MINCOL]:
            res.append(None)
            continue
        x = m[ok] - np.median(m[ok])
        w = 1.0 / ((kap[bi + 1] * e[ok]) ** 2 + cfl[bi + 1] ** 2)
        tt = t[ok]
        res.append((ok, x, w))
        for dr in range(2):
            c = dr * 2
            if Ig[K.I_T12 + c * 4] < 0:
                continue
            q = lengths[Ig[K.I_T12 + c * 4]] * 0.25
            a, tpl = int(Ig[K.I_T12 + c * 4 + 1]), int(Ig[K.I_T12 + c * 4 + 2])
            d = (tt - t0) / q
            j = np.floor(d)
            mm = (j >= a) & (j <= a + 3)
            h = template(tpl, ((j - a) + (d - j))[mm] / 4.0)
            den = (w[mm] * h * h).sum()
            if den > 0:
                out[2 + dr * 4 + bi * 2] = (w[mm] * h * x[mm]).sum() / den
                out[2 + dr * 4 + bi * 2 + 1] = 1 / np.sqrt(den)
        if Ig[K.I_T4] >= 0:
            wd = widths[Ig[K.I_T4]]
            c = (t0 - wd) + Ig[K.I_T4 + 1] * (0.5 * wd)
            h = np.where((tt >= c - 4.0 * wd) & (tt <= c + 4.0 * wd), 1.0 / (1.0 + ((tt - c) * (1.0 / wd)) ** 2), 0.0)
            ht = h - (w * h).sum() / w.sum()
            den = (w * ht * ht).sum()
            if den > K.T4_DEN_EPS * (w * h * h).sum():
                out[10 + bi * 2] = (w * ht * x).sum() / den
                out[10 + bi * 2 + 1] = 1 / np.sqrt(den)
    ncol = -1
    if res[0] is not None and res[1] is not None:
        both = res[0][0] & res[1][0] & okg
        ncol = int(both.sum())
        if ncol >= par[K.P_MINCOL]:
            xb = np.full(t.size, np.nan)
            xr = np.full(t.size, np.nan)
            vb = np.full(t.size, np.nan)
            vr = np.full(t.size, np.nan)
            xb[res[0][0]], vb[res[0][0]] = res[0][1], 1 / res[0][2]
            xr[res[1][0]], vr[res[1][0]] = res[1][1], 1 / res[1][2]
            w = 1.0 / (vb[both] + vr[both])
            y = (xb - xr)[both]
            x = xg[both]
            dx = x - (w * x).sum() / w.sum()
            dy = y - (w * y).sum() / w.sum()
            sxx = (w * dx * dx).sum()
            if sxx > 0:
                out[0], out[1] = (w * dx * dy).sum() / sxx, 1 / np.sqrt(sxx)
    return out, ncol


def d_windows(T, X, SE, L, par):
    """D1/D2 window scores of one length: (a, tpl, n_in, S, baseline, scale) per window."""
    n = T.size
    minout = max(int(par[1]), int(np.ceil(par[2] * n)))
    sefl = np.median(SE)
    q = L * 0.25
    d = (T - T[0]) / q
    j = np.floor(d).astype(np.int64)
    out = []
    for a in range(-3, int(j[-1])):          # last start t_end - L/4
        m = (j >= a) & (j <= a + 3)
        o = (j < a - 1) | (j > a + 4)
        nin, nout = int(m.sum()), int(o.sum())
        if nin < 2 or nout < minout:
            continue
        base = np.median(X[o])
        sc = 1.4826 * np.median(np.abs(X[o] - base)) / cn_of(nout)
        dd = np.maximum(sc, SE[m])
        vb = mv_of(nout) / nout * max(sc, sefl) ** 2
        v = ((j[m] - a) + (d - j)[m]) / 4.0
        for tpl in range(4):
            if supported(tpl, j[m] - a) < K.MIN_SUPPORT:
                continue
            h = template(tpl, v)
            den = (h * h).sum()
            if not den > 1e-12 * nin:
                continue
            s = (h * (X[m] - base) / dd).sum() / np.sqrt(den + vb * (h / dd).sum() ** 2)
            nu = par[3] * nout + par[4]           # t mapping (detect_post.t_to_z)
            s = np.sign(s) * (8 * nu + 1) / (8 * nu + 3) * np.sqrt(nu * np.log1p(s * s / nu))
            out.append((a, tpl, nin, s, base, sc))
    return out


def d_edge_scores(T, X, SE, L, par):
    """Box scores of the first and the last valid window start (edge windows)."""
    w = [r for r in d_windows(T, X, SE, L, par) if r[1] == 0]
    if not w:
        return []
    return [w[0][3], w[-1][3]] if len(w) > 1 else [w[0][3]]


def d_source(t, g, eg, kap, cfl, lengths, par):
    """Reference D1-D3 rows of one source."""
    F = np.full(DP.ND_F, np.nan)
    I = np.full(DP.ND_I, -1, np.int64)
    t = np.asarray(t, float)
    ok = np.isfinite(t) & np.isfinite(g) & np.isfinite(eg) & (np.asarray(eg) > 0)
    n = int(ok.sum())
    I[DP.DI_STATUS], I[DP.DI_N] = 0, n
    if n < par[0]:
        return F, I
    I[DP.DI_STATUS] = 1
    T = t[ok]
    X = np.asarray(g, float)[ok]
    SE = np.sqrt((kap * np.asarray(eg, float)[ok]) ** 2 + cfl * cfl)
    sefl = np.median(SE)
    best = [-np.inf, -np.inf]
    for k, L in enumerate(lengths):
        for a, tpl, nin, s, base, sc in d_windows(T, X, SE, L, par):
            for dr, val in ((0, s), (1, -s)):
                if val > best[dr]:
                    best[dr] = val
                    F[DP.DF_D12 + dr * 3:DP.DF_D12 + dr * 3 + 3] = val, base, sc
                    I[DP.DI_D12 + dr * 4:DP.DI_D12 + dr * 4 + 4] = k, a, tpl, nin
    minout = int(par[1])
    stride = (n + DP.D3_MAX_SPLITS - 1) // DP.D3_MAX_SPLITS
    best = [-np.inf, -np.inf]
    for k in range(minout, n - minout + 1, stride):
        ml, mr = np.median(X[:k]), np.median(X[k:])
        s = max(1.4826 * np.median(np.abs(np.concatenate([X[:k] - ml, X[k:] - mr]))), sefl)
        c = (mr - ml) / (DP.SQRT_HALF_PI * s * np.sqrt(1.0 / k + 1.0 / (n - k)))
        for dr, val in ((0, c), (1, -c)):
            if val > best[dr]:
                best[dr] = val
                F[DP.DF_D3 + dr], F[DP.DF_D3 + 2 + dr], I[DP.DI_D3 + dr] = val, s, k
    return F, I


def miss_source(p, lnq, present, lnq_max):
    p = np.asarray(p, float)
    miss = np.asarray(present) == 0
    var = (p * (1 - p)).sum()
    z = (miss.sum() - (1 - p).sum()) / np.sqrt(var) if var > 0 else np.nan
    l = np.minimum(np.asarray(lnq, float), lnq_max)
    best = run = 0.0
    for e in range(p.size):
        run = run + l[e] if miss[e] else 0.0
        best = max(best, run)
    return z, best, run


def knn_kth(query, ref, kth):
    d = np.sqrt(((query[:, None, :].astype(float) - ref[None, :, :].astype(float)) ** 2).sum(-1))
    return np.sort(d, axis=1)[:, kth - 1]
