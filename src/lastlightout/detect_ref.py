"""Pure-numpy reference implementations of the detector kernels (brute force, one source):
T1-T4, colour and missed visits, and further down the window, split and trend statistics of
the search.

Written independently of the binned / two-pointer kernels: every window, split or
template is evaluated directly from the visits, O(windows x visits). Used by the tests
(agreement to 1e-9) and by the benchmark cross-check; far too slow for production.
The window grids, validity rules and tie-breaking (first maximum in the order length,
start, template) of T1-T4 are the definitions of ``detect_kernels``.
"""
from __future__ import annotations

import numpy as np

from . import detect_kernels as K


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


# ---------------------------------------------------------------- search statistics
# Window engine (dips, brightenings, colour), split engine (steps, change of scatter) and
# slow trend, each evaluated directly from its definition. ``x`` is a magnitude (positive =
# fainter), ``se`` its effective error, ``cfg`` the search settings. Ties: the first maximum
# in the order length, start, template; the earliest split.
DEN_MIN = 1e-12             # smallest template norm per visit inside
REGIME_VAR = 1.35           # 1/(2*0.37): asymptotic variance factor of the log MAD


def t_to_z(t, nu):
    """Normal deviate with the tail probability of Student t with ``nu`` degrees of freedom
    (Wallace 1959)."""
    return float(np.sign(t) * (8 * nu + 1) / (8 * nu + 3) * np.sqrt(nu * np.log1p(t * t / nu)))


def mad(x):
    return float(np.median(np.abs(x - np.median(x))))


def _window(T, X, SE, anchor, L, a, cfg):
    """One window of length ``L``, four quarters from start quarter ``a`` (counted from
    ``anchor``): visits inside with their quarter position and effective error, baseline and
    scale of the visits outside the window and one guard quarter on each side. None if the
    window has too few visits inside or outside."""
    q = L * 0.25
    d = (T - anchor) / q
    j = np.floor(d).astype(np.int64)
    inside = (j >= a) & (j <= a + 3)
    out = (j < a - 1) | (j > a + 4)
    nin, nout = int(inside.sum()), int(out.sum())
    need = max(int(cfg["min_outside"]), int(np.ceil(cfg["min_outside_frac"] * X.size)))
    if nin < 2 or nout < need:
        return None
    base = float(np.median(X[out]))
    scale = 1.4826 * mad(X[out]) / cn_of(nout)
    sigma_b = max(scale, float(np.median(SE)))
    pos = j[inside] - a
    return dict(t=T[inside], x=X[inside], pos=pos, v=(pos + (d - j)[inside]) / 4.0,
                d=np.maximum(scale, SE[inside]), base=base, scale=float(scale),
                vb=mv_of(nout) / nout * sigma_b ** 2, n_in=nin,
                nu=cfg["scale_dof_per_visit"] * nout + cfg["scale_dof_prior"])


def _score(w, h, use=slice(None)):
    """S of template values ``h`` in window ``w`` over the visits ``use``; NaN if the
    template has no weight there."""
    h, d, x = h[use], w["d"][use], w["x"][use]
    den = np.sum(h * h)
    if not den > DEN_MIN * w["n_in"]:
        return np.nan
    num = np.sum(h * (x - w["base"]) / d)
    return t_to_z(num / np.sqrt(den + w["vb"] * np.sum(h / d) ** 2), w["nu"])


def _amplitude(w, h):
    return float(np.sum(h * (w["x"] - w["base"]) / w["d"] ** 2) / np.sum(h * h / w["d"] ** 2))


def window_candidates(T, X, SE, anchor, t_last, lengths, cfg, quiet=None):
    """Every eligible (length, start, template, sign) of a series. The grid is anchored at
    ``anchor``; the last start quarter is the one before that of ``t_last``. ``quiet(L, a)``
    says whether a window may be used at all (colour). Returns a list of dicts in the order
    length, start, template, sign; ``S`` and ``S_loo`` are positive for the given sign."""
    rule = cfg["rule"]
    out = []
    for k, L in enumerate(lengths):
        band = next((i for i, (lo, hi) in enumerate(cfg["bands_d"]) if lo <= L < hi), None)
        if band is None:
            continue
        for a in range(-3, int(np.floor((t_last - anchor) / (L * 0.25)))):
            w = _window(T, X, SE, anchor, L, a, cfg)
            if w is None or (quiet is not None and not quiet(L, a)):
                continue
            for tpl in cfg["templates"]:
                if supported(tpl, w["pos"]) < K.MIN_SUPPORT:
                    continue
                h = template(tpl, w["v"])
                s = _score(w, h)
                if np.isnan(s):
                    continue
                for sign in cfg["signs"]:
                    dev = sign * (w["x"] - w["base"])
                    deep = (K.SUP[tpl][w["pos"]] == 1) & (dev >= np.maximum(
                        rule["deep_mag"][band], rule["deep_sigma"][band] * w["d"]))
                    n_deep = int(deep.sum())
                    frac = rule["min_span_frac"][band]
                    if n_deep < rule["min_deep"][band]:
                        continue
                    if frac and not (n_deep and np.ptp(w["t"][deep]) >= frac * L):
                        continue
                    i = int(np.argmax(sign * h * (w["x"] - w["base"]) / w["d"]))
                    loo = _score(w, h, np.arange(h.size) != i)
                    out.append(dict(band=band, sign=sign, k=k, a=a, tpl=tpl, S=sign * s,
                                    S_loo=0.0 if np.isnan(loo) else sign * loo,
                                    A=_amplitude(w, h), base=w["base"], scale=w["scale"],
                                    n_in=w["n_in"], n_deep=n_deep))
    return out


def best_windows(candidates, cfg):
    """{(band, sign): first candidate with the largest S, or None}."""
    best = {(b, s): None for b in range(len(cfg["bands_d"])) for s in cfg["signs"]}
    for c in candidates:
        key = c["band"], c["sign"]
        if best[key] is None or c["S"] > best[key]["S"]:
            best[key] = c
    return best


def box_quiet(T, X, SE, anchor, cfg):
    """Colour eligibility: the G box score and amplitude of the same window are small."""
    def quiet(L, a):
        w = _window(T, X, SE, anchor, L, a, cfg)
        if w is None:
            return False
        h = np.ones(w["n_in"])
        return bool(abs(_score(w, h)) <= cfg["colour"]["g_quiet"]
                    and abs(_amplitude(w, h)) <= cfg["colour"]["g_quiet_mag"])
    return quiet


def _splits(n, cfg):
    stride = (n + 255) // 256                   # at most 256 splits
    return range(cfg["split"]["min_left"], n - cfg["split"]["min_right"] + 1, stride)


def d3(x, se, cfg):
    """Largest step of the median, down ("fade") and up ("bright"): value, split index
    (first visit of the right side) and scale."""
    out = {key: np.nan for key in ("fade", "bright", "scale_fade", "scale_bright")}
    out.update(k_fade=-1, k_bright=-1)
    sefl = np.median(se)
    for k in _splits(x.size, cfg):
        left, right = x[:k], x[k:]
        ml, mr = np.median(left), np.median(right)
        s = max(1.4826 * np.median(np.abs(np.r_[left - ml, right - mr])), sefl)
        c = (mr - ml) / (np.sqrt(np.pi / 2) * s * np.sqrt(1 / k + 1 / (x.size - k)))
        for name, value in (("fade", c), ("bright", -c)):
            if np.isnan(out[name]) or value > out[name]:
                out.update({name: float(value), f"k_{name}": k, f"scale_{name}": float(s)})
    return out


def regime(x, se, cfg):
    """Largest and smallest V = ln(s_R/s_L)/sqrt(1.35 (1/n_L + 1/n_R)) over the splits with
    at least ``regime_min`` visits per side, s from the MAD of z = (x - median(x))/se on each
    side. {"max": row, "min": row}; a row is None without such a split."""
    z = (x - np.median(x)) / se
    least, floor = cfg["split"]["regime_min"], cfg["split"]["regime_floor"]
    best = {"max": None, "min": None}
    for k in _splits(x.size, cfg):
        nl, nr = k, x.size - k
        if nl < least or nr < least:
            continue
        sl, sr = (max(1.4826 * mad(v) / cn_of(v.size), floor) for v in (z[:k], z[k:]))
        rl, rr = (np.diff(np.percentile(v, (10, 90)))[0] for v in (z[:k], z[k:]))
        row = dict(V=float(np.log(sr / sl) / np.sqrt(REGIME_VAR * (1 / nl + 1 / nr))), k=k,
                   s_left=float(sl), s_right=float(sr),
                   range_ratio=float(rr / rl) if rl > 0 else np.nan, n_left=nl, n_right=nr)
        if best["max"] is None or row["V"] > best["max"]["V"]:
            best["max"] = row
        if best["min"] is None or row["V"] < best["min"]["V"]:
            best["min"] = row
    return best


def mann_kendall_theil_sen(t, x, max_visits):
    """(Z, slope): Mann-Kendall Z with tie correction and continuity correction, and the
    median of the slopes of all pairs; longer series keep every second (third, ...) visit."""
    step = -(-x.size // max_visits)
    t, x = t[::step], x[::step]
    i, j = np.triu_indices(x.size, 1)
    s = int(np.sign(x[j] - x[i]).sum())
    ties = np.unique(x, return_counts=True)[1]
    n = x.size
    var = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18
    z = (s - np.sign(s)) / np.sqrt(var) if var > 0 else 0.0
    use = t[j] > t[i]
    slope = np.median((x[j] - x[i])[use] / (t[j] - t[i])[use]) if use.any() else np.nan
    return float(z), float(slope)


def search_source(t, g, eg, bp, ebp, rp, erp, kappa, cfloor, cfg):
    """All search statistics of one source; ``kappa``, ``cfloor``: values for G, BP, RP.

    Returns a dict: ``status`` (0 too few visits, 1 scored, 4 visits not in time order),
    ``n`` usable G visits, ``n_col`` visits with both BP and RP; ``window`` and ``colour``
    ({(band, sign): candidate or None}) with their full ``window_candidates`` and
    ``colour_candidates`` lists; ``d3``, ``colour_d3``, ``regime``; ``trend`` = (Z, slope).
    A part that is not scored is None."""
    t, g, eg, bp, ebp, rp, erp = (np.asarray(v, float) for v in (t, g, eg, bp, ebp, rp, erp))
    out = dict(status=0, n=0, n_col=0, window=None, window_candidates=[], colour=None,
               colour_candidates=[], d3=None, colour_d3=None, regime=None, trend=None)
    if np.any(np.diff(t[np.isfinite(t)]) < 0):
        out["status"] = 4
        return out
    ok = np.isfinite(t) & np.isfinite(g) & np.isfinite(eg) & (eg > 0)
    out["n"] = int(ok.sum())
    okc = (np.isfinite(t) & np.isfinite(bp) & np.isfinite(ebp) & (ebp > 0)
           & np.isfinite(rp) & np.isfinite(erp) & (erp > 0))
    out["n_col"] = int(okc.sum())
    if out["n"] < cfg["min_visits"]:
        return out
    out["status"] = 1
    T, X = t[ok], g[ok]
    SE = np.sqrt((kappa[0] * eg[ok]) ** 2 + cfloor[0] ** 2)
    cand = window_candidates(T, X, SE, T[0], T[-1], cfg["lengths_d"], cfg)
    out.update(window=best_windows(cand, cfg), window_candidates=cand, d3=d3(X, SE, cfg),
               regime=regime(X, SE, cfg),
               trend=mann_kendall_theil_sen(T, X, cfg["trend"]["max_visits"]))
    if out["n_col"] >= cfg["min_visits"]:
        tc, xc = t[okc], bp[okc] - rp[okc]
        sec = np.sqrt((kappa[1] * ebp[okc]) ** 2 + cfloor[1] ** 2
                      + (kappa[2] * erp[okc]) ** 2 + cfloor[2] ** 2)
        cand = window_candidates(tc, xc, sec, tc[0], tc[-1], cfg["colour"]["lengths_d"], cfg,
                                 quiet=box_quiet(T, X, SE, tc[0], cfg))
        out.update(colour=best_windows(cand, cfg), colour_candidates=cand,
                   colour_d3=d3(xc, sec, cfg))
    return out
