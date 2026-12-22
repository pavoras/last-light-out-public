"""S3 per-source detectors: public interface.

``run_v`` works on the quantised columns of product V, ``run_float`` on decoded float
columns; both return ``(F, I)`` with the columns named in ``F_NAMES`` / ``I_NAMES``
(T1-T4, colour). ``run_search`` gives the search statistics with the noise scale outside the
tested window (settings ``experiments/S4/config.json``, columns ``search_columns``);
``d_settings`` and ``d_columns`` express D1-D3 of S3 through it. ``run_miss`` gives the
missed-visit statistics, ``rank_normalise`` + ``detect_post.knn_kth`` the D6 distance. The kernels and their
statistical documentation (null assumptions, sources of false positives) are in
``detect_kernels`` and ``detect_post``; numpy references in ``detect_ref``; the per-group
normalisation of raw scores in ``detect_norm``.

Noise model. ``kappa`` and ``cfloor`` are the S2 noise-model values of each source's group
(error inflation and additive floor per band). They are estimated on development cells
from data without injected signals and enter here only as inputs; when injections are
scored (S4) the same table is used, it is never refitted on the injected series. They
have no defaults: production callers pass ``s2noise.source_noise`` output, tests pass
explicit values. ``noise_flag`` (``source_noise``'s flag: bit 0 fallback to a
neighbouring magnitude bin, bit 1 group below the merge size) is carried into the status
column as ``STATUS_FALLBACK`` / ``STATUS_SMALLGROUP``, so a score that rests on a borrowed
or undersized noise model is marked in every output row. ``noise_flag`` is keyword-only
and has no default (pass 0 for "no flag"); ``detect_norm.normalise`` carries the same bits
into the per-score status of the normalised output.

Hold-out. Nothing here opens files; callers pass arrays read through the open-rows
loader. No function of this module may be given held-out sources.

V adapter. ``v_columns`` is the single place that maps a decoded-shard object to the
column arrays the kernel needs; it follows the layout of the S2/S3 spec, section 1.2,
and is the only thing to change if the V reader settles on other names.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import detect_kernels as K
from . import detect_post as DP

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "experiments", "S3", "config.json")
SEARCH_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(CONFIG_PATH)), "S4",
                                  "config.json")

_SC = ("g", "s")
F_NAMES = ["med_g", "s_src"]
I_NAMES = ["status", "n_g"]
for _d in ("t1", "t2"):
    for _s in _SC:
        F_NAMES += [f"{_d}_{_s}_S", f"{_d}_{_s}_A", f"{_d}_{_s}_Sloo"]
        I_NAMES += [f"{_d}_{_s}_k", f"{_d}_{_s}_a", f"{_d}_{_s}_tpl", f"{_d}_{_s}_nin"]
F_NAMES += ["cp_fade_g", "cp_fade_s", "cp_bright_g", "cp_bright_s",
            "trend_g", "trend_s", "trendw_g", "trendw_s", "slope_g",
            "t4_g_S", "t4_g_A", "t4_s_S", "t4_s_A",
            "eplus_g", "eplus_s", "rho1_g", "rho1_s", "rho1z_g", "rho1z_s",
            "col_slope", "col_slope_err"]
for _w in ("t1", "t2", "t4"):
    F_NAMES += [f"{_w}_dbp", f"{_w}_ebp", f"{_w}_drp", f"{_w}_erp"]
I_NAMES += ["cp_fade_g_k", "cp_fade_s_k", "cp_bright_g_k", "cp_bright_s_k",
            "t4_g_k", "t4_g_ci", "t4_g_nin", "t4_s_k", "t4_s_ci", "t4_s_nin", "n_col"]
assert len(F_NAMES) == K.NF and len(I_NAMES) == K.NI
FCOL = {n: i for i, n in enumerate(F_NAMES)}
ICOL = {n: i for i, n in enumerate(I_NAMES)}

D_F_NAMES = ["d1_S", "d1_base", "d1_scale", "d2_S", "d2_base", "d2_scale",
             "d3_fade", "d3_bright", "d3_fade_scale", "d3_bright_scale"]
D_I_NAMES = ["status", "n_g", "d1_k", "d1_a", "d1_tpl", "d1_nin", "d2_k", "d2_a", "d2_tpl",
             "d2_nin", "d3_fade_k", "d3_bright_k"]
DFCOL = {n: i for i, n in enumerate(D_F_NAMES)}
DICOL = {n: i for i, n in enumerate(D_I_NAMES)}

# raw scores that get a per-group tail normalisation (all "large = interesting")
SCORE_NAMES = ["t1_g_S", "t1_s_S", "t2_g_S", "t2_s_S", "cp_fade_g", "cp_fade_s",
               "cp_bright_g", "cp_bright_s", "t4_g_S", "t4_s_S", "eplus_g", "eplus_s",
               "rho1z_g", "rho1z_s", "d1_S", "d2_S"]
# D1/D2 are calibrated like the others: their Student-t map handles the scale estimate's
# small-sample error, the empirical group tails absorb heavy-tailed real scatter.


def score_matrix(F, Fd):
    """Raw scores (n, len(SCORE_NAMES)) for ``detect_norm``: columns of ``run_float`` /
    ``run_v`` (``F``) and D columns (``d_columns``, ``Fd``), same sources in the same order."""
    F = np.asarray(F, np.float64)
    Fd = np.asarray(Fd, np.float64)
    if F.shape[0] != Fd.shape[0]:
        raise ValueError("F and Fd must hold the same sources")
    return np.stack([Fd[:, DFCOL[n]] if n in DFCOL else F[:, FCOL[n]] for n in SCORE_NAMES],
                    axis=1)


def load_config(path=None):
    """Detector config (default S3) plus the frozen small-sample tables ``_cn`` (c(n) of the MAD scale) and
    ``_medvar`` (v(n) = n Var(median)/sigma^2), both indexed by n."""
    from .vproduct import load_cn, load_medvar
    path = path or CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    cfg["_cn"] = load_cn(os.path.join(base, cfg["cn_table"]))
    cfg["_medvar"] = load_medvar(os.path.join(base, cfg["medvar_table"]))
    return cfg


def _tables(cfg):
    return (np.ascontiguousarray(cfg["_cn"], np.float64),
            np.ascontiguousarray(cfg["_medvar"], np.float64))


def params(cfg):
    """(scan lengths, T4 widths, parameter vector) as float64 arrays for the kernels."""
    par = np.zeros(K.NPAR)
    par[K.P_MINVIS] = cfg["min_visits"]
    par[K.P_SFLOOR] = cfg["s_floor_frac"]
    par[K.P_WINS] = cfg["winsor_sigma"]
    par[K.P_MINCOL] = cfg["min_visits_colour"]
    return (np.array(cfg["scan_lengths_d"], np.float64),
            np.array(cfg["t4_widths_d"], np.float64), par)


def sigma_table():
    """sigma_m of the 256 error codes of V: 1e-5 * 2^(e/12), code 255 = absent (NaN).

    Uses the package's deterministic 2^(q/12) so that the table has the same bits on
    every platform.
    """
    from .detmath import exp2_twelfths_nb
    tab = np.full(256, np.nan)
    for e in range(255):
        tab[e] = 1e-5 * exp2_twelfths_nb(e)
    return tab


def _noise(x, nsrc, ncol):
    """Broadcast a scalar, (ncol,) or (nsrc, ncol) noise parameter to (nsrc, ncol) f8."""
    a = np.asarray(x, np.float64)
    if a.ndim == 0:
        a = np.full((nsrc, ncol), float(a))
    elif a.ndim == 1 and ncol > 1 and a.size == ncol:
        a = np.broadcast_to(a, (nsrc, ncol))
    return np.ascontiguousarray(a.reshape(nsrc, ncol) if ncol > 1 else a.reshape(nsrc))


STATUS_FALLBACK = 8
STATUS_SMALLGROUP = 16


def _mark(I, col, noise_flag):
    """OR the noise-model flags into the status column (bit 0 -> 8, bit 1 -> 16)."""
    f = np.asarray(noise_flag, np.int32).reshape(-1)
    if f.size not in (1, I.shape[0]):
        raise ValueError("noise_flag: one value or one per source")
    I[:, col] |= (f & 3) << 3
    return I


def _c(a, dt):
    return np.ascontiguousarray(a, dtype=dt)


def run_float(off, t, g, eg, bp, ebp, rp, erp, kappa, cfloor, cfg=None, *, noise_flag):
    """T1-T4 and colour for decoded series. Returns (F float64 (n, NF), I int32 (n, NI))."""
    cfg = cfg or load_config()
    L, W, par = params(cfg)
    off = _c(off, np.int64)
    n = off.size - 1
    F = np.empty((n, K.NF))
    I = np.empty((n, K.NI), np.int32)
    f8 = np.float64
    K.detect_float(off, _c(t, f8), _c(g, f8), _c(eg, f8), _c(bp, f8), _c(ebp, f8),
                   _c(rp, f8), _c(erp, f8), _noise(kappa, n, 3), _noise(cfloor, n, 3),
                   L, W, par, _tables(cfg)[0], F, I)
    return F, _mark(I, K.I_STATUS, noise_flag)


def v_columns(v):
    """Column arrays of a decoded V shard for ``run_v`` (spec 1.2 names).

    ``v`` is a mapping with the visit columns ``t_q, g_q, bp_q, rp_q, eg_q, ebp_q, erp_q,
    n_g, n_xp``, the per-source ``n_visits`` (or ``off``), and either ``ref`` (n, 3) and
    ``k`` (n, 3) or the header columns ``ref_g, ref_bp, ref_rp, k_g, k_bp, k_rp`` of
    ``vproduct``. A band with ``k > 16`` is absent for the source.
    """
    if "off" in v:
        off = _c(v["off"], np.int64)
    else:
        off = np.zeros(len(v["n_visits"]) + 1, np.int64)
        np.cumsum(v["n_visits"], out=off[1:])
    if "ref" in v:
        ref, k = v["ref"], v["k"]
    else:       # header columns of ``vproduct``
        ref = np.stack([v["ref_g"], v["ref_bp"], v["ref_rp"]], axis=1)
        k = np.stack([v["k_g"], v["k_bp"], v["k_rp"]], axis=1)
    v = dict(v, ref=ref, k=k)
    return dict(off=off, t_q=_c(v["t_q"], np.uint16), g_q=_c(v["g_q"], np.int16),
                bp_q=_c(v["bp_q"], np.int16), rp_q=_c(v["rp_q"], np.int16),
                eg_q=_c(v["eg_q"], np.uint8), ebp_q=_c(v["ebp_q"], np.uint8),
                erp_q=_c(v["erp_q"], np.uint8), n_g=_c(v["n_g"], np.uint8),
                n_xp=_c(v["n_xp"], np.uint8), ref=_c(v["ref"], np.int32),
                k=_c(v["k"], np.uint8))


def run_v(v, kappa, cfloor, cfg=None, sig_table=None, *, noise_flag):
    """T1-T4 and colour straight from V columns (see ``v_columns``)."""
    cfg = cfg or load_config()
    L, W, par = params(cfg)
    c = v_columns(v)
    n = c["off"].size - 1
    F = np.empty((n, K.NF))
    I = np.empty((n, K.NI), np.int32)
    K.detect_v(c["off"], c["t_q"], c["g_q"], c["bp_q"], c["rp_q"], c["eg_q"], c["ebp_q"],
               c["erp_q"], c["n_g"], c["n_xp"], c["ref"], c["k"],
               sigma_table() if sig_table is None else sig_table,
               _noise(kappa, n, 3), _noise(cfloor, n, 3), L, W, par, _tables(cfg)[0], F, I)
    return F, _mark(I, K.I_STATUS, noise_flag)


def decode_v_float(v, sig_table=None):
    """Float columns (off, t, g, eg, bp, ebp, rp, erp) from V columns, with the same
    rules as the kernel (NaN where a band is absent or has no unmasked transit). For
    tests and for ``run_search``; allocates 7 float64 columns."""
    c = v_columns(v)
    tab = sigma_table() if sig_table is None else sig_table
    rep = np.diff(c["off"])
    out = [c["off"], 1660.0 + c["t_q"] * 0.03125]
    used = (c["n_g"] & 15, c["n_xp"] & 15, c["n_xp"] >> 4)
    for b, (q, e) in enumerate((("g_q", "eg_q"), ("bp_q", "ebp_q"), ("rp_q", "erp_q"))):
        bad = (c[q] == -32768) | (c[e] == 255) | (used[b] == 0)
        ref = np.repeat(c["ref"][:, b] / 65536.0, rep)
        kb = c["k"][:, b].astype(np.int64)
        step = np.repeat(np.where(kb <= 16, 1.0 / (1 << np.minimum(kb, 16)), 0.0), rep)
        bad |= step == 0.0
        m = ref + c[q] * step
        s = tab[c[e]].copy()
        m[bad] = np.nan
        s[bad] = np.nan
        out += [m, s]
    return tuple(out)


FAMILIES = ("window", "split", "colour", "trend")
_SIGN = {1: ("dip", "red"), -1: ("bump", "blue")}


def search_columns(cfg):
    """(SEARCH_F, SEARCH_I): column names of ``run_search`` for these settings.

    Window slots ``<name><band>_<quantity>``: ``dip0_S`` is the best dip of the first
    duration band, ``bump`` a brightening, ``red`` / ``blue`` a rise / fall of BP - RP;
    quantities ``detect_post.WIN_F`` and ``WIN_I``. ``k`` is the index in the list of
    lengths (``lengths_d``, or ``colour.lengths_d``), ``a`` the start quarter: the window
    starts ``a*L/4`` after the first usable visit (first visit with both BP and RP for the
    colour). Splits: ``d3_fade``, ``d3_bright`` (G), ``cstep_red``, ``cstep_blue`` (BP - RP),
    ``noisier_*`` / ``quieter_*`` (scatter larger / smaller after the split; ``noisier_V``
    is the largest V, ``quieter_V`` the largest -V, so that large = strong in both); the
    split index ``*_k`` is the number of usable visits before the split. ``mk_z``, ``ts_slope``:
    trend."""
    nb = len(cfg["bands_d"])
    slots = [f"{_SIGN[s][w]}{b}" for w in (0, 1) for b in range(nb) for s in cfg["signs"]]
    f = [f"{x}_{q}" for x in slots for q in DP.WIN_F]
    f += ["d3_fade", "d3_bright", "d3_fade_scale", "d3_bright_scale"]
    f += [f"{x}_{q}" for x in ("noisier", "quieter") for q in DP.REGIME_F]
    f += ["cstep_red", "cstep_blue", "cstep_red_scale", "cstep_blue_scale", "mk_z", "ts_slope"]
    i = ["status", "n_g", "n_col"] + [f"{x}_{q}" for x in slots for q in DP.WIN_I]
    i += ["d3_fade_k", "d3_bright_k", "noisier_k", "quieter_k", "cstep_red_k", "cstep_blue_k"]
    return f, i


def search_settings(cfg):
    """``detect_post.Settings`` from the search config."""
    unknown = set(cfg["families"]) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown families {sorted(unknown)}")
    if any(s not in _SIGN for s in cfg["signs"]):
        raise ValueError("signs are 1 and -1")
    bands = cfg["bands_d"]

    def band_of(lengths):
        out = [[b for b, (lo, hi) in enumerate(bands) if lo <= x < hi] for x in lengths]
        if any(len(b) != 1 for b in out):
            raise ValueError("every length must lie in exactly one duration band")
        return np.array([b[0] for b in out], np.int64)

    def per_band(name):
        x = np.array(cfg["rule"][name], np.float64)
        if x.shape != (len(bands),):
            raise ValueError(f"rule.{name}: one value per duration band")
        return x

    sp, co = cfg["split"], cfg["colour"]
    if min(sp["min_left"], sp["min_right"], sp["regime_min"]) < 1:
        raise ValueError("splits need at least one visit per side")
    return DP.Settings(
        *(name in cfg["families"] for name in FAMILIES),
        min_visits=int(cfg["min_visits"]), min_outside=int(cfg["min_outside"]),
        min_outside_frac=float(cfg["min_outside_frac"]),
        dof_per_visit=float(cfg["scale_dof_per_visit"]),
        dof_prior=float(cfg["scale_dof_prior"]),
        signs=np.array(cfg["signs"], np.int64), templates=np.array(cfg["templates"], np.int64),
        lengths=np.array(cfg["lengths_d"], np.float64), band=band_of(cfg["lengths_d"]),
        min_deep=per_band("min_deep"), deep_mag=per_band("deep_mag"),
        deep_sigma=per_band("deep_sigma"), min_span_frac=per_band("min_span_frac"),
        colour_lengths=np.array(co["lengths_d"], np.float64),
        colour_band=band_of(co["lengths_d"]), g_quiet=float(co["g_quiet"]),
        g_quiet_mag=float(co["g_quiet_mag"]), min_left=int(sp["min_left"]),
        min_right=int(sp["min_right"]), regime_min=int(sp["regime_min"]),
        regime_floor=float(sp["regime_floor"]), trend_max=int(cfg["trend"]["max_visits"]),
        cn=_tables(cfg)[0], mv=_tables(cfg)[1])


def run_search(off, t, g, eg, bp, ebp, rp, erp, kappa, cfloor, cfg, *, noise_flag):
    """Search statistics of decoded series (definitions: ``detect_post``).

    ``cfg``: ``load_config(SEARCH_CONFIG_PATH)``; ``kappa``, ``cfloor`` (n, 3) for G, BP, RP.
    Returns (F float64, I int32) with the columns ``search_columns(cfg)``. Statistics that
    do not exist (family not requested, too few visits, no eligible window) are NaN and
    -1; ``status`` bit 0 = scored, 0 = fewer than ``min_visits`` usable G visits, 4 =
    unsorted times, 8 / 16 = noise-model flags. ``n_col`` counts the visits with BP and RP;
    below ``min_visits`` the colour statistics are missing."""
    names = search_columns(cfg)
    off = _c(off, np.int64)
    n = off.size - 1
    F = np.empty((n, len(names[0])))
    I = np.empty((n, len(names[1])), np.int32)
    DP.search_float(off, *(_c(x, np.float64) for x in (t, g, eg, bp, ebp, rp, erp)),
                    _noise(kappa, n, 3), _noise(cfloor, n, 3), search_settings(cfg), F, I)
    return F, _mark(I, 0, noise_flag)


def d_settings(cfg):
    """D1-D3 of the S3 config as search settings: one duration band, no eligibility rule."""
    lengths = cfg["d_lengths_d"]
    side = cfg["d_min_outside"]
    return {"families": ["window", "split"], "min_visits": cfg["min_visits"],
            "signs": [1, -1], "templates": [0, 1, 2, 3], "lengths_d": lengths,
            "bands_d": [[min(lengths), max(lengths) + 1.0]],
            "min_outside": side, "min_outside_frac": cfg["d_min_outside_frac"],
            "scale_dof_per_visit": cfg["d_scale_dof_per_visit"],
            "scale_dof_prior": cfg["d_scale_dof_prior"],
            "rule": {"min_deep": [0], "deep_mag": [0.0], "deep_sigma": [0.0],
                     "min_span_frac": [0.0]},
            "split": {"min_left": side, "min_right": side, "regime_min": 8,
                      "regime_floor": 0.7},
            "colour": {"lengths_d": [], "g_quiet": 0.0, "g_quiet_mag": 0.0},
            "trend": {"max_visits": 128}, "_cn": cfg["_cn"], "_medvar": cfg["_medvar"]}


def d_columns(F, I, dcfg):
    """Columns ``D_F_NAMES``, ``D_I_NAMES`` from the output of ``run_search`` with the
    settings ``dcfg = d_settings(...)``."""
    def pick(A, names, wanted):
        slot = {"d1": "dip0", "d2": "bump0"}
        cols = [slot.get(x[:2], x[:2]) + x[2:] if x[0] == "d" else x for x in wanted]
        return A[:, [names.index(c) for c in cols]]
    fn, in_ = search_columns(dcfg)
    return pick(F, fn, D_F_NAMES), pick(I, in_, D_I_NAMES)


def run_miss(off, p, present, cfg=None):
    """T3(c) from the expected-epoch list of each source. ``p`` must be < 1 and must not
    include the source itself. Returns (F (n, 3): Z_miss, R, tail; I (n, 2): N_exp, N_miss).
    """
    from .detmath import det_log
    cfg = cfg or load_config()
    off = _c(off, np.int64)
    p = _c(p, np.float64)
    lnq = np.full(p.size, np.inf)
    m = p < 1.0
    lnq[m] = -det_log(1.0 - p[m])
    n = off.size - 1
    F = np.empty((n, 3))
    I = np.empty((n, 2), np.int32)
    K.miss_stats(off, p, lnq, _c(present, np.uint8), float(cfg["miss_lnq_max"]), F, I)
    return F, I


def round_scores(F):
    """Stored form of the float columns: rounded to 1e-3 (half to even), float32."""
    return (np.rint(F * 1000.0) / 1000.0).astype(np.float32)


def rank_normalise(x, ref_sorted):
    """Fractional rank in (0,1) of each value of ``x`` (n, f) within the sorted reference
    columns ``ref_sorted`` (m, f): mean of the left and right insertion points over m, so
    ties get the middle rank. NaN features map to 0.5."""
    x = np.asarray(x, np.float64)
    out = np.empty(x.shape, np.float32)
    m = ref_sorted.shape[0]
    for f in range(x.shape[1]):
        col = ref_sorted[:, f]
        lo = np.searchsorted(col, x[:, f], side="left")
        hi = np.searchsorted(col, x[:, f], side="right")
        out[:, f] = (lo + hi) / (2.0 * m)
        out[np.isnan(x[:, f]), f] = 0.5
    return out


def run_d6(features, ref_features, kth=None, cfg=None):
    """D6 isolation score: distance to the kth neighbour in the group's reference sample,
    both rank-normalised on the reference sample."""
    cfg = cfg or load_config()
    kth = kth or cfg["d6"]["kth"]
    ref = np.asarray(ref_features, np.float64)
    med = np.nanmedian(ref, axis=0)
    ref = np.where(np.isnan(ref), med, ref)
    # a missing query feature is imputed exactly as a missing reference feature (the
    # reference median), so equal missingness gives distance 0 in that feature
    x = np.asarray(features, np.float64)
    x = np.where(np.isnan(x), med, x)
    rs = np.sort(ref, axis=0)
    q = np.ascontiguousarray(rank_normalise(x, rs))
    r = np.ascontiguousarray(rank_normalise(ref, rs))
    out = np.empty(q.shape[0])
    DP.knn_kth(q, r, int(kth), out)
    return out
