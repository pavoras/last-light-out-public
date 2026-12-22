"""Simulated visit errors: fit, histograms and judgement (prereg/S2P2_simulated_error.md)."""
import math

import numpy as np
from numba import njit

from . import kernels as K
from . import s2p1 as S
from . import vproduct as VP

FIRST_G = 2                                 # G < 14.5 gets no model
N_LABELS = ("1", "2", "3", "4", ">=5", ">=8")   # the last one is reported, never judged
MIN_CLASSES, MIN_RANGES, MAX_FAILED = 4, 3, 1
MMAG_UNIT = 10.                             # residuals in mmag / 10 use the bins of z
P_FACTORS, K_FACTORS = (.85, 1., 1.2), (1., 1.25, 1.6, 2., 2.5)
N_PAIR = len(P_FACTORS) * len(K_FACTORS)    # simulated per range in BP and RP; G uses the first


def shapes(n_pair=N_PAIR):
    return {"observed": S.CELL + (S.NBIN,), "simulated": S.CELL + (n_pair, S.NBIN),
            "mmag": S.CELL[1:] + (S.NBIN,)}   # mmag: G only


# ------------------------------------------------------------------ fit
def fit_mixture(hist, tol=1e-8, max_iter=50_000):
    """Maximum likelihood (EM) of (1-p) N(0, a^2) + p N(0, (k a)^2) for a histogram of z.
    Counts beyond the last edge enter as tail counts."""
    h = np.asarray(hist, float)
    n = h[S.ZERO:].copy()                   # |z|: zero, SIDE bins, overflow
    n[1:] += h[S.ZERO - 1::-1]
    total, last = n.sum(), S.POS[-1]
    z2 = np.r_[0., ((S.POS[:-1] + S.POS[1:]) / 2) ** 2]

    def component(share, sd):
        """Density per bin and tail probability, second moment per bin and in the tail."""
        u = last / sd
        tail = math.erfc(u / math.sqrt(2))
        dens = np.exp(-z2 / (2 * sd * sd)) / (sd * math.sqrt(2 * math.pi))
        extra = u * math.exp(-u * u / 2) * math.sqrt(2 / math.pi) / tail if tail else 0.
        return share * np.r_[dens, tail], np.r_[z2, sd * sd * (1 + extra)]

    p, a = .1, float(S.width(hist))
    k = 5.
    for _ in range(max_iter):
        (d0, m0), (d1, m1) = component(1 - p, a), component(p, k * a)
        both = d0 + d1
        w1 = n * np.divide(d1, both, out=np.ones_like(both), where=both > 0)
        w0 = n - w1
        new = w1.sum() / total, math.sqrt((w0 @ m0) / w0.sum()), math.sqrt((w1 @ m1) / w1.sum())
        step = max(abs(new[0] - p), abs(new[1] / a - 1), abs(new[2] / (k * a) - 1))
        p, a, k = new[0], new[1], new[2] / new[1]
        if step < tol:
            break
    return {"p": float(p), "k": float(k), "z_scale": float(a), "converged": bool(step < tol)}


def supported(counts):
    """Classes with enough visits and files. ``counts``: (files, classes)."""
    return ((counts.sum(axis=0) >= S.MIN_VISITS_CELL)
            & ((counts >= S.MIN_VISITS_FILE).sum(axis=0) >= S.MIN_FILES_CELL))


def fit(single, s2p1_report):
    """``single``: per S2P1 file its z histograms (2, 8, NBIN) for BP and RP, n = 1, median,
    r = 0. G takes r from the S2P1 report."""
    out = {b: {} for b in S.BANDS}
    for label in S.G_LABELS[FIRST_G:]:
        model = s2p1_report["bands"]["G"]["ranges"].get(label, {}).get("fits", {}).get("mean")
        if model:
            out["G"][label] = {"r": model["r"]}
    z = np.stack(single)
    for b in (1, 2):
        for g in range(FIRST_G, 8):
            h = z[:, b - 1, g]
            if supported(h.sum(axis=-1)[:, None])[0]:
                out[S.BANDS[b]][S.G_LABELS[g]] = fit_mixture(h.sum(axis=0))
    return out


def pairs(d):
    """The (p, k) to simulate around a converged fit."""
    return [(min(1., d["p"] * a), d["k"] * c) for a in P_FACTORS for c in K_FACTORS]


def param_array(params):
    """Measurement: (3, 8, N_PAIR, 2), (r, -) for G and (p, k) for BP and RP; NaN is not simulated."""
    a = np.full((3, 8, N_PAIR, 2), np.nan)
    for b, band in enumerate(S.BANDS):
        for label, d in params[band].items():
            g = S.G_LABELS.index(label)
            if b == 0:
                a[b, g, 0] = d["r"], 0.
            elif d["converged"]:
                a[b, g] = pairs(d)
    return a


def frozen_array(frozen):
    """Confirmation: (3, 8, 1, 2), the ranges with a model and their chosen parameters only."""
    check_frozen(frozen)
    a = np.full((3, 8, 1, 2), np.nan)
    for b, band in enumerate(S.BANDS):
        for label, d in (frozen[band]["ranges"].items() if frozen[band] is not None else ()):
            a[b, S.G_LABELS.index(label), 0] = (d["r"], 0.) if b == 0 else (d["p"], d["k"])
    return a


def check_frozen(frozen):
    """Every band is None or a complete model, and at least one has a model."""
    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    ok = set(frozen) == set(S.BANDS) and any(m is not None for m in frozen.values())
    for band, model in frozen.items():
        if model is None:
            continue
        keys = {"r", "s"} if band == "G" else {"p", "k", "s"}
        ok = (ok and isinstance(model, dict) and set(model) == {"ranges"}
              and len(model["ranges"]) >= MIN_RANGES
              and all(g in S.G_LABELS[FIRST_G:] and set(d) == keys and all(map(number, d.values()))
                      and d["s"] > 0 and (d["r"] >= 0 if band == "G" else 0 <= d["p"] <= 1 and d["k"] > 0)
                      for g, d in model["ranges"].items()))
    if not ok:
        raise ValueError("incomplete or invalid frozen model")


# ------------------------------------------------------------------ histograms
@njit(cache=True)
def _count(flux, se, cls, mv, H):
    """Residual against the leave-one-out median over its independent-noise error."""
    m = cls.size - 1
    v = S._medvar(mv, m)
    d = S._residuals(flux)
    total = (1. / se).sum()
    for i, c in enumerate(cls):
        H[c, S._bin(d[i] / math.sqrt(se[i] ** 2 + v * m / (total - 1. / se[i]) ** 2))] += 1
    return d


@njit(cache=True)
def _flux(b, buf, n):
    if b == 0:
        return buf[:n].sum() / n
    K._isort(buf, n)
    return K._median_sorted(buf, n)


@njit(cache=True)
def _fill(r0, end, nvis, start, group, f, e, mask, mv, par, rng, observed, simulated, mmag):
    size = max(1, (end - r0).max())
    err, buf = np.empty(size), np.empty(size)
    n_pair = par.shape[2]
    fl, se, sim = np.empty(size), np.empty(size), np.empty((n_pair, size))
    x, u01 = np.empty(size), np.empty(size)
    cls, ptr = np.empty(size, np.int64), np.zeros(size + 1, np.int64)
    v1 = 0
    for s, g in enumerate(group):
        v0 = v1
        v1 += nvis[s]
        if g < 0:
            continue
        for b in range(3):
            if np.isnan(par[b, g, 0, 0]):
                continue
            bit = 1 if b == 0 else 2
            k = nt = 0
            for j in range(v0, v1):
                n, var = 0, 0.
                for u in range(start[j], start[j + 1] if j + 1 < v1 else end[s]):
                    if not (mask[u] & bit) and K._valid(f[b, u], e[b, u]):
                        buf[n] = f[b, u]
                        err[nt + n] = e[b, u]
                        var += err[nt + n] ** 2
                        n += 1
                if n == 0:
                    continue
                nt += n
                fl[k] = _flux(b, buf, n)
                se[k] = math.sqrt(var) / n * (1. if b == 0 else math.sqrt(S._medvar(mv, n)))
                cls[k] = S._n_class(n)
                k += 1
                ptr[k] = nt
            if k < S.MIN_VISITS_SOURCE:
                continue
            st = np.median(err[:nt])
            # Noise at s = 1. The source's flux is left out: it cancels in the residual.
            # All pairs (p, k) share the random numbers.
            for i in range(k):
                n = ptr[i + 1] - ptr[i]
                shared = par[b, g, 0, 0] * st * rng.standard_normal() if b == 0 else 0.
                for u in range(n):
                    x[u] = err[ptr[i] + u] * rng.standard_normal() + shared
                    if b:
                        u01[u] = rng.random()
                for q in range(1 if b == 0 else n_pair):
                    for u in range(n):
                        wide = b > 0 and u01[u] < par[b, g, q, 0]
                        buf[u] = x[u] * par[b, g, q, 1] if wide else x[u]
                    sim[q, i] = _flux(b, buf, n)
            for q in range(1 if b == 0 else n_pair):
                _count(sim[q, :k], se[:k], cls[:k], mv, simulated[b, g, :, q])
            d = _count(fl[:k], se[:k], cls[:k], mv, observed[b, g])
            if b == 0:
                med = np.median(fl[:k])
                if med > 0:
                    for i in range(k):
                        mmag[g, cls[i], S._bin(1085.7362 * d[i] / med / MMAG_UNIT)] += 1


def file_histograms(rows, cfg, par, skip_cells=(), seed=S.SEED):
    """Observed and simulated histograms of one file, development cells only.
    ``par``: from ``param_array`` or ``frozen_array``."""
    VP.assert_open(rows.sid)
    rows = VP.sort_rows(rows)
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    cells, inv = np.unique(rows.sid[r0] >> 43, return_inverse=True)
    keep = (VP.cell_partition(cells, cfg["devval_salt"]) == 0) & ~np.isin(cells, list(skip_cells))
    r0, r1, r1v = (a[keep[inv]] for a in (r0, r1, r1v))
    H = {k: np.zeros(shape, np.uint32) for k, shape in shapes(par.shape[2]).items()}
    rng = np.random.default_rng(seed)
    visits = no_g = 0
    for _, block, first, end in S._chunks(rows, r0, r1, r1v, min(250_000, cfg["block_rows"])):
        mask = VP.mask_flags(block, cfg)
        off, vis = VP.visits_of(first, end, block, mask, cfg)
        nv = np.diff(off)
        enc = VP.encode(off, vis)
        group = np.searchsorted(S.G_EDGES, enc["ref"][0] / 65536., side="right")
        group[enc["k"][0] == K.KABSENT] = -1
        start = np.empty(nv.sum(), np.int64)
        K.visit_starts(first, end, block.t, cfg["visit_gap_d"], cfg["visit_tmax_d"], nv, start)
        _fill(first, end, nv, start, group, block.f, block.e, mask, cfg["_medvar"], par, rng,
              H["observed"], H["simulated"], H["mmag"])
        visits += int(nv.sum())
        no_g += int((group < 0).sum())
    return H, {"dev_sources": int(r0.size), "dev_rows": int((r1 - r0).sum()),
               "dev_visits": visits, "dev_sources_without_g": no_g}


# ------------------------------------------------------------------ judgement
def _classes(h):
    """(..., 6, NBIN) with classes 5-7 and >= 8 to (..., 6, NBIN) with >= 5 and >= 8."""
    return np.concatenate([h[..., :4, :], h[..., 4:, :].sum(axis=-2, keepdims=True),
                           h[..., 5:, :]], axis=-2)


def _se(draws):
    draws = draws[np.isfinite(draws)]
    return float(draws.std(ddof=1)) if draws.size > 1 else None


def _pool(files, key, b, g, pair=None):
    """(files, 6 classes, NBIN)"""
    return _classes(np.stack([h[key][b, g] if pair is None else h[key][b, g, :, pair] for h in files]))


def _judged(obs):
    judged = supported(obs.sum(axis=-1))
    judged[5] = False
    return judged


def _shares(h, edges):
    """Counts of |z| between ``edges``; the last class is everything beyond."""
    h = np.asarray(h, float)
    n = h[S.ZERO:].copy()
    n[1:] += h[S.ZERO - 1::-1]
    return np.diff(np.r_[0., np.interp(edges, S.POS, n[:-1].cumsum()), n.sum()])


def choose_pair(observed, simulated):
    """Index of the simulated |z|/W distribution (n = 1) with the largest multinomial
    likelihood for the observed one. 40 log-spaced classes up to 30 W, or to the last edge
    of the histograms if that is nearer; half a count is added to every simulated class."""
    w_obs, w_sim = S.width(observed), S.width(simulated)
    if not (w_obs > 0 and np.all(w_sim > 0)):
        return None
    edges = np.geomspace(.1, min(30., S.POS[-1] / max(w_obs, w_sim.max())), 40)
    n = _shares(observed, edges * w_obs)
    like = []
    for h, w in zip(simulated, w_sim):
        q = _shares(h, edges * w) + .5
        like.append(n @ np.log(q / q.sum()))
    return int(np.argmax(like))


def calibrate(files, b, g, d):
    """Measurement only: (pair, parameters with s), or None if s cannot be set."""
    obs = _pool(files, "observed", b, g)
    use, pair = _judged(obs), 0
    if b:
        use &= np.arange(6) == 0
    if not use.any():
        return None
    if b:
        pair = choose_pair(obs[:, 0].sum(axis=0),
                           sum(h["simulated"][b, g, 0].astype(np.int64) for h in files))
        if pair is None:
            return None
    ratio = (S.width(obs.sum(axis=0)[use])
             / S.width(_pool(files, "simulated", b, g, pair).sum(axis=0)[use]))
    s = float(np.exp(np.log(ratio).mean()))
    if not (math.isfinite(s) and s > 0):
        return None
    return pair, ({"r": d["r"], "s": s} if b == 0 else dict(zip("pk", pairs(d)[pair]), s=s))


def _judge_range(files, b, g, weights, pair, s):
    """Score one band and G range with given parameters."""
    obs, sim = _pool(files, "observed", b, g), _pool(files, "simulated", b, g, pair)
    counts = obs.sum(axis=-1)
    judged = _judged(obs)
    pooled, w_sim = obs.sum(axis=0), S.width(sim.sum(axis=0))
    w_obs = S.width(pooled)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = w_obs / w_sim / s
        if b == 0:
            res = _classes(np.stack([h["mmag"][g] for h in files]))
            limit = 3. if g <= S.G_LABELS.index("18-19") else 10.
            median = S.quantile(res.sum(axis=0), .5) * MMAG_UNIT
        else:
            res, limit = obs, .1
            median = S.quantile(pooled, .5) / w_obs
    cells = {}
    for c in np.flatnonzero(counts.any(axis=0)):
        draw = weights @ obs[:, c]
        with np.errstate(invalid="ignore", divide="ignore"):
            w = S.width(draw)
            ratios = w / S.width(weights @ sim[:, c]) / s
            medians = (S.quantile(weights @ res[:, c], .5) * MMAG_UNIT if b == 0
                       else S.quantile(draw, .5) / w)
        beyond = S.beyond5(pooled[c], s * w_sim[c])
        expected = S.beyond5(sim[:, c].sum(axis=0), w_sim[c])
        cells[N_LABELS[c]] = {
            "visits": int(counts[:, c].sum()), "files": int((counts[:, c] > 0).sum()),
            "judged": bool(judged[c]), "width_observed": float(w_obs[c]),
            "width_simulated": float(s * w_sim[c]), "ratio": float(ratio[c]), "ratio_se": _se(ratios),
            "median": float(median[c]), "median_se": _se(medians), "beyond5_observed": beyond,
            "beyond5_simulated": expected,
            "rule1": bool(.9 <= ratio[c] <= 1.1), "rule2": bool(abs(median[c]) <= limit),
            "rule3": bool(beyond <= expected + .01) if b and c >= 2 else None}
    return {"judged": bool(judged.sum() >= MIN_CLASSES), "s": s, "classes": cells}


def _holds(values):
    """At least 90 % of the values are true; nothing to judge does not count as true."""
    return len(values) > 0 and sum(values) >= .9 * len(values)


def _setup(files):
    n = len(files)
    draws = np.random.default_rng(S.SEED).integers(n, size=(S.N_BOOT, n))
    weights = np.array([np.bincount(d, minlength=n) for d in draws], float)
    return weights, {"files": n, "bootstrap": {"draws": S.N_BOOT, "seed": S.SEED},
                     "median_unit": {"G": "mmag", "BP": "W_observed", "RP": "W_observed"}, "bands": {}}


def _cells(r):
    return [c for c in r["classes"].values() if c["judged"]]


def select(files, params):
    """Measurement: choose p and k, set s, judge the ranges and select the bands' models."""
    weights, report = _setup(files)
    for b, band in enumerate(S.BANDS):
        ranges, passed = {}, {}
        for label, d in params[band].items():
            g = S.G_LABELS.index(label)
            found = calibrate(files, b, g, d) if b == 0 or d["converged"] else None
            if found is None:
                ranges[label] = {"judged": False, "passes": False, "classes": {}}
                continue
            pair, model = found
            r = ranges[label] = {**_judge_range(files, b, g, weights, pair, model["s"]), "parameters": model}
            if b:
                r["k_at_upper_end"] = pair % len(K_FACTORS) == len(K_FACTORS) - 1
            r["passes"] = r["judged"] and all(c[k] is not False for c in _cells(r)
                                              for k in ("rule1", "rule2", "rule3"))
            if r["passes"]:
                passed[label] = model
        failed = sum(r["judged"] for r in ranges.values()) - len(passed)
        ok = failed <= MAX_FAILED and len(passed) >= MIN_RANGES
        report["bands"][band] = {"ranges": ranges, "model": {"ranges": passed} if ok else None}
    return report


def confirm(files, frozen):
    """Score the frozen models on the confirmation files. Nothing is fitted."""
    check_frozen(frozen)
    weights, report = _setup(files)
    for b, band in enumerate(S.BANDS):
        model = frozen[band]
        if model is None:
            report["bands"][band] = {"ranges": {}, "model": None, "confirmed": False}
            continue
        ranges = {g: _judge_range(files, b, S.G_LABELS.index(g), weights, 0, d["s"])
                  for g, d in model["ranges"].items()}
        count = [r for r in ranges.values() if r["judged"]]
        cells = [c for r in count for c in _cells(r)]
        ok = (len(count) >= MIN_RANGES and 3 * len(count) >= 2 * len(ranges)
              and all(.8 <= c["ratio"] <= 1.25 for c in cells)
              and _holds([c["rule1"] for c in cells]) and _holds([c["rule2"] for c in cells])
              and (b == 0 or _holds([c["rule3"] for c in cells if c["rule3"] is not None])))
        report["bands"][band] = {"ranges": ranges, "ranges_counted": len(count), "confirmed": ok,
                                 "model": {"ranges": {g: d for g, d in model["ranges"].items()
                                                      if ranges[g]["judged"]}} if ok else None}
    return report
