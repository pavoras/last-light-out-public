"""Visit-error selection and independent confirmation (prereg/S2P1_visit_error.md)."""
import hashlib
import math

import numpy as np
from numba import njit

from . import kernels as K
from . import vproduct as VP

BANDS = ("G", "BP", "RP")
G_EDGES = (13., 14.5, 16., 17., 18., 19., 20.)
G_LABELS = ("<13", "13-14.5", "14.5-16", "16-17", "17-18", "18-19", "19-20", ">=20")
N_LABELS = ("1", "2", "3", "4", "5-7", ">=8")
ESTIMATORS = ("ivar", "mean", "median")
GRID = (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.25, 1.5, 2., 2.5, 3.)
LIST_SHA256 = {"measure": "446c527b71ca306e75dea706669c1e575c02a20fc32ac8ba0af0bd1fa3e37144",
               "confirm": "e509cca345fa6d6fc736c97bdf7c7491b365c27a887729134e0b74a9dd428f29"}
FLAG_COLS = ("acq", "proc", "ccd", "xp")
MIN_VISITS_SOURCE = 8
MIN_VISITS_CELL, MIN_FILES_CELL, MIN_VISITS_FILE = 10_000, 5, 500
MIN_CLASSES, MIN_RANGES, MAX_FAILED = 4, 3, 1
N_BOOT, SEED = 200, 1

# Symmetric log1p bins, a separate zero and explicit overflows past ~40.
# Width near |z|=1 is .0039. The 1100th edge is exactly 5.
SIDE = 1680
STEP = math.log(51) / 1100
POS = np.expm1(STEP * np.arange(SIDE + 1)) / 10
POS[1100] = 5.
ZERO = SIDE + 1
NBIN = 2 * ZERO + 1
EDGES = np.r_[-POS[-1], -POS[::-1], POS, POS[-1]]
CELL = (3, 8, 6)
MODEL = (3, len(GRID), NBIN)
# The Gaussian check has one model, s=1 and r=0.
SHAPES = {"visit_z": CELL + MODEL, "gaussian": CELL + (3, NBIN),
          "quiet": (2, 8, 6) + MODEL, "error3": (3, 8, 3, NBIN),
          "transit_z": CELL + (NBIN,), "diff_z": CELL + (NBIN,),
          "flags": CELL + (4, 32, 2, 4)}


def select_files(rows) -> tuple[list[str], list[str]]:
    """(measure, confirm): per stratum the file names with the smallest and the second
    smallest sha256("S2P1:" + name). ``rows``: (path, stratum) pairs."""
    strata: dict[str, list[str]] = {}
    for path, stratum in rows:
        strata.setdefault(stratum, []).append(path.replace("\\", "/").rsplit("/", 1)[-1])
    names = [n for v in strata.values() for n in v]
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError("a file name occurs twice in the strata file")
    if any(not n.endswith(".parquet") or any(c in n for c in "*?[]:") for n in names):
        raise ValueError("invalid shard name")
    if len(strata) != 15 or min(len(v) for v in strata.values()) < 2:
        raise ValueError("expected 15 strata with at least two files each")
    ranked = [sorted(strata[s], key=lambda n: hashlib.sha256(f"S2P1:{n}".encode()).hexdigest())
              for s in sorted(strata)]
    return [r[0] for r in ranked], [r[1] for r in ranked]


@njit(cache=True)
def _bin(x):
    if x == 0:
        return ZERO
    a = abs(x)
    k = min(SIDE, int(math.log1p(10 * a) / STEP))
    # Boundaries belong to the inner bin, including both signs of 5.
    if k and a <= POS[k]:
        k -= 1
    return ZERO + (k + 1 if x > 0 else -k - 1)


@njit(cache=True)
def _n_class(n):
    return n - 1 if n <= 4 else (4 if n <= 7 else 5)


@njit(cache=True)
def _medvar(mv, n):
    return 1. if n <= 2 else (mv[n] if n < mv.size else math.pi / 2)


@njit(cache=True)
def _residuals(x):
    """Subtract each leave-one-out median with one sort."""
    order = np.argsort(x)
    m = x.size - 1
    lo, hi = (m - 1) // 2, m // 2
    d = np.empty_like(x)
    for rank, i in enumerate(order):
        a = x[order[lo + int(rank <= lo)]]
        b = x[order[hi + int(rank <= hi)]]
        d[i] = x[i] - (a + b) / 2
    return d


@njit(cache=True)
def _grid(fl, sim, se, st, cls, mv, observed, gaussian, quiet, use_quiet):
    m = cls.size - 1
    v = _medvar(mv, m)
    d, null = _residuals(fl), _residuals(sim)
    for j, r in enumerate(GRID):
        var = se * se + (r * st) ** 2
        # The density at the median depends on the harmonic mean of the errors.
        inv = 1. / np.sqrt(var)
        total = inv.sum()
        for i, c in enumerate(cls):
            sd = math.sqrt(var[i] + v * m / (total - inv[i]) ** 2)
            z = _bin(d[i] / sd)
            observed[c, j, z] += 1
            if j == 0:  # r = 0
                gaussian[c, _bin(null[i] / sd)] += 1
            if use_quiet:
                quiet[c, j, z] += 1


@njit(cache=True)
def _fill(r0, end, nvis, start, group, low, t, tb, f, e, mask, cap, mv, rng,
          visit_z, gaussian, quiet, error3, transit_z, diff_z, loc):
    size = max(1, (end - r0).max())
    weights, buf, errors = np.empty(size), np.empty(size), np.empty(size)
    idx, cls = np.empty(size, np.int64), np.empty(size, np.int64)
    fl, sim, se = np.empty((3, size)), np.empty((3, size)), np.empty((3, size))
    v1 = 0
    for s, g in enumerate(group):
        v0 = v1
        v1 += nvis[s]
        if g < 0:
            continue
        for b in range(3):
            bit = 1 if b == 0 else 2
            k = nt = 0
            for j in range(v0, v1):
                a, h = start[j], start[j + 1] if j + 1 < v1 else end[s]
                if not any_valid(a, h, b, bit, f, e, mask):
                    continue
                x, _, _, n, W, Q = K._band_mean(a, h, b, bit, False, 0, cap, t, tb, f, e,
                                                  mask, weights, buf, idx)
                fl[0, k], se[0, k] = x, math.sqrt(Q) / W
                c = _n_class(n)
                cls[k] = c
                loc[b, j] = g * 6 + c
                mean = var = weighted = plain = 0.
                for i in range(n):
                    u = idx[i]
                    err = np.float64(e[b, u])
                    errors[nt] = err
                    nt += 1
                    mean += np.float64(f[b, u])
                    var += err * err
                    buf[i] = rng.standard_normal() * err
                    weighted += weights[i] * buf[i]
                    plain += buf[i]
                K._isort(buf, n)
                sim[0, k], sim[1, k], sim[2, k] = weighted / W, plain / n, K._median_sorted(buf, n)
                for i in range(n):
                    buf[i] = f[b, idx[i]]
                K._isort(buf, n)
                fl[1, k], fl[2, k] = mean / n, K._median_sorted(buf, n)
                se[1, k] = math.sqrt(var) / n
                se[2, k] = math.sqrt(_medvar(mv, n)) * se[1, k]
                k += 1
            if k < MIN_VISITS_SOURCE:
                loc[b, v0:v1] = -1
                continue
            st = np.median(errors[:nt])
            for mode in range(3):
                _grid(fl[mode, :k], sim[mode, :k], se[mode, :k], st, cls[:k], mv,
                      visit_z[b, g, :, mode], gaussian[b, g, :, mode],
                      quiet[b - 1, g, :, mode], b > 0 and low[s])
                for i in range(k):
                    if cls[i] == 2:
                        error3[b, g, mode, _bin(se[mode, i] / st)] += 1
            i = 0
            for j in range(v0, v1):
                if loc[b, j] < 0:
                    continue
                c = cls[i]
                diff_z[b, g, c, _bin((fl[0, i] - fl[1, i]) / se[1, i])] += 1
                i += 1
                prev = -1
                for u in range(start[j], start[j + 1] if j + 1 < v1 else end[s]):
                    if mask[u] & bit or not K._valid(f[b, u], e[b, u]):
                        continue
                    if prev >= 0:
                        d = np.float64(f[b, u]) - f[b, prev]
                        sd = math.hypot(e[b, u], e[b, prev])
                        transit_z[b, g, c, _bin(d / sd)] += 1
                    prev = u


@njit(cache=True)
def any_valid(a, h, b, bit, f, e, mask):
    for u in range(a, h):
        if not (mask[u] & bit) and K._valid(f[b, u], e[b, u]):
            return True
    return False


def _chunks(rows, r0, r1, r1v, limit):
    """Keep complete sources together even when one cell spans many blocks."""
    i = 0
    while i < len(r0):
        a = r0[i]
        j = max(i + 1, np.searchsorted(r1, a + limit, side="right"))
        sl = slice(i, j)
        yield sl, rows.take(slice(a, r1[j - 1])), r0[sl] - a, r1v[sl] - a
        i = j


def file_histograms(rows, cfg, skip_cells=(), seed=SEED):
    VP.assert_open(rows.sid)
    rows = VP.sort_rows(rows)
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    cells, inv = np.unique(rows.sid[r0] >> 43, return_inverse=True)
    keep = (VP.cell_partition(cells, cfg["devval_salt"]) == 0) & ~np.isin(cells, list(skip_cells))
    r0, r1, r1v = (a[keep[inv]] for a in (r0, r1, r1v))
    args = rows, r0, r1, r1v, min(250_000, cfg["block_rows"])
    group, scatter = np.empty(r0.size, int), np.empty(r0.size)
    nvis = np.empty(r0.size, np.int64)
    for sl, block, first, end in _chunks(*args):
        off, vis = VP.visits_of(first, end, block, VP.mask_flags(block, cfg), cfg)
        nvis[sl] = np.diff(off)
        enc = VP.encode(off, vis)
        group[sl] = np.searchsorted(G_EDGES, enc["ref"][0] / 65536., side="right")
        group[sl][enc["k"][0] == K.KABSENT] = -1
        sc, _, used = VP.scatter(off, vis["mv"], vis["sm"], vis["nu"], cfg["_cn"])
        scatter[sl] = np.where(used[0] >= MIN_VISITS_SOURCE, sc[0], np.nan)
    low = np.zeros(r0.size, bool)
    for g in range(8):
        ix = np.flatnonzero((group == g) & np.isfinite(scatter))
        low[ix[np.argsort(scatter[ix], kind="stable")[:ix.size // 2]]] = True

    H = {k: np.zeros(shape, np.uint32) for k, shape in SHAPES.items()}
    rng = np.random.default_rng(seed)
    for sl, block, first, end in _chunks(*args):
        nv = nvis[sl]
        start = np.empty(nv.sum(), np.int64)
        K.visit_starts(first, end, block.t, cfg["visit_gap_d"], cfg["visit_tmax_d"], nv, start)
        loc = np.full((3, start.size), -1, np.int64)
        _fill(first, end, nv, start, group[sl], low[sl], block.t, block.tb, block.f, block.e,
              VP.mask_flags(block, cfg), cfg["weight_cap"], cfg["_medvar"], rng,
              H["visit_z"], H["gaussian"], H["quiet"], H["error3"], H["transit_z"], H["diff_z"], loc)
        # Reuse the design's set/clear counters at unit kappa, zero floor.
        z = np.empty_like(block.f, dtype=float)
        ones = np.ones((3, first.size))
        K.transit_z(first, end, block.f, block.e, cfg["_zpc"], cfg["_sb"], ones,
                    np.zeros_like(ones), z, np.empty_like(ones))
        stop = np.roll(start, -1)
        stop[np.cumsum(nv)[nv > 0] - 1] = end[nv > 0]
        for b in range(3):
            ok = loc[b] >= 0
            a = start[ok]
            K.flag_counts(a, stop[ok], a, np.ones_like(a), z[b:b+1], block.flags,
                          loc[b, ok], H["flags"][b].reshape(48, 4, 32, 2, 4))
    return H, {"dev_sources": int(r0.size), "dev_rows": int((r1 - r0).sum()),
               "dev_visits": int(nvis.sum()), "dev_sources_without_g": int((group < 0).sum())}


def quantile(h, q):
    """Interpolate within the bin. An empty histogram has no quantile."""
    h = np.asarray(h)
    rows = h.reshape(-1, NBIN)
    sums = rows.cumsum(axis=1, dtype=float)
    target = q * sums[:, -1]
    k = (sums >= target[:, None]).argmax(axis=1)
    i = np.arange(k.size)
    with np.errstate(invalid="ignore"):
        frac = (sums[i, k] - target) / rows[i, k]
    return (EDGES[k + 1] - frac * (EDGES[k + 1] - EDGES[k])).reshape(h.shape[:-1])


def width(h):
    return (quantile(h, .84) - quantile(h, .16)) / 2


def beyond5(h, scale=1.):
    """P(|z/scale| > 5), splitting a boundary bin at the scaled threshold."""
    if not h.any():
        return np.nan
    a = 5 * scale
    k = np.searchsorted(POS, a, side="left")
    if k > SIDE:
        return np.nan
    both = h[ZERO+1:] + h[ZERO-1::-1]
    count = float(both[k:].sum())
    if k:
        count += both[k - 1] * (POS[k] - a) / (POS[k] - POS[k - 1])
    return count / h.sum()


def _fit(hist, judged):
    """Fit one estimator in one G range. First grid point wins a tie."""
    w = width(hist[judged])
    ok = np.all(np.isfinite(w) & (w > 0), axis=0)
    if not ok.any():
        return None
    med = quantile(hist[judged][:, ok], .5)
    logw = np.log(w[:, ok])
    logs = logw.mean(axis=0)
    loss = np.max(abs(logw - logs), axis=0)
    k = loss.argmin()
    ratios = np.exp(logw[:, k] - logs[k])
    j, s = np.flatnonzero(ok)[k], float(np.exp(logs[k]))
    return {"r": GRID[j], "s": s, "loss": float(loss[k]), "ratio3": float(width(hist[2, j]) / s),
            "passes": bool(((ratios >= .9) & (ratios <= 1.1)
                            & (abs(med[:, k] / s) <= .1)).all())}


def _score(samples):
    """Achieved error at n=3: pooled median, each G range's error times its W/s there."""
    values, counts = [], []
    for model, hist in samples:
        k = np.flatnonzero(hist)
        centers = (EDGES[k] + EDGES[k + 1]) / 2
        values.extend(model["s"] * np.hypot(centers, model["r"]) * model["ratio3"])
        counts.extend(hist[k])
    if not counts:
        return None
    order = np.argsort(values)
    cum = np.cumsum(np.asarray(counts)[order])
    n = int(cum[-1])
    ranks = [(n + 1) // 2, n // 2 + 1]
    return float(np.mean(np.asarray(values)[order[np.searchsorted(cum, ranks)]]))


def _diagnostics(z, gaussian, quiet, scale, weights):
    pooled = z.sum(axis=0)
    draws = width(weights @ z) / scale
    draws = draws[np.isfinite(draws)]
    d = {"width": float(width(pooled) / scale), "median": float(quantile(pooled, .5) / scale),
         "beyond5": beyond5(pooled, scale), "se": draws.std(ddof=1) if draws.size > 1 else None,
         "gaussian_width": float(width(gaussian))}
    if quiet is not None:
        d["quiet_width"] = float(width(quiet) / scale)
    return d


def _mask_counts(flags):
    # Bits that never occur have all counts in the clear column.
    bits = {f"{FLAG_COLS[c]}:{bit}": flags[c, bit].tolist()
            for c, bit in np.argwhere(flags[:, :, 1, 0] > 0)}
    return {"total": flags[0, 0].sum(axis=0).tolist(), "bits": bits}


def judge(files, selection=None):
    """Fit on measurement files, or score a frozen selection without fitting."""
    n = len(files)
    draws = np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))
    weights = np.array([np.bincount(d, minlength=n) for d in draws], float)
    report = {"files": n, "bootstrap": {"draws": N_BOOT, "seed": SEED},
              "mask_order": ["clear", "set"], "counters": ["n", "isolated", "confirmed", "single"],
              "bands": {}}
    for b, band in enumerate(BANDS):
        ranges, scored = {}, []
        samples = {e: {} for e in ESTIMATORS}
        frozen = selection[band] if selection is not None else None
        for g, label in enumerate(G_LABELS):
            z = np.stack([h["visit_z"][b, g] for h in files])
            counts = z[:, :, 0, 0].sum(axis=-1)
            if not counts.any():
                continue
            total, support = counts.sum(axis=0), (counts > 0).sum(axis=0)
            judged = ((total >= MIN_VISITS_CELL)
                      & ((counts >= MIN_VISITS_FILE).sum(axis=0) >= MIN_FILES_CELL))
            # N_LABELS[4:] are the classes with n >= 5.
            eligible = bool(judged.sum() >= MIN_CLASSES and judged[4:].any())
            fits, cells = {}, {}
            ranges[label] = {"judged": eligible, "fits": fits, "classes": cells}
            if selection is None and eligible:
                for i, e in enumerate(ESTIMATORS):
                    model = fits[e] = _fit(z[:, :, i].sum(axis=0), judged)
                    if model:
                        samples[e][label] = (model, sum(h["error3"][b, g, i] for h in files))
            if frozen:
                model = frozen["ranges"].get(label)
                if model:
                    fits[frozen["estimator"]] = model
            for c in np.flatnonzero(total):
                def pool(key, *index):
                    return sum(h[key][b, g, c][index] for h in files)

                pairs = pool("transit_z")
                items = {}
                cells[N_LABELS[c]] = {
                    "visits": int(total[c]), "files": int(support[c]), "judged": bool(judged[c]),
                    "pairs": {"width": float(width(pairs)), "beyond5": beyond5(pairs)},
                    "ivar_minus_mean": float(quantile(pool("diff_z"), .5)),
                    "mask": _mask_counts(pool("flags")), "z": items}
                for i, e in enumerate(ESTIMATORS):
                    if selection is not None and e not in fits:
                        continue
                    # Unfitted measurement cells report raw independent z.
                    model = fits.get(e) or {"s": 1., "r": 0.}
                    j = GRID.index(model["r"])
                    quiet = sum(h["quiet"][b-1, g, c, i, j] for h in files) if b else None
                    items[e] = _diagnostics(z[:, c, i, j], pool("gaussian", i), quiet,
                                            model["s"], weights)
                    if frozen and e in fits and judged[c]:
                        scored.append((items[e]["width"], items[e]["median"]))
        result = report["bands"][band] = {"ranges": ranges}
        if selection is not None:
            ok = (bool(scored) and all(.8 <= w <= 1.25 for w, _ in scored)
                  and sum(.9 <= w <= 1.1 and abs(m) <= .1 for w, m in scored) >= .9 * len(scored))
            result.update(confirmed=ok, model=frozen if ok else None)
            continue
        judged_ranges = [g for g, d in ranges.items() if d["judged"]]
        passing = {}
        for e in ESTIMATORS:
            passed = [g for g in judged_ranges if g in samples[e] and samples[e][g][0]["passes"]]
            if len(judged_ranges) - len(passed) <= MAX_FAILED and len(passed) >= MIN_RANGES:
                passing[e] = passed
        common = [g for g in judged_ranges if all(g in v for v in passing.values())]
        scores = {}
        for e in passing:
            score = _score([samples[e][g] for g in common])
            if score is not None:
                scores[e] = score
        best = min(scores, key=scores.get) if scores else None
        result.update(scores=scores, model=None if best is None else {
            "estimator": best, "ranges": {g: {k: samples[best][g][0][k] for k in ("s", "r")}
                                           for g in passing[best]}})
    return report
