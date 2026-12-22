"""Visits that deviate as a whole in BP and RP (prereg/S2P3_whole_visit.md). Judgement: s2p2.

A model of a range is {p, k, q, s}: p is the total share P chosen by S2P2, q the share of
visits with a shared term. Elsewhere a transit deviates with probability (p - q)/(1 - q)."""
import hashlib
import math

import numpy as np
from numba import njit

from . import kernels as K
from . import s2p1 as S
from . import s2p2 as M
from . import vproduct as VP

BANDS = ("BP", "RP")
Q_GRID = (0., .005, .01, .015, .02, .03, .04, .06)
CONFIRM_SHA256 = "a5093235fa6f7b6234d8cd9cffb9c64801a195171c9bcf054f9e68a4a6c5fb96"


def third_files(rows):
    """Per stratum, in sorted order, the file name with the third smallest S2P1 hash."""
    rows = [(path.replace("\\", "/").rsplit("/", 1)[-1], stratum) for path, stratum in rows]
    used = set(sum(S.select_files(rows), []))
    strata = {s: [n for n, t in rows if t == s and n not in used] for s in sorted({s for _, s in rows})}
    if not all(strata.values()):
        raise ValueError("a stratum has fewer than three files")
    return [min(v, key=lambda n: hashlib.sha256(f"S2P1:{n}".encode()).hexdigest())
            for v in strata.values()]


def q_values(p):
    return [q for q in Q_GRID if q <= p]


def shapes(n_q=len(Q_GRID)):
    """As in S2P2 without mmag; the G entries stay empty."""
    return {"observed": S.CELL + (S.NBIN,), "simulated": S.CELL + (n_q, S.NBIN)}


def param_array(params):
    """Measurement: (3, 8, len(Q_GRID), 3) with (p, k, q); NaN is not simulated."""
    a = np.full((3, 8, len(Q_GRID), 3), np.nan)
    for band in BANDS:
        for label, d in params[band].items():
            for i, q in enumerate(q_values(d["p"])):
                a[S.BANDS.index(band), S.G_LABELS.index(label), i] = d["p"], d["k"], q
    return a


def _without_q(frozen):
    """The frozen models in the form of S2P2, which has no q and a G band."""
    return {"G": None, **{b: m and {**m, "ranges": {g: {k: v for k, v in d.items() if k != "q"}
                                                    for g, d in m["ranges"].items()}}
                          for b, m in frozen.items()}}


def check_frozen(frozen):
    """Every band is None or a complete model, and at least one has a model."""
    for m in frozen.values():
        if m is not None and "ranges" not in m:
            raise ValueError("incomplete or invalid frozen model")
    M.check_frozen(_without_q(frozen))
    if not all(d.get("q") in q_values(d["p"]) for m in frozen.values() if m
               for d in m["ranges"].values()):
        raise ValueError("incomplete or invalid frozen model")


def frozen_array(frozen):
    """Confirmation: (3, 8, 1, 3), the ranges with a model only."""
    check_frozen(frozen)
    a = np.full((3, 8, 1, 3), np.nan)
    for band, m in frozen.items():
        for label, d in (m["ranges"].items() if m else ()):
            a[S.BANDS.index(band), S.G_LABELS.index(label), 0] = d["p"], d["k"], d["q"]
    return a


# ------------------------------------------------------------------ histograms
@njit(cache=True)
def _fill(r0, end, nvis, start, group, f, e, mask, mv, par, rng, observed, simulated):
    """s2p2._fill for BP and RP with the shared term. All q share the random numbers."""
    size, n_q = max(1, (end - r0).max()), par.shape[2]
    err, buf, x, u01 = np.empty(size), np.empty(size), np.empty(size), np.empty(size)
    fl, se, sim = np.empty(size), np.empty(size), np.empty((n_q, size))
    cls, ptr = np.empty(size, np.int64), np.zeros(size + 1, np.int64)
    v1 = 0
    for s, g in enumerate(group):
        v0 = v1
        v1 += nvis[s]
        if g < 0:
            continue
        for b in range(1, 3):
            if np.isnan(par[b, g, 0, 0]):
                continue
            k = nt = 0
            for j in range(v0, v1):
                n, var = 0, 0.
                for u in range(start[j], start[j + 1] if j + 1 < v1 else end[s]):
                    if not (mask[u] & 2) and K._valid(f[b, u], e[b, u]):
                        buf[n] = f[b, u]
                        err[nt + n] = e[b, u]
                        var += err[nt + n] ** 2
                        n += 1
                if n == 0:
                    continue
                nt += n
                fl[k] = M._flux(b, buf, n)
                se[k] = math.sqrt(var) / n * math.sqrt(S._medvar(mv, n))
                cls[k] = S._n_class(n)
                k += 1
                ptr[k] = nt
            if k < S.MIN_VISITS_SOURCE:
                continue
            st = np.median(err[:nt])
            for i in range(k):
                n = ptr[i + 1] - ptr[i]
                whole, y = rng.random(), rng.standard_normal()
                for u in range(n):
                    x[u], u01[u] = err[ptr[i] + u] * rng.standard_normal(), rng.random()
                for h in range(n_q):
                    p, factor, q = par[b, g, h]
                    if np.isnan(q):
                        continue
                    if whole < q:           # as a whole, with normal noise only
                        for u in range(n):
                            buf[u] = x[u] + factor * st * y
                    else:
                        for u in range(n):
                            buf[u] = x[u] * factor if u01[u] < (p - q) / (1 - q) else x[u]
                    sim[h, i] = M._flux(b, buf, n)
            for h in range(n_q):
                if not np.isnan(par[b, g, h, 2]):
                    M._count(sim[h, :k], se[:k], cls[:k], mv, simulated[b, g, :, h])
            M._count(fl[:k], se[:k], cls[:k], mv, observed[b, g])


def file_histograms(rows, cfg, par, skip_cells=(), seed=S.SEED):
    """Observed and simulated histograms of one file, development cells only (as in s2p2)."""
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
              H["observed"], H["simulated"])
        visits += int(nv.sum())
        no_g += int((group < 0).sum())
    return H, {"dev_sources": int(r0.size), "dev_rows": int((r1 - r0).sum()),
               "dev_visits": visits, "dev_sources_without_g": no_g}


# ------------------------------------------------------------------ judgement
def calibrate(files, b, g, d):
    """Measurement only: (index of q, model), or None. q from n >= 5, then s from n = 1."""
    obs = M._pool(files, "observed", b, g)
    judged, qs = M._judged(obs), q_values(d["p"])
    if not (judged[0] and judged[4]):
        return None
    sim = sum(h["simulated"][b, g, 4:, :len(qs)].sum(axis=0, dtype=np.int64) for h in files)
    i = M.choose_pair(obs[:, 4].sum(axis=0), sim)
    if i is None:
        return None
    single = sum(h["simulated"][b, g, 0, i].astype(np.int64) for h in files)
    s = float(S.width(obs[:, 0].sum(axis=0)) / S.width(single))
    if not (math.isfinite(s) and s > 0):
        return None
    return i, {"p": d["p"], "k": d["k"], "q": qs[i], "s": s}


def select(files, params):
    """Measurement: choose q, set s, judge the ranges and select the bands' models."""
    weights, report = M._setup(files)
    del report["median_unit"]["G"]
    for band in BANDS:
        b, ranges, passed = S.BANDS.index(band), {}, {}
        for label, d in params[band].items():
            g = S.G_LABELS.index(label)
            found = calibrate(files, b, g, d)
            if found is None:
                ranges[label] = {"judged": False, "passes": False, "classes": {}}
                continue
            i, model = found
            r = ranges[label] = {**M._judge_range(files, b, g, weights, i, model["s"]),
                                 "parameters": model, "q_at_upper_end": model["q"] == q_values(d["p"])[-1]}
            r["passes"] = r["judged"] and all(c[k] is not False for c in M._cells(r)
                                              for k in ("rule1", "rule2", "rule3"))
            if r["passes"]:
                passed[label] = model
        failed = sum(r["judged"] for r in ranges.values()) - len(passed)
        ok = failed <= M.MAX_FAILED and len(passed) >= M.MIN_RANGES
        report["bands"][band] = {"ranges": ranges, "model": {"ranges": passed} if ok else None}
    return report


def confirm(files, frozen):
    """Score the frozen models with the rules of S2P2. Nothing is fitted."""
    check_frozen(frozen)
    report = M.confirm(files, _without_q(frozen))
    del report["bands"]["G"], report["median_unit"]["G"]
    for band, d in report["bands"].items():
        if d["model"]:                      # M.confirm drops ranges that do not count
            d["model"] = {"ranges": {g: frozen[band]["ranges"][g] for g in d["model"]["ranges"]}}
    return report
