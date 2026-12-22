"""T012: one-sided outlier runs and reference stars in decoded V shards (counts only).

Deviation of a visit, on the flux scale of T008 (its error model is one of fluxes): with
f0 the flux of the source's median magnitude, x = f / f0 - 1 and e = quoted visit error at
f0, both times 2.5 / ln 10, a visit deviates at depth floor d if |G - median| >= d and
|x| >= n_widths * s * sqrt(e^2 + (r sigma_t)^2). sigma_t, the source's median quoted transit
error, is not in V; it is taken as the median over visits of e * sqrt(transits), each visit
weighted by its number of transits.

Runs count usable visits only. ``strict``: deviating visits in direct succession; ``gap``:
the most deviating visits in a window that holds at most one normal visit. Two runs are
separate if at least two normal visits lie between them; a source with two or more separate
runs on the same side and floor is *recurrent*.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

A_MAG = 2.5 / math.log(10.0)
SIDES = ("fainter", "brighter")
MODES = ("strict", "gap")
SETS = ("all", "not_recurrent")
SPANS = ("<50", "50-100", ">100")
VISITS = ("random", "fainter", "brighter")
SCORES = ("d1_S", "d3_fade", "d3_bright")
SCORE_SIDE = (0, 0, 1)
RANGE_EDGES = (14.5, 16.0, 17.0, 18.0, 19.0, 20.0)
RANGE_LABELS = ("14.5-16", "16-17", "17-18", "18-19", "19-20", ">=20")
N_MAX = 255                             # visits per source, last entry open
K_MAX, L_MAX = 5, 4                     # last entries open
REF_EDGES = (1, 5, 10, 20, 50, 100)     # reference stars per visit
SHARE_EDGES = (1e-9, .01, .02, .05, .1, .2, .5)
SCORE_BIN, SCORE_HALF = 20, 200         # bins of asinh(score), 1/20 wide; last bin = no score
QUANTILES = (.05, .25, .5, .75, .95, .99)


# ------------------------------------------------------------------ groups
def shape_of_groups(cfg):
    return (round((cfg["g_max"] - cfg["g_min"]) / cfg["g_step"]), 3, 5,
            len(cfg["visit_class_edges"]))


def shapes(cfg):
    g = (int(np.prod(shape_of_groups(cfg))),)
    f = g + (2, len(cfg["depth_floors_mag"]))
    c = g + (len(VISITS),)
    return {"n_hist": g + (N_MAX + 1,), "n_hist_recurrent": f + (N_MAX + 1,),
            "deviating": f + (2,), "k": f + (2, K_MAX + 1), "longest": f + (2, 2, L_MAX + 1),
            "span": f + (2, 2, L_MAX + 1, 3), "span_one_outside": f + (2, 2, L_MAX + 1, 3),
            "ref_all": c + (len(REF_EDGES) + 1,), "ref_tested": c + (len(REF_EDGES) + 1,),
            "ref_visits": c, "ref_deviating": c + (2,), "ref_expected": c + (2,),
            "ref_unmatched": c, "ref_share": c + (2, len(SHARE_EDGES) + 1),
            "scores": (4, len(SCORES), L_MAX + 1, 2 * SCORE_HALF + 2)}


def model_table(confirmation):
    """(6, 2) s and r per G range of the confirmed G model of T008."""
    g = confirmation["bands"]["G"]
    if g["confirmed"] is not True or set(g["model"]["ranges"]) != set(RANGE_LABELS):
        raise ValueError("no complete confirmed G model")
    return np.array([[g["model"]["ranges"][k][p] for p in "sr"] for k in RANGE_LABELS])


# ------------------------------------------------------------------ kernels
@njit(cache=True)
def _weighted_median(x, w):
    order = np.argsort(x)
    half, acc = w.sum() / 2, 0.0
    for i in order:
        acc += w[i]
        if acc >= half:
            return x[i]
    return x[order[-1]]


@njit(cache=True)
def visit_widths(off, g, eg, ntr, table, edges, min_visits):
    """Median G and usable visits per source; per visit G - median and the signed deviation
    in predicted widths (positive = fainter). NaN without a G value or a model."""
    ns = off.size - 1
    med, n = np.full(ns, np.nan), np.zeros(ns, np.int64)
    dm, z = np.full(g.size, np.nan), np.full(g.size, np.nan)
    for s in range(ns):
        a, b = off[s], off[s + 1]
        use = a + np.flatnonzero(np.isfinite(g[a:b]))
        n[s] = use.size
        if use.size < min_visits:
            continue
        m = med[s] = np.median(g[use])
        k = np.searchsorted(edges, m, side="right") - 1
        d = g[use] - m
        dm[use] = d
        if k < 0:
            continue
        rel = 10.0 ** (-0.4 * d)
        e = eg[use] * rel                       # A sigma_f / f0
        w = ntr[use].astype(np.float64)
        st = _weighted_median(e * np.sqrt(w), w)
        z[use] = A_MAG * (1.0 - rel) / (table[k, 0] * np.sqrt(e**2 + (table[k, 1] * st) ** 2))
    return med, n, dm, z


@njit(cache=True)
def runs(off, t, usable, hit, src):
    """Per source of ``src``: deviating visits, separate runs, and for strict and gap the
    length and span of the longest run (the longest in time among equals)."""
    out = np.zeros((src.size, 4), np.int64)     # k, separate runs, strict, gap
    span = np.zeros((src.size, 2))
    for i, s in enumerate(src):
        prev = cur = 0                          # run before a single normal visit, present run
        t_prev = t_cur = 0.0
        for j in range(off[s], off[s + 1]):
            if not usable[j]:
                continue
            if not hit[j]:
                prev, t_prev, cur = cur, t_cur, 0
                continue
            out[i, 0] += 1
            if cur == 0:
                t_cur = t[j]
                if prev == 0:
                    out[i, 1] += 1
            cur += 1
            for m in range(2):
                both = m == 1 and prev > 0
                size = cur + (prev if both else 0)
                length = t[j] - (t_prev if both else t_cur)
                if size > out[i, 2 + m] or (size == out[i, 2 + m] and length > span[i, m]):
                    out[i, 2 + m], span[i, m] = size, length
    return out, span


@njit(cache=True)
def references(coff, src, t, x, y, med, has_z, hit, tcoff, target, window, dmag):
    """Per target visit: reference stars with a visit, those with a noise model, and of
    these the deviating ones per side. Visits are sorted by time within each cell."""
    out = np.zeros((target.size, 4), np.int64)
    for c in range(coff.size - 1):
        a, b = coff[c], coff[c + 1]
        for i in range(tcoff[c], tcoff[c + 1]):
            v = target[i]
            j = a + np.searchsorted(t[a:b], t[v] - window)
            while j < b and t[j] <= t[v] + window:
                if (src[j] != src[v] and abs(med[j] - med[v]) < dmag
                        and (abs(x[j] - x[v]) > 1 or abs(y[j] - y[v]) > 1)):
                    out[i, 0] += 1
                    if has_z[j]:
                        out[i, 1] += 1
                        out[i, 2] += hit[0, j]
                        out[i, 3] += hit[1, j]
                j += 1
    return out


@njit(cache=True)
def expected_runs(weight, q, gap):
    """Expected sources by longest run (0..4+) when every visit deviates independently with
    probability q; ``weight[n]`` sources have n visits. Columns: all; at most one deviating
    visit outside the run; not recurrent; both. Markov chain over (run before a single
    normal visit, present run, longest, outside, separate runs); run lengths are capped at 6,
    so the visits outside a longer run are approximate."""
    C, top = 6, 0
    for n in range(weight.size):
        if weight[n]:
            top = n
    res = np.zeros((L_MAX + 1, 4))
    P = np.zeros((C + 1, C + 1, C + 1, 3, 3))
    P[0, 0, 0, 0, 0] = 1.0
    for n in range(top + 1):
        if n:
            Q = np.zeros_like(P)
            for p in range(C + 1):
                for c in range(C + 1):
                    for m in range(C + 1):
                        for o in range(3):
                            for r in range(3):
                                w = P[p, c, m, o, r]
                                if w < 1e-18:
                                    continue
                                Q[c, 0, m, o, r] += w * (1 - q)
                                size = min(c + 1 + (p if gap else 0), C + 1)
                                r2 = min(r + 1, 2) if p == 0 and c == 0 else r
                                if size > m:
                                    Q[p, min(c + 1, C), min(m + 1, C), o, r2] += w * q
                                else:
                                    Q[p, min(c + 1, C), m, min(o + 1, 2), r2] += w * q
            P = Q
        if weight[n]:
            for m in range(C + 1):
                for o in range(3):
                    for r in range(3):
                        w = weight[n] * P[:, :, m, o, r].sum()
                        i = min(m, L_MAX)
                        res[i, 0] += w
                        if o < 2:
                            res[i, 1] += w
                        if r < 2:
                            res[i, 2] += w
                            if o < 2:
                                res[i, 3] += w
    return res


# ------------------------------------------------------------------ one file
def score_bin(x):
    b = np.full(x.size, 2 * SCORE_HALF + 1)
    ok = np.isfinite(x)
    b[ok] = np.clip(np.floor(np.arcsinh(x[ok].astype(float)) * SCORE_BIN) + SCORE_HALF,
                    0, 2 * SCORE_HALF)
    return b


def file_counts(h, v, scores, table, cfg, seed):
    """Count arrays (``shapes``) of one V shard. ``h``, ``v``: header and visits; ``scores``:
    source_id and the columns SCORES of the same sources (those with scores)."""
    from . import detect, vproduct as VP
    H = {k: np.zeros(s, np.float64 if k == "ref_expected" else np.int64)
         for k, s in shapes(cfg).items()}
    off, t, g, eg = detect.decode_v_float({**h, **v})[:4]
    ntr = v["n_g"] & 15
    med, n, dm, z = visit_widths(off, g, eg, ntr, table, np.array(RANGE_EDGES), cfg["min_visits"])
    src_of = np.repeat(np.arange(n.size), np.diff(off))
    if np.any((np.diff(t) < 0) & (np.diff(src_of) == 0)):
        raise ValueError("visits not in time order")
    usable = np.isfinite(g)
    floors = cfg["depth_floors_mag"]

    # groups of the sources in range
    ok = (n >= cfg["min_visits"]) & (med >= cfg["g_min"]) & (med < cfg["g_max"])
    src = np.flatnonzero(ok)
    _, dens, beta, _, _ = VP.split_gid(h["gid"])
    gbin = np.floor((med[src] - cfg["g_min"]) / cfg["g_step"]).astype(np.int64)
    ncls = np.searchsorted(cfg["visit_class_edges"], n[src], side="right") - 1
    dims = shape_of_groups(cfg)
    group = np.full(n.size, -1)
    group[src] = np.ravel_multi_index((np.minimum(gbin, dims[0] - 1), dens[src], beta[src], ncls), dims)
    gs, ns = group[src], np.minimum(n[src], N_MAX)
    np.add.at(H["n_hist"], (gs, ns), 1)

    # a, b: deviating visits and runs
    first = []
    for side, sign in enumerate((1, -1)):
        for f, floor in enumerate(floors):
            hit = (sign * dm >= floor) & (sign * z >= cfg["n_widths"])
            if f == 0:
                first.append(hit)
            r, span = runs(off, t, usable, hit, src)
            recurrent = r[:, 1] >= 2
            np.add.at(H["n_hist_recurrent"], (gs[recurrent], side, f, ns[recurrent]), 1)
            if f == 0:
                longest = np.zeros(n.size, np.int64)
                longest[src] = np.minimum(r[:, 2], L_MAX)
                _scores(H["scores"], h, scores, side, src, med, longest)
            for e, keep in enumerate((np.ones(src.size, bool), ~recurrent)):
                G, R = gs[keep], r[keep]
                np.add.at(H["deviating"], (G, side, f, e), R[:, 0])
                np.add.at(H["k"], (G, side, f, e, np.minimum(R[:, 0], K_MAX)), 1)
                for m in range(2):
                    size, sp = R[:, 2 + m], span[keep, m]
                    L = np.minimum(size, L_MAX)
                    S = (sp >= 50).astype(np.int64) + (sp > 100)
                    np.add.at(H["longest"], (G, side, f, e, m, L), 1)
                    long = L >= 2
                    np.add.at(H["span"], (G[long], side, f, e, m, L[long], S[long]), 1)
                    long &= R[:, 0] - size <= 1
                    np.add.at(H["span_one_outside"], (G[long], side, f, e, m, L[long], S[long]), 1)
    _references(H, h, t, usable, med, z, np.stack(first), src_of, group, cfg, seed)
    return H, {"dev_sources": int(n.size), "sources_counted": int(src.size),
               "visits_counted": int(n[src].sum()),
               "sources_too_few_visits": int((n < cfg["min_visits"]).sum()),
               "sources_with_scores": int(np.isin(h["source_id"][src], scores["source_id"]).sum())}


def _scores(H, h, scores, side, src, med, longest):
    """d: histograms of the stored D1/D3 scores by longest strict run at the lowest floor."""
    order = np.argsort(scores["source_id"])
    ids = scores["source_id"][order]
    pos = np.searchsorted(ids, h["source_id"][src])
    found = pos < ids.size
    found[found] = ids[pos[found]] == h["source_id"][src][found]
    s, row = src[found], order[pos[found]]
    g = np.searchsorted(RANGE_EDGES, med[s], side="right") - 1
    for i, name in enumerate(SCORES):
        if SCORE_SIDE[i] == side:
            np.add.at(H, (g, i, longest[s], score_bin(scores[name][row])), 1)


def _references(H, h, t, usable, med, z, hit, src_of, group, cfg, seed):
    """c: reference stars of random and of deviating visits, cell by cell."""
    from . import hpx
    sid = h["source_id"].astype(np.int64)
    use = np.flatnonzero(usable & np.isfinite(med[src_of]))
    if use.size == 0:
        return
    cell = sid[src_of[use]] >> 43
    use = use[np.lexsort((t[use], cell))]
    s = src_of[use]
    cell = sid[s] >> 43
    start = np.flatnonzero(np.r_[True, np.diff(cell) != 0])
    coff = np.r_[start, use.size]
    c_of = np.repeat(np.arange(start.size), np.diff(coff))
    pix = sid[s] >> 35                          # level 12; neighbours within one level-8 cell
    x, y = hpx._compress_bits(pix & 255), hpx._compress_bits((pix & 255) >> 1)
    hit, grp, zs = hit[:, use], group[s], np.isfinite(z[use])
    pick = zs & (grp >= 0) & (np.random.default_rng(seed).random(use.size) < cfg["random_visit_share"])
    n_cell = start.size
    base = None
    for kind, sel in enumerate((pick, hit[0] & (grp >= 0), hit[1] & (grp >= 0))):
        target = np.flatnonzero(sel)
        r = references(coff, s, t[use], x, y, med[s], zs, hit, np.searchsorted(target, coff),
                       target, cfg["reference_window_d"], cfg["reference_dmag"])
        G, c = grp[target], c_of[target]
        if kind == 0:                           # deviating share of the cell's random visits
            tot = np.bincount(c, r[:, 1], n_cell)
            base = np.stack([np.bincount(c, r[:, 2 + i], n_cell) for i in range(2)], 1).astype(float)
            base = np.divide(base, tot[:, None], out=np.full_like(base, np.nan),
                             where=tot[:, None] > 0)
        for name, col in (("ref_all", 0), ("ref_tested", 1)):
            np.add.at(H[name], (G, kind, np.searchsorted(REF_EDGES, r[:, col], side="right")), 1)
        matched = np.isfinite(base[c, 0])
        np.add.at(H["ref_unmatched"], (G[~matched], kind), 1)
        many = r[:, 1] >= cfg["min_references"]
        # sums only over cells with a random share, so that both shares cover the same visits
        np.add.at(H["ref_visits"], (G[matched], kind), r[matched, 1])
        for i in range(2):
            np.add.at(H["ref_deviating"], (G[matched], kind, i), r[matched, 2 + i])
            np.add.at(H["ref_expected"], (G[matched], kind, i), r[matched, 1] * base[c[matched], i])
            share = np.searchsorted(SHARE_EDGES, r[many, 2 + i] / r[many, 1], side="right")
            np.add.at(H["ref_share"], (G[many], kind, i, share), 1)


# ------------------------------------------------------------------ files and summary
def pack(H):
    """Non-zero entries as flat index and value lists."""
    out = {}
    for k, a in H.items():
        i = np.flatnonzero(a)
        x = a.reshape(-1)[i]
        out[k] = {"shape": list(a.shape), "index": i.tolist(),
                  "value": np.round(x, 4).tolist() if a.dtype.kind == "f" else x.tolist()}
    return out


def add_packed(H, doc):
    if set(doc) != set(H):
        raise ValueError("counts of another format")
    for k, a in H.items():
        if doc[k]["shape"] != list(a.shape):
            raise ValueError("counts of another shape")
        a.reshape(-1)[np.asarray(doc[k]["index"], np.int64)] += np.asarray(doc[k]["value"], a.dtype)


def expectations(H):
    """(groups, side, floor, set, mode, longest run 0..4+, {all, at most one outside}):
    expected sources for independent outliers with each group's own measured share."""
    out = np.zeros(H["longest"].shape + (2,))
    n = np.arange(N_MAX + 1)
    for g in np.flatnonzero(H["n_hist"].any(1)):
        for side, f in np.ndindex(H["deviating"].shape[1:3]):
            for e in range(2):
                w = H["n_hist"][g] - (H["n_hist_recurrent"][g, side, f] if e else 0)
                visits = (w * n).sum()
                q = H["deviating"][g, side, f, e] / visits if visits else 0.0
                for m in range(2):
                    r = expected_runs(w.astype(np.float64), min(q, 1.0), m == 1)
                    out[g, side, f, e, m] = r[:, 2 * e:2 * e + 2]
    return out


def _ratio(a, b):
    return float(a) / float(b) if b else None


def report(H, E, floors, min_references):
    """Readable counts of one set of groups; H and E are summed over these groups."""
    n = np.arange(N_MAX + 1)
    out = {"sources": int(H["n_hist"].sum()), "visits": int((H["n_hist"] * n).sum())}
    for side, sname in enumerate(SIDES):
        out[sname] = {}
        for f, floor in enumerate(floors):
            out[sname][str(floor)] = d = {}
            for e, ename in enumerate(SETS):
                i = (side, f, e)
                w = H["n_hist"] - (H["n_hist_recurrent"][side, f] if e else 0)
                d[ename] = {"sources": int(w.sum()), "visits": int((w * n).sum()),
                            "deviating_visits": int(H["deviating"][i]),
                            "share": _ratio(H["deviating"][i], (w * n).sum()),
                            "sources_with_k": H["k"][i].tolist(),
                            **{mode: {"longest": H["longest"][i][m].tolist(),
                                      "expected": E[i][m, :, 0].tolist(),
                                      "by_span_2_3_4": H["span"][i][m, 2:].tolist(),
                                      "one_outside_by_span_2_3_4": H["span_one_outside"][i][m, 2:].tolist(),
                                      "one_outside_expected_2_3_4": E[i][m, 2:, 1].tolist()}
                               for m, mode in enumerate(MODES)}}
    few = REF_EDGES.index(min_references) + 1
    out["references"] = {name: {
        "visits": int(H["ref_all"][c].sum()), "stars": H["ref_all"][c].tolist(),
        "stars_with_model": H["ref_tested"][c].tolist(),
        "share_too_few": _ratio(H["ref_all"][c][:few].sum(), H["ref_all"][c].sum()),
        "share_too_few_with_model": _ratio(H["ref_tested"][c][:few].sum(), H["ref_tested"][c].sum()),
        "visits_without_cell_share": int(H["ref_unmatched"][c]),
        **{f"{s}_{what}": _ratio(H[key][c, i], H["ref_visits"][c])
           for i, s in enumerate(SIDES)
           for what, key in (("share", "ref_deviating"), ("share_random_same_cells", "ref_expected"))},
        **{f"{s}_share_histogram": H["ref_share"][c, i].tolist() for i, s in enumerate(SIDES)}}
        for c, name in enumerate(VISITS)}
    return out


def quantiles(h):
    """Quantiles of a score histogram, linear within a bin of asinh(score)."""
    n, none = int(h[:-1].sum()), int(h[-1])
    if n == 0:
        return {"sources": 0, "without_score": none}
    c = np.r_[0, np.cumsum(h[:-1])]
    q = []
    for p in QUANTILES:
        i = int(np.searchsorted(c, p * n, side="right")) - 1
        i = min(i, h.size - 2)
        x = i + (p * n - c[i]) / h[i] if h[i] else i
        q.append(round(math.sinh((x - SCORE_HALF) / SCORE_BIN), 3))
    return {"sources": n, "without_score": none, "quantiles": q}


def summarise(H, cfg):
    dims = shape_of_groups(cfg)
    E = expectations(H)
    idx = np.unravel_index(np.arange(int(np.prod(dims))), dims)
    lo = [round(cfg["g_min"] + i * cfg["g_step"], 2) for i in range(dims[0])]
    names = [[f"G{a}-{round(a + cfg['g_step'], 2)}" for a in lo], ["D1", "D2", "D3"],
             [f"B{i + 1}" for i in range(5)], [f"n>={e}" for e in cfg["visit_class_edges"]]]
    grouped = {k: a for k, a in H.items() if k != "scores"}
    groups = {}
    for cut in ((), (0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3)):
        for key in np.ndindex(*(dims[i] for i in cut)):
            sel = np.ones(idx[0].size, bool)
            for i, k in zip(cut, key):
                sel &= idx[i] == k
            if H["n_hist"][sel].any():
                label = " ".join(names[i][k] for i, k in zip(cut, key)) or "all"
                groups[label] = report({k: a[sel].sum(0) for k, a in grouped.items()},
                                       E[sel].sum(0), cfg["depth_floors_mag"], cfg["min_references"])
    scores = {}
    for g, label in enumerate(("all",) + RANGE_LABELS[:4]):
        h = H["scores"].sum(0) if g == 0 else H["scores"][g - 1]
        scores[label] = {name: {"run_3_or_more": quantiles(h[i, 3:].sum(0)),
                                "all_others": quantiles(h[i, :3].sum(0))}
                         for i, name in enumerate(SCORES)}
    return {"spans_d": SPANS, "reference_edges": REF_EDGES, "share_edges": SHARE_EDGES,
            "quantiles": QUANTILES, "groups": groups, "scores": scores}
