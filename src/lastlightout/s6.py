"""Step 6: completeness of the search, from dims planted in random population stars.

Planting, noise at the lower brightness, outlier rule and run statistic are those of ``t016``; the dim is planted
before median, predicted errors, level and scatter are computed. The selection is ``selected``.

Shapes: box, fast fall, and a Gaussian in flux in two readings of its duration: ``gaussian``, full width at half depth
(``start`` = first half-depth time); ``gaussian_total``, twice that width, so that less than a sixteenth of the peak lies
outside. That rest is planted too. Start, end and touching refer to the duration as named.

Conventions, for the start s of a dim of duration d and the data window (a, b)::

    all_starts      a - d   <= s <= b
    centre_inside   a - d/2 <= s <= b - d/2
    fully_inside    a       <= s <= b - d

Sets of cells: ``headline``, depth and duration log-uniform in the headline range, with own draws for each convention;
``wide``, the same over the whole range tested, counted in bins of true depth and duration; ``fixed``, one set of
uniform starts of which each convention takes its part; ``flux``, depth as a share of the flux, fully inside only.
Where durations are drawn, a dim counts over all starts with weight (window + duration), as in ``t016``.

Every planted dim ends in one of ``KINDS``, tested in this order: the star has a run at the level without a dim;
no run at the level; the run does not touch the dim; the new median G is out of range; more faint visits outside the
run than allowed; recovered. The first four and the last two together repeat the recovery of T016.

``parallax``: recovered dims in stars whose parallax over its error would fall below the limit of the population, if
the weight of every visit in the astrometry changed as that of its G flux. An estimate, no part of the recovery.
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import t016 as W

SHAPES = {**{s: i for i, s in enumerate(W.SHAPES)}, "gaussian": W.GAUSSIAN, "gaussian_total": W.GAUSSIAN}
CONVENTIONS = ("all_starts", "centre_inside", "fully_inside")
KINDS = ("own_run", "no_run", "run_beside_dim", "median_outside", "faint_outside", "recovered")
OWN, NONE, BESIDE, MEDIAN, FAINT, FOUND = range(len(KINDS))


def selected(run, c):
    """Selection of the search: level reached, few faint visits outside the run. The neighbour cut is on the stars."""
    return (run["L"] >= c["level"]) & (run["n_faint_out"] <= c["max_faint_out"])


# ------------------------------------------------------------------ cells
def flux_mag(share):
    return -2.5 * np.log10(1 - np.asarray(share, float))


def cells(cfg):
    """Cells in the order of the count arrays."""
    out, w = [], cfg["wide"]
    for shape in cfg["shapes"]:
        out.append({"set": "headline", "shape": shape})
        out += [{"set": "fixed", "shape": shape, "depth_mag": m, "duration_d": d}
                for m in cfg["depths_mag"] for d in cfg["durations_d"]]
        if shape in w["shapes"]:
            out += [{"set": "wide", "shape": shape, "depth_mag": a, "depth_to_mag": b, "duration_d": c, "duration_to_d": d}
                    for a, b in zip(w["depth_edges_mag"], w["depth_edges_mag"][1:])
                    for c, d in zip(w["duration_edges_d"], w["duration_edges_d"][1:])]
        if shape in cfg["flux"]["shapes"]:
            out += [{"set": "flux", "shape": shape, "depth_flux": f, "depth_mag": float(flux_mag(f)), "duration_d": d}
                    for f in cfg["flux"]["depths"] for d in cfg["flux"]["durations_d"]]
    return out


def start_range(convention, d, window):
    a, b = window
    return {"all_starts": (a - d, b + 0 * d), "centre_inside": (a - d / 2, b - d / 2), "fully_inside": (a + 0 * d, b - d)}[convention]


def uniform(seed, label, sid, shape):
    """(hosts, *shape) uniform numbers; those of a star depend on nothing but the star, the seed and the label."""
    out = np.empty((len(sid), *shape))
    for i, s in enumerate(np.asarray(sid).tolist()):
        key = hashlib.sha256(f"{seed}:{label}:{s}".encode()).digest()
        out[i] = np.random.default_rng(int.from_bytes(key[:16], "big")).random(shape)
    return out


def log_uniform_dims(seed, label, sid, n, depth, duration, window, convention):
    """(depth, duration, start), each (hosts, n); one start in each of n equal parts of its range."""
    u = uniform(seed, f"{label}:{convention}", sid, (3, n))
    m, d = (lo * (hi / lo) ** u[:, j] for j, (lo, hi) in enumerate((depth, duration)))
    lo, hi = start_range(convention, d, window)
    return m, d, lo + (np.arange(n) + u[:, 2]) / n * (hi - lo)


def dims(sid, cfg):
    """Blocks of dims: (shape, index of the cell per dim, host, depth, duration, start, weight, use (convention, dim))."""
    win, nh, meta, w, fl = cfg["data_window_d"], len(sid), cells(cfg), cfg["wide"], cfg["flux"]
    at = {}
    for i, c in enumerate(meta):
        at.setdefault((c["set"], c["shape"]), i)
    rb, full = cfg["right_bin"], CONVENTIONS.index("fully_inside")
    first = W.headline_draws(cfg["seed"], sid, cfg)                     # all starts, fully inside: those of T016
    head = [first[0], log_uniform_dims(cfg["seed"], "headline", sid, cfg["headline_dims"], rb["depth_mag"], rb["duration_d"],
                                       win, "centre_inside"), first[1]]
    edges = w["depth_edges_mag"], w["duration_edges_d"]
    wide = [log_uniform_dims(cfg["seed"], "wide", sid, w["dims"], *((e[0], e[-1]) for e in edges), win, c)
            for c in CONVENTIONS] if w["dims"] else []
    fixed = W.starts(cfg["seed"], sid, cfg["durations_d"], cfg["starts"], win)
    inside = uniform(cfg["seed"], "flux", sid, (len(fl["durations_d"]), fl["starts"]))

    def own(shape, x, m, d, s, c):
        m, d, s = (np.asarray(a).reshape(-1) for a in (m, d, s))
        weight = (win[1] - win[0] + d) / W.YEAR if x == 0 else np.ones(d.size)
        return (shape, np.broadcast_to(c, d.shape), np.repeat(np.arange(nh), d.size // nh), m, d, s, weight,
                np.arange(len(CONVENTIONS))[:, None] == np.full(d.size, x))
    for shape in cfg["shapes"]:
        for x, a in enumerate(head):
            yield own(shape, x, *a, at["headline", shape])
        if shape in w["shapes"]:
            for x, (m, d, s) in enumerate(wide):
                i, j = (np.clip(np.searchsorted(e, v.ravel(), side="right") - 1, 0, len(e) - 2) for e, v in zip(edges, (m, d)))
                yield own(shape, x, m, d, s, at["wide", shape] + i * (len(edges[1]) - 1) + j)
        n = cfg["starts"]
        for k, (m, (j, d)) in enumerate((m, q) for m in cfg["depths_mag"] for q in enumerate(cfg["durations_d"])):
            s = fixed[:, j].ravel()
            use = np.stack([(s >= lo) & (s <= hi) for lo, hi in (start_range(c, d, win) for c in CONVENTIONS)])
            one = np.ones(s.size)
            yield (shape, np.full(s.size, at["fixed", shape] + k), np.repeat(np.arange(nh), n), m * one, d * one, s, one, use)
        if shape in fl["shapes"]:
            for k, (f, (j, d)) in enumerate((f, q) for f in fl["depths"] for q in enumerate(fl["durations_d"])):
                lo, hi = start_range("fully_inside", d, win)
                s = lo + (np.arange(fl["starts"]) + inside[:, j]) / fl["starts"] * (hi - lo)
                yield own(shape, full, np.full(s.shape, float(flux_mag(f))), np.full(s.shape, d), s, at["flux", shape] + k)


# ------------------------------------------------------------------ planting
def planted(shape, start, duration):
    """(start, duration) as ``t016.plant`` takes them."""
    return (start + duration / 4, duration / 2) if shape == "gaussian_total" else (start, duration)


def outcome(run, own, start, duration, search, g_range):
    """Index in ``KINDS`` of every dim."""
    reach = run["L"] >= search["level"]
    touch = (run["t_first"] <= start + duration) & (run["t_last"] >= start)
    seen = (run["median"] >= g_range[0]) & (run["median"] < g_range[1])
    return np.select([own, ~reach, ~touch, ~seen, ~selected(run, search)], [OWN, NONE, BESIDE, MEDIAN, FAINT], FOUND)


def precision(off, eg):
    """Sum of the weights 1 / error^2 of the visits of every series."""
    return np.add.reduceat(1 / eg**2, off[:-1])


def inject(off, vis, med, sid, own, snr, curve, table, cfg, search, tcfg, rule, min_snr):
    """Per host: ``dims`` (host, cell, convention) numbers, ``trials`` sums of weights, ``hits`` (.., KINDS), ``parallax``."""
    t, g, eg, ntr = (vis[k] for k in ("t", "g", "eg", "ntr"))
    win = cfg["data_window_d"]
    if t.min() < win[0] - 2 or t.max() > win[1] + 2:
        raise ValueError("visits outside the data window")
    shape = (off.size - 1, len(cells(cfg)), len(CONVENTIONS))
    C = {"dims": np.zeros(shape, np.int64), "trials": np.zeros(shape), "hits": np.zeros((*shape, len(KINDS))), "parallax": np.zeros(shape)}
    before = precision(off, eg)
    for name, cell, host, m, d, s, w, use in dims(sid, cfg):
        for a in range(0, host.size, W.BATCH):
            q = slice(a, a + W.BATCH)
            h, c = host[q], cell[q]
            new = W.plant(off, t, g, eg, ntr, med, table, W.EDGES, h, *planted(name, s[q], d[q]), m[q], SHAPES[name], *curve, cfg["outlier_widths"])
            run = W.described(*new, table, tcfg, rule, search["k_min"])[0]
            k = outcome(run, own[h], s[q], d[q], search, (tcfg["g_min"], tcfg["g_max"]))
            low = (k == FOUND) & (snr[h] * np.sqrt(precision(new[0], new[3]) / before[h]) <= min_snr)
            for x, u in enumerate(use[:, q]):
                i = (h[u], c[u], x)
                np.add.at(C["dims"], i, 1)
                np.add.at(C["trials"], i, w[q][u])
                np.add.at(C["hits"], (*i, k[u]), w[q][u])
                np.add.at(C["parallax"], i, w[q][u] * low[u])
    return C


# ------------------------------------------------------------------ results
def resample(files, n, seed):
    """(n, hosts) times each host is drawn: files drawn again, then in every drawn file its hosts."""
    _, inv, size = np.unique(files, return_inverse=True, return_counts=True)
    order, first = np.argsort(inv, kind="stable"), np.r_[0, np.cumsum(size)[:-1]]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:bootstrap".encode()).digest()[:16], "big"))
    out = np.zeros((n, inv.size), np.float32)
    for b in range(n):
        f = np.repeat(np.arange(size.size), rng.multinomial(size.size, np.full(size.size, 1 / size.size)) * size)
        out[b, order] = np.bincount(first[f] + (rng.random(f.size) * size[f]).astype(np.int64), minlength=inv.size)
    return out


def groups(g, visits, density, cfg15):
    """{label: mask}: all, by G, by visits and by density class."""
    return {**W.host_groups(g, visits, cfg15), **{f"density {k}": density == k for k in np.unique(density).tolist()}}


def least(value, meta, rb, shape):
    """Index of the cell of single depth and duration in the headline range, edges included, with the smallest value."""
    e = 1e-9
    c = [i for i, a in enumerate(meta) if a["shape"] == shape and a["set"] in ("fixed", "flux") and np.isfinite(value[i])
         and rb["depth_mag"][0] - e <= a["depth_mag"] <= rb["depth_mag"][1] + e
         and rb["duration_d"][0] <= a["duration_d"] <= rb["duration_d"][1]]
    return min(c, key=lambda i: value[i]) if c else None


def table(C, sets, parts, weights, cfg):
    """(rows, replicates): one row per host set, group, cell and convention with dims; replicates {(set, cell, convention): values}
    of the average over the headline range and of the least favourable cell, all hosts."""
    meta, rows, keep = cells(cfg), [], {}
    for (name, m), (label, q) in ((a, b) for a in sets.items() for b in parts.items()):
        h = m & q
        if h.sum() < cfg["min_hosts"]:
            rows.append({"hosts_set": name, "group": label, "hosts": int(h.sum())})
            continue
        trials, hits = C["trials"][h], C["hits"][h]
        val, lo, hi, draws = W.ratio(hits[..., FOUND], trials, weights[:, h], cfg["confidence"])
        with np.errstate(invalid="ignore"):
            share, low = hits.sum(0) / trials.sum(0)[..., None], C["parallax"][h].sum(0) / trials.sum(0)
        n = C["dims"][h].sum(0)
        worst = {(x, s): least(val[:, x], meta, cfg["right_bin"], s) for x in range(len(CONVENTIONS)) for s in cfg["shapes"]}
        for c, x in np.ndindex(n.shape):
            cell, s = meta[c], meta[c]["shape"]
            if n[c, x] == 0 or label != "all" and cell["set"] not in ("headline", "fixed"):
                continue
            is_least = worst[x, s] == c
            rows.append({"hosts_set": name, "group": label, "hosts": int(h.sum()), "set": cell["set"], "shape": s,
                         **{k: cell.get(k) for k in ("depth_mag", "depth_to_mag", "depth_flux", "duration_d", "duration_to_d")},
                         "convention": CONVENTIONS[x], "dims": int(n[c, x]), "recovered": val[c, x], "low": lo[c, x], "high": hi[c, x],
                         **{f"lost_{k}": share[c, x, i] for i, k in enumerate(KINDS[:-1])}, "parallax_below_limit": low[c, x],
                         "least_favourable": is_least})
            if label == "all" and cell["set"] == "headline":
                keep[name, s, CONVENTIONS[x], "headline"] = draws[:, c, x]
            if label == "all" and is_least:
                keep[name, s, CONVENTIONS[x], "least_favourable"] = draws[:, c, x]
    return rows, keep


def hide_own(rows):
    """The same rows with the share of stars that have a run of their own joined to the dims without a run."""
    out = []
    for r in rows:
        r = dict(r)
        if "lost_own_run" in r:
            r["lost_no_run_or_own_run"] = r.pop("lost_own_run") + r.pop("lost_no_run")
        out.append(r)
    return out


# ------------------------------------------------------------------ error of one transit
def transit_errors(S):
    """(median G, median error of one transit) of the sources of a ``t013.Shard`` in its range of G."""
    src = np.flatnonzero(S.inrange)
    e = [np.median(S.eg[v] * np.sqrt(S.ntr["g"][v])) for v in map(S.visits, src)]
    return S.med[src], np.array(e, float)


def curve_check(curve, g, off, vis, least_hosts):
    """[{G, hosts, ratio}]: median error of one transit of the hosts over that of the curve, per 0.5 mag."""
    e = np.array([np.median(vis["eg"][a:b] * np.sqrt(vis["ntr"][a:b])) for a, b in zip(off, off[1:])])
    r = e / 10 ** np.array([W._log_error(*curve, x) for x in g])
    k = np.floor(2 * g).astype(int)
    return [{"g_from": i / 2, "hosts": int((k == i).sum()), "ratio": float(np.median(r[k == i]))}
            for i in np.unique(k).tolist() if (k == i).sum() >= least_hosts]
