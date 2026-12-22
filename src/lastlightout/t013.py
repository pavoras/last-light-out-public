"""T013: what the sources with runs of faint visits look like (labels, no selection).

Deviations, widths and runs are those of ``t012``. Every source with a run gets one row per
definition it meets, and every label that applies; nothing is dropped. Controls without a
run get the same measurements at as many consecutive visits near the partner's run, so that
the rate of each label among ordinary sources is known.

Not in the visit files, hence not tested: scan angle, field of view of a transit, and
positions finer than the level-12 pixel (about 51 arcsec) in the source identifier. Stand-ins:
number of transits per visit (one transit = one field of view), transits set aside by the
flag mask, and other sources with light curves in the same or adjacent level-12 pixels.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from numba import njit

from . import t012 as T

NAN = float("nan")
KINDS = ("run", "control")
COLOUR = ("same", "opposite", "absent", "unclear", "unknown")
LABELS = ("visits_lt16", "visits_lt32", "shared_some", "shared_lost", "shared_untestable",
          "bp_contradicts", "rp_contradicts", "colour_unknown", "single_transit",
          "flagged_transits", "neighbour_deviates", "bright_neighbour", "recurrent",
          "deviates_elsewhere", "at_edge")
# labels that speak against a run or leave it untested, whatever the number of visits
DOUBT = ("shared_lost", "shared_untestable", "bp_contradicts", "rp_contradicts",
         "single_transit", "flagged_transits", "neighbour_deviates")
_F, _I, _S, _B = "float64", "int64", "string", "bool"
COLUMNS = {
    "definition": _S, "kind": _S, "source_id": _I, "partner": _I, "g": _F, "bp_rp": _F,
    "density": _I, "beta": _I, "visits": _I,
    # run
    "run_visits": _I, "normal_inside": _I, "t_start": _F, "t_end": _F, "span_d": _F,
    "max_gap_inside_d": _F, "gap_before_d": _F, "gap_after_d": _F, "visits_before": _I,
    "visits_after": _I, "depth": _F, "depth_max": _F, "depth_min": _F, "depth_first": _F,
    "depth_last": _F, "depth_sd": _F, "deepest_at": _F, "widths_median": _F, "widths_min": _F,
    # outside the run
    "depth_outside": _F, "others_sd": _F, "others_p01": _F, "others_p99": _F,
    "level_before": _F, "level_after": _F, "faint_elsewhere": _I, "bright_elsewhere": _I,
    "separate_runs": _I, "median_interval_d": _F,
    # shared epochs
    "refs_min": _I, "refs_median": _F, "ref_faint_max": _F, "ref_faint_median": _F,
    "ref_usual": _F, "ref_bright_max": _F, "ref_shift_max": _F, "ref_shift_median": _F,
    "shared_visits": _I, "shared_share": _F, "untestable_visits": _I, "left_visits": _I,
    "left_span_d": _F, "survives": _B, "common_same_cell": _I, "common_other_cells": _I,
    # BP and RP
    "bp_state": _S, "bp_depth": _F, "bp_error": _F, "bp_ratio": _F, "bp_visits": _I,
    "bp_depth_any": _F, "rp_state": _S, "rp_depth": _F, "rp_error": _F, "rp_ratio": _F,
    "rp_visits": _I, "rp_depth_any": _F,
    # transits and neighbours
    "single_transit_share": _F, "flagged_share": _F, "flagged_share_others": _F,
    "same_pixel": _I, "within_one_pixel": _I, "neighbour_dg_min": _F,
    "neighbour_deviating_visits": _I,
    **{k: _B for k in LABELS}}
LC_COLUMNS = ("source_id", "t", "g", "eg", "bp", "ebp", "rp", "erp", "n_g", "n_bp", "n_rp")


# ------------------------------------------------------------------ runs
def longest_run(hit, t):
    """(first, last, faint visits, separate runs) of the longest run in the usable visits of
    one source, one normal visit allowed; same rules as the ``gap`` mode of ``t012.runs``."""
    i = np.flatnonzero(hit)
    if i.size == 0:
        return -1, -1, 0, 0
    step = np.diff(i)
    a = np.r_[0, np.flatnonzero(step > 1) + 1]          # runs without a normal visit
    b = np.r_[a[1:], i.size] - 1
    best = (0, -1.0, 0, 0)
    for k in range(a.size):
        lo = a[k - 1] if k and i[a[k]] - i[b[k - 1]] == 2 else a[k]
        size, span = int(b[k] - lo + 1), float(t[i[b[k]]] - t[i[lo]])
        if (size, span) > best[:2]:
            best = (size, span, int(i[lo]), int(i[b[k]]))
    return best[2], best[3], best[0], 1 + int((step > 2).sum())


def meets(d, size, span, separate, k):
    return bool(size >= d["min_run"] and (span > d["min_span_d"] or d["min_span_d"] == 0)
                and (d["recurrent"] or separate == 1)
                and (d["max_elsewhere"] is None or k - size <= d["max_elsewhere"]))


def binom_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if p <= 0 or p >= 1:
        return float(p >= 1)
    c = math.lgamma(n + 1)
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(c - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                                 + j * lp + (n - j) * lq) for j in range(k, n + 1)))


# ------------------------------------------------------------------ reference stars
@njit(cache=True)
def reference_visits(off, t, dm, faint, bright, med, x, y, s, lo, hi, tv, t0, t1, window,
                     dmag, quiet):
    """Quiet reference stars of source ``s`` among the sources lo..hi-1 at time ``tv``: their
    shift, faint and bright flag at the nearest visit within ``window``; and, over their
    visits outside t0..t1 and the window, number of visits and of faint ones."""
    shift = np.empty(hi - lo)
    nf = nb = out_n = out_k = m = 0
    for r in range(lo, hi):
        if r == s or not abs(med[r] - med[s]) < dmag:
            continue
        if abs(x[r] - x[s]) <= 1 and abs(y[r] - y[s]) <= 1:
            continue
        near, gap = -1, window
        n = k = dev = 0
        for j in range(off[r], off[r + 1]):
            if not np.isfinite(dm[j]):
                continue
            d = abs(t[j] - tv)
            if d <= gap and (near < 0 or d < gap):
                near, gap = j, d
            if d > window and (t[j] < t0 or t[j] > t1):
                n += 1
                k += faint[j]
                dev += faint[j] or bright[j]
        if near < 0 or dev > max(1.0, quiet * n):
            continue
        shift[m] = dm[near]
        m += 1
        nf += faint[near]
        nb += bright[near]
        out_n += n
        out_k += k
    return shift[:m], nf, nb, out_n, out_k


def judge(ref, depth, c):
    """(testable, shared, references, faint share, usual share, bright share, median shift)"""
    shift, nf, nb, out_n, out_k = ref
    m = shift.size
    if m == 0:
        return False, False, 0, NAN, NAN, NAN, NAN
    usual = out_k / out_n if out_n else NAN
    move = float(np.median(shift))
    if m < c["min_references"]:
        return False, False, m, nf / m, usual, nb / m, move
    p = max(out_k, 1) / (out_n + 1)
    many = (nf / m >= c["min_share"] and nf / m >= c["usual_factor"] * (usual if out_n else 0)
            and binom_tail(nf, m, p) < c["p_max"])
    return True, bool(many or move >= c["shift_share"] * depth), m, nf / m, usual, nb / m, move


# ------------------------------------------------------------------ BP and RP
def band(m, e, ntr, inside, outside, depth, c):
    """(state, depth, error, visits in the run, depth from visits of any length) of one band."""
    ok = np.isfinite(m)
    a, b = m[inside & ok], m[outside & ok]
    free = float(np.median(a) - np.median(b)) if a.size and b.size else NAN
    good = ok & (ntr >= c["min_transits"])
    a, i = m[inside & good], outside & good
    if a.size < c["min_run_visits"] or i.sum() < c["min_other_visits"]:
        return "unknown", NAN, NAN, int(a.size), free
    b = m[i]
    base = np.median(b)
    d = float(np.median(a) - base)
    width = max(1.4826 * float(np.median(np.abs(b - base))), float(np.median(e[good])))
    err = 1.2533 * width * math.sqrt(1 / a.size + 1 / b.size)
    lim = c["n_errors"] * err
    state = ("same" if d >= lim and d >= c["same_share"] * depth else "opposite" if d <= -lim
             else "absent" if d + lim < c["absent_share"] * depth else "unclear")
    return state, d, err, int(a.size), free


# ------------------------------------------------------------------ one file
class Shard:
    """Decoded visits of one V file, with deviations, pixels and cell limits."""

    def __init__(self, h, v, table, cfg):
        from . import detect, hpx, vproduct as VP
        self.sid = sid = h["source_id"].astype(np.int64)
        if np.any(np.diff(sid) <= 0):
            raise ValueError("sources not in order")
        self.off, self.t, self.g, self.eg, self.bp, self.ebp, self.rp, self.erp = \
            detect.decode_v_float({**h, **v})
        off, src_of = self.off, np.repeat(np.arange(sid.size), np.diff(self.off))
        if np.any((np.diff(self.t) < 0) & (np.diff(src_of) == 0)):
            raise ValueError("visits not in time order")
        self.ntr = {"g": v["n_g"] & 15, "bp": v["n_xp"] & 15, "rp": v["n_xp"] >> 4}
        self.flagged = v["n_g"] >> 4
        self.med, self.n, self.dm, self.z = T.visit_widths(
            off, self.g, self.eg, self.ntr["g"], table, np.array(T.RANGE_EDGES), cfg["min_visits"])
        self.usable = np.isfinite(self.g)
        self.inrange = (self.n >= cfg["min_visits"]) & (self.med >= cfg["g_min"]) & (self.med < cfg["g_max"])
        w, f = cfg["n_widths"], cfg["shared"]["reference_floor_mag"]
        self.faint = (self.dm >= f) & (self.z >= w)
        self.bright = (self.dm <= -f) & (self.z <= -w)
        # references need a noise model
        self.med_ref = np.where(self.med >= T.RANGE_EDGES[0], self.med, np.nan)
        self.pix = sid >> 35
        low = self.pix & ((1 << 24) - 1)
        self.x, self.y = hpx._compress_bits(low), hpx._compress_bits(low >> 1)
        self.spread = hpx._spread_bits
        cell = sid >> 43
        self.lo = np.searchsorted(cell, cell, side="left")
        self.hi = np.searchsorted(cell, cell, side="right")
        self.cell = cell
        self.mag = np.where(np.isfinite(self.med), self.med,
                            np.where(h["k_g"] <= 16, h["ref_g"] / 65536.0, np.nan))
        _, self.dens, self.beta, _, _ = VP.split_gid(h["gid"])

    def visits(self, s):
        """Indices of the usable visits of a source."""
        a = self.off[s]
        return a + np.flatnonzero(self.usable[a:self.off[s + 1]])

    def neighbours(self, s):
        """Other sources in the same and in the adjacent level-12 pixels (within the face)."""
        same, near = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                x, y = self.x[s] + dx, self.y[s] + dy
                if not (0 <= x < 4096 and 0 <= y < 4096):
                    continue
                p = (self.pix[s] >> 24 << 24) | self.spread(np.array([x]))[0] | self.spread(np.array([y]))[0] << 1
                a, b = np.searchsorted(self.pix, [p, p + 1])
                (same if dx == dy == 0 else near).extend(range(a, b))
        same.remove(s)
        return np.array(same, np.int64), np.array(same + near, np.int64)


def pick_controls(S, sources, pool, cfg, rng):
    """{source: controls}: ``per_source`` unused sources of ``pool`` each, if there are any."""
    c, free, out = cfg["controls"], np.zeros(S.sid.size, bool), {}
    free[pool] = True
    for s in rng.permutation(sources):
        got = []
        for rel, least in ((c["visits_rel"], 1), (c["visits_rel_wide"], 2)):
            ok = free[pool] & (np.abs(S.med[pool] - S.med[s]) < c["dmag"]) \
                & (np.abs(S.n[pool] - S.n[s]) <= max(least, rel * S.n[s]))
            found = pool[ok]
            take = rng.choice(found, min(found.size, c["per_source"] - len(got)), replace=False)
            free[take] = False
            got += take.tolist()
            if len(got) == c["per_source"]:
                break
        out[int(s)] = got
    return out


def measure(S, s, name, cfg, kind="run", partner=None):
    """Row of one source for one definition; (row, times of the tested visits)."""
    d, c = cfg["definitions"][name], cfg["shared"]
    u = S.visits(s)
    t, dm, z = S.t[u], S.dm[u], S.z[u]
    hit = (dm >= d["floor_mag"]) & (z >= cfg["n_widths"])
    i0, i1, size, separate = longest_run(hit, t)
    if kind == "run":
        inside = hit & (np.arange(u.size) >= i0) & (np.arange(u.size) <= i1)
    else:                                       # as many visits near the partner's run
        size = min(partner["run_visits"], u.size)
        mid = (partner["t_start"] + partner["t_end"]) / 2
        starts = np.arange(u.size - size + 1)
        i0 = int(np.argmin(np.abs((t[starts] + t[starts + size - 1]) / 2 - mid)))
        i1 = i0 + size - 1
        inside = (np.arange(u.size) >= i0) & (np.arange(u.size) <= i1)
    at, others = np.arange(u.size), ~inside
    r = {"definition": name, "kind": kind, "source_id": int(S.sid[s]),
         "partner": partner["source_id"] if partner else -1, "g": S.med[s],
         "bp_rp": _median(S.bp[u]) - _median(S.rp[u]), "density": int(S.dens[s]),
         "beta": int(S.beta[s]), "visits": int(u.size)}

    # the run
    ti, x = t[inside], dm[inside]
    depth = float(np.median(x))
    want = depth if kind == "run" else partner["depth"]     # the depth the tests refer to
    r.update(run_visits=int(size), normal_inside=int(i1 - i0 + 1 - size), t_start=ti[0], t_end=ti[-1],
             span_d=ti[-1] - ti[0], max_gap_inside_d=float(np.diff(ti).max()) if size > 1 else NAN,
             gap_before_d=ti[0] - t[i0 - 1] if i0 else NAN,
             gap_after_d=t[i1 + 1] - ti[-1] if i1 + 1 < u.size else NAN,
             visits_before=int(i0), visits_after=int(u.size - 1 - i1), depth=depth,
             depth_max=x.max(), depth_min=x.min(), depth_first=x[0], depth_last=x[-1],
             depth_sd=x.std(ddof=1) if size > 1 else NAN,
             deepest_at=(ti[x.argmax()] - ti[0]) / (ti[-1] - ti[0]) if ti[-1] > ti[0] else NAN,
             widths_median=np.median(z[inside]), widths_min=z[inside].min())
    o = dm[others]
    base = _median(o)
    p01, p99 = np.percentile(o, (1, 99)) if o.size else (NAN, NAN)
    first = np.flatnonzero(hit)
    starts = t[first[np.r_[True, np.diff(first) > 2]]] if first.size else t[:0]
    w = cfg["n_widths"]
    r.update(depth_outside=depth - base, others_sd=1.4826 * _median(np.abs(o - base)),
             others_p01=p01 - base, others_p99=p99 - base,
             level_before=_median(dm[others & (at < i0)]) - base,
             level_after=_median(dm[others & (at > i1)]) - base,
             faint_elsewhere=int((hit & others).sum()),
             bright_elsewhere=int(((dm <= -d["floor_mag"]) & (z <= -w) & others).sum()),
             separate_runs=int(separate),
             median_interval_d=float(np.median(np.diff(starts))) if starts.size > 1 else NAN)

    # shared epochs: every faint visit of the source, or the tested visits of a control
    test = np.flatnonzero(hit if kind == "run" else inside)
    res = {}
    for i in test:
        ref = reference_visits(S.off, S.t, S.dm, S.faint, S.bright, S.med_ref, S.x, S.y, s, S.lo[s],
                               S.hi[s], t[i], ti[0] - c["window_d"], ti[-1] + c["window_d"],
                               c["window_d"], c["dmag"], c["quiet_share"])
        res[i] = judge(ref, dm[i] if kind == "run" else want, c)
    run = np.array([res[i] for i in np.flatnonzero(inside)], float)
    shared = np.zeros(u.size, bool)
    shared[[i for i in test if res[i][1]]] = True
    keep = ~shared
    if kind == "run":
        a, b, left, sep = longest_run(hit[keep], t[keep])
        left_span = float(t[keep][b] - t[keep][a]) if left else 0.0
        survives = meets(d, left, left_span, sep, int(hit[keep].sum()))
    else:
        rest = t[inside & keep]
        left, left_span = rest.size, float(np.ptp(rest)) if rest.size else 0.0
        survives = left >= min(d["min_run"], size)
    r.update(refs_min=int(run[:, 2].min()), refs_median=np.median(run[:, 2]),
             ref_faint_max=_max(run[:, 3]), ref_faint_median=_median(run[:, 3]),
             ref_usual=_median(run[:, 4]), ref_bright_max=_max(run[:, 5]),
             ref_shift_max=_max(run[:, 6]), ref_shift_median=_median(run[:, 6]),
             shared_visits=int(run[:, 1].sum()), shared_share=run[:, 1].mean(),
             untestable_visits=int((run[:, 0] == 0).sum()), left_visits=int(left),
             left_span_d=left_span, survives=bool(survives), common_same_cell=0, common_other_cells=0)

    # BP and RP
    for b, m, e in (("bp", S.bp, S.ebp), ("rp", S.rp, S.erp)):
        state, q, err, nb, free = band(m[u], e[u], S.ntr[b][u], inside, others, want, cfg["colour"])
        r.update({f"{b}_state": state, f"{b}_depth": q, f"{b}_error": err, f"{b}_ratio": q / want,
                  f"{b}_visits": nb, f"{b}_depth_any": free})

    # transits and neighbours
    fl = S.flagged[u] > 0
    single = float((S.ntr["g"][u][inside] == 1).mean())
    fin, fout = float(fl[inside].mean()), float(fl[others].mean()) if o.size else NAN
    same, near = S.neighbours(s)
    dg = S.mag[near] - S.mag[s]
    most = 0
    for q in near:
        k = slice(S.off[q], S.off[q + 1])
        tq = S.t[k][S.faint[k] | S.bright[k]]
        if tq.size:
            most = max(most, int((np.abs(ti[:, None] - tq[None]) <= c["window_d"]).any(1).sum()))
    r.update(single_transit_share=single, flagged_share=fin, flagged_share_others=fout,
             same_pixel=int(same.size), within_one_pixel=int(near.size),
             neighbour_dg_min=float(np.nanmin(dg)) if np.isfinite(dg).any() else NAN,
             neighbour_deviating_visits=most)

    dg_same = S.mag[same] - S.mag[s]
    r.update(visits_lt16=u.size < 16, visits_lt32=u.size < 32, shared_some=r["shared_visits"] > 0,
             shared_lost=not survives, shared_untestable=r["untestable_visits"] > 0,
             bp_contradicts=r["bp_state"] in ("opposite", "absent"),
             rp_contradicts=r["rp_state"] in ("opposite", "absent"),
             colour_unknown=r["bp_state"] == r["rp_state"] == "unknown", single_transit=single >= .5,
             flagged_transits=fin >= .5 and not fout > fin / 2,
             neighbour_deviates=most >= 2 and most >= size / 2,
             bright_neighbour=bool((dg_same < 0).any()), recurrent=separate >= 2,
             deviates_elsewhere=r["faint_elsewhere"] + r["bright_elsewhere"] > 1,
             at_edge=i0 == 0 or i1 == u.size - 1)
    return r, ti


def _median(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else NAN


def _max(x):
    x = x[np.isfinite(x)]
    return float(x.max()) if x.size else NAN


def common_epochs(rows, times, cells, window):
    """Per row, the number of other run sources (same definition) that are faint in their run
    at two or more of the row's tested epochs; in the same cell and in other cells."""
    for name in {r["definition"] for r in rows}:
        idx = [i for i, r in enumerate(rows) if r["definition"] == name]
        runs = [i for i in idx if rows[i]["kind"] == "run"]
        if not runs:
            continue
        t = np.concatenate([times[i] for i in runs])
        who = np.repeat(np.arange(len(runs)), [times[i].size for i in runs])
        o = np.argsort(t, kind="stable")
        t, who = t[o], who[o]
        rc, rid = np.array([cells[i] for i in runs]), np.array([rows[i]["source_id"] for i in runs])
        for i in idx:
            n = np.zeros(len(runs), np.int64)
            for a, b in zip(np.searchsorted(t, times[i] - window), np.searchsorted(t, times[i] + window, "right")):
                n[np.unique(who[a:b])] += 1
            hit = (n >= 2) & (rid != rows[i]["source_id"]) & (rid != rows[i]["partner"])
            rows[i]["common_same_cell"] = int((hit & (rc == cells[i])).sum())
            rows[i]["common_other_cells"] = int((hit & (rc != cells[i])).sum())


def survey(h, v, table, cfg, seed):
    """(rows, light curve columns, sources per G bin and visit class, counts) of one V file."""
    S = Shard(h, v, table, cfg)
    rng = np.random.default_rng(seed)
    src = np.flatnonzero(S.inrange)
    found = {}
    for name, d in cfg["definitions"].items():
        hit = (S.dm >= d["floor_mag"]) & (S.z >= cfg["n_widths"])
        r, span = T.runs(S.off, S.t, S.usable, hit, src)
        ok = [meets(d, int(a[3]), float(b[1]), int(a[1]), int(a[0])) for a, b in zip(r, span)]
        found[name] = src[np.array(ok, bool)]
        if name == "loose":
            pool = src[r[:, 3] < 2]
    if not np.isin(found["t012"], found["loose"]).all():
        raise ValueError("a run of T012 that is not a loose one")
    controls = pick_controls(S, found["loose"], pool, cfg, rng)
    rows, times, cells = [], [], []
    for name in cfg["definitions"]:
        for s in found[name]:
            row, t = measure(S, s, name, cfg)
            for q, (rr, tt) in [(s, (row, t))] + [(q, measure(S, q, name, cfg, "control", row))
                                                 for q in controls[int(s)]]:
                rows.append(rr)
                times.append(tt)
                cells.append(int(S.cell[q]))
    common_epochs(rows, times, cells, cfg["shared"]["window_d"])
    keep = np.zeros(S.sid.size, bool)
    keep[found["loose"]] = True
    keep[[q for c in controls.values() for q in c]] = True
    vk = np.repeat(keep, np.diff(S.off))
    lc = {"source_id": np.repeat(S.sid, np.diff(S.off))[vk], "t": S.t[vk],
          **{k: getattr(S, k)[vk].astype(np.float32) for k in ("g", "eg", "bp", "ebp", "rp", "erp")},
          **{f"n_{b}": S.ntr[b][vk] for b in ("g", "bp", "rp")}}
    hist = np.zeros(hist_shape(cfg), np.int64)
    np.add.at(hist, classes(S.med[src], S.n[src], cfg), 1)
    short = sum(cfg["controls"]["per_source"] - len(c) for c in controls.values())
    return rows, lc, hist, {"dev_sources": int(S.sid.size), "sources_counted": int(src.size),
                            "loose_sources": int(found["loose"].size), "t012_sources": int(found["t012"].size),
                            "controls": int(sum(map(len, controls.values()))), "controls_missing": short}


def hist_shape(cfg):
    return round((cfg["g_max"] - cfg["g_min"]) / cfg["g_step"]), len(cfg["visit_class_edges"])


def classes(g, n, cfg):
    b = np.floor((np.asarray(g, float) - cfg["g_min"]) / cfg["g_step"]).astype(np.int64)
    return (np.clip(b, 0, hist_shape(cfg)[0] - 1),
            np.searchsorted(cfg["visit_class_edges"], n, side="right") - 1)


# ------------------------------------------------------------------ summary
def _group(R, sel, total):
    """Counts of one group of rows; ``total``: all sources examined in that group."""
    n = int(sel.sum())
    lab = {k: R[k][sel] for k in LABELS}
    clear = R["survives"][sel] & ~lab["shared_untestable"]
    clean = ~np.any([lab[k] for k in DOUBT], axis=0) if n else np.zeros(0, bool)
    known = clean & (np.isin(R["bp_state"][sel], ["same"]) | np.isin(R["rp_state"][sel], ["same"]))
    per = (lambda k: round(1e6 * k / total, 2)) if total else (lambda k: None)
    return {"sources": n, "per_million": per(n), "survive_shared": int(clear.sum()),
            "survive_shared_per_million": per(int(clear.sum())),
            "no_doubt_label": int(clean.sum()), "no_doubt_label_per_million": per(int(clean.sum())),
            "no_doubt_label_seen_in_bp_or_rp": int(known.sum()),
            "labels": {k: int(a.sum()) for k, a in lab.items()}}


def summarise(R, hist, cfg):
    """``R``: columns of all rows; ``hist``: sources examined per G bin and visit class."""
    gb, nc = classes(R["g"], R["visits"], cfg)
    edges = cfg["visit_class_edges"]
    gname = [f"G{cfg['g_min'] + i * cfg['g_step']:.1f}-{cfg['g_min'] + (i + 1) * cfg['g_step']:.1f}"
             for i in range(hist.shape[0])]
    nname = [f"n{a}-{b - 1}" for a, b in zip(edges, edges[1:])] + [f"n>={edges[-1]}"]
    out = {}
    for name in cfg["definitions"]:
        out[name] = {}
        for kind in KINDS:
            base = (R["definition"] == name) & (R["kind"] == kind)
            tot = (lambda x: int(x)) if kind == "run" else (lambda x: 0)
            d = out[name][kind] = {"all": _group(R, base, tot(hist.sum()))}
            d["visits>=16"] = _group(R, base & (R["visits"] >= 16), tot(hist[:, edges.index(16):].sum()))
            d["visits>=32"] = _group(R, base & (R["visits"] >= 32), tot(hist[:, edges.index(32):].sum()))
            for i, a in enumerate(gname):
                d[a] = _group(R, base & (gb == i), tot(hist[i].sum()))
            for j, b in enumerate(nname):
                d[b] = _group(R, base & (nc == j), tot(hist[:, j].sum()))
            for i, a in enumerate(gname):
                for j, b in enumerate(nname):
                    sel = base & (gb == i) & (nc == j)
                    if sel.any():
                        d[f"{a} {b}"] = _group(R, sel, tot(hist[i, j]))
            L = np.array([R[k][base] for k in LABELS]).reshape(len(LABELS), -1)
            for key, use in (("combinations", LABELS), ("doubt_combinations", DOUBT)):
                pick = [LABELS.index(k) for k in use]
                c = Counter("+".join(k for k, f in zip(use, col) if f) or "none" for col in L[pick].T)
                d[key] = dict(sorted(c.items(), key=lambda e: (-e[1], e[0])))
            d["states"] = {b: {k: int((R[f"{b}_state"][base] == k).sum()) for k in COLOUR} for b in ("bp", "rp")}
            d["quartiles"] = {k: [round(float(q), 4) for q in np.nanpercentile(R[k][base].astype(float), (25, 50, 75))]
                              if np.isfinite(R[k][base].astype(float)).any() else None
                              for k in ("depth", "span_d", "visits", "refs_median", "ref_faint_max", "ref_shift_max",
                                        "shared_share", "common_same_cell", "common_other_cells", "bp_ratio",
                                        "rp_ratio", "within_one_pixel", "neighbour_dg_min")}
    return {"sources_examined": int(hist.sum()), "labels": LABELS, "doubt_labels": DOUBT,
            "definitions": out}
