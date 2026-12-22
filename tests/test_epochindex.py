"""Shared-epoch index (src/lastlightout/epochindex.py) against the direct loop over all
sources of a cell, on synthetic data."""
import time

import numpy as np
from numba import njit

from lastlightout import epochindex as E

CFG = {"window_d": 0.5, "dmag": 1.5, "quiet_share": 0.1}


# the direct loop: every visit of every source of the cell, for each tested time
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


def direct(f, s, times, t0, t1, cfg):
    cell = f["cell"]
    lo, hi = np.searchsorted(cell, cell[s], "left"), np.searchsorted(cell, cell[s], "right")
    rows = []
    for tv in times:
        shift, nf, nb, out_n, out_k = reference_visits(
            f["off"], f["t"], f["dm"], f["faint"], f["bright"], f["med"], f["x"], f["y"], s, lo, hi,
            tv, t0 - cfg["window_d"], t1 + cfg["window_d"], cfg["window_d"], cfg["dmag"],
            cfg["quiet_share"])
        rows.append((shift.size, nf, nb, np.median(shift) if shift.size else np.nan, out_n, out_k))
    return rows


def compare(f, index, s, times, t0, t1, cfg):
    got = E.test(index, s, times, t0, t1, cfg)
    want = direct(f, s, times, t0, t1, cfg)
    for name, a, b in zip(got._fields, got, zip(*want)):
        np.testing.assert_array_equal(a, np.array(b), err_msg=name)
    return got


def cells(rng, sizes, visits, epochs):
    """Sources of several cells. Visit times are drawn from ``epochs`` (shared, so that equal
    times, equally near visits and visits exactly a window apart occur)."""
    ns = sum(sizes)
    n = rng.integers(0, visits + 1, ns)
    off = np.r_[0, np.cumsum(n)]
    t = np.concatenate([np.sort(rng.choice(epochs, k)) for k in n] or [np.empty(0)])
    dm = rng.normal(0, .15, off[-1])
    dm[rng.random(off[-1]) < .05] = np.nan
    med = rng.uniform(15, 18, ns)
    med[rng.random(ns) < .05] = np.nan
    return {"off": off, "t": t, "dm": dm, "faint": dm > .2, "bright": dm < -.25, "med": med,
            "x": rng.integers(0, 8, ns), "y": rng.integers(0, 8, ns),
            "cell": np.repeat(np.arange(len(sizes)) * 7 + 3, sizes)}


def test_random_cases_equal_direct_loop():
    rng = np.random.default_rng(1)
    with_refs = rejected_loud = 0
    for _ in range(1000):
        sizes = rng.integers(1, 30, rng.integers(1, 4))
        step = rng.choice([.25, .5, 3.7])
        epochs = np.arange(int(rng.integers(5, 40))) * step
        f = cells(rng, sizes, 12, epochs)
        cfg = {"window_d": .5, "dmag": rng.choice([.3, 1.5, 9.]), "quiet_share": rng.choice([0., .1, .5])}
        index = E.build(**f)
        s = int(rng.integers(0, sum(sizes)))
        times = rng.choice(np.r_[epochs, epochs + .5, epochs - .1], rng.integers(0, 5))
        t0, t1 = np.sort(rng.choice(epochs, 2))
        got = compare(f, index, s, times, t0, t1, cfg)
        with_refs += int((got.n_ref > 0).sum())
    assert with_refs > 500


def test_source_itself_and_neighbour_pixels_are_no_references():
    ns = 6
    f = {"off": np.arange(ns + 1) * 3, "t": np.tile([0., 10., 20.], ns), "dm": np.zeros(3 * ns),
         "faint": np.zeros(3 * ns, bool), "bright": np.zeros(3 * ns, bool),
         "med": np.full(ns, 16.), "x": np.array([0, 1, 0, 5, 9, 13]), "y": np.zeros(ns, int),
         "cell": np.zeros(ns, int)}
    got = compare(f, E.build(**f), 0, np.array([10.]), 10., 10., CFG)
    assert got.n_ref[0] == 3 and got.out_n[0] == 6


def test_sources_out_of_cell_order_refused():
    f = cells(np.random.default_rng(0), [2, 2], 3, np.arange(5.))
    f["cell"] = f["cell"][::-1]
    try:
        E.build(**f)
    except ValueError:
        return
    raise AssertionError("accepted")


def test_large_cell_faster_than_direct_loop():
    """All sources of a cell are observed at the same scans, as for Gaia: every tested time has
    nearly all of them as candidates, which bounds the gain."""
    rng = np.random.default_rng(2)
    ns, nv = 5000, 42
    scans = np.sort(rng.uniform(0, 2000, nv))
    t = (scans + rng.uniform(0, .01, (ns, nv))).ravel()
    dm = rng.normal(0, .03, ns * nv)
    f = {"off": np.arange(ns + 1) * nv, "t": t, "dm": dm, "faint": dm > .1, "bright": dm < -.1,
         "med": rng.uniform(15.5, 17.5, ns), "x": rng.integers(0, 4096, ns),
         "y": rng.integers(0, 4096, ns), "cell": np.zeros(ns, int)}
    index = E.build(**f)
    sources = rng.integers(0, ns, 40)
    calls = [(int(s), scans[10:14], scans[10], scans[13]) for s in sources]
    for fn in (lambda c: E.test(index, *c, CFG), lambda c: direct(f, *c, CFG)):
        fn(calls[0])                                                    # compile
    best = []
    for fn in (lambda c: E.test(index, *c, CFG), lambda c: direct(f, *c, CFG)):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            for c in calls:
                fn(c)
            times.append(time.perf_counter() - start)
        best.append(min(times))
    print(f"\nper source and 4 times: index {best[0] / 40 * 1e3:.3f} ms, direct {best[1] / 40 * 1e3:.3f} ms")
    compare(f, index, *calls[0], CFG)
    assert best[1] >= 3 * best[0]
