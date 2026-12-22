"""Shared-epoch test: do other stars of the same cell deviate at the epochs of an event?

The reference stars of a source at a tested time are the other sources of its level-8 cell
that have a visit within ``window_d`` of that time, a median magnitude within ``dmag``, a
level-12 pixel that is neither the same nor adjacent, and at most ``quiet_share`` (at least
one) deviating visit among their visits outside the event, padded by the window, and outside
the window around the tested time. Each reference contributes its visit nearest in time (the
earlier one of two equally near).

The index holds the usable visits of each cell sorted by time, so that a test reads only the
visits near the tested time and inside the event; the visit counts outside follow from
per-source totals. A deviating visit is one flagged ``faint`` or ``bright``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit


class EpochIndex(NamedTuple):
    lo: np.ndarray          # per source: first source of its cell
    hi: np.ndarray          # per source: one past the last source of its cell
    start: np.ndarray       # per source: first entry of its cell in the visit arrays
    stop: np.ndarray        # per source: one past the last entry
    med: np.ndarray         # median magnitude; NaN: never a reference
    x: np.ndarray           # level-12 pixel coordinates
    y: np.ndarray
    n: np.ndarray           # per source: visits, faint ones, deviating ones
    k: np.ndarray
    dev: np.ndarray
    t: np.ndarray           # visits, sorted by cell and time
    src: np.ndarray
    dm: np.ndarray
    faint: np.ndarray
    bright: np.ndarray


class EpochTest(NamedTuple):
    """One entry per tested time."""
    n_ref: np.ndarray
    n_faint: np.ndarray         # references that are faint at their nearest visit
    n_bright: np.ndarray
    median_shift: np.ndarray    # median deviation of the references; NaN without references
    out_n: np.ndarray           # visits of the references outside the event and the window
    out_k: np.ndarray           # faint ones among them


def build(off, t, dm, faint, bright, med, x, y, cell) -> EpochIndex:
    """Index of sources in CSR layout: visits of source s are ``off[s]:off[s + 1]``, in time
    order. Sources must be sorted by ``cell``. Visits with non-finite ``dm`` are left out."""
    cell = np.asarray(cell)
    if np.any(cell[1:] < cell[:-1]):
        raise ValueError("sources not sorted by cell")
    ns = cell.size
    src = np.repeat(np.arange(ns), np.diff(off))
    use = np.flatnonzero(np.isfinite(dm))
    order = use[np.lexsort((t[use], cell[src[use]]))]       # stable: ties keep source order
    src_sorted = src[order]
    lo = np.searchsorted(cell, cell, side="left")
    hi = np.searchsorted(cell, cell, side="right")
    cell_sorted = cell[src_sorted]
    f, b = np.asarray(faint, bool), np.asarray(bright, bool)

    def total(flag):
        return np.bincount(src[use], weights=flag[use], minlength=ns).astype(np.int64)

    return EpochIndex(lo, hi, np.searchsorted(cell_sorted, cell, side="left"),
                      np.searchsorted(cell_sorted, cell, side="right"),
                      np.asarray(med, float), np.asarray(x, np.int64), np.asarray(y, np.int64),
                      np.bincount(src[use], minlength=ns), total(f), total(f | b),
                      np.asarray(t, float)[order], src_sorted, np.asarray(dm, float)[order],
                      f[order], b[order])


def test(index: EpochIndex, source, times, t0, t1, cfg) -> EpochTest:
    """Reference stars of ``source`` at each of ``times``, for an event whose first and last
    visits are at ``t0`` and ``t1``. ``cfg``: ``window_d``, ``dmag``, ``quiet_share``.
    The source itself is never a reference, so ``times`` may belong to an altered copy of it."""
    return EpochTest(*_test(index, int(source), np.ascontiguousarray(times, float), float(t0),
                            float(t1), float(cfg["window_d"]), float(cfg["dmag"]),
                            float(cfg["quiet_share"])))


@njit(cache=True)
def _test(ix, s, times, t0, t1, window, dmag, quiet):
    lo, hi = ix.lo[s], ix.hi[s]
    a, b = ix.start[s], ix.stop[s]
    t, src = ix.t[a:b], ix.src[a:b]
    dm, faint, bright = ix.dm[a:b], ix.faint[a:b], ix.bright[a:b]
    size = hi - lo

    ok = np.zeros(size, np.bool_)
    for r in range(lo, hi):
        ok[r - lo] = (r != s and abs(ix.med[r] - ix.med[s]) < dmag
                      and not (abs(ix.x[r] - ix.x[s]) <= 1 and abs(ix.y[r] - ix.y[s]) <= 1))

    # visits of each source outside the padded event
    first, last = t0 - window, t1 + window
    n_out, k_out, d_out = ix.n[lo:hi].copy(), ix.k[lo:hi].copy(), ix.dev[lo:hi].copy()
    for j in range(np.searchsorted(t, first), np.searchsorted(t, last, side="right")):
        q = src[j] - lo
        n_out[q] -= 1
        k_out[q] -= faint[j]
        d_out[q] -= faint[j] or bright[j]

    m = times.size
    n_ref, n_faint, n_bright = np.zeros(m, np.int64), np.zeros(m, np.int64), np.zeros(m, np.int64)
    out_n, out_k = np.zeros(m, np.int64), np.zeros(m, np.int64)
    median = np.full(m, np.nan)

    near = np.full(size, -1)
    gap = np.zeros(size)
    n_win, k_win, d_win = np.zeros(size, np.int64), np.zeros(size, np.int64), np.zeros(size, np.int64)
    seen = np.empty(size, np.int64)
    shift = np.empty(size)
    for i in range(m):
        tv = times[i]
        ns = 0
        # the margin covers rounding of tv +- window; the test on d decides
        for j in range(np.searchsorted(t, tv - window - 1e-6),
                       np.searchsorted(t, tv + window + 1e-6, side="right")):
            q = src[j] - lo
            d = abs(t[j] - tv)
            if not ok[q] or d > window:
                continue
            if near[q] < 0:
                seen[ns] = q
                ns += 1
                near[q], gap[q] = j, d
            elif d < gap[q]:
                near[q], gap[q] = j, d
            if t[j] < first or t[j] > last:
                n_win[q] += 1
                k_win[q] += faint[j]
                d_win[q] += faint[j] or bright[j]
        c = 0
        for p in range(ns):
            q = seen[p]
            j = near[q]
            n = n_out[q] - n_win[q]
            if d_out[q] - d_win[q] <= max(1.0, quiet * n):
                shift[c] = dm[j]
                c += 1
                n_faint[i] += faint[j]
                n_bright[i] += bright[j]
                out_n[i] += n
                out_k[i] += k_out[q] - k_win[q]
            near[q] = -1
            n_win[q] = k_win[q] = d_win[q] = 0
        n_ref[i] = c
        if c:
            median[i] = np.median(shift[:c])
    return n_ref, n_faint, n_bright, median, out_n, out_k
