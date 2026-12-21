"""Per-group normalisation of raw detector scores (S2/S3 spec, section 3, "Normalisation").

For every (detector, group, visit-count class) the accumulator keeps an integer histogram
of the raw score (bin 0.02 on [0, max); one underflow bin for scores < 0 and one overflow
bin) and the exact top scores. Accumulators are filled per file from DEVELOPMENT cells of
real data without injections, and are plain integer arrays plus sorted lists, so merging
is exact and independent of the order of files; ``subtract`` of one file's accumulator
gives the leave-one-file-out tails (a group whose tail is set by one bad file shows up as
a large change).

Groups are the MERGED noise-model groups (``s2noise.noise_model``'s ``group``, via
``s2noise.source_noise``). A (detector, group, class) cell can still be small (few sources
of a group in a visit class, or emptied by a leave-one-file-out). No cell gives a silent
value: a cell below ``min_cell`` scores pools with its nearest neighbours (same class at
neighbouring magnitudes within the noise-group merge span, then adjacent classes) until
the pool reaches ``min_cell`` (status ``NORM_MERGED``); otherwise its scores carry
``NORM_UNNORMALISED`` and ``rank_candidates`` excludes them. ``normalise`` returns a
status array next to the values (bits documented there), including the noise-model flags.

Normalised score = -log10 of the empirical tail fraction ``(#{score >= s} + 1)/(N + 1)``.
It is a rank within the group's real population, not a probability under a noise model:
real variables are part of that population, so a normalised score of 4 means "one in 10^4
sources of this group and visit-count class scores this high", nothing more. The +1 keeps
it finite and biases it low (conservative). Below the exact top list the count comes from
whole histogram bins (the bin of s is counted in full: conservative by up to one bin).
Above the largest score of the group the empirical value stops at log10(N + 1). There
("beyond data") the tail is anchored at the maximum, P(s) = G(s)/G(s_max)/(N + 1), with G
a generalised Pareto survival function fitted to the excesses of the top
k = min(n_tail, tail_frac N) scores over the k-th (probability-weighted moments, Hosking &
Wallis 1987; shape clipped to [0, 0.5], scale refitted for the clipped shape; no credit
for heavier tails), and the credit beyond log10(N + 1) is capped at ``max_extra`` decades.
Such values carry ``NORM_BEYOND``: they are not calibrated by data and need the S4
surrogates. Thresholds come from S4 surrogates, not from this table.

``normalise_loo`` scores a file's sources against tails built without that file (the
scored population does not set its own tail); ``loo_shift`` compares the full tails with
each leave-one-file-out version (a group whose tail is set by one bad file shows a large
shift).
"""
from __future__ import annotations

import numpy as np


def visit_class(n, edges):
    """Class index 0..len(edges)-1 from the number of usable visits (-1 below edges[0])."""
    return np.searchsorted(np.asarray(edges), np.asarray(n), side="right") - 1


NORM_BEYOND = 1           # beyond the cell's data: extrapolated, needs surrogate calibration
NORM_MERGED = 2           # small cell pooled with neighbouring cells
NORM_UNNORMALISED = 4     # cell too small even after pooling: not a calibrated rank
NORM_FALLBACK = 8         # noise model borrowed from a neighbouring magnitude bin
NORM_SMALLGROUP = 16      # noise model from a group below the merge size
EXCLUDE_BITS = NORM_UNNORMALISED


def rank_candidates(norm, status, raw, cols=None):
    """Candidate order from normalised scores, their status (``normalise``) and the raw
    scores they came from (same shape).

    Per row the best admissible score over ``cols`` (default all detectors): finite and
    without ``EXCLUDE_BITS``. Equal normalised values (beyond-data scores can share the
    capped value) are decided by the raw score, NaN raw last: within a row among the
    tied detectors, across rows by the raw score of each row's winning detector.
    Returns a dict: ``order`` (row indices, best first; rows without an admissible score are not in it), ``best`` (n,) value (NaN if none),
    ``col`` (n,) detector of the best (-1), ``status`` (n,) status of that score (all
    other bits stay visible: beyond-data, merged, fallback, small group), and
    ``excluded`` (rows with a finite score whose every finite score carries an exclusion
    bit)."""
    norm = np.asarray(norm, np.float64)
    status = np.asarray(status, np.int32)
    raw = np.asarray(raw, np.float64)
    if norm.shape != status.shape or norm.shape != raw.shape:
        raise ValueError("norm, status and raw shapes differ")
    cols = np.arange(norm.shape[1]) if cols is None else np.asarray(cols, np.int64)
    x = norm[:, cols]
    st = status[:, cols]
    ok = np.isfinite(x) & ((st & EXCLUDE_BITS) == 0)
    xm = np.where(ok, x, -np.inf)
    r = np.arange(x.shape[0])
    has = ok.any(axis=1)
    rmax = xm.max(axis=1) if x.shape[1] else np.full(x.shape[0], -np.inf)
    rc = raw[:, cols]
    tie = ok & (xm == rmax[:, None])
    # among the tied columns: largest raw, NaN raw below every finite raw
    key = np.where(tie, np.where(np.isnan(rc), -np.finfo(np.float64).max, rc), -np.inf)
    j = np.argmax(key, axis=1)
    best = np.where(has, xm[r, j], np.nan)
    col = np.where(has, cols[j], -1)
    bst = np.where(has, st[r, j], 0).astype(np.int32)
    rb = rc[r, j]
    idx = np.flatnonzero(has)
    rk = np.where(np.isnan(rb[idx]), np.inf, -rb[idx])           # NaN raw last
    order = idx[np.lexsort((rk, -best[idx]))]
    excluded = np.flatnonzero(~has & np.isfinite(x).any(axis=1))
    return {"order": order, "best": best, "col": col, "status": bst, "excluded": excluded}


class TailAccumulator:
    def __init__(self, names, n_groups, bin=0.02, max=60.0, top=10000,
                 visit_class_edges=(8, 16, 32, 64), n_tail=100, min_tail=20, tail_frac=0.1,
                 max_extra=1.0, min_cell=1000, layout=None, key=None):
        """``layout`` (from ``s2noise.norm_layout``) places the groups for cell merging,
        indexed by the same dense merged-group ids that ``add`` and ``normalise`` take:
        ``pos`` (n_groups, 2) = (family, magnitude bin), family -1 = no magnitude
        neighbours, and ``max_bins``. None: groups have no magnitude neighbours (cells
        then pool only across adjacent visit classes).

        ``key``: stable id of the file whose scores this accumulator holds (e.g. the
        file name). ``keys`` of a merge is the set of its files' keys; leave-one-file-out
        excludes by key, so a reloaded copy of a file's accumulator is excluded too."""
        self.min_cell = int(min_cell)
        if layout is None:
            self.pos = np.full((int(n_groups), 2), -1, np.int64)
            self.max_bins = 0
        else:
            self.pos = np.asarray(layout["pos"], np.int64)
            if self.pos.shape != (int(n_groups), 2):
                raise ValueError("layout must place exactly the n_groups merged groups")
            self.max_bins = int(layout["max_bins"])
        self.keys = frozenset() if key is None else frozenset([str(key)])
        self.layout = layout
        self.n_tail = int(n_tail)
        self.min_tail = int(min_tail)
        self.tail_frac = float(tail_frac)
        self.max_extra = float(max_extra)
        self.names = list(names)
        self.n_groups = int(n_groups)
        self.bin = float(bin)
        self.max = float(max)
        self.top = int(top)
        self.edges = tuple(int(e) for e in visit_class_edges)
        self.nbin = int(round(self.max / self.bin))
        # bin 0 underflow (< 0), 1..nbin regular, nbin+1 overflow
        # int32 counts (a bin of one group and class never holds 2^31 sources): half the
        # memory of int64
        self.hist = np.zeros((len(self.names), self.n_groups, len(self.edges), self.nbin + 2),
                             np.int32)
        self.tops = {}

    @classmethod
    def from_config(cls, names, n_groups, cfg, layout):
        """``layout``: ``s2noise.norm_layout`` of the S2 config (or None, see __init__)."""
        kw = {k: v for k, v in cfg["norm"].items() if not k.startswith("_")}
        return cls(names, n_groups, layout=layout, **kw)

    def _bins(self, s):
        b = np.floor(s / self.bin).astype(np.int64) + 1
        return np.clip(b, 0, self.nbin + 1)

    def add(self, scores, gid, n_vis):
        """Add raw scores (n, n_det); rows with NaN in a detector are skipped for it."""
        scores = np.asarray(scores, np.float64)
        gid = np.asarray(gid, np.int64)
        vc = visit_class(n_vis, self.edges)
        for d in range(len(self.names)):
            s = scores[:, d]
            ok = np.isfinite(s) & (vc >= 0)
            if not ok.any():
                continue
            so, go, vo = s[ok], gid[ok], vc[ok]
            np.add.at(self.hist[d], (go, vo, self._bins(so)), 1)
            key = go * len(self.edges) + vo
            order = np.lexsort((-so, key))
            ks, ss = key[order], so[order]
            starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
            ends = np.r_[starts[1:], ks.size]
            for a, b in zip(starts, ends):
                kk = (d, int(ks[a]) // len(self.edges), int(ks[a]) % len(self.edges))
                new = ss[a:min(b, a + self.top)]
                old = self.tops.get(kk)
                self.tops[kk] = new.copy() if old is None else self._merge_top(old, new)

    def _merge_top(self, a, b):
        c = np.sort(np.concatenate([a, b]))[::-1]
        return c[:self.top].copy()

    @property
    def file_key(self):
        """The key of a single-file accumulator."""
        if len(self.keys) != 1:
            raise ValueError("not a single-file accumulator (no or several file keys)")
        return next(iter(self.keys))

    def merge(self, other):
        """Add another accumulator (exact, commutative and associative). A file merged
        twice (same key) is refused."""
        if self.keys & other.keys:
            raise ValueError(f"file keys merged twice: {sorted(self.keys & other.keys)}")
        self.keys = self.keys | other.keys
        self.hist += other.hist
        for kk, v in other.tops.items():
            old = self.tops.get(kk)
            self.tops[kk] = v.copy() if old is None else self._merge_top(old, v)
        return self

    def without(self, file_key, parts):
        """Leave-one-out accumulator: the merge of all ``parts`` except the one with
        ``file_key`` (matched by key, not by object, so a reloaded copy cannot leak). The
        histogram is ``self.hist - part.hist`` (exact; ``self`` must be the merge of
        ``parts``: one key per part, the union equal to ``self.keys``); the top lists
        cannot be subtracted, so they are rebuilt from the other parts. One leave-out
        exists at a time in ``loo_shift``."""
        file_key = str(file_key)
        pk = [p.file_key for p in parts]
        if len(set(pk)) != len(pk) or set(pk) != set(self.keys):
            raise ValueError("parts must be single-file accumulators whose keys are "
                             "exactly those of this merge")
        if file_key not in self.keys:
            raise ValueError(f"file key {file_key!r} is not part of this merge")
        part = parts[pk.index(file_key)]
        out = TailAccumulator(self.names, self.n_groups, self.bin, self.max, self.top,
                              self.edges, self.n_tail, self.min_tail, self.tail_frac,
                              self.max_extra, self.min_cell, self.layout)
        out.keys = self.keys - {file_key}
        np.subtract(self.hist, part.hist, out=out.hist)
        for p, k in zip(parts, pk):
            if k != file_key:
                for kk, v in p.tops.items():
                    old = out.tops.get(kk)
                    out.tops[kk] = v.copy() if old is None else out._merge_top(old, v)
        return out

    def state_bytes(self):
        """Canonical bytes of the state (for order-independence checks and hashing)."""
        chunks = [self.hist.tobytes()]
        for kk in sorted(self.tops):
            chunks.append(np.array(kk, np.int64).tobytes())
            chunks.append(np.ascontiguousarray(self.tops[kk]).tobytes())
        return b"".join(chunks)

    def tail_count(self, d, g, vc, s):
        """(#{score >= s}, N) for one key; exact from the top list when it is complete or
        s lies strictly above its smallest entry (a truncated list may have cut ties at
        that value), else by bins."""
        h = self.hist[d, g, vc]
        return self._count(h, self.tops.get((d, g, vc)), int(h.sum(dtype=np.int64)), s)

    def _count(self, h, top, n, s):
        if top is not None and top.size and (s > top[-1] or top.size == n):
            return int(np.searchsorted(-top, -s, side="right")), n
        b = int(self._bins(np.array([s]))[0])
        return int(h[b:].sum(dtype=np.int64)), n

    def tail_model(self, d, g, vc, n_tail=None, min_tail=None, tail_frac=None):
        """(u, sigma, xi, k, N) of ``_tail_fit``."""
        return self._tail_fit(d, g, vc, n_tail, min_tail, tail_frac)[:5]

    def _tail_fit(self, d, g, vc, n_tail=None, min_tail=None, tail_frac=None):
        """(u, sigma, xi, k, N) of the generalised Pareto fit to the top-k excesses over
        u = k-th largest score, k = min(n_tail, top list size, tail_frac N), so the fit
        stays in the tail. Shape by probability-weighted moments (Hosking & Wallis 1987),
        clipped to [0, 0.5]; sigma then refitted for the clipped shape from the mean
        excess, sigma = mean (1 - xi), so scale and shape stay consistent. Sixth element
        ``heavy``: the unclipped shape exceeded 0.5 (fall-off beyond the data not
        determined). NaNs when k < ``min_tail``."""
        n = int(self.hist[d, g, vc].sum(dtype=np.int64))
        return self._fit(self.tops.get((d, g, vc)), n, n_tail, min_tail, tail_frac)

    def _fit(self, top, n, n_tail=None, min_tail=None, tail_frac=None):
        n_tail = self.n_tail if n_tail is None else n_tail
        min_tail = self.min_tail if min_tail is None else min_tail
        tail_frac = self.tail_frac if tail_frac is None else tail_frac
        k = 0 if top is None else min(n_tail, top.size, int(tail_frac * n))
        if k < min_tail:
            return np.nan, np.nan, np.nan, 0, n, False
        u = float(top[k - 1])
        y = np.sort(top[:k - 1] - u)                       # k-1 excesses, ascending
        m = y.size
        a0 = y.mean()
        pp = (np.arange(1, m + 1) - 0.35) / m
        a1 = np.mean((1 - pp) * y)
        xi = 0.0
        heavy = False
        if a0 > 0 and a0 - 2 * a1 > 0:
            x = 2.0 - a0 / (a0 - 2 * a1)
            heavy = x > 0.5
            xi = min(max(x, 0.0), 0.5)
        elif a0 > 0:
            heavy = True                      # PWM shape undefined: xi >= 1
            xi = 0.5
        sig = a0 * (1.0 - xi)
        if not sig > 0:
            return np.nan, np.nan, np.nan, 0, n, False
        return u, sig, xi, k, n, heavy

    def _log10_gpd(self, z, xi):
        """log10 of the generalised Pareto survival function at excess z/sigma."""
        return -z / np.log(10) if xi == 0 else -np.log10(1 + xi * z) / xi

    def log10_tail(self, d, g, vc, s, n_tail=None, min_tail=None, tail_frac=None,
                   max_extra=None, flag=False):
        """log10 P(score >= s) of one (detector, group, class) cell as it is (no cell
        merging; ``normalise`` merges small cells first).

        Up to the cell's largest score: empirical, log10((#{>= s} + 1)/(N + 1)). Above it
        ("beyond data") the tail is anchored at the maximum:
        P(s) = G(s)/G(s_max) / (N + 1), with G the fitted generalised Pareto survival
        function, so a score just above the maximum gets log10(N + 1) (what the data
        support) and only the fitted fall-off beyond the maximum is credited, by at most
        ``max_extra`` decades. Without a usable fit (k < min_tail) or for a heavy tail
        (fitted shape > 0.5, where the fall-off is not determined) it stays at
        1/(N + 1). An empty cell gives NaN. With ``flag`` returns (value, beyond_data)."""
        h = self.hist[d, g, vc]
        v, beyond = self._log10_cell(h, self.tops.get((d, g, vc)),
                                     int(h.sum(dtype=np.int64)), s, n_tail, min_tail,
                                     tail_frac, max_extra)
        return (v, beyond) if flag else v

    def _log10_cell(self, h, top, n, s, n_tail=None, min_tail=None, tail_frac=None,
                    max_extra=None):
        if n == 0:
            return np.nan, False
        max_extra = self.max_extra if max_extra is None else max_extra
        c, n = self._count(h, top, n, s)
        lp = np.log10((c + 1.0) / (n + 1.0))
        if c > 0:
            return lp, False
        smax = float(top[0]) if top is not None and top.size else s
        u, sig, xi, k, n, heavy = self._fit(top, n, n_tail, min_tail, tail_frac)
        extra = 0.0
        if np.isfinite(u) and s > smax and not heavy:
            extra = self._log10_gpd((smax - u) / sig, xi) - self._log10_gpd((s - u) / sig, xi)
            extra = min(max(extra, 0.0), max_extra)
        return lp - extra, True

    def tail_fraction(self, d, g, vc, s, **kw):
        """P(score >= s) (``normalise`` uses ``log10_tail``)."""
        return 10.0 ** self.log10_tail(d, g, vc, s, **kw)

    def _neighbours(self, g, vc):
        """Cells (group, class) that a small cell of (g, vc) may pool with, nearest
        first: same class before an adjacent class (|delta class| <= 1), then by
        magnitude distance within ``max_bins`` (same density, beta, primary,
        in-gaia-source family; the merge bounds of the noise groups), fainter first."""
        cand = []
        for g2 in range(self.n_groups):
            if g2 == g:
                dgb = 0
            elif self.pos[g2, 0] == self.pos[g, 0] and self.pos[g, 0] >= 0:
                dgb = int(self.pos[g2, 1] - self.pos[g, 1])
                if abs(dgb) > self.max_bins:
                    continue
            else:
                continue
            for dvc in (-1, 0, 1):
                v2 = vc + dvc
                if 0 <= v2 < len(self.edges) and (g2, v2) != (g, vc):
                    cand.append(((abs(dvc), abs(dgb), dgb < 0, dvc < 0), g2, v2))
        cand.sort()
        return [(g2, v2) for _, g2, v2 in cand]

    def _cell(self, d, g, vc):
        """(hist, top, N, bits) of the cell a score of (d, g, vc) is normalised against.
        A cell with N >= ``min_cell`` is used as it is. A smaller one pools with its
        neighbours (``_neighbours``) one at a time until the pool reaches ``min_cell``
        (bit ``NORM_MERGED``); if it never does, the cell stays alone and its scores get
        ``NORM_UNNORMALISED`` (excluded from candidate ranking)."""
        h = self.hist[d, g, vc]
        n = int(h.sum(dtype=np.int64))
        top = self.tops.get((d, g, vc))
        if n >= self.min_cell:
            return h, top, n, 0
        keys = [(g, vc)]
        tot = n
        for g2, v2 in self._neighbours(g, vc):
            n2 = int(self.hist[d, g2, v2].sum(dtype=np.int64))
            if n2:
                keys.append((g2, v2))
                tot += n2
                if tot >= self.min_cell:
                    break
        if tot < self.min_cell:
            return h, top, n, NORM_UNNORMALISED
        hh = np.zeros(self.nbin + 2, np.int64)
        tops, thr = [], -np.inf
        for g2, v2 in keys:
            hk = self.hist[d, g2, v2]
            nk = int(hk.sum(dtype=np.int64))
            hh += hk
            tk = self.tops.get((d, g2, v2))
            if tk is not None and tk.size:
                tops.append(tk)
                if tk.size < nk:                 # truncated: exact only down to its end
                    thr = max(thr, float(tk[-1]))
        pt = np.sort(np.concatenate(tops))[::-1] if tops else np.empty(0)
        pt = pt[pt >= thr][:self.top]            # exact above its last entry (_count)
        return hh, pt, tot, NORM_MERGED

    def normalise(self, scores, gid, n_vis, noise_flag, **kw):
        """-log10 tail fraction for raw scores (n, n_det) and their status (n, n_det)
        int32; value NaN and status 0 where the score is undefined (NaN raw score or
        fewer visits than the first class edge).

        ``noise_flag`` (no default; 0 = none) is the S2 ``source_noise`` flag, one value
        or one per source. Status bits: ``NORM_BEYOND`` (1) the score lies beyond the
        largest score of its cell, the value is extrapolated (at most ``max_extra``
        decades above log10(N + 1)) and needs surrogate calibration; ``NORM_MERGED`` (2)
        the cell was below ``min_cell`` and was pooled with neighbouring cells;
        ``NORM_UNNORMALISED`` (4) no pool reached ``min_cell``: the value is the cell's
        own rank (NaN for an empty cell) and must not be ranked; ``NORM_FALLBACK`` (8) and
        ``NORM_SMALLGROUP`` (16) the source's noise model is borrowed / from an undersized
        group. ``EXCLUDE_BITS`` marks rows that ``rank_candidates`` refuses."""
        scores = np.asarray(scores, np.float64)
        gid = np.asarray(gid, np.int64)
        if np.any(gid < 0):
            raise ValueError("score of a source without a noise-model group")
        nf = np.broadcast_to(np.asarray(noise_flag, np.int32), gid.shape)
        vc = visit_class(n_vis, self.edges)
        out = np.full(scores.shape, np.nan)
        status = np.zeros(scores.shape, np.int32)
        for d in range(len(self.names)):
            cells = {}
            for i in np.flatnonzero(np.isfinite(scores[:, d]) & (vc >= 0)):
                key = (int(gid[i]), int(vc[i]))
                if key not in cells:
                    cells[key] = self._cell(d, *key)
                h, top, n, bits = cells[key]
                v, b = self._log10_cell(h, top, n, scores[i, d], **kw)
                out[i, d] = -v
                status[i, d] = bits | (NORM_BEYOND if b else 0) | ((int(nf[i]) & 3) << 3)
        return out, status

    def normalise_loo(self, scores, gid, n_vis, noise_flag, file_key, parts, **kw):
        """``normalise`` against the merge of all ``parts`` except the one of ``file_key``
        (the file the scored sources come from); small or emptied cells merge or are
        flagged there."""
        return self.without(file_key, parts).normalise(scores, gid, n_vis, noise_flag, **kw)

    def loo_shift(self, parts, levels=(3.0, 4.0), min_above=10, **kw):
        """Per (detector, group, class): max over files of |normalised(full) -
        normalised(without file)| at the raw scores where the full tail reaches ``levels``.
        A level is probed only where at least ``min_above`` scores reach it (nearer the
        maximum a leave-out moves the probe beyond the remaining data, and the shift
        measures extrapolation, not the file). Dict key -> shift (NaN where no level is
        probed)."""
        probes = {}
        for (d, g, vc), top in self.tops.items():
            n = int(self.hist[d, g, vc].sum(dtype=np.int64))
            for lev in levels:
                r = int(np.floor((n + 1) * 10 ** -lev)) - 1
                if min_above - 1 <= r < top.size:
                    s = float(top[r])
                    probes.setdefault((d, g, vc), []).append(
                        (s, -self.log10_tail(d, g, vc, s, **kw)))
        out = {kk: np.nan for kk in self.tops}
        for p in parts:                       # one leave-out in memory at a time
            o = self.without(p.file_key, parts)
            for (d, g, vc), pr in probes.items():
                if o.hist[d, g, vc].sum(dtype=np.int64) == 0:
                    continue
                for s, full in pr:
                    x = abs(full + o.log10_tail(d, g, vc, s, **kw))
                    sh = out[(d, g, vc)]
                    out[(d, g, vc)] = x if not np.isfinite(sh) else max(sh, x)
            del o
        return out
