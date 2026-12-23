"""T023: colour of a run and shared epochs as labels, repaired after the review of T021.

Colour. c is the weighted median of (depth in the band / depth in G) over all BP and RP visits of the
run, first to last faint visit. Depths as in ``t021``: G from the level of the run, a band from the
median of its visits outside the run. The weight is |depth in G| / error in the band, so that c is
the slope with the least sum of absolute deviations in units of the errors: a visit without a
depth in G has no weight, and few visits far off do not move c. BP and RP have such visits, too
bright, in 5-7 % of all cases.

Error of c: that of a weighted mean of the same visits (weights 1 / variance) with the noise in the band and in G,
times sqrt(pi / 2) for the median; plus the error of the level of each band, itself a median. The
errors in the band are multiplied by the scatter outside the run, 1 at least, and the bound uses
Student's t, both as in ``t021``.

``typical``: the weight uses the typical error of the band outside the run, scaled with the transits of
the visit, as ``t021`` does, not the error of the visit itself. Visits that are too bright have smaller errors of
their own and so too much weight. This is the formula tested in the review of T021. It was added after the first
run of T023 on the new stars, which used the errors of the visits; both are reported.

Shared epochs. As in ``t021``, but the shift of the reference stars is compared with the depth of the
visit below the level outside the run. The median of the whole series is moved by a long dim.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import stats

from . import t021 as Z
from .detect_kernels import _cn_of

_NB = dict(cache=True, error_model="numpy")


@njit(**_NB)
def _colour(off, t, x, p, level, s, first, last, bands, least, cn, typical=False):
    """(c, its error, degrees of freedom, band visits in the run) per series; NaN without a band."""
    N = off.size - 1
    out = np.full((N, 4), np.nan)
    for i in range(N):
        if not np.isfinite(level[i]):
            continue
        a, b = off[i], off[i + 1]
        T, g = t[a:b], x[a:b] - level[i]
        r, w = np.empty(2 * (b - a)), np.empty(2 * (b - a))
        k, visits, pull = 0, 0, np.zeros(b - a)         # pull: change of c per change of G at a visit, times c
        own, base2 = np.zeros(2), np.zeros(2)
        free = np.ones(2)
        for j, (M, E, K) in enumerate(bands):
            m, e, n = M[a:b], E[a:b], K[a:b]
            ok = np.isfinite(m)
            inside = ok & (T >= first[i]) & (T <= last[i])
            outside = ok & ((T < first[i]) | (T > last[i]))
            o = outside.sum()
            visits += inside.sum()
            if inside.sum() == 0 or o < least:
                continue
            base = np.median(m[outside])
            f = max(1.0, 1.4826 * np.median(np.abs(m[outside] - base) / e[outside]) / _cn_of(cn, o))
            u = np.median(n[outside] * e[outside] ** 2)
            shift = 0.0
            for v in np.flatnonzero(inside):
                if g[v] == 0:
                    continue
                err = np.sqrt(u / n[v]) if typical else e[v]
                r[k], w[k] = (m[v] - base) / g[v], np.abs(g[v]) / (f * err)
                own[j] += (w[k] * e[v] / err) ** 2
                shift += w[k] ** 2 / g[v]
                pull[v] += w[k] ** 2 / g[v]
                k += 1
            base2[j] = shift**2 * 0.5 * np.pi * np.median(e[outside] ** 2) * f**2 / o
            free[j] = Z.MAD_EFFICIENCY * (o - 1)
        out[i, 3] = visits
        W = own.sum()
        if not W > 0:
            continue
        order, acc = np.argsort(r[:k]), 0.0
        half, c = w[:k].sum() / 2, 0.0
        for q in order:
            acc += w[q]
            c = r[q]
            if acc >= half:
                break
        var = (0.5 * np.pi * own + base2) / W**2
        low = (var**2 / free).sum()
        in_g = 0.5 * np.pi * (c * s[i]) ** 2 * (pull**2 * p[a:b] ** 2).sum() / W**2
        out[i, 0], out[i, 1], out[i, 2] = c, np.sqrt(var.sum() + in_g), var.sum() ** 2 / low
    return out


def colour(series, run, bands, least, cn, conf=0.95, typical=False):
    """(c, upper bound, band visits in the run); arguments as for ``t021.colour``."""
    bands = tuple(tuple(np.ascontiguousarray(a, float) for a in b) for b in bands)
    r = _colour(*series, *(run[k] for k in ("level", "s", "t_first", "t_last")), bands, least, cn, typical)
    return r[:, 0], r[:, 0] + stats.t.ppf(conf, r[:, 2]) * r[:, 1], np.nan_to_num(r[:, 3]).astype(int)


def shared_visits(series, run, refs, rule, shift_share):
    """Mask of the shared faint visits as in ``t021``, depths from the level outside the run."""
    return Z.shared_visits(series, run, run["level"], refs, rule, shift_share)


def near(ra, dec, g, sid, n_ra, n_dec, n_g, n_sid, cut):
    """Mask of the stars that the neighbour cut (a) of T018 removes."""
    out = np.zeros(len(ra), bool)
    n_g = np.where(np.isnan(n_g), cut["no_g"], n_g)
    for i in range(len(ra)):
        dx = (n_ra - ra[i] + 180) % 360 - 180
        r = 3600 * np.hypot(dx * np.cos(np.radians(dec[i])), n_dec - dec[i])
        k = (r < cut["bright_within_arcsec"]) & (n_sid != sid[i])
        out[i] = ((r[k] < cut["any_within_arcsec"]) | (n_g[k] < g[i] + cut["dg"])).any()
    return out
