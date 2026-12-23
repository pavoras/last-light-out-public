"""Step 5: neighbours of the population stars, comparable stars, number expected from random order.

Neighbours. The archive joins every star with the sources of the same level-9 sky pixel (``source_id >> 41``).
Sources beyond the edge of that pixel are fetched by level-12 pixel (``source_id >> 35``) for the stars whose
circle of ``MARGIN`` crosses it.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import hpx

MARGIN = 6.0                # arcsec; the largest radius is 5, and an id can belong to a slightly older position
JOIN, FINE = 41, 35         # bits of the source id below a pixel of level 9, 12


# ------------------------------------------------------------------ neighbours
def beyond(sid, ra, dec, margin=MARGIN):
    """(index of the star, level-12 pixel) of all pixels that the circle around a star touches outside its own
    level-9 pixel, each pair once."""
    t = np.radians(np.arange(0, 360, 15))
    r = np.r_[0, np.full(t.size, margin), np.full(t.size, margin / 2)] / 3600
    t = np.r_[0, t, t]
    a = (ra[:, None] + r * np.cos(t) / np.cos(np.radians(dec))[:, None]) % 360
    d = np.clip(dec[:, None] + r * np.sin(t), -90, 90)
    px = np.asarray(hpx.ang2pix_nest_numpy(4096, a.ravel(), d.ravel()), np.int64)
    star = np.repeat(np.arange(len(ra)), t.size)
    out = px >> (JOIN - FINE) != np.asarray(sid)[star] >> JOIN
    pairs = np.unique(np.c_[star[out], px[out]], axis=0)
    return pairs[:, 0], pairs[:, 1]


def distance(ra, dec, ra2, dec2):
    """Distance in arcsec of close pairs."""
    dx = (ra2 - ra + 180) % 360 - 180
    return 3600 * np.hypot(dx * np.cos(np.radians(dec)), dec2 - dec)


def flags(n_stars, g_star, star, dist, g, cfg):
    """(neighbour cut, any source within the larger radius) per star; ``star``: index of the star of each pair."""
    g = np.where(np.isnan(g), cfg["g_missing"], g)
    far = dist < cfg["far_arcsec"]
    cut, any_ = np.zeros(n_stars, bool), np.zeros(n_stars, bool)
    cut[star[(dist < cfg["near_arcsec"]) | far & (g < g_star[star] + cfg["delta_mag"])]] = True
    any_[star[far]] = True
    return cut, any_


# ------------------------------------------------------------------ comparable stars
def scatter_outside(off, t, x, first, last):
    """Robust scatter (mag) of the visits outside [first, last]; without a run (NaN) of all visits."""
    out = np.empty(off.size - 1)
    for s in range(out.size):
        a, b = off[s], off[s + 1]
        v = x[a:b][~((t[a:b] >= first[s]) & (t[a:b] <= last[s]))]
        out[s] = 1.4826 * np.median(np.abs(v - np.median(v)))
    return out


def galactic_latitude(ra, dec):
    """Degrees, from ICRS (pole at 192.85948, 27.12825)."""
    r, d, p = np.radians(ra - 192.85948), np.radians(dec), np.radians(27.12825)
    return np.degrees(np.arcsin(np.clip(np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(r), -1, 1)))


def extinction(parallax_mas, b_deg, per_kpc, height=0.1):
    """V extinction of a dust layer with exponential height (kpc), Sun in the mid-plane (as in T017)."""
    d, sb = 1 / parallax_mas, np.maximum(np.abs(np.sin(np.radians(b_deg))), 1e-4)
    return per_kpc * height / sb * (1 - np.exp(-d * sb / height))


def comparable(d, cfg):
    """{case of dust: mask} of the stars like those of the published limit; ``d``: bp_rp, parallax, ra, dec,
    scatter_out, any_5arcsec, ruwe_given."""
    base = d.ruwe_given.to_numpy() & ~d.any_5arcsec.to_numpy() & (d.scatter_out.to_numpy() <= cfg["max_scatter_mag"])
    b, (lo, hi) = galactic_latitude(d.ra.to_numpy(), d.dec.to_numpy()), cfg["bp_rp"]
    out = {}
    for name, k in cfg["av_per_kpc"].items():
        c = d.bp_rp.to_numpy() - cfg["reddening_per_av"] * extinction(d.parallax.to_numpy(), b, k)
        out[name] = base & (c >= lo) & (c <= hi)
    return out


# ------------------------------------------------------------------ noise widths
def robust_scatter(off, x):
    """1.4826 times the median absolute deviation of the finite values of each star."""
    out = np.full(off.size - 1, np.nan)
    for s in range(out.size):
        v = x[off[s]:off[s + 1]]
        v = v[np.isfinite(v)]
        if v.size:
            out[s] = 1.4826 * np.median(np.abs(v - np.median(v)))
    return out


def by_class(d, columns, values, quantiles, least):
    """{class: {"stars": n, value: quantiles}}; a class with fewer than ``least`` stars has its number only."""
    out = {}
    for key, g in d.groupby(columns, sort=True):
        row = out[" ".join(f"{c}={k}" for c, k in zip(columns, key))] = {"stars": len(g)}
        if len(g) >= least:
            row.update({v: [float(q) for q in np.quantile(g[v].to_numpy(), quantiles)] for v in values})
    return out


def against(new, old, values, middle):
    """{class: {value: ratio of the medians}} of the classes with quantiles in both."""
    return {k: {v: r[v][middle] / old[k][v][middle] for v in values} for k, r in new.items()
            if k in old and all(v in r and v in old[k] for v in values)}


# ------------------------------------------------------------------ expected number
def expected(hits, orders, many, draws, rng, conf=0.95):
    """Expected number of selected stars if the residuals of every star were in random order.

    ``many``: stars that were all put in random order; of the others those with ``orders`` > 0 are a sample,
    and their mean share stands for all. Interval: resampling of the stars (Poisson weights of mean 1).
    ``others_high``: upper limit of the part of the others from the exact Poisson interval of their series,
    which holds without a single selected one."""
    a, rest = (1 - conf) / 2, ~many
    sampled = rest & (orders > 0)
    if (orders[many] == 0).any() or rest.any() and not sampled.any():
        raise ValueError("stars without a random order")
    scale = rest.sum() / sampled.sum() if rest.any() else 0.0
    share = np.zeros(hits.size)
    share[orders > 0] = hits[orders > 0] / orders[orders > 0]
    w = np.where(many, 1.0, np.where(sampled, scale, 0.0)) * share
    own, series = w[w > 0], int(orders[sampled].sum())
    out = {"stars": int(hits.size), "stars_all_in_random_order": int(many.sum()), "others_sampled": int(sampled.sum()),
           "series": int(orders.sum()), "expected": float(w.sum()), "from_others": float(w[rest].sum()),
           "others_high": float(rest.sum() * stats.gamma.ppf(1 - a, int(hits[sampled].sum()) + 1) / series) if series else 0.0}
    if own.size:
        lo, hi = np.quantile(rng.poisson(1.0, (draws, own.size)) @ own, [a, 1 - a])
        out.update(low=float(lo), high=float(hi))
    out["per_million"] = 1e6 * out["expected"] / hits.size if hits.size else None
    return out
