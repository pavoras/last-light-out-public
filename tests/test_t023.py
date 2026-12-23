"""Tests of T023 (src/lastlightout/t023.py, scripts/t023_labels.py) on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from test_t016 import CURVE, Q, RULE, TCFG, W, small, stars
from test_t021 import hosts as old_hosts, simulated

import t021_vetoes as Y  # noqa: E402
import t023_labels as N  # noqa: E402
from lastlightout import t021 as Z, t023 as V  # noqa: E402

CFG = {**N.load_config(), "depths_mag": [.3], "durations_d": [600.0], "centres": 4}


def bright(bands, share, seed=9):
    """The band visits, a share of them 0.3-1 mag too bright."""
    rng = np.random.default_rng(seed)
    return [np.array([m - (rng.random(m.size) < share) * rng.uniform(.3, 1., m.size), e, n]) for m, e, n in bands]


def test_bright_outliers_do_not_make_a_grey_dim_a_jump():
    s, run, bands = simulated(1., 4000, 60, 8, 1., .8)
    bands = bright(bands, .05)
    old, new = (lib.colour(s, run, bands, 3, RULE.cn)[1] for lib in (Z, V))
    assert (old < .5).mean() > .02 and (new < .5).mean() < .003


def test_formula_of_the_review():
    """Outliers with small errors of their own: the typical error gives them no extra weight."""
    s, run, bands = simulated(1., 4000, 60, 8, 1., .8)
    hit = [np.random.default_rng(i).random(b.shape[1]) < .07 for i, b in enumerate(bands)]
    bad = [np.array([m - .6 * h, e * np.where(h, .5, 1), n]) for (m, e, n), h in zip(bands, hit)]
    a, b = ((V.colour(s, run, bad, 3, RULE.cn, typical=q)[1] < .5).mean() for q in (False, True))
    assert b < .005 and b <= a
    s, run, bands = simulated(0., 2000, 60, 8, 1., .8)
    assert (V.colour(s, run, bright(bands, .05), 3, RULE.cn, typical=True)[1] < .5).mean() > .95


def test_a_jump_in_g_alone_is_seen():
    for share in (0., .05):
        s, run, bands = simulated(0., 2000, 60, 8, 1., .8)
        assert (V.colour(s, run, bright(bands, share), 3, RULE.cn)[1] < .5).mean() > .97


@pytest.mark.parametrize("nv,k,scatter,share", [(60, 8, 1., .8), (60, 8, 2.5, .8), (32, 4, 2.5, .5)])
def test_bound_and_error(nv, k, scatter, share):
    s, run, bands = simulated(.5, 6000, nv, k, scatter, share)
    c, bound, visits = V.colour(s, run, bands, 3, RULE.cn)
    ok = np.isfinite(bound)
    assert ok.mean() > .7 and (bound[ok] >= .5).mean() > .94 and abs(np.median(c[ok]) - .5) < .03
    r = V._colour(*s, *(run[q] for q in ("level", "s", "t_first", "t_last")), tuple(tuple(np.ascontiguousarray(a) for a in b) for b in bands), 3, RULE.cn)
    if nv == 60:                                            # stated error against the true scatter
        assert .9 < np.median(r[ok, 1]) / (1.4826 * np.median(np.abs(c[ok] - .5))) < 1.25


def test_missing_bands_and_visits_without_depth():
    s, run, bands = simulated(0., 3, 60, 8, 1., 1.)
    inside = (s[1] >= 150) & (s[1] <= 360)
    x = s[2].copy()
    x[np.flatnonzero(inside)[2::8]] = 17.                   # a normal visit inside the run: no weight
    c, bound, n = V.colour((s[0], s[1], x, s[3]), run, bands, 3, RULE.cn)
    assert np.isfinite(bound).all() and (n == 16).all() and (np.abs(c) < .5).all()
    for b in bands:
        b[:, inside] = np.nan
    c, bound, n = V.colour(s, run, bands, 3, RULE.cn)
    assert np.isnan(bound).all() and (n == 0).all() and not (bound < .5).any()


def test_a_long_box_is_not_shared():
    off, v = stars(1, nv=60, noise=.3)
    t = v["t"]
    a = t[20] - 1
    series = W.plant(off, t, v["g"], v["eg"], v["ntr"], np.array([np.median(v["g"])]), Q.TABLE, W.EDGES, np.array([0]), np.array([a]),
                     np.array([t[52] - a]), np.array([.3]), 0, *CURVE, 5.)
    run, merged = W.described(*series, Q.TABLE, TCFG, RULE, 4)
    refs = np.ones(60, bool), np.zeros(60, bool), np.full(60, .02)          # small shift of the reference stars
    assert run["L"][0] > 5 and run["median"][0] - run["level"][0] > .2
    assert Z.shared_visits(merged, run, run["median"], refs, RULE, .25).any()
    assert not V.shared_visits(merged, run, refs, RULE, .25).any()
    refs = refs[0], refs[1], np.full(60, .2)                                 # as deep as most of the dim
    assert V.shared_visits(merged, run, refs, RULE, .25).sum() > 25


def test_neighbour_cut():
    cut = CFG["neighbour_cut"]
    s = 1 / 3600
    d = 60.
    args = np.array([359.9999, 10., 20., 30., 40.]), np.full(5, d), np.full(5, 17.), np.arange(5)
    n_ra = np.r_[args[0], (359.9999 + 2 * s / .5) % 360, 10 + 4 * s / .5, 20 + 4 * s / .5, 30 + 6 * s / .5, 40 + 4 * s / .5]
    n_g = np.r_[args[2], 20.5, 17.9, 18.1, 12., np.nan]
    got = V.near(*args, n_ra, np.full(10, d), n_g, np.arange(10), cut)
    assert got.tolist() == [True, True, False, False, False]


def test_draw():
    d = pd.DataFrame({"source_id": np.arange(100) * 7, "ruwe": np.where(np.arange(100) % 10 == 0, np.nan, 1.), "ruwe_given": np.arange(100) % 10 > 0})
    used = d.source_id[1:30]
    a = N.chosen(d, used, {**CFG, "n_draw": 20})
    assert len(a) == 20 and a.ruwe_given.all() and not a.source_id.isin(used).any() and a.source_id.is_monotonic_increasing
    assert set(a.source_id) <= set(N.chosen(d.iloc[::-1], used, {**CFG, "n_draw": 21}).source_id)


def test_counts_equal_t021():
    H, bands = old_hosts()
    c16, n = small(), H["off"][-1]
    pick = Y.picked(CFG, c16)
    refs = np.ones(n, bool), np.arange(n) < 160, np.zeros(n), np.full(n, 30)
    A = Y.plant(H, bands, refs, pick, {**Y.load_config(), **{k: CFG[k] for k in ("depths_mag", "durations_d")}}, c16, TCFG, log=lambda s: None)
    C = N.plant(H, bands, refs, CFG, c16, TCFG, log=lambda s: None)
    m, at = len(pick), N.LABELS.index
    assert N.cells(CFG, c16)[m:] == [("gaussian", .3, 600.)] and C["recovered"][:, m].sum() > 0
    for k in ("trials", "hits", "recovered"):
        assert np.array_equal(C[k][:, :m], A[k])
    for i, k in enumerate(CFG["band_over_g"]):
        assert np.array_equal(C["labels"][:, :m, ..., at(f"colour_mean_{k}")], A["colour"][..., i])
    assert np.array_equal(C["labels"][:, :m, ..., at("shared_median")], A["any_shared"])
    R = C["recovered"][1:].sum()
    lab = {k: C["labels"][1:, ..., i].sum() / R for i, k in enumerate(N.LABELS)}
    assert lab["colour_median_grey"] == 0 == lab["colour_median_dust"] and lab["colour_median_jump"] > .9
    assert C["labels"][0, ..., at("colour_median_jump")].sum() == 0
    assert np.array_equal(C["labels"][:2, ..., at("shared_level")], C["recovered"][:2]) and C["labels"][2:, ..., at("shared_level")].sum() == 0
    w = W.resample(6, 6, 50, "b")
    rows = N.table(C, H["first"], w, CFG, c16)
    assert len(rows) == len(N.LABELS) * 3 * 2 * 3
    s = N.shares(C, H["first"], w, CFG, c16)
    d = N.compare(s, s, "x", ("shape", "depth_mag", "duration_d", "convention", "level", "rule"))
    assert len(d) == 3 * 2 * 3 * 2 and all(r["difference"] == 0 for r in d)


def test_conditions():
    def row(label, share, **k):
        return {"label": label, "shape": "box", "depth_mag": .3, "duration_d": 300., "convention": "all_starts", "level": 5., "recovered": 9,
                "share": share, "low": 0., "high": 1., **k}
    good = [row("colour_median_grey", .01), row("colour_median_dust", .002), row("colour_median_jump", .9), row("shared_level", .03),
            row("colour_typical_grey", .001), row("colour_typical_jump", .95),
            row("shared_level", .5, shape="gaussian"), row("shared_level", .5, level=3.), row("colour_mean_grey", .5)]
    k = N.conditions(good, CFG)
    assert k["colour_label_explains_a_star"] == "yes" == k["shared_label_explains_a_star"]
    k = N.conditions([*good, row("colour_median_dust", .011, shape="fast_fall"), row("shared_level", .031)], CFG)
    assert k["colour_label_explains_a_star"] == "no" == k["shared_label_explains_a_star"] and k["colour_on_jumps"]["met"] == "yes"
    assert k["colour_label_with_review_formula"] == "yes"
    assert len(k["colour_on_grey_and_dust"]["failing"]) == 1
