"""Tests of T021 (src/lastlightout/t021.py, scripts/t021_vetoes.py) on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from test_t016 import CURVE, Q, RULE, TCFG, W, meds, small, stars

import t021_vetoes as Y  # noqa: E402
from lastlightout import t021 as Z  # noqa: E402

CFG = {**Y.load_config(), "depths_mag": [.3], "durations_d": [600.0]}


def test_two_minima_and_scatter():
    f = lambda u: W._profile(W.TWO_MINIMA, u, .4)               # noqa: E731
    assert [f(u) for u in (0., .05, .275, .5, .55, 1.)] == pytest.approx([0, .4, .3, .2, .4, 0])
    off, v = stars(1, noise=0.)
    args = (off, v["t"], v["g"], v["eg"], v["ntr"], meds(off, v["g"]), Q.TABLE, W.EDGES, np.array([0]), np.array([2000.]),
            np.array([600.]), np.array([.3]), 0, *CURVE, 5.0)
    a, b = W.plant(*args), W.plant(*args, np.linspace(0, 1, 60))
    inside = (v["t"] >= 2000) & (v["t"] <= 2600)
    assert np.allclose((b[2] - v["g"])[inside], .3 * np.linspace(0, 1, 60)[inside]) and np.array_equal(a[2][~inside], b[2][~inside])
    assert np.array_equal(W.plant(*args, np.ones(60))[2], a[2])


def simulated(c, n_star, nv, k, true_scatter, share, seed=3, depth=.3):
    """Series with a run of k visits at depth ``depth`` in G and c times that in the bands."""
    rng = np.random.default_rng(seed)
    N, t = n_star * nv, np.tile(np.arange(nv) * 30., n_star)
    dim = np.tile((np.arange(nv) >= 5) & (np.arange(nv) < 5 + k), n_star)
    p = np.full(N, .01)
    x = 17 + depth * dim + p * rng.standard_normal(N)
    bands = []
    for e0 in (.08, .04):
        n = rng.integers(1, 4, N).astype(float)
        e = e0 / np.sqrt(n) * rng.uniform(.8, 1.2, N)
        m = 17.5 + c * depth * dim + true_scatter * e * rng.standard_normal(N)
        bands.append(np.where(rng.random(N) < share, [m, e, n], np.nan))
    run = {"level": np.full(n_star, 17.), "s": np.ones(n_star), "t_first": np.full(n_star, 150.), "t_last": np.full(n_star, 120. + 30 * k)}
    return (np.arange(n_star + 1) * nv, t, x, p), run, bands


@pytest.mark.parametrize("nv,k,scatter,share", [(60, 8, 1., .8), (60, 8, 2.5, .8), (32, 4, 2.5, .5), (20, 5, 2.5, .4)])
def test_bound_holds_at_half_the_depth(nv, k, scatter, share):
    c, bound, visits = Z.colour(*simulated(.5, 4000, nv, k, scatter, share), 3, RULE.cn)
    ok = np.isfinite(bound)
    assert ok.mean() > .7 and (bound[ok] >= .5).mean() > .95 - 3 * np.sqrt(.05 * .95 / ok.sum())
    assert abs(np.median(c[ok]) - .5) < .03
    assert np.isnan(bound[visits == 0]).all()


def test_colour_separates_and_leaves_missing_bands_alone():
    for c, low, high in ((0., .97, 1.), (1., 0., .01)):
        bound = Z.colour(*simulated(c, 500, 60, 8, 1.5, .8), 3, RULE.cn)[1]
        assert low <= (bound < .5).mean() <= high
    series, run, bands = simulated(0., 3, 60, 8, 1., 1.)
    inside = (series[1] >= 150) & (series[1] <= 360)
    bands[0][:, inside] = np.nan
    _, one, n = Z.colour(series, run, bands, 3, RULE.cn)
    bands[1][:, inside] = np.nan
    _, none, m = Z.colour(series, run, bands, 3, RULE.cn)
    assert np.isfinite(one).all() and (n == 8).all() and np.isnan(none).all() and (m == 0).all() and not (none < .5).any()


def test_shared_visits_depend_on_the_planted_depth():
    series = np.array([0, 4]), np.arange(4.), np.array([17., 17.3, 17.3, 17.]), np.full(4, .01)
    run, ok = {"level": np.array([17.]), "s": np.ones(1)}, np.ones(4, bool)

    def drop(testable, many, shift):
        return Z.shared_visits(series, run, np.array([17.]), (testable, many, np.full(4, shift)), RULE, .25).tolist()
    assert drop(ok, ~ok, .08) == [False, True, True, False]     # 0.08 above a quarter of 0.3 mag
    assert drop(ok, ~ok, .07) == [False] * 4 and drop(~ok, ok, 1.) == [False] * 4
    assert drop(ok, ok, 0.) == [False, True, True, False]


def hosts():
    off, v = stars(6, nv=80, noise=.5)
    med = meds(off, v["g"])
    H = {"rows": pd.DataFrame({"source_id": np.arange(6), "g": med}), "first": np.ones(6, bool), "off": off, "series": v,
         "curve": CURVE, "table": Q.TABLE, "rule": RULE}
    rng, bands = np.random.default_rng(5), {}
    for b in Y.BANDS:
        i = np.flatnonzero((rng.random(480) < .7) & (np.arange(480) >= 80))        # star 0 has no band
        o, e = np.searchsorted(i, off), np.full(i.size, .02)
        m = 17.5 + .02 * rng.standard_normal(i.size)
        bands[b] = {"off": o, "index": i, "t": v["t"][i], "m": m, "e": e, "n": np.full(i.size, 2), "scale": np.ones(6),
                    "med": np.r_[np.nan, meds(o[1:], m)], "curve": CURVE}
    return H, bands


def test_band_visits_follow_the_dim():
    H, bands = hosts()
    h = np.array([0, 2, 5])
    o, j = Y.gather(H["off"], h)
    s, d = np.full(3, 2000.), np.full(3, 600.)
    got = Y.band_visits(bands["bp"], H["off"], h, o, s, d, np.full(3, .3), 0, 5.)
    flat = Y.band_visits(bands["bp"], H["off"], h, o, s, d, np.zeros(3), 0, 5.)
    t, inside = H["series"]["t"][j], (H["series"]["t"][j] >= 2000) & (H["series"]["t"][j] <= 2600)
    has = np.isin(j, bands["bp"]["index"])
    assert np.array_equal(np.isfinite(got[0]), has) and not has[:80].any() and t.size == 240
    assert np.allclose(got[0][has & ~inside], flat[0][has & ~inside])
    assert np.median((got[0] - flat[0])[has & inside]) == pytest.approx(.3, abs=.02)
    assert (got[1][has & inside] > flat[1][has & inside]).all() and np.nanmax(flat[0]) < 17.7


def test_counts_equal_t016_and_vetoes():
    H, bands = hosts()
    c16 = small()
    pick, n = Y.picked(CFG, c16), H["off"][-1]
    assert len(pick) == 2
    many = np.arange(n) < 160                                   # every visit of the stars 0 and 1 is shared
    refs = np.ones(n, bool), many, np.zeros(n), np.full(n, 30)
    C = Y.plant(H, bands, refs, pick, CFG, c16, TCFG, log=lambda s: None)
    full = W.inject(H["off"], H["series"], H["rows"].g.to_numpy(), np.arange(6), CURVE, Q.TABLE, c16, TCFG, RULE)
    assert np.array_equal(C["hits"], full["hits"][:, pick][..., 0]) and np.array_equal(C["trials"], full["trials"][:, pick])
    R = C["recovered"]
    assert R.sum() > 0 and np.array_equal(C["no_band"][0], R[0]) and C["colour"][0].sum() == 0
    grey, dust, jump = (C["colour"][1:, ..., i].sum() / R[1:].sum() for i in range(3))
    assert grey == 0 and dust == 0 and jump > .9
    assert np.array_equal(C["shared"][:2], R[:2]) and C["shared"][2:].sum() == 0
    more = Y.further(H, pick, CFG, c16, TCFG, log=lambda s: None)
    assert more.shape == (6, 3, 1, 2, 3) and 0 < more.sum()
    rows = Y.table(C, more, pick, H["first"], W.resample(60, 6, 50, "b"), CFG, c16)
    assert len(rows) == (2 * 7 + 3) * 2 * 3
    cfg = {**CFG, "condition": {**CFG["condition"], "duration_d": 600.}}
    k = Y.conditions(rows, 0, 13, cfg)
    assert k["colour"]["becomes_veto"] == "yes" and k["shared_epochs"]["use_met"] == "no" == k["shared_epochs"]["becomes_veto"]


def test_references_of_a_single_visit():
    from types import SimpleNamespace
    from lastlightout import epochindex
    ns, t = 40, np.array([0., 100., 200., 300., 400., 500., 600., 700., 800., 900.])
    dm = np.zeros((ns, 10))
    dm[1:, 4] = .3                                              # all references are faint at one time
    x = np.arange(ns) * 5
    off = np.arange(ns + 1) * 10
    ix = epochindex.build(off, np.tile(t, ns), dm.ravel(), dm.ravel() > .1, dm.ravel() < -.1, np.full(ns, 17.), x, x, np.zeros(ns, int))
    S = SimpleNamespace(t=np.tile(t, ns), index=ix, visits=lambda s: np.arange(10) + 10 * s)
    testable, many, shift, n = Z.references(S, 0, TCFG["shared"])
    assert testable.all() and np.flatnonzero(many).tolist() == [4] and shift[4] == pytest.approx(.3) and (n == 39).all()
    assert not Z.references(S, 0, {**TCFG["shared"], "min_references": 50})[0].any()
