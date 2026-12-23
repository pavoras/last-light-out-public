"""Tests of T020 (scripts/t020_gauss.py, Gaussian of lastlightout.t016) on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from test_t016 import CFG as C16, CURVE, Q, RULE, TCFG, W, meds, run, small, stars

import t020_gauss as Y  # noqa: E402

CFG = {**Y.load_config(), "full_widths_d": [300.0, 1000.0], "depths_mag": [0.11, 0.3], "centres": 8}


def planted(off, v, host, start, dur, depth, shape):
    n = len(host)
    return W.plant(off, v["t"], v["g"], v["eg"], v["ntr"], meds(off, v["g"]), Q.TABLE, W.EDGES, np.array(host), start,
                   np.full(n, dur), np.full(n, depth), shape, *CURVE, 5.0)


def test_gaussian_peak_width_and_flux():
    peak = 1 - 10 ** (-.4 * .3)
    flux = lambda u: 1 - 10 ** (-.4 * W._profile(W.GAUSSIAN, u, .3))      # noqa: E731
    assert W._profile(W.GAUSSIAN, .5, .3) == pytest.approx(.3)
    assert flux(0.) == pytest.approx(peak / 2) and flux(1.) == pytest.approx(peak / 2)
    sigma = 1 / np.sqrt(8 * np.log(2))                                     # in full widths
    for u in (-.7, .2, 1.4):
        assert flux(u) == pytest.approx(peak * np.exp(-.5 * ((u - .5) / sigma) ** 2))


def test_gaussian_in_a_series_is_not_cut_at_the_half_width():
    off, v = stars(1, nv=61, noise=0.)
    centre = v["t"][30]
    g = planted(off, v, [0], np.array([centre - 200]), 400., .3, W.GAUSSIAN)[2]
    x = (v["t"] - centre) / 400
    want = 1 - (1 - 10 ** -.12) * np.exp(-4 * np.log(2) * x**2)
    assert np.allclose(10 ** (-.4 * (g - v["g"])), want, atol=1e-9)
    assert g[30] - v["g"][30] == pytest.approx(.3) and (g - v["g"])[(abs(x) > .5) & (abs(x) < .8)].min() > .02


def test_t016_output_is_unchanged():
    """Values of the code before the Gaussian was added."""
    off, v = stars(4)
    for shape, g, e in ((0, 1986343.74543824, 602.9748232955835), (1, 1982345.3142330789, 590.0166242317152)):
        n = planted(off, v, np.repeat(np.arange(4), 2), np.linspace(1500, 3300, 8), 600., .3, shape)
        i = np.arange(n[2].size)
        assert (n[2] * i).sum() == pytest.approx(g, rel=1e-13) and (n[3] * i).sum() == pytest.approx(e, rel=1e-13)
    C = run(small(), off, v)
    assert W.SHAPES == ("box", "fast_fall") and len(W.cells(C16)) == 130
    assert np.allclose(C["trials"].sum((0, 1)), [2159.9221262467236, 740.])
    assert np.allclose(C["hits"][..., 0].sum((0, 1)), [[844.2018412969953] * 3, [325.] * 3])


def test_centres_and_counts():
    off, v = stars(4)
    v["g"][[60 + 3, 60 + 30, 60 + 56]] += .4                    # star 1: three faint visits of its own
    v["g"][120 + 20:120 + 30] += .4                             # star 2 has a dim of its own
    H = {"rows": pd.DataFrame({"source_id": np.arange(4), "g": meds(off, v["g"]), "bp_rp": [1., 1., 1., 2.]}), "off": off,
         "series": v, "curve": CURVE, "table": Q.TABLE, "rule": RULE}
    assert Y.quiet_sunlike(H["rows"], off, v["g"], CFG).tolist() == [True, True, True, False]
    span = Y.spans(off, v["t"])
    c = Y.centres("s", np.arange(4), span, 2, 8)
    part = (c - span[:, :1, None]) / np.diff(span)[:, :, None] * 8
    assert np.array_equal(np.floor(part), np.broadcast_to(np.arange(8), c.shape))
    C = Y.count(H, CFG, C16, TCFG, log=lambda s: None)
    hits, trials = C["hits"], C["trials"]
    assert C["before"][:, 0].tolist() == [False, False, True, False] and hits[2].sum() == 0
    assert (trials[..., 0] == 8).all() and (trials[..., 1] < 8).all()
    assert (hits[..., 0] <= hits[..., 1]).all() and (hits[:, :, 1] <= hits[:, :, 0]).all()
    assert hits[1, ..., 0].sum() < hits[1, ..., 1].sum() / 2 and hits[0, ..., 0].sum() > 0
    assert hits[:, [i for i, m in enumerate(Y.cells(CFG)) if m[0] != "gaussian"], ..., 2].sum() == 0
    rows = Y.table(C, {"a": np.arange(4) != 2}, W.resample(40, 4, 50, "b"), CFG, C16)
    assert len(rows) == 3 * 4 * 2 * 3
    n, lim = Y.limits(rows, {**CFG, "limit_depths_mag": [.3]}, .95)
    assert [round(x, 2) for x in n.values()] == [3.0, 4.74, 6.3, 7.75] and len(lim) == 3 * 2 * 3
    r = next(x for x in lim if x["share"] > 0)
    assert r["limit_per_million"]["0.66 million stars"]["0"]["limit"] == pytest.approx(2.9957 / .66 / r["share"], rel=1e-4)
