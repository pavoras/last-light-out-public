"""Tests of T016 (src/lastlightout/t016.py, scripts/t016_forecast.py) on synthetic data only."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import s2_batch as B  # noqa: E402
import t013 as X13  # noqa: E402
import t015_runs as X15  # noqa: E402
import t016_forecast as X  # noqa: E402
import test_s2p1 as S1  # noqa: E402
import test_t012 as Q  # noqa: E402
from lastlightout import archive, runstat as RS, t012 as T, t015 as V, t016 as W  # noqa: E402

CFG, TCFG, RULE = X.load_config(), X13.load_config(), RS.load_rule(X15.RULE)
WIN = CFG["data_window_d"]
CURVE = np.array([[14.0, 19.0], [-3.0, -1.75]])         # 0.25 dex per mag


def stars(ns, nv=60, g0=17.2, err=.005, noise=1.0, seed=1, ntr=2):
    """Series over the whole window: noise in units of the predicted width."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(*WIN, (ns, nv)), 1).ravel()
    s, r = Q.TABLE[np.searchsorted(W.EDGES, g0, side="right") - 1]
    z = noise * rng.standard_normal(ns * nv)
    g = g0 - 2.5 * np.log10(1 - z * s * err * np.sqrt(1 + ntr * r**2) / T.A_MAG)
    return np.arange(ns + 1) * nv, {"t": t, "g": g, "eg": np.full(t.size, err), "ntr": np.full(t.size, ntr)}


def meds(off, g):
    return np.array([np.median(g[a:b]) for a, b in zip(off, off[1:])])


def widths(off, v, med):
    """Residual in predicted widths against ``med``, relative flux."""
    n = np.diff(off)
    F = 10 ** (-.4 * (v["g"] - np.repeat(med, n)))
    st = np.repeat([T._weighted_median((v["eg"] * F * np.sqrt(v["ntr"]))[a:b], v["ntr"][a:b].astype(float))
                    for a, b in zip(off, off[1:])], n)
    return F, st


# ------------------------------------------------------------------ sample
def test_hash_sample_is_uniform_and_does_not_depend_on_the_file():
    sid = np.arange(10**6, 10**6 + 40000)
    u = W.hashes("s", sid)
    assert stats.kstest(u, "uniform").pvalue > 1e-3 and np.array_equal(W.hashes("s", sid[100:200]), u[100:200])
    assert abs(np.corrcoef(u, W.hashes("t", sid))[0, 1]) < .03
    pick = np.argsort(u)[:4000]
    assert stats.kstest(pick / sid.size, "uniform").pvalue > 1e-3


def test_series_are_those_of_t015():
    dm = np.zeros((200, 40))
    dm[50, 10:16] = .3
    h, v = Q.make(dm, noise=.003)
    v["g_q"][3::40] = -32768                            # one visit without G per source
    R, H, c = V.survey(h, v, Q.TABLE, TCFG, X15.load_config(), RULE)
    col, n, s = W.series(h, v, Q.TABLE, TCFG, RULE)
    assert col["source_id"].size == c["stars"] == 200 and (n == 39).all() and s["t"].size == 200 * 39
    off = np.r_[0, np.cumsum(n)]
    L, first, last, depth, dur, med = W.runs(off, s["t"], s["g"], s["eg"], s["ntr"], Q.TABLE, TCFG, RULE, 4)
    assert np.flatnonzero(np.isfinite(L)).tolist() == [50] and L[50] == R["L_k4"][0]
    assert depth[50] == R["depth_k4"][0] and dur[50] == R["duration_k4"][0]
    assert np.array_equal(med, meds(off, s["g"]))
    # the selection of sources before decoding changes nothing
    keep = np.arange(200) % 7 == 1
    c2, n2, s2 = W.series(*B.subset_v(h, v, keep), Q.TABLE, TCFG, RULE)
    assert np.array_equal(c2["g"], col["g"][keep]) and np.array_equal(s2["eg"], s["eg"][np.repeat(keep, n)])


# ------------------------------------------------------------------ planted dims
def test_error_curve_and_ratio():
    g = np.random.default_rng(2).uniform(14.5, 19, 6000)
    e = 10 ** (-3 + .1 * (g - 14.5) + .02 * (g - 14.5) ** 2)
    c = W.error_curve(g, e, .5)
    q = [W.error_ratio(c, x, .5) for x in (15., 17, 18.8)]
    want = 10 ** (.05 + .02 * (np.array([1., 3, 4.8]) ** 2 - np.array([.5, 2.5, 4.3]) ** 2))
    assert np.allclose(q, want, rtol=.04) and np.allclose(W.error_ratio(CURVE, 18.9, .4), 10**.1)
    with pytest.raises(ValueError, match="too few"):
        W.error_curve(np.full(50, 17.2), np.ones(50), .5)


def test_plant_keeps_residuals_in_predicted_widths():
    off, v = stars(3)
    v["g"][[5, 6]] += [-1.0, .8]                        # outliers, bright and faint
    med = meds(off, v["g"])
    host, one = np.array([0, 0, 2]), np.ones(3)
    s0, d = np.array([WIN[0] - 1, 2500., 2500.]), np.array([3000., 600, 600])
    q = 10 ** (.25 * .3)
    o, t, g, eg, ntr = W.plant(off, v["t"], v["g"], v["eg"], v["ntr"], med, Q.TABLE, W.EDGES,
                               host, s0, d, .3 * one, 0, *CURVE, 5.0)
    assert np.diff(o).tolist() == [60] * 3
    F, st = widths(off, v, med)
    s, r = Q.TABLE[2]
    f = 10 ** -.12
    for i, h in enumerate(host):
        a, b = slice(off[h], off[h + 1]), slice(o[i], o[i + 1])
        m = (v["t"][a] >= s0[i]) & (v["t"][a] <= s0[i] + d[i])
        assert np.array_equal(g[b][~m], v["g"][a][~m]) and np.array_equal(eg[b][~m], v["eg"][a][~m])
        F2 = 10 ** (-.4 * (g[b] - med[h]))
        w = s * np.hypot(v["eg"][a] * F[a], r * st[a])
        z = T.A_MAG * (1 - F[a]) / w
        w2 = s * np.hypot(eg[b] * F2, r * st[a])
        k = m & (abs(z) <= 5)
        assert k.sum() > 5 and np.allclose(T.A_MAG * (f - F2)[k] / w2[k], z[k], atol=1e-9)
        assert np.allclose((eg[b] * F2)[k], v["eg"][a][k] * F[a][k] * f * q)
        assert np.allclose(F2[m & (z < -5)], (f + F[a] - 1)[m & (z < -5)])
        assert np.allclose(F2[m & (z > 5)], (f * F[a])[m & (z > 5)])
    assert (abs(z) <= 5).all()                          # star 2 has none; star 0 covered both cases
    assert F[5] > 2 and F[6] < .6 and v["t"][6] < s0[0] + d[0]


def test_fast_fall_has_the_same_peak_and_duration():
    off, v = stars(1, noise=0.)
    s0, d = 2300., 1000.
    v["t"][30] = s0 + 100                               # one visit at the peak
    med = meds(off, v["g"])
    one = np.ones(1)
    g = W.plant(off, v["t"], v["g"], v["eg"], v["ntr"], med, Q.TABLE, W.EDGES, np.array([0]), s0 * one, d * one,
                .4 * one, W.SHAPES.index("fast_fall"), *CURVE, 5.0)[2]
    u = (v["t"] - s0) / d
    want = np.interp(u, [0, .1, 1], [0, .4, 0], left=0, right=0)
    assert np.allclose(g - med[0], want, atol=1e-9) and np.isclose((g - med[0]).max(), .4)


def test_faint_outliers_never_raise_the_level():
    """Multiplied faint outliers are less deep than with their flux kept; the level is not higher."""
    off, v = stars(40, noise=1.0, seed=5)
    rng = np.random.default_rng(3)
    v["g"][rng.random(v["g"].size) < .08] += .25
    med, n = meds(off, v["g"]), 40
    host, one = np.arange(n), np.ones(n)
    s0, d = 2300. * one, 700. * one
    new = W.plant(off, v["t"], v["g"], v["eg"], v["ntr"], med, Q.TABLE, W.EDGES, host, s0, d, .3 * one, 0, *CURVE, 5.0)
    F, st = widths(off, v, med)
    s, r = Q.TABLE[2]
    z = T.A_MAG * (1 - F) / (s * np.hypot(v["eg"] * F, r * st))
    f = 10 ** -.12
    k = (z > 5) & (v["t"] >= 2300) & (v["t"] <= 3000) & (f + F - 1 > 0)
    F2 = 10 ** (-.4 * (new[2] - np.repeat(med, 60)))
    assert k.sum() > 20 and (F2[k] > (f + F - 1)[k]).all()
    g, e = new[2].copy(), new[3].copy()
    g[k] = np.repeat(med, 60)[k] - 2.5 * np.log10((f + F - 1)[k])
    e[k] = (new[3] * F2)[k] / (f + F - 1)[k]
    a = W.runs(*new, Q.TABLE, TCFG, RULE, 4)[0]
    b = W.runs(new[0], new[1], g, e, new[4], Q.TABLE, TCFG, RULE, 4)[0]
    ok = np.isfinite(a) & np.isfinite(b)
    for lev in CFG["levels"]:
        assert (a >= lev).sum() <= (b >= lev).sum()
    assert ok.sum() > 20 and np.mean(b[ok] - a[ok]) >= 0


def test_starts():
    s = W.starts("x", [5, 6], [100., 1200.], 48, WIN)
    assert s.shape == (2, 2, 48) and np.array_equal(s[1], W.starts("x", [6], [100., 1200.], 48, WIN)[0])
    for j, d in enumerate((100., 1200.)):
        lo = WIN[0] - d
        k = np.floor((s[:, j] - lo) / (WIN[1] - lo) * 48)
        assert (k == np.arange(48)).all()
    many = W.starts("x", np.arange(400), [600.], 48, WIN)
    inside = (many >= WIN[0]) & (many + 600 <= WIN[1])
    assert abs(inside.mean() - 1405 / 2605) < .005


def small(**kw):
    return {**CFG, "depths_mag": [.05, .3], "durations_d": [100.0, 600.0], "starts": 24, "headline_dims": 24, **kw}


def index(cfg, **kw):
    """Indices of the cells with these values."""
    return [i for i, c in enumerate(W.cells(cfg)) if all(c[k] == x for k, x in kw.items())]


def run(cfg, off, v, sid=None):
    sid = np.arange(off.size - 1) if sid is None else sid
    return W.inject(off, v, meds(off, v["g"]), sid, CURVE, Q.TABLE, cfg, TCFG, RULE)


def test_inject_counts_against_single_series():
    cfg = small()
    off, v = stars(5)
    v["g"][60 + 20:60 + 30] += .4                       # star 1 has a dim of its own
    C = run(cfg, off, v)
    assert C["before"][:, 0].tolist() == [False, True, False, False, False]
    S, med = W.starts(cfg["seed"], np.arange(5), cfg["durations_d"], 24, WIN), meds(off, v["g"])
    H = W.headline_draws(cfg["seed"], np.arange(5), cfg)
    assert C["dims"].shape == (5, len(W.cells(cfg)), 2)

    def one(h, shape, m, d, s0):
        """Recovered per level and kind."""
        new = W.plant(off, v["t"], v["g"], v["eg"], v["ntr"], med, Q.TABLE, W.EDGES, np.array([h]),
                      np.array([s0]), np.array([d]), np.array([m]), shape, *CURVE, 5.0)
        L, a, b, dep, dur, _ = (x[0] for x in W.runs(*new, Q.TABLE, TCFG, RULE, 4))
        bin_ = .2 <= dep < .5 and 300 <= dur < 1200
        return np.array([[1, bin_, 0] if L >= lev and a <= s0 + d and b >= s0 and not C["before"][h, l] else [0, 0, 0]
                         for l, lev in enumerate(cfg["levels"])], float)
    for h, (c, cell) in ((h, x) for h in range(5) for x in enumerate(W.cells(cfg))):
        shape, n = W.SHAPES.index(cell["shape"]), np.zeros((2, 3, 3))
        if cell["cell"] == "grid":
            m, d = cell["depth_mag"], cell["duration_d"]
            for s0 in S[h, cfg["durations_d"].index(d)]:
                r = one(h, shape, m, d, s0)
                n[0] += r
                n[1] += r * (WIN[0] <= s0 and s0 + d <= WIN[1])
            assert C["trials"][h, c, 0] == 24
        else:
            for x in range(2):
                for m, d, s0 in H[x][:, h].T:
                    n[x] += one(h, shape, m, d, s0) * ((WIN[1] - WIN[0] + d) / W.YEAR if x == 0 else 1)
        assert np.allclose(C["hits"][h, c], n)
    assert C["hits"][0].sum() > 0 == C["hits"][1, :, :, 0].sum()        # no dim of the star with a run of its own


def test_headline_draws():
    H = W.headline_draws("x", np.arange(300), CFG)
    assert np.array_equal(H[:, :, 7:8], W.headline_draws("x", [7], CFG))
    for x in range(2):
        m, d, s = H[x].reshape(3, -1)
        for y, (lo, hi) in ((m, (.2, .5)), (d, (300, 1200))):
            assert lo <= y.min() and y.max() <= hi
            assert abs(np.mean(np.log(y / lo) / np.log(hi / lo)) - .5) < .01
        assert (s >= WIN[0] - (d if x == 0 else 0)).all() and (s + (0 if x == 0 else d) <= WIN[1] + 1e-6).all()
    assert abs(np.corrcoef(m, d)[0, 1]) < .02


def test_median_outside_the_range_is_no_hit():
    cfg = small(depths_mag=[.3], durations_d=[1500.0])
    off, v = stars(30, g0=18.9, nv=80, err=.012)
    C = run(cfg, off, v)
    c = index(cfg, shape="box", cell="grid")[0]
    hits = C["hits"][:, c, 1, 0].sum(0)
    S = W.starts(cfg["seed"], np.arange(30), [1500.0], 24, WIN)[:, 0]
    med, n = meds(off, v["g"]), np.zeros(2, int)
    for h in range(30):
        k = 24
        new = W.plant(off, v["t"], v["g"], v["eg"], v["ntr"], med, Q.TABLE, W.EDGES, np.full(k, h), S[h],
                      np.full(k, 1500.), np.full(k, .3), 0, *CURVE, 5.0)
        r = W.runs(*new, Q.TABLE, TCFG, RULE, 4)
        inside = (S[h] >= WIN[0]) & (S[h] + 1500 <= WIN[1])
        found = inside & (r[0] >= 3) & (r[1] <= S[h] + 1500) & (r[2] >= S[h])
        n += [(found & (r[5] < 19)).sum(), (found & (r[5] >= 19)).sum()]
    # a dim over more than half of the visits moves the median beyond 19
    assert hits[[0, 2]].tolist() == n.tolist() and n[1] > 20


def test_completeness_of_easy_and_impossible_dims():
    cfg = small()
    off, v = stars(60, nv=80)
    C = run(cfg, off, v)
    w = W.resample(600, 60, 500, "b")
    few = np.arange(60) < 19
    rows = pd.DataFrame(W.completeness(C, {"a": np.ones(60, bool)}, {"all": np.ones(60, bool), "few": few}, w, cfg))
    x = rows[rows.group == "few"]                       # only the number of hosts
    assert len(x) == 1 and x.hosts.item() == 19 and x.drop(columns=["hosts_set", "group", "hosts"]).isna().all(axis=None)
    rows = rows[rows.group == "all"]
    assert set(rows["shape"]) == {"box", "fast_fall"} and set(rows.cell) == {"headline", "grid"}
    r = rows[(rows["shape"] == "box") & (rows.cell == "grid")].set_index(["level", "depth_mag", "duration_d", "convention"])
    easy, wide = r.loc[(3., .3, 600., "fully_inside")], r.loc[(3., .3, 600., "all_starts")]
    # the two normal visits needed on each side are all that is lost: about 2 x 50 of 1,405 d
    assert easy.selected > .85 and easy.right_bin > .8 and easy.selected_low < easy.selected < easy.selected_high
    assert abs(wide.selected - easy.selected * 1405 / 2605) < .08
    none = r.loc[(3., .05, 600., "all_starts")]         # below the least depth of a faint visit
    assert none.selected == 0 and none.selected_high == pytest.approx(1 - .025 ** (1 / 60))
    assert r.loc[(3., .3, 100., "all_starts")].right_bin < .02
    c = r.selected.unstack("level")
    assert (c[3.] >= c[4.]).all() and (c[4.] >= c[5.]).all()
    h = rows[(rows.cell == "headline") & (rows.level == 3)].set_index(["shape", "convention"])
    assert (h.selected_low <= h.selected).all() and (h.right_bin <= h.selected).all()
    # the faint part of a fast fall is shorter and less deep: fewer are measured in the bin
    assert h.right_bin["box", "fully_inside"] > h.right_bin["fast_fall", "fully_inside"] > 0
    # 600 d is the only duration of this grid in the bin, 0.3 mag the only depth
    low = rows[rows.least_favourable_for != ""]
    assert set(low.depth_mag) == {.3} and set(low.duration_d) == {600.} and set(low["shape"]) == {"box", "fast_fall"}


def test_least_favourable_cell_lies_in_the_bin():
    meta = W.cells(CFG)
    v = np.array([(c["depth_mag"] - .4) ** 2 + 1e-6 * c["duration_d"] if c["cell"] == "grid" else -1. for c in meta])
    got = [meta[i] for i in sorted(W.least(-v, CFG))]
    assert [(c["shape"], c["depth_mag"], c["duration_d"]) for c in got] == [("box", .2, 1200.), ("fast_fall", .2, 1200.)]


def test_interval_respects_repeated_use_of_a_host():
    """Half of the hosts recover everything, half nothing: the interval is that of the hosts."""
    trials = np.full(100, 1000)
    hits = np.where(np.arange(100) < 50, 1000, 0)
    w = W.resample(1000, 100, 4000, "b")
    x, lo, hi, _ = W.ratio(hits, trials, w)
    assert x == .5 and .38 < lo < .42 and .58 < hi < .62
    lo1, hi1 = W.binomial(50000, 100000)
    assert hi - lo > 20 * (hi1 - lo1)
    assert np.isclose(w.sum(1).mean() / 1000, .1, atol=.002) and np.isclose(w.sum(1).std(), 90**.5, rtol=.1)
    many = W.ratio(np.stack([hits, trials], 1), np.stack([trials, trials], 1), w)
    assert many[0].tolist() == [.5, 1] and many[1][0] == lo and many[1][1] == pytest.approx(.025 ** .01)
    assert W.ratio(trials, trials, w)[1] == pytest.approx(.025 ** .01) and np.isnan(W.ratio(hits * 0, hits * 0, w)[0])


# ------------------------------------------------------------------ population, limits
def frame():
    """visits, snr, kind, ruwe, bp_rp, g_cat of 10 sources."""
    n = np.nan
    return pd.DataFrame(
        [[40, 20, "main_sequence", 1., 1, 17], [40, 20, "main_sequence", n, 1, 17], [40, 20, "main_sequence", 2., 1, 17],
         [40, 20, "no_colour", 1., n, 17], [40, 20, "no_colour", n, n, 17], [40, 20, "evolved", 1., 1, 17],
         [40, 10, "main_sequence", 1., 1, 17], [31, 20, "main_sequence", 1., 1, 17],
         [40, n, "no_parallax", n, 1, 17], [40, n, "not_in_catalogue", n, n, n]],
        columns=["visits", "snr", "kind", "ruwe", "bp_rp", "g_cat"])


def test_population():
    d = frame()
    p = W.population(d, CFG, 1000)
    assert [r["sources"] for r in p["conditions"].values()] == [10, 9, 6, 3, 1]
    assert p["second_set_missing_ruwe_allowed"]["sources"] == 2
    r = p["conditions"]["and RUWE"]
    assert r["development_cells"] == 100 and np.isclose(r["share_low"], .0025286, rtol=1e-4) and np.isclose(r["share_high"], .445016, rtol=1e-4)

    def n(key):
        return {k: v["sources"] for k, v in p[key].items()}
    assert n("ruwe_after_main_sequence") == {"above": 1, "below": 1, "missing": 1}
    assert n("kind_after_parallax_ratio") == {"evolved": 1, "main_sequence": 3, "no_colour": 2}
    assert n("ruwe_of_missing_bp_rp_after_parallax_ratio") == {"below": 1, "missing": 1}
    assert n("parallax_ratio_after_visits") == {"above": 6, "missing": 1, "not_above": 1, "not_in_catalogue": 1}
    assert n("whole_sample_bp_rp") == {"given": 7, "missing": 2, "not_in_catalogue": 1}
    assert n("whole_sample_ruwe") == {"above": 1, "below": 5, "missing": 3, "not_in_catalogue": 1}
    a, b = W.members(d, CFG["population"])
    assert np.flatnonzero(a).tolist() == [0] and np.flatnonzero(b).tolist() == [0, 1]


def test_upper_limit():
    for k, want in ((0, 2.996), (5, 10.51), (7, 13.15)):        # plan, section 9
        assert np.isclose(W.upper_limit(k, np.full(10, 4.)) * 4, want, atol=.01)
    E = np.random.default_rng(1).normal(10, 3, 4000).clip(.1)
    R = W.upper_limit(2, E)
    assert np.isclose(stats.poisson.cdf(2, R * E).mean(), .05) and R > W.upper_limit(2, [10.])
    assert W.upper_limit(0, [0., 1, 1]) == np.inf == W.upper_limit(0, [np.nan])


def test_limits():
    cfg = {**small(), "depths_mag": [.3], "levels": [3.0], "durations_d": [600.0]}
    n, nc = 200, 4
    C = {"trials": np.full((n, nc, 2), 20.), "hits": np.zeros((n, nc, 2, 1, 3))}
    C["hits"][:, :, 0, 0, 0], C["hits"][:, :, 1, 0, 0] = 10, 16
    C["hits"][:, :, 0, 0, 1], C["hits"][:, :, 1, 0, 1] = 5, 8
    rows = W.limits(C, {"a": np.ones(n, bool), "b": np.arange(n) < 5}, W.resample(2000, n, 2000, "b"), 2000, 3e6, cfg)
    assert rows[-1] == {"hosts_set": "b", "hosts": 5}
    assert len(rows) == 1 + nc * 5
    r = {x["stars_of"]: x for x in rows[:-1] if x["cell"] == "grid" and x["shape"] == "fast_fall"}
    plan = r["1.3M as planned"]
    assert r["development"]["stars"] == 3e5 and plan["b_stars_x_completeness_any"] == pytest.approx(1.04e6)
    # each count with its own completeness: half of the dims are measured in the bin
    assert np.isclose(plan["b_limit_k0_any"], 2.9957 / 1.04, rtol=1e-4)
    assert np.isclose(plan["b_limit_k0_in_bin"], 2.9957 / .52, rtol=1e-4)
    assert np.isclose(plan["a_star_years_any"], .65e6 * 2605 / 365.25) and \
        np.isclose(plan["a_limit_k5_any"], 10.513 / (.65 * 2605 / 365.25), rtol=1e-3)
    assert 1 < r["development"]["b_limit_k0_any"] / (2.9957 / .24) < 1.02     # the number of stars is uncertain too
    # scaled with 3e5 measured over 2.9e5 planned, and with the scatter of the measured share
    s = r["1.3M scaled"]
    assert s["stars"] == pytest.approx(1.3e6 * 3e5 / 2.9e5)
    assert 1 < s["b_limit_k0_any"] * s["stars"] / (plan["b_limit_k0_any"] * plan["stars"]) < 1.02


# ------------------------------------------------------------------ files
def make_tree(tmp_path, monkeypatch, cells, n_sample=60):
    """Chain of small files with sources of G 15.2 to 18.7 and visits over the window."""
    real = Q.make

    def make(dm, cell):
        rng = np.random.default_rng(cell % 1000)
        t = np.sort(rng.choice(np.arange(6, 2005, 5.), (40, 60), replace=True) + np.linspace(0, 4, 60), 1)
        h, v = real(np.zeros((40, 60)), t=t, cell=cell, noise=.004)
        h["ref_g"] = np.tile(np.rint(np.array([15.2, 18.7]) * 65536).astype(np.int32), 20)
        v["eg_q"] = np.repeat(np.tile([round(12 * np.log2(e / 1e-5)) for e in (.002, .012)], 20), 60).astype(np.uint8)
        return h, v
    monkeypatch.setattr(Q, "make", make)
    files = Q.chain(tmp_path / "c", cells)
    monkeypatch.setattr(Q, "make", real)
    monkeypatch.setattr(X13, "load_config", lambda: {**TCFG, "files_sha256": files})
    cfg = {**small(), "hash_share": .9, "n_sample": n_sample, "bootstrap": 200, "depths_mag": [.3], "error_curve_step": .5}
    monkeypatch.setattr(X, "load_config", lambda: cfg)
    git = B.git_state(X.ENTRY)
    lin = X13.context(tmp_path / "c", git)[2]
    summary = tmp_path / "t015.json"
    summary.write_text(json.dumps({"counts": {"stars": 40 * len(cells)}, "lineage": {"j2_set_sha256": lin["j2_set_sha256"]}}))
    monkeypatch.setattr(X, "T015_SUMMARY", summary)
    return tmp_path / "c", tmp_path / "out"


class Archive:
    """Replies from a made-up catalogue; ``cut``: this call loses its last rows."""

    def __init__(self, cut=None, fail=None):
        self.calls, self.cut, self.fail = 0, cut, fail

    def __call__(self, q, **kw):
        self.calls += 1
        if self.calls == self.fail:
            raise archive.ArchiveError("network error")
        ids = [int(s) for s in re.search(r"IN \((.*)\)", q)[1].split(",")]
        if "vari_" in q:
            d = pd.DataFrame({"source_id": [s for s in ids if s % 5 == 0], "cls": "ECL"})
        else:
            ids = [s for s in ids if s % 11]                    # some are not in the table
            d = pd.DataFrame({"source_id": ids})
            for c, x in dict(snr=30., parallax=3., g_cat=17., bp_rp=1.5, ruwe=1., periods=40, logg=np.nan,
                             ra=1., dec=1., b=1.).items():
                d[c] = x
            d.loc[d.source_id % 7 == 0, "ruwe"] = np.nan
        if self.calls == self.cut:
            d = d.iloc[:-3]
        return (d if " AS " in q else d[["source_id"]]), None, False


def test_all_commands(tmp_path, monkeypatch, capsys):
    c, out = make_tree(tmp_path, monkeypatch, [S1.DEV, next(k for k, p in S1.PART.items() if p == 0 and k > S1.DEV)])
    res = tmp_path / "res"
    res.mkdir()
    kw = {"allow_dirty": True}
    with pytest.raises(B.ChainError, match="repository"):
        X.draw(c, ROOT / "experiments" / "x", **kw)
    doc = X.draw(c, out, **kw)
    first = (out / "sample.parquet").read_bytes()
    part = sorted((out / "parts").iterdir())[1]
    part.unlink()
    assert X.draw(c, out, **kw)["sample_sha256"] == doc["sample_sha256"] and part.is_file()
    assert (out / "sample.parquet").read_bytes() == first
    s = pq.read_table(out / "sample.parquet").to_pandas()
    assert len(s) == 60 and s.source_id.is_monotonic_increasing and s.hash.max() < .9
    parts = pd.concat(pd.read_parquet(p) for p in (out / "parts").iterdir())
    assert sorted(parts.hash)[59] == s.hash.max() and (s.v_t.map(len) == s.visits).all()

    monkeypatch.setattr("t015_lookup.CHUNK", 25)
    a = Archive(fail=3)
    monkeypatch.setattr(archive, "tap_sync", a)
    with pytest.raises(archive.ArchiveError):
        X.lookup(out, res, **kw)
    done = len(list((out / "lookup").iterdir()))
    assert done == 1
    monkeypatch.setattr(archive, "tap_sync", Archive(cut=1))
    with pytest.raises(RuntimeError, match="cut off"):
        X.lookup(out, res, **kw)
    assert len(list((out / "lookup").iterdir())) == done
    b = Archive()
    monkeypatch.setattr(archive, "tap_sync", b)
    look = X.lookup(out, res, **kw)
    n = b.calls
    assert X.lookup(out, res, **kw)["conditions"] == look["conditions"] and b.calls == n
    known = s.source_id % 11 != 0
    many = s.visits >= 32
    assert look["conditions"]["and main sequence"]["sources"] == (known & many).sum()
    assert look["conditions"]["and RUWE"]["sources"] == (known & many & (s.source_id % 7 != 0)).sum() < \
        look["second_set_missing_ruwe_allowed"]["sources"]

    good = (out / "lookup.parquet").read_bytes()
    pd.read_parquet(out / "lookup.parquet").assign(ruwe=1.).to_parquet(out / "lookup.parquet")
    with pytest.raises(B.ChainError, match="lookup.parquet"):
        X.inject(out, res, **kw)
    (out / "lookup.parquet").write_bytes(good)
    # another grid needs no new draw, another seed does
    cfg = X.load_config()
    monkeypatch.setattr(X, "load_config", lambda: {**cfg, "seed": "other"})
    with pytest.raises(B.ChainError):
        X.inject(out, res, **kw)
    new = {**cfg, "starts": 12}
    monkeypatch.setattr(X, "load_config", lambda: new)
    inj = X.inject(out, res, **kw)
    assert inj["lineage"]["t016_config_sha256"] == X.config_sha() != look["lineage"]["t016_config_sha256"]
    assert set(inj["hosts_selected_without_dim"]["ruwe_below"]) == {"3.0", "4.0", "5.0"}
    assert inj["hosts"]["ruwe_below"] == look["conditions"]["and RUWE"]["sources"]
    q = inj["error_ratio_per_depth"]["G17"]["0.3"]
    assert np.isclose(q, 6 ** (.3 / 3.5), rtol=.02)
    d = pd.read_csv(res / "completeness.csv", comment="#")
    e = d[(d.group == "all") & (d.level == 3) & (d.duration_d == 600) & (d.convention == "fully_inside") & (d["shape"] == "box")]
    assert len(e) == 2 and (e.selected > .7).all() and {"G14.5-16", "G18-19", "n>=48"} <= set(d.group)
    assert d[d.hosts < 20].selected.isna().all() and d[d.hosts >= 20].selected.notna().all()
    X.limit(out, res, **kw)
    m = pd.read_csv(res / "limits.csv", comment="#")
    assert len(m) == 2 * 3 * 6 * 5
    assert np.isfinite(m[(m.duration_d == 600) & (m.stars_of == "1.3M scaled") & (m["shape"] == "box")].b_limit_k0_in_bin).all()
    head = (res / "limits.csv").read_text().split("hosts_set")[0]
    assert all(f"({x})" in head for x in "abcde") and "_in_bin: k = stars with a run measured at 0.2-0.5 mag" in head
    assert X.config_sha() in head
    text = capsys.readouterr().out + "".join(p.read_text() for p in [*res.iterdir(), out / "sample.json"])
    assert "upper bound" in text and not any(str(i) in text for i in s.source_id)
    (out / "sample.parquet").write_bytes(first + b"x")
    with pytest.raises(B.ChainError, match="changed file"):
        X.inject(out, res, **kw)


def test_refusals(tmp_path, monkeypatch):
    c, out = make_tree(tmp_path / "a", monkeypatch, [S1.DEV], n_sample=41)
    with pytest.raises(B.ChainError, match="raise hash_share"):
        X.draw(c, out, allow_dirty=True)
    c, out = make_tree(tmp_path / "b", monkeypatch, [S1.DEV], n_sample=10)
    X.T015_SUMMARY.write_text(json.dumps({"counts": {"stars": 40}, "lineage": {"j2_set_sha256": "x"}}))
    with pytest.raises(B.ChainError, match="not those of T015"):
        X.draw(c, out, allow_dirty=True)


@pytest.mark.parametrize("cell", [S1.VAL, S1.HELD])
def test_val_and_held_out_refused(tmp_path, monkeypatch, cell):
    c, out = make_tree(tmp_path, monkeypatch, [cell], n_sample=10)
    with pytest.raises(Exception, match="validation cell|[Hh]eld|[Hh]old"):
        X.draw(c, out, allow_dirty=True)
    assert not list(out.rglob("*.parquet"))
