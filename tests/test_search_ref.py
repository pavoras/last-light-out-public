"""Known answers and edge cases of the direct references of the search statistics
(src/lastlightout/detect_ref.py), on synthetic series."""
import numpy as np
import pytest

from lastlightout import detect_ref as R

CFG = {"min_visits": 8, "signs": [1, -1], "templates": [0, 1, 2, 3],
       "lengths_d": [20.0, 28.284271, 40.0, 56.568542, 80.0, 113.137085, 160.0, 226.27417, 320.0,
                     452.54834, 640.0, 905.09668, 1280.0],
       "bands_d": [[20, 100], [100, 1300]],
       "min_outside": 5, "min_outside_frac": 0.25, "scale_dof_per_visit": 0.37,
       "scale_dof_prior": 10.0,
       "rule": {"min_deep": [3, 3], "deep_mag": [0.05, 0.05], "deep_sigma": [3.0, 3.0],
                "min_span_frac": [0.0, 0.3]},
       "split": {"min_left": 5, "min_right": 3, "regime_min": 8, "regime_floor": 0.7},
       "colour": {"lengths_d": [80.0, 320.0, 1280.0], "g_quiet": 2.0, "g_quiet_mag": 0.03},
       "trend": {"max_visits": 128}}
OFF = {**CFG, "rule": {k: [0, 0] for k in CFG["rule"]}}
ONE = (1.0, 1.0, 1.0)
ZERO = (0.0, 0.0, 0.0)
SIG = 0.01


def source(g, bp=None, rp=None, t=None, cfg=CFG, err=SIG):
    g = np.asarray(g, float)
    t = np.arange(g.size) * 25.0 if t is None else t
    e = np.full(g.size, err)
    bp = g + 0.5 if bp is None else bp
    rp = g - 0.5 if rp is None else rp
    return R.search_source(t, g, e, bp, e, rp, e, ONE, ZERO, cfg)


def box(n, first, last, depth, base=16.0):
    g = np.full(n, base)
    g[first:last] += depth
    return g


def test_box_gives_its_depth():
    r = source(box(40, 16, 20, 0.3))
    for band, lengths in ((0, (80, 100)), (1, (100, 200))):
        c = r["window"][band, 1]
        assert c is not None and c["base"] == 16.0 and c["scale"] == 0.0
        assert c["n_deep"] >= 3 and c["S"] > c["S_loo"] > 0
    boxes = [c for c in r["window_candidates"] if c["tpl"] == 0 and c["n_in"] == 4
             and c["n_deep"] == 4 and c["sign"] == 1]
    assert boxes and all(abs(c["A"] - 0.3) < 1e-12 for c in boxes)
    assert all(v is None for k, v in r["window"].items() if k[1] == -1)


def test_score_of_a_planted_event():
    """Mean S of the planted window: depth sqrt(n_in)/sigma, reduced by the variance of the
    baseline and by the Student-t map. The quoted error exceeds the noise, so that it, and
    not the outside scale, is the per-visit error."""
    rng = np.random.default_rng(1)
    n, nin, se, depth, L = 120, 4, 0.013, 0.033, 100.0
    cfg = {**OFF, "lengths_d": [L]}
    t = np.arange(n) * 25.0
    a, got = 40, []                              # one visit per quarter: visits 40..43
    for _ in range(300):
        x = 16 + rng.normal(0, SIG, n)
        x[a:a + nin] += depth
        w = R._window(t, x, np.full(n, se), 0.0, L, a, cfg)
        assert w["n_in"] == nin
        got.append(R._score(w, np.ones(nin)))
    nout = n - 6
    raw = depth * np.sqrt(nin) / se / np.sqrt(1 + R.mv_of(nout) * nin / nout)
    want = R.t_to_z(raw, 0.37 * nout + 10)
    assert abs(np.mean(got) - want) < 3 * np.std(got) / np.sqrt(len(got))


def test_mirrored_data_swap_dip_and_brightening():
    rng = np.random.default_rng(2)
    x = rng.normal(0, SIG, 30)
    x[10:15] += 0.2
    a, b = source(x), source(-x)
    for band in (0, 1):
        for sign in (1, -1):
            p, q = a["window"][band, sign], b["window"][band, -sign]
            assert (p is None) == (q is None)
            if p:
                assert (p["k"], p["a"], p["tpl"], p["S"], p["S_loo"], p["n_deep"]) == \
                       (q["k"], q["a"], q["tpl"], q["S"], q["S_loo"], q["n_deep"])
                assert p["A"] == -q["A"] and p["base"] == -q["base"]
    assert (a["d3"]["fade"], a["d3"]["k_fade"]) == (b["d3"]["bright"], b["d3"]["k_bright"])
    np.testing.assert_allclose(a["trend"], [-v for v in b["trend"]], rtol=1e-12)


def test_step_split_at_the_right_visit():
    """A step in the middle. (Away from the middle the median of the longer side does not feel
    a few visits of the other level, and the factor in n_L, n_R pulls the split inwards.)"""
    rng = np.random.default_rng(3)
    r = source(box(40, 20, 40, 0.2) + rng.normal(0, 0.1 * SIG, 40))
    assert r["d3"]["k_fade"] == 20 and r["d3"]["fade"] > 20 > r["d3"]["bright"]


def test_doubled_scatter_gives_positive_v_near_the_change():
    rng = np.random.default_rng(4)
    k, hits, values = 30, [], []
    for _ in range(40):
        x = rng.normal(0, SIG, 60)
        x[k:] *= 2.0
        best = R.regime(16 + x, np.full(60, SIG), CFG)["max"]
        hits.append(abs(best["k"] - k))
        values.append(best["V"])
        assert best["n_left"] + best["n_right"] == 60 and best["n_left"] >= 8 <= best["n_right"]
    assert np.median(values) > 2 and np.median(hits) <= 5


def test_colour_step_at_constant_g_is_in_the_colour_slots_only():
    rng = np.random.default_rng(5)
    g = 16 + rng.normal(0, 0.002, 48)
    r = source(g, bp=box(48, 20, 32, 0.3, 16.5), rp=np.full(48, 15.5))
    assert all(v is None for v in r["window"].values())
    assert r["colour"][1, 1]["S"] > 10 and abs(r["colour"][1, 1]["A"] - 0.3) < 0.01
    assert r["colour"][1, -1] is None
    same = source(box(48, 20, 32, 0.3), bp=box(48, 20, 32, 0.6, 16.5), rp=np.full(48, 15.5))
    assert same["window"][1, 1] is not None
    assert all(abs(c["S"]) < 1e3 for c in same["colour_candidates"])
    quiet = R.box_quiet(np.arange(48) * 25.0, box(48, 20, 32, 0.3), np.full(48, SIG), 0.0, CFG)
    assert not quiet(320.0, 500 // 80)          # the window of the G dip is not usable


def test_white_noise_tails():
    """With the rule off the largest window score of a short white-noise series stays at the
    documented size (99.9 % quantile 3.0 to 4.3)."""
    rng = np.random.default_rng(6)
    cfg = {**OFF, "lengths_d": [40.0, 160.0]}
    top = []
    for _ in range(100):
        r = source(16 + rng.normal(0, SIG, 16), cfg=cfg)
        top.append(max(c["S"] for c in r["window"].values()))
    assert 0.5 < np.median(top) < 3 and np.mean(np.array(top) > 4.3) <= 0.02


def test_rule_switches_and_span():
    x = box(40, 18, 21, 0.3)                    # three visits over 50 d
    n_deep = lambda cfg, band: source(x, cfg=cfg)["window"][band, 1]
    assert n_deep(CFG, 0)["n_deep"] == 3
    assert n_deep(CFG, 1) is None or 0.3 * CFG["lengths_d"][n_deep(CFG, 1)["k"]] <= 50
    two = box(40, 18, 20, 0.3)
    assert all(v is None for v in source(two)["window"].values())
    assert source(two, cfg=OFF)["window"][0, 1]["S"] > 10
    faint = source(box(40, 18, 22, 0.04))
    assert all(v is None for v in faint["window"].values())      # below deep_mag


def test_long_event_does_not_hide_a_short_one():
    x = box(80, 40, 64, 0.3)
    x[10:13] += 0.15
    r = source(x)
    assert CFG["lengths_d"][r["window"][1, 1]["k"]] >= 100
    short = r["window"][0, 1]
    assert CFG["lengths_d"][short["k"]] < 100 and short["n_deep"] >= 3


def test_first_maximum_is_kept():
    x = box(60, 10, 14, 0.3)
    x[40:44] += 0.3                             # the same event twice
    r = source(x)
    c = r["window"][0, 1]
    ties = [d for d in r["window_candidates"] if (d["band"], d["sign"]) == (0, 1) and d["S"] == c["S"]]
    assert ties[0] is c
    assert [(d["k"], d["a"], d["tpl"]) for d in ties] == sorted((d["k"], d["a"], d["tpl"]) for d in ties)


def test_trend_and_ties():
    t = np.arange(20.0)
    z, slope = R.mann_kendall_theil_sen(t, 0.5 * t, 128)
    assert slope == 0.5 and np.isclose(z, (190 - 1) / np.sqrt(20 * 19 * 45 / 18))
    assert R.mann_kendall_theil_sen(t, np.ones(20), 128) == (0.0, 0.0)
    z, _ = R.mann_kendall_theil_sen(t, np.repeat([0.0, 1.0], 10), 128)
    assert np.isclose(z, 99 / np.sqrt((20 * 19 * 45 - 2 * 10 * 9 * 25) / 18))
    long = np.arange(300.0)
    assert R.mann_kendall_theil_sen(long, long, 128) == R.mann_kendall_theil_sen(long[::3], long[::3], 128)


@pytest.mark.parametrize("g, n", [(np.empty(0), 0), (np.full(20, np.nan), 0), (np.full(7, 16.0), 7)])
def test_unscored(g, n):
    r = source(g)
    assert (r["status"], r["n"]) == (0, n)
    assert r["window"] is r["d3"] is r["regime"] is r["trend"] is r["colour"] is None


def test_unsorted_times():
    t = np.arange(20.0)
    t[[3, 4]] = t[[4, 3]]
    assert source(np.full(20, 16.0), t=t)["status"] == 4


def test_one_band_missing():
    r = source(np.full(20, 16.0), bp=np.full(20, np.nan))
    assert r["status"] == 1 and r["n_col"] == 0 and r["colour"] is None and r["colour_d3"] is None
    assert r["d3"] is not None


def test_constant_series():
    r = source(np.full(20, 16.0))
    assert all(v is None for v in r["window"].values())
    assert r["d3"]["fade"] == 0 and r["d3"]["k_fade"] == 5 and r["trend"] == (0.0, 0.0)
    assert r["regime"]["max"]["V"] == 0 and r["regime"]["max"]["s_left"] == 0.7
    assert np.isnan(r["regime"]["max"]["range_ratio"])
    assert all(c["S"] == 0 for c in source(np.full(20, 16.0), cfg=OFF)["window"].values())


def test_too_short_for_the_regime_statistic():
    r = source(16 + np.random.default_rng(7).normal(0, SIG, 15))
    assert r["regime"] == {"max": None, "min": None} and r["d3"]["k_fade"] >= 5


def test_more_than_256_visits():
    """Splits are taken in strides (here 3) from ``min_left``."""
    n = 600
    r = R.d3(box(n, 299, n, 0.1), np.full(n, SIG), CFG)
    assert (299 - 5) % 3 == 0 and r["k_fade"] == 299


# ------------------------------------------------------------------ the search kernels
def synthetic(ns, seed):
    """Sources with irregular sampling, gaps in single bands and planted dips, brightenings,
    steps, changes of scatter, colour changes and trends."""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(ns):
        n = int(rng.choice([0, 7, 8, 12, 20, 42, 42, 60]))
        t = np.sort(rng.uniform(1700, 3700, n))
        noise = rng.uniform(0.5, 2.0) * SIG
        err = rng.uniform(0.7, 1.5, (3, n)) * SIG
        g, bp, rp = (m + rng.normal(0, noise, n) for m in (16.0, 16.5, 15.4))
        t0 = rng.uniform(1700, 3400)
        inside = (t >= t0) & (t < t0 + rng.uniform(20, 900))
        kind, a = s % 6, rng.uniform(0.05, 0.4) * rng.choice([-1, 1])
        if kind == 1:
            for m in (g, bp, rp):
                m[inside] += a
        elif kind == 2:
            for m in (g, bp, rp):
                m[t >= t0] += a
        elif kind == 3:
            g[t >= t0] += rng.normal(0, 4 * noise, (t >= t0).sum())
        elif kind == 4:
            bp[inside] += a
        elif kind == 5:
            g += a * (t - 1700) / 2000
        for m in (g, bp, rp):
            m[rng.random(n) < 0.08] = np.nan
        out.append((t, g, err[0], bp, err[1], rp, err[2]))
    return out


def edge_series():
    """Constant, unsorted, more than 256 visits, one band missing, all NaN."""
    def series(t, g, bp=None, rp=None):
        e = np.full(t.size, SIG)
        return t, g, e, g + 0.5 if bp is None else bp, e, g - 0.5 if rp is None else rp, e

    rng = np.random.default_rng(13)
    t = np.arange(20) * 37.0 + 1700
    swapped = t.copy()
    swapped[[3, 4]] = t[[4, 3]]
    flat = np.full(20, 16.0)
    long = np.sort(rng.uniform(1700, 3700, 300))
    return [series(t, flat), series(swapped, flat), series(t, flat, bp=np.full(20, np.nan)),
            series(t, np.full(20, np.nan)), series(long, box(300, 120, 150, 0.2) + rng.normal(0, SIG, 300))]


def test_search_kernels_equal_the_references():
    from lastlightout import detect as D
    if not hasattr(D, "run_search"):
        pytest.skip("run_search not present")
    cfg = D.load_config(D.SEARCH_CONFIG_PATH)
    src = synthetic(240, 11) + edge_series()
    off = np.r_[0, np.cumsum([x[0].size for x in src])]
    cols = [np.concatenate([x[i] for x in src]) for i in range(7)]
    rng = np.random.default_rng(12)
    kap, cfl = rng.uniform(0.8, 1.3, (len(src), 3)), rng.uniform(0, 0.005, (len(src), 3))
    F, I = D.run_search(off, *cols, kap, cfl, cfg, noise_flag=0)
    names_f, names_i = D.search_columns(cfg)

    found = dict.fromkeys(("dip", "bump", "red", "blue", "regime"), 0)
    for s, series in enumerate(src):
        f, i = dict(zip(names_f, F[s])), dict(zip(names_i, I[s]))
        r = R.search_source(*series, kap[s], cfl[s], cfg)
        assert (i["status"] & 7, i["n_g"]) == (r["status"], r["n"]), s
        if r["status"] != 1:
            assert np.isnan(F[s]).all(), s
            continue
        assert i["n_col"] == r["n_col"], s
        want_f, want_i = {}, {}
        for part, cand, labels in (("window", "window_candidates", {1: "dip", -1: "bump"}),
                                   ("colour", "colour_candidates", {1: "red", -1: "blue"})):
            for band in range(len(cfg["bands_d"])):
                for sign, label in labels.items():
                    name = f"{label}{band}"
                    best = r[part] and r[part][band, sign]
                    if best is None:
                        assert i[f"{name}_k"] == -1 and np.isnan(f[f"{name}_S"]), (s, name)
                        continue
                    found[label] += 1
                    at = [c for c in r[cand] if (c["band"], c["sign"], c["k"], c["a"], c["tpl"])
                          == (band, sign, i[f"{name}_k"], i[f"{name}_a"], i[f"{name}_tpl"])]
                    assert at and best["S"] - at[0]["S"] < 1e-9, (s, name, best, at)
                    c = at[0]
                    want_i.update({f"{name}_nin": c["n_in"], f"{name}_ndeep": c["n_deep"]})
                    want_f.update({f"{name}_{q}": c[q] for q in ("S", "A", "base", "scale")})
                    want_f[f"{name}_Sloo"] = c["S_loo"]
        for prefix, key, a, b in (("d3", "d3", "fade", "bright"), ("cstep", "colour_d3", "red", "blue")):
            for ours, theirs in (("fade", a), ("bright", b)):
                d = r[key]
                want_f[f"{prefix}_{theirs}"] = d[ours] if d else np.nan
                want_f[f"{prefix}_{theirs}_scale"] = d[f"scale_{ours}"] if d else np.nan
                want_i[f"{prefix}_{theirs}_k"] = d[f"k_{ours}"] if d else -1
        for prefix, key, sign in (("noisier", "max", 1), ("quieter", "min", -1)):     # scores: large = strong
            row = r["regime"][key]
            found["regime"] += row is not None
            for q, ref in (("V", "V"), ("sl", "s_left"), ("sr", "s_right"), ("range", "range_ratio")):
                want_f[f"{prefix}_{q}"] = (sign if q == "V" else 1) * row[ref] if row else np.nan
            want_i[f"{prefix}_k"] = row["k"] if row else -1
        want_f["mk_z"], want_f["ts_slope"] = r["trend"]
        for name, v in want_i.items():
            assert i[name] == v, (s, name, i[name], v)
        for name, v in want_f.items():
            np.testing.assert_allclose(f[name], v, rtol=1e-12, atol=1e-9, err_msg=f"{s} {name}")
    assert min(found.values()) > 10, found
