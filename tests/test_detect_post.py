"""D1-D3 (scale outside the window), D6 neighbour distance and the score normalisation."""
import os

import numba
import numpy as np
import pytest

from bench_detect import synth_v
from lastlightout import detect as D
from lastlightout import detect_norm as N
from lastlightout import detect_post as DP
from lastlightout import detect_ref as R

CFG = D.load_config()
DCFG = D.d_settings(CFG)
DL = np.array(CFG["d_lengths_d"])
STORED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "detect_post_stored.npz")


def run_d(off, t, g, eg, kappa, cfloor):
    """D1-D3 columns of a G series."""
    nan = np.full(t.size, np.nan)
    kappa, cfloor = (np.repeat(np.reshape(x, (-1, 1)), 3, 1) if np.ndim(x) else x
                     for x in (kappa, cfloor))
    return D.d_columns(*D.run_search(off, t, g, eg, nan, nan, nan, nan, kappa, cfloor, DCFG,
                                     noise_flag=0), DCFG)


def stored_series(n_src=20_000):
    """Synthetic G series of the stored result file: 5-80 visits (a few longer than the
    split limit), scatter from 0.5 to 4 times the quoted errors, dips, brightenings and
    steps in part of them. Times are multiples of 1/32 d and magnitudes of 2^-16 mag, so
    the input has the same bits on every platform."""
    rng = np.random.default_rng(20)
    nv = rng.integers(5, 80, n_src)
    nv[::1000] = 300
    off = np.concatenate([[0], np.cumsum(nv)])
    src = np.repeat(np.arange(n_src), nv)
    gap = np.where(rng.random(src.size) < 0.6, rng.uniform(25, 70, src.size),
                   rng.uniform(0.1, 8, src.size))
    cs = np.cumsum(gap)
    rel = cs - cs[off[:-1]][src]
    span = rng.uniform(1200, 1990, n_src)
    t = 1660.0 + np.rint(rel / rel[off[1:] - 1][src] * span[src] * 32) / 32
    quoted = 2.0 ** rng.integers(-9, -4, n_src)
    eg = quoted[src] * rng.integers(8, 17, src.size) / 8.0
    x = rng.standard_normal(src.size) * eg * rng.choice([0.5, 1.0, 1.0, 2.0, 4.0], n_src)[src]
    t0 = rng.uniform(1700, 3400, n_src)[src]
    dur = rng.choice([30.0, 100.0, 400.0, 3000.0], n_src)[src]
    depth = (quoted * rng.choice([0, 0, 5, -5, 20, -20], n_src))[src]
    x += depth * ((t >= t0) & (t < t0 + dur))
    g = 15.0 + np.rint(x * 65536) / 65536
    g[rng.random(src.size) < 0.01] = np.nan
    kappa = rng.integers(8, 13, n_src) / 8.0
    cfloor = rng.integers(0, 4, n_src) / 1024.0
    return off, t, g, eg, kappa, cfloor


@pytest.mark.skipif(not os.path.isfile(STORED), reason="stored results are not in the repository")
def test_d123_equal_the_stored_results():
    """D1-D3 of the first implementation (direct sums, every median by sorting): baseline,
    scale and D3 to the bit, window scores to 1e-9, windows equal except for ties."""
    F, I = run_d(*stored_series())
    with np.load(STORED) as z:
        F0, I0 = z["F"], z["I"]
    assert np.sum(I0[:, 0] == 1) > 19_000
    window = [D.DFCOL["d1_S"], D.DFCOL["d2_S"]]
    exact = [i for i in range(F.shape[1]) if i not in window]
    assert np.array_equal(F[:, exact], F0[:, exact], equal_nan=True)
    assert np.allclose(F[:, window], F0[:, window], rtol=0, atol=1e-9, equal_nan=True)
    cols = [D.DICOL[c] for c in ("status", "n_g", "d1_nin", "d2_nin", "d3_fade_k", "d3_bright_k")]
    assert np.array_equal(I[:, cols], I0[:, cols])
    assert np.mean(np.any(I != I0, axis=1)) < 0.02


def test_search_does_not_depend_on_threads_or_grouping():
    cfg = D.load_config(D.SEARCH_CONFIG_PATH)
    fl = D.decode_v_float(synth_v(700, seed=8, n_lo=6, n_hi=90))
    old = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        F, I = D.run_search(*fl, 1.0, 0.0, cfg, noise_flag=0)
        numba.set_num_threads(min(2, old))
        F2, I2 = D.run_search(*fl, 1.0, 0.0, cfg, noise_flag=0)
    finally:
        numba.set_num_threads(old)
    assert F.tobytes() == F2.tobytes() and I.tobytes() == I2.tobytes()
    m = fl[0][301]
    part = D.run_search(fl[0][301:] - m, *(x[m:] for x in fl[1:]), 1.0, 0.0, cfg, noise_flag=0)
    assert part[0].tobytes() == F[301:].tobytes() and part[1].tobytes() == I[301:].tobytes()
    assert np.isfinite(F[:, D.search_columns(cfg)[0].index("mk_z")]).sum() > 600


def test_search_settings_are_checked():
    cfg = D.load_config(D.SEARCH_CONFIG_PATH)
    for bad in ({"families": ["window", "typo"]}, {"signs": [2]}, {"bands_d": [[20, 100], [200, 1300]]},
                {"rule": {**cfg["rule"], "min_deep": [3]}}):
        with pytest.raises(ValueError):
            D.search_settings({**cfg, **bad})


def test_d_scale_excludes_the_event_and_signs():
    rng = np.random.default_rng(22)
    v = synth_v(1, seed=4, n_lo=75, n_hi=80)
    t = 1660.0 + v["t_q"] / 32.0
    n = t.size
    sig = 0.01
    # long deep dip over ~40 % of the visits: the source's own MAD is inflated, the
    # outside scale is not
    ev = (t > t[0] + 500) & (t < t[0] + 500 + 640)
    assert 0.25 < ev.mean() < 0.5
    g = 16 + rng.normal(0, sig, n) + 0.3 * ev
    e = np.full(n, sig)
    off = np.array([0, n])
    Fd, Id = run_d(off, t, g, e, 1.0, 0.0)
    nan = np.full(n, np.nan)
    Ft, It = D.run_float(off, t, g, e, nan, nan, nan, nan, 1.0, 0.0, CFG, noise_flag=0)
    d = dict(zip(D.D_F_NAMES, Fd[0]))
    # the t mapping compresses very large scores (a ~70 sigma dip maps to ~12): still far
    # above any threshold, and above the s-scaled T1, whose scale the dip inflates
    assert d["d1_S"] > 10 and d["d1_S"] > Ft[0, D.FCOL["t1_s_S"]] / 6
    assert abs(d["d1_base"] - 16.0) < 0.01 and d["d1_scale"] < 2.5 * sig
    assert d["d1_S"] > d["d2_S"] + 3          # (compressed by the t mapping)
    # the t mapping prefers windows with more outside visits (higher dof): the length is
    # found within a factor 2 (T1 gives the precise one)
    assert 320 <= DL[Id[0, D.DICOL["d1_k"]]] <= 1280
    # step: D3 finds it with the right sign and location
    g = 16 + rng.normal(0, sig, n)
    g[40:] += 0.08
    Fd, Id = run_d(off, t, g, e, 1.0, 0.0)
    d = dict(zip(D.D_F_NAMES, Fd[0]))
    assert Id[0, D.DICOL["d3_fade_k"]] == 40 and d["d3_fade"] > 15 > 3 * d["d3_bright"]
    assert d["d3_fade_scale"] < 2 * sig
    # the floor: quoted errors larger than the scatter bound the score
    F2, _ = run_d(off, t, g, e, 5.0, 0.0)
    assert F2[0, D.DFCOL["d3_fade"]] < 0.3 * d["d3_fade"]
    # too few visits
    F3, I3 = run_d(np.array([0, 7]), t[:7], g[:7], e[:7], 1.0, 0.0)
    assert I3[0, 0] == 0 and np.all(np.isnan(F3))


def test_d6_neighbour_distance():
    rng = np.random.default_rng(23)
    ref = rng.random((3000, 6)).astype(np.float32)
    q = rng.random((200, 6)).astype(np.float32)
    out = np.empty(200)
    DP.knn_kth(q, ref, 10, out)
    assert np.allclose(out, R.knn_kth(q, ref, 10), rtol=1e-12, atol=0)
    # rank normalisation and an isolated source
    feats = rng.normal(0, 1, (5000, 4)) * np.array([1, 10, 100, 0.01])
    feats[:, 3] = feats[:, 0] + 0.1 * feats[:, 3] * 100     # correlated pair
    refs = feats[:4000]
    query = feats[4000:].copy()
    query[0, 0], query[0, 3] = 2.5, -2.5                     # breaks the correlation
    query[1, 2] = np.nan
    sc = D.run_d6(query, refs, cfg=CFG)
    assert np.argmax(sc) == 0 and sc[0] > 5 * np.median(sc) and np.all(np.isfinite(sc))
    rn = D.rank_normalise(refs, np.sort(refs, axis=0))
    assert rn.min() > 0 and rn.max() < 1 and abs(rn.mean() - 0.5) < 1e-3
    # a reference member finds itself at distance 0
    assert D.run_d6(refs[:5], refs, kth=1, cfg=CFG).max() == 0.0


def _acc_parts(rng, k=4):
    names = ["a", "b"]
    parts = []
    for i in range(k):
        n = 4000
        s = np.abs(rng.normal(0, 2, (n, 2)))
        s[rng.random((n, 2)) < 0.05] = np.nan
        s[0, 0] = 75.0          # overflow bin
        gid = rng.integers(0, 3, n)
        nv = rng.integers(5, 100, n)
        acc = N.TailAccumulator(names, 3, bin=0.02, max=60.0, top=50, key=f"f{i}")
        acc.add(s, gid, nv)
        parts.append((acc, s, gid, nv))
    return names, parts


def test_normalisation_merge_is_order_independent_and_exact():
    rng = np.random.default_rng(24)
    names, parts = _acc_parts(rng)
    a = N.TailAccumulator(names, 3, top=50, min_cell=1)
    b = N.TailAccumulator(names, 3, top=50, min_cell=1)
    for p in parts:
        a.merge(p[0])
    for p in parts[::-1]:
        b.merge(p[0])
    assert a.state_bytes() == b.state_bytes()
    # one accumulator fed with everything in another order gives the same state
    c = N.TailAccumulator(names, 3, top=50)
    for i in (2, 0, 3, 1):
        c.add(*parts[i][1:])
    assert c.state_bytes() == a.state_bytes()
    S = np.concatenate([p[1] for p in parts])
    G = np.concatenate([p[2] for p in parts])
    V = np.concatenate([p[3] for p in parts])
    vc = N.visit_class(V, a.edges)
    assert list(N.visit_class([7, 8, 15, 16, 31, 32, 63, 64, 500], a.edges)) == [-1, 0, 0, 1, 1, 2, 2, 3, 3]
    m = (G == 1) & (vc == 2) & np.isfinite(S[:, 0])
    pop = S[m, 0]
    assert a.hist[0, 1, 2].sum() == pop.size
    top = np.sort(pop)[::-1]
    for s in (top[0], top[10], top[49]):                 # inside the exact list
        assert a.tail_count(0, 1, 2, s) == ((pop >= s).sum(), pop.size)
    for s in (0.5, 1.234, 3.0):                          # by bins: whole bin counted
        c_, n_ = a.tail_count(0, 1, 2, s)
        lo = np.floor(s / 0.02) * 0.02
        assert (pop >= s).sum() <= c_ <= (pop >= lo - 1e-12).sum() and n_ == pop.size
    q = np.array([[top[0] + 1, NAN_], [top[0], 0.0], [1.0, 1.0], [0.0, 0.0]])
    out, st = a.normalise(q, np.full(4, 1), np.full(4, 40), 0)
    assert st[0, 0] == N.NORM_BEYOND and st[1, 0] == 0
    assert np.isnan(out[0, 1])
    # above the largest score: extrapolated beyond the old cap log10(N + 1), but conservative
    # for this light (half-normal) tail: true -log10 P(|N(0,2)| >= s) is larger
    from statistics import NormalDist
    true = -np.log10(2 * (1 - NormalDist().cdf((top[0] + 1) / 2)))
    assert np.log10(pop.size + 1) < out[0, 0] < true
    assert np.isclose(out[1, 0], np.log10((pop.size + 1) / 2))
    assert out[0, 0] > out[1, 0] > out[2, 0] > out[3, 0] >= 0
    assert np.all(np.isnan(a.normalise(q, np.full(4, 1), np.full(4, 5), 0)[0]))  # < 8 visits


def test_normalisation_leave_one_file_out():
    rng = np.random.default_rng(25)
    names, parts = _acc_parts(rng, 3)
    accs = [p[0] for p in parts]
    full = N.TailAccumulator(names, 3, top=50)
    for x in accs:
        full.merge(x)
    loo = full.without(accs[1].file_key, accs)
    ref = N.TailAccumulator(names, 3, top=50)
    ref.merge(accs[0]).merge(accs[2])
    assert loo.state_bytes() == ref.state_bytes()
    assert np.array_equal(full.hist - accs[1].hist, loo.hist)
    cfgacc = N.TailAccumulator.from_config(D.SCORE_NAMES, 2, CFG, None)
    assert cfgacc.hist.shape == (len(D.SCORE_NAMES), 2, 4, 3002)


NAN_ = np.nan


def test_tail_extrapolation_small_groups_and_loo():
    rng = np.random.default_rng(26)
    names = ["a"]
    # group 0: 300 exponential scores (small group), group 1: 300 000 of the same law
    acc = N.TailAccumulator(names, 2, top=2000)
    acc.add(rng.exponential(1.0, (300, 1)), np.zeros(300, int), np.full(300, 40))
    acc.add(rng.exponential(1.0, (300_000, 1)), np.ones(300_000, int), np.full(300_000, 40))
    s = np.array([[8.0], [10.0]])
    small, sst = acc.normalise(s, np.zeros(2, int), np.full(2, 40), 0)
    big, bst = acc.normalise(s, np.ones(2, int), np.full(2, 40), 0)
    small, big = small[:, 0], big[:, 0]
    # 300 scores, nothing to pool with: the cell's own rank, flagged unnormalised
    assert np.all(sst[:, 0] & N.NORM_UNNORMALISED) and not np.any(bst & N.NORM_UNNORMALISED)
    exact = s[:, 0] / np.log(10)                 # -log10 exp(-s)
    # beyond the data: anchored at the maximum, at most max_extra = 1 decade of credit,
    # never above the truth
    assert np.all(small > np.log10(301)) and np.all(small <= np.log10(301) + 1 + 1e-12)
    assert np.all(small <= exact + 0.05) and np.all(np.abs(big - exact) < 0.3)
    u, sig, xi, k, n = acc.tail_model(0, 1, 2)
    assert xi < 0.1 and abs(sig - 1) < 0.25 and k == 100
    tiny = N.TailAccumulator(names, 1, top=50)
    tiny.add(rng.exponential(1.0, (10, 1)), np.zeros(10, int), np.full(10, 40))
    assert np.isclose(tiny.normalise(np.array([[50.0]]), [0], [40], 0)[0][0, 0], np.log10(11))
    with pytest.raises(ValueError):
        acc.normalise(s, np.array([-1, 0]), np.full(2, 40), 0)
    with pytest.raises(TypeError):
        acc.normalise(s, np.zeros(2, int), np.full(2, 40))     # no silent noise flag
    # leave-one-file-out: one bad file sets the tail of group 0
    parts = []
    for f in range(4):
        p = N.TailAccumulator(names, 1, top=500, key=f"f{f}")
        x = rng.exponential(1.0, (5000, 1))
        if f == 2:
            x[:200] += 10.0
        p.add(x, np.zeros(5000, int), np.full(5000, 40))
        parts.append(p)
    full = N.TailAccumulator(names, 1, top=500)
    for p in parts:
        full.merge(p)
    q = np.array([[7.0]])
    assert np.allclose(full.normalise_loo(q, [0], [40], 0, "f2", parts)[0],
                       full.without("f2", parts).normalise(q, [0], [40], 0)[0])
    assert full.loo_shift(parts)[(0, 0, 2)] > 1.0
    clean = N.TailAccumulator(names, 1, top=500)
    for p in parts[:2] + parts[3:]:
        clean.merge(p)
    assert clean.loo_shift(parts[:2] + parts[3:])[(0, 0, 2)] < 0.5


def test_d_null_is_flat_in_n_and_baseline_variance_matters():
    """D1/D2 on white noise with exact errors: the 99 % quantile of the maxima stays within
    a narrow band from n = 8 to 120 (it grew from 3.4 to ~10 before the baseline variance
    and the n_out >= n/4 rule), and single edge windows (first/last start) are not
    inflated."""
    rng = np.random.default_rng(41)
    q = []
    for n in (8, 30, 120):
        v = synth_v(1500, seed=50 + n, n_lo=n, n_hi=n)
        t = 1660.0 + v["t_q"] / 32.0
        off = v["off"]
        g = 16.0 + rng.normal(0, 0.01, t.size)
        F, I = run_d(off, t, g, np.full(t.size, 0.01), 1.0, 0.0)
        s = np.concatenate([F[:, D.DFCOL["d1_S"]], F[:, D.DFCOL["d2_S"]]])
        s = s[np.isfinite(s)]
        assert s.size > 2000
        q.append(np.quantile(s, 0.99))
    # remaining growth (2.9 -> 4.0) is the number of windows (log of the trials), which the
    # per-visit-class normalisation carries
    assert max(q) - min(q) < 1.3 and max(q) < 4.5, q
    # edge windows of the reference: first and last start of the middle length
    z = []
    v = synth_v(400, seed=77, n_lo=40, n_hi=80)
    t = 1660.0 + v["t_q"] / 32.0
    for i in range(400):
        T = t[v["off"][i]:v["off"][i + 1]]
        X = rng.normal(0, 0.01, T.size)
        box = [c["S"] for c in R.window_candidates(T, X, np.full(T.size, 0.01), T[0], T[-1],
                                                   [DL[6]], {**DCFG, "templates": [0],
                                                             "signs": [1]})]
        z.extend(box[:1] + box[1:][-1:])
    z = np.array(z)
    assert z.size > 500 and abs(z.mean()) < 0.1 and z.std() < 1.1, (z.mean(), z.std())


def test_tail_count_keeps_ties_at_the_top_list_boundary():
    acc = N.TailAccumulator(["a"], 1, top=10_000)
    acc.add(np.full((20_000, 1), 3.0), np.zeros(20_000, int), np.full(20_000, 40))
    assert acc.tail_count(0, 0, 2, 3.0) == (20_000, 20_000)
    assert np.isclose(acc.normalise(np.array([[3.0]]), [0], [40], 0)[0][0, 0],
                      -np.log10(20_001 / 20_001))


def test_tail_extrapolation_does_not_underflow():
    # review case: training scores 0..19, query 10 000 gave P = 0 and an infinite level
    acc = N.TailAccumulator(["a"], 1, top=100)
    acc.add(np.arange(20.0)[:, None], np.zeros(20, int), np.full(20, 40))
    v = acc.normalise(np.array([[10_000.0], [19.0]]), [0, 0], [40, 40], 0)[0][:, 0]
    assert np.isfinite(v[0]) and v[0] >= v[1] >= np.log10(21 / 2)


def test_histogram_memory_and_one_leave_out_at_a_time():
    acc = N.TailAccumulator.from_config(D.SCORE_NAMES, 100, CFG, None)
    assert acc.hist.dtype == np.int32
    # 8 parts + the merge + one leave-out (loo_shift keeps one at a time)
    assert 10 * acc.hist.nbytes < 1.5 * 2 ** 30


def _one(x, top=10_000, key=None):
    a = N.TailAccumulator(["a"], 1, top=top, key=key)
    a.add(x[:, None], np.zeros(x.size, int), np.full(x.size, 40))
    return a


def _lv(a, q):
    q = np.asarray(q, float)
    o, f = a.normalise(q[:, None], np.zeros(q.size, int), np.full(q.size, 40), 0)
    return o[:, 0], (f[:, 0] & N.NORM_BEYOND) > 0


def test_beyond_data_tail_is_anchored_capped_and_flagged():
    # review r2 cases: a score just above the group maximum is worth log10(N + 1), not more;
    # heavy tails get no extrapolation credit; light tails at most max_extra decades
    rng = np.random.default_rng(31)
    cases = [(rng.pareto(1.0, 100_000) + 1.0, 0.0),                  # Pareto xi = 1
             (np.abs(np.concatenate([rng.normal(0, 1, 2997), rng.lognormal(2, 1, 3)])), 1.0),
             (np.abs(rng.normal(0, 1, 100_000)), 1.0),               # light tail
             (np.abs(rng.normal(0, 1, 150)), 0.0)]                   # N = 150: no fit
    for x, credit in cases:
        cap = np.log10(x.size + 1)
        m = x.max()
        o, f = _lv(_one(x), [m * 1.0001, 2 * m, 10 * m, m])
        assert np.all(f[:3]) and not f[3]
        assert abs(o[0] - cap) < 0.01
        assert np.all(o[:3] <= cap + credit + 1e-12) and o[2] >= o[1] >= o[0] - 1e-12
        assert np.isclose(o[3], np.log10((x.size + 1) / 2))
    # shape clipped at 0.5: sigma refitted so that the mean excess is matched
    a = _one(rng.pareto(1.5, 50_000) + 1.0)
    u, sig, xi, k, n = a.tail_model(0, 0, 2)
    y = a.tops[(0, 0, 2)][:k - 1] - u
    assert xi <= 0.5 and np.isclose(sig, y.mean() * (1 - xi))


def test_beyond_data_under_leave_one_file_out():
    # each file's own top score, scored against the other files, is beyond their data:
    # never more than log10(N_other + 1) + max_extra, and none for a heavy tail
    rng = np.random.default_rng(32)
    for x, credit in ((rng.pareto(1.0, 100_000) + 1.0, 0.0),
                      (np.abs(rng.normal(0, 1, 100_000)), 1.0)):
        parts = [_one(x[f::4], key=f"f{f}") for f in range(4)]
        full = _one(np.empty(0))
        for p in parts:
            full.merge(p)
        for f in range(4):
            q = np.array([[x[f::4].max()]])
            o, fl = full.normalise_loo(q, [0], [40], 0, f"f{f}", parts)
            fl = fl & N.NORM_BEYOND
            assert o[0, 0] <= np.log10(75_001) + credit + 1e-12


def _expo_acc(rng, cells, **kw):
    """Accumulator of exponential scores: cells = [(group, n_visits, count), ...]."""
    names = ["a"]
    acc = N.TailAccumulator(names, kw.pop("n_groups", 2), top=2000, min_cell=1000, **kw)
    for g, nv, k in cells:
        acc.add(rng.exponential(1.0, (k, 1)), np.full(k, g), np.full(k, nv))
    return acc


def test_small_and_empty_cells_are_pooled_or_excluded():
    rng = np.random.default_rng(33)
    q = np.array([[50.0], [6.0]])
    # review r3 case: N = 150 in its (group, class), raw 50. Nothing to pool with: the
    # cell's own rank log10(151), flagged unnormalised and refused by the ranking
    acc = _expo_acc(rng, [(0, 40, 150), (1, 40, 50_000)])
    o, st = acc.normalise(q, np.array([0, 1]), np.full(2, 40), 0)
    assert np.isclose(o[0, 0], np.log10(151)) and st[0, 0] & N.NORM_UNNORMALISED
    assert not st[1, 0] & N.NORM_UNNORMALISED
    r = N.rank_candidates(o, st, q)
    assert list(r["order"]) == [1] and list(r["excluded"]) == [0]
    # the same cell next to a neighbouring magnitude bin of its family pools with it
    lay = {"pos": np.array([[7, 5], [7, 6]]), "max_bins": 4}
    acc = _expo_acc(rng, [(0, 40, 150), (1, 40, 50_000)], layout=lay)
    o2, st2 = acc.normalise(q[:1], np.array([0]), [40], 0)
    assert st2[0, 0] == N.NORM_MERGED | N.NORM_BEYOND
    assert np.log10(50_151) - 1e-9 <= o2[0, 0] <= np.log10(50_151) + 1 + 1e-9
    # ... but not beyond the merge span, nor across families
    for pos in ([[7, 5], [7, 10]], [[7, 5], [8, 6]], [[-1, 5], [-1, 6]]):
        acc = _expo_acc(rng, [(0, 40, 150), (1, 40, 50_000)],
                        layout={"pos": np.array(pos), "max_bins": 4})
        st3 = acc.normalise(q[:1], np.array([0]), [40], 0)[1]
        assert st3[0, 0] & N.NORM_UNNORMALISED
    # an adjacent visit class of the same group is a neighbour too
    acc = _expo_acc(rng, [(0, 40, 150), (0, 20, 5000)])
    assert acc.normalise(q[:1], np.array([0]), [40], 0)[1][0, 0] & N.NORM_MERGED
    # noise-model flags travel with every score
    st4 = acc.normalise(q, np.array([0, 0]), np.full(2, 40), np.array([1, 2]))[1]
    assert st4[0, 0] & N.NORM_FALLBACK and st4[1, 0] & N.NORM_SMALLGROUP
    assert not st4[0, 0] & N.NORM_SMALLGROUP


def test_class_of_one_file_under_leave_one_file_out():
    # review r3 case: a visit class populated by one file only. Left out, its cell is
    # empty: it must not score 0 unflagged
    rng = np.random.default_rng(34)
    for other in (0, 3000):
        parts = []
        for f in range(4):
            cells = [(0, 40, 5000)] + ([(0, 10, 300)] if f == 1 else [])
            cells += [(0, 20, other)] if other else []
            parts.append(_expo_acc(rng, cells, n_groups=1, key=f"f{f}"))
        full = _expo_acc(rng, [], n_groups=1)
        for p in parts:
            full.merge(p)
        o, st = full.normalise_loo(np.array([[50.0]]), [0], [10], 0, "f1", parts)
        if other:       # pooled with the adjacent class (9000 scores of the other files)
            assert st[0, 0] == N.NORM_MERGED | N.NORM_BEYOND and o[0, 0] >= np.log10(9001)
        else:           # nothing to pool with: no value, excluded
            assert np.isnan(o[0, 0]) and st[0, 0] & N.NORM_UNNORMALISED
            assert N.rank_candidates(o, st, [[50.0]])["order"].size == 0


def _toy_model(c2):
    """Noise model stub with four merged groups: dense 0 = family X bins 3+5 (rep bin 3),
    1 = unrelated family Y bin 3, 2 = family X bin 4, 3 = the "no G" bin."""
    from lastlightout import vproduct as VP
    ng = VP.n_gid(c2)
    gid = [VP.make_gid(3, 1, 2, 0, 1), VP.make_gid(5, 1, 2, 0, 1), VP.make_gid(3, 2, 4, 1, 0),
           VP.make_gid(4, 1, 2, 0, 1), VP.make_gid(VP.n_gbins(c2) - 1, 1, 2, 0, 1)]
    group = np.full(ng, -1, np.int64)
    rep = np.full(ng, -1, np.int64)
    for g, d, r in zip(gid, (0, 0, 1, 2, 3), (gid[0], gid[0], gid[2], gid[3], gid[4])):
        group[g], rep[g] = d, r
    return {"group": group, "rep": rep, "n_groups": 4}


def test_norm_layout_uses_the_dense_group_ids():
    # closing review: the layout indexed raw gids while scores carry dense merged-group
    # ids, so unrelated families could pool
    from lastlightout import s2noise as S2
    from lastlightout import vproduct as VP
    c2 = VP.load_config()
    lay = S2.norm_layout(_toy_model(c2), c2)
    fam, gb = lay["pos"].T
    assert lay["n_groups"] == 4 and lay["pos"].shape == (4, 2)
    assert fam[0] == fam[2] != fam[1] and fam[3] == -1 and list(gb[:3]) == [3, 3, 4]
    assert lay["max_bins"] == round(c2["groups"]["max_merge_mag"] / c2["groups"]["g_step"])
    rng = np.random.default_rng(35)
    q = np.array([[50.0]])
    # small cell of dense group 0: the big unrelated group 1 is no neighbour ...
    acc = _expo_acc(rng, [(0, 40, 150), (1, 40, 50_000)], n_groups=4, layout=lay)
    assert acc.normalise(q, [0], [40], 0)[1][0, 0] & N.NORM_UNNORMALISED
    # ... the next magnitude bin of its own family (dense 2) is
    acc = _expo_acc(rng, [(0, 40, 150), (2, 40, 50_000)], n_groups=4, layout=lay)
    assert acc.normalise(q, [0], [40], 0)[1][0, 0] & N.NORM_MERGED
    with pytest.raises(ValueError):          # a raw-gid layout does not fit
        N.TailAccumulator(["a"], 4, layout={"pos": np.zeros((VP.n_gid(c2), 2)),
                                            "max_bins": 4})
    acc = N.TailAccumulator.from_config(D.SCORE_NAMES, 4, CFG, lay)
    assert acc.min_cell == CFG["norm"]["min_cell"] and acc.max_bins == lay["max_bins"]


def test_leave_one_file_out_excludes_by_file_key():
    # closing review: exclusion by object identity let a reloaded copy of the scored
    # file's accumulator leak its own top scores
    import pickle
    rng = np.random.default_rng(36)
    x = np.abs(rng.normal(0, 1, 100_000))
    parts = [_one(x[f::4], key=f"f{f}") for f in range(4)]
    full = _one(np.empty(0))
    for p in parts:
        full.merge(p)
    fm = int(np.argmax(x)) % 4                 # the file holding the overall maximum
    q = np.array([[x.max()]])
    copy1 = pickle.loads(pickle.dumps(parts[fm]))
    o, st = full.normalise_loo(q, [0], [40], 0, copy1.file_key, parts)
    ref = _one(np.empty(0))
    for f in range(4):
        if f != fm:
            ref.merge(parts[f])
    assert np.array_equal(o, ref.normalise(q, [0], [40], 0)[0]) and st[0, 0] & N.NORM_BEYOND
    assert full.without("f1", parts).keys == {"f0", "f2", "f3"}
    copy1 = pickle.loads(pickle.dumps(parts[1]))
    with pytest.raises(ValueError):          # a file merged twice
        full.merge(copy1)
    with pytest.raises(ValueError):          # unknown key
        full.without("f9", parts)
    with pytest.raises(ValueError):          # parts that are not this merge
        full.without("f1", parts[:3])


def test_rank_tie_break_uses_raw_of_the_tied_columns():
    # closing review: at equal normalised scores the first column won before the raw
    # tie-break; raw [2, 100] lost to [5, NaN]
    norm = np.array([[3.0, 3.0], [3.0, 3.0], [3.0, 3.0]])
    raw = np.array([[5.0, np.nan], [2.0, 100.0], [np.nan, np.nan]])
    r = N.rank_candidates(norm, np.zeros((3, 2), np.int32), raw)
    assert list(r["order"]) == [1, 0, 2] and list(r["col"]) == [0, 1, 0]


def _t3_null(n_src, seed, nlo=10, nhi=14):
    v = synth_v(n_src, seed=seed, n_lo=nlo, n_hi=nhi)
    t = 1660.0 + v["t_q"] / 32.0
    g = 16.0 + 0.01 * np.random.default_rng(seed).standard_t(3, t.size)
    return v["off"], t, g


def test_d1_d2_null_with_heavy_tailed_scatter_is_calibrated_by_the_group_tails():
    # review r3: raw D1/D2 on t3 scatter reach far beyond the Student-t map's nominal
    # tail; normalised against the group's own population they sit at the nominal tail
    i1, i2 = D.SCORE_NAMES.index("d1_S"), D.SCORE_NAMES.index("d2_S")

    def scores(off, t, g):
        Fd = run_d(off, t, g, np.full(t.size, 0.01), 1.0, 0.0)[0]
        return D.score_matrix(np.full((off.size - 1, len(D.F_NAMES)), np.nan), Fd)

    off, t, g = _t3_null(20_000, 61)
    acc = N.TailAccumulator.from_config(D.SCORE_NAMES, 1, CFG, None)
    S = scores(off, t, g)
    acc.add(S, np.zeros(off.size - 1, int), np.diff(off))
    off, t, g = _t3_null(20_000, 62)
    # a 70 sigma two-visit dip in one source
    k = 777
    g[off[k] + 4:off[k] + 6] += 0.7
    S = scores(off, t, g)
    o, st = acc.normalise(S, np.zeros(off.size - 1, int), np.diff(off), 0)
    null = np.delete(o, k, axis=0)
    for lev, tol in ((1, 0.15), (2, 0.4), (3, 1.0)):
        for c in (i1, i2):
            x = null[:, c]
            frac = np.mean(x[np.isfinite(x)] >= lev) * 10 ** lev
            assert abs(frac - 1) < tol, (lev, c, frac)
    # the dip ranks above every null source except ones with a larger single excursion
    # (a t3 visit of > 100 sigma is a more extreme event than the dip)
    r = N.rank_candidates(o, st, S, cols=[i1, i2])
    above = r["order"][:int(np.flatnonzero(r["order"] == k)[0])]
    exc = np.array([np.max(np.abs(g[off[s]:off[s + 1]] - 16)) / 0.01 for s in above])
    assert r["col"][k] == i1 and np.all(exc > 70), exc
