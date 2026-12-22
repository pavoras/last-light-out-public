"""S3 per-source detectors: kernels against the numpy reference, exact arithmetic,
invariances, injected events, sign conventions (S2/S3 spec section 6, items 6 and 7)."""
import numpy as np
import numba
import pytest

from bench_detect import synth_v
from lastlightout import detect as D
from lastlightout import detect_kernels as K
from lastlightout import detect_ref as R

CFG = D.load_config()
L, W, PAR = D.params(CFG)
TAB = D.sigma_table()
NAN = np.nan


def gaia_times(rng, n_src, n_lo=40, n_hi=80):
    """Gaia-like visit times from the benchmark generator (decoded, 1/32 d grid)."""
    v = synth_v(n_src, seed=int(rng.integers(1 << 30)), n_lo=n_lo, n_hi=n_hi)
    return v["off"], 1660.0 + v["t_q"] / 32.0


def flat(off, t, sigma, rng, mag=16.0):
    n = t.size
    g = mag + rng.normal(0, sigma, n)
    e = np.full(n, sigma)
    return g, e


def run1(t, g, e, bp=None, ebp=None, rp=None, erp=None, kappa=1.0, cfloor=0.0):
    n = len(t)
    nan = np.full(n, NAN)
    off = np.array([0, n])
    F, I = D.run_float(off, t, g, e, nan if bp is None else bp, nan if ebp is None else ebp,
                       nan if rp is None else rp, nan if erp is None else erp, kappa, cfloor, CFG, noise_flag=0)
    return dict(zip(D.F_NAMES, F[0])), dict(zip(D.I_NAMES, (int(x) for x in I[0])))


def test_column_names_and_config():
    assert len(set(D.F_NAMES)) == K.NF and len(set(D.I_NAMES)) == K.NI
    assert all(n in D.FCOL or n in D.DFCOL for n in D.SCORE_NAMES)
    assert {"d1_S", "d2_S"} <= set(D.SCORE_NAMES)
    assert list(L) == [20.0 * 2 ** k for k in range(7)]
    assert np.allclose(W, 10.0 * 200.0 ** (np.arange(12) / 11.0), atol=6e-5)
    assert np.allclose(CFG["d_lengths_d"], 20.0 * 2.0 ** (np.arange(13) / 2.0), atol=1e-6)
    # templates: tabulated piecewise form equals the formulas, incl. both asymmetric ones
    v = np.linspace(0, 1, 801)[:-1]
    for tpl in range(4):
        b = np.floor(4 * v).astype(int)
        h = K.ALPHA[tpl, b] + K.BETA[tpl, b] * (4 * v - b)
        assert np.allclose(h, R.template(tpl, v), atol=1e-15)
    assert np.allclose(R.template(2, v) + R.template(3, v), 1.0)


def _mixed_block(seed=11, n_src=60):
    """Sources with Gaia-like and continuous sampling, NaNs, absent bands, mixed noise."""
    rng = np.random.default_rng(seed)
    off, t = gaia_times(rng, n_src, 8, 90)
    n = t.size
    cont = np.repeat(rng.random(n_src) < 0.5, np.diff(off))
    jitter = np.where(cont, rng.uniform(0, 0.03, n), 0.0)   # off the 1/32 d grid
    t = t + jitter
    sig = np.repeat(10 ** rng.uniform(-3, -1.3, n_src), np.diff(off))
    g = 17.0 + rng.normal(0, 1, n) * sig * np.repeat(rng.uniform(0.7, 2.0, n_src), np.diff(off))
    eg = sig * rng.uniform(0.8, 1.25, n)
    bp = 17.5 + rng.normal(0, 3, n) * sig + 0.6 * (g - 17.0)
    rp = 16.5 + rng.normal(0, 3, n) * sig + 0.3 * (g - 17.0)
    ebp = 3 * sig * rng.uniform(0.8, 1.25, n)
    erp = 3 * sig * rng.uniform(0.8, 1.25, n)
    g[rng.random(n) < 0.05] = NAN
    eg[rng.random(n) < 0.01] = NAN
    bp[rng.random(n) < 0.15] = NAN
    erp[rng.random(n) < 0.1] = 0.0
    # heavy events in some sources so that maxima are not all noise
    for s in range(0, n_src, 4):
        a, b = off[s], off[s + 1]
        m = (t[a:b] > t[a] + 300) & (t[a:b] < t[a] + 300 + 60 * (1 + s % 5))
        g[a:b][m] += 0.3 * (-1) ** (s // 4)
    kappa = rng.uniform(0.8, 1.6, (n_src, 3))
    cfl = rng.uniform(0.0, 0.004, (n_src, 3))
    return off, t, g, eg, bp, ebp, rp, erp, kappa, cfl


def test_kernels_match_bruteforce_reference():
    off, t, g, eg, bp, ebp, rp, erp, kappa, cfl = _mixed_block()
    F, I = D.run_float(off, t, g, eg, bp, ebp, rp, erp, kappa, cfl, CFG, noise_flag=0)
    n_scored = n_tied = 0
    for s in range(off.size - 1):
        sl = slice(off[s], off[s + 1])
        Fr, Ir = R.detect_source(t[sl], g[sl], eg[sl], kappa[s, 0], cfl[s, 0], L, W, PAR)
        assert I[s, K.I_STATUS] == Ir[K.I_STATUS] and I[s, K.I_N] == Ir[K.I_N]
        cols = R.TIE_FREE_F
        assert np.array_equal(np.isnan(F[s, cols]), np.isnan(Fr[cols]))
        if not I[s, K.I_STATUS] & 1:
            assert np.all(np.isnan(F[s])) and np.all(I[s, 2:] == -1)
            continue
        n_scored += 1
        assert np.allclose(F[s, cols], Fr[cols], rtol=1e-9, atol=1e-9)
        p = R.prep(t[sl], g[sl], eg[sl], kappa[s, 0], cfl[s, 0], PAR)
        allw = R.scan_all(p["T"], p["X"], p["W"], p["s"], L)
        for c in range(4):
            ki = I[s, K.I_T12 + c * 4:K.I_T12 + c * 4 + 4]
            fi = F[s, K.F_T12 + c * 3:K.F_T12 + c * 3 + 3]
            if np.array_equal(ki, Ir[K.I_T12 + c * 4:K.I_T12 + c * 4 + 4]):
                assert np.allclose(fi, Fr[K.F_T12 + c * 3:K.F_T12 + c * 3 + 3], rtol=1e-9, atol=1e-9)
            else:   # exact tie between windows: the kernel's window must reach the maximum
                n_tied += 1
                row = allw[(allw[:, 0] == ki[0]) & (allw[:, 1] == ki[1]) & (allw[:, 2] == ki[2])]
                assert row.shape[0] == 1 and row[0, 3] == ki[3]
                sgn = 1.0 if c < 2 else -1.0
                assert abs(sgn * row[0, 4 + 2 * (c % 2)] - fi[0]) < 1e-9
                assert abs(row[0, 5 + 2 * (c % 2)] - fi[1]) < 1e-9
                sl_ref = R.loo(p["T"], p["X"], p["W"], p["s"], L, int(ki[0]), int(ki[1]),
                               int(ki[2]), sgn, c % 2 == 0)
                assert abs(sl_ref - fi[2]) < 1e-9
        # T3 split indices and T4 templates (ties between different splits do not occur)
        assert np.array_equal(I[s, K.I_CP:K.I_CP + 4], Ir[K.I_CP:K.I_CP + 4])
        assert np.array_equal(I[s, K.I_T4:K.I_T4 + 6], Ir[K.I_T4:K.I_T4 + 6])
        assert np.allclose(F[s, K.F_T4:K.F_T4 + 4], Fr[K.F_T4:K.F_T4 + 4], rtol=1e-9, atol=1e-9)
        col, ncol = R.colour_source(t[sl], g[sl], eg[sl], bp[sl], ebp[sl], rp[sl], erp[sl],
                                    kappa[s], cfl[s], L, W, PAR, F[s], I[s])
        assert I[s, K.I_NCOL] == ncol
        assert np.array_equal(np.isnan(col), np.isnan(F[s, K.F_CSLOPE:]))
        assert np.allclose(col, F[s, K.F_CSLOPE:], rtol=1e-9, atol=1e-10, equal_nan=True)
    assert n_scored >= 50
    assert np.isfinite(F[:, K.F_CSLOPE]).sum() >= 30


def test_exact_arithmetic_hand_built_source():
    t = np.array([0, 10, 20, 30, 42, 46, 60, 70, 80, 90], float) + 1700.0
    g = np.array([16, 16, 16, 16, 16.5, 16.5, 16, 16, 16, 16], float)
    e = np.full(10, 0.25)
    F, I = run1(t, g, e)
    assert I["status"] == K.STATUS_SCORED | K.STATUS_SFLOOR and I["n_g"] == 10
    assert F["med_g"] == 16.0 and F["s_src"] == 0.125
    # the two faint visits alone in a 20 d box: sum(w x) = 16, sum(w) = 32
    assert F["t1_g_S"] == 16.0 / np.sqrt(32.0)
    assert F["t1_g_A"] == 0.5 and F["t1_g_Sloo"] == 2.0
    assert (I["t1_g_k"], I["t1_g_a"], I["t1_g_tpl"], I["t1_g_nin"]) == (0, 7, 0, 2)
    assert F["t1_s_S"] == 1.0 / np.sqrt(2.0) / 0.125 and F["t1_s_A"] == 0.5
    assert F["t1_s_Sloo"] == 0.5 / 0.125
    assert F["t2_g_S"] == 0.0 and F["t2_s_S"] == 0.0
    assert F["eplus_g"] == -5.0 / np.sqrt(12.5)
    # change point: best split has the pair on one side with as few zeros as possible
    assert F["cp_fade_g"] > 0 and I["cp_fade_g_k"] == 4
    stored = D.round_scores(np.array([F["t1_g_S"], F["t1_s_S"]]))
    assert stored.dtype == np.float32
    assert stored.tobytes() == np.array([2.828, 5.657], np.float32).tobytes()


def test_v_path_equals_float_path_and_is_thread_and_order_invariant():
    v = synth_v(700, seed=5, n_lo=3, n_hi=90)
    rng = np.random.default_rng(2)
    # events so that the scores are not only noise
    v["g_q"] = v["g_q"].copy()
    v["g_q"][rng.random(v["g_q"].size) < 0.01] += 3000
    n = 700
    kappa = rng.uniform(0.9, 1.5, (n, 3))
    cfl = rng.uniform(0, 0.003, (n, 3))
    F, I = D.run_v(v, kappa, cfl, CFG, TAB, noise_flag=0)
    fl = D.decode_v_float(v, TAB)
    F2, I2 = D.run_float(*fl, kappa, cfl, CFG, noise_flag=0)
    assert F.tobytes() == F2.tobytes() and I.tobytes() == I2.tobytes()
    assert 0 < (I[:, 0] & 1).sum() and ((I[:, 0] & 1) == 0).sum() > 0
    nthr = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        F1, I1 = D.run_v(v, kappa, cfl, CFG, TAB, noise_flag=0)
    finally:
        numba.set_num_threads(nthr)
    assert F.tobytes() == F1.tobytes() and I.tobytes() == I1.tobytes()
    # source order
    perm = rng.permutation(n)
    off = fl[0]
    idx = np.concatenate([np.arange(off[s], off[s + 1]) for s in perm])
    offp = np.zeros(n + 1, np.int64)
    np.cumsum(np.diff(off)[perm], out=offp[1:])
    Fp, Ip = D.run_float(offp, *(a[idx] for a in fl[1:]), kappa[perm], cfl[perm], CFG, noise_flag=0)
    assert Fp.tobytes() == F[perm].tobytes() and Ip.tobytes() == I[perm].tobytes()


def test_eligibility_and_unsorted():
    t = 1700.0 + 30.0 * np.arange(12)
    g = np.full(12, 15.0)
    g[7:] = NAN
    F, I = run1(t, g, np.full(12, 0.01))
    assert I["status"] == 0 and I["n_g"] == 7 and all(np.isnan(x) for x in F.values())
    g[7] = 15.0
    F, I = run1(t, g, np.full(12, 0.01))
    assert I["status"] & 1 and I["n_g"] == 8
    F, I = run1(t[::-1].copy(), np.full(12, 15.0), np.full(12, 0.01))
    assert I["status"] == K.STATUS_UNSORTED and np.isnan(F["t1_g_S"])
    # empty source inside a block
    off = np.array([0, 0, 12])
    F, I = D.run_float(off, t, np.full(12, 15.0), np.full(12, 0.01), *([np.full(12, NAN)] * 4), 1.0, 0.0, noise_flag=0)
    assert I[0, 0] == 0 and I[0, 1] == 0 and I[1, 0] & 1


def test_single_box_score_is_standard_normal_under_the_null():
    """One fixed box window per source on white noise with the quoted errors: N(0,1)."""
    rng = np.random.default_rng(3)
    off, t = gaia_times(rng, 1500)
    z = []
    for s in range(off.size - 1):
        T = t[off[s]:off[s + 1]]
        sig = rng.uniform(0.005, 0.02, T.size)
        X = rng.normal(0, sig)
        Rw = R.scan_all(T, X, 1.0 / sig ** 2, 1.0, L[3:4])
        box = Rw[(Rw[:, 2] == 0) & (Rw[:, 3] >= 4)]
        z.append(box[len(box) // 2, 4])
    z = np.array(z)
    assert abs(z.mean()) < 0.08 and 0.93 < z.std() < 1.07
    assert 0.02 < (np.abs(z) > 2).mean() < 0.075


def test_window_scores_null_with_median_subtraction_including_edge_windows():
    """The kernel path subtracts the source median (``prep``; kernel == reference to 1e-9).
    The median shares the window's own visits, so a window score has variance
    1 - (2 - pi/2) f for a window holding a fraction f of the visits: never above 1.
    First, middle and last windows (edge windows overhang the series ends), all templates."""
    rng = np.random.default_rng(31)
    off, t = gaia_times(rng, 1500, 30, 80)
    zs = {"first": [], "mid": [], "last": []}
    zss = []
    for s in range(off.size - 1):
        T = t[off[s]:off[s + 1]]
        sig = rng.uniform(0.005, 0.02, T.size)
        P = R.prep(T, 16.0 + rng.normal(0, sig), sig, 1.0, 0.0, PAR)
        Rw = R.scan_all(P["T"], P["X"], P["W"], P["s"], L[2:3])
        tpl = s % 4
        rows = Rw[(Rw[:, 2] == tpl) & np.isfinite(Rw[:, 4])]
        a = rows[:, 1]
        for key, r in (("first", rows[a == a.min()]), ("last", rows[a == a.max()]),
                       ("mid", rows[np.abs(a - np.median(a)) <= 0.5])):
            if len(r):
                zs[key].append(r[0, 4])
        zss.append(rows[len(rows) // 2, 6])
    for key, z in zs.items():
        z = np.array(z)
        assert z.size > 1000 and abs(z.mean()) < 0.08, key
        assert 0.85 < z.std() < 1.04 and (np.abs(z) > 3).mean() < 0.006, (key, z.std())
    # source-scale version: s_src = 1.4826 MAD/c(n) is median-unbiased, but 1/s_src has a
    # mean above 1/sigma, so the s-scaled score is t-like (heavier tails, std ~1.1-1.2 at
    # n = 30-80); the per-class empirical tails absorb this
    zss = np.array(zss)
    assert abs(zss.mean()) < 0.08 and 0.9 < zss.std() < 1.25


def test_kernel_null_max_scores_and_source_scale_floor():
    """Kernel T1/T2 on white noise: maxima symmetric and of similar size across n; the
    source scale with c(n) rarely hits the floor at n = 8 (it did for 14 % without c(n))."""
    rng = np.random.default_rng(32)
    q = {}
    for n in (8, 20, 60):
        off, t = gaia_times(rng, 3000, n, n)
        g = 16.0 + rng.normal(0, 0.01, t.size)
        nan = np.full(t.size, NAN)
        F, I = D.run_float(off, t, g, np.full(t.size, 0.01), nan, nan, nan, nan, 1.0, 0.0, CFG, noise_flag=0)
        t1 = F[:, D.FCOL["t1_g_S"]]
        t2 = F[:, D.FCOL["t2_g_S"]]
        assert np.all(np.isfinite(t1)) and np.all(np.isfinite(t2))
        q[n] = (np.quantile(t1, 0.99), np.quantile(t2, 0.99))
        assert abs(q[n][0] - q[n][1]) < 0.4
        fl = (I[:, D.ICOL["status"]] & K.STATUS_SFLOOR).astype(bool).mean()
        if n == 8:
            assert fl < 0.1, fl                  # 8 %: the MAD of 8 values is noisy
        ss = F[:, D.FCOL["s_src"]] / 0.01
        assert abs(np.median(ss) - 1) < 0.06, (n, np.median(ss))
    assert all(2.5 < x < 5.5 for v in q.values() for x in v)


def _inject(T, s0, L0, tpl, amp):
    v = (T - s0) / L0
    h = np.where((v >= 0) & (v < 1), R.template(tpl, np.clip(v, 0, 1)), 0.0)
    return amp * h


@pytest.mark.parametrize("tpl", [0, 1, 2, 3])
@pytest.mark.parametrize("sign", [1, -1])
def test_injected_events_are_recovered_with_length_position_and_sign(tpl, sign):
    rng = np.random.default_rng(100 + tpl)
    off, t = gaia_times(rng, 40, 55, 80)
    ok = same_tpl = near = 0
    for s in range(off.size - 1):
        T = t[off[s]:off[s + 1]]
        kin = int(rng.integers(2, 6))
        L0 = 20.0 * 2 ** kin
        s0 = rng.uniform(T[0] + 100, T[-1] - 100 - L0)
        sig = 0.01
        x = rng.normal(0, sig, T.size) + _inject(T, s0, L0, tpl, sign * 0.15)
        nin = int(((T >= s0) & (T < s0 + L0)).sum())
        if nin < 4:
            continue
        F, I = run1(T, 16.0 + x, np.full(T.size, sig))
        d = "t1" if sign > 0 else "t2"
        o = "t2" if sign > 0 else "t1"
        for sc in ("g", "s"):
            assert F[f"{d}_{sc}_S"] > 3.0 * F[f"{o}_{sc}_S"]       # direction
        assert F[f"{d}_g_S"] > 11.0
        assert np.sign(F[f"{d}_g_A"]) == sign
        k = I[f"{d}_g_k"]
        start = T[0] + I[f"{d}_g_a"] * L[k] / 4
        # one dyadic step; an asymmetric event concentrates its signal at one end, so on
        # sparse sampling a window two steps shorter can win
        assert abs(k - kin) <= (1 if tpl < 2 else 2)
        if k == kin:
            # the grid step is L/4; sparse sampling can shift the best start further (for a
            # ramp up to one length: the support rule needs two visits where h >= 1/4)
            assert abs(start - s0) <= (L0 / 2 if tpl < 2 else L0)
            near += abs(start - s0) <= L0 / 4
            ok += 1
            same_tpl += I[f"{d}_g_tpl"] == tpl
        else:
            assert start < s0 + L0 and start + L[k] > s0            # overlaps the event
    assert ok >= 15
    assert near >= 0.8 * ok                                         # position within L/4
    assert same_tpl >= 0.6 * ok


def test_smooth_bump_goes_to_t4_and_t2_not_t1():
    rng = np.random.default_rng(7)
    off, t = gaia_times(rng, 25, 55, 80)
    for s in range(off.size - 1):
        T = t[off[s]:off[s + 1]]
        kw = int(rng.integers(3, 8))
        w = W[kw]
        tc = rng.uniform(T[0] + 200, T[-1] - 200)
        x = rng.normal(0, 0.01, T.size) - 0.2 / (1 + ((T - tc) / w) ** 2)
        if ((T > tc - w) & (T < tc + w)).sum() < 4:
            continue
        F, I = run1(T, 16.0 + x, np.full(T.size, 0.01))
        assert F["t4_g_S"] > 15 and F["t4_s_S"] > 5 and F["t2_g_S"] > 8
        assert F["t4_g_A"] < 0
        assert F["t4_g_S"] >= 0.8 * F["t2_g_S"]
        assert abs(I["t4_g_k"] - kw) <= 1
        wk = W[I["t4_g_k"]]
        centre = (T[0] - wk) + I["t4_g_ci"] * 0.5 * wk
        assert abs(centre - tc) <= max(w, wk)
        assert F["eplus_g"] > 5 and F["rho1z_g"] > 3
    # a dip is not a T4 detection
    T = t[off[0]:off[1]]
    x = rng.normal(0, 0.01, T.size) + 0.2 / (1 + ((T - T[30]) / 60.0) ** 2)
    F, I = run1(T, 16.0 + x, np.full(T.size, 0.01))
    assert F["t1_g_S"] > 15 and F["t4_g_S"] < 0.5 * F["t1_g_S"]


def test_peak_outside_the_series_and_partly_covered_dip():
    rng = np.random.default_rng(8)
    off, t = gaia_times(rng, 1, 70, 80)
    T = t
    sig = 0.005
    # box dip that began 100 d before the first visit and covers the first 60 d
    x = rng.normal(0, sig, T.size) + np.where(T < T[0] + 60, 0.2, 0.0)
    F, I = run1(T, 16 + x, np.full(T.size, sig))
    assert F["t1_g_S"] > 20
    k, a = I["t1_g_k"], I["t1_g_a"]
    assert a < 0 or L[k] / 4 * (a + 4) <= 80          # an overhanging or just-fitting window
    assert T[0] + a * L[k] / 4 + L[k] <= T[0] + 60 + L[k] / 4
    # brightening bump peaking 80 d after the last visit (width 180 d)
    x = rng.normal(0, sig, T.size) - 0.3 / (1 + ((T - (T[-1] + 80)) / 180.0) ** 2)
    F, I = run1(T, 16 + x, np.full(T.size, sig))
    wk = W[I["t4_g_k"]]
    centre = (T[0] - wk) + I["t4_g_ci"] * 0.5 * wk
    assert F["t4_g_S"] > 20 and centre > T[-1]


def test_one_visit_spike_high_score_low_leave_one_out():
    rng = np.random.default_rng(9)
    off, t = gaia_times(rng, 1, 60, 70)
    x = rng.normal(0, 0.01, t.size)
    x[25] += 0.3
    F, I = run1(t, 16 + x, np.full(t.size, 0.01))
    assert F["t1_g_S"] > 20 and F["t1_g_Sloo"] < 4
    assert F["t1_s_S"] > 10 and F["t1_s_Sloo"] < 4
    x[25] -= 0.6
    F, I = run1(t, 16 + x, np.full(t.size, 0.01))
    assert F["t2_g_S"] > 20 and F["t2_g_Sloo"] < 4


def test_t3_step_location_trend_and_signs():
    rng = np.random.default_rng(10)
    off, t = gaia_times(rng, 1, 60, 70)
    n = t.size
    sig = 0.005
    x = rng.normal(0, sig, n)
    x[37:] += 0.05
    F, I = run1(t, 16 + x, np.full(n, sig))
    assert I["cp_fade_g_k"] == 37 and I["cp_fade_s_k"] == 37
    assert F["cp_fade_g"] > 20 and F["cp_fade_g"] > 5 * F["cp_bright_g"]
    x[37:] -= 0.1
    F, I = run1(t, 16 + x, np.full(n, sig))
    assert I["cp_bright_g_k"] == 37 and F["cp_bright_g"] > 20
    # linear fade of 0.1 mag over the series; an end outlier moves only the plain trend
    x = rng.normal(0, sig, n) + 0.1 * (t - t[0]) / (t[-1] - t[0])
    F, I = run1(t, 16 + x, np.full(n, sig))
    assert F["trend_g"] > 20 and F["trend_s"] > 5
    assert abs(F["slope_g"] - 0.1 / (t[-1] - t[0])) < 0.1 * F["slope_g"]
    x = rng.normal(0, sig, n)
    F0, _ = run1(t, 16 + x, np.full(n, sig))
    x[-1] += 1.0
    F1, _ = run1(t, 16 + x, np.full(n, sig))
    assert F1["trend_g"] - F0["trend_g"] > 20 and abs(F1["trendw_g"] - F0["trendw_g"]) < 3


def test_group_scaling_uses_the_noise_model_inputs():
    """kappa and the floor rescale (g) scores exactly; (s) scores do not depend on kappa
    (as long as the source-scale floor is not hit)."""
    rng = np.random.default_rng(12)
    off, t = gaia_times(rng, 1, 60, 70)
    x = rng.normal(0, 0.01, t.size)
    x[20:24] += 0.05
    e = np.full(t.size, 0.01)
    F1, I1 = run1(t, 16 + x, e, kappa=1.0)
    F2, I2 = run1(t, 16 + x, e, kappa=2.0)
    assert abs(F2["t1_g_S"] - F1["t1_g_S"] / 2) < 1e-12 and F2["t1_s_S"] == F1["t1_s_S"]
    F3, _ = run1(t, 16 + x, e, kappa=1.0, cfloor=np.sqrt(3.0) * 0.01)
    assert abs(F3["t1_g_S"] - F1["t1_g_S"] / 2) < 1e-9
    assert not I1["status"] & K.STATUS_SFLOOR


def test_colour_grey_versus_chromatic_event():
    rng = np.random.default_rng(13)
    off, t = gaia_times(rng, 1, 70, 80)
    n = t.size
    ev = np.where((t > t[0] + 500) & (t < t[0] + 820), 0.2, 0.0)
    eg, ex = np.full(n, 0.003), np.full(n, 0.01)
    g = 16 + rng.normal(0, 0.003, n) + ev
    for cbp, crp in ((1.0, 1.0), (1.6, 0.7)):
        bp = 16.5 + rng.normal(0, 0.01, n) + cbp * ev
        rp = 15.5 + rng.normal(0, 0.01, n) + crp * ev
        F, I = run1(t, g, eg, bp, ex, rp, ex)
        assert abs(F["t1_dbp"] - cbp * F["t1_g_A"]) < 5 * F["t1_ebp"] + 0.01
        assert abs(F["t1_drp"] - crp * F["t1_g_A"]) < 5 * F["t1_erp"] + 0.01
        assert abs(F["col_slope"] - (cbp - crp)) < 5 * F["col_slope_err"] + 0.02
        assert I["n_col"] == n
    # too few BP visits: no BP amplitude, no slope, RP still there
    bp[4:] = NAN
    F, I = run1(t, g, eg, bp, ex, rp, ex)
    assert np.isnan(F["t1_dbp"]) and np.isnan(F["col_slope"]) and np.isfinite(F["t1_drp"])


def test_missed_visit_statistics():
    rng = np.random.default_rng(14)
    nv = rng.integers(0, 60, 300)
    off = np.zeros(301, np.int64)
    np.cumsum(nv, out=off[1:])
    p = rng.uniform(0.3, 0.999, off[-1])
    present = (rng.random(off[-1]) < p).astype(np.uint8)
    F, I = D.run_miss(off, p, present, CFG)
    for s in range(300):
        sl = slice(off[s], off[s + 1])
        assert I[s, 0] == nv[s] and I[s, 1] == (present[sl] == 0).sum()
        if nv[s] == 0:
            assert np.all(np.isnan(F[s]))
            continue
        z, best, tail = R.miss_source(p[sl], -np.log(1 - p[sl]), present[sl], CFG["miss_lnq_max"])
        assert np.allclose(F[s], [z, best, tail], rtol=1e-12, atol=1e-12)
    # disappearance: all epochs after a date missed -> tail = hand sum of -ln(1 - p)
    p = np.array([0.9, 0.9, 0.5, 0.8, 0.9])
    F, I = D.run_miss(np.array([0, 5]), p, np.array([1, 1, 0, 0, 0]), CFG)
    hand = np.log(2.0) + np.log(5.0) + np.log(10.0)
    assert abs(F[0, 2] - hand) < 1e-12 and abs(F[0, 1] - hand) < 1e-12 and I[0, 1] == 3
    assert abs(F[0, 0] - (3 - 1.0) / np.sqrt(0.09 * 3 + 0.25 + 0.16)) < 1e-12
    # a present last epoch gives tail 0 but keeps the longest run; p = 1 is capped
    F, I = D.run_miss(np.array([0, 5]), np.array([0.9, 1.0, 0.5, 0.8, 0.9]),
                      np.array([1, 0, 0, 1, 1]), CFG)
    assert F[0, 2] == 0.0 and abs(F[0, 1] - (CFG["miss_lnq_max"] + np.log(2.0))) < 1e-12


def test_v_adapter_accepts_vproduct_header_names_and_absent_bands():
    v = synth_v(50, seed=6)
    h = {k: a for k, a in v.items() if k not in ("ref", "k", "off")}
    h["n_visits"] = np.diff(v["off"]).astype(np.uint16)
    for b, name in enumerate(("g", "bp", "rp")):
        h["ref_" + name] = v["ref"][:, b].copy()
        h["k_" + name] = v["k"][:, b].copy()
    F, I = D.run_v(v, 1.0, 0.0, cfg=CFG, sig_table=TAB, noise_flag=0)
    F2, I2 = D.run_v(h, 1.0, 0.0, cfg=CFG, sig_table=TAB, noise_flag=0)
    assert F.tobytes() == F2.tobytes() and I.tobytes() == I2.tobytes()
    # source 0 without RP (k = 255, all q absent), source 1 without G
    h["k_rp"][0] = 255
    h["k_g"][1] = 255
    F3, I3 = D.run_v(h, 1.0, 0.0, cfg=CFG, sig_table=TAB, noise_flag=0)
    assert np.isnan(F3[0, D.FCOL["t1_drp"]]) and np.isfinite(F3[0, D.FCOL["t1_dbp"]])
    assert F3[0, D.FCOL["t1_g_S"]] == F[0, D.FCOL["t1_g_S"]]
    assert I3[1, 0] == 0 and I3[1, 1] == 0
    fl = D.decode_v_float(h, TAB)
    F4, I4 = D.run_float(*fl, 1.0, 0.0, cfg=CFG, noise_flag=0)
    assert F3.tobytes() == F4.tobytes() and I3.tobytes() == I4.tobytes()


@pytest.mark.parametrize("e_small", [1e-8, 1e-4, 2e-3])
def test_t3_right_sums_without_cancellation(e_small):
    # review case: weights differing by up to 1e16 between the two sides of the split; W - W_L
    # cancelled (wrong value, or a zero division that crashed the kernel)
    t = np.arange(8) * 10.0
    g = np.array([15.0] * 5 + [16.0] * 3)
    e = np.array([e_small] * 5 + [1.0] * 3)
    F, I = D.run_float(np.array([0, 8]), t, g, e, *([np.full(8, NAN)] * 4), 1.0, 0.0, CFG, noise_flag=0)
    Fr, Ir = R.detect_source(t, g, e, 1.0, 0.0, L, W, PAR)
    sl = slice(K.F_CP, K.F_CP + 4)
    assert np.all(np.isfinite(F[0, sl]))
    assert np.allclose(F[0, sl], Fr[sl], rtol=1e-9, atol=0)
    assert np.array_equal(I[0, K.I_CP:K.I_CP + 4], Ir[K.I_CP:K.I_CP + 4])


def test_last_window_start_is_t_end_minus_quarter():
    # review case: a window starting at the last quarter (beyond the spec's last start
    # t_end - L/4) matched the final up-turn alone and gave T1 = sqrt(2)
    t = np.array([0, 50, 100, 150, 200, 298, 300, 303.0])
    x = np.array([0, 0, 0, 0, 0, -1, 1, 1.0])
    f, _ = run1(t, 16.0 + x, np.ones(8))
    assert abs(f["t1_g_S"] - 1.0102) < 1e-4
    Fr, _ = R.detect_source(t, 16.0 + x, np.ones(8), 1.0, 0.0, L, W, PAR)
    assert np.isclose(Fr[K.F_T12], f["t1_g_S"], rtol=1e-12)


def test_d6_missing_query_feature_is_imputed_like_the_reference():
    ref = np.array([[NAN], [0.0], [0.0], [0.0], [1.0]])
    out = D.run_d6(np.array([[NAN], [0.0]]), ref, kth=1, cfg=CFG)
    assert out[0] == 0.0 and out[1] == 0.0


def test_noise_flags_are_carried_into_the_status_column():
    rng = np.random.default_rng(5)
    off, t = gaia_times(rng, 4)
    g, e = flat(off, t, 0.01, rng)
    nan = np.full(t.size, NAN)
    flag = np.array([0, 1, 2, 3], np.uint8)
    F, I = D.run_float(off, t, g, e, nan, nan, nan, nan, 1.0, 0.0, CFG, noise_flag=flag)
    st = I[:, K.I_STATUS]
    assert np.all(st & K.STATUS_SCORED)
    assert list((st & D.STATUS_FALLBACK) > 0) == [False, True, False, True]
    assert list((st & D.STATUS_SMALLGROUP) > 0) == [False, False, True, True]
    dcfg = D.d_settings(CFG)
    Id = D.run_search(off, t, g, e, nan, nan, nan, nan, 1.0, 0.0, dcfg, noise_flag=flag)[1]
    assert list(Id[:, 0] >> 3) == [0, 1, 2, 3]
    with pytest.raises(TypeError):
        D.run_search(off, t, g, e, nan, nan, nan, nan, cfg=dcfg)    # no silent kappa = 1
