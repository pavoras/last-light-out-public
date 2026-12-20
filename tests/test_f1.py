"""F1 core: visit grouping and recovery fractions on schedules with analytic answers.

Regular schedule: N visits at t_k = (k + 1/2) P, mission [0, NP], starts uniform over
[-D, NP]. The starts for which a window of length L (box: L = D, offset 0;
triangular: L = D/2, offset D/4) contains >= k visits form the union over j of
(t_{j+k-1} - L, t_j]; its length is (N-2k+1)P + L if kP < L, else
(N-k+1) * max(L-(k-1)P, 0). Fractions are that length / (NP + D).
"""
import numpy as np
import pytest

from lastlightout import f1


def _pandas():
    return pytest.importorskip("pandas", reason="pandas not installed")


def analytic(N, P, L, k, D):
    if k * P < L:
        m = (N - 2 * k + 1) * P + L
    else:
        m = (N - k + 1) * max(L - (k - 1) * P, 0.0)
    return m / (N * P + D)


def regular(N, P, per_visit=1, width=0.0):
    t = np.concatenate([(k + 0.5) * P + np.linspace(0, width, per_visit) for k in range(N)])
    return np.sort(t)


def grid_starts(D, end, n=200_000):
    step = (end + D) / n
    return -D + step * (np.arange(n) + 0.5)


def fractions(t, D, shape, end, k, **kw):
    vid = f1.group_visits(t)
    n_in, bef, aft = f1.simulate(t, vid, grid_starts(D, end), D, shape, **kw)
    ge = n_in >= k
    return ge.mean(), (ge & (bef | aft)).mean(), (ge & bef & aft).mean()


# ------------------------------------------------------------------ visits
def test_group_visits():
    t = np.array([0.0, 0.1, 1.9, 4.0, 5.99, 8.0, 8.5])
    # gaps 0.1, 1.8, 2.1, 1.99, 2.01, 0.5
    assert f1.group_visits(t).tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert f1.group_visits(np.array([0.0, 2.0])).tolist() == [0, 1]       # gap == 2 -> new visit
    assert f1.group_visits(np.array([0.0, 1.999999])).tolist() == [0, 0]
    assert f1.group_visits(np.array([])).size == 0
    with pytest.raises(ValueError):
        f1.group_visits(np.array([1.0, 0.0]))


# --------------------------------------------------------------- analytic box
@pytest.mark.parametrize("D", [30.0, 125.0, 300.0])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_box_regular_schedule(D, k):
    N, P = 20, 50.0
    t = regular(N, P)
    got, _, _ = fractions(t, D, "box", N * P, k)
    assert got == pytest.approx(analytic(N, P, D, k, D), abs=2e-4)


def test_box_short_event_outside_conditions():
    N, P, D = 20, 50.0, 30.0
    t = regular(N, P)
    frac, out, both = fractions(t, D, "box", N * P, 1)
    assert frac == pytest.approx(N * D / (N * P + D), abs=2e-4)
    assert out == pytest.approx(frac, abs=2e-4)                        # N >= 2: always one side
    assert both == pytest.approx((N - 2) * D / (N * P + D), abs=2e-4)  # first/last visit lack one side
    f2, _, _ = fractions(t, D, "box", N * P, 2)
    assert f2 == 0.0


def test_single_visit_never_has_outside_when_in_dip():
    t = regular(1, 500.0)
    frac, out, both = fractions(t, 100.0, "box", 500.0, 1)
    assert frac == pytest.approx(100 / 600, abs=2e-4)
    assert out == 0.0 and both == 0.0


def test_visits_not_transits_are_counted():
    N, P, D = 20, 50.0, 125.0
    t = regular(N, P, per_visit=4, width=0.6)         # 4 transits per visit, within 0.6 d
    for k in (1, 2, 3):
        got, _, _ = fractions(t, D, "box", N * P, k)
        # visits have width 0.6 d: boundary effect at most 0.6 * (#intervals) / (NP + D)
        assert got == pytest.approx(analytic(N, P, D, k, D), abs=0.6 * N / (N * P + D))


# -------------------------------------------------------------- triangular
@pytest.mark.parametrize("k", [1, 2, 3])
def test_triangular_is_central_half_box(k):
    N, P, D = 20, 50.0, 250.0
    t = regular(N, P)
    got, _, _ = fractions(t, D, "triangular", N * P, k)
    assert got == pytest.approx(analytic(N, P, D / 2, k, D), abs=2e-4)


def test_triangular_outside_uses_full_extent():
    # one visit at 500: in the central half for s in (500-3D/4, 500-D/4); never "outside"
    t = np.array([500.0])
    D = 100.0
    vid = f1.group_visits(t)
    n_in, bef, aft = f1.simulate(t, vid, np.array([430.0, 460.0]), D, "triangular")
    assert n_in.tolist() == [1, 1]
    assert not bef.any() and not aft.any()


# --------------------------------------------------------------- faint loss
def test_faint_loss_box():
    N, P, D = 20, 50.0, 40.0
    t = regular(N, P)
    lost, _, _ = fractions(t, D, "box", N * P, 1, G=20.4, depth=0.5, faint_limit=20.7)
    kept, _, _ = fractions(t, D, "box", N * P, 1, G=20.1, depth=0.5, faint_limit=20.7)
    assert lost == 0.0
    assert kept == pytest.approx(N * D / (N * P + D), abs=2e-4)


def test_faint_loss_triangular_partial():
    # G = 20.3, peak 0.5: transits lost where depth > 0.4, i.e. |t - c| < 0.1 D;
    # usable in-dip band 0.1 D <= |t - c| < 0.25 D -> measure 0.3 D per visit
    N, P, D = 20, 50.0, 40.0
    t = regular(N, P)
    got, _, _ = fractions(t, D, "triangular", N * P, 1, G=20.3, depth=0.5, faint_limit=20.7)
    assert got == pytest.approx(N * 0.3 * D / (N * P + D), abs=3e-4)


def test_visit_straddling_dip_edge_is_not_outside():
    D, s = 300.0, np.array([100.0])
    # one visit (99, 100.5): straddles the start -> in-dip, not "before"
    t = np.array([99.0, 100.5])
    n_in, bef, aft = f1.simulate(t, f1.group_visits(t), s, D, "box")
    assert n_in.tolist() == [1] and not bef[0] and not aft[0]
    # one visit (398.5, 400.2): straddles the end s + D = 400 -> in-dip, not "after"
    t = np.array([398.5, 400.2])
    n_in, bef, aft = f1.simulate(t, f1.group_visits(t), s, D, "box")
    assert n_in.tolist() == [1] and not bef[0] and not aft[0]
    # a visit wholly before plus a straddling one: before; wholly after (400 >= s + D): after
    t = np.array([50.0, 51.0, 99.0, 100.5, 400.0, 401.0])
    n_in, bef, aft = f1.simulate(t, f1.group_visits(t), s, D, "box")
    assert n_in.tolist() == [1] and bef[0] and aft[0]
    # triangular: outside still refers to the full extent [s, s + D)
    t = np.array([99.0, 100.5, 160.0])
    n_in, bef, aft = f1.simulate(t, f1.group_visits(t), s, D, "triangular")
    assert n_in.tolist() == [0] and not bef[0] and not aft[0]


def test_in_window_mask_and_run_recovery_drop_out_of_window():
    pd = _pandas()
    assert f1.in_window_mask([0.0, 10.0, 20.0, np.nan], 100.0, 105.0, 120.0).tolist() == \
        [False, True, True, False]
    # a stray time far before the mission must not create a "visit before"
    start_jd, D = 1000.0, 300.0
    t_in = np.array([1500.0, 1600.0, 1700.0])
    src = pd.DataFrame({"source_id": [5], "G": [16.0]})
    kw = dict(start_jd=start_jd, end_jd=3000.0, time_offset_jd=0.0, durations=[D],
              shapes=["box"], n_starts=5000, seed=1, depth=0.5, faint_limit=20.7, visit_gap=2.0)
    a = f1.run_recovery(pd.DataFrame({"source_id": 5, "g_obs_time": t_in}), src, **kw)
    b = f1.run_recovery(pd.DataFrame({"source_id": 5, "g_obs_time": np.r_[10.0, t_in]}), src, **kw)
    pd.testing.assert_frame_equal(a, b)
    assert int(b.n_transits.iloc[0]) == 3


def test_no_transits():
    n_in, bef, aft = f1.simulate(np.zeros(0), np.zeros(0, int), np.array([0.0, 1.0]), 30, "box")
    assert n_in.tolist() == [0, 0] and not bef.any() and not aft.any()


# --------------------------------------------------- end to end, time units
def test_run_recovery_end_to_end_gaia_time():
    pd = _pandas()
    N, P, D = 20, 50.0, 125.0
    start_jd = 2456863.5
    t_jd = start_jd + regular(N, P)
    ep = pd.DataFrame({"source_id": 5, "g_obs_time": t_jd - f1.GAIA_TIME_OFFSET_JD})
    src = pd.DataFrame({"source_id": [5, 6], "G": [16.0, 16.0]})     # 6 has no epochs
    res = f1.run_recovery(ep, src, start_jd=start_jd, end_jd=start_jd + N * P,
                          time_offset_jd=f1.GAIA_TIME_OFFSET_JD, durations=[D], shapes=["box"],
                          n_starts=20_000, seed=3, depth=0.5, faint_limit=20.7, visit_gap=2.0)
    r5 = res[res.source_id == 5].set_index("k")
    for k in (1, 2, 3):
        assert r5.loc[k, "frac"] == pytest.approx(analytic(N, P, D, k, D), abs=0.015)
    assert (res[res.source_id == 6][["frac", "frac_out"]] == 0).all().all()
    assert set(res.columns) >= {"n_visits", "n_transits", "has_epochs"}
    assert int(r5.loc[1, "n_visits"]) == N


def test_starts_reproducible():
    a = f1.draw_starts(f1.source_rng(1, 2**50 + 3, 0), 5, 100, 0, 1000)
    b = f1.draw_starts(f1.source_rng(1, 2**50 + 3, 0), 5, 100, 0, 1000)
    assert np.array_equal(a, b) and a.min() >= -100 and a.max() <= 1000


def test_detect_time_system():
    s, e = f1.iso_to_jd("2014-07-25"), f1.iso_to_jd("2020-01-20")
    assert s == pytest.approx(2456863.5) and e == pytest.approx(2458868.5)
    t_jd = np.linspace(s + 1, e - 1, 500)
    assert f1.detect_time_system(t_jd - 2455197.5, s, e)[0] == "gaia_jd_minus_2455197.5"
    assert f1.detect_time_system(t_jd - 2400000.5, s, e)[0] == "mjd"
    assert f1.detect_time_system(t_jd, s, e)[0] == "jd"
    with pytest.raises(ValueError):
        f1.detect_time_system(np.linspace(0, 100, 50), s, e)


# --------------------------------------------------- aggregation, verdict
def test_weighted_equal_and_table():
    pd = _pandas()
    rows = []
    for band, mag, dens, val, n in [(0, 0, 0, 0.2, 3), (0, 1, 0, 0.6, 1), (1, 2, 1, 0.4, 5), (1, 3, 1, 0.9, 2)]:
        for i in range(n):
            rows.append(dict(duration=300.0, shape="box", k=2, source_id=len(rows), beta_band=band,
                             mag_bin=mag, density_class=dens, frac=val, frac_out=val, frac_both=val))
    res = pd.DataFrame(rows)
    eq = f1.weighted(res, None, [0, 1, 2])
    assert eq["value"].iloc[0] == pytest.approx((0.2 + 0.6 + 0.4) / 3)     # bin 3 excluded
    w = {"b0|m0": 1.0, "b0|m1": 2.0, "b1|m2": 3.0, "b1|m3": 9.0}             # m3: not target
    tw = f1.weighted(res, w, [0, 1, 2])
    assert tw["value"].iloc[0] == pytest.approx((0.2 * 1 + 0.6 * 2 + 0.4 * 3) / 6)
    assert tw["weight_coverage"].iloc[0] == pytest.approx(1.0)
    assert int(tw["n_strata"].iloc[0]) == 3


def test_density_is_not_a_stratum():
    pd = _pandas()
    # one band x mag stratum, sources in two density classes: pooled (mean over sources)
    res = pd.DataFrame(dict(duration=300.0, shape="box", k=2, source_id=[1, 2, 3], beta_band=0,
                            mag_bin=1, density_class=[0, 0, 2], frac=[0.1, 0.1, 0.7],
                            frac_out=[0.1, 0.1, 0.7], frac_both=0.0))
    assert f1.sampled_strata(res, [0, 1, 2]) == {"b0|m1"}
    assert f1.weighted(res, {"b0|m1": 5.0}, [0, 1, 2])["value"].iloc[0] == pytest.approx(0.3)
    # density-keyed weights (the old b|m|d form) are refused, never silently matched
    for bad in ({"b0|m1|d0": 1.0}, {"x": 1.0}, {"b0|m1": -1.0}, {"b0|m1": float("nan")}):
        with pytest.raises(ValueError):
            f1.parse_weights(bad, [0, 1, 2])
    with pytest.raises(ValueError, match="D004"):
        f1.weighted(res, {"b0|m1|d0": 1.0}, [0, 1, 2])


def test_strata_mismatch_both_directions():
    pd = _pandas()
    res = pd.DataFrame(dict(duration=300.0, shape="box", k=2, source_id=[1, 2, 3, 4],
                            beta_band=[0, 1, 2, 2], mag_bin=[0, 1, 3, 2], density_class=0,
                            frac=0.5, frac_out=0.5, frac_both=0.5))
    # sampled target strata: b0|m0, b1|m1, b2|m2 (b2|m3 is outside the target bins)
    w = {"b0|m0": 1.0, "b1|m1": 1.0, "b2|m2": 1.0, "b2|m3": 1.0, "b4|m2": 0.0}
    assert f1.strata_mismatch(res, w, [0, 1, 2]) == ([], [])               # zero weight: not required
    w_extra = dict(w, **{"b3|m2": 2.0})                                     # weighted, no data
    assert f1.strata_mismatch(res, w_extra, [0, 1, 2]) == (["b3|m2"], [])
    w_short = {"b0|m0": 1.0, "b1|m1": 0.0}                                  # b1|m1 zero, b2|m2 absent
    assert f1.strata_mismatch(res, w_short, [0, 1, 2]) == ([], ["b1|m1", "b2|m2"])
    for bad in (w_extra, w_short):
        with pytest.raises(ValueError, match="no data|no weight"):
            f1.weighted(res, bad, [0, 1, 2])
    # allow_mismatch (PROVISIONAL, no verdict): common strata only, coverage reported
    got = f1.weighted(res, w_extra, [0, 1, 2], allow_mismatch=True)
    assert got["value"].iloc[0] == pytest.approx(0.5)
    assert got["weight_coverage"].iloc[0] == pytest.approx(3 / 5)
    assert "no data: b3|m2" in f1.mismatch_message(["b3|m2"], [])


def _boot_res(pd, band_values, n_per_pos=3):
    """Rows for one event: positions with a constant per-source value each. An entry
    (band, mag, vals) adds one position per value; mag may be a tuple of bins, giving
    every position n_per_pos sources in each of those bins."""
    rows, sid = [], 0
    for band, mag, vals in band_values:
        mags = mag if isinstance(mag, tuple) else (mag,)
        for v in vals:
            pos = len({r["pos_id"] for r in rows})
            for m in mags:
                for _ in range(n_per_pos):
                    rows.append(dict(duration=300.0, shape="box", k=2, source_id=sid, pos_id=pos,
                                     beta_band=band, mag_bin=m, density_class=0,
                                     frac=v, frac_out=v, frac_both=v))
                    sid += 1
    return pd.DataFrame(rows)


EV = (300.0, "box", 2)


def test_bootstrap_weighted_constant_within_band():
    pd = _pandas()
    # every position in a band has the same value: every replicate equals the point value
    res = _boot_res(pd, [(0, 0, [0.2, 0.2, 0.2]), (1, 1, [0.8, 0.8])])
    w = {"b0|m0": 1.0, "b1|m1": 3.0}
    point = f1.weighted(res, w, [0, 1, 2])["value"].iloc[0]
    assert point == pytest.approx((0.2 + 3 * 0.8) / 4)
    boot, invalid = f1.bootstrap_weighted(res, w, [0, 1, 2], EV, 50, seed=1)
    assert boot.shape == (50,) and not invalid.any() and np.allclose(boot, point)


def test_bootstrap_weighted_resamples_positions_within_band():
    pd = _pandas()
    # band 0: two positions with values 0 and 1 (same stratum); band 1: constant 0.5.
    # A replicate draws 2 positions with replacement in band 0: stratum mean 0, 0.5 or 1
    # with probabilities 1/4, 1/2, 1/4; weights 1 : 3 -> value (x + 1.5) / 4.
    res = _boot_res(pd, [(0, 0, [0.0, 1.0]), (1, 1, [0.5, 0.5])])
    w = {"b0|m0": 1.0, "b1|m1": 3.0}
    boot, invalid = f1.bootstrap_weighted(res, w, [0, 1, 2], EV, 800, seed=2)
    assert not invalid.any()
    x = boot * 4 - 1.5
    assert np.allclose(np.sort(np.unique(np.round(x, 9))), [0.0, 0.5, 1.0])
    share = [np.mean(np.isclose(x, v)) for v in (0.0, 0.5, 1.0)]
    assert share == pytest.approx([0.25, 0.5, 0.25], abs=0.07)      # sd <= 0.018
    # reproducible for a seed; other events are ignored
    other = res.assign(duration=30.0, frac_out=9.0)
    b2, _ = f1.bootstrap_weighted(pd.concat([res, other]), w, [0, 1, 2], EV, 800, seed=2)
    assert np.array_equal(boot, b2)


def test_bootstrap_keeps_every_band():
    pd = _pandas()
    # band 0 has one position, band 1 has six. Unstratified resampling over all seven
    # would leave band 0 out in (6/7)^7 = 34 % of replicates; stratified it is always in,
    # so no replicate is invalid.
    res = _boot_res(pd, [(0, 0, [0.9]), (1, 1, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])])
    boot, invalid = f1.bootstrap_weighted(res, {"b0|m0": 1.0, "b1|m1": 1.0}, [0, 1, 2], EV, 400, seed=3)
    assert not invalid.any() and np.isfinite(boot).all()
    # equal weights: same strata, same answer
    beq, ieq = f1.bootstrap_weighted(res, None, [0, 1, 2], EV, 400, seed=3)
    assert not ieq.any() and np.allclose(beq, boot)


def test_bootstrap_replicate_with_empty_stratum_is_invalid():
    pd = _pandas()
    # band 0: position A has sources in m0 and m1, position B only in m0. Stratum b0|m1
    # rests on A alone and is empty when both draws pick B: probability 1/4.
    res = _boot_res(pd, [(0, (0, 1), [0.2]), (0, 0, [0.6]), (1, 2, [0.5, 0.5])])
    w = {"b0|m0": 1.0, "b0|m1": 1.0, "b1|m2": 1.0}
    boot, invalid = f1.bootstrap_weighted(res, w, [0, 1, 2], EV, 2000, seed=4)
    assert invalid.mean() == pytest.approx(0.25, abs=0.04)          # sd 0.01
    assert np.isnan(boot[invalid]).all() and np.isfinite(boot[~invalid]).all()
    # valid replicates contain A at least once: b0|m1 = 0.2 always;
    # b0|m0 = 0.2 (A twice) or 0.4 (A and B); value = (b0|m0 + 0.2 + 0.5) / 3
    vals = np.unique(np.round(boot[~invalid], 9))
    assert np.allclose(vals, [(0.2 + 0.7) / 3, (0.4 + 0.7) / 3])
    _, ieq = f1.bootstrap_weighted(res, None, [0, 1, 2], EV, 2000, seed=4)
    assert np.array_equal(ieq, invalid)


def test_verdict_thresholds():
    assert f1.verdict(0.30) == "pass"
    assert f1.verdict(0.2999) == "restrict"
    assert f1.verdict(0.10) == "restrict"
    assert f1.verdict(0.0999) == "stop"
    assert f1.verdict(float("nan")) == "undetermined"
