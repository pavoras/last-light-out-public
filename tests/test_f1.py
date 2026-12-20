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
    w = {"b0|m0|d0": 1.0, "b0|m1|d0": 0.0, "b1|m2|d1": 3.0, "b2|m0|d0": 4.0, "b1|m3|d1": 9.0}
    tw = f1.weighted(res, w, [0, 1, 2])
    assert tw["value"].iloc[0] == pytest.approx((0.2 * 1 + 0.4 * 3) / 4)
    assert tw["weight_coverage"].iloc[0] == pytest.approx(4 / 8)            # b2|m0|d0 has no data


def test_verdict_thresholds():
    assert f1.verdict(0.30) == "pass"
    assert f1.verdict(0.2999) == "restrict"
    assert f1.verdict(0.10) == "restrict"
    assert f1.verdict(0.0999) == "stop"
    assert f1.verdict(float("nan")) == "undetermined"
