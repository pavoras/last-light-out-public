"""Run statistic: reference written from the event definition, planted dims, other shapes."""
import json
import math
import os
import statistics

import numpy as np
import pytest

import run_shares as RS
from lastlightout import runstat as R

RULE = R.load_rule()
HERE = os.path.dirname(os.path.abspath(__file__))
FC = {name: i for i, name in enumerate(R.F_NAMES)}
IC = {name: i for i, name in enumerate(R.I_NAMES)}


# ---- reference: the definition, step by step, without shortcuts --------------------------
with open(os.path.join(HERE, "..", "experiments", "S2", "cn_table.json"), encoding="utf-8") as _f:
    _t = json.load(_f)
CN = dict(zip(_t["n"], _t[next(k for k in _t if k.startswith("c"))]))


def scatter(x, p, b, visits):
    mad = statistics.median(abs(x[v] - b) / p[v] for v in visits)
    return max(1.0, 1.4826 * mad / CN[len(visits)])


def level_and_scatter(x, p, i, j):
    """Median and scatter factor of the visits outside i..j; None if they are too few."""
    out = [v for v in range(len(x)) if not i <= v <= j]
    if len(out) < 8 or len(out) < 0.25 * len(x):
        return None
    b = statistics.median(x[v] for v in out)
    return b, scatter(x, p, b, out)


def is_faint(x, p, b, s, v, level):
    return x[v] - b >= 0.07 and (x[v] - b) / (s * p[v]) >= level


def informative_visits(x, p, i, j, b, s):
    """Visits that could show a dim as deep as the median faint visit of the pair."""
    depths = [x[v] - b for v in range(i, j + 1) if is_faint(x, p, b, s, v, 3.0)]
    if not depths:
        return []
    return [v for v in range(len(x)) if 3.0 * s * p[v] <= statistics.median(depths)]


def ends_and_numbers(x, p, i, j, b, s, visits, level, k_min):
    inside = [v for v in visits if i <= v <= j]
    faint = [v for v in inside if is_faint(x, p, b, s, v, level)]
    return (i in faint and j in faint and len(faint) >= k_min
            and len(inside) - len(faint) <= max(1, len(faint) // 4))


def neighbours_normal(x, p, i, j, b, s, visits):
    """The two nearest informative visits of each side exist and are not faint at level 3."""
    left = [v for v in visits if v < i][-2:]
    right = [v for v in visits if v > j][:2]
    return (len(left) == len(right) == 2
            and not any(is_faint(x, p, b, s, v, 3.0) for v in left + right))


def highest(x, p, i, j, b, s, visits, k_min, least):
    """Highest level >= least that meets the conditions on ends and numbers; the state of the
    pair changes only at the levels of its visits."""
    levels = sorted({(x[v] - b) / (s * p[v]) for v in range(i, j + 1)}, reverse=True)
    for level in levels:
        if level >= least and ends_and_numbers(x, p, i, j, b, s, visits, level, k_min):
            return level
    return None


def reference(t, x, p, k_min):
    """None, or the float and the integer values of one star."""
    n = len(x)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            bs = level_and_scatter(x, p, i, j)
            if bs is None:
                continue
            b, s = bs
            if not (is_faint(x, p, b, s, i, 3.0) and is_faint(x, p, b, s, j, 3.0)):
                continue
            visits = informative_visits(x, p, i, j, b, s)
            if neighbours_normal(x, p, i, j, b, s, visits):
                level = highest(x, p, i, j, b, s, visits, k_min, 3.0)
                if level is not None:
                    pairs.append((level, i, j, b, s))
    if not pairs:
        return None
    top, i0, j0 = max(pairs, key=lambda r: (r[0], r[2] - r[1], -r[1]))[:3]
    level, i, j, b, s = max((r for r in pairs if r[1] <= i0 and r[2] >= j0),
                            key=lambda r: (r[2] - r[1], r[0], -r[1]))
    visits = informative_visits(x, p, i, j, b, s)
    faint = [v for v in visits if is_faint(x, p, b, s, v, 3.0)]
    normal = [v for v in visits if v not in faint]
    run = [v for v in faint if i <= v <= j]
    other = [v for v in normal if i <= v <= j]
    before = [t[v] for v in normal if v < i]
    after = [t[v] for v in normal if v > j]
    b_all = statistics.median(x)
    s_all = scatter(x, p, b_all, range(n))
    gaps = [t[w] - t[v] for v, w in zip(run, run[1:])]
    ignored = [v for v in range(i, j + 1) if v not in visits]
    weights = [(s * p[v]) ** -2 for v in ignored]
    mean = math.fsum(w * (x[v] - b) for w, v in zip(weights, ignored)) / sum(weights) if ignored else math.nan
    error = sum(weights) ** -0.5 if ignored else math.nan
    return ([top, level, t[i], t[j], before[-1], after[0],
             statistics.median(x[v] - b for v in run), b, s, b_all, s_all,
             highest(x, p, i, j, b_all, s_all, visits, k_min, 0.0) or 0.0, max(gaps),
             mean, error],
            [len(run), len(other), len(faint) - len(run), j - i + 1 - len(run) - len(other),
             1 + sum(g > 30 for g in gaps)])


def random_series(rng):
    """A short series on coarse grids (ties in magnitude and error, a few in time) with, at
    random, imprecise visits, a dim, a step, a brightening, outliers of both signs and missing magnitudes."""
    n = int(rng.integers(0, 14)) if rng.random() < 0.1 else int(rng.integers(12, 40))
    t = np.sort(rng.choice(rng.choice([60, 200, 2000]), n, replace=False)).astype(float)
    if n > 1 and rng.random() < 0.03:
        t[1] = t[0]
    p = rng.choice([1.0, 1.5, 2.0], n) / rng.choice([64, 128, 256])
    p[rng.random(n) < rng.choice([0.0, 0.1, 0.3])] *= 5
    x = 16 + p * rng.standard_normal(n) * rng.choice([0.5, 1.0, 2.0])
    if n > 5:
        a = int(rng.integers(0, n - 3))
        m = int(rng.integers(3, 12)) if rng.random() < 0.8 else n
        x[a:a + m] += rng.choice([0.1, 0.2, 0.4, 0.4, -0.3]) * rng.choice([1.0, 1.0, 0.0])
        out = rng.random(n) < rng.choice([0.0, 0.05, 0.15])
        x[out] += rng.choice([-0.5, 0.15, 0.5], out.sum())
    x = np.rint(x * 128) / 128
    x[rng.random(n) < 0.02] = np.nan
    return t, x, p


def flat(series):
    off = np.concatenate([[0], np.cumsum([len(s[0]) for s in series])])
    return (off, *(np.concatenate([s[i] for s in series]) for i in range(3)))


def test_equal_to_the_reference():
    rng = np.random.default_rng(31)
    series = [random_series(rng) for _ in range(2500)]
    F, I, status, nvis = R.run_statistic(*flat(series), RULE)
    found = np.zeros(2, int)
    for r, (t, x, p) in enumerate(series):
        ok = np.isfinite(x)
        t, x, p = (a[ok].tolist() for a in (t, x, p))
        assert nvis[r] == len(x)
        if len(set(t)) < len(t):
            assert status[r] == R.EQUAL_TIMES and np.isnan(F[r]).all()
            continue
        refs = [reference(t, x, p, k) for k in (3, 4)] if len(x) >= 12 else [None, None]
        want = R.TOO_FEW if len(x) < 12 else R.NO_RUN if refs[0] is None else R.RUN
        assert status[r] == want
        for c, ref in enumerate(refs):
            if ref is None:
                assert np.isnan(F[r, c]).all() and (I[r, c] == -1).all()
                continue
            found[c] += 1
            m = FC["ignored_depth"]             # a weighted mean can cancel to nearly 0
            np.testing.assert_allclose(np.delete(F[r, c], m), np.delete(ref[0], m), rtol=1e-12, atol=0)
            np.testing.assert_allclose(F[r, c, m], ref[0][m], rtol=1e-12, atol=1e-14)
            assert np.isnan(F[r, c, m]) == (I[r, c, IC["n_ignored_in"]] == 0)
            assert I[r, c].tolist() == ref[1]
    assert found.min() > 400
    assert np.sum(I[:, :, IC["n_ignored_in"]] > 0) > 100
    assert np.sum(I[:, :, IC["n_other_in"]] > 1) > 10
    assert np.sum(status == R.EQUAL_TIMES) > 20
    assert np.sum(status == R.TOO_FEW) > 100 and np.sum(status == R.NO_RUN) > 500


# ---- simulated stars ----------------------------------------------------------------------
N, NV, T_END = 2000, 42, 2000.0


def stars(seed, sigma, shape):
    """(offsets, times, magnitudes, errors), the last three as (N, NV) arrays."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, T_END, (N, NV)), axis=1)
    x = 16 + rng.normal(0, sigma, (N, NV)) + shape(t, rng)
    return np.arange(N + 1) * NV, t, x, np.full((N, NV), sigma)


def run(off, t, x, p):
    return R.run_statistic(off, t.ravel(), x.ravel(), p.ravel(), RULE)


@pytest.mark.parametrize("depth,sigma", [(0.4, 0.01), (0.2, 0.02), (0.12, 0.01)])
def test_planted_dims(depth, sigma):
    rng = np.random.default_rng(5)
    t0 = rng.uniform(100, 900, (N, 1))
    t1 = t0 + rng.uniform(150, 1000, (N, 1))
    off, t, x, p = stars(6, sigma, lambda t, _: depth * ((t >= t0) & (t <= t1)))
    F, I, status, _ = run(off, t, x, p)
    ev = (t >= t0) & (t <= t1)
    first = ev.argmax(1)
    last = NV - 1 - ev[:, ::-1].argmax(1)
    r = np.arange(N)
    for c, k in enumerate((3, 4)):
        can = (ev.sum(1) >= k) & (first >= 2) & (last <= NV - 3) & (ev.sum(1) <= 30)
        assert can.sum() > 1500
        sel = np.isfinite(F[:, c, 0])
        assert np.mean(sel[can]) > 0.99
        assert np.mean(sel[ev.sum(1) < k]) < 0.02
        r = np.flatnonzero(can & sel)
        G = F[r, c]
        exact = ((G[:, FC["t_first"]] == t[r, first[r]]) & (G[:, FC["t_last"]] == t[r, last[r]])
                 & (G[:, FC["t_before"]] == t[r, first[r] - 1])
                 & (G[:, FC["t_after"]] == t[r, last[r] + 1]))
        assert exact.mean() > 0.96
        dur = (t1 - t0)[r, 0]
        inside = ((G[:, FC["t_last"]] - G[:, FC["t_first"]] <= dur)
                  & (G[:, FC["t_after"]] - G[:, FC["t_before"]] >= dur))
        assert inside.mean() > 0.96
        assert abs(np.median(G[:, FC["depth"]]) - depth) < 0.1 * depth
        assert np.mean(I[r, c, IC["n_faint_in"]] == ev[r].sum(1)) > 0.93
        assert np.mean(I[r, c, IC["n_faint_out"]] == 0) > 0.93


# Share of the valid dims selected (table of shares, equal errors) before imprecise visits were
# ignored and more other visits allowed: 10 mmag with k_min 3 and 4, 20 mmag with 3 and 4.
VALID_DIMS_BEFORE = {
    "dim 0.1 mag, 300 d": [1.0, 0.9994, 0.9366, 0.8981],
    "dim 0.1 mag, 600 d": [1.0, 1.0, 0.8185, 0.8065],
    "dim 0.1 mag, 1200 d": [0.9987, 0.9987, 0.4357, 0.4357],
    "dim 0.2 mag, 300 d": [1.0, 1.0, 1.0, 1.0],
    "dim 0.2 mag, 600 d": [1.0, 1.0, 1.0, 1.0],
    "dim 0.2 mag, 1200 d": [1.0, 1.0, 0.9993, 0.9993],
    "dim 0.3 mag, 300 d": [1.0, 1.0, 1.0, 1.0],
    "dim 0.3 mag, 600 d": [1.0, 1.0, 0.9997, 0.9997],
    "dim 0.3 mag, 1200 d": [1.0, 1.0, 1.0, 1.0],
}


def table():
    with open(os.path.join(HERE, "..", "experiments", "S3", "run_shares.json"),
              encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("name", ["dim 0.1 mag, 600 d", "dim 0.3 mag, 1200 d, 5 % imprecise visits",
                                  "step to faint, 0.3 mag", "step to bright, 0.3 mag",
                                  "brightening 0.3 mag, 1200 d", "eclipses 0.3 mag, duty 10 %",
                                  "sinus 0.1 mag, 2500 d"])
def test_table_of_shares_is_current(name):
    tab = table()
    assert tab["simulation"] == RS.SIM and list(tab["shares"]) == RS.CASES
    assert RS.shares(name, 0.02, RULE) == tab["shares"][name]["20 mmag"]


def test_shares_of_valid_dims():
    shares = table()["shares"]
    for name in RS.DIMS:
        got = [cell["valid_outside_le1"] + cell["valid_outside_ge2"]
               for row in shares[name].values() for cell in row.values()]
        if name in VALID_DIMS_BEFORE:
            assert all(a > b - 0.01 for a, b in zip(got, VALID_DIMS_BEFORE[name])), name
        elif name.endswith(", 5 % imprecise visits"):
            assert min(got) >= 0.95, name


def test_shares_of_other_shapes():
    # upper bounds of all selected stars, measured values plus a margin; k_min 3 and 4. Small
    # steps do pass: at a few widths some visits of the faint state look normal by chance
    limit = {"flat": (.001, .001), "2 % outliers": (.002, .001),
             "brightening": (.015, .012), "linear fade": (.001, .001), "eclipses": (.09, .02),
             "sinus 0.1 mag, 300 d": (.009, .007), "sinus 0.1 mag, 700 d": (.015, .015),
             "sinus 0.1 mag, 1200 d": (.09, .09), "sinus 0.1 mag, 2500 d": (.065, .065),
             "sinus 0.1 mag, 5000 d": (.006, .003)}
    for side in ("faint", "bright"):
        for depth, most in ((0.1, (.08, .065)), (0.15, (.08, .06)), (0.2, (.055, .045)),
                            (0.3, (.03, .025))):
            limit[f"step to {side}, {depth} mag"] = most
    shares = table()["shares"]
    for name in RS.SHAPES:
        top, = (v for k, v in limit.items() if name.startswith(k))
        for row in shares[name].values():
            for cell, most in zip(row.values(), top):
                assert cell["outside_le1"] + cell["outside_ge2"] < most, name


def test_order_of_stars_and_single_precision():
    rng = np.random.default_rng(8)
    series = [random_series(rng) for _ in range(1500)]
    want = R.run_statistic(*flat(series), RULE)
    order = rng.permutation(len(series))
    got = R.run_statistic(*flat([series[i] for i in order]), RULE)
    for a, b in zip(want, got):
        assert a[order].tobytes() == b.tobytes()
    # times and magnitudes of these series are exact in float32, and so are the errors
    off, *arrays = flat(series)
    got = R.run_statistic(off.astype(np.int32), *(a.astype(np.float32) for a in arrays), RULE)
    for a, b in zip(want, got):
        assert a.tobytes() == b.tobytes()
    # magnitudes rounded to float32: the same runs, levels within the rounding
    off, t, x, p = stars(9, 0.02, lambda t, _: 0.2 * ((t > 700) & (t < 1200)))
    A = run(off, t, x, p)
    B = run(off, t, x.astype(np.float32), p)
    assert np.array_equal(A[2], B[2]) and np.array_equal(A[1], B[1])
    np.testing.assert_allclose(A[0], B[0], rtol=1e-3)


def test_every_star_has_a_status():
    t = np.arange(20.0)
    x = np.full(20, 16.0)
    x[8:13] += 0.3
    p = np.full(20, 0.01)

    def status(t=t, x=x, p=p):
        F, I, s, n = R.run_statistic([0, len(t)], t, x, p, RULE)
        assert np.isfinite(F[0, :, :FC["ignored_depth"]]).all() == (s[0] == R.RUN)
        return s[0], n[0]

    def changed(a, i, value):
        a = a.copy()
        a[i] = value
        return a

    assert status() == (R.RUN, 20)
    assert status(x=np.full(20, 16.0)) == (R.NO_RUN, 20)
    for bad in (np.nan, np.inf, 0.0, -0.01):
        assert status(p=changed(p, 3, bad)) == (R.BAD_NOISE, 20)
    assert status(x=changed(x, 3, np.nan), p=changed(p, 3, np.nan)) == (R.RUN, 19)
    assert status(t=changed(t, 3, np.nan)) == (R.RUN, 19)
    assert status(t=changed(t, 3, 2.0)) == (R.EQUAL_TIMES, 20)
    assert status(t=changed(t, 3, 2.0), x=changed(x, 3, np.nan)) == (R.RUN, 19)
    assert status(t=changed(t, 3, 9.0)) == (R.UNSORTED, 0)
    assert status(t[:11], x[:11], p[:11]) == (R.TOO_FEW, 11)
    assert status(t[:0], x[:0], p[:0]) == (R.TOO_FEW, 0)
    with pytest.raises(ValueError):
        R.run_statistic([0, 19], t, x, p, RULE)
