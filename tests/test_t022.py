"""Tests of T022 (src/lastlightout/t022.py, scripts/population_table.py, scripts/t022_null.py), synthetic data only."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import population_table as Y  # noqa: E402
import s2_batch as B  # noqa: E402
import t022_null as N  # noqa: E402
import test_t012 as Q  # noqa: E402
from lastlightout import archive, holdout, testlock, vproduct as VP  # noqa: E402
from lastlightout import t016 as W, t022 as Z  # noqa: E402
from test_t016 import RULE, TCFG, stars  # noqa: E402

CFG = N.load_config()
ONE = RULE._replace(k_min=np.array([4]))
LEV = CFG["levels"]


def merged(off, v):
    return W.described(off, *(v[k] for k in ("t", "g", "eg", "ntr")), Q.TABLE, TCFG, RULE, 4)


def one_star(n=40, faint=(), depth=.5, sigma=.002, p=.01):
    x = 17 + sigma * np.random.default_rng(3).standard_normal(n)
    x[list(faint)] = 17 + depth
    return np.array([0, n]), np.arange(n) * 50.0, x, np.full(n, p)


# ------------------------------------------------------------------ order
def test_old_order_returns_the_old_series():
    off, v = stars(5, nv=50, noise=1.5)
    v["g"][60:65] += .4
    a, (o, t, x, p) = merged(off, v)
    med, z, w = Z.residuals(o, x, p)
    _, T, X, P, same, low = Z.shuffled(o, t, med, z, w, Z.seeds("s", "m", range(5)), 1, 1e9, .01)      # one block
    assert same.all() and not low.any() and np.array_equal(T, t)
    assert np.allclose(X, x, atol=1e-12) and np.allclose(P, p, rtol=1e-6)


def test_blocks_stay_together_and_residuals_take_the_error_of_the_place():
    t = np.array([0., 1, 2, 100, 101, 200, 300, 301, 330.9, 361])
    off, z = np.array([0, 10]), np.arange(10) / 10 - .4
    w = np.linspace(.01, .02, 10)
    assert Z.blocks(off, t, 30.).tolist() == [5] and Z.blocks(off, t, 0.).tolist() == [10]
    o, T, X, P, same, _ = Z.shuffled(off, t, np.array([17.]), z, w, Z.seeds("a", "b", [7]), 4000, 30., .01)
    assert np.array_equal(T.reshape(-1, 10), np.tile(t, (4000, 1))) and np.array_equal(o, np.arange(4001) * 10)
    F = 10 ** (-.4 * (X - 17)).reshape(-1, 10)
    back = Z.A_MAG * (1 - F) / w                                     # residual in units of the width of the place
    assert np.allclose((X - 17).reshape(-1, 10), back * P.reshape(-1, 10), atol=1e-9)
    index = np.rint((back + .4) * 10).astype(int)
    assert (np.sort(index, 1) == np.arange(10)).all()
    text = {"".join(map(str, r)) for r in index}
    assert all(all(k in s for k in ("012", "34", "678")) for s in text) and len(text) == math.factorial(5)
    counts = np.unique(index, axis=0, return_counts=True)[1]
    assert ((counts - 4000 / 120) ** 2 / (4000 / 120)).sum() < 190   # chi2 with 119 degrees of freedom
    assert same.sum() == (index == np.arange(10)).all(1).sum() > 0


def test_a_deep_visit_keeps_a_positive_flux():
    off, t, x, p = one_star(faint=[5], depth=3.)
    p[5] = .02
    p[20] = 1.0
    med, z, w = Z.residuals(off, x, p)
    _, _, X, P, _, low = Z.shuffled(off, t, med, z, w, Z.seeds("a", "b", [1]), 500, 0., .01)
    assert low.sum() > 0 and np.isfinite(X).all() and (P > 0).all() and X.max() <= med[0] + 5 + 1e-9


# ------------------------------------------------------------------ rates
def test_four_faint_visits_give_the_rate_from_counting():
    n = 40
    off, t, x, p = one_star(n, [3, 11, 19, 30])
    hits, same, low = Z.count(off, t, x, p, Z.seeds("a", "single", [1]), 400_000, 0., .01, ONE, 4, LEV, 1, 20_000)
    # runs of 4 without and with one other visit inside, two visits free on each side
    want = 400_000 * ((n - 7) + 3 * (n - 8)) / math.comb(n, 4)
    assert abs(hits[0, 1, 1] - want) < 5 * want ** .5 and hits[0, 1, 0] == hits[0, 1, 1] and same[0] == 0
    # deep dims do not vanish at a higher level
    assert hits[0, -1, 1] == hits[0, 0, 1]


def test_three_faint_visits_or_noise_give_none():
    off, t, x, p = one_star(40, [3, 11, 19])
    assert not Z.count(off, t, x, p, Z.seeds("a", "single", [1]), 50_000, 0., .01, ONE, 4, LEV, 1, 20_000)[0].any()
    off, v = stars(50, nv=45)
    _, s = merged(off, v)
    for gap in (0., 30.):
        assert not Z.count(*s, Z.seeds("a", "b", range(50)), 1000, gap, .01, ONE, 4, LEV, 1, 20_000)[0].any()


def test_result_does_not_depend_on_parts_or_batches():
    off, v = stars(12, nv=40, noise=1.)
    v["g"].reshape(12, 40)[:, [2, 9, 20, 33]] += .3
    _, (o, t, x, p) = merged(off, v)
    seed = Z.seeds("a", "b", range(12))
    a = Z.count(o, t, x, p, seed, 3000, 0., .01, ONE, 4, LEV, 1, 20_000)
    s = slice(o[5], o[9])
    b = Z.count(o[5:10] - o[5], t[s], x[s], p[s], seed[5:9], 3000, 0., .01, ONE, 4, LEV, 1, 3000)
    assert a[0].any() and all(np.array_equal(i[5:9], j) for i, j in zip(a, b))
    both = Z.select(o, t, x, p, RULE, 4, LEV, 1)
    assert np.array_equal(both, Z.select(o, t, x, p, ONE, 4, LEV, 1))


def test_faint_visits():
    args = (RULE.l_min, RULE.faint_mag, RULE.s_min, RULE.cn, RULE.min_outside, RULE.min_outside_frac)
    off, _, x, p = one_star(40, [3, 11, 19, 30])
    assert Z.faint_visits(off, x, p, *args).tolist() == [[4, 4]]
    x = np.where(np.arange(40) < 22, 17.1, 17.0) + .001 * (np.arange(40) % 3)    # 22 of 40 set the median
    n = Z.faint_visits(off, x, np.full(40, .01), *args)[0]
    assert n[0] == 0 and n[1] == 22


def test_rate():
    rng = np.random.default_rng(1)
    r = Z.rate(np.zeros(1000, int), 1000, 100, rng)
    assert r["per_million"] == 0 == r["low"] and r["high"] == pytest.approx(3.689, abs=.001) and "low_stars" not in r
    h = np.zeros(1000, int)
    h[0] = 100                                      # one star only: the interval over the stars is wide
    r = Z.rate(h, 1000, 4000, rng)
    assert r["per_million"] == 100 and r["low"] == pytest.approx(81.4, abs=.1) and r["low_stars"] == 0 and r["high_stars"] >= 200


def test_decision():
    def row(f, n, **k):
        return {"mode": "blocks", "split": "all", "rule": "max_faint_out", "level": 5., "faint_visits": f, "selected": n, **k}
    v = N.verdict([row("0-3", 1), row(">=4", 9), row("0-3", 50, level=4.), row(">=4", 50, mode="single")], CFG)
    assert v["share_from_0-3"] == .1


# ------------------------------------------------------------------ table
def test_settings_are_those_of_t016():
    assert CFG["population"] == N.X.load_config()["population"] and CFG["k_min"] == N.X.load_config()["k_min"]


def test_files_and_ranges(tmp_path):
    r = Y.file_list(Y.FILES)
    lo, hi, paths, test = testlock.ranges()
    assert len(r) == 348 and all(a < b for a, b in r.values())
    i = next(i for i, p in enumerate(paths) if Path(p).stem == next(iter(r)))
    assert r[Path(paths[i]).stem] == (lo[i], hi[i])
    f = tmp_path / "list.txt"
    f.write_text(paths[int(np.flatnonzero(test)[0])] + "\n")
    with pytest.raises(testlock.LockedFile):
        Y.file_list(f)
    f.write_text((paths[i] + "\n") * 2)
    with pytest.raises(B.ChainError):
        Y.file_list(f)


def rows(ids, snr=20.):
    d = pd.DataFrame({c: np.ones(len(ids)) for c in Y.NAMES})
    d["source_id"], d["snr"] = np.asarray(ids, np.int64), snr
    return d


class Archive:
    def __init__(self, d, cut=0):
        self.d, self.cut, self.n = d, cut, 0

    def __call__(self, query, manifest_path=None, **kw):
        self.n += 1
        body = b"x" * 100
        archive.write_manifest_line(manifest_path, query, body)
        if "COUNT" in query:
            return pd.DataFrame({"n": [len(self.d)]}), None, False
        self.cut -= 1
        return self.d.iloc[:-1] if self.cut >= 0 else self.d.copy(), None, False


def test_a_reply_that_was_cut_off_is_asked_again(tmp_path, monkeypatch):
    man, d = tmp_path / "m.tsv", rows([11, 12, 13])
    for cut, calls in ((0, 2), (2, 4)):
        a = Archive(d, cut)
        monkeypatch.setattr(archive, "tap_sync", a)
        got = Y.fetch_range(10, 20, man, CFG)
        assert got.source_id.tolist() == [11, 12, 13] and a.n == calls and (got.parallax_error == 1 / 20).all()
    monkeypatch.setattr(archive, "tap_sync", Archive(d, 9))
    with pytest.raises(B.ChainError):
        Y.fetch_range(10, 20, man, CFG)
    monkeypatch.setattr(archive, "tap_sync", Archive(rows([11, 21])))
    with pytest.raises(B.ChainError):
        Y.fetch_range(10, 20, man, CFG)
    n, size = Y.used(man)
    assert size == 100 * n
    with pytest.raises(B.ChainError, match="limit"):
        Y.ask("q", man, {"limits": {"requests": n, "bytes": 1e9}}, ["n"])


def test_closed_cells_are_dropped_and_the_look_up_goes_on(tmp_path, monkeypatch):
    cells = np.arange(3000, 3060)
    ids = (cells << 43) + 5
    held = holdout.is_held_out(ids)
    val = VP.cell_partition(cells, "salt").astype(bool) & ~held
    a = Archive(rows(ids[::-1]))
    monkeypatch.setattr(archive, "tap_sync", a)
    stem = next(iter(Y.file_list(Y.FILES)))
    r = {stem: (int(ids[0]), int(ids[-1]))}
    Y.catalogue(r, "salt", tmp_path, CFG, lambda s: None)
    d = pd.read_parquet(tmp_path / "catalogue" / f"{stem}.parquet")
    assert np.array_equal(d.source_id, ids[~held & ~val]) and held.any() and val.any()
    Y.catalogue(r, "salt", tmp_path, CFG, lambda s: None)
    assert a.n == 2


def test_conditions():
    d = rows(range(8)).assign(visits=40, g_cat=16., parallax=2.5, bp_rp=1., logg=4.5, ruwe=1.)
    d.loc[1, "visits"], d.loc[2, "ruwe"], d.loc[3, "ruwe"], d.loc[4, "bp_rp"] = 31, np.nan, 1.5, np.nan
    d.loc[5, "logg"], d.loc[6, "parallax"] = 3., 100.
    d["kind"], d["mg"] = Y.L.kinds(d)
    m, c = Y.population(d, CFG)
    assert np.flatnonzero(m).tolist() == [0, 2, 7]
    assert c == {"parallax ratio, counted by T015": 8, "and visits": 7, "of these no_colour": 1, "of these white_dwarf": 1,
                 "of these evolved": 1, "and main sequence": 4, "and RUWE": 2, "RUWE missing": 1, "RUWE above": 1}


def test_a_file_without_stars_is_counted(tmp_path, monkeypatch):
    a = next(iter(Y.file_list(Y.FILES)))
    (tmp_path / "catalogue").mkdir()
    rows([4, 5]).to_parquet(tmp_path / "catalogue" / f"{a}.parquet")
    monkeypatch.setattr(Y.P, "check_dev", lambda *a: None)
    monkeypatch.setattr(Y.X, "model", lambda: None)
    for n, bad in ((0, False), (Y.MANY + 1, True)):
        monkeypatch.setattr(Y.B, "read_v_verified", lambda *a, **k: ({"source_id": np.arange(100, 100 + n)}, {}))
        go = lambda: Y.stars(tmp_path, {a: (0, 9)}, {a: {"files": {}}}, "s", tmp_path, CFG, lambda s: None)
        if bad:
            with pytest.raises(B.ChainError):
                go()
        else:
            go()
            assert Y.sample.doc(tmp_path / "stars" / f"{a}.json") == {Y.EMPTY: 1}


def test_join(monkeypatch):
    ids = np.array([3, 5, 8, 9])
    h = {"source_id": ids}
    seen = {}

    def series(h_, v_, table, tcfg, rule):
        seen["ids"] = h_["source_id"]
        n = np.array([2, 3])                        # source 9 is not counted by T015
        return ({"source_id": np.array([5, 8]), "g": np.array([16., 17.]), "density": np.zeros(2, int),
                 "beta": np.zeros(2, int), "visits": np.array([40, 50])}, n,
                {k: np.arange(5.) for k in Y.X.SERIES})
    monkeypatch.setattr(Y.W, "series", series)
    monkeypatch.setattr(Y.B, "subset_v", lambda h_, v_, keep: ({"source_id": h_["source_id"][keep]}, v_))
    d = rows([4, 5, 8, 9]).assign(g_cat=16., parallax=2.5, logg=4.5)
    d.loc[1, "ruwe"] = 2.
    r, n, ser, c = Y.join(d, h, {}, (None, None), None, CFG)
    assert seen["ids"].tolist() == [5, 8, 9] and r.source_id.tolist() == [8] and n.tolist() == [3]
    assert ser["t"].tolist() == [2., 3., 4.] and r.ruwe_given.all() and c["in the visit file"] == 3 and c["RUWE above"] == 1
