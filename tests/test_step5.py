"""Tests of the steps for the open extension files (src/lastlightout/step5.py, scripts/extension_series.py,
neighbour_cut.py, run_search.py and the extension in population_table.py), synthetic data only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import extension_series as E  # noqa: E402
import neighbour_cut as N  # noqa: E402
import population_table as Y  # noqa: E402
import run_search as R  # noqa: E402
import s2_batch as B  # noqa: E402
import test_t012 as Q  # noqa: E402
from lastlightout import holdout, hpx, step5 as S, t022 as Z, testlock, vproduct as VP  # noqa: E402
from test_t016 import RULE, TCFG, stars  # noqa: E402

CFG = Y.load_config(E.CONFIG)
OPEN = [p for p, r in testlock.roles().values() if r == "open"]
TEST = next(p for p, r in testlock.roles().values() if r == "test")
STEM = Path(OPEN[0]).stem


# ------------------------------------------------------------------ files
def test_only_open_files(tmp_path, monkeypatch):
    got = Y.file_list("open")
    assert len(got) == len(OPEN) and {testlock.role(s) for s in got} == {"open"}
    bad = tmp_path / "files.txt"
    bad.write_text("\n".join([OPEN[0], TEST]), encoding="ascii")
    with pytest.raises(testlock.LockedFile):
        Y.file_list(bad)
    monkeypatch.setattr(E.J, "discover", lambda *a: pytest.fail("looked for files"))
    monkeypatch.setattr(E.J, "load_cut_cells", lambda *a: pytest.fail("read"))
    with pytest.raises(testlock.LockedFile):
        E.run(tmp_path, tmp_path, tmp_path / "o", tmp_path, only=Path(TEST).stem)
    s1 = next(iter(Y.file_list(Y.FILES)))
    with pytest.raises(B.ChainError, match="no open file"):
        E.run(tmp_path, tmp_path, tmp_path / "o", tmp_path, only=s1)
    with pytest.raises(B.ChainError, match="one kind"):
        Y.extension([s1, STEM])
    with pytest.raises(B.ChainError, match="validation"):
        Y.visit_files(tmp_path, [s1], {}, CFG)


def test_a_test_file_among_the_shards_is_left_out(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(E.B, "git_state", lambda e: {"dirty": False, "code_sha256": "c", "head": "h"})
    monkeypatch.setattr(E.J, "load_cut_cells", lambda p: ({}, CFG["cut_cells_sha256"]))
    monkeypatch.setattr(E, "frozen", lambda *a: ({"content_sha256": "m", "frozen_config_sha256": "f"}, "p"))
    s1 = next(iter(Y.file_list(Y.FILES)))
    names = [Path(p).name for p in (OPEN[0], TEST)] + [s1 + ".parquet"]
    monkeypatch.setattr(E.J, "discover", lambda *a: ([{"name": n, "path": n, "expected_sha256": "x"} for n in names], {}))
    monkeypatch.setattr(E.B, "run_units", lambda step, units, out, **k: seen.update(units=units))
    E.run(tmp_path, tmp_path, tmp_path / "o", tmp_path)
    assert [u["name"] for u in seen["units"]] == [STEM]


def test_series_of_other_settings_are_refused(tmp_path, monkeypatch):
    p = tmp_path / "s2_config.json"
    p.write_text('{"devval_salt": "s"}')
    want = {"m1_sha256": CFG["m1_sha256"], "config_sha256": "c", "cut_cells_sha256": CFG["cut_cells_sha256"]}
    m1 = {"content_sha256": CFG["m1_sha256"], "frozen_config_sha256": "c"}
    monkeypatch.setattr(Y.B, "m1_lineage", lambda d: (m1, p))

    def stamps(folder, step, shards, check):
        for s in shards:
            check(Path(s["name"]).stem, {"want": want})
        return {"n": len(shards)}
    monkeypatch.setattr(Y.B, "shard_stamps", stamps)
    assert Y.visit_files(tmp_path, [STEM], {}, CFG) == ({"n": 1}, "s")
    for k in list(want):
        keep, want[k] = want[k], "other"
        with pytest.raises(B.ChainError):
            Y.visit_files(tmp_path, [STEM], {}, CFG)
        want[k] = keep
    # the catalogue values can be fetched before the series are complete
    want["m1_sha256"] = "other"
    assert Y.visit_files(tmp_path, [STEM], {}, CFG, series=False) == (None, "s")
    m1["content_sha256"] = "other"
    with pytest.raises(B.ChainError):
        Y.visit_files(tmp_path, [STEM], {}, CFG)


def test_parts_of_the_split():
    cells = np.arange(3000, 3060)
    ids = (cells << 43) + 5
    held, val = holdout.is_held_out(ids), VP.cell_partition(cells, "salt").astype(bool)
    d = pd.DataFrame({"source_id": ids})
    both, c = Y.drop_closed(d, "salt", ["dev", "val"])
    dev, c1 = Y.drop_closed(d, "salt")
    assert held.any() and np.array_equal(both.source_id, ids[~held]) and np.array_equal(dev.source_id, ids[~held & ~val])
    for part, ok in (("dev", ~held & ~val), ("val", ~held & val)):
        Y.check_part(ids[ok], "salt", part)
        with pytest.raises((B.ChainError, ValueError, RuntimeError)):
            Y.check_part(ids[~held], "salt", part)


# ------------------------------------------------------------------ neighbours
def sky(n, seed=1):
    rng = np.random.default_rng(seed)
    ra, dec = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    return ra, dec


def test_pixels_beyond_the_edge():
    """Every point within 5 arcsec in another level-9 pixel lies in a fetched level-12 pixel."""
    ra, dec = sky(4000)
    px = np.asarray(hpx.ang2pix_nest_numpy(4096, ra, dec), np.int64)
    sid = px << S.FINE
    i, p = S.beyond(sid, ra, dec)
    have = set(zip(i.tolist(), p.tolist()))
    rng, n = np.random.default_rng(2), 0
    for _ in range(60):
        r, t = rng.uniform(0, 5, ra.size) / 3600, rng.uniform(0, 2 * np.pi, ra.size)
        q = np.asarray(hpx.ang2pix_nest_numpy(4096, (ra + r * np.cos(t) / np.cos(np.radians(dec))) % 360,
                                              np.clip(dec + r * np.sin(t), -90, 90)), np.int64)
        for k in np.flatnonzero(q >> 6 != px >> 6):
            n += 1
            assert (int(k), int(q[k])) in have
    assert n > 100 and np.unique(i).size < .15 * ra.size


def test_neighbour_rules():
    c = CFG["neighbours"]
    g = np.array([15., 15., 15., 15., 20.5, 15.])
    star = np.array([0, 1, 2, 3, 4, 5])
    dist = np.array([2.4, 2.6, 2.6, 4.9, 4.9, 5.1])
    other = np.array([20., 15.9, 16.1, np.nan, np.nan, 10.])
    cut, near = S.flags(6, g, star, dist, other, c)
    assert cut.tolist() == [True, True, False, False, True, False]
    assert near.tolist() == [True] * 5 + [False]


def test_match_and_a_cut_reply():
    cell = next(c for c in range(3000, 3100) if not holdout.is_held_out(np.array([c << 43]))[0])
    a = np.array([(cell << 43) + 7, (cell << 43) + 9])
    st = pd.DataFrame({"source_id": a, "ra": [10., 10.], "dec": [0., 1.], "g_cat": [15., 15.]})
    pairs = pd.DataFrame({"star": [a[0], a[0], a[1]], "apart": [1, 0, 0], "source_id": [a[0] + 1, a[0], a[1]],
                          "dist": [2 / 3600, 0, 0], "g": [20., 15, 15]})
    far = (cell << 43) + (3 << S.FINE)
    beyond = pd.DataFrame({"source_id": [far], "ra": [10.], "dec": [1 + 4 / 3600], "g": [15.5]})
    over = np.array([1]), np.array([far >> S.FINE])
    t, c = N.match(st, pairs, beyond, over, CFG)
    assert t.cut_neighbour.all() and t.any_5arcsec.all() and c["cut"] == 2
    held = next(c for c in range(20000) if holdout.is_held_out(np.array([c << 43]))[0]) << 43
    t, c = N.match(st, pairs.assign(source_id=[held, a[0], a[1]]), beyond.iloc[:0], over, CFG)
    assert not t.any_5arcsec.any() and c["held-out neighbours dropped"] == 1
    with pytest.raises(B.ChainError, match="cut off"):
        N.match(st, pairs.iloc[:2], beyond, over, CFG)


def test_long_replies_divide_the_range(monkeypatch):
    asked = []

    def ask(q, *a):
        own = q.split("WHERE (")[1].split(")")[0].split(" OR ")
        lo, hi = (int(x) for x in own[0].split("BETWEEN ")[1].split(" AND "))
        asked.append((lo, hi, len(own)))
        if len(own) > 1 or (hi >> S.JOIN) - (lo >> S.JOIN) > 1:
            raise B.ChainError("reply at the row limit")
        return pd.DataFrame({"star": [lo]})
    monkeypatch.setattr(N.Y, "ask", ask)
    lo, hi = (40 << S.JOIN) + 3, (45 << S.JOIN) + 8
    d = N.joined([(lo, hi), (90 << S.JOIN, (91 << S.JOIN) - 1), (95 << S.JOIN, (96 << S.JOIN) - 1)], None, CFG)
    assert asked[0][2] == 3 and sorted(d.star)[-2:] == [90 << S.JOIN, 95 << S.JOIN]
    asked, d = [r for r in asked if r[0] < 90 << S.JOIN], d[d.star < 90 << S.JOIN]
    done = sorted(r for r in asked if r[2] == 1 and (r[1] >> S.JOIN) - (r[0] >> S.JOIN) <= 1)
    assert len(d) == len(done) and done[0][0] == lo and done[-1][1] == hi
    assert all(b[0] == a[1] + 1 and b[0] % (1 << S.JOIN) == 0 for a, b in zip(done, done[1:]))


def test_sources_beyond_the_edge_need_their_last_row(monkeypatch):
    asked, whole = [], [True]

    def ask(q, *a):
        asked.append(q)
        d = pd.DataFrame({"source_id": [5 << S.FINE, 77], "ra": 1., "dec": 1., "g": 1.})
        return d if whole[0] else d.iloc[:1]
    monkeypatch.setattr(N.Y, "ask", ask)
    px = np.r_[5, 6, np.arange(10, 10 + 2 * N.RANGES, 2)]
    d = N.sources(px, 77, None, CFG)
    assert len(asked) == 2 and d.source_id.tolist() == [5 << S.FINE, 77]
    assert f"BETWEEN {5 << S.FINE} AND {(7 << S.FINE) - 1}" in asked[0]
    whole[0] = False
    with pytest.raises(B.ChainError, match="last row"):
        N.sources(px, 77, None, CFG)
    assert len(N.sources(px[:0], 77, None, CFG)) == 0


# ------------------------------------------------------------------ comparable, expected
def test_comparable():
    from t017_subset import av
    p, b = np.array([.5, 1., 4.]), np.array([3., 40., -80.])
    assert np.allclose(S.extinction(p, b, .7), av(p, b, .7))
    assert S.galactic_latitude(np.array([266.40499]), np.array([-28.93617]))[0] == pytest.approx(0, abs=1e-3)
    assert S.galactic_latitude(np.array([192.85948]), np.array([27.12825]))[0] == pytest.approx(90, abs=1e-3)
    d = pd.DataFrame({"bp_rp": [1., 1., 1., 1., .4, 1.52], "parallax": 5., "ra": 192.86, "dec": 27.13,
                      "scatter_out": [.01, .03, .01, .01, .01, .01], "any_5arcsec": [False, False, True, False, False, False],
                      "ruwe_given": [True, True, True, False, True, True]})
    m = S.comparable(d, CFG["comparable"])
    assert list(m) == list(CFG["comparable"]["av_per_kpc"])
    assert m["observed"].tolist() == [True] + [False] * 5
    assert m["dust_1.0"].tolist() == [True] + [False] * 4 + [True]


def test_scatter_outside():
    x = np.r_[np.tile([0., .02], 5), 1., 1., np.tile([0., .02], 5)]
    t = np.arange(22.)
    a = S.scatter_outside(np.array([0, 22, 44]), np.r_[t, t], np.r_[x, x], np.array([10., np.nan]), np.array([11., np.nan]))
    assert a[0] == pytest.approx(1.4826 * .01) and a[1] >= a[0]


def test_expected():
    many = np.r_[np.ones(10, bool), np.zeros(100, bool)]
    orders = np.r_[np.full(10, 1000), np.full(50, 20), np.zeros(50)].astype(int)
    hits = np.r_[np.full(10, 100), np.ones(10), np.zeros(90)].astype(int)
    r = S.expected(hits, orders, many, 4000, np.random.default_rng(1))
    assert r["expected"] == pytest.approx(1 + 10 * 2 / 20) and r["from_others"] == pytest.approx(1)
    assert r["low"] < 2 < r["high"] and r["others_high"] > 1
    r = S.expected(np.zeros(110, int), orders, many, 10, np.random.default_rng(1))
    assert r["expected"] == 0 and r["others_high"] == pytest.approx(100 * 3.689 / 1000, rel=1e-3)
    with pytest.raises(ValueError):
        S.expected(hits, np.where(many, 0, orders), many, 10, np.random.default_rng(1))


# ------------------------------------------------------------------ closed list
def make_table(folder, n=300):
    """Tables of one file with one star that is selected and one that the neighbour cut removes."""
    off, v = stars(n, nv=50, noise=1.5)
    for s in (3, 4):
        v["g"][off[s] + 20:off[s] + 28] += .4
    a, _ = Z_described(off, v)
    sid = np.arange(n, dtype=np.int64) * 7 + 11
    (folder / "stars").mkdir(parents=True)
    d = pd.DataFrame({"source_id": sid, "g": a["median"], **{f"v_{k}": np.split(v[k], off[1:-1]) for k in Y.X.SERIES}})
    d.to_parquet(folder / "stars" / f"{STEM}.parquet")
    pop = pd.DataFrame({"source_id": sid, "file": STEM, "ra": 100., "dec": 50., "bp_rp": 1., "parallax": 5., "ruwe_given": True,
                        "cut_neighbour": np.arange(n) == 4, "any_5arcsec": np.arange(n) == 4})
    pop.to_parquet(folder / "population.parquet")
    return sid


def Z_described(off, v):
    from lastlightout import t016 as W
    return W.described(off, *(v[k] for k in ("t", "g", "eg", "ntr")), Q.TABLE, TCFG, RULE, 4)


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setattr(R.X, "model", lambda: (Q.TABLE, RULE))
    monkeypatch.setattr(R.Q, "load_config", lambda *a: TCFG)
    monkeypatch.setattr(R.B, "git_state", lambda e: {"dirty": False, "code_sha256": "c"})
    sid = make_table(tmp_path / "t")
    monkeypatch.setattr(R.Y, "file_list", lambda f: {STEM: (int(sid[0]), int(sid[-1]))})
    return tmp_path / "t", sid


def test_survivors_stay_hidden(table, capsys, monkeypatch, tmp_path):
    folder, sid = table
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 0
    text = capsys.readouterr()
    lines = text.out.strip().splitlines()
    sha = R.X.sha(folder / "search.parquet")
    assert lines == [f"search done, sha256 {sha}"] and not text.err
    d = pd.read_parquet(folder / "search.parquet")
    assert len(d) == len(sid) and d.source_id[d.selected].tolist() == [sid[3]]
    assert d.L[d.source_id == sid[4]].iloc[0] >= 5
    # the expected number is computed without naming a star or the number of selected ones
    cfg = json.loads(json.dumps(CFG))
    cfg["orders"].update(each=50, each_other=4, bootstrap=50)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    monkeypatch.setattr(R, "start", lambda *a: (None, R.Y.file_list("")))
    assert R.main(["expected", "--table", str(folder), "--files", "open", "--config", str(p), "--result", str(tmp_path / "r.json")]) == 0
    doc = json.loads((tmp_path / "r.json").read_text())
    assert doc["sets"]["all"]["stars"] == len(sid) - 1 and "selected" not in capsys.readouterr().out
    # no settings; not committed; committed for another search; committed and changed
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *a], cwd=repo, check=True, capture_output=True)
    git("init")
    monkeypatch.setattr(testlock, "ROOT", repo)
    s = repo / "settings.json"
    show = ["reveal", "--table", str(folder), "--settings", str(s)]

    def refused():
        assert R.main(show) == 2
        o = capsys.readouterr()
        return not o.out and str(sid[3]) not in o.err
    assert refused()
    s.write_text(json.dumps({"format": R.SETTINGS_FORMAT, "search_sha256": "0" * 64}))
    assert refused()
    git("add", "settings.json")
    assert refused()
    git("commit", "-m", "a")
    assert refused()
    s.write_text(json.dumps({"format": R.SETTINGS_FORMAT, "search_sha256": sha}))
    assert refused()
    git("commit", "-am", "b")
    assert R.main(show) == 0
    out = capsys.readouterr().out
    assert str(sid[3]) in out and str(sid[4]) not in out and '"selected": 1' in out


def test_resumed_and_locked(table, capsys):
    folder, _ = table
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 0
    part = folder / "search" / f"{STEM}.parquet"
    when, first = part.stat().st_mtime_ns, capsys.readouterr().out
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 0
    assert part.stat().st_mtime_ns == when and capsys.readouterr().out == first
    pop = pd.read_parquet(folder / "population.parquet")
    pop.assign(cut_neighbour=False).to_parquet(folder / "population.parquet")
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 2


def test_orders_per_star():
    c = CFG["orders"]
    sid = np.arange(20000) * 977
    a = np.r_[2, 0, np.zeros(19998, int)]
    b = np.r_[0, 2, np.ones(19998, int)]
    many, n = R.strata(a, b, sid, c)
    assert many.tolist()[:3] == [True, True, False] and n[0] == n[1] == c["each"] >= 1000
    assert abs((n[2:] == c["each_other"]).mean() - c["share_others"]) < .02
