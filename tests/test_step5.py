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
import noise_widths as NW  # noqa: E402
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
    monkeypatch.setattr(E.J, "discover", lambda *a, **k: ([{"name": n, "path": n, "expected_sha256": "x"} for n in names], {}))
    monkeypatch.setattr(E.B, "run_units", lambda step, units, out, **k: seen.update(units=units))
    E.run(tmp_path, tmp_path, tmp_path / "o", tmp_path)
    assert [u["name"] for u in seen["units"]] == [STEM]


def test_series_of_other_settings_are_refused(tmp_path, monkeypatch):
    p = tmp_path / "s2_config.json"
    p.write_text('{"devval_salt": "s"}')
    want = {"m1_sha256": CFG["m1_sha256"], "config_sha256": "c", "cut_cells_sha256": CFG["cut_cells_sha256"]}
    m1 = {"content_sha256": CFG["m1_sha256"], "frozen_config_sha256": "c"}
    monkeypatch.setattr(Y.B, "m1_lineage", lambda d: (m1, p))

    def stamps(folder, step, shards, check, lock=None):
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


GIT = {"dirty": False, "code_sha256": "c", "commit": "h"}


def lock_table(folder, neighbours=False):
    """run.lock of the population table (and of the neighbours) as the steps before write them."""
    Y.P.lock(folder, {**Y.settings(CFG), "code_sha256": "older"}, create=True)
    if neighbours:
        Y.P.lock(folder / "neighbours", {**N.settings(CFG), "code_sha256": "older"}, create=True)


def changed(**k):
    """The configuration with other values, {part: {key: value}} or {key: value}."""
    cfg = json.loads(json.dumps(CFG))
    for a, b in k.items():
        cfg[a] = {**cfg[a], **b} if isinstance(b, dict) else b
    return cfg


OTHER = [changed(population={"max_ruwe": 1.3}), changed(population={"min_visits": 30}), changed(parts=["dev"]),
         changed(m1_sha256="0" * 64)]


@pytest.fixture
def two(tmp_path, monkeypatch):
    """Folder with the stars of two open files and an archive that answers from a list of sources."""
    monkeypatch.setattr(N.B, "git_state", lambda e: dict(GIT))
    stems, cells = [Path(p).stem for p in OPEN[:2]], []
    for c in range(3000, 3100):
        if not holdout.is_held_out(np.array([c << 43]))[0]:
            cells.append(c)
    (tmp_path / "stars").mkdir()
    sky, tabs = [], []
    for k, s in enumerate(stems):
        px = np.asarray(hpx.ang2pix_nest_numpy(4096, *centre(cells[k])), np.int64)
        ra, dec = centre(cells[k])
        sid = np.array([(int(px[0]) << S.FINE) + 1, (int(px[0]) << S.FINE) + 9])
        d = pd.DataFrame({"source_id": sid, "ra": ra[0], "dec": dec[0] + np.array([0, .003]), "g_cat": 15., "ruwe_given": True})
        d.to_parquet(tmp_path / "stars" / f"{s}.parquet")
        (tmp_path / "stars" / f"{s}.json").write_text("{}")
        tabs.append(d.assign(file=s))
        sky.append(d.rename(columns={"g_cat": "g"})[["source_id", "ra", "dec", "g"]])
        # one source 2 arcsec from the first star, one 4 arcsec from the second and faint
        sky.append(pd.DataFrame({"source_id": sid + 1, "ra": ra[0], "dec": dec[0] + np.array([-2 / 3600, .003 + 4 / 3600]), "g": [20., 20.]}))
    pd.concat(tabs, ignore_index=True).to_parquet(tmp_path / "stars.parquet")
    sky = pd.concat(sky, ignore_index=True)

    def ask(q, *a):
        if "JOIN" not in q:
            pytest.fail("no star at the edge of a pixel here")
        p = sky.merge(sky, "cross", suffixes=("_a", ""))
        p = p[(p.source_id_a % 8 == 1) & (abs(p.dec_a - p.dec) < N.RADIUS)]
        ids = [[int(x) for x in r.split("BETWEEN ")[1].split(" AND ")] for r in q.split("WHERE (")[1].split(")")[0].split(" OR ")]
        p = p[np.any([(p.source_id_a >= a) & (p.source_id_a <= b) for a, b in ids], axis=0)]
        return pd.DataFrame({"star": p.source_id_a, "apart": abs(p.source_id - p.source_id_a), "source_id": p.source_id,
                             "dist": abs(p.dec - p.dec_a), "g": p.g}).sort_values(["star", "apart"], ascending=[True, False])
    monkeypatch.setattr(N.Y, "ask", ask)
    first = [int(np.asarray(c, np.int64)) << 43 for c in cells[:2]]
    ranges = {s: (a, a + (1 << 43) - 1) for s, a in zip(stems, first)}
    monkeypatch.setattr(N.Y, "file_list", lambda f, *a: ranges)
    lock_table(tmp_path)
    return tmp_path, stems


def centre(cell):
    """A position whose level-8 cell is ``cell``, away from the edges of its level-9 pixel."""
    rng = np.random.default_rng(3)
    while True:
        ra, dec = rng.uniform(0, 360, 200000), np.degrees(np.arcsin(rng.uniform(-1, 1, 200000)))
        px = np.asarray(hpx.ang2pix_nest_numpy(4096, ra, dec), np.int64)
        for i in np.flatnonzero(px >> 8 == cell):
            sid = np.array([px[i] << S.FINE] * 2)
            if not len(S.beyond(sid, ra[[i, i]], dec[i] + np.array([0, .003]))[0]):
                return ra[[i]], dec[[i]]


def test_neighbours_fetched_and_joined(two, capsys):
    folder, stems = two
    run = ["--out", str(folder), "--files", "open"]
    assert N.main(["fetch", *run]) == 0, capsys.readouterr().err
    assert all((folder / "neighbours" / f"{s}.parquet").is_file() for s in stems)
    r = folder / "r.json"
    assert N.main(["table", *run, "--result", str(r)]) == 0, capsys.readouterr().err
    d, doc = pd.read_parquet(folder / "population.parquet"), json.loads(r.read_text())
    assert d.cut_neighbour.tolist() == [True, False] * 2 and d.any_5arcsec.all()
    assert doc["applied"] and doc["code_sha256"] == "c" and doc["cut"] == 2 and doc["population"]["RUWE given"] == 2
    assert doc["population_sha256"] == N.X.sha(folder / "population.parquet")
    # a table with another star than those asked for
    s = pd.read_parquet(folder / "stars.parquet")
    s.assign(source_id=np.r_[5, s.source_id[1:]]).to_parquet(folder / "stars.parquet")
    assert N.main(["table", *run, "--result", str(r)]) == 2 and "do not fit" in capsys.readouterr().err


def test_neighbours_of_other_settings_or_code_are_not_mixed(two, capsys, monkeypatch):
    folder, stems = two
    run = ["--out", str(folder), "--files", "open"]
    assert N.main(["fetch", *run]) == 0
    (folder / "neighbours" / f"{stems[1]}.parquet").unlink()
    cfg = json.loads(json.dumps(CFG))
    cfg["neighbours"]["delta_mag"] = 9.
    c = folder / "c.json"
    c.write_text(json.dumps(cfg))
    table = ["table", *run, "--result", str(folder / "r.json")]
    for cmd in (["fetch", *run], table):
        assert N.main([*cmd, "--config", str(c)]) == 2
    monkeypatch.setattr(N.B, "git_state", lambda e: {"dirty": False, "code_sha256": "other"})
    for cmd in (["fetch", *run], table):
        assert N.main(cmd) == 2
    monkeypatch.setattr(N.B, "git_state", lambda e: {"dirty": True, "code_sha256": "c"})
    assert N.main(["fetch", *run]) == 2
    assert not (folder / "neighbours" / f"{stems[1]}.parquet").is_file() and not (folder / "population.parquet").is_file()
    # the limits of the look-up can be raised
    monkeypatch.setattr(N.B, "git_state", lambda e: dict(GIT))
    cfg = json.loads(json.dumps(CFG))
    cfg["limits"]["requests"] += 1
    c.write_text(json.dumps(cfg))
    assert N.main(["fetch", *run, "--config", str(c)]) == 0
    assert "scripts/neighbour_cut.py" in R.ENTRY


def test_the_cut_is_left_out_for_s1_only(two, capsys):
    folder, _ = two
    run = ["table", "--out", str(folder), "--files", "open", "--result", str(folder / "r.json"), "--not-applied"]
    assert N.main(run) == 2 and "S1 only" in capsys.readouterr().err
    assert not (folder / "population.parquet").exists()


def test_neighbours_of_a_table_of_other_settings(two, capsys):
    folder, _ = two
    run = ["--out", str(folder), "--files", "open"]
    c = folder / "c.json"
    for cfg in OTHER:
        c.write_text(json.dumps(cfg))
        for cmd in (["fetch", *run], ["table", *run, "--result", str(folder / "r.json")]):
            assert N.main([*cmd, "--config", str(c)]) == 2 and "other settings" in capsys.readouterr().err
    assert not (folder / "neighbours").exists()


def test_tables_of_other_code_are_not_continued(tmp_path, monkeypatch):
    out = tmp_path / "o"
    state = dict(GIT)
    monkeypatch.setattr(Y.B, "git_state", lambda e: state)
    monkeypatch.setattr(Y, "visit_files", lambda *a: ({}, "s"))
    start = lambda cfg=CFG, series=True: Y.start(tmp_path, "open", out, cfg, False, series)
    with pytest.raises(B.ChainError):
        start()                                      # no catalogue values yet
    start(series=False)
    assert not (out / "run.lock").exists()
    start()
    start()
    assert Y.made_with(out, CFG) == "c"
    # other code anywhere: the stars are refused, the catalogue values go on
    state["code_sha256"] = "other"
    start(series=False)
    with pytest.raises(B.ChainError):
        start()
    for cfg in OTHER:
        with pytest.raises(B.ChainError):
            Y.made_with(out, cfg)
    # the table of S1 has no parts and no hashes of the extension
    s1 = [Path(next(p for p, r in testlock.roles().values() if r == "s1")).stem]
    Y.P.lock(tmp_path / "s1", Y.settings(Y.load_config()), create=True)
    assert Y.made_with(tmp_path / "s1", CFG, s1) is None
    with pytest.raises(B.ChainError):
        Y.made_with(tmp_path / "s1", OTHER[0], s1)


def test_code_of_the_catalogue_values(tmp_path, monkeypatch):
    """Other settings of the look-up, or other code of what is asked, checked and stored, are refused."""
    monkeypatch.setattr(Y.B, "git_state", lambda e: dict(GIT))
    salt = ["s"]
    monkeypatch.setattr(Y, "visit_files", lambda *a: ({}, salt[0]))
    start = lambda cfg=CFG: Y.start(tmp_path, "open", tmp_path / "o", cfg, False, False)
    start()
    start(changed(limits={"requests": 1}, population={"max_ruwe": 1.3}))
    for cfg in (changed(population={"min_snr": 9.}), changed(parts=["dev"])):
        with pytest.raises(B.ChainError):
            start(cfg)
    salt[0] = "t"
    with pytest.raises(B.ChainError):
        start()
    salt[0] = "s"
    for k in ("where", "ask", "fetch_range", "drop_closed", "catalogue"):
        with monkeypatch.context() as m:
            m.setattr(Y, k, lambda *a: None)
            with pytest.raises(B.ChainError):
                start()
    seen = []
    monkeypatch.setattr(Y.J, "code_sha256", lambda root, files: seen.extend(files) or "x")
    with pytest.raises(B.ChainError):
        start()
    assert {Path(f).stem for f in seen} == {"archive", "holdout", "s1draw", "vproduct"} and all((ROOT / f).is_file() for f in seen)


def test_catalogue_divides_a_range_at_the_row_limit(monkeypatch):
    ids = np.arange(100, 200)
    monkeypatch.setattr(Y.archive, "TAP_ROW_CAP", 30)
    asked = []

    def ask(q, *a):
        lo, hi = (int(x) for x in q.split("BETWEEN ")[1].split(" AND ")[:2])
        i = ids[(ids >= lo) & (ids <= hi)]
        if "COUNT" in q:
            return pd.DataFrame({"n": [i.size]})
        assert i.size < 30
        asked.append((lo, hi))
        return pd.DataFrame({"source_id": i, **{k: 20. for k in Y.NUMBERS}})
    monkeypatch.setattr(Y, "ask", ask)
    d = Y.fetch_range(0, 1000, None, CFG)
    assert np.array_equal(d.source_id, ids) and asked[0][0] == 0 and asked[-1][1] == 1000
    assert all(b[0] == a[1] + 1 for a, b in zip(asked, asked[1:]))
    monkeypatch.setattr(Y, "ask", lambda *a: pd.DataFrame({"n": [30]}))
    with pytest.raises(B.ChainError, match="row limit"):
        Y.fetch_range(5, 5, None, CFG)


def test_stars_of_both_parts(tmp_path, monkeypatch):
    """Visits of a star in a development cell and of one in a validation cell reach the same table."""
    cells = np.arange(3000, 3060)
    ok, val = ~holdout.is_held_out(cells << 43), VP.cell_partition(cells, "salt").astype(bool)
    ids = {"dev": (cells[ok & ~val] << 43) + 5, "val": (cells[ok & val] << 43) + 5}
    (tmp_path / "stars").mkdir()
    (tmp_path / "catalogue").mkdir()
    every = np.sort(np.concatenate(list(ids.values())))
    pd.DataFrame({"source_id": every}).to_parquet(tmp_path / "catalogue" / f"{STEM}.parquet")
    read = []

    def series(chain, stem, part, files, lock=None):
        read.append(part)
        return {"source_id": ids[part]}, part

    def join(d, h, v, *a):
        k = np.arange(h["source_id"].size) % 2 == 0
        n = np.arange(1, k.sum() + 1)
        x = np.repeat(h["source_id"][k], n).astype(float)
        return pd.DataFrame({"source_id": h["source_id"][k]}), n, {s: x for s in Y.X.SERIES}, {"seen": k.size, "kept": int(k.sum())}
    monkeypatch.setattr(Y.B, "read_v_verified", series)
    monkeypatch.setattr(Y, "join", join)
    monkeypatch.setattr(Y.X, "model", lambda: None)
    job = lambda cfg: (tmp_path, tmp_path, STEM, None, "salt", cfg, None)
    assert Y.stars_of(job(CFG)) and not Y.stars_of(job(CFG)) and read == ["dev", "val"]
    d, c = pd.read_parquet(tmp_path / "stars" / f"{STEM}.parquet"), json.loads((tmp_path / "stars" / f"{STEM}.json").read_text())
    assert d.source_id.tolist() == [*ids["dev"][::2], *ids["val"][::2]]
    assert c == {"seen": every.size, "kept": len(d)}
    for k in Y.X.SERIES:
        assert all((v == i).all() for i, v in zip(d.source_id, d[f"v_{k}"]))
    assert d.v_t.map(len).tolist() == [*range(1, len(ids["dev"][::2]) + 1), *range(1, len(ids["val"][::2]) + 1)]
    (tmp_path / "stars" / f"{STEM}.parquet").unlink()
    assert Y.stars_of(job({**CFG, "parts": ["dev"]})) and read[2:] == ["dev"]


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
    monkeypatch.setattr(R.B, "git_state", lambda e: dict(GIT))
    sid = make_table(tmp_path / "t")
    lock_table(tmp_path / "t", True)
    monkeypatch.setattr(R.Y, "file_list", lambda f, *a: {STEM: (int(sid[0]), int(sid[-1]))})
    return tmp_path / "t", sid


def small(tmp_path, monkeypatch):
    """A repository with the configuration of step 5, few random orders."""
    repo = tmp_path / "repo"
    (repo / "experiments" / "S5").mkdir(parents=True)
    (repo / "experiments" / "S6").mkdir()
    cfg = json.loads(json.dumps(CFG))
    cfg["orders"].update(each=50, each_other=4, bootstrap=50)
    testlock.ranges(), testlock.roles()     # read before the folder is another one
    monkeypatch.setattr(testlock, "ROOT", repo)
    monkeypatch.setattr(R, "CONFIG", repo / "experiments" / "S5" / "config.json")
    monkeypatch.setattr(R, "EXPECTED", repo / "experiments" / "S5" / "expected.json")
    monkeypatch.setattr(R, "SETTINGS", repo / "experiments" / "S6" / "settings.json")
    R.CONFIG.write_text(json.dumps(cfg))

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "core.autocrlf=false", *a],
                       cwd=repo, check=True, capture_output=True)
    git("init")
    return cfg, git


def test_survivors_stay_hidden(table, capsys, monkeypatch, tmp_path):
    folder, sid = table
    cfg, git = small(tmp_path, monkeypatch)
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 0
    text = capsys.readouterr()
    lines = text.out.strip().splitlines()
    sha = R.X.sha(folder / "search.parquet")
    assert lines == [f"search done, sha256 {sha}"] and not text.err
    d = pd.read_parquet(folder / "search.parquet")
    assert len(d) == len(sid) and d.source_id[d.selected].tolist() == [sid[3]]
    assert d.L[d.source_id == sid[4]].iloc[0] >= 5
    # the expected number is computed without naming a star or the number of selected ones
    assert R.main(["expected", "--table", str(folder), "--files", "open", "--result", str(R.EXPECTED)]) == 0
    doc = json.loads(R.EXPECTED.read_text())
    assert doc["sets"]["all"]["stars"] == len(sid) - 1 and "selected" not in capsys.readouterr().out
    assert doc["deciding"] == "comparable, dust_0.7" and doc["deciding"] in doc["sets"]
    assert doc["code_sha256"] == "c"
    show = ["reveal", "--table", str(folder)]

    def write(name, doc):
        p = R.SETTINGS.parent / name
        p.write_text(json.dumps(doc))
        return p

    def refused(word):
        assert R.main(show) == 2
        o = capsys.readouterr()
        assert not o.out and str(sid[3]) not in o.err and word in o.err, (word, o.err)

    def commit(doc):
        R.SETTINGS.write_text(json.dumps(doc))
        git("add", "experiments/S6/settings.json")
        git("commit", "-m", "a")
    done = {k: write(f"completeness_{k}.json", {k: 1}) for k in ("settings", "results")}
    git("add", "experiments")
    git("commit", "-m", "all")
    good = {"format": R.SETTINGS_FORMAT, "search_sha256": sha, "s5_config_sha256": R.X.sha(R.CONFIG), "deciding_case": "dust_0.7",
            **{f"completeness_{k}": f"experiments/S6/{p.name}" for k, p in done.items()},
            **{f"completeness_{k}_sha256": R.X.sha(p) for k, p in done.items()}, "expected_sha256": R.X.sha(R.EXPECTED)}
    # no settings, not committed, committed and changed
    refused("no settings")
    R.SETTINGS.write_text(json.dumps(good))
    refused("not committed")
    git("add", "experiments/S6/settings.json")
    refused("not committed")
    commit({**good, "note": 1})
    R.SETTINGS.write_text(json.dumps(good))
    refused("not committed")
    # every key is needed, with the value of the file it stands for
    for k in good:
        commit({a: b for a, b in good.items() if a != k})
        refused(k)
        commit({**good, k: "dust_1.0" if k == "deciding_case" else "0" * 64})
        refused(k)
    commit([])
    refused("no settings")
    # completeness: not there, elsewhere, one file for both
    write("new.json", {})
    for bad in ("experiments/S6/none.json", "experiments/S5/config.json", "experiments/S6/../S5/config.json", str(R.CONFIG),
                "experiments/S6/completeness_results.json", "experiments/S6/settings.json", 5):
        commit({**good, "completeness_settings": bad})
        refused("names no file of its own")
    commit({**good, "completeness_settings": "experiments/S6/new.json", "completeness_settings_sha256": R.X.sha(R.SETTINGS.parent / "new.json")})
    refused("not committed")
    # the files changed after the settings were committed
    commit(good)
    for p in (R.CONFIG, R.EXPECTED, *done.values(), folder / "population.parquet", folder / "search.parquet"):
        keep = p.read_bytes()
        p.write_bytes(keep + b" ")
        refused("sha256" if p.suffix == ".parquet" else "not committed")
        p.write_bytes(keep)
    # never committed, though named with the right hash
    for p in (R.CONFIG, R.EXPECTED, *done.values()):
        git("rm", "-q", "--cached", p.relative_to(testlock.ROOT).as_posix())
        git("commit", "-m", "without")
        refused("not committed")
        git("add", p.relative_to(testlock.ROOT).as_posix())
        git("commit", "-m", "with")
    # other or uncommitted code than that of the search
    for state, word in (({**GIT, "code_sha256": "other"}, "code"), ({**GIT, "dirty": True}, "")):
        with monkeypatch.context() as m:
            m.setattr(R.B, "git_state", lambda e: state)
            refused(word)
    # neighbours or population table of other settings than those of the configuration
    for lock in (folder / "run.lock", folder / "neighbours" / "run.lock"):
        keep = lock.read_text()
        lock.write_text(keep.replace("1.4", "1.3").replace("2.5", "2.6"))
        refused("other settings")
        lock.write_text(keep)
    assert not (folder / "revealed.jsonl").exists()
    # a file elsewhere in the repository
    with pytest.raises(SystemExit):
        R.main([*show, "--settings", str(R.SETTINGS)])
    with pytest.raises(SystemExit):
        R.main([*show, "--config", str(tmp_path / "c.json")])
    capsys.readouterr()
    assert R.main(show) == 0
    out = capsys.readouterr().out
    assert str(sid[3]) in out and str(sid[4]) not in out and '"selected": 1' in out
    # the deciding set comes first, the others are marked
    first, side = out.index('"deciding: selected, comparable, dust_0.7": 1'), out.index("not deciding")
    assert first < out.index('"selected": 1') < side < min(out.index(f"comparable, {k}") for k in ("observed", "dust_0.4", "dust_1.0"))
    # opened again with the same files: allowed and written down; with others: refused
    assert R.main(show) == 0 and capsys.readouterr().out == out
    rows = [json.loads(x) for x in (folder / "revealed.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["sha256"] == rows[1]["sha256"] and all(x["time"] and x["commit"] == "h" for x in rows)
    assert rows[0]["sha256"]["search"] == sha and set(rows[0]) == {"time", "commit", "sha256"}
    done["results"].write_text('{"results": 2}')
    git("commit", "-qam", "other results")
    commit({**good, "completeness_results_sha256": R.X.sha(done["results"])})
    refused("opened before")
    assert len((folder / "revealed.jsonl").read_text().splitlines()) == 2


def test_results_of_other_settings_are_not_shown(table, capsys, monkeypatch, tmp_path):
    """Search or expected number computed with settings other than those of the configuration that is named."""
    folder, _ = table
    cfg, git = small(tmp_path, monkeypatch)
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 0
    assert R.main(["expected", "--table", str(folder), "--files", "open", "--result", str(R.EXPECTED)]) == 0
    done = {k: R.SETTINGS.parent / f"{k}.json" for k in ("settings", "results")}
    done = {k: p.with_name("completeness_" + p.name) for k, p in done.items()}
    for p in done.values():
        p.write_text("{}")

    def refused(word):
        R.SETTINGS.write_text(json.dumps({
            "format": R.SETTINGS_FORMAT, "search_sha256": R.X.sha(folder / "search.parquet"), "s5_config_sha256": R.X.sha(R.CONFIG),
            "deciding_case": "dust_0.7", "expected_sha256": R.X.sha(R.EXPECTED),
            **{f"completeness_{k}": f"experiments/S6/{p.name}" for k, p in done.items()},
            **{f"completeness_{k}_sha256": R.X.sha(p) for k, p in done.items()}}))
        git("add", "experiments")
        git("commit", "-m", "a")
        capsys.readouterr()
        assert R.main(["reveal", "--table", str(folder)]) == 2
        o = capsys.readouterr()
        assert not o.out and word in o.err, o.err
    for k in ({"comparable": {**cfg["comparable"], "bp_rp": [.5, 1.6]}}, {"population": {**cfg["population"], "max_ruwe": 1.3}},
              {"neighbours": {**cfg["neighbours"], "delta_mag": 2.}}, {"m1_sha256": "0" * 64}):
        R.CONFIG.write_text(json.dumps({**cfg, **k}))
        refused("other settings")
    R.CONFIG.write_text(json.dumps(cfg))
    R.EXPECTED.write_bytes(R.EXPECTED.read_bytes().replace(b'"code_sha256": "c"', b'"code_sha256": "d"'))
    refused("other code")


def test_search_of_a_table_of_other_settings(table, capsys, tmp_path):
    folder, _ = table
    c = tmp_path / "c.json"
    for cfg in (*OTHER, changed(neighbours={"delta_mag": 2.})):
        c.write_text(json.dumps(cfg))
        for cmd in (["search"], ["expected", "--result", str(tmp_path / "r.json")]):
            assert R.main([*cmd, "--table", str(folder), "--files", "open", "--config", str(c)]) == 2
            assert "other settings" in capsys.readouterr().err
    assert not (folder / "search").exists()


def test_noise_widths(table, monkeypatch, tmp_path, capsys):
    """Counts and quantiles by class; twice the scatter is twice the width, against the first result."""
    folder, sid = table
    monkeypatch.setattr(NW.Y, "made_with", lambda *a: "c")
    path = folder / "stars" / f"{STEM}.parquet"
    path.with_suffix(".json").write_text("{}")
    d = pd.read_parquet(path).assign(density=np.arange(len(sid)) % 3, beta=0)
    d.loc[:4, "beta"] = 4
    d.to_parquet(path)
    run = ["--table", str(folder), "--files", "open", "--result"]
    one, two = tmp_path / "1.json", tmp_path / "2.json"
    assert NW.main([*run, str(one)]) == 0, capsys.readouterr().err
    a = json.loads(one.read_text())
    assert a["stars"] == len(sid) == sum(r["stars"] for r in a["by all three"].values()) and a["by latitude"]["latitude=65-90"] == {"stars": 5}
    w = a["by latitude"]["latitude=0-10"]["width"]
    assert 1.2 < w[2] < 1.8 and w == sorted(w)          # the series have 1.5 times the predicted error
    assert "source_id" not in one.read_text()
    d["v_g"] = [np.median(v) + 2 * (v - np.median(v)) for v in d.v_g]
    d["g"] = [np.median(v) for v in d.v_g]
    d.to_parquet(path)
    assert NW.main([*run, str(two), "--against", str(one)]) == 0, capsys.readouterr().err
    r = json.loads(two.read_text())["median over that of S1"]
    assert r["by latitude"]["latitude=0-10"]["scatter_mag"] == pytest.approx(2, rel=1e-6)
    assert r["by latitude"]["latitude=0-10"]["width"] == pytest.approx(2, rel=.1) and "latitude=65-90" not in r["by latitude"]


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
