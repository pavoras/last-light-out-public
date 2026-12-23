"""Tests of the completeness of step 6 (src/lastlightout/s6.py, scripts/s6_completeness.py), synthetic data only."""
import json

import numpy as np
import pandas as pd
import pytest

import test_step5 as T5
from test_step5 import table  # noqa: F401  (fixture)

import run_search as R
import s6_completeness as C
from lastlightout import s6 as S, testlock

CFG = json.loads(C.CONFIG.read_text(encoding="utf-8"))
SMALL = {**CFG, "n_hosts": 60, "hosts_per_part": 25, "headline_dims": 4, "starts": 4, "bootstrap": 100, "min_hosts": 20,
         "depths_mag": [0.2, 0.3], "durations_d": [300.0, 1200.0], "wide": {**CFG["wide"], "dims": 4},
         "flux": {**CFG["flux"], "starts": 2, "depths": [.2], "durations_d": [300.0]}}


def test_dims_follow_their_convention_and_bin():
    sid, win = np.arange(5) * 11 + 3, SMALL["data_window_d"]
    meta, seen = S.cells(SMALL), set()
    for shape, cell, host, m, d, s, w, use in S.dims(sid, SMALL):
        seen |= set(np.unique(cell).tolist())
        for x, c in enumerate(S.CONVENTIONS):
            lo, hi = S.start_range(c, d, win)
            assert ((s >= lo - 1e-9) & (s <= hi + 1e-9))[use[x]].all()
        assert use.any(0).all() and np.bincount(host).min() > 0
        for i in np.unique(cell):
            q, a = cell == i, meta[i]
            assert a["shape"] == shape
            if a["set"] == "wide":
                assert m[q].min() >= a["depth_mag"] and m[q].max() <= a["depth_to_mag"]
                assert d[q].min() >= a["duration_d"] and d[q].max() <= a["duration_to_d"]
            elif a["set"] in ("fixed", "flux"):
                assert (m[q] == a["depth_mag"]).all() and (d[q] == a["duration_d"]).all()
    assert {i for i, a in enumerate(meta) if a["set"] != "wide"} <= seen
    # the dims of a star do not depend on the other stars
    one = [b[3:6] for b in S.dims(sid[2:3], SMALL)]
    for a, b in zip(one, S.dims(sid, SMALL)):
        assert all(np.array_equal(x, y[b[2] == 2]) for x, y in zip(a, b[3:6]))


def test_flux_depth():
    assert np.allclose(10 ** (-.4 * S.flux_mag([.1, .5])), [.9, .5])


def test_every_way_to_lose_a_dim():
    run = {k: np.array(v, float) for k, v in {
        "L": [9, 1, 9, 9, 9, 9, 5], "t_first": [10, 10, 50, 10, 10, 10, 20], "t_last": [20, 20, 60, 20, 20, 20, 30],
        "median": [15, 15, 15, 19, 15, 15, 14.5], "n_faint_out": [0, 0, 0, 0, 2, 1, 0]}.items()}
    k = S.outcome(run, np.arange(7) == 0, np.full(7, 10.), np.full(7, 10.), {"level": 5.0, "max_faint_out": 1}, (14.5, 19.0))
    assert k.tolist() == [S.OWN, S.NONE, S.BESIDE, S.MEDIAN, S.FAINT, S.FOUND, S.FOUND]


def test_resampling_takes_whole_files():
    files = np.array(["b", "a", "b", "c", "b", "a"])
    w = S.resample(files, 4000, "s")
    sums = np.stack([w[:, files == f].sum(1) for f in "abc"], 1)
    assert (sums % [2, 3, 1] == 0).all() and ((sums / [2, 3, 1]).sum(1) == 3).all()
    assert np.allclose(w.mean(0), 1, atol=.08)
    assert np.array_equal(w, S.resample(files, 4000, "s"))


@pytest.fixture
def ready(table, tmp_path, monkeypatch):  # noqa: F811
    folder, sid = table
    _, git = T5.small(tmp_path, monkeypatch)
    p = folder / "population.parquet"
    v = pd.read_parquet(folder / "stars" / f"{T5.STEM}.parquet")
    d = pd.read_parquet(p).assign(g=v.g, density="low", visits=v.v_t.map(len), snr=50.)
    d.loc[::10, "ruwe_given"] = False
    d.to_parquet(p)
    assert R.main(["search", "--table", str(folder), "--files", "open"]) == 0
    config = R.CONFIG.parents[1] / "S6" / "completeness.json"
    config.write_text(json.dumps(SMALL))
    return folder, sid, config, git, tmp_path / "out"


def args(folder, config, out, role="open", cmd="run"):
    return [cmd, "--table", str(folder), "--role", role, "--out", str(out), "--config", str(config), "--result", str(out.parent / "r.json")]


def test_open_run(ready, capsys):
    folder, sid, config, git, out = ready
    assert C.main(args(folder, config, out)) == 2                          # settings not committed
    git("add", "."), git("commit", "-m", "x")
    assert C.main(args(folder, config, out, "s1")) == 2 and not (out / "hosts.parquet").exists()
    capsys.readouterr()
    out = out.with_name("out2")
    assert C.main(args(folder, config, out)) == 0, capsys.readouterr().err
    text = capsys.readouterr().out
    r = out.parent / "r.json"
    first, t = r.read_bytes(), pd.read_csv(r.with_suffix(".csv"), comment="#")
    # nothing about stars with a run of their own
    assert "own_run" not in text and "lost_own_run" not in first.decode() and "lost_own_run" not in t
    d = json.loads(first)
    assert d["hosts"]["ruwe_given"] == 60 and d["hosts"]["missing_ruwe_allowed"] > 60 and isinstance(d["end_point_2"]["met_for_all_shapes"], bool)
    q = t[t.recovered.notna()]
    lost = [c for c in q if c.startswith("lost_")]
    assert np.allclose(q[lost].sum(axis=1) + q.recovered, 1, atol=1e-4) and (q.low <= q.recovered + 1e-9).all() and (q.recovered <= q.high + 1e-9).all()
    b = pd.read_csv(r.with_name("r_bootstrap.csv"), comment="#")
    assert len(b) == 100 and "ruwe_given box all_starts headline" in b
    # a stopped run goes on and gives the same
    (out / "parts" / "part_0001.npz").unlink()
    assert C.main(args(folder, config, out)) == 0 and r.read_bytes() == first
    # the split stays closed before the settings of step 6 name the results
    assert C.main(args(folder, config, out, cmd="losses")) == 2 and r.read_bytes() == first


def test_a_star_with_its_own_run_recovers_nothing(ready):
    folder, sid, config, git, out = ready
    config.write_text(json.dumps({**SMALL, "n_hosts": 200}))
    git("add", "."), git("commit", "-m", "x")
    assert C.main(args(folder, config, out)) == 0
    d, _, _ = C.load_hosts(out)
    c = C.counts(out, range(-(-len(d) // 25)))
    own = (d.L >= 5).to_numpy()
    assert sid[4] not in set(d.source_id)                                  # taken out by the neighbour cut
    assert own.any() and c["hits"][own][..., S.FOUND].sum() == 0 and (c["hits"][own][..., S.OWN] == c["trials"][own]).all()
    assert c["hits"][~own][..., S.OWN].sum() == 0 and np.allclose(c["hits"].sum(-1), c["trials"])


def test_another_selection_is_refused(ready, capsys, monkeypatch):
    folder, _, config, git, out = ready
    git("add", "."), git("commit", "-m", "x")
    monkeypatch.setattr(S, "selected", lambda run, c: run["L"] >= c["level"] + 90)
    assert C.main(args(folder, config, out)) == 2 and "not that of the search" in capsys.readouterr().err


def test_test_files_need_the_lock(ready, capsys, monkeypatch):
    """Test files are known by their source ids and by the names of the files; the role given must be theirs."""
    folder, _, config, git, out = ready
    git("add", "."), git("commit", "-m", "x")
    seen = []
    monkeypatch.setattr(testlock, "require_open_ids", lambda ids, lock=None: seen.append(lock) or (_ for _ in ()).throw(testlock.LockedFile("ids")))
    assert C.main(args(folder, config, out, "test")) == 2 and "ids" in capsys.readouterr().err and seen == [None]
    seen.clear()
    assert C.main([*args(folder, config, out, "test"), "--lock", "confirm.lock"]) == 2 and [str(x) for x in seen] == ["confirm.lock"]
    monkeypatch.undo()


def test_role_must_be_that_of_the_files(ready, capsys):
    folder, _, config, git, out = ready
    git("add", "."), git("commit", "-m", "x")
    assert C.main(args(folder, config, out, "test")) == 2 and "other files than those of the role" in capsys.readouterr().err
    assert not (out / "hosts.parquet").exists()
