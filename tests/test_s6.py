"""Tests of the completeness of step 6 (src/lastlightout/s6.py, scripts/s6_completeness.py), synthetic data only."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import test_step5 as T5
from test_step5 import table  # noqa: F401  (fixture)

import compiled
import run_search as R
import s6_completeness as C
from lastlightout import s6 as S, s9, t016 as W, testlock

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
    # what the limit reads
    head = {(h["hosts_set"], h["shape"], h["convention"]): h for h in d["headline"]}
    for k in (*SMALL["shapes"], *s9.SYMMETRIC):
        h = head["ruwe_given", k, s9.SHARE]
        assert h["recovered_without_parallax_below_limit"] == pytest.approx(h["recovered"] - h["parallax_below_limit"]) and 0 <= h["recovered"] <= 1
    cfg = json.loads((C.ROOT / "experiments" / "S9" / "config.json").read_text(encoding="utf-8"))
    n = {"RUWE given": 1000, "missing RUWE allowed": 1100}
    stars = {"applied": True, "files": 1, "population": n, "population_sha256": d["population_sha256"]}
    sel = {"role": "open", "population_sha256": d["population_sha256"], "search_sha256": d["search_sha256"], "selected": dict.fromkeys(n, 0)}
    b = b.where(b > 0, .5)                                                 # few dims: a cell may have none recovered
    assert s9.group("open", 1, stars, sel, d, b, {**cfg, "bootstrap": 100})["stars"]["ruwe_given"] == 1000


@pytest.mark.parametrize("role", ["open", "test"])
def test_own_runs_are_told_after_the_opening_only(ready, capsys, monkeypatch, role):
    folder, _, config, git, out = ready
    git("add", "."), git("commit", "-m", "x")
    if role == "test":                                                     # stand-in: the files of this table count as test files
        monkeypatch.setattr(C.testlock, "role", lambda f: "test")
    monkeypatch.setattr(C.R, "checked", lambda t: None)
    assert C.main(args(folder, config, out, role)) == 0
    r = out.parent / "r.json"
    text = capsys.readouterr().out + r.read_text() + r.with_suffix(".csv").read_text()
    assert "lost_own_run" not in text and C.CLOSED in r.read_text() and C.CLOSED in r.with_suffix(".csv").read_text()
    split = [*args(folder, config, out, role, "losses")[:-1], str(out.parent / "l.csv")]
    line = {k: C.X.sha(folder / f"{k}.parquet") for k in ("search", "population")}
    for log in (None, {**line, "search": "of another search"}):
        if log:
            (folder / "revealed.jsonl").write_text(json.dumps({"sha256": log}) + "\n")
        assert C.main(split) == 2 and "not opened" in capsys.readouterr().err and not (out.parent / "l.csv").exists()
    (folder / "revealed.jsonl").write_text(json.dumps({"sha256": line}) + "\n")
    other = ["open" if x == "test" else "test" if x == "open" else x for x in split]
    assert C.main(other) == 2 and "another role" in capsys.readouterr().err
    assert C.main(split) == 0 and "lost_own_run" in (out.parent / "l.csv").read_text()


def test_total_length_of_a_gaussian():
    """Deepest in the middle, half of the depth in flux a quarter of the duration from either end, a sixteenth at the ends."""
    t, n = np.linspace(2000, 2400, 401), 401
    s, d = S.planted("gaussian_total", np.array([2000.]), np.array([400.]))
    new = W.plant(np.array([0, n]), t, np.full(n, 17.), np.full(n, .004), np.full(n, 2), np.array([17.]), T5.Q.TABLE, W.EDGES,
                  np.array([0]), s, d, np.array([.5]), W.GAUSSIAN, np.array([14., 21.]), np.array([-3., -1.5]), 5.0)
    lost = 1 - 10 ** (-.4 * (new[2] - 17))
    full = 1 - 10 ** (-.4 * .5)
    assert np.allclose(lost[[200, 100, 300, 0, 400]] / full, [1, .5, .5, 1 / 16, 1 / 16])
    assert S.planted("gaussian", 1., 2.) == (1., 2.)


# ------------------------------------------------------------------ compiled functions
def test_folder_of_compiled_functions(tmp_path):
    for d in ("src/lastlightout", "scripts"):
        (tmp_path / d).mkdir(parents=True)
    kernel = tmp_path / "src" / "lastlightout" / "a.py"
    kernel.write_text("x = 1")
    (tmp_path / "scripts" / "b.py").write_text("y = 1")
    one = compiled.code(tmp_path)
    kernel.write_text("x = 2")
    assert compiled.code(tmp_path) != one

    def run(code, **env):
        base = {k: v for k, v in os.environ.items() if k != compiled.VARIABLE}
        code = f"import os, sys; sys.path[:0] = {[str(C.ROOT / 'scripts'), str(C.ROOT / 'src')]!r}; import compiled; " + code
        r = subprocess.run([sys.executable, "-c", code], env={**base, **env}, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else r.stderr
    show = f"compiled.start('x', caches={str(tmp_path / 'c')!r}); print(os.environ.get('NUMBA_CACHE_DIR'), 'numba' in sys.modules)"
    assert run(show) == f"{tmp_path / 'c' / compiled.code()[:16]} False"
    assert run(show, NUMBA_CACHE_DIR="mine") == "mine False"
    assert "before its folder" in run("import numba; compiled.start('__main__')")


def test_all_is_compiled_before_the_workers_start(tmp_path):
    """With the folder filled by ``warm`` the search and the planting compile nothing more."""
    env = {**os.environ, compiled.VARIABLE: str(tmp_path / "nb")}
    code = f"""
import sys; sys.path[:0] = {[str(C.ROOT / k) for k in ('scripts', 'src', 'tests')]!r}
import compiled
from pathlib import Path
files = lambda: {{p.name: p.stat().st_mtime_ns for p in Path({str(tmp_path / 'nb')!r}).rglob('*.nb*')}}
compiled.warm(); a = files()
import json, numpy as np, pandas as pd, pyarrow as pa
import t016_forecast as X, t013 as Q, test_s6 as T
from lastlightout import s6 as S, t016 as W, t022 as Z
from test_t016 import stars
off, v = stars(3)
v = {{k: pa.array(x).to_numpy() for k, x in v.items()}}
(table, rule), search = X.model(), {{'level': 5.0, 'k_min': 4, 'max_faint_out': 1}}
c = np.array([T.CFG['error_curve']['g'], np.log10(T.CFG['error_curve']['mag'])])
S.inject(off, v, pd.DataFrame({{'g': np.full(3, 17.2)}}).g.to_numpy(), np.arange(3), np.zeros(3, bool), np.full(3, 50.), c, table, T.SMALL, search, Q.load_config(), rule, 10.)
_, (o, t, x, p) = W.described(off, *(v[k] for k in ('t', 'g', 'eg', 'ntr')), table, Q.load_config(), rule, 4)
Z.faint_visits(o, x, p, rule.l_min, rule.faint_mag, rule.s_min, rule.cn, rule.min_outside, rule.min_outside_frac)
assert a and files() == a, set(files().items()) ^ set(a.items())
"""
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]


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
