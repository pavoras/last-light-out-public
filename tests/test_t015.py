"""Tests of T015 (src/lastlightout/t015.py, scripts/t015_runs.py) on synthetic V data only."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import s2_batch as B  # noqa: E402
import t013 as X13  # noqa: E402
import t015_runs as X  # noqa: E402
import test_s2p1 as S1  # noqa: E402
import test_t012 as Q  # noqa: E402
from lastlightout import runstat as RS, t013 as U, t015 as V  # noqa: E402

CFG, TCFG, RULE = X.load_config(), X13.load_config(), RS.load_rule(X.RULE)
NV, NS = 40, 200


def field(plant=lambda dm: None, *, nv=NV, ns=NS, noise=.003, **kw):
    dm = np.zeros((ns, nv))
    plant(dm)
    return Q.make(dm, noise=noise, **kw)


def survey(h, v):
    R, H, c = V.survey(h, v, Q.TABLE, TCFG, CFG, RULE)
    return R, H, c, V.summarise(R, H, CFG, RULE)


def test_errors_are_the_widths_of_t013():
    h, v = field(lambda dm: dm.__setitem__((slice(None), slice(3, 6)), .4))
    S = U.Shard(h, v, Q.TABLE, TCFG)
    p = V.visit_errors(S.off, S.dm, S.eg, S.ntr["g"], S.med, Q.TABLE, np.array(Q.T.RANGE_EDGES))
    assert np.isfinite(p).all() and np.allclose(p * S.z, S.dm, atol=1e-12)
    S.dm[:] = 0
    q = V.visit_errors(S.off, S.dm, S.eg, S.ntr["g"], S.med, Q.TABLE, np.array(Q.T.RANGE_EDGES))
    s, r = Q.TABLE[2]
    assert np.allclose(q, s * S.eg * np.sqrt(1 + 2 * r**2))


def test_merge():
    nan = np.nan
    t = np.array([1., 1, 2, 3, 3, 3, 9, 9])
    x = np.array([1., 2, 5, 4, nan, 6, nan, 7])
    p = np.array([1., 1, 1, 1, nan, .5, nan, 2])
    o, T2, X2, P2 = V.merge(np.array([0, 3, 6, 8]), t, x, p, np.array([0, 1, 2]))
    assert o.tolist() == [0, 2, 3, 4] and T2.tolist() == [1, 2, 3, 9]
    assert np.allclose(X2, [1.5, 5, (4 + 4 * 6) / 5, 7]) and np.allclose(P2, [.5**.5, 1, .2**.5, 2])


def test_levels_brute_force():
    rng = np.random.default_rng(3)
    for n in (12, 13, 37, 60):
        x = np.round(rng.normal(0, .02, n), 2)          # with ties
        x[:4] += .3
        p = rng.uniform(.005, .02, n)
        d, r = V.visit_levels(x, p, RULE.s_min, RULE.cn)
        for i in range(n):
            o = np.delete(np.arange(n), i)
            b = np.median(x[o])
            s = max(1, 1.4826 * np.median(abs(x[o] - b) / p[o]) / V._cn_of(RULE.cn, n - 1))
            assert np.isclose(d[i], x[i] - b) and np.isclose(r[i], (x[i] - b) / (s * p[i]))


def test_planted_stars_counted():
    def plant(dm):
        dm[50, 10:16] = .3                      # 200 d
        dm[80, 10:13] = .15                     # three visits only
        dm[110, [5, 6, 7, 8, 20, 25]] = .6      # two faint visits elsewhere
        dm[140, 20] = -.3
    h, v = field(plant)
    R, H, c, doc = survey(h, v)
    assert R["source_id"].tolist() == h["source_id"][[50, 80, 110]].tolist() and c["stars_scored"] == NS
    assert np.isfinite(R["L_k4"]).tolist() == [True, False, True] and np.isfinite(R["L_k3"]).all()
    assert R["duration_k4"][0] == (200 + 280) / 2 and abs(R["depth_k4"][0] - .3) < .01
    assert R["n_faint_out_k4"].tolist() == [0, -1, 2] and R["n_shared_k3"].tolist() == [0, 0, 0]
    assert np.array_equal(R["L_unshared_k3"], R["L_k3"]) and R["refs_min_k3"].min() >= 100
    s = doc["selected"]["k=4 L>=5"]
    assert s["stars"] == 2 == s["left_without_shared"] == s["L_all_ok"] and s["recurrent"] == 1
    assert [(e["depth"], e["duration"], e["recurrent"], e["stars"]) for e in s["table"]] == \
        [("0.2-0.5 mag", "100-300 d", False, 1), (">=0.5 mag", "100-300 d", True, 1)]
    assert s["by_group"]["G17-18 n32-47 D2"] == {"stars": 2, "per_million": 1e4}
    assert s["n_ignored_in"]["0"] == 2 == s["n_groups"]["4"] + s["n_groups"][">=6"]
    assert s["max_gap"]["30-60 d"] == 2 and doc["selected"]["k=3 L>=3"]["stars"] == 3
    g = doc["groups"]["all"]
    f = g["fainter"]["faint_mag"]["5"]
    assert (f["visits"], f["with_next"], f["next_too"]) == (15, 15, 5 + 2 + 3)
    assert np.isclose(f["next_too_expected_random_order"], (30 + 6 + 30) / NV) and g["visits"] == NS * NV
    assert g["brighter"]["faint_mag"]["5"]["visits"] == 1 and g["share_imprecise"] == 0


def test_random_order_has_no_clustering():
    rng = np.random.default_rng(6)
    h, v = field(lambda dm: dm.__setitem__(rng.random(dm.shape) < .05, .3), ns=2000)
    f = survey(h, v)[3]["groups"]["all"]["fainter"]["faint_mag"]["5"]
    e = f["next_too_expected_random_order"]
    assert abs(f["share"] - .05) < .003 and abs(f["next_too"] - e) < 4 * e**.5


def test_shared_epochs_removed():
    def plant(dm):
        dm[::4, 10:15] = .3
        dm[50, 20:26] = .3                      # 50 is not one of the patch
    h, v = field(plant)
    R, *_, doc = survey(h, v)
    s = doc["selected"]["k=4 L>=3"]
    assert s["stars"] == 51 and s["left_without_shared"] == 1
    own = R["source_id"] == h["source_id"][50]
    assert (R["n_shared_k4"][~own] == 5).all() and (R["L_unshared_k4"][~own] == 0).all()
    assert R["n_shared_k4"][own] == 0 and R["L_unshared_k4"][own] == R["L_k4"][own]


def test_status_imprecise_and_equal_times():
    for nv, name in ((4, "fewer_than_5_visits"), (8, "too_few_visits"), (12, "no_run")):
        d = survey(*field(nv=nv))[3]["groups"]["all"]
        assert d["stars_by_status"][name] == NS == sum(d["stars_by_status"].values())
        assert d["visits"] == (NS * nv if nv == 12 else 0)
    for g0 in (14.4, 19.1):
        assert survey(*field(g0=g0))[2]["stars"] == 0
    t = np.tile(np.arange(NV) * 40., (NS, 1))
    t[:, 7] = t[:, 6]
    h, v = field(t=t)
    v["eg_q"][5::NV] = round(12 * np.log2(.05 / 1e-5))
    _, _, c, doc = survey(h, v)
    g = doc["groups"]["all"]
    assert c["visits_merged"] == NS and g["visits"] == NS * (NV - 1) and g["stars_by_status"]["no_run"] == NS
    assert np.isclose(g["share_imprecise"], 1 / (NV - 1))


def test_ignored_visits_against_the_depth():
    def plant(dm):
        dm[[50, 80, 110], 10:20] = .3
        dm[50, 13:17] = 0                       # four imprecise visits at the normal level
        dm[110, 13] = 0                         # precise: another visit, not ignored
    h, v = field(plant)
    for s in (50, 80):
        v["eg_q"][s * NV + 13:s * NV + 17] = round(12 * np.log2(.11 / 1e-5))
    R, *_, doc = survey(h, v)
    assert R["n_ignored_in_k4"].tolist() == [4, 4, 0]
    assert abs(R["ignored_depth_k4"][0]) < .02 and abs(R["ignored_depth_k4"][1] - .3) < .02
    d = doc["selected"]["k=4 L>=3"]
    assert d["with_ignored_visits"] == 2 and d["ignored_exclude_depth"] == {"shallower": 1, "deeper": 0}


# ------------------------------------------------------------------ files
@pytest.fixture
def tree(tmp_path, monkeypatch):
    def make(cells):
        sha = Q.chain(tmp_path / "c", cells)
        monkeypatch.setattr(X13, "load_config", lambda: {**TCFG, "files_sha256": sha})
        return tmp_path / "c", tmp_path / "out"
    return make


def test_run_resume_summary(tree, tmp_path, capsys):
    c, out = tree([S1.DEV] * 3)
    with pytest.raises(B.ChainError, match="repository"):
        X.run(c, ROOT / "experiments" / "x", **Q.KW)
    lines = []
    kw = {**Q.KW, "log": lines.append}
    m = X.run(c, out, files=1, **kw)
    assert B.ok(m) and m["totals"]["done"] == 1, m["units"]
    with pytest.raises(B.ChainError):
        X.summary(c, out, allow_dirty=True)             # incomplete
    m = X.run(c, out, files=5, **kw)
    assert B.ok(m) and (m["totals"]["skipped"], m["totals"]["done"]) == (1, 2)
    assert m["counts"]["stars"] == 120 and m["counts"]["stars_selected"] == 9
    assert sum(x.startswith("[") for x in lines) == 3
    assert sum(x.startswith("expected:") and "all 3 files" in x for x in lines) == 1
    assert max(u["peak_rss_bytes"] for u in m["units"]) < 1.5 * 2**30
    doc = X.summary(c, out, allow_dirty=True)
    X.show(doc)
    assert doc["selected"]["k=3 L>=5"]["stars"] == 9 and doc["selected"]["k=4 L>=3"]["stars"] == 0
    tab = pq.read_table(out / "selected.parquet")
    assert tab.num_rows == 9 and tab.column_names == list(V.columns(RULE))
    text = capsys.readouterr().out + "".join(lines) + "".join(p.read_text() for p in out.glob("*.json"))
    assert not any(str(s) in text for s in tab.column("source_id").to_pylist())
    json.loads((out / "summary.json").read_text())


@pytest.mark.parametrize("cell", [S1.VAL, S1.HELD])
def test_val_and_held_out_refused(tree, cell):
    c, out = tree([cell])
    m = X.run(c, out, **Q.KW)
    assert not B.ok(m) and not list(out.glob("*.parquet"))
    err = m["units"][0]["error"]
    assert "validation cell" in err if cell == S1.VAL else "HoldoutViolation" in err, err
