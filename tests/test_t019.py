"""Tests of T019 (scripts/t019_rules.py) on synthetic data only."""
import json

import numpy as np
import pandas as pd
import pytest

import test_t016 as S
from test_t016 import CURVE, Q, RULE, TCFG, W, X, meds, small, stars

import t019_rules as Y  # noqa: E402

CFG = {**Y.load_config(), "durations_d": [600.0]}


def test_rules():
    r = Y.rules(np.array([0, 1, 2, 4]), np.array([400., 401., 10., 10.]), CFG)
    assert {k: v.tolist() for k, v in r.items()} == {
        "R1_max0": [True, False, False, False], "R1_max1": [True, True, False, False], "R1_max2": [True, True, True, False],
        "R1_max3": [True, True, True, False], "R2": [True, False, True, True], "R1_max1+R2": [True, False, False, False]}


def test_faint_visits_of_hosts_and_outside_the_run():
    off, v = stars(3, noise=.3)
    v["g"][[60 + 5, 60 + 50, 120 + 7]] += [.3, .3, .05]        # two in star 1; one below the least depth in star 2
    assert Y.host_visits(off, v, Q.TABLE, TCFG, RULE, 4).tolist() == [0, 2, 0]
    g = v["g"].copy()
    g[60 + 20:60 + 30] += .3
    g[60 + 33] += .3                                            # of the planted dim, but after normal visits
    a, m = W.described(off, v["t"], g, v["eg"], v["ntr"], Q.TABLE, TCFG, RULE, 4)
    assert np.flatnonzero(np.isfinite(a["L"])).tolist() == [1] and a["n_faint_out"][1] == 3
    t = v["t"][60:]
    n = Y.outside_visits(*m, a["level"], a["s"], a["t_first"], a["t_last"], np.full(3, t[20]), np.full(3, t[33]), 3., 3., .07)
    assert n.tolist() == [[0, 0], [3, 1], [0, 0]]
    assert a["max_gap"][1] == np.diff(t[20:30]).max()


def hosts():
    off, v = stars(6)
    v["g"][[60 + 3, 60 + 56]] += .4                             # star 1: two faint visits of its own
    med = meds(off, v["g"])
    return {"rows": pd.DataFrame({"source_id": np.arange(6), "g": med}), "first": np.arange(6) != 5, "off": off, "series": v,
            "curve": CURVE, "table": Q.TABLE, "rule": RULE}


def test_planted_dims_equal_t016_and_losses_add_up(tmp_path, monkeypatch):
    c16, H = small(), hosts()
    pick = Y.picked(CFG, c16)
    assert len(pick) == 4                                       # headline and one duration, two shapes
    own = Y.host_visits(H["off"], H["series"], Q.TABLE, TCFG, RULE, 4)
    assert own[1] == 2 and own.sum() == 2
    C, names = Y.plant(H, own, pick, CFG, c16, TCFG)
    full = W.inject(H["off"], H["series"], H["rows"].g.to_numpy(), np.arange(6), CURVE, Q.TABLE, c16, TCFG, RULE)
    assert np.array_equal(C["hits"][:, :, :2], full["hits"][..., 0][:, pick]) and C["hits"].sum() > 0
    k1 = names.index("R1_max1")
    assert np.allclose(C["hits"][..., None] - C["kept"][..., :4], C["lost"].sum(-1))
    assert C["kept"][1, ..., k1].sum() < C["hits"][1].sum() / 2 and C["lost"][1, ..., 1, :2].sum() > 0
    assert C["lost"][np.arange(6) != 1][..., :2].sum() == 0     # no other star has faint visits
    assert (C["trials"][:, :, 2] < C["trials"][:, :, 0]).all() and (C["trials"][:, :, 2] > 0).all()
    grid = pick.index(next(i for i in pick if W.cells(c16)[i]["cell"] == "grid"))
    assert (C["trials"][:, grid, 1] <= C["trials"][:, grid, 2]).all()

    monkeypatch.setattr(X, "load_config", lambda: c16)
    np.savez(tmp_path / "host_counts.npz", first=H["first"], **full)
    rows = W.completeness(full, {"ruwe_below": H["first"]}, {"all": np.ones(6, bool)}, W.resample(60, 6, 50, "b"),
                          {**c16, "min_hosts": 1})
    X.write_csv(rows, tmp_path / "completeness.csv", ("x",))

    def doc():
        (tmp_path / "inject.json").write_text(json.dumps({"host_counts_sha256": X.sha(tmp_path / "host_counts.npz"),
                                                          "lineage": {"t016_config_sha256": X.config_sha()}}))
    doc()
    assert Y.check_t016(C, pick, H["first"], tmp_path, tmp_path, c16) == 4 * 2 * 3
    t = pd.DataFrame(Y.table(C, names, pick, H["first"], W.resample(60, 6, 50, "b"), CFG, c16))
    assert len(t) == 4 * 3 * 3 * 6 and np.allclose(t.recovered_with, t.recovered_without * (1 - t.lost_share), equal_nan=True)
    q = t[t["rule"].str.fullmatch(r"R1_max\d") & (t.recovered_without > 0)]
    assert np.allclose(q[[f"lost_{k}" for k in Y.LOSS]].sum(axis=1), q.lost_share)
    full["hits"][0, pick[0], 0, 0, 0] += 1
    np.savez(tmp_path / "host_counts.npz", first=H["first"], **full)
    doc()
    with pytest.raises(Y.B.ChainError, match="differ from those of T016"):
        Y.check_t016(C, pick, H["first"], tmp_path, tmp_path, c16)


def test_stars_left(monkeypatch):
    monkeypatch.setattr(Y.holdout, "is_held_out", lambda s: np.zeros(len(s), bool))
    d = pd.DataFrame({"source_id": range(5), "visits": [40, 40, 40, 40, 20], "snr": 20., "kind": "main_sequence", "ruwe": 1.,
                      "n_faint_out_k4": [0, 3, 1, 0, 0], "max_gap_k4": [100., 100, 500, 100, 100],
                      "depth_k4": [.3, .3, .3, .6, .3], "duration_k4": 500., "L_unshared_k4": [6., 6, 6, 3.5, 6],
                      "cls": ["ECL", "ECL", "no class", "no class", "ECL"]})
    r = Y.stars_left(d, CFG, S.CFG)
    a = r["L>=5, any depth and duration"]
    assert [a[k]["stars"] for k in ("no_rule", "R1_max1", "R2", "R1_max1+R2")] == [3, 2, 2, 1]
    assert a["R1_max1"]["by_class"] == {"ECL": 1, "no class": 1}
    assert r["L>=3, any depth and duration"]["no_rule"]["stars"] == 4 and r["L>=3, measured in the headline bin"]["no_rule"]["stars"] == 3
