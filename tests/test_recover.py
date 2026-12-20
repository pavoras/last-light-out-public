"""f1_recover end to end: different schedules per stratum, non-equal weights, checked
against a hand computation; completeness, g_valid and weight-coverage guards."""
import json
import os

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="pandas not installed")
pytest.importorskip("pyarrow", reason="pyarrow not installed")

from lastlightout import f1                                  # noqa: E402
from lastlightout.f1select import source_list_sha256         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S_JD, E_JD = 2456863.5, 2458868.5        # 2014-07-25, 2020-01-20: mission length 2005 d
L = E_JD - S_JD
OFF = f1.GAIA_TIME_OFFSET_JD
N_STARTS = 23050                         # midpoint grid over [s - D, e]: step 0.1 d for D = 300

# Hand computation, 300-d box, k = 2, starts uniform over [s - 300, e] (length 2305 d).
# A: 40 single-transit visits at s + (j + 1/2) P, P = 2005/40 = 50.125. A window of 300 d
#    holds >= 2 visits for a start set of length (N - 3) P + 300 = 2154.625 (2P < 300);
#    it never holds all 40, so a visit outside always exists.
# B: 8 visits, P = 250.625 > 150: >= 2 in the window for 7 * (300 - P) = 345.625;
#    the window never holds all 8.
# C: 3 visits at m - 100, m, m + 100 (m = mission middle). >= 2 visits in [x, x + 300)
#    for x in (m - 300, m] (length 300); of that, all three are in the window for
#    x in (m - 200, m - 100] (no visit outside), so the frac_out measure is 200.
#    C also has one transit 20 d before mission start (inside the time-detection margin):
#    kept, it would make every start "before" (measure 300); it must be dropped.
FRAC_OUT = dict(A=2154.625 / 2305, B=345.625 / 2305, C=200.0 / 2305)
WEIGHTS = {"b0|m0|d0": 1.0, "b1|m1|d0": 2.0, "b2|m2|d1": 5.0, "b0|m3|d0": 100.0}
EXPECT_WEIGHTED = (1 * FRAC_OUT["A"] + 2 * FRAC_OUT["B"] + 5 * FRAC_OUT["C"]) / 8   # 0.20856
EXPECT_EQUAL = (FRAC_OUT["A"] + FRAC_OUT["B"] + FRAC_OUT["C"]) / 3                 # 0.39049


def schedule(kind):
    if kind == "A":
        return S_JD + (np.arange(40) + 0.5) * (L / 40)
    if kind == "B":
        return S_JD + (np.arange(8) + 0.5) * (L / 8)
    m = S_JD + L / 2
    return np.array([S_JD - 20.0, m - 100, m, m + 100])


# (source_id, pos_id, beta_band, mag_bin, G, density, schedule); all ids in cell 0
SOURCES = [
    (101, 0, 0, 0, 14.0, 1800.0, "A"), (102, 1, 0, 0, 13.0, 2500.0, "A"),
    (201, 2, 1, 1, 16.0, 1800.0, "B"), (202, 3, 1, 1, 16.5, 900.0, "B"),
    (301, 4, 2, 2, 18.0, 10000.0, "C"), (302, 5, 2, 2, 18.5, 20000.0, "C"),
    (401, 6, 0, 3, 19.5, 1800.0, "A"),          # 19 < G: outside the target, weight ignored
]


def build(tmp_path, *, batch_size=50, weights=None, drop_g_valid=False):
    with open(os.path.join(ROOT, "experiments", "T001", "config.json")) as f:
        cfg = json.load(f)
    rc = cfg["recover"]
    rc["n_starts"], rc["n_boot"] = N_STARTS, 30
    if weights is not None:
        wp = tmp_path / "weights.json"
        wp.write_text(json.dumps(dict(weights=weights, label="test weights")))
        rc["weights_file"] = str(wp)
    cfg_p = tmp_path / "config.json"
    cfg_p.write_text(json.dumps(cfg))

    src = pd.DataFrame([dict(source_id=s, pos_id=p, beta_band=b, lon_bin=0, hemisphere="N",
                             mag_bin=m, G=g, n_cell=100, density_deg2=d, capped=False)
                        for s, p, b, m, g, d, _ in SOURCES])
    sel = tmp_path / "sel"
    sel.mkdir()
    src.to_parquet(sel / "sources.parquet", index=False)

    rows = []
    for s, *_, kind in SOURCES:
        for t in schedule(kind):
            rows.append(dict(source_id=s, g_obs_time=t - OFF, g_valid=True))
        if kind == "A":     # invalid transits between the visits: must be ignored
            for t in S_JD + np.arange(1, 40) * (L / 40):
                rows.append(dict(source_id=s, g_obs_time=t - OFF, g_valid=False))
    ep = pd.DataFrame(rows)
    ep["transit_id"] = np.arange(len(ep))
    ep["transit_acq_flags"] = 0
    ep = ep[["source_id", "transit_id", "g_obs_time", "transit_acq_flags", "g_valid"]]
    if drop_g_valid:
        ep = ep.drop(columns="g_valid")

    fetch = tmp_path / "fetch"
    (fetch / "batches").mkdir(parents=True)
    ids = np.unique(src.source_id.to_numpy(np.int64))
    (fetch / "plan.json").write_text(json.dumps(dict(
        source_list_sha256=source_list_sha256(ids), n_sources=len(ids), batch_size=batch_size)))
    for k in range(0, len(ids), batch_size):
        part = ep[ep.source_id.isin(ids[k:k + batch_size])]
        part.to_parquet(fetch / "batches" / f"batch_{k // batch_size:05d}.parquet", index=False)
    return sel, fetch, cfg_p


@pytest.fixture
def grid_starts(monkeypatch):
    """Deterministic midpoint grid of starts, so the hand computation holds to ~1e-4."""
    def draw(rng, n, D, start, end):
        return start - D + (end - start + D) * (np.arange(n) + 0.5) / n
    monkeypatch.setattr(f1, "draw_starts", draw)


def run(tmp_path, sel, fetch, cfg_p, *extra):
    import f1_recover
    out = tmp_path / "out"
    f1_recover.main([str(sel), str(fetch), str(out), "--config", str(cfg_p), *extra])
    return out


def verdict_value(out, stat="frac_out"):
    wt = pd.read_csv(out / "weighted_target.csv")
    v = wt[(wt.duration == 300) & (wt["shape"] == "box") & (wt.k == 2) & (wt.stat == stat)]
    return float(v["value"].iloc[0])


def test_weighted_strata_hand_computation(tmp_path, grid_starts, capsys):
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS)
    out = run(tmp_path, sel, fetch, cfg_p)
    text = capsys.readouterr().out
    bm = pd.read_csv(out / "strata_band_x_mag.csv")
    bm = bm[(bm.duration == 300) & (bm["shape"] == "box") & (bm.k == 2)]
    bm = bm.set_index(["beta_band", "mag_bin"])
    assert bm.loc[(0, 0), "frac_out"] == pytest.approx(FRAC_OUT["A"], abs=2e-4)
    assert bm.loc[(1, 1), "frac_out"] == pytest.approx(FRAC_OUT["B"], abs=2e-4)
    assert bm.loc[(2, 2), "frac_out"] == pytest.approx(FRAC_OUT["C"], abs=2e-4)
    assert bm.loc[(2, 2), "frac"] == pytest.approx(300 / 2305, abs=2e-4)
    # weighted target value and verdict (0.1 <= 0.2086 < 0.3: restrict)
    assert verdict_value(out) == pytest.approx(EXPECT_WEIGHTED, abs=3e-4)
    line = (out / "verdict.txt").read_text().rstrip()
    assert line.startswith("F1 VERDICT: restrict;")
    assert "PROVISIONAL" not in line and "PARTIAL" not in line
    assert line.endswith("; passing strata (band|mag): b0|m0")
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["rows_outside_mission_dropped"] == 2          # one per C source
    assert meta["rows_used"] == 2 * 40 + 2 * 8 + 2 * 3 + 40
    assert meta["verdict"] == "restrict" and meta["provisional"] is False
    assert "rows outside mission window dropped 2" in text


def test_equal_weights_provisional(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path)
    out = run(tmp_path, sel, fetch, cfg_p)
    assert verdict_value(out) == pytest.approx(EXPECT_EQUAL, abs=3e-4)
    assert (out / "verdict.txt").read_text().startswith("PROVISIONAL (equal weights) F1 VERDICT: pass")


def test_weighted_stratum_without_data_aborts(tmp_path, grid_starts, capsys):
    w = dict(WEIGHTS)
    w["b3|m0|d0"] = 1.0
    sel, fetch, cfg_p = build(tmp_path, weights=w)
    with pytest.raises(SystemExit, match=r"b3\|m0\|d0"):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out" / "verdict.txt").exists()
    out = run(tmp_path, sel, fetch, cfg_p, "--allow-missing-strata")
    line = (out / "verdict.txt").read_text()
    assert line.startswith("PROVISIONAL (weighted strata without data: b3|m0|d0) F1 VERDICT:")
    assert "b3|m0|d0" in capsys.readouterr().out
    assert verdict_value(out) == pytest.approx(EXPECT_WEIGHTED, abs=3e-4)   # renormalised


def test_partial_fetch_gives_no_verdict(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path, batch_size=4)          # 7 sources: 2 batches
    os.remove(fetch / "batches" / "batch_00001.parquet")
    with pytest.raises(SystemExit, match="1/2 batches"):
        run(tmp_path, sel, fetch, cfg_p)
    out = run(tmp_path, sel, fetch, cfg_p, "--allow-partial")
    line = (out / "verdict.txt").read_text()
    assert line.startswith("PARTIAL (1/2 batches) PROVISIONAL (equal weights) F1 RESULT (no verdict);")
    assert "VERDICT" not in line
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["verdict"] is None and meta["partial"] is True
    assert meta["n_sources_in_results"] == 4                   # unfetched sources not scored


def test_plan_for_other_list_aborts(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path)
    plan = json.loads((fetch / "plan.json").read_text())
    plan["source_list_sha256"] = "0" * 64
    (fetch / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit, match="different source list"):
        run(tmp_path, sel, fetch, cfg_p)
    os.remove(fetch / "plan.json")
    with pytest.raises(SystemExit, match="no fetch plan"):
        run(tmp_path, sel, fetch, cfg_p)


def test_missing_g_valid_column_is_an_error(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path, drop_g_valid=True)
    with pytest.raises(SystemExit, match="g_valid"):
        run(tmp_path, sel, fetch, cfg_p)
