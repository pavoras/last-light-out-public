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
WEIGHTS = {"b0|m0": 1.0, "b1|m1": 2.0, "b2|m2": 5.0, "b0|m3": 100.0}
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


def build(tmp_path, *, batch_size=50, weights=None, drop_g_valid=False, no_rows=(),
          max_no_rows=None, extra_sources=(), n_boot=30, src_edit=None):
    """no_rows: listed source ids for which the fetch returned no epoch rows (after the
    retry); extra_sources: further SOURCES-like tuples (schedule None = no rows);
    src_edit: function applied to the source table before it is written."""
    with open(os.path.join(ROOT, "experiments", "T001", "config.json")) as f:
        cfg = json.load(f)
    rc = cfg["recover"]
    rc["n_starts"], rc["n_boot"] = N_STARTS, n_boot
    if max_no_rows is not None:
        rc["no_epoch_rows_max_fraction"] = max_no_rows
    if weights is not None:
        wp = tmp_path / "weights.json"
        wp.write_text(json.dumps(dict(weights=weights, label="test weights")))
        rc["weights_file"] = str(wp)
    else:
        rc["weights_file"] = None  # the shipped config points at the population weights
    cfg_p = tmp_path / "config.json"
    cfg_p.write_text(json.dumps(cfg))

    src = pd.DataFrame([dict(source_id=s, pos_id=p, beta_band=b, lon_bin=0, hemisphere="N",
                             mag_bin=m, G=g, n_cell=100, density_deg2=d, capped=False)
                        for s, p, b, m, g, d, _ in [*SOURCES, *extra_sources]])
    if src_edit is not None:
        src = src_edit(src)
    sel = tmp_path / "sel"
    sel.mkdir()
    src.to_parquet(sel / "sources.parquet", index=False)

    rows = []
    for s, *_, kind in [*SOURCES, *extra_sources]:
        if kind is None or s in no_rows:
            continue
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
        b = ids[k:k + batch_size]
        part = ep[ep.source_id.isin(b)]
        empty = sorted(int(x) for x in b if x not in set(part.source_id))
        (fetch / "batches" / f"batch_{k // batch_size:05d}.json").write_text(json.dumps(dict(
            layout="scalar", n_ids=len(b), rows=len(part), sources_with_rows=int(part.source_id.nunique()),
            unexpected_rows_dropped=0, columns_received=[], g_valid_present=not drop_g_valid,
            retry_batch_size=1, retry_calls=len(empty), retried=empty, recovered_on_retry=[],
            no_epoch_rows=empty)))
        part.to_parquet(fetch / "batches" / f"batch_{k // batch_size:05d}.parquet", index=False)
    return sel, fetch, cfg_p


def edit_record(fetch, k=0, **changes):
    p = fetch / "batches" / f"batch_{k:05d}.json"
    rec = json.loads(p.read_text())
    rec.update(changes)
    p.write_text(json.dumps(rec))
    return rec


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


def test_weighted_stratum_without_data_aborts(tmp_path, grid_starts):
    w = dict(WEIGHTS)
    w["b3|m0"] = 1.0
    sel, fetch, cfg_p = build(tmp_path, weights=w)
    with pytest.raises(SystemExit, match=r"weighted strata have no data: b3\|m0"):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out").exists()
    # the imputation option is gone; --allow-partial does not excuse a complete run
    with pytest.raises(SystemExit):
        run(tmp_path, sel, fetch, cfg_p, "--allow-missing-strata")
    with pytest.raises(SystemExit, match=r"b3\|m0"):
        run(tmp_path, sel, fetch, cfg_p, "--allow-partial")
    assert not (tmp_path / "out" / "verdict.txt").exists()


@pytest.mark.parametrize("change", ["drop", "zero"])
def test_sampled_stratum_without_weight_aborts(tmp_path, grid_starts, change):
    w = dict(WEIGHTS)
    if change == "drop":
        del w["b2|m2"]
    else:
        w["b2|m2"] = 0.0
    sel, fetch, cfg_p = build(tmp_path, weights=w)
    with pytest.raises(SystemExit, match=r"sampled strata have no weight: b2\|m2"):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out").exists()


def test_density_keyed_weights_refused(tmp_path, grid_starts):
    w = {f"{k}|d0": v for k, v in WEIGHTS.items()}
    sel, fetch, cfg_p = build(tmp_path, weights=w)
    with pytest.raises(SystemExit, match="D004"):
        run(tmp_path, sel, fetch, cfg_p)


def test_mismatch_in_partial_run_is_provisional(tmp_path, grid_starts):
    w = dict(WEIGHTS)
    w["b3|m0"] = 1.0
    sel, fetch, cfg_p = build(tmp_path, batch_size=4, weights=w)    # sources 101..202 | 301..401
    os.remove(fetch / "batches" / "batch_00001.parquet")
    out = run(tmp_path, sel, fetch, cfg_p, "--allow-partial")
    line = (out / "verdict.txt").read_text()
    assert line.startswith("PARTIAL (1/2 batches) PROVISIONAL (strata mismatch: ")
    assert "b2|m2" in line and "b3|m0" in line and "F1 RESULT (no verdict)" in line
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["verdict"] is None
    assert meta["weighted_strata_without_data"] == ["b2|m2", "b3|m0"]


def test_ids_without_epoch_rows_count_as_unrecoverable(tmp_path, grid_starts, capsys):
    # 202 (b1|m1) has no epoch rows at all. Population value (verdict): 202 counts as not
    # recoverable, so b1|m1 = (B + 0) / 2. Conditional value: 202 left out, b1|m1 = B.
    # 1/7 = 14.3 % > 5 %: no verdict by default (data-quality limit)
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS, no_rows=(202,))
    with pytest.raises(SystemExit, match=r"1 of 7 requested ids \(14.3%\) returned no epoch rows"):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out").exists()
    # with a limit of 20 % (configurable) the verdict is given on the population value
    cfg = json.loads(cfg_p.read_text())
    cfg["recover"]["no_epoch_rows_max_fraction"] = 0.2
    cfg_p.write_text(json.dumps(cfg))
    out = run(tmp_path, sel, fetch, cfg_p)
    expect_pop = (1 * FRAC_OUT["A"] + 2 * FRAC_OUT["B"] / 2 + 5 * FRAC_OUT["C"]) / 8     # 0.18982
    assert verdict_value(out) == pytest.approx(expect_pop, abs=3e-4)
    wc = pd.read_csv(out / "weighted_target_conditional.csv")
    wc = wc[(wc.duration == 300) & (wc["shape"] == "box") & (wc.k == 2) & (wc.stat == "frac_out")]
    assert float(wc["value"].iloc[0]) == pytest.approx(EXPECT_WEIGHTED, abs=3e-4)
    assert float(wc["weight_coverage"].iloc[0]) == pytest.approx(1.0)
    bm = pd.read_csv(out / "strata_band_x_mag.csv")
    bm = bm[(bm.duration == 300) & (bm["shape"] == "box") & (bm.k == 2)].set_index(["beta_band", "mag_bin"])
    assert bm.loc[(1, 1), "frac_out"] == pytest.approx(FRAC_OUT["B"] / 2, abs=2e-4)
    assert bm.loc[(1, 1), "n_sources"] == 2
    line = (out / "verdict.txt").read_text()
    assert line.startswith("F1 VERDICT: restrict;")
    assert f"= {expect_pop:.3f} (90%" in line
    assert "ids without epoch rows 1/7 (14.3%, counted as not recoverable)" in line
    assert f"conditional on ids with epoch rows {EXPECT_WEIGHTED:.3f} (weight coverage 100.0%)" in line
    nr = pd.read_csv(out / "no_epoch_rows_band_x_mag.csv").set_index(["beta_band", "mag_bin"])
    assert nr.loc[(1, 1), "n_requested"] == 2 and nr.loc[(1, 1), "n_no_epoch_rows"] == 1
    assert nr.loc[(1, 1), "frac_no_epoch_rows"] == pytest.approx(0.5)
    assert nr["n_no_epoch_rows"].sum() == 1
    assert (out / "no_epoch_rows_density_x_mag.csv").exists()
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["n_no_epoch_rows"] == 1 and meta["n_sources_scored"] == 7
    assert meta["n_sources_with_epoch_rows"] == 6
    assert meta["verdict_value"] == pytest.approx(expect_pop, abs=3e-4)
    assert meta["conditional_value"] == pytest.approx(EXPECT_WEIGHTED, abs=3e-4)
    ps = pd.read_parquet(out / "per_source.parquet")
    r202 = ps[ps.source_id == 202]
    assert len(r202) == 4 * 2 * 3 and r202["no_epoch_rows"].all()
    assert (r202[["frac", "frac_out", "frac_both"]] == 0).all().all()
    assert not ps.loc[ps.source_id != 202, "no_epoch_rows"].any()
    assert "b1|m1': '1/2'" in capsys.readouterr().out


def test_exclusion_would_flip_verdict(tmp_path, grid_starts):
    # Review case: the conditional value passes, the population value does not. Equal
    # weights over b0|m0 (A) and b2|m2 (C) only; one of the two b0|m0 sources has no rows.
    # Conditional: (A + C) / 2 = 0.511 (pass); population: (A/2 + C) / 2 = 0.277 (restrict).
    w = {"b0|m0": 1.0, "b2|m2": 1.0}
    keep = {101, 102, 301, 302}
    sel, fetch, cfg_p = build(tmp_path, weights=w, no_rows=(102,), max_no_rows=0.3,
                              src_edit=lambda s: s[s.source_id.isin(keep)])
    out = run(tmp_path, sel, fetch, cfg_p)
    pop = (FRAC_OUT["A"] / 2 + FRAC_OUT["C"]) / 2
    cond = (FRAC_OUT["A"] + FRAC_OUT["C"]) / 2
    assert verdict_value(out) == pytest.approx(pop, abs=3e-4)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["verdict"] == "restrict" and meta["conditional_value"] == pytest.approx(cond, abs=3e-4)
    assert f1.verdict(meta["conditional_value"]) == "pass"


def test_too_many_ids_without_rows_partial_is_incomplete(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path, no_rows=(202, 302))
    out = run(tmp_path, sel, fetch, cfg_p, "--allow-partial")
    line = (out / "verdict.txt").read_text()
    assert line.startswith("INCOMPLETE (2/7 ids without epoch rows, 28.6% > 5.0%) ")
    assert "F1 RESULT (no verdict)" in line and "VERDICT:" not in line
    assert json.loads((out / "run_meta.json").read_text())["verdict"] is None


def test_stratum_made_only_of_empty_ids(tmp_path, grid_starts):
    # both b2|m2 sources without epoch rows: in the population value the stratum is
    # sampled and not recoverable (0); the conditional value has no data for it and
    # drops it, with weight coverage 3/8.
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS, no_rows=(301, 302), max_no_rows=0.5)
    out = run(tmp_path, sel, fetch, cfg_p)
    pop = (1 * FRAC_OUT["A"] + 2 * FRAC_OUT["B"] + 5 * 0.0) / 8
    cond = (1 * FRAC_OUT["A"] + 2 * FRAC_OUT["B"]) / 3
    assert verdict_value(out) == pytest.approx(pop, abs=3e-4)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["verdict"] == "restrict"
    assert meta["conditional_value"] == pytest.approx(cond, abs=3e-4)
    assert meta["conditional_weight_coverage"] == pytest.approx(3 / 8)
    assert "(weight coverage 37.5%)" in (out / "verdict.txt").read_text()


def test_batch_record_required_and_consistent(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path, no_rows=(202,), max_no_rows=0.2)
    rec_p = fetch / "batches" / "batch_00000.json"
    rec = json.loads(rec_p.read_text())
    rec_p.write_text(json.dumps(dict(rec, no_epoch_rows=[], retried=[], retry_calls=0)))
    with pytest.raises(SystemExit, match="do not match the batch record"):   # disagrees with Parquet
        run(tmp_path, sel, fetch, cfg_p)
    del rec["no_epoch_rows"]                                          # fetched without retry
    rec_p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="no_epoch_rows"):
        run(tmp_path, sel, fetch, cfg_p)
    os.remove(rec_p)
    with pytest.raises(SystemExit, match="no batch record"):
        run(tmp_path, sel, fetch, cfg_p)


def test_bootstrap_invalid_share_reported(tmp_path, grid_starts, capsys):
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS)
    out = run(tmp_path, sel, fetch, cfg_p)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["bootstrap_n"] == 30 and 0.0 <= meta["bootstrap_invalid_fraction"] < 1.0
    assert "invalid replicates" in (out / "verdict.txt").read_text()
    assert "bootstrap: 30 replicates" in capsys.readouterr().out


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


# ------------------------------------------------- round 3: input validation
def rewrite_batch(fetch, df, k=0, **rec_changes):
    """Replace the Parquet of batch k and keep its record's counts consistent."""
    df.to_parquet(fetch / "batches" / f"batch_{k:05d}.parquet", index=False)
    rec = dict(rows=len(df), sources_with_rows=int(df.source_id.nunique()))
    rec.update(rec_changes)
    return edit_record(fetch, k, **rec)


def test_duplicate_id_in_source_list_aborts(tmp_path, grid_starts):
    # review case: a duplicated recoverable source would be counted twice
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS,
                              src_edit=lambda s: pd.concat([s, s[s.source_id == 101]], ignore_index=True))
    with pytest.raises(SystemExit, match=r"source list has 1 duplicate source ids \(e.g. \[101\]\)"):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("key", ["no_epoch_rows", "retried", "recovered_on_retry"])
def test_duplicate_id_in_batch_record_aborts(tmp_path, grid_starts, key):
    sel, fetch, cfg_p = build(tmp_path, no_rows=(202,), max_no_rows=0.2)
    if key == "recovered_on_retry":          # 201 retried and recovered, listed twice
        edit_record(fetch, retried=[201, 202], retry_calls=2, recovered_on_retry=[201, 201])
        dup = 201
    else:
        edit_record(fetch, **{key: [202, 202]})
        dup = 202
    with pytest.raises(SystemExit, match=f"record field '{key}' repeats source ids \\[{dup}\\]"):
        run(tmp_path, sel, fetch, cfg_p)


def test_duplicate_transit_rows_abort(tmp_path, grid_starts):
    sel, fetch, cfg_p = build(tmp_path)
    df = pd.read_parquet(fetch / "batches" / "batch_00000.parquet")
    rewrite_batch(fetch, pd.concat([df, df[df.source_id == 301]], ignore_index=True))
    with pytest.raises(SystemExit, match=r"batch 0: 4 duplicate \(source_id, transit_id\) rows"):
        run(tmp_path, sel, fetch, cfg_p)


def test_rows_of_another_batch_abort(tmp_path, grid_starts):
    # batch 1 carries a copy of rows of an id planned in batch 0
    sel, fetch, cfg_p = build(tmp_path, batch_size=4)
    d0 = pd.read_parquet(fetch / "batches" / "batch_00000.parquet")
    d1 = pd.read_parquet(fetch / "batches" / "batch_00001.parquet")
    rewrite_batch(fetch, pd.concat([d1, d0[d0.source_id == 101]], ignore_index=True), k=1)
    with pytest.raises(SystemExit, match="batch 1: rows for ids outside the planned batch"):
        run(tmp_path, sel, fetch, cfg_p)


def test_g_valid_gap_from_mixed_responses_aborts(tmp_path, grid_starts):
    # review case: the first response had no g_flux, a retry had it; the concatenated
    # batch has g_valid missing for the first response's rows. Read as invalid, those
    # sources would silently score zero; it must abort instead.
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS)
    df = pd.read_parquet(fetch / "batches" / "batch_00000.parquet")
    df["g_valid"] = df["g_valid"].astype("boolean")
    df.loc[df.source_id != 301, "g_valid"] = pd.NA
    rewrite_batch(fetch, df)
    with pytest.raises(SystemExit, match=r"batch 0: g_valid missing for \d+ rows"):
        run(tmp_path, sel, fetch, cfg_p)
    # also with require_g_valid off: a gap is never read as valid or invalid
    cfg = json.loads(cfg_p.read_text())
    cfg["recover"]["require_g_valid"] = False
    cfg_p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="g_valid missing"):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out").exists()


def test_no_missing_value_reaches_scoring():
    kw = dict(start_jd=1000.0, end_jd=3000.0, time_offset_jd=0.0, durations=[300.0],
              shapes=["box"], n_starts=50, seed=1, depth=0.5, faint_limit=20.7, visit_gap=2.0)
    src = pd.DataFrame({"source_id": [5], "G": [16.0]})
    ok = pd.DataFrame({"source_id": 5, "g_obs_time": [1500.0, 1600.0], "g_valid": True})
    assert len(f1.run_recovery(ok, src, **kw)) == 3
    with pytest.raises(AssertionError, match="missing values in 'g_obs_time'"):
        f1.run_recovery(ok.assign(g_obs_time=[1500.0, np.nan]), src, **kw)
    with pytest.raises(AssertionError, match="missing values in 'g_valid'"):
        f1.run_recovery(ok.assign(g_valid=pd.array([True, pd.NA], dtype="boolean")), src, **kw)
    with pytest.raises(AssertionError, match="non-finite values in 'g_obs_time'"):
        f1.run_recovery(ok.assign(g_obs_time=[1500.0, np.inf]), src, **kw)
    with pytest.raises(AssertionError, match="missing values in 'G'"):
        f1.run_recovery(ok, src.assign(G=[np.nan]), **kw)
    with pytest.raises(ValueError, match="duplicate source ids"):
        f1.run_recovery(ok, pd.concat([src, src]), **kw)
    res = pd.DataFrame(dict(duration=300.0, shape="box", k=2, source_id=[1, 2], pos_id=[0, 1],
                            beta_band=0, mag_bin=0, frac=0.5, frac_out=[0.5, np.nan], frac_both=0.5))
    with pytest.raises(AssertionError, match="frac_out"):
        f1.weighted(res, None, [0, 1, 2])
    with pytest.raises(AssertionError, match="frac_out"):
        f1.bootstrap_weighted(res, None, [0, 1, 2], (300.0, "box", 2), 10, seed=1)


def _truncate_parquet(fetch, rec):
    p = fetch / "batches" / "batch_00000.parquet"
    pd.read_parquet(p).groupby("source_id", as_index=False).head(1).to_parquet(p, index=False)


def _drop_key(fetch, rec):
    del rec["retry_calls"]
    (fetch / "batches" / "batch_00000.json").write_text(json.dumps(rec))


RECORD_BREAKS = {          # name: (change(fetch, record), expected message)
    "rows": (lambda f, r: edit_record(f, rows=r["rows"] + 1), r"record rows = \d+ but Parquet rows = \d+"),
    "parquet_truncated": (_truncate_parquet,      # review case: one transit kept per id
                          r"record rows = \d+ but Parquet rows = 6"),
    "n_ids": (lambda f, r: edit_record(f, n_ids=6), r"record n_ids = 6 but planned ids = 7"),
    "sources_with_rows": (lambda f, r: edit_record(f, sources_with_rows=7),
                          r"record sources_with_rows = 7 but ids with rows in the Parquet = 6"),
    "g_valid_present": (lambda f, r: edit_record(f, g_valid_present=False),
                        "record g_valid_present = False but the Parquet has g_valid"),
    "zero_retries": (lambda f, r: edit_record(f, retried=[], retry_calls=0),     # review case
                     "ids without rows are not in the record's retried list"),
    "retry_calls_zero": (lambda f, r: edit_record(f, retry_calls=0),
                         r"record retry_calls = 0 but 1 retried ids in calls of 1 need 1"),
    "retry_calls_high": (lambda f, r: edit_record(f, retried=[201, 202], retry_calls=3,
                                                  recovered_on_retry=[201]),
                         r"record retry_calls = 3 but 2 retried ids in calls of 1 need 2"),
    "retry_batch_size": (lambda f, r: edit_record(f, retry_batch_size=0), "retry_batch_size = 0"),
    "recovered_missing": (lambda f, r: edit_record(f, retried=[201, 202], retry_calls=2),
                          "recovered_on_retry .* is not retried minus no_epoch_rows"),
    "recovered_extra": (lambda f, r: edit_record(f, recovered_on_retry=[202]),
                        "recovered_on_retry .* is not retried minus no_epoch_rows"),
    "retried_outside": (lambda f, r: edit_record(f, retried=[202, 999], retry_calls=2,
                                                 recovered_on_retry=[999]),
                        "'retried' lists ids outside the planned batch"),
    "retry_calls_type": (lambda f, r: edit_record(f, retry_calls="1"), "not a non-negative integer"),
    "missing_key": (_drop_key, r"record lacks \['retry_calls'\]"),
}


@pytest.mark.parametrize("name", sorted(RECORD_BREAKS))
def test_batch_record_checked_against_parquet_and_plan(tmp_path, grid_starts, name):
    sel, fetch, cfg_p = build(tmp_path, no_rows=(202,), max_no_rows=0.2)
    rec = json.loads((fetch / "batches" / "batch_00000.json").read_text())
    n_rows = len(pd.read_parquet(fetch / "batches" / "batch_00000.parquet"))
    assert rec["rows"] == n_rows and rec["retried"] == [202] and rec["retry_calls"] == 1
    run(tmp_path, sel, fetch, cfg_p)                       # the consistent fixture runs
    change, msg = RECORD_BREAKS[name]
    change(fetch, rec)
    with pytest.raises(SystemExit, match=msg):
        run(tmp_path, sel, fetch, cfg_p)


def test_retry_calls_with_larger_retry_batches(tmp_path, grid_starts):
    # 3 ids retried in calls of 2 -> 2 calls; 201 recovered on the retry
    sel, fetch, cfg_p = build(tmp_path, no_rows=(202, 302), max_no_rows=0.3)
    edit_record(fetch, retried=[201, 202, 302], recovered_on_retry=[201], retry_batch_size=2,
                retry_calls=2)
    run(tmp_path, sel, fetch, cfg_p)
    edit_record(fetch, retry_calls=3)
    with pytest.raises(SystemExit, match=r"retry_calls = 3 but 3 retried ids in calls of 2 need 2"):
        run(tmp_path, sel, fetch, cfg_p)


@pytest.mark.parametrize("G, stored", [(19.5, 2), (17.0, 2), (15.0, 1), (20.6, 3), (float("nan"), 2)])
def test_magnitude_bins_recomputed_from_g(tmp_path, grid_starts, G, stored):
    # review case: G = 19.5 labelled bin 2 would enter the G <= 19 target
    def edit(s):
        s = s.copy()
        s.loc[s.source_id.isin([301, 302]), "G"] = G
        s.loc[s.source_id.isin([301, 302]), "mag_bin"] = stored
        return s
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS, src_edit=edit)
    msg = "2 sources without a finite G" if np.isnan(G) else (
        r"2 sources: stored mag_bin differs from the bin recomputed from G with edges "
        r"\[15.0, 17.0, 19.0, 20.5\]")
    with pytest.raises(SystemExit, match=msg):
        run(tmp_path, sel, fetch, cfg_p)
    assert not (tmp_path / "out").exists()


def test_magnitude_bin_edges_are_right_closed(tmp_path, grid_starts):
    # G exactly on an edge belongs to the lower bin: 19.0 -> bin 2, 17.0 -> bin 1
    def edit(s):
        s = s.copy()
        s.loc[s.source_id == 301, "G"] = 19.0
        s.loc[s.source_id == 201, "G"] = 17.0
        return s
    sel, fetch, cfg_p = build(tmp_path, weights=WEIGHTS, src_edit=edit)
    out = run(tmp_path, sel, fetch, cfg_p)
    assert (out / "verdict.txt").read_text().startswith("F1 VERDICT:")


def test_bootstrap_invalid_fraction_known_by_construction(tmp_path, grid_starts, capsys):
    # Band 3 gets two positions in different strata (b3|m0 at position 7, b3|m1 at 8).
    # A replicate draws 2 positions with replacement in band 3 and misses one of them
    # with probability 1/2. Band 0 has positions 0, 1 (b0|m0) and 6 (b0|m3, not target):
    # b0|m0 is empty when all 3 draws give position 6, probability 1/27. Bands 1 and 2
    # are never empty. Bands are drawn independently: invalid share 1 - (1/2)(26/27) = 14/27.
    extra = [(501, 7, 3, 0, 14.0, 1800.0, "A"), (502, 8, 3, 1, 16.0, 1800.0, "B")]
    w = dict(WEIGHTS, **{"b3|m0": 1.0, "b3|m1": 1.0})
    n = 4000
    sel, fetch, cfg_p = build(tmp_path, weights=w, extra_sources=extra, n_boot=n)
    out = run(tmp_path, sel, fetch, cfg_p)
    meta = json.loads((out / "run_meta.json").read_text())
    expect = 14 / 27
    sd = (expect * (1 - expect) / n) ** 0.5                      # 0.0079
    assert meta["bootstrap_n"] == n
    assert meta["bootstrap_invalid_fraction"] == pytest.approx(expect, abs=5 * sd)
    shown = f"{meta['bootstrap_invalid_fraction']:.1%}"
    assert f"invalid replicates {shown})" in (out / "verdict.txt").read_text()
    assert f"bootstrap: {n} replicates, invalid (a stratum empty) {shown}" in capsys.readouterr().out
    lo, hi = meta["bootstrap_90"]                     # from the valid replicates only
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi
