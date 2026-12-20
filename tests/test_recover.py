"""f1_recover end to end on a synthetic regular schedule with a known answer."""
import json
import os

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="pandas not installed")
pytest.importorskip("pyarrow", reason="pyarrow not installed")

from lastlightout import f1      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIFT = 2**43
OK_CELLS = [0, 1, 2, 3, 4, 5]


def test_recover_regular_schedule(tmp_path, capsys):
    with open(os.path.join(ROOT, "experiments", "T001", "config.json")) as f:
        cfg = json.load(f)
    rc = cfg["recover"]
    rc["n_starts"], rc["n_boot"] = 3000, 20
    cfg_p = tmp_path / "config.json"
    cfg_p.write_text(json.dumps(cfg))

    s, e = f1.iso_to_jd(rc["mission_start"]), f1.iso_to_jd(rc["mission_end"])
    N = 40
    P = (e - s) / N
    t_gaia = s + (np.arange(N) + 0.5) * P - f1.GAIA_TIME_OFFSET_JD
    ids = [c * SHIFT + 7 for c in OK_CELLS]
    src = pd.DataFrame({"source_id": np.array(ids, dtype=np.int64), "pos_id": [0, 0, 1, 1, 2, 2],
                        "beta_band": [0, 0, 1, 1, 2, 2], "lon_bin": 0, "hemisphere": "N",
                        "mag_bin": [0, 1, 2, 0, 1, 2], "G": [14.0, 16.0, 18.0, 14.0, 16.0, 18.0],
                        "n_cone": 500, "density_deg2": 1800.0, "capped": False})
    sel = tmp_path / "sel"
    sel.mkdir()
    src.to_parquet(sel / "sources.parquet", index=False)
    fetch = tmp_path / "fetch" / "batches"
    fetch.mkdir(parents=True)
    ep = pd.DataFrame({"source_id": np.repeat(np.array(ids, dtype=np.int64), N),
                       "transit_id": np.arange(N * len(ids)), "g_obs_time": np.tile(t_gaia, len(ids)),
                       "transit_acq_flags": 0, "g_valid": True})
    ep.loc[ep.index % 10 == 9, "g_valid"] = False       # drop every 10th transit: must be ignored
    valid = ep[ep.g_valid]                               # the schedule the script should use
    ep.to_parquet(fetch / "batch_00000.parquet", index=False)

    import f1_recover
    out = tmp_path / "out"
    f1_recover.main([str(sel), str(tmp_path / "fetch"), str(out), "--config", str(cfg_p)])
    text = capsys.readouterr().out
    assert "PROVISIONAL (equal weights) F1 VERDICT: pass" in text
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["time_system"] == "gaia_jd_minus_2455197.5"
    assert meta["rows_used"] == len(valid)

    # reference: the valid transits of source 0 with a dense deterministic start grid
    D = 300.0
    t_ref = np.sort(valid[valid.source_id == ids[0]].g_obs_time.to_numpy() + f1.GAIA_TIME_OFFSET_JD)
    starts = np.linspace(s - D, e, 200_001)
    n_in, b, a = f1.simulate(t_ref, f1.group_visits(t_ref), starts, D, "box")
    expect = ((n_in >= 2) & (b | a)).mean()
    wt = pd.read_csv(out / "weighted_target.csv")
    v = wt[(wt.duration == 300) & (wt["shape"] == "box") & (wt.k == 2) & (wt.stat == "frac_out")]
    assert v["value"].iloc[0] == pytest.approx(expect, abs=0.02)
    assert (out / "verdict.txt").read_text().startswith("PROVISIONAL")
    for name in ["overall", "mag_bin", "band_x_mag", "lon_bin", "hemisphere", "density_x_mag"]:
        assert (out / f"strata_{name}.csv").exists()
