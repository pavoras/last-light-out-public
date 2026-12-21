import copy
import json
import os

import numpy as np
import pytest

from lastlightout import s1draw as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "experiments", "S1", "config.json")


def _cfg():
    with open(CFG_PATH) as fh:
        return json.load(fh)


def _params(**kw):
    p = D.Params.from_config(_cfg())
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def synthetic_index(n_sectors=300, files_per_sector=4, seed=1):
    """Sectors spread over the sky; consecutive files share their boundary cell."""
    rng = np.random.default_rng(seed)
    files = []
    starts = np.sort(rng.choice(786_432 - 5_000, n_sectors, replace=False))
    for s, c0 in enumerate(starts):
        lo = int(c0)
        for k in range(files_per_sector):
            span = int(rng.integers(20, 400))
            hi = lo + span - 1
            files.append({
                "path": f"data/region={s // 10:03d}/sector_{s % 10:03d}/E_{s:03d}_{k + 1:03d}.parquet",
                "region": f"{s // 10:03d}", "sector": s % 10, "file_num": k + 1,
                "bytes": int(rng.integers(50_000_000, 230_000_000)),
                "num_rows": int(rng.integers(100_000, 3_800_000)),
                "cell_min": lo, "cell_max": hi, "n_cells": span,
                "n_heldout_cells": int(rng.integers(0, span // 3)),
            })
            lo = hi if k % 2 == 0 else hi + 1          # alternate shared / clean boundaries
    return files


def test_ecliptic_known_values():
    lam, beta = D.icrs_to_ecliptic([0.0, 90.0, 270.0], [0.0, 0.0, 90 - D.OBLIQUITY_J2000_DEG])
    assert beta[0] == pytest.approx(0.0, abs=1e-9)
    assert beta[1] == pytest.approx(-D.OBLIQUITY_J2000_DEG, abs=1e-9)
    assert beta[2] == pytest.approx(90.0, abs=1e-6)          # north ecliptic pole


def test_ecliptic_against_astropy():
    coords = pytest.importorskip("astropy.coordinates")
    import astropy.units as u
    rng = np.random.default_rng(3)
    ra, dec = rng.uniform(0, 360, 200), np.degrees(np.arcsin(rng.uniform(-1, 1, 200)))
    ref = coords.SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").transform_to(
        coords.BarycentricMeanEcliptic(equinox="J2000"))
    _, beta = D.icrs_to_ecliptic(ra, dec)
    assert np.max(np.abs(beta - ref.lat.deg)) < 0.01


def test_determinism_and_order_independence():
    files = synthetic_index()
    p = _params()
    a, ta, _ = D.draw(files, p)
    b, tb, _ = D.draw(list(reversed(copy.deepcopy(files))), p)
    assert D.files_txt(a) == D.files_txt(b)
    assert ta == tb
    c, _, _ = D.draw(files, _params(salt="other-salt"))
    assert D.files_txt(a) != D.files_txt(c)


def test_min_per_stratum_and_target():
    files = synthetic_index()
    p = _params()
    drawn, table, info = D.draw(files, p)
    assert len(table) == 15
    for t in table:
        assert t["files_drawn"] == min(p.min_files_per_stratum, t["files_eligible"]) or \
            t["files_drawn"] > p.min_files_per_stratum
        if t["files_eligible"] >= p.min_files_per_stratum:
            assert t["files_drawn"] >= p.min_files_per_stratum
    # with a large fraction the row targets bind: each stratum reaches its target
    _, table2, _ = D.draw(files, _params(row_fraction=0.3))
    max_rows = max(f["num_rows"] for f in files)
    for t in table2:
        if t["files_drawn"] < t["files_eligible"] and t["files_drawn"] > p.min_files_per_stratum:
            assert abs(t["rows_drawn"] - t["row_target"]) <= max_rows / 2
        elif t["files_drawn"] == p.min_files_per_stratum:
            assert t["rows_drawn"] >= t["row_target"] - max_rows / 2
    assert sum(t["files_drawn"] > p.min_files_per_stratum for t in table2) >= 10
    assert len({f["path"] for f in drawn}) == len(drawn)


def test_fully_held_out_files_excluded():
    files = synthetic_index()
    for f in files[::3]:
        f["n_heldout_cells"] = f["n_cells"]
    excluded = {f["path"] for f in files[::3]}
    drawn, _, info = D.draw(files, _params(row_fraction=0.5))
    assert info["excluded_fully_held_out"] == len(excluded)
    assert not excluded & {f["path"] for f in drawn}


def test_cut_edge_detection():
    base = {"region": "001", "sector": 2, "bytes": 1, "num_rows": 10, "n_heldout_cells": 0}
    fs = [
        dict(base, path="a1", file_num=1, cell_min=100, cell_max=110),
        dict(base, path="a2", file_num=2, cell_min=110, cell_max=120),   # shares 110 with a1
        dict(base, path="a3", file_num=3, cell_min=121, cell_max=130),   # clean boundary
        dict(base, path="a4", file_num=4, cell_min=130, cell_max=130),   # single cell inside 130
        dict(base, path="a5", file_num=5, cell_min=130, cell_max=140),
        dict(base, path="b1", sector=3, file_num=1, cell_min=140, cell_max=150),  # other sector
    ]
    for f in fs:
        f["n_cells"] = f["cell_max"] - f["cell_min"] + 1
    cuts = D.cut_edges(fs)
    assert cuts["a1"] == (False, True)
    assert cuts["a2"] == (True, False)
    assert cuts["a3"] == (False, True)
    assert cuts["a4"] == (True, True)
    assert cuts["a5"] == (True, False)
    assert cuts["b1"] == (False, False)                   # never across sectors
    drawn = D.mark_cuts([dict(f) for f in fs], fs)
    cc = D.cut_cells(drawn)
    assert ("a4", "first", 130) in cc and ("a4", "last", 130) not in cc   # counted once
    assert len(cc) == 5


def test_cell_counts_partition():
    f = {"cell_min": 1000, "cell_max": 1099, "cut_first": True, "cut_last": False}
    n = D.cell_counts(f, "s", held=lambda c: c % 5 == 0)
    assert n["cells_heldout"] == 20
    assert n["cells_cut_heldout"] == 1 and n["cells_cut_open"] == 0      # 1000 is held out
    assert n["cells_dev"] + n["cells_val"] == 80


def test_devval_split_reproducible():
    salt = _cfg()["devval"]["salt"]
    cells = range(0, 786_432, 7)
    a = [D.devval_of_cell(salt, c) for c in cells]
    b = [D.devval_of_cell(salt, c) for c in cells]
    assert a == b
    share = a.count("dev") / len(a)
    assert abs(share - 2 / 3) < 0.01
    assert a != [D.devval_of_cell("other", c) for c in cells]


def test_script_outputs_byte_identical(tmp_path):
    import s1_draw
    from lastlightout.holdout import cell_is_held_out
    files = synthetic_index(n_sectors=120)
    for f in files:
        f["n_heldout_cells"] = sum(cell_is_held_out(c) for c in range(f["cell_min"], f["cell_max"] + 1))
    cfg = _cfg()
    out1, out2 = tmp_path / "r1", tmp_path / "r2"
    s1_draw.run(cfg, files, str(out1), "x")
    s1_draw.run(cfg, list(reversed(files)), str(out2), "x")
    for name in ("files.txt", "draw.csv", "strata.csv", "cut_cells.csv", "summary.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    txt = (out1 / "files.txt").read_text().splitlines()
    assert txt == sorted(txt)
