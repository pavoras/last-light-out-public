"""f1_fetch: flux, magnitude and error values never reach disk; resumable; hold-out guard."""
import io
import json
import os

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="pandas not installed")
pytest.importorskip("pyarrow", reason="pyarrow not installed")
pytest.importorskip("astropy", reason="astropy not installed")

from astropy.io.votable import from_table, writeto      # noqa: E402
from astropy.table import MaskedColumn, Table           # noqa: E402

from lastlightout import archive
from lastlightout.epoch import assert_no_photometry, reduce_table, reduce_votable
from lastlightout.f1fetch import run_fetch

SHIFT = 2**43
OK_CELLS = [0, 1, 2, 3, 4, 5, 6, 8, 9]          # not held out (see test_holdout)
SENTINEL = 987654.25                            # flux-like values all start here


def make_ids(n):
    return np.array([OK_CELLS[i % len(OK_CELLS)] * SHIFT + 1000 + i for i in range(n)], dtype=np.int64)


def fake_votable(ids, n_transits=4, drop_last=True):
    ids = list(ids)[:-1] if drop_last and len(ids) > 1 else list(ids)
    rows = len(ids) * n_transits
    sid = np.repeat(np.array(ids, dtype=np.int64), n_transits)
    tid = np.arange(rows, dtype=np.int64) + 10**15
    t = Table()
    t["solution_id"] = np.full(rows, 42, dtype=np.int64)
    t["source_id"] = sid
    t["transit_id"] = tid
    t["g_n_obs"] = np.full(rows, 9, dtype=np.int16)  # astropy cannot write numpy 2 int32 to VOTable on Windows
    t["g_obs_time"] = 1700.0 + np.arange(rows, dtype=float)
    t["g_obs_time"].unit = "d"
    flux = SENTINEL + np.arange(rows) * 0.5
    mask = np.zeros(rows, bool)
    mask[::3] = True
    t["g_flux"] = MaskedColumn(flux, mask=mask)
    t["g_flux_error"] = flux + 0.125
    t["g_flux_over_error"] = flux + 0.25
    t["g_mag"] = flux + 0.375
    t["bp_flux"] = flux + 1.0
    t["rp_mag"] = flux + 2.0
    t["transit_acq_flags"] = np.arange(rows, dtype=np.int16) % 7
    t["transit_proc_flags"] = np.arange(rows, dtype=np.int64) % 5
    t["phot_ccd_proc_flags"] = np.arange(rows, dtype=np.int64) % 3
    vot = from_table(t)
    vot.get_first_table().format = "binary2"
    buf = io.BytesIO()
    writeto(vot, buf)
    return buf.getvalue()


class FakeFetch:
    def __init__(self):
        self.calls = 0

    def __call__(self, ids):
        assert len(ids) <= 50
        self.calls += 1
        return archive.Response(url=archive.datalink_epoch_url(ids), status=200,
                                content=fake_votable(ids), headers={"Last-Modified": "Sun, 20 Dec 2026"})


def write_list(tmp_path, ids):
    p = tmp_path / "sources.parquet"
    pd.DataFrame({"source_id": ids, "G": 16.0}).to_parquet(p, index=False)
    return str(p)


def all_files(root):
    return [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]


def test_reduce_votable_keeps_only_times_flags_validity():
    ids = make_ids(3)
    df, meta = reduce_votable(fake_votable(ids, drop_last=False))
    assert list(df.columns) == ["source_id", "transit_id", "g_obs_time", "transit_acq_flags",
                                "transit_proc_flags", "phot_ccd_proc_flags", "g_valid"]
    assert len(df) == 12
    assert df["g_valid"].tolist() == [i % 3 != 0 for i in range(12)]
    assert meta["layout"] == "scalar"
    assert meta["tables"][0]["time_fields"]["g_obs_time"]["unit"] == "d"


def test_flux_never_reaches_disk(tmp_path):
    ids = make_ids(120)                       # 3 batches: 50, 50, 20
    out = tmp_path / "fetch"
    fake = FakeFetch()
    stats = run_fetch(write_list(tmp_path, ids), str(out), fetch_fn=fake, log=lambda *a: None)
    assert fake.calls == 3 and stats["done_total"] == 3
    assert stats["sources_without_rows"] == 3           # fake drops one id per batch
    files = all_files(out)
    rel = sorted(os.path.relpath(f, out).replace("\\", "/") for f in files)
    assert rel == sorted(["MANIFEST.tsv", "plan.json", "votable_meta.json"]
                         + [f"batches/batch_{k:05d}.{e}" for k in range(3) for e in ("parquet", "json")])
    for f in files:
        if f.endswith(".parquet"):
            df = pd.read_parquet(f)
            assert_no_photometry(df)
            for c in df.columns:
                if df[c].dtype.kind == "f":
                    assert not (df[c].to_numpy() >= SENTINEL - 1).any()
        else:
            text = open(f, encoding="utf-8").read()
            assert "987654" not in text
    man = (out / "MANIFEST.tsv").read_text().splitlines()
    assert man[0].split("\t") == ["url", "bytes", "last_modified", "sha256", "utc"]
    assert len(man) == 4 and all(len(l.split("\t")) == 5 for l in man)


def test_resumable(tmp_path):
    ids = make_ids(120)
    lst = write_list(tmp_path, ids)
    out = str(tmp_path / "fetch")
    f1 = FakeFetch()
    run_fetch(lst, out, fetch_fn=f1, max_batches=1, log=lambda *a: None)
    assert f1.calls == 1
    f2 = FakeFetch()
    s = run_fetch(lst, out, fetch_fn=f2, log=lambda *a: None)
    assert f2.calls == 2 and s["done_before"] == 1 and s["done_total"] == 3
    f3 = FakeFetch()
    run_fetch(lst, out, fetch_fn=f3, log=lambda *a: None)
    assert f3.calls == 0
    with pytest.raises(RuntimeError):                    # different list, same dir
        run_fetch(write_list(tmp_path, ids[:60]), out, fetch_fn=f3, log=lambda *a: None)


def test_refuses_held_out(tmp_path):
    ids = np.append(make_ids(5), 7 * SHIFT + 1)
    with pytest.raises(RuntimeError):
        run_fetch(write_list(tmp_path, ids), str(tmp_path / "f"), fetch_fn=FakeFetch(), log=lambda *a: None)


def test_empty_response(tmp_path):
    ids = make_ids(3)
    fetch = lambda b: archive.Response("u", 200, b"", {})
    lst = write_list(tmp_path, ids)
    with pytest.raises(RuntimeError):                      # default: all-empty batch is a fault
        run_fetch(lst, str(tmp_path / "f"), fetch_fn=fetch, log=lambda *a: None)
    assert not (tmp_path / "f" / "batches" / "batch_00000.parquet").exists()
    s = run_fetch(lst, str(tmp_path / "f"), fetch_fn=fetch, log=lambda *a: None, allow_empty_batch=True)
    assert s["sources_without_rows"] == 3
    assert len(pd.read_parquet(tmp_path / "f" / "batches" / "batch_00000.parquet")) == 0


def test_array_per_source_layout():
    t = Table()
    t["source_id"] = np.array([11, 12], dtype=np.int64)
    t["transit_id"] = np.empty(2, dtype=object)
    t["g_obs_time"] = np.empty(2, dtype=object)
    t["g_flux"] = np.empty(2, dtype=object)
    t["g_mag"] = np.empty(2, dtype=object)
    t["transit_acq_flags"] = np.empty(2, dtype=object)
    t["transit_id"][0], t["transit_id"][1] = np.array([1, 2, 3]), np.array([4])
    t["g_obs_time"][0], t["g_obs_time"][1] = np.array([1.0, 2.0, 3.0]), np.array([4.0])
    t["g_flux"][0], t["g_flux"][1] = np.array([SENTINEL, np.nan, SENTINEL]), np.array([SENTINEL])
    t["g_mag"][0], t["g_mag"][1] = np.array([SENTINEL] * 3), np.array([SENTINEL])
    t["transit_acq_flags"][0], t["transit_acq_flags"][1] = np.array([0, 1, 0]), np.array([2])
    df, layout = reduce_table(t)
    assert layout == "array_per_source"
    assert df["source_id"].tolist() == [11, 11, 11, 12]
    assert df["g_valid"].tolist() == [True, False, True, True]
    assert "g_flux" not in df and "g_mag" not in df


def test_array_in_transit_layout():
    t = Table()
    t["source_id"] = np.array([11, 11], dtype=np.int64)
    t["transit_id"] = np.array([1, 2], dtype=np.int64)
    t["g_obs_time"] = np.array([[1.0, 1.0002], [5.0, 5.0002]])
    t["g_flux"] = np.array([[np.nan, np.nan], [SENTINEL, np.nan]])
    df, layout = reduce_table(t)
    assert layout == "array_in_transit"
    assert df["g_valid"].tolist() == [False, True]
    assert df["g_obs_time"].tolist() == pytest.approx([1.0001, 5.0001])
