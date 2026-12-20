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


def fake_votable(ids, n_transits=4, drop_last=True, g_flux=True):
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
    if g_flux:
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
    """Drops the last id of every multi-id call (a partial DataLink answer); ids in
    ``never`` never return rows; calls listed in ``fail_on`` (1-based) raise; calls in
    ``no_flux_on`` answer without a g_flux column."""

    def __init__(self, never=(), fail_on=(), no_flux_on=()):
        self.calls, self.sizes = 0, []
        self.never, self.fail_on = {int(x) for x in never}, set(fail_on)
        self.no_flux_on = set(no_flux_on)

    def __call__(self, ids):
        assert len(ids) <= 50
        self.calls += 1
        self.sizes.append(len(ids))
        if self.calls in self.fail_on:
            raise archive.ArchiveError("HTTP 503: busy")
        keep = [i for i in ids if int(i) not in self.never]
        content = fake_votable(keep, drop_last=len(ids) > 1,
                               g_flux=self.calls not in self.no_flux_on) if keep else b""
        return archive.Response(url=archive.datalink_epoch_url(ids), status=200,
                                content=content, headers={"Last-Modified": "Sun, 20 Dec 2026"})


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
    # fake drops one id per batch call; each is requested once more singly and recovered
    assert fake.calls == 6 and fake.sizes == [50, 1, 50, 1, 20, 1] and stats["done_total"] == 3
    assert stats["sources_without_rows"] == 0 and stats["recovered_on_retry"] == 3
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
    assert len(man) == 7 and all(len(l.split("\t")) == 5 for l in man)    # 3 batches + 3 retries
    for k in range(3):
        rec = json.loads((out / "batches" / f"batch_{k:05d}.json").read_text())
        assert rec["no_epoch_rows"] == [] and len(rec["retried"]) == 1
        assert rec["recovered_on_retry"] == rec["retried"] and rec["retry_calls"] == 1
        df = pd.read_parquet(out / "batches" / f"batch_{k:05d}.parquet")
        assert df.source_id.nunique() == rec["n_ids"] == rec["sources_with_rows"]


def test_per_id_retry_records_ids_without_rows(tmp_path):
    ids = np.sort(make_ids(60))                          # sorted, as batched: 50 and 10
    never = [int(ids[3]), int(ids[7]), int(ids[55])]
    out = tmp_path / "fetch"
    fake = FakeFetch(never=never)
    s = run_fetch(write_list(tmp_path, ids), str(out), fetch_fn=fake, log=lambda *a: None,
                  retry_batch_size=2)
    # batch 0: ids 3, 7 never answer, 49 is dropped by the partial answer -> 3 ids retried
    # in calls of 2 ([3, 7]: still nothing) and 1 ([49]: recovered).
    # batch 1: 55 never answers, 59 dropped -> one retry call of 2, 59 recovered
    rec0 = json.loads((out / "batches" / "batch_00000.json").read_text())
    assert rec0["retried"] == sorted([never[0], never[1], int(ids[49])])
    assert rec0["retry_batch_size"] == 2 and rec0["retry_calls"] == 2
    assert fake.sizes[:3] == [50, 2, 1]
    assert rec0["recovered_on_retry"] == [int(ids[49])]
    assert rec0["no_epoch_rows"] == sorted(never[:2])
    rec1 = json.loads((out / "batches" / "batch_00001.json").read_text())
    assert rec1["no_epoch_rows"] == [never[2]]
    assert s["sources_without_rows"] == 3 and s["retried"] == 5 and s["recovered_on_retry"] == 2
    # the record agrees with the Parquet: exactly the recorded ids have no rows
    df = pd.concat([pd.read_parquet(out / "batches" / f"batch_{k:05d}.parquet") for k in range(2)])
    assert sorted(set(ids.tolist()) - set(df.source_id.tolist())) == sorted(never)


def test_failed_retry_leaves_batch_undone(tmp_path):
    ids = make_ids(5)
    out = tmp_path / "fetch"
    with pytest.raises(archive.ArchiveError):
        run_fetch(write_list(tmp_path, ids), str(out), fetch_fn=FakeFetch(fail_on={2}),
                  log=lambda *a: None)
    assert not (out / "batches" / "batch_00000.parquet").exists()
    assert not (out / "MANIFEST.tsv").exists()
    s = run_fetch(write_list(tmp_path, ids), str(out), fetch_fn=FakeFetch(), log=lambda *a: None)
    assert s["done_total"] == 1 and s["sources_without_rows"] == 0


def test_resumable(tmp_path):
    ids = make_ids(120)
    lst = write_list(tmp_path, ids)
    out = str(tmp_path / "fetch")
    f1 = FakeFetch()
    run_fetch(lst, out, fetch_fn=f1, max_batches=1, log=lambda *a: None)
    assert f1.calls == 2                                  # batch + one single-id retry
    f2 = FakeFetch()
    s = run_fetch(lst, out, fetch_fn=f2, log=lambda *a: None)
    assert f2.calls == 4 and s["done_before"] == 1 and s["done_total"] == 3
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
    assert s["sources_without_rows"] == 3 and s["retry_calls"] == 3       # each id retried singly
    assert len(pd.read_parquet(tmp_path / "f" / "batches" / "batch_00000.parquet")) == 0
    rec = json.loads((tmp_path / "f" / "batches" / "batch_00000.json").read_text())
    assert rec["no_epoch_rows"] == sorted(int(x) for x in ids)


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


def votable_bytes(t, fmt="binary2"):
    vot = from_table(t)
    vot.get_first_table().format = fmt
    buf = io.BytesIO()
    writeto(vot, buf)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["binary2", "tabledata"])
def test_reduce_votable_bytes_array_in_transit(fmt):
    # one row per transit, fixed-size arrays per band (arraysize="2" in the VOTable)
    t = Table()
    t["source_id"] = np.array([11, 11, 12], dtype=np.int64)
    t["transit_id"] = np.array([1, 2, 3], dtype=np.int64)
    t["g_obs_time"] = np.array([[1.0, 1.0002], [5.0, 5.0002], [9.0, np.nan]])
    t["g_flux"] = np.array([[np.nan, np.nan], [SENTINEL, np.nan], [SENTINEL, SENTINEL]])
    t["g_mag"] = np.full((3, 2), SENTINEL)
    t["g_flux_error"] = np.full((3, 2), SENTINEL)
    t["transit_acq_flags"] = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int16)
    content = votable_bytes(t, fmt)
    assert b'arraysize="2"' in content
    df, meta = reduce_votable(content)
    assert meta["layout"] == "array_in_transit"
    assert list(df.columns) == ["source_id", "transit_id", "g_obs_time", "transit_acq_flags", "g_valid"]
    assert df["source_id"].tolist() == [11, 11, 12]
    assert df["g_valid"].tolist() == [False, True, True]
    assert df["g_obs_time"].tolist() == pytest.approx([1.0001, 5.0001, 9.0])
    assert df["transit_acq_flags"].tolist() == [[0, 1], [2, 3], [4, 5]]
    assert meta["tables"][0]["columns"] == list(t.colnames)


def test_reduce_votable_bytes_array_per_source():
    # one row per source, variable-length arrays (arraysize="*") of transits
    t = Table()
    t["source_id"] = np.array([11, 12], dtype=np.int64)
    cells = {  # astropy writes variable-length cells from masked arrays
        "transit_id": ([1, 2, 3], [4], np.int64),
        "g_obs_time": ([1.0, 2.0, 3.0], [4.0], float),
        "g_flux": ([SENTINEL, np.nan, SENTINEL], [SENTINEL], float),
        "g_mag": ([SENTINEL] * 3, [SENTINEL], float),
        "transit_acq_flags": ([0, 1, 0], [2], np.int16),
    }
    for name, (a, b, dt) in cells.items():
        col = np.empty(2, dtype=object)
        col[0] = np.ma.array(a, dtype=dt, mask=np.zeros(len(a), bool))
        col[1] = np.ma.array(b, dtype=dt, mask=np.zeros(len(b), bool))
        t[name] = col
    content = votable_bytes(t)
    assert b'arraysize="*"' in content
    df, meta = reduce_votable(content)
    assert meta["layout"] == "array_per_source"
    assert df["source_id"].tolist() == [11, 11, 11, 12]
    assert df["transit_id"].tolist() == [1, 2, 3, 4]
    assert df["g_obs_time"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert df["g_valid"].tolist() == [True, False, True, True]
    assert df["transit_acq_flags"].tolist() == [0, 1, 0, 2]
    assert "g_flux" not in df and "g_mag" not in df


def test_votable_without_g_flux_has_no_g_valid():
    t = Table()
    t["source_id"] = np.array([11, 12], dtype=np.int64)
    t["transit_id"] = np.array([1, 2], dtype=np.int64)
    t["g_obs_time"] = np.array([1.0, 2.0])
    df, meta = reduce_votable(votable_bytes(t))
    assert "g_valid" not in df.columns and meta["layout"] == "scalar"


def test_column_names_recorded(tmp_path):
    ids = make_ids(60)
    out = tmp_path / "fetch"
    run_fetch(write_list(tmp_path, ids), str(out), fetch_fn=FakeFetch(), log=lambda *a: None)
    names = sorted(["solution_id", "source_id", "transit_id", "g_n_obs", "g_obs_time", "g_flux",
                    "g_flux_error", "g_flux_over_error", "g_mag", "bp_flux", "rp_mag",
                    "transit_acq_flags", "transit_proc_flags", "phot_ccd_proc_flags"])
    meta = json.loads((out / "votable_meta.json").read_text())
    assert meta["columns_received"] == names
    for k in range(2):
        b = json.loads((out / "batches" / f"batch_{k:05d}.json").read_text())
        assert b["columns_received"] == names and b["g_valid_present"] is True


# ------------------------------------------------- round 3: input validation
def test_duplicate_ids_in_source_list_refused(tmp_path):
    ids = make_ids(5)
    lst = write_list(tmp_path, np.append(ids, ids[2]))
    fake = FakeFetch()
    with pytest.raises(RuntimeError, match="duplicate source ids"):
        run_fetch(lst, str(tmp_path / "f"), fetch_fn=fake, log=lambda *a: None)
    assert fake.calls == 0 and not (tmp_path / "f" / "plan.json").exists()


def test_response_without_g_flux_is_an_error_even_if_retry_has_it(tmp_path):
    # call 1 (5 ids, last dropped) has no g_flux; the retry of the dropped id has it.
    # Concatenated, the rows of call 1 would get a missing g_valid: refused, batch undone.
    ids = make_ids(5)
    lst = write_list(tmp_path, ids)
    out = tmp_path / "f"
    with pytest.raises(RuntimeError, match=r"call 1\): response has 16 rows but no g_flux"):
        run_fetch(lst, str(out), fetch_fn=FakeFetch(no_flux_on={1}), log=lambda *a: None)
    assert not (out / "batches" / "batch_00000.parquet").exists()
    assert not (out / "batches" / "batch_00000.json").exists()
    # the retry without g_flux is refused just the same
    with pytest.raises(RuntimeError, match=r"retry call 1\): response has 4 rows but no g_flux"):
        run_fetch(lst, str(out), fetch_fn=FakeFetch(no_flux_on={2}), log=lambda *a: None)
    assert not (out / "batches" / "batch_00000.parquet").exists()


def test_mixed_g_flux_refused_without_require(tmp_path):
    # require_g_valid off: a batch without any g_flux is kept (no g_valid column), but
    # responses that disagree within a batch are still an error
    ids = make_ids(5)
    lst = write_list(tmp_path, ids)
    with pytest.raises(RuntimeError, match="some responses carry g_flux and some do not"):
        run_fetch(lst, str(tmp_path / "a"), fetch_fn=FakeFetch(no_flux_on={1}),
                  require_g_valid=False, log=lambda *a: None)
    assert not (tmp_path / "a" / "batches" / "batch_00000.parquet").exists()
    run_fetch(lst, str(tmp_path / "b"), fetch_fn=FakeFetch(no_flux_on={1, 2}),
              require_g_valid=False, log=lambda *a: None)
    df = pd.read_parquet(tmp_path / "b" / "batches" / "batch_00000.parquet")
    assert "g_valid" not in df.columns and len(df) == 20
    rec = json.loads((tmp_path / "b" / "batches" / "batch_00000.json").read_text())
    assert rec["g_valid_present"] is False


def test_batch_g_valid_never_missing(tmp_path):
    ids = make_ids(5)
    out = tmp_path / "f"
    run_fetch(write_list(tmp_path, ids), str(out), fetch_fn=FakeFetch(), log=lambda *a: None)
    df = pd.read_parquet(out / "batches" / "batch_00000.parquet")
    assert len(df) == 20 and df["g_valid"].notna().all()


def test_duplicate_transit_rows_refused(tmp_path, monkeypatch):
    import lastlightout.f1fetch as ff
    ids = make_ids(3)
    real = ff.reduce_votable

    def doubled(content):                       # every row of the answer twice
        df, meta = real(content)
        return pd.concat([df, df], ignore_index=True), meta

    monkeypatch.setattr(ff, "reduce_votable", doubled)
    fetch = lambda b: archive.Response(archive.datalink_epoch_url(b), 200,
                                       fake_votable(b, drop_last=False), {})
    with pytest.raises(RuntimeError, match=r"12 duplicate \(source_id, transit_id\) rows"):
        run_fetch(write_list(tmp_path, ids), str(tmp_path / "f"), fetch_fn=fetch, log=lambda *a: None)
    assert not (tmp_path / "f" / "batches" / "batch_00000.parquet").exists()
