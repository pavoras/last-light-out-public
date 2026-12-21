"""Pool entry point fetch_reduce: argument validation, download checks, hold-out drop,
lossless output, ingest contract, failure cleanup and the S1 job builder. No network."""
import hashlib
import importlib.util
import io
import json
import os
import threading
import time
import urllib.error

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow", reason="pyarrow not installed")
import pyarrow.parquet as pq  # noqa: E402

from lastlightout import f3  # noqa: E402
from lastlightout.holdout import cell_is_held_out, is_held_out  # noqa: E402
from lastlightout.pool import fetchreduce as fr  # noqa: E402
from lastlightout.pool.protocol import (PoolError, expected_outputs, validate_args,  # noqa: E402
                                        validate_job, validate_manifest, validate_progress)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIFT = 2**43
OPEN_CELLS = [c for c in range(1, 200) if not cell_is_held_out(c)][:6]
HELD_CELLS = [c for c in range(1, 200) if cell_is_held_out(c)][:3]
SENTINEL = 7.77e9
REL = ["data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
       "data/region=A03000/sector_017/EpochPhotometry_A03000_017_002.parquet"]
LISTING_SHA = "ab" * 32
VOTABLE = ('<?xml version="1.0" encoding="UTF-8"?><VOTABLE version="1.5" '
           'xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE type="results">'
           '<PARAM name="RELEASE" datatype="char" arraysize="*" value="Gaia DR4"/>'
           '<TABLE name="epoch_photometry"><DESCRIPTION>x</DESCRIPTION>'
           '<FIELD name="source_id" datatype="long" ucd="meta.id;meta.main"/></TABLE>'
           '</RESOURCE></VOTABLE>')
COPIED = {b"IVOA.VOTable-Parquet.version", b"writer.model.name", b"IVOA.VOTable-Parquet.content"}


def copied_schema(schema):
    return schema.with_metadata({k: v for k, v in schema.metadata.items() if k in COPIED})


def synth_table(seed=0, n_open=8, n_held=4, n_tr=6):
    """Rows of open and held-out sources, sorted by source_id as in the archive, with
    nullable floats (NaN and null), a required column, list columns and file metadata."""
    rng = np.random.default_rng(seed)
    sids = sorted([OPEN_CELLS[i % len(OPEN_CELLS)] * SHIFT + 1000 + i for i in range(n_open)]
                  + [HELD_CELLS[i % len(HELD_CELLS)] * SHIFT + 5000 + i for i in range(n_held)])
    sid = np.repeat(np.array(sids, dtype=np.int64), n_tr)
    held = is_held_out(sid)
    n = sid.size
    flux = rng.normal(1000, 30, n).astype(np.float32)
    flux[rng.random(n) < 0.1] = np.nan
    flux[held] = SENTINEL
    t = 1700.0 + rng.uniform(0, 2000, n)
    t[held] = SENTINEL
    schema = pa.schema([
        pa.field("solution_id", pa.int64(), nullable=False),
        pa.field("source_id", pa.int64()),
        pa.field("g_obs_time", pa.float64()),
        pa.field("g_flux", pa.float32()),
        pa.field("transit_acq_flags", pa.int32()),
        pa.field("phot_ccd_proc_flags", pa.list_(pa.field("element", pa.int32(), nullable=False))),
        pa.field("xp_values", pa.list_(pa.field("element", pa.float64()))),
    ], metadata={"IVOA.VOTable-Parquet.version": "1.0", "writer.model.name": "avro",
                 "IVOA.VOTable-Parquet.content": VOTABLE, "row.statistics": "min=1 max=2"})
    cols = [
        pa.array(np.full(n, 42, np.int64)),
        pa.array(sid),
        pa.array(t),
        pa.array(flux, mask=rng.random(n) < 0.05),
        pa.array(rng.integers(0, 3, n).astype(np.int32)),
        pa.array([None if k % 7 == 0 else [int(k % 5), 0] for k in range(n)],
                 type=schema.field("phot_ccd_proc_flags").type),
        pa.array([[float(v), float("nan"), -0.0] if k % 3 else None for k, v in enumerate(t)],
                 type=schema.field("xp_values").type),
    ]
    return pa.Table.from_arrays(cols, schema=schema), held


def parquet_bytes(table, row_group_size=20):
    """Like the archive (parquet-mr): no stored Arrow schema, file metadata as footer kv."""
    sink = pa.BufferOutputStream()
    with pq.ParquetWriter(sink, table.schema, compression="zstd", store_schema=False) as w:
        w.write_table(table, row_group_size=row_group_size)
        w.add_key_value_metadata(table.schema.metadata)
    return sink.getvalue().to_pybytes()


def item(rel, body, md5=None):
    return {"relpath": rel, "bytes": len(body), "md5": md5 or hashlib.md5(body).hexdigest()}


class Resp(io.BytesIO):
    def __init__(self, body, status=200, length=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length),
                        "Last-Modified": "Mon, 30 Nov 2026 16:30:01 GMT"}


def make_opener(routes, calls):
    """routes: url -> list of bodies or exceptions, served in order (the last one repeats)."""
    def opener(req, timeout=None):
        calls.append(req.full_url)
        assert req.get_header("User-agent") == "research-probe/0.1"
        seq = routes[req.full_url]
        x = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(x, BaseException):
            raise x
        return Resp(x)
    return opener


def run(tmp_path, bodies, routes=None, sleeps=None, md5s=None):
    out = tmp_path / "out"
    out.mkdir()
    files = [item(REL[k], b, (md5s or {}).get(k)) for k, b in enumerate(bodies)]
    calls = []
    routes = routes or {fr.BASE_URL + REL[k]: [b] for k, b in enumerate(bodies)}
    fr.fetch_reduce(str(out), files=files, md5_listing_sha256=LISTING_SHA,
                    opener=make_opener(routes, calls),
                    sleep=(sleeps.append if sleeps is not None else lambda s: None))
    return out, files, calls


# ------------------------------------------------------------------ arguments
def good_args():
    return {"files": [{"relpath": REL[0], "bytes": 1000, "md5": "0" * 32}],
            "md5_listing_sha256": LISTING_SHA}


@pytest.mark.parametrize("relpath", [
    "https://evil.test/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
    "//evil.test/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
    "../data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
    "data/region=000/../../../x/EpochPhotometry_000_001_001.parquet",
    "data/region=000/sector_001/../EpochPhotometry_000_001_001.parquet",
    "/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
    "C:/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
    "data\\region=000\\sector_001\\EpochPhotometry_000_001_001.parquet",
    "./data/region=000/sector_001/EpochPhotometry_000_001_001.parquet",
    "data/region=000/sector_001/EpochPhotometry_000_001_001.parquet\n",
    "data/region=000/sector_001/EpochPhotometry_000_001_001.parquet?x=1",
    "data/region=000/sector_001/EpochPhotometry_001_001_001.parquet",       # region differs
    "data/region=000/sector_002/EpochPhotometry_000_001_001.parquet",       # sector differs
    "data/region=00a/sector_001/EpochPhotometry_00a_001_001.parquet",       # lower case
    "data/region=000/sector_001/EpochPhotometry_000_001_001.parquet.exe",
    "data/region=٠٠٠/sector_001/EpochPhotometry_٠٠٠_001_001.parquet",       # non-ASCII digits
    "", 5,
])
def test_args_reject_paths_and_urls(relpath):
    args = good_args()
    args["files"][0]["relpath"] = relpath
    with pytest.raises(PoolError):
        validate_args("fetch_reduce", args)


@pytest.mark.parametrize("mutate", [
    lambda a: a["files"][0].update(url="https://evil.test/x"),           # extra key
    lambda a: a.update(base_url="https://evil.test/"),
    lambda a: a["files"][0].update(md5="Z" * 32),
    lambda a: a["files"][0].update(md5="A" * 32),                        # upper case
    lambda a: a["files"][0].update(bytes=250_000_001),
    lambda a: a["files"][0].update(bytes=0),
    lambda a: a["files"][0].update(bytes=1.5),
    lambda a: a["files"][0].update(bytes=True),
    lambda a: a.update(files=[]),
    lambda a: a.update(files=a["files"] * 2),                            # duplicate file
    lambda a: a.update(files=[dict(a["files"][0], relpath=f"data/region=000/sector_001/"
                                    f"EpochPhotometry_000_001_{k:03d}.parquet") for k in range(65)]),
    lambda a: a.pop("md5_listing_sha256"),
    lambda a: a.update(md5_listing_sha256="x"),
])
def test_args_reject_bad_fields(mutate):
    args = good_args()
    validate_args("fetch_reduce", args)
    mutate(args)
    with pytest.raises(PoolError):
        validate_args("fetch_reduce", args)


def test_args_list_sha256_optional_and_checked():
    validate_args("fetch_reduce", dict(good_args(), list_sha256="cd" * 32))
    for bad in ("CD" * 32, "cd" * 31, 5):
        with pytest.raises(PoolError):
            validate_args("fetch_reduce", dict(good_args(), list_sha256=bad))


def test_expected_outputs_and_manifest():
    args = good_args()
    args["files"].append({"relpath": REL[1], "bytes": 5, "md5": "1" * 32})
    assert expected_outputs("fetch_reduce", args) == (
        "EpochPhotometry_000_001_001.parquet", "EpochPhotometry_A03000_017_002.parquet",
        "fetch_reduce.json")
    assert expected_outputs("selftest", {}) == ("summary.json",)
    job = {"job_id": "s1-0001", "entry": "fetch_reduce", "args": args, "commit": "a" * 40,
           "requires": {"ram_gb": 3, "disk_gb": 0.5, "threads": 1, "gpu": False,
                        "platform": "windows-x86", "env_lock": "b" * 64},
           "attempts_max": 3, "timeout_s": 2000, "expected_write_bytes": 10**9}
    validate_job(job, {"a" * 40})
    from lastlightout.pool.protocol import digest
    info = {"size": 1, "sha256": "c" * 64}
    manifest = {"attempt_id": "att1", "job_digest": digest(job),
                "files": dict.fromkeys(expected_outputs("fetch_reduce", args), info),
                "versions": {}, "cpu_flags": [], "writes": {"bytes": None, "amplification": None,
                                                           "host_daily_bytes": None}}
    validate_manifest(job, "att1", manifest)
    for broken in ({k: v for k, v in manifest["files"].items() if k != "fetch_reduce.json"},
                   dict(manifest["files"], **{"extra.parquet": info})):
        with pytest.raises(PoolError):
            validate_manifest(job, "att1", dict(manifest, files=broken))


# ------------------------------------------------------------------ the entry
def test_fetch_reduce_drops_held_out_and_is_lossless(tmp_path, capsys):
    tables = [synth_table(seed=s) for s in (1, 2)]
    bodies = [parquet_bytes(t) for t, _ in tables]
    out, files, calls = run(tmp_path, bodies)
    assert calls == [fr.BASE_URL + r for r in REL]                    # one request per file
    assert sorted(os.listdir(out)) == sorted(expected_outputs(
        "fetch_reduce", {"files": files, "md5_listing_sha256": LISTING_SHA}))
    record = json.loads((out / "fetch_reduce.json").read_text(encoding="utf-8"))
    for k, ((table, held), body) in enumerate(zip(tables, bodies)):
        path = out / REL[k].rsplit("/", 1)[1]
        got = pq.read_table(path)
        src_file = pq.ParquetFile(pa.BufferReader(body))
        assert b"row.statistics" in src_file.metadata.metadata
        expected = copied_schema(src_file.schema_arrow)
        assert got.schema.equals(expected, check_metadata=True)
        assert pq.ParquetFile(path).metadata.metadata.keys() == COPIED
        assert fr.tables_identical(got, table.filter(pa.array(~held)).replace_schema_metadata(expected.metadata))
        footer = pq.ParquetFile(path).metadata
        sid_col = footer.schema.names.index("source_id")
        for g in range(footer.num_row_groups):        # footer statistics come from open rows
            st = footer.row_group(g).column(sid_col).statistics
            assert st.has_min_max and not is_held_out(np.array([st.min, st.max], np.int64)).any()
        assert got.num_rows and not np.any(is_held_out(got.column("source_id").to_numpy()))
        assert not np.any(np.isin(got.column("g_obs_time").to_numpy(), [SENTINEL]))
        rec = record["files"][k]
        assert rec["relpath"] == REL[k] and rec["md5_ok"] and rec["bytes"] == len(body)
        assert (rec["rows"], rec["open_rows"], rec["held_out_rows_dropped"]) == (
            table.num_rows, int((~held).sum()), int(held.sum()))
        assert rec["output_held_out_rows"] == 0 and rec["open_source_id_nondecreasing"]
        assert (rec["footer_keys_copied"], rec["footer_keys_dropped"], rec["resumed"]) == (3, 1, False)
        assert rec["output_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert rec["output_bytes"] == path.stat().st_size
        held_ids = {str(int(x)) for x in np.unique(table.column("source_id").to_numpy()[held])}
        text = (out / "fetch_reduce.json").read_text(encoding="utf-8")
        assert not any(h in text for h in held_ids) and "7770000000" not in text
    assert record["base_url"] == fr.BASE_URL and record["md5_listing_sha256"] == LISTING_SHA
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines and all(validate_progress(x) is None for x in lines)
    assert {x["steps"] for x in lines} == {2} and lines[-1]["percent"] == 100


def test_output_meets_ingest_contract(tmp_path):
    from lastlightout.pool.ingest import ingest_data
    from lastlightout.pool.inputs import Inputs
    table, held = synth_table(seed=3)
    out, _, _ = run(tmp_path, [parquet_bytes(table)])
    shard = out / REL[0].rsplit("/", 1)[1]
    result = f3.read_drop_holdout(str(shard))
    assert result.n_held_out == 0 and result.n_rows == int((~held).sum())
    manifest = ingest_data(tmp_path / "storage", "v1", [shard], 10**9)
    assert [s["held_out_rows"] for s in manifest["shards"]] == [0]
    loaded = Inputs(tmp_path / "storage" / "data" / "v1", manifest).read(0, columns=["g_flux"])
    assert loaded.num_rows == int((~held).sum())


def test_all_rows_held_out_gives_empty_output(tmp_path):
    table, held = synth_table(seed=4, n_open=0, n_held=3)
    assert held.all()
    out, _, _ = run(tmp_path, [parquet_bytes(table)])
    got = pq.read_table(out / REL[0].rsplit("/", 1)[1])
    assert got.num_rows == 0 and got.schema.equals(copied_schema(table.schema), check_metadata=True)


def test_md5_mismatch_retried_then_fails_without_output(tmp_path):
    body = parquet_bytes(synth_table(seed=5)[0])
    sleeps = []
    with pytest.raises(fr.FetchReduceError, match=r"^file 1 of 1 stage download: ChecksumError$"):
        run(tmp_path, [body], sleeps=sleeps, md5s={0: "0" * 32})
    assert sleeps == [fr.BACKOFF_S * 2**k for k in range(fr.RETRIES)]
    assert os.listdir(tmp_path / "out") == []


def test_corrupt_then_good_download_recovers(tmp_path):
    body = parquet_bytes(synth_table(seed=6)[0])
    bad = body[:-10] + b"x" * 10
    routes = {fr.BASE_URL + REL[0]: [bad, ConnectionResetError("reset"), body]}
    out, _, calls = run(tmp_path, [body], routes=routes)
    record = json.loads((out / "fetch_reduce.json").read_text(encoding="utf-8"))
    assert record["files"][0]["attempts"] == 3 and len(calls) == 3


def test_http_404_not_retried(tmp_path):
    body = parquet_bytes(synth_table(seed=7)[0])
    url = fr.BASE_URL + REL[0]
    routes = {url: [urllib.error.HTTPError(url, 404, "nf", {}, io.BytesIO(b""))]}
    sleeps = []
    with pytest.raises(fr.FetchReduceError, match=r"^file 1 of 1 stage download: HTTPError 404$"):
        run(tmp_path, [body], routes=routes, sleeps=sleeps)
    assert sleeps == [] and os.listdir(tmp_path / "out") == []


def test_longer_body_than_listed_is_cut_off(tmp_path):
    body = parquet_bytes(synth_table(seed=8)[0])
    routes = {fr.BASE_URL + REL[0]: [body + b"\0" * (3 * fr.CHUNK_BYTES)]}
    with pytest.raises(fr.FetchReduceError, match="stage download"):
        run(tmp_path, [body], routes=routes)


def test_failure_after_write_started_leaves_no_file(tmp_path, monkeypatch):
    """A failure while the output is written removes it; the raw download never touches
    the disk (no file appears anywhere below tmp_path or in the temp directory)."""
    import tempfile
    body = parquet_bytes(synth_table(seed=9)[0])
    temp_before = set(os.listdir(tempfile.gettempdir()))

    def boom(fd):
        raise OSError("disk full")
    monkeypatch.setattr(fr.os, "fsync", boom)
    with pytest.raises(fr.FetchReduceError, match=r"stage reduce: OSError$"):
        run(tmp_path, [body])
    assert os.listdir(tmp_path / "out") == []
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
    assert not {n for n in set(os.listdir(tempfile.gettempdir())) - temp_before
                if n.endswith(".parquet")}


def test_error_message_never_echoes_row_data(tmp_path, monkeypatch):
    table, held = synth_table(seed=10)
    held_id = int(table.column("source_id").to_numpy()[held][0])
    secret = f"SECRET {held_id} {SENTINEL}"

    def leak(*a, **k):
        raise ValueError(secret)
    monkeypatch.setattr(fr.f3, "check_no_holdout", leak)
    with pytest.raises(fr.FetchReduceError) as info:
        run(tmp_path, [parquet_bytes(table)])
    assert str(info.value) == "file 1 of 1 stage reduce: ValueError"
    assert info.value.__suppress_context__ and info.value.__cause__ is None
    assert os.listdir(tmp_path / "out") == []


def _leak_writer(real, mode):
    """A faulty writer: puts a held-out row into the output in one of several ways."""
    def writer(table, kv, **kw):
        sid = table.column("source_id").to_numpy().copy()
        held_id = HELD_CELLS[0] * SHIFT + 1
        if mode in ("replace", "replace_identical"):
            sid[0] = held_id
            table = table.set_column(1, table.schema.field(1), pa.array(sid))
        elif mode == "append":
            row = table.slice(0, 1).set_column(1, table.schema.field(1), pa.array([held_id], pa.int64()))
            table = pa.concat_tables([table, row])
        elif mode == "metadata":
            kv = {**kv, b"row.statistics": str(held_id).encode()}
        elif mode == "schema":
            table = table.set_column(2, pa.field("g_obs_time", pa.float32()),
                                     table.column(2).cast(pa.float32()))
        elif mode == "drop":
            table = table.slice(1)
        return real(table, kv, **kw)
    return writer


@pytest.mark.parametrize("mode, error", [
    ("replace", "DataError"),             # value comparison catches it first
    ("replace_identical", "HoldoutViolation"),   # value check disabled: hold-out re-read catches it
    ("append", "DataError"),
    ("metadata", "DataError"),
    ("schema", "DataError"),
    ("drop", "DataError"),
])
def test_post_write_checks_catch_a_leaking_writer(tmp_path, monkeypatch, mode, error):
    monkeypatch.setattr(fr, "write_parquet", _leak_writer(fr.write_parquet, mode))
    if mode == "replace_identical":
        monkeypatch.setattr(fr, "tables_identical", lambda a, b: True)
    with pytest.raises(fr.FetchReduceError, match=rf"^file 1 of 1 stage reduce: {error}$"):
        run(tmp_path, [parquet_bytes(synth_table(seed=11)[0])])
    assert os.listdir(tmp_path / "out") == []


def test_footer_metadata_allowlist():
    ok = VOTABLE.encode()
    copied, dropped = fr.footer_metadata({b"IVOA.VOTable-Parquet.content": ok, b"x": b"1"})
    assert copied == {b"IVOA.VOTable-Parquet.content": ok} and dropped == 1
    for bad in (ok.replace(b'<TABLE name="epoch_photometry">', b'<TABLE name="e" nrows="5">'),
                ok.replace(b"</TABLE>", b"<DATA><TABLEDATA><TR><TD>1</TD></TR></TABLEDATA></DATA></TABLE>"),
                ok.replace(b"<DESCRIPTION>x</DESCRIPTION>", b'<INFO name="rows" value="5"/>'),
                b"<VOTABLE", b'<!DOCTYPE x [<!ENTITY a "b">]><VOTABLE/>'):
        assert fr.footer_metadata({b"IVOA.VOTable-Parquet.content": bad}) == ({}, 1)
    assert fr.footer_metadata({b"parquet.avro.schema": b'{"type":"record","fields":[]}',
                               b"writer.model.name": b"x" * 65}) == (
        {b"parquet.avro.schema": b'{"type":"record","fields":[]}'}, 1)
    assert fr.footer_metadata({b"parquet.avro.schema": b"[1]"}) == ({}, 1)


# ------------------------------------------------------------------ resume
def test_retry_takes_over_finished_files(tmp_path):
    bodies = [parquet_bytes(synth_table(seed=s)[0]) for s in (12, 13)]
    staging = tmp_path / "staging"
    first, second = staging / ("a" * 32), staging / ("b" * 32)
    first.mkdir(parents=True)
    second.mkdir()
    files = [item(REL[k], b) for k, b in enumerate(bodies)]
    url = fr.BASE_URL + REL[1]
    calls = []
    routes = {fr.BASE_URL + REL[0]: [bodies[0]],
              url: [urllib.error.HTTPError(url, 503, "busy", {}, io.BytesIO(b""))]}
    with pytest.raises(fr.FetchReduceError, match=r"^file 2 of 2 stage download: HTTPError 503$"):
        fr.fetch_reduce(str(first), files=files, md5_listing_sha256=LISTING_SHA,
                        opener=make_opener(routes, calls), sleep=lambda s: None)
    assert sorted(os.listdir(first)) == sorted([fr.PARTIAL, REL[0].rsplit("/", 1)[1]])
    done = (first / REL[0].rsplit("/", 1)[1]).read_bytes()
    calls.clear()
    routes = {fr.BASE_URL + r: [b] for r, b in zip(REL, bodies)}
    fr.fetch_reduce(str(second), files=files, md5_listing_sha256=LISTING_SHA, resume=str(first),
                    opener=make_opener(routes, calls), sleep=lambda s: None)
    assert calls == [url]                                       # file 1 was not fetched again
    assert sorted(os.listdir(second)) == sorted([fr.FETCH_RECORD, *(r.rsplit("/", 1)[1] for r in REL)])
    assert (second / REL[0].rsplit("/", 1)[1]).read_bytes() == done
    record = json.loads((second / fr.FETCH_RECORD).read_text(encoding="utf-8"))
    assert [r["resumed"] for r in record["files"]] == [True, False]
    assert record["totals"]["resumed_files"] == 1
    assert fr.verify_result(second, {"files": files, "md5_listing_sha256": LISTING_SHA})["open_rows"] \
        == record["totals"]["open_rows"]


@pytest.mark.parametrize("damage", ["sha", "elsewhere", "held_out"])
def test_resume_refuses_damaged_or_foreign_files(tmp_path, damage):
    table, _ = synth_table(seed=14)
    body = parquet_bytes(table)
    staging = tmp_path / "staging"
    first, second = staging / ("a" * 32), staging / ("b" * 32)
    first.mkdir(parents=True)
    second.mkdir()
    files = [item(REL[0], body)]
    fr.fetch_reduce(str(first), files=files, md5_listing_sha256=LISTING_SHA,
                    opener=make_opener({fr.BASE_URL + REL[0]: [body]}, []), sleep=lambda s: None)
    record = json.loads((first / fr.FETCH_RECORD).read_text(encoding="utf-8"))
    (first / fr.PARTIAL).write_text(json.dumps({"files": record["files"]}), encoding="utf-8")
    name = first / REL[0].rsplit("/", 1)[1]
    resume = first
    if damage == "sha":
        name.write_bytes(name.read_bytes()[:-1] + b"\0")
    elif damage == "elsewhere":
        resume = tmp_path / ("c" * 32)
        first.rename(resume)
    else:          # a raw file with held-out rows under a forged record that matches it
        name.unlink()
        name.write_bytes(body)
        rec = dict(record["files"][0], output_bytes=len(body),
                   output_sha256=hashlib.sha256(body).hexdigest())
        (first / fr.PARTIAL).write_text(json.dumps({"files": [rec]}), encoding="utf-8")
    calls = []
    if damage == "held_out":
        with pytest.raises(fr.FetchReduceError, match=r"stage resume: HoldoutViolation$"):
            fr.fetch_reduce(str(second), files=files, md5_listing_sha256=LISTING_SHA,
                            resume=str(resume), opener=make_opener({fr.BASE_URL + REL[0]: [body]}, calls),
                            sleep=lambda s: None)
        assert os.listdir(second) == [] and calls == []
        return
    fr.fetch_reduce(str(second), files=files, md5_listing_sha256=LISTING_SHA, resume=str(resume),
                    opener=make_opener({fr.BASE_URL + REL[0]: [body]}, calls), sleep=lambda s: None)
    assert calls == [fr.BASE_URL + REL[0]]                      # fetched again, not taken over


# ------------------------------------------------------------------ coordinator barrier
def _coordinator(tmp_path):
    from lastlightout.pool.coordinator import Coordinator
    cap = {"ram_gb": 8, "disk_gb": 20, "threads": 4, "gpu": False, "platform": "windows-x86",
           "env_lock": "b" * 64}
    coord = Coordinator(tmp_path / "state.sqlite", tmp_path / "share", ["a" * 40],
                        {"one": "token1"}, "admin")
    coord.register("one", cap)
    return coord


def _fetch_job(files):
    return {"job_id": "s1-0001", "entry": "fetch_reduce",
            "args": {"files": files, "md5_listing_sha256": LISTING_SHA}, "commit": "a" * 40,
            "requires": {"ram_gb": 3.5, "disk_gb": 0.5, "threads": 1, "gpu": False,
                         "platform": "windows-x86", "env_lock": "b" * 64},
            "attempts_max": 3, "timeout_s": 2000, "expected_write_bytes": 10**9}


@pytest.mark.parametrize("forge", [None, "raw_shard", "record_counts", "record_relpath"])
def test_coordinator_rechecks_results(tmp_path, forge):
    from lastlightout.pool.protocol import digest, inventory
    table, held = synth_table(seed=15)
    body = parquet_bytes(table)
    files = [item(REL[0], body)]
    coord = _coordinator(tmp_path)
    try:
        coord.enqueue(_fetch_job(files))
        claim = coord.claim("one")
        staging = coord.storage / "staging" / "one" / claim["attempt_id"]
        staging.mkdir(parents=True)
        fr.fetch_reduce(str(staging), files=files, md5_listing_sha256=LISTING_SHA,
                        opener=make_opener({fr.BASE_URL + REL[0]: [body]}, []), sleep=lambda s: None)
        name = staging / REL[0].rsplit("/", 1)[1]
        record_path = staging / fr.FETCH_RECORD
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if forge == "raw_shard":          # the unreduced file staged under the output name,
            name.unlink()                 # with a record that claims it is all open rows
            name.write_bytes(body)
            record["files"][0].update(open_rows=table.num_rows, held_out_rows_dropped=0)
        elif forge == "record_counts":
            record["files"][0]["open_rows"] += 1
        elif forge == "record_relpath":
            record["files"][0]["relpath"] = REL[1]
        if forge:
            record_path.unlink()
            record_path.write_text(json.dumps(record), encoding="utf-8")
        manifest = {"attempt_id": claim["attempt_id"], "job_digest": digest(claim["job"]),
                    "files": inventory(staging), "versions": {}, "cpu_flags": [],
                    "writes": {"bytes": None, "amplification": None, "host_daily_bytes": None}}
        if forge is None:
            assert coord.submit("one", manifest)["ok"]
            result = coord.results / "s1-0001"
            assert sorted(os.listdir(result)) == sorted([name.name, fr.FETCH_RECORD, "result.json"])
            assert os.listdir(staging) == []                      # moved, not copied
        else:
            with pytest.raises(PoolError, match="result content check failed|record"):
                coord.submit("one", manifest)
            assert not (coord.results / "s1-0001").exists()
            assert coord.status()["counts"]["running"] == 1
            assert sorted(os.listdir(staging)) == sorted([name.name, fr.FETCH_RECORD])  # given back
    finally:
        coord.close()


def test_move_file_falls_back_to_copy(tmp_path, monkeypatch):
    from lastlightout.pool import coordinator
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_bytes(b"xyz")

    def cross_volume(a, b):
        raise OSError(18, "cross-device link")
    monkeypatch.setattr(coordinator.os, "rename", cross_volume)
    coordinator.move_file(src, dst)
    assert dst.read_bytes() == b"xyz"


def test_child_error_line(monkeypatch, tmp_path, capsys):
    from lastlightout.pool import entrypoints
    from lastlightout.pool.protocol import ERROR_SUMMARY

    def failing(output, **kw):
        raise fr.FetchReduceError("file 2 of 3 stage download: HTTPError 503")
    monkeypatch.setattr(fr, "fetch_reduce", failing)
    request = {"entry": "fetch_reduce", "args": good_args(), "output": str(tmp_path),
               "cache_root": str(tmp_path), "data": None, "memory_bytes": 4 * 10**9}
    monkeypatch.setattr(entrypoints.sys, "stdin", io.StringIO(json.dumps(request)))
    if entrypoints.os.name != "nt":
        monkeypatch.setattr(entrypoints.os, "name", "nt")
    with pytest.raises(SystemExit) as info:
        entrypoints.main()
    assert info.value.code == 1
    assert json.loads(capsys.readouterr().out) == {"error": "file 2 of 3 stage download: HTTPError 503"}
    for bad in ("file 1 of 1 stage reduce: ValueError 4711 1234567890123",
                "file 1 of 1 stage reduce: ", "file 1 of 1 stage reduce: ValueError: 4711",
                "file 1 of 1 stage other: ValueError"):
        assert not ERROR_SUMMARY.fullmatch(bad)


def test_tables_identical_is_bitwise():
    a = pa.table({"x": pa.array([1.0, float("nan"), None]),
                  "l": pa.array([[0.0], None, [float("nan")]], type=pa.list_(pa.float32()))})
    assert fr.tables_identical(a, pa.table({"x": pa.array([1.0, float("nan"), None]),
                                            "l": a.column("l")}))
    assert not fr.tables_identical(a, a.set_column(0, "x", pa.array([1.0, float("nan"), 0.0])))
    assert not fr.tables_identical(a, a.set_column(1, "l", pa.array(
        [[-0.0], None, [float("nan")]], type=pa.list_(pa.float32()))))
    assert not fr.tables_identical(a, a.replace_schema_metadata({"k": "v"}))


def test_entrypoint_dispatch(monkeypatch, tmp_path):
    from lastlightout.pool import entrypoints
    seen = {}
    monkeypatch.setattr(fr, "fetch_reduce", lambda output, **kw: seen.update(output=output, **kw))
    request = {"entry": "fetch_reduce", "args": good_args(), "output": str(tmp_path),
               "cache_root": str(tmp_path), "data": None, "memory_bytes": 4 * 10**9}
    monkeypatch.setattr(entrypoints.sys, "stdin", io.StringIO(json.dumps(request)))
    if entrypoints.os.name != "nt":
        monkeypatch.setattr(entrypoints.os, "name", "nt")
    entrypoints.main()
    assert seen == {"output": str(tmp_path), "resume": None, "memory_bytes": 4 * 10**9, "threads": 1,
                    "memory_failures": 0, **good_args()}


# ------------------------------------------------------------------ job builder
def _load_queue():
    spec = importlib.util.spec_from_file_location("s1_queue", os.path.join(ROOT, "scripts", "s1_queue.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_s1_queue_builds_valid_jobs(tmp_path, capsys):
    q = _load_queue()
    rels = [f"data/region=000/sector_001/EpochPhotometry_000_001_{k:03d}.parquet" for k in range(1, 6)]
    md5 = "".join(f"{k:032x}  ./{r}\n" for k, r in enumerate(rels))
    sizes = "".join(f"./{r}\t{1000 + k}\n" for k, r in enumerate(rels))
    for name, text in (("md5.txt", md5), ("sizes.txt", sizes),
                       ("list.txt", "# S1\n" + "\n".join(["./" + rels[0], *rels[1:4]]) + "\n\n" + rels[4].rsplit("/", 1)[1])):
        (tmp_path / name).write_bytes(text.encode())
    sha = {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()
           for n in ("md5.txt", "sizes.txt", "list.txt")}
    (tmp_path / "config.json").write_text(json.dumps({"list_sha256": sha["list.txt"]}))
    argv = [str(tmp_path / "list.txt"), "--chunk", "2", "--md5-listing", str(tmp_path / "md5.txt"),
            "--md5-sha256", sha["md5.txt"], "--sizes-listing", str(tmp_path / "sizes.txt"),
            "--sizes-sha256", sha["sizes.txt"], "--commit", "a" * 40, "--env-lock", "b" * 64,
            "--config", str(tmp_path / "config.json")]
    assert q.main(argv) == 0
    jobs = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [j["job_id"] for j in jobs] == ["s1-0001", "s1-0002", "s1-0003"]
    assert [f["relpath"] for j in jobs for f in j["args"]["files"]] == rels
    assert jobs[0]["args"]["files"][1] == {"relpath": rels[1], "bytes": 1001, "md5": f"{1:032x}"}
    for j in jobs:
        validate_job(j, {"a" * 40})
        assert j["args"]["md5_listing_sha256"] == sha["md5.txt"]
        assert j["args"]["list_sha256"] == sha["list.txt"]
        assert j["requires"]["ram_gb"] == q.RAM_GB and j["entry"] == "fetch_reduce"
    assert q.main(argv + ["--out-dir", str(tmp_path / "jobs")]) == 0
    assert sorted(os.listdir(tmp_path / "jobs")) == [f"job-s1-000{k}.json" for k in (1, 2, 3)]
    assert json.loads((tmp_path / "jobs" / "job-s1-0002.json").read_text()) == jobs[1]
    with pytest.raises(FileExistsError):                                 # never overwrites
        q.main(argv + ["--out-dir", str(tmp_path / "jobs")])
    with pytest.raises(SystemExit, match="sha256"):
        q.main([*argv[:6], "0" * 64, *argv[7:]])
    (tmp_path / "list.txt").write_text("data/region=000/sector_001/EpochPhotometry_000_001_099.parquet\n")
    with pytest.raises(SystemExit, match="file list: sha256"):           # not the drawn list
        q.main(argv)
    (tmp_path / "config.json").write_text(json.dumps(
        {"list_sha256": hashlib.sha256((tmp_path / "list.txt").read_bytes()).hexdigest()}))
    with pytest.raises(SystemExit, match="not in the archive listings"):
        q.main(argv)
    with open(os.path.join(ROOT, "experiments", "S1", "config.json"), encoding="utf-8") as f:
        assert json.load(f)["list_sha256"] == "662258f7878ba42793797ed26979af585db05ed16734fb850d1e638fc39ff130"


# ------------------------------------------------------------------ concurrency
GBYTES = 10**9
REL4 = [f"data/region=000/sector_001/EpochPhotometry_000_001_{k:03d}.parquet" for k in range(1, 7)]


def _run_many(out, bodies, **kw):
    out.mkdir()
    files = [item(REL4[k], b) for k, b in enumerate(bodies)]
    calls = []
    routes = kw.pop("routes", None) or {fr.BASE_URL + REL4[k]: [b] for k, b in enumerate(bodies)}
    fr.fetch_reduce(str(out), files=files, md5_listing_sha256=LISTING_SHA, list_sha256="cd" * 32,
                    opener=make_opener(routes, calls), sleep=lambda s: None, **kw)
    return files, calls


def test_plan_concurrency():
    f = 230_000_000
    assert fr.plan_concurrency(None, 12, 16, f) == (1, 1)
    assert fr.plan_concurrency(int(3.5 * GBYTES), 1, 16, f) == (1, 1)     # the declared minimum
    assert fr.plan_concurrency(int(3.5 * GBYTES), 12, 16, f) == (1, 1)
    assert fr.plan_concurrency(6 * GBYTES, 6, 16, f) == (1, 2)
    assert fr.plan_concurrency(17 * GBYTES, 12, 16, f) == (5, 2)
    assert fr.plan_concurrency(40 * GBYTES, 4, 16, f) == (4, 2)           # cores bound
    assert fr.plan_concurrency(40 * GBYTES, 12, 3, f) == (3, 2)           # files bound
    assert fr.plan_concurrency(40 * GBYTES, 12, 1, f) == (1, 1)
    assert fr.plan_concurrency(GBYTES, 12, 16, f) == (1, 1)
    for memory in range(1, 60):                       # within the cap whenever above minimum
        r, d = fr.plan_concurrency(memory * GBYTES, 64, 64, f)
        assert (r, d) == (1, 1) or fr.BASE_BYTES + r * fr.REDUCE_PEAK_BYTES + d * f <= memory * GBYTES


def test_outputs_identical_whatever_the_concurrency(tmp_path, monkeypatch):
    """1 reducer / 1 download vs 4 reducers / 2 downloads with 4 Arrow threads: the same
    output bytes, the same records (timings aside), and the files really overlap."""
    tables = [synth_table(seed=40 + s, n_open=30, n_held=10) for s in range(6)]
    bodies = [parquet_bytes(t) for t, _ in tables]
    real = fr.reduce_file
    active, peak = [0], [0]
    lock = threading.Lock()

    def tracked(raw, path, **kw):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            time.sleep(0.2)
            return real(raw, path, **kw)
        finally:
            with lock:
                active[0] -= 1
    monkeypatch.setattr(fr, "reduce_file", tracked)
    one, many = tmp_path / "one", tmp_path / "many"
    files, _ = _run_many(one, bodies)
    assert peak[0] == 1
    arrow_threads = pa.cpu_count()
    _run_many(many, bodies, memory_bytes=40 * GBYTES, threads=4)
    assert peak[0] > 1 and pa.cpu_count() == arrow_threads       # Arrow pool restored
    assert sorted(os.listdir(one)) == sorted(os.listdir(many))
    for name in os.listdir(one):
        if name != fr.FETCH_RECORD:
            assert (one / name).read_bytes() == (many / name).read_bytes()
    timing = {"download_s", "reduce_s"}
    recs = [json.loads((d / fr.FETCH_RECORD).read_text(encoding="utf-8")) for d in (one, many)]
    assert [{k: v for k, v in r.items() if k not in timing} for r in recs[0]["files"]] == \
        [{k: v for k, v in r.items() if k not in timing} for r in recs[1]["files"]]
    assert [r["relpath"] for r in recs[1]["files"]] == [f["relpath"] for f in files]  # job order
    assert recs[0]["concurrency"]["reducers"] == 1 and recs[1]["concurrency"] == {
        "reducers": 4, "downloads": 2, "arrow_threads": 4, "memory_bytes": 40 * GBYTES,
        "memory_failures": 0}
    assert recs[1]["list_sha256"] == "cd" * 32
    args = {"files": files, "md5_listing_sha256": LISTING_SHA, "list_sha256": "cd" * 32}
    assert fr.verify_result(many, args) == fr.verify_result(one, args)


def test_failure_under_concurrency_keeps_finished_files_only(tmp_path):
    bodies = [parquet_bytes(synth_table(seed=50 + s)[0]) for s in range(5)]
    routes = {fr.BASE_URL + REL4[k]: [b] for k, b in enumerate(bodies)}
    bad = fr.BASE_URL + REL4[2]
    routes[bad] = [urllib.error.HTTPError(bad, 404, "nf", {}, io.BytesIO(b""))]
    out = tmp_path / "out"
    with pytest.raises(fr.FetchReduceError, match=r"^file 3 of 5 stage download: HTTPError 404$") as info:
        _run_many(out, bodies, routes=routes, memory_bytes=40 * GBYTES, threads=3)
    assert info.value.__cause__ is None and info.value.__suppress_context__
    names = set(os.listdir(out)) - {fr.PARTIAL}
    partial = json.loads((out / fr.PARTIAL).read_text(encoding="utf-8"))["files"]
    assert names == {r["output"] for r in partial} and REL4[2].rsplit("/", 1)[1] not in names
    assert [r["relpath"] for r in partial] == sorted(r["relpath"] for r in partial)
    for r in partial:                                    # every kept output passed its checks
        assert fr.verify_output(str(out / r["output"]), r["open_rows"]) == 0


def test_reduce_failure_under_concurrency_is_reported_without_data(tmp_path, monkeypatch):
    tables = [synth_table(seed=60 + s) for s in range(4)]
    secret_table, held = tables[1]
    held_id = int(secret_table.column("source_id").to_numpy()[held][0])
    real = fr.reduce_file
    bodies = [parquet_bytes(t) for t, _ in tables]

    def leak(raw, path, **kw):
        if bytes(raw[:len(bodies[1])]) == bodies[1]:
            raise ValueError(f"SECRET {held_id}")
        return real(raw, path, **kw)
    monkeypatch.setattr(fr, "reduce_file", leak)
    with pytest.raises(fr.FetchReduceError) as info:
        _run_many(tmp_path / "out", bodies, memory_bytes=40 * GBYTES, threads=2)
    assert str(info.value) == "file 2 of 4 stage reduce: ValueError"
    assert REL4[1].rsplit("/", 1)[1] not in os.listdir(tmp_path / "out")


def test_progress_moves_during_reduce(tmp_path, monkeypatch, capsys):
    """The reduce stage reports a growing percent and a shrinking ETA (no frozen 80 %)."""
    real = fr.reduce_file

    def slow(raw, path, **kw):
        time.sleep(0.6)
        return real(raw, path, **kw)
    monkeypatch.setattr(fr, "reduce_file", slow)
    monkeypatch.setattr(fr, "PROGRESS_S", 0.05)
    body = parquet_bytes(synth_table(seed=70)[0])
    monkeypatch.setattr(fr, "REDUCE_S_PER_BYTE", 1.0 / len(body))      # expect 1 s per file
    _run_many(tmp_path / "out", [body])
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert all(validate_progress(x) is None for x in lines)
    during = [x for x in lines if "1 reducing" in x["name"]]
    assert len(during) >= 3
    assert all(50 <= x["percent"] < 100 for x in during)
    assert [x["percent"] for x in during] == sorted(x["percent"] for x in during)
    assert during[-1]["percent"] > during[0]["percent"]
    assert during[-1]["eta_step"] < during[0]["eta_step"]
    assert lines[-1]["percent"] == 100 and lines[-1]["step"] == 1


def test_coordinator_checks_submissions_outside_results(tmp_path, monkeypatch):
    from lastlightout.pool import coordinator
    from lastlightout.pool.protocol import digest, inventory
    body = parquet_bytes(synth_table(seed=16)[0])
    files = [item(REL[0], body)]
    coord = _coordinator(tmp_path)
    seen = []
    real = coordinator.check_content

    def spy(directory, job):
        seen.append((directory, sorted(p.name for p in coord.results.rglob("*"))))
        return real(directory, job)
    monkeypatch.setattr(coordinator, "check_content", spy)
    try:
        coord.enqueue(_fetch_job(files))
        claim = coord.claim("one")
        staging = coord.storage / "staging" / "one" / claim["attempt_id"]
        staging.mkdir(parents=True)
        fr.fetch_reduce(str(staging), files=files, md5_listing_sha256=LISTING_SHA,
                        opener=make_opener({fr.BASE_URL + REL[0]: [body]}, []), sleep=lambda s: None)
        manifest = {"attempt_id": claim["attempt_id"], "job_digest": digest(claim["job"]),
                    "files": inventory(staging), "versions": {}, "cpu_flags": [],
                    "writes": {"bytes": None, "amplification": None, "host_daily_bytes": None}}
        assert coord.submit("one", manifest)["ok"]
        (directory, in_results), = seen
        assert directory.parent == coord.storage / "pending" and in_results == []
        assert os.listdir(coord.storage / "pending") == []
        assert sorted(os.listdir(coord.results / "s1-0001")) == sorted(
            [REL[0].rsplit("/", 1)[1], fr.FETCH_RECORD, "result.json"])
    finally:
        coord.close()
    (coord.storage / "pending" / "x").mkdir()           # interrupted submission: removed at start
    (coord.results / ".pending-y").mkdir()               # left by older code
    again = coordinator.Coordinator(tmp_path / "state.sqlite", tmp_path / "share", ["a" * 40],
                                    {"one": "token1"}, "admin")
    try:
        assert os.listdir(coord.storage / "pending") == []
        assert sorted(os.listdir(coord.results)) == ["s1-0001"]
    finally:
        again.close()


def test_outputs_identical_at_scale(tmp_path):
    """>= 100k rows per file in several row groups, 20 % of sources held out: concurrency 1
    vs 4 reductions with 4 Arrow threads give the same bytes."""
    tables = [synth_table(seed=80 + s, n_open=2000, n_held=500, n_tr=48) for s in range(4)]
    assert all(t.num_rows >= 100_000 for t, _ in tables)
    bodies = [parquet_bytes(t, row_group_size=25_000) for t, _ in tables]
    assert all(pq.ParquetFile(io.BytesIO(b)).metadata.num_row_groups >= 4 for b in bodies)
    one, many = tmp_path / "one", tmp_path / "many"
    _run_many(one, bodies)
    _run_many(many, bodies, memory_bytes=40 * GBYTES, threads=4)
    rec = json.loads((many / fr.FETCH_RECORD).read_text(encoding="utf-8"))
    assert rec["concurrency"]["reducers"] == 4
    names = sorted(os.listdir(one))
    assert names == sorted(os.listdir(many)) and len(names) == 5
    for name in names:
        if name != fr.FETCH_RECORD:
            assert (one / name).read_bytes() == (many / name).read_bytes()


def test_memory_failures_halve_reductions(tmp_path):
    bodies = [parquet_bytes(synth_table(seed=90 + s)[0]) for s in range(6)]
    for failures, expected in ((0, (4, 2)), (1, (2, 2)), (2, (1, 2)), (3, (1, 1)), (40, (1, 1))):
        out = tmp_path / f"f{failures}"
        _run_many(out, bodies, memory_bytes=40 * GBYTES, threads=4, memory_failures=failures)
        c = json.loads((out / fr.FETCH_RECORD).read_text(encoding="utf-8"))["concurrency"]
        assert (c["reducers"], c["downloads"], c["memory_failures"]) == (*expected, failures)


@pytest.mark.parametrize("reason, memory", [
    ("entry point failed: file 2 of 4 stage reduce: MemoryError", True),
    ("entry point failed: file 1 of 4 stage reduce: ArrowMemoryError", True),
    ("process tree memory cap exceeded", True),
    ("entry point failed", True),
    ("entry point failed: file 1 of 4 stage download: HTTPError 404", False),
    ("job timeout", False),
    ("result content check failed: ValueError", False),
])
def test_memory_failure_classification(reason, memory):
    from lastlightout.pool import worker as worker_module
    assert bool(worker_module.MEMORY_FAILURE.search(reason)) is memory


def _grant_worker(monkeypatch, available_gb, total_gb=16, reserve_gb=0.5, ram_gb=20):
    from lastlightout.pool import worker as worker_module
    w = worker_module.Worker.__new__(worker_module.Worker)       # grant() needs no other state
    w.config = {"ram_reserve_gb": reserve_gb}
    w.capabilities = {"ram_gb": ram_gb, "disk_gb": 10, "threads": 12, "gpu": False,
                      "platform": "windows-x86", "env_lock": "b" * 64}
    w.cores = list(range(8))
    w.current_capabilities = lambda: dict(w.capabilities, threads=3, ram_gb=min(
        ram_gb, available_gb - reserve_gb))
    monkeypatch.setattr(worker_module, "available_ram", lambda: int(available_gb * GBYTES))
    monkeypatch.setattr(worker_module, "total_ram", lambda: int(total_gb * GBYTES))
    return w


def test_worker_grants_elastic_entries_capacity_minus_host_reserve(monkeypatch):
    job = _fetch_job([item(REL[0], b"x" * 10)])
    selftest = dict(job, entry="selftest", args={})
    # 16 GB host: reserve max(2 GB, 3.2 GB) = 3.2 GB.
    assert _grant_worker(monkeypatch, 12).grant(job) == (int(8.8 * GBYTES), 8)
    # 8 GB host: reserve 2 GB; capped by capabilities.ram_gb.
    assert _grant_worker(monkeypatch, 7, total_gb=8, ram_gb=4).grant(job) == (4 * GBYTES, 8)
    # ram_reserve_gb larger than both.
    assert _grant_worker(monkeypatch, 12, reserve_gb=5).grant(job) == (7 * GBYTES, 8)
    # Non-elastic entries get what they declare.
    assert _grant_worker(monkeypatch, 12).grant(selftest) == (int(3.5 * GBYTES), 1)
    # Free RAM covers the declared 3.5 GB but not with the host reserve: not started.
    with pytest.raises(PoolError, match="insufficient free RAM for an elastic grant"):
        _grant_worker(monkeypatch, 6).grant(job)
    with pytest.raises(PoolError, match="insufficient free RAM"):
        _grant_worker(monkeypatch, 3).grant(job)


def test_coordinator_allowed_list_sha256(tmp_path, caplog):
    from lastlightout.pool.coordinator import Coordinator
    files = [item(REL[0], b"x" * 10)]
    good, other = "cd" * 32, "ef" * 32

    def job(n, list_sha256):
        spec = _fetch_job(files)
        spec["job_id"] = f"s1-{n:04d}"
        if list_sha256 is not None:
            spec["args"]["list_sha256"] = list_sha256
        return spec
    with pytest.raises(PoolError, match="allowed_list_sha256"):
        Coordinator(tmp_path / "x.sqlite", tmp_path / "x", ["a" * 40], {"one": "t1"}, "admin",
                    allowed_list_sha256=["CD" * 32])
    coord = Coordinator(tmp_path / "a.sqlite", tmp_path / "a", ["a" * 40], {"one": "t1"}, "admin",
                        allowed_list_sha256=[good])
    try:
        coord.enqueue(job(1, good))
        for n, bad in ((2, other), (3, None)):
            with pytest.raises(PoolError, match="file list not allowed"):
                coord.enqueue(job(n, bad))
    finally:
        coord.close()
    coord = Coordinator(tmp_path / "b.sqlite", tmp_path / "b", ["a" * 40], {"one": "t1"}, "admin")
    try:
        with caplog.at_level("WARNING", logger="lastlightout.pool.coordinator"):
            coord.enqueue(job(4, other))
        assert f"s1-0004" in caplog.text and other in caplog.text
    finally:
        coord.close()
