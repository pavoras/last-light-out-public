"""f1_select (grid, picking, script run with a fake TAP) and archive helpers, offline."""
import io
import json
import os
import re
import urllib.error
from contextlib import redirect_stdout

import numpy as np
import pytest

from lastlightout import archive
from lastlightout import f1select as fs
from lastlightout.holdout import is_held_out

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIFT = 2**43


def _need(*mods):
    out = [pytest.importorskip(m, reason=f"{m} not installed") for m in mods]
    return out[0]


def load_cfg():
    with open(os.path.join(ROOT, "experiments", "T001", "config.json")) as f:
        return json.load(f)


def test_grid():
    _need("pandas", "astropy")
    ahp = _need("astropy_healpix")
    import astropy.units as u
    from lastlightout.holdout import cell_is_held_out
    from lastlightout.hpx import ang2pix_nest_numpy
    g = fs.make_grid(5, 6, 5, seed=load_cfg()["select"]["seed"])
    assert len(g) == 150
    assert (g.groupby(["beta_band", "lon_bin"]).size() == 5).all()
    assert (g.hemisphere == "N").sum() == 75
    assert (np.sign(g.ecl_lat) == np.where(g.hemisphere == "N", 1, -1)).all()
    edges = fs.beta_band_edges(5)
    ab = g.ecl_lat.abs().to_numpy()
    assert ((ab >= edges[g.beta_band]) & (ab <= edges[g.beta_band + 1])).all()
    assert ((g.ecl_lon >= g.lon_bin * 60) & (g.ecl_lon <= (g.lon_bin + 1) * 60)).all()
    # every centre lies in its level-8 cell, checked against astropy_healpix called here
    # directly (independent of lastlightout.hpx) and against the numpy port
    ref = np.asarray(ahp.lonlat_to_healpix(g.ra.to_numpy() * u.deg, g.dec.to_numpy() * u.deg,
                                           256, order="nested"), dtype=np.int64)
    assert np.array_equal(g.cell.to_numpy(), ref)
    assert np.array_equal(ang2pix_nest_numpy(256, g.ra.to_numpy(), g.dec.to_numpy()), ref)
    assert g.cell.is_unique
    assert not any(cell_is_held_out(c) for c in g.cell)
    assert g.n_redraws.sum() > 0          # about 20 % of first draws are held out
    assert g.equals(fs.make_grid(5, 6, 5, seed=load_cfg()["select"]["seed"]))
    # ecliptic pole -> ICRS (RA 270, Dec 66.56)
    ra, dec = fs.ecliptic_to_icrs([0.0], [90.0])
    assert ra[0] == pytest.approx(270, abs=0.01) and dec[0] == pytest.approx(66.56, abs=0.01)


def test_band_edges_equal_area():
    e = fs.beta_band_edges(5)
    assert np.allclose(np.sin(np.radians(e)), np.linspace(0, 1, 6))


def test_mag_bins_and_allocation():
    assert fs.mag_bin([10, 15, 15.01, 17, 19, 19.5, 20.5, 20.6], [15, 17, 19, 20.5]).tolist() == \
        [0, 0, 1, 1, 2, 3, 3, -1]
    assert fs.allocate([10, 10, 10, 10], 20).tolist() == [5, 5, 5, 5]
    assert fs.allocate([1, 10, 10, 10], 20).tolist() == [1, 7, 6, 6]
    assert fs.allocate([0, 0, 2, 1], 20).tolist() == [0, 0, 2, 1]


BETWEEN = re.compile(r"source_id BETWEEN (\d+) AND (\d+)")
HELD_CELL, OK_CELL = 7, 8                     # see test_holdout


def fake_cell(lo, hi, n, rng, extra_ids=()):
    import pandas as pd
    sid = np.r_[rng.integers(lo, hi + 1, size=n, dtype=np.int64), np.array(extra_ids, np.int64)]
    return pd.DataFrame({"source_id": sid.astype(np.int64),
                         "phot_g_mean_mag": rng.uniform(8, 20.5, size=len(sid)),
                         "random_index": np.arange(len(sid))})


def csv_bytes(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


class FakeTap:
    """Answers per-cell queries with sources inside the queried id range."""

    def __init__(self, seed=5, first_capped=True, extra_ids=(), bad_first=0, bad_counts=(),
                 empty_selects=()):
        """bad_counts: bodies returned by the first COUNT calls, in order; empty_selects:
        (body, status, headers) returned by the first select calls, in order."""
        self.rng = np.random.default_rng(seed)
        self.issued, self.first_capped = [], first_capped
        self.extra_ids, self.bad_first = list(extra_ids), bad_first
        self.bad_counts, self.empty_selects = list(bad_counts), list(empty_selects)
        self.n_selects = 0

    def __call__(self, q):
        self.issued.append(q)
        if len(self.issued) <= self.bad_first:            # error page with HTTP 200
            return archive.Response("POST tap " + q, 200, b"<html>busy</html>", {})
        if q.startswith("SELECT COUNT"):
            body = self.bad_counts.pop(0) if self.bad_counts else b"n\n123456\n"
            return archive.Response("POST tap " + q, 200, body, {})
        self.n_selects += 1
        if self.empty_selects:
            body, status, headers = self.empty_selects.pop(0)
            return archive.Response("POST tap " + q, status, body, headers)
        lo, hi = map(int, BETWEEN.search(q).groups())
        n = 50_000 if (self.first_capped and self.n_selects == 1) else int(self.rng.integers(30, 400))
        df = fake_cell(lo, hi, n, self.rng, self.extra_ids)
        return archive.Response("POST tap " + q, 200, csv_bytes(df), {"Last-Modified": ""})


ID_TOKEN = re.compile(r"(?<![0-9A-Za-z.])\d{1,19}(?![0-9A-Za-z.])")


def held_out_ids_written(root):
    """Every integer in every file under root (text: standalone digit runs; Parquet:
    all integer columns) that is a valid source_id in a held-out cell."""
    import pandas as pd
    limit = 786432 * SHIFT
    found = []
    for d, _, files in os.walk(root):
        for name in files:
            p = os.path.join(d, name)
            if name.endswith(".parquet"):
                df = pd.read_parquet(p)
                vals = [v for c in df.columns if df[c].dtype.kind in "iu"
                        for v in df[c].to_numpy(np.int64).tolist()]
            else:
                text = open(p, encoding="utf-8", errors="replace").read()
                vals = [int(m.group()) for m in ID_TOKEN.finditer(text)]
            found += [(name, v) for v in vals if 0 <= v < limit and is_held_out(v)]
    return found


def test_cell_queries():
    lo, hi = fs.cell_id_range(OK_CELL)
    assert (lo, hi) == (OK_CELL * SHIFT, (OK_CELL + 1) * SHIFT - 1)
    q = fs.cell_query(OK_CELL, 20.5)
    assert f"source_id BETWEEN {lo} AND {hi} AND phot_g_mean_mag <= 20.5" in q
    assert q.endswith("ORDER BY random_index")
    assert fs.cell_count_query(OK_CELL, 20.5).startswith("SELECT COUNT(*) AS n FROM gaiadr4.gaia_source")
    with pytest.raises(ValueError):
        fs.cell_query(HELD_CELL, 20.5)
    with pytest.raises(ValueError):
        fs.cell_count_query(HELD_CELL, 20.5)


def test_pick_position_spreads_and_refuses_held_out():
    _need("pandas")
    rng = np.random.default_rng(0)
    lo, hi = fs.cell_id_range(OK_CELL)
    cell = fake_cell(lo, hi, 2000, rng)
    picked, c = fs.pick_position(cell, [15, 17, 19, 20.5], 20, np.random.default_rng(1))
    assert len(picked) == 20 and c["n_returned"] == 2000
    assert picked.mag_bin.value_counts().to_dict() == {0: 5, 1: 5, 2: 5, 3: 5}
    bad = fake_cell(lo, hi, 10, rng, extra_ids=[HELD_CELL * SHIFT + 3])
    with pytest.raises(AssertionError):
        fs.pick_position(bad, [15, 17, 19, 20.5], 20, rng)


def test_check_cell_response():
    pd = _need("pandas")
    lo, hi = fs.cell_id_range(OK_CELL)
    fs.check_cell_response(pd.DataFrame({"source_id": np.array([lo, hi], np.int64)}), OK_CELL)
    fs.check_cell_response(pd.DataFrame({"source_id": pd.Series([], dtype="int64")}), OK_CELL)
    for ids in ([lo, HELD_CELL * SHIFT], [lo, hi + 1]):
        with pytest.raises(AssertionError):
            fs.check_cell_response(pd.DataFrame({"source_id": np.array(ids, np.int64)}), OK_CELL)


def small_cfg(n_per_cell=1):
    cfg = load_cfg()
    cfg["select"]["n_per_cell"] = n_per_cell          # 30 positions
    return cfg


def read_qlog(out):
    import pandas as pd
    return pd.read_csv(os.path.join(out, "queries.tsv"), sep="\t")


def test_select_run_with_fake_tap(tmp_path):
    pd = _need("pandas", "astropy", "pyarrow")
    cfg = small_cfg()
    import f1_select
    tap = FakeTap()
    out = str(tmp_path / "sel")
    res = f1_select.run(out, cfg, query_fn=tap)
    src = pd.read_parquet(os.path.join(out, "sources.parquet"))
    pos = pd.read_parquet(os.path.join(out, "positions.parquet"))
    assert list(src.columns) == ["source_id", "pos_id", "cell", "beta_band", "lon_bin", "hemisphere",
                                 "mag_bin", "G", "n_cell", "density_deg2", "capped"]
    assert not is_held_out(src.source_id.to_numpy()).any()
    assert (src.source_id.to_numpy() // SHIFT == src.cell.to_numpy()).all()
    p0 = src[src.pos_id == 0]
    assert p0.n_cell.iloc[0] == 123456 and p0.capped.all()
    assert p0.density_deg2.iloc[0] == pytest.approx(123456 / fs.CELL_AREA_DEG2)
    p1 = pos[pos.pos_id == 1].iloc[0]
    assert p1.density_deg2 == pytest.approx(p1.n_cell / 0.0524558, rel=1e-5)
    # every query asks only for one non-held-out cell
    assert len(tap.issued) == 31
    cells = [int(BETWEEN.search(q).group(1)) // SHIFT for q in tap.issued]
    assert not any(is_held_out(c * SHIFT) for c in cells)
    assert sorted(set(cells)) == sorted(pos.cell.tolist())
    assert "ORDER BY random_index" in tap.issued[0] and "phot_g_mean_mag <= 20.5" in tap.issued[0]
    assert len(open(os.path.join(out, "MANIFEST.tsv")).read().splitlines()) == 32
    ql = read_qlog(out)
    assert len(ql) == 31 and (ql.outcome == "ok").all()
    # nothing written under the output dir holds a held-out id; the scanner does find one
    assert held_out_ids_written(out) == []
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / "x.csv").write_text(f"a,{HELD_CELL * SHIFT + 5}\n")
    assert held_out_ids_written(str(probe)) == [("x.csv", HELD_CELL * SHIFT + 5)]
    # report prints counts and the hash only: no source id, no magnitude value
    buf = io.StringIO()
    with redirect_stdout(buf):
        f1_select.report(res, cfg)
    text = buf.getvalue()
    assert res["sha"] in text
    for s in src.source_id:
        assert str(s) not in text
    assert not re.search(r"\b\d{1,2}\.\d{3,}\b", text)        # no magnitude-like values
    # rerun with the same config: cached responses, nothing sent, nothing logged
    tap.issued.clear()
    res2 = f1_select.run(out, cfg, query_fn=tap)
    assert tap.issued == [] and res2["sha"] == res["sha"] and len(read_qlog(out)) == 31


def test_select_cache_is_keyed_by_query(tmp_path):
    _need("pandas", "astropy", "pyarrow")
    import f1_select
    out = str(tmp_path / "sel")
    cfg = small_cfg()
    f1_select.run(out, cfg, query_fn=FakeTap(first_capped=False))
    raw1 = set(os.listdir(os.path.join(out, "raw")))
    # changed g_max: same cells, different query text -> nothing reused
    cfg_g = small_cfg()
    cfg_g["select"]["g_max"] = 20.0
    tap = FakeTap(first_capped=False)
    f1_select.run(out, cfg_g, query_fn=tap)
    assert len(tap.issued) == 30 and all("phot_g_mean_mag <= 20 " in q for q in tap.issued)
    raw2 = set(os.listdir(os.path.join(out, "raw")))
    assert len(raw2) == 60 and raw1 < raw2
    # changed seed: other cells -> queries for those cells only
    cfg_s = small_cfg()
    cfg_s["select"]["seed"] += 1
    tap = FakeTap(first_capped=False)
    res = f1_select.run(out, cfg_s, query_fn=tap)
    assert len(tap.issued) == len(set(res["pos"].cell))
    ql = read_qlog(out)
    assert len(ql) == 60 + len(tap.issued)                     # only queries actually sent


def test_select_rejects_held_out_in_response_and_writes_nothing(tmp_path):
    _need("pandas", "astropy", "pyarrow")
    import f1_select
    bad_id = HELD_CELL * SHIFT + 12345
    out = str(tmp_path / "sel")
    with pytest.raises(AssertionError, match="held-out"):
        f1_select.run(out, small_cfg(), query_fn=FakeTap(first_capped=False, extra_ids=[bad_id]))
    assert os.listdir(os.path.join(out, "raw")) == []
    assert not os.path.exists(os.path.join(out, "MANIFEST.tsv"))
    assert not os.path.exists(os.path.join(out, "sources.parquet"))
    assert held_out_ids_written(out) == []
    assert read_qlog(out).outcome.tolist() == ["rejected_not_written"]


def test_select_bad_tap_body_is_retried_then_fatal(tmp_path):
    _need("pandas", "astropy", "pyarrow")
    import f1_select
    # two error pages, then a good answer: accepted after retry, the bad ones logged
    out = str(tmp_path / "a")
    tap = FakeTap(first_capped=False, bad_first=2)
    f1_select.run(out, small_cfg(), query_fn=tap)
    ql = read_qlog(out)
    assert ql.outcome.tolist()[:3] == ["bad_format", "bad_format", "ok"] and len(ql) == 32
    # always bad: fatal, never an empty cell, nothing cached
    out = str(tmp_path / "b")
    tap = FakeTap(first_capped=False, bad_first=10**6)
    with pytest.raises(archive.TapFormatError):
        f1_select.run(out, small_cfg(), query_fn=tap)
    assert len(tap.issued) == f1_select.FORMAT_ATTEMPTS
    assert os.listdir(os.path.join(out, "raw")) == []


def test_parse_tap_csv_requires_header():
    pd = _need("pandas")
    cols = ["source_id", "phot_g_mean_mag", "random_index"]
    assert len(archive.parse_tap_csv(b"source_id,phot_g_mean_mag,random_index\n", cols)) == 0
    assert len(archive.parse_tap_csv(b"source_id,phot_g_mean_mag,random_index\r\n", cols)) == 0
    df = archive.parse_tap_csv(b"source_id,phot_g_mean_mag,random_index\r\n5,16.5,0\r\n", cols)
    assert df.source_id.tolist() == [5]
    for body in (b"", b"  \n", b"<?xml version='1.0'?><VOTABLE/>", b"source_id,random_index\n1,2\n"):
        with pytest.raises(archive.TapFormatError):
            archive.parse_tap_csv(body, cols)


@pytest.mark.parametrize("body", [
    b"source_id,phot_g_mean_mag,random_index",            # no line end: may be cut off
    b"source_id,phot_g_mean_mag,random_index\n\n",        # trailing blank line
    b"source_id,phot_g_mean_mag,random_index\n   \n",
])
def test_header_only_body_must_be_well_formed(body):
    _need("pandas")
    with pytest.raises(archive.TapFormatError, match="header-only"):
        archive.parse_tap_csv(body, ["source_id", "phot_g_mean_mag", "random_index"])


def test_check_empty_tap_response():
    ok = archive.Response("u", 200, b"x\n", {"Content-Type": "text/csv;charset=UTF-8"})
    archive.check_empty_tap_response(ok)
    archive.check_empty_tap_response(archive.Response("u", 200, b"x\n", {}))
    for bad in (archive.Response("u", 204, b"x\n", {}),
                archive.Response("u", 200, b"x\n", {"content-type": "text/html"}),
                archive.Response("u", 200, b"x\n", {"Content-Type": "application/x-votable+xml"})):
        with pytest.raises(archive.TapFormatError):
            archive.check_empty_tap_response(bad)


HDR = b"source_id,phot_g_mean_mag,random_index\n"


def test_select_well_formed_empty_cell_is_cached_and_logged(tmp_path):
    pd = _need("pandas", "astropy", "pyarrow")
    import f1_select
    out = str(tmp_path / "sel")
    tap = FakeTap(first_capped=False, empty_selects=[(HDR, 200, {"Content-Type": "text/csv"})])
    res = f1_select.run(out, small_cfg(), query_fn=tap)
    ql = read_qlog(out)
    assert ql.outcome.tolist()[0] == "ok_empty" and (ql.outcome.iloc[1:] == "ok").all()
    assert len(tap.issued) == 30 and res["n_empty_cells"] == 1
    p0 = res["pos"].iloc[0]
    assert p0.n_cell == 0 and p0.n_picked == 0
    assert ql.raw_file.iloc[0] != "" and os.path.exists(os.path.join(out, "raw", ql.raw_file.iloc[0]))
    # cached: a rerun sends nothing and reads the cell as empty again
    tap.issued.clear()
    res2 = f1_select.run(out, small_cfg(), query_fn=tap)
    assert tap.issued == [] and res2["n_empty_cells"] == 1


@pytest.mark.parametrize("reply", [
    (HDR.rstrip(b"\n"), 200, {}),                           # truncated
    (HDR + b"\n", 200, {}),                                 # trailing blank line
    (HDR, 200, {"Content-Type": "text/html"}),              # error page type
    (HDR, 202, {}),                                         # not a plain 200
])
def test_select_malformed_empty_reply_is_retried_then_fatal(tmp_path, reply):
    _need("pandas", "astropy", "pyarrow")
    import f1_select
    # once malformed, then a normal answer: retried, logged bad_format, then ok
    out = str(tmp_path / "a")
    tap = FakeTap(first_capped=False, empty_selects=[reply])
    f1_select.run(out, small_cfg(), query_fn=tap)
    assert read_qlog(out).outcome.tolist()[:2] == ["bad_format", "ok"]
    # always malformed: fatal, never an empty cell, nothing cached
    out = str(tmp_path / "b")
    tap = FakeTap(first_capped=False, empty_selects=[reply] * f1_select.FORMAT_ATTEMPTS)
    with pytest.raises(archive.TapFormatError):
        f1_select.run(out, small_cfg(), query_fn=tap)
    assert os.listdir(os.path.join(out, "raw")) == []
    assert read_qlog(out).outcome.tolist() == ["bad_format"] * f1_select.FORMAT_ATTEMPTS


@pytest.mark.parametrize("bad", [b"n\n", b"n\nabc\n", b"n\n1\n2\n", b"n\n-5\n", b"<html>busy</html>"])
def test_malformed_count_reply_is_retried_and_logged(tmp_path, bad):
    _need("pandas", "astropy", "pyarrow")
    import f1_select
    out = str(tmp_path / "a")
    tap = FakeTap(first_capped=True, bad_counts=[bad, bad])      # 1st cell capped -> COUNT
    res = f1_select.run(out, small_cfg(), query_fn=tap)
    ql = read_qlog(out)
    assert ql.kind.tolist()[:4] == ["select", "count", "count", "count"]
    assert ql.outcome.tolist()[:4] == ["ok", "bad_format", "bad_format", "ok"]
    assert res["pos"].iloc[0].n_cell == 123456
    # always malformed: fatal after FORMAT_ATTEMPTS, the count is never cached
    out = str(tmp_path / "b")
    tap = FakeTap(first_capped=True, bad_counts=[bad] * f1_select.FORMAT_ATTEMPTS)
    with pytest.raises(archive.TapFormatError):
        f1_select.run(out, small_cfg(), query_fn=tap)
    ql = read_qlog(out)
    assert ql.outcome.tolist() == ["ok"] + ["bad_format"] * f1_select.FORMAT_ATTEMPTS
    assert [f for f in os.listdir(os.path.join(out, "raw")) if "_count_" in f] == []


def test_source_list_hash():
    assert fs.source_list_sha256([3, 1, 2, 2]) == fs.source_list_sha256([1, 2, 3])
    import hashlib
    assert fs.source_list_sha256([2, 10]) == hashlib.sha256(b"2\n10\n").hexdigest()


def test_manifest_line(tmp_path):
    p = str(tmp_path / "m" / "MANIFEST.tsv")
    sha = archive.write_manifest_line(p, "POST x\tQUERY=a\nb", b"hello", "Mon", utc="2026-12-20T00:00:00Z")
    archive.write_manifest_line(p, "u2", b"", "")
    lines = open(p).read().splitlines()
    assert lines[0] == "url\tbytes\tlast_modified\tsha256\tutc"
    assert lines[1].split("\t") == ["POST x QUERY=a b", "5", "Mon", sha, "2026-12-20T00:00:00Z"]
    assert sha == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert len(lines) == 3


def test_datalink_url_limits():
    u = archive.datalink_epoch_url([1, 2])
    assert u.startswith("https://gea.esac.esa.int/data-server/data?ID=Gaia+DR4+1,Gaia+DR4+2&")
    assert "FORMAT=votable" in u and "RETRIEVAL_TYPE=EPOCH_PHOTOMETRY" in u
    archive.datalink_epoch_url(range(50))
    with pytest.raises(ValueError):
        archive.datalink_epoch_url(range(51))
    with pytest.raises(ValueError):
        archive.datalink_epoch_url([])


class _Resp:
    def __init__(self, body):
        self.body, self.status, self.headers = body, 200, {"Last-Modified": "LM"}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_request_retries_then_succeeds(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(archive.time, "sleep", lambda s: sleeps.append(s))

    def opener(req, timeout):
        calls.append(req)
        assert req.get_header("User-agent") == "research-probe/0.1"
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"x"))
        return _Resp(b"ok")

    r = archive.request("https://example.invalid/x", backoff=1.0, min_interval=0.0, _opener=opener)
    assert r.content == b"ok" and r.last_modified == "LM" and len(calls) == 3
    assert [s for s in sleeps if s >= 1.0] == [1.0, 2.0]


def test_request_no_retry_on_400(monkeypatch):
    monkeypatch.setattr(archive.time, "sleep", lambda s: None)
    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b"bad query"))

    with pytest.raises(archive.ArchiveError):
        archive.request("https://example.invalid/x", min_interval=0.0, _opener=opener)
    assert len(calls) == 1
