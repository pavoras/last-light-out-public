"""F3 throughput: hold-out drop, sampler, listings, reference reduction, per-row metrics,
run loop with a fake network, kernel bundle. No network."""
import base64
import csv
import hashlib
import http.client
import importlib.util
import io
import json
import os
import subprocess
import sys
import urllib.error

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow", reason="pyarrow not installed")
import pyarrow.parquet as pq  # noqa: E402

from lastlightout import f3  # noqa: E402
from lastlightout.f3run import F3Run  # noqa: E402
from lastlightout.holdout import is_held_out  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIFT = 2**43
OK_CELLS = [1, 2, 3, 4, 5, 6, 8, 9]          # not held out (test_holdout); no cell 0, so ids are long
HELD_CELLS = [7, 10]                          # held out (test_holdout)
SENTINEL = 7.77e9                             # flux and time of held-out rows


def synth_table(n_ok=6, n_held=3, n_tr=5, seed=0, list_flux=False):
    """Rows of n_ok kept and n_held held-out sources, n_tr transits each, interleaved."""
    rng = np.random.default_rng(seed)
    ok = [OK_CELLS[i % len(OK_CELLS)] * SHIFT + 100 + i for i in range(n_ok)]
    held = [HELD_CELLS[i % 2] * SHIFT + 500 + i for i in range(n_held)]
    sids = np.repeat(np.array(ok + held, dtype=np.int64), n_tr)
    is_h = np.repeat(np.array([False] * n_ok + [True] * n_held), n_tr)
    perm = rng.permutation(sids.size)
    sids, is_h = sids[perm], is_h[perm]
    n = sids.size
    t = 1700.0 + rng.uniform(0, 2000, n)
    flux = rng.normal(1000, 30, n)
    t[is_h] = SENTINEL
    flux[is_h] = SENTINEL
    flux_mask = rng.random(n) < 0.15
    acq = rng.integers(0, 3, n).astype(np.int32)
    proc = rng.integers(0, 2, n).astype(np.int32)
    proc_mask = rng.random(n) < 0.1
    cols = {
        "solution_id": pa.array(np.full(n, 42, np.int64)),
        "source_id": pa.array(sids),
        "transit_id": pa.array(np.arange(n, dtype=np.int64) + 10**15),
        "g_obs_time": pa.array(t),
        "g_flux": (pa.array([[v] for v in flux], type=pa.list_(pa.float64())) if list_flux
                   else pa.array(flux, mask=flux_mask)),
        "bp_flux": pa.array(flux + 1.0),
        "transit_acq_flags": pa.array(acq),
        "transit_proc_flags": pa.array(proc, mask=proc_mask),
        "phot_ccd_proc_flags": pa.array([[int(a), 0] for a in acq], type=pa.list_(pa.int32())),
    }
    return pa.table(cols)


def write_parquet(table, path, row_group_size=7):
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


def parquet_bytes(table):
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=7)
    return buf.getvalue()


# ------------------------------------------------------------------ hold-out drop
def test_read_drop_holdout_counts_and_drops(tmp_path):
    tab = synth_table()
    p = write_parquet(tab, str(tmp_path / "a.parquet"))
    for cols in (None, ["g_obs_time", "g_flux"]):
        r = f3.read_drop_holdout(p, cols)
        assert r.n_rows == tab.num_rows == 45
        assert r.n_held_out == 15
        assert r.kept.num_rows == 30
        kept_ids = r.kept.column("source_id").to_numpy()
        assert not is_held_out(kept_ids).any()
        assert "source_id" in r.kept.column_names          # added when not requested
        assert SENTINEL not in r.kept.column("g_obs_time").to_numpy()
        f3.check_no_holdout(r.kept)
        assert r.decode_cpu_s >= 0 and r.holdout_cpu_s >= 0


def test_read_drop_holdout_all_held_and_bad_ids(tmp_path):
    p = write_parquet(synth_table(n_ok=0, n_held=2), str(tmp_path / "h.parquet"))
    r = f3.read_drop_holdout(p, ["g_obs_time", "g_flux", "transit_acq_flags", "transit_proc_flags"])
    assert (r.n_rows, r.n_held_out, r.kept.num_rows) == (10, 10, 0)
    f3.check_no_holdout(r.kept)
    red = f3.reduce_reference(r.kept)                  # zero kept rows: empty result, no error
    assert red["n_sources"] == 0
    assert all(len(red[k]) == 0 for k in ("source_id", "n_transits", "time_span", "g_flux_median",
                                          "g_flux_mad", "frac_flagged"))
    bad = pa.table({"source_id": pa.array([1, None], type=pa.int64()), "g_flux": [1.0, 2.0]})
    pq.write_table(bad, str(tmp_path / "b.parquet"))
    with pytest.raises(f3.DataError):
        f3.read_drop_holdout(str(tmp_path / "b.parquet"))
    neg = pa.table({"source_id": pa.array([-5], type=pa.int64())})
    pq.write_table(neg, str(tmp_path / "n.parquet"))
    with pytest.raises(ValueError):
        f3.read_drop_holdout(str(tmp_path / "n.parquet"))


def buffer_bytes(arr) -> bytes:
    """Every buffer behind an Arrow array: children, and dictionaries at any depth."""
    out = [b"".join(bytes(b) for b in arr.buffers() if b is not None)]
    t = arr.type
    if pa.types.is_dictionary(t):
        out.append(buffer_bytes(arr.dictionary))
    elif pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_map(t):
        out.append(buffer_bytes(arr.values))
    elif pa.types.is_struct(t):
        out += [buffer_bytes(arr.field(i)) for i in range(t.num_fields)]
    return b"".join(out)


def table_bytes(tab) -> bytes:
    return b"".join(buffer_bytes(ch) for col in tab.columns for ch in col.chunks)


def test_read_drop_holdout_decodes_dictionaries(tmp_path):
    """A dictionary whose values occur only in held-out rows does not survive the drop."""
    tab = synth_table(n_ok=3, n_held=2, n_tr=3, seed=5)
    sids = tab.column("source_id").to_numpy()
    held = is_held_out(sids)
    labels = ["HELDONLY" if h else "KEPT" for h in held]
    d = pa.dictionary(pa.int32(), pa.string())
    tab = tab.append_column("label", pa.array(labels).dictionary_encode())
    tab = tab.append_column("labels", pa.array([[x] for x in labels], type=pa.list_(d)))
    tab = tab.append_column("rec", pa.array([{"q": x} for x in labels], type=pa.struct([("q", d)])))
    p = write_parquet(tab, str(tmp_path / "d.parquet"))
    raw = pq.read_table(p)
    assert pa.types.is_dictionary(raw.schema.field("label").type)          # the file restores it
    assert b"HELDONLY" in table_bytes(raw.filter(pa.array(~held)))         # a bare filter leaks
    secrets = [b"HELDONLY", np.float64(SENTINEL).tobytes()] + [np.int64(s).tobytes() for s in sids[held]]
    for cols in (None, ["g_flux", "label", "labels", "rec"]):
        r = f3.read_drop_holdout(p, cols)
        assert (r.n_held_out, r.kept.num_rows) == (6, 9)
        assert r.kept.column("label").to_pylist() == ["KEPT"] * 9
        assert r.kept.column("labels").to_pylist() == [["KEPT"]] * 9
        assert not any("dictionary" in str(f.type) for f in r.kept.schema)
        kept = table_bytes(r.kept)
        assert not any(s in kept for s in secrets)


def test_check_no_holdout_guard():
    with pytest.raises(f3.HoldoutViolation):
        f3.check_no_holdout(synth_table(n_ok=2, n_held=1))
    f3.check_no_holdout(synth_table(n_ok=2, n_held=0))


# ------------------------------------------------------------- reference reduction
def brute_force(tab):
    sid = tab.column("source_id").to_numpy()
    t = tab.column("g_obs_time").to_numpy()
    fl = tab.column("g_flux")
    if pa.types.is_list(fl.type):
        flux = np.array([v[0] for v in fl.to_pylist()], float)
    else:
        flux = np.array([np.nan if v is None else v for v in fl.to_pylist()], float)
    acq = tab.column("transit_acq_flags").to_pylist()
    proc = tab.column("transit_proc_flags").to_pylist()
    out = {}
    for s in np.unique(sid):
        m = sid == s
        f = flux[m][np.isfinite(flux[m])]
        med = np.median(f) if f.size else np.nan
        mad = np.median(np.abs(f - med)) if f.size else np.nan
        fl_ = [bool(a) or bool(p) for a, p, k in zip(acq, proc, m) if k]
        out[int(s)] = (int(m.sum()), t[m].max() - t[m].min(), med, mad, np.mean(fl_))
    return out


@pytest.mark.parametrize("list_flux", [False, True])
def test_reduce_reference_matches_brute_force(list_flux):
    tab = synth_table(n_ok=9, n_held=0, n_tr=7, seed=3, list_flux=list_flux)
    red = f3.reduce_reference(tab)
    bf = brute_force(tab)
    assert red["n_sources"] == len(bf) == 9
    for i, s in enumerate(red["source_id"]):
        n, span, med, mad, frac = bf[int(s)]
        assert red["n_transits"][i] == n
        assert red["time_span"][i] == pytest.approx(span)
        assert red["g_flux_median"][i] == pytest.approx(med)
        assert red["g_flux_mad"][i] == pytest.approx(mad)
        assert red["frac_flagged"][i] == pytest.approx(frac)


def test_reduce_reference_edge_cases():
    tab = pa.table({"source_id": pa.array([5, 5, 9], type=pa.int64()),
                    "g_obs_time": [10.0, 12.5, 3.0],
                    "g_flux": pa.array([None, None, 4.0], type=pa.float64()),
                    "transit_acq_flags": pa.array([0, 0, 0], type=pa.int32()),
                    "transit_proc_flags": pa.array([None, 1, 0], type=pa.int32())})
    red = f3.reduce_reference(tab)
    assert red["source_id"].tolist() == [5, 9]
    assert red["n_transits"].tolist() == [2, 1]
    assert red["time_span"].tolist() == [2.5, 0.0]
    assert np.isnan(red["g_flux_median"][0]) and np.isnan(red["g_flux_mad"][0])
    assert red["g_flux_median"][1] == 4.0 and red["g_flux_mad"][1] == 0.0
    assert red["frac_flagged"].tolist() == [0.5, 0.0]


def test_sorted_groups_zero_groups():
    g, x, cnt, start = f3._sorted_groups(np.zeros(0, np.int64), np.zeros(0), 0)
    assert cnt.size == start.size == 0
    assert f3._group_median(x, cnt, start).size == 0


# ------------------------------------------------------------------------ listings
def test_parse_size_listing_formats():
    a = ("# header\n225906003  data/region=000/sector_001/EpochPhotometry_000_001_001.parquet\n"
         "95000 EpochPhotometry_A0121_002_003.parquet\ntotal 226001003\n")
    b = ("region=000/sector_001/EpochPhotometry_000_001_001.parquet\t225906003\n"
         "EpochPhotometry_A0121_002_003.parquet,95000\n")
    want = [("data/region=000/sector_001/EpochPhotometry_000_001_001.parquet", 225906003),
            ("data/region=A0121/sector_002/EpochPhotometry_A0121_002_003.parquet", 95000)]
    assert f3.parse_size_listing(a) == want == f3.parse_size_listing(b)
    with pytest.raises(f3.ListingError):
        f3.parse_size_listing("EpochPhotometry_000_001_001.parquet\n")
    with pytest.raises(f3.ListingError):
        f3.parse_size_listing("1 EpochPhotometry_000_001_001.parquet\n2 EpochPhotometry_000_001_001.parquet\n")
    with pytest.raises(f3.ListingError):
        f3.canonical_relpath("region=001/sector_001/EpochPhotometry_000_001_001.parquet")
    with pytest.raises(f3.ListingError):
        f3.check_listing(want, 3, 226001003, 0.001)
    with pytest.raises(f3.ListingError):
        f3.check_listing(want, 2, 300e6, 0.001)
    assert f3.check_listing(want, 2, 226.001e6, 0.001)["total_bytes"] == 226001003


def test_parse_md5_and_s3():
    md5 = "d41d8cd98f00b204e9800998ecf8427e  ./data/region=000/sector_001/EpochPhotometry_000_001_001.parquet\n"
    assert f3.parse_md5_listing(md5) == {"EpochPhotometry_000_001_001.parquet": "d41d8cd98f00b204e9800998ecf8427e"}
    xml = (b'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
           b"<IsTruncated>true</IsTruncated>"
           b"<Contents><Key>P/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet</Key><Size>12</Size></Contents>"
           b"<Contents><Key>P/data/_SUCCESS</Key><Size>0</Size></Contents></ListBucketResult>")
    files, trunc, nxt = f3.parse_s3_listing(xml, "P/data/")
    assert files == [("data/region=000/sector_001/EpochPhotometry_000_001_001.parquet", 12)]
    assert trunc and nxt == "P/data/_SUCCESS"


# ------------------------------------------------------------------------- sampler
def fake_listing(n=200, seed=1):
    rng = np.random.default_rng(seed)
    return sorted((f"data/region={r:03d}/sector_001/EpochPhotometry_{r:03d}_001_001.parquet",
                   int(rng.integers(95_000, 245_000_000))) for r in range(n))


def test_sampler_strata_reproducible_and_disjoint():
    files = fake_listing()
    strata = f3.size_strata(files, 8)
    assert np.bincount(strata).tolist() == [25] * 8
    sizes = np.array([b for _, b in files])
    assert all(sizes[strata == s].max() <= sizes[strata == s + 1].min() for s in range(7))
    b0 = f3.sample_batch(files, strata, 40, 20261223, 0)
    assert b0 == f3.sample_batch(files, strata, 40, 20261223, 0)
    assert len(b0) == 40 and len({x["relpath"] for x in b0}) == 40
    assert np.bincount([x["stratum"] for x in b0]).tolist() == [5] * 8
    assert all(x["listed_bytes"] == dict(files)[x["relpath"]] for x in b0)
    b1 = f3.sample_batch(files, strata, 40, 20261223, 1, exclude={x["relpath"] for x in b0})
    assert not {x["relpath"] for x in b0} & {x["relpath"] for x in b1}
    assert f3.sample_batch(files, strata, 40, 20261224, 0) != b0
    odd = f3.sample_batch(files, strata, 11, 5, 0)
    assert np.bincount([x["stratum"] for x in odd], minlength=8).tolist() == [2, 2, 2, 1, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        f3.sample_batch(files[::-1], strata, 40, 1, 0)


def test_list_sha256_order_free():
    paths = ["b", "a", "c"]
    want = hashlib.sha256(b"a\nb\nc\n").hexdigest()
    assert f3.list_sha256(paths) == want == f3.list_sha256(sorted(paths))


# -------------------------------------------------------------- per-row metrics
def test_window_rates_split():
    w = f3.window_rates([(0.0, 10.0, 10**9), (895.0, 905.0, 2 * 10**9)], 900.0)
    assert len(w) == 2
    assert w[0]["download_s"] == pytest.approx(15.0) and w[0]["bytes"] == 2 * 10**9
    assert w[0]["mb_per_s_downloading"] == pytest.approx(2000 / 15, abs=1e-3)
    assert w[1]["download_s"] == pytest.approx(5.0) and w[1]["bytes"] == 10**9
    assert w[1]["end_s"] == 905.0 and w[1]["mb_per_s_wall"] == pytest.approx(200.0)
    assert f3.window_rates([], 900) == []


def test_rate_trend_first_vs_last():
    iv = [(0.0, 300.0, 300 * 10**8), (300.0, 600.0, 300 * 5 * 10**7), (600.0, 700.0, 10**9)]
    w = f3.window_rates(iv, 300.0)
    t = f3.rate_trend(w, 300.0)
    assert t["basis"] == "complete windows"                   # partial third window not used
    assert (t["first_window"], t["last_window"]) == (0, 1)
    assert t["first_mb_per_s_downloading"] == pytest.approx(100.0)
    assert t["ratio_last_to_first"] == pytest.approx(0.5)
    t1 = f3.rate_trend(f3.window_rates([(0.0, 100.0, 10**9)], 300.0), 300.0)
    assert t1["ratio_last_to_first"] is None


def test_per_row_metrics_and_extrapolation():
    rows = [dict(rows=100, kept_rows=80, bytes=1000, decode_subset_cpu_s=1.0, decode_full_cpu_s=2.0,
                 holdout_cpu_s=0.1, reduce_wall_s=0.8, reduce_cpu_s=0.4, download_s=2.0,
                 mb_per_s=0.0005, rss_before_reduce_mb=40.0, peak_rss_reduce_mb=50.0,
                 rss_before_full_mb=45.0, peak_rss_full_mb=90.0),
            dict(rows=300, kept_rows=0, bytes=3000, decode_subset_cpu_s=1.0, decode_full_cpu_s=4.0,
                 holdout_cpu_s=0.3, reduce_wall_s=0.0, reduce_cpu_s=0.0, download_s=2.0,
                 mb_per_s=0.0015, rss_before_reduce_mb=40.0, peak_rss_reduce_mb=70.0,
                 rss_before_full_mb=50.0, peak_rss_full_mb=150.0)]
    m = f3.per_row_metrics(rows)
    assert m["rows_per_byte"] == pytest.approx(0.1)
    assert m["decode_subset_cpu_s_per_row"] == pytest.approx(2.0 / 400)
    assert m["decode_full_cpu_s_per_row"] == pytest.approx(6.0 / 400)
    assert m["reduce_wall_s_per_kept_row"] == pytest.approx(0.8 / 80)
    assert m["reduce_wall_s_per_kept_row_by_file"]["n"] == 1        # file without kept rows skipped
    assert m["rows_per_file"]["median"] == 200 and m["peak_rss_reduce_mb"]["max"] == 70.0
    assert m["peak_rss_full_decode_mb"]["max"] == 150.0
    assert m["peak_rss_reduce_increase_mb"]["max"] == 30.0
    assert m["peak_rss_full_decode_increase_mb"]["max"] == 100.0
    x = f3.extrapolate(m, 1e6, 10, 1e5, 4)
    assert x["estimated_total_rows_from_rows_per_byte"] == pytest.approx(1e5)
    assert x["download_hours_extrapolated_at_measured_rate"] == pytest.approx(4.0 / 4000 * 1e6 / 3600)
    assert "EXTRAPOLATION" in x["_download_note"] and "download_hours" not in x
    assert x["decode_full_cpu_hours"] == pytest.approx(6.0 / 400 * 1e5 / 3600)


def test_peak_rss_positive():
    with f3.PeakRSS() as pk:
        a = np.ones(25_000_000)                    # 200 MB, touched
        a += 1.0
        import time as _t
        _t.sleep(0.3)
        del a
    assert pk.method in ("vmhwm_reset", "poll")
    assert isinstance(pk.peak_bytes, int) and pk.peak_bytes > 0
    assert pk.before_bytes > 0 and pk.peak_bytes - pk.before_bytes > 100 * 2**20


# ------------------------------------------------------------- run loop, no network
class FakeResp:
    def __init__(self, body, headers):
        self._b = io.BytesIO(body)
        self.status = 200
        self.headers = headers

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class BrokenResp(FakeResp):
    """Delivers the first ``n_ok`` bytes, then the connection breaks."""

    def __init__(self, body, headers, n_ok):
        super().__init__(body[:n_ok], headers)

    def read(self, n=-1):
        b = self._b.read(n)
        if not b:
            raise ConnectionResetError("connection reset by peer")
        return b


class IncompleteResp(FakeResp):
    """Delivers the first ``n_ok`` bytes, then a read raises http.client.IncompleteRead
    carrying ``tail`` further bytes as its partial data (as a chunked response does)."""

    def __init__(self, body, headers, n_ok, tail=7):
        super().__init__(body[:n_ok], headers)
        self.tail = tail

    def read(self, n=-1):
        b = self._b.read(n)
        if not b:
            raise http.client.IncompleteRead(b"y" * self.tail, 100)
        return b


def make_opener(routes, calls, cwds=None):
    def opener(req, timeout=None):
        url = req.full_url
        calls.append(url)
        if cwds is not None:
            cwds.append(os.getcwd())
        r = routes[url]
        if isinstance(r, list):              # successive answers
            r = r.pop(0) if len(r) > 1 else r[0]
        if isinstance(r, int):
            raise urllib.error.HTTPError(url, r, "err", {}, None)
        if isinstance(r, BaseException):
            raise r
        if isinstance(r, tuple):             # ("partial" | "incomplete", body): breaks after half
            kind, body = r
            cls = BrokenResp if kind == "partial" else IncompleteResp
            return cls(body, {"Content-Length": str(len(body))}, len(body) // 2)
        return FakeResp(r, {"Content-Length": str(len(r)), "Last-Modified": "Tue, 24 Nov 2026 16:11:29 GMT"})
    return opener


def rel_of(k):
    return f"data/region={k:03d}/sector_001/EpochPhotometry_{k:03d}_001_001.parquet"


def fake_run(tmp_path, bodies, *, md5_override=None, route_override=None, run_cfg=None,
             n_files=4, n_strata=2, wrap=None, extra_routes=None):
    """Run F3Run on a fake archive holding ``bodies``; returns (summary, out, rels, logs, cwds).
    ``wrap(opener)`` may replace the fake opener; ``extra_routes`` override any URL."""
    rels = [rel_of(k) for k in range(len(bodies))]
    listing = "".join(f"{len(b)} {r}\n" for b, r in zip(bodies, rels))
    md5s = [hashlib.md5(b).hexdigest() for b in bodies]
    for k, v in (md5_override or {}).items():
        md5s[k] = v
    md5 = "".join(f"{m}  {r}\n" for m, r in zip(md5s, rels))
    base = "https://x.test/EP/"
    routes = {base + "_data_file_sizes.txt": listing.encode(), base + "_MD5SUM.txt": md5.encode()}
    for b, r in zip(bodies, rels):
        routes[base + r] = b
    for k, v in (route_override or {}).items():
        routes[base + rels[k]] = v
    routes.update(extra_routes or {})
    cfg = run_config(len(bodies))
    cfg["sample"].update(n_files=n_files, n_strata=n_strata)
    cfg["run"].update(run_cfg or {})
    cfg["archive"].update(expected_files=len(bodies), expected_total_bytes=float(sum(map(len, bodies))))
    out, scratch = tmp_path / "out", tmp_path / "scratch"
    logs, cwds = [], []
    opener = make_opener(routes, [], cwds)
    summ = F3Run(cfg, str(out), scratch=str(scratch), opener=wrap(opener) if wrap else opener,
                 sleep=lambda s: None, log=logs.append).run()
    return summ, out, rels, logs, cwds


def read_files_csv(out):
    with open(out / "f3_files.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def assert_no_leak(out, logs, tables):
    """No source id and no flux/time value of any source in any output file or log line."""
    ids = {str(int(s)) for t in tables for s in np.unique(t.column("source_id").to_numpy())}
    text = "\n".join(p.read_text(encoding="utf-8") for p in out.iterdir()) + "\n".join(logs)
    assert not any(i in text for i in ids)
    assert "7770000000" not in text and "7.77e" not in text.lower()
    for t in tables:
        if "g_flux" in t.column_names and pa.types.is_floating(t.column("g_flux").type):
            vals = [v for v in t.column("g_flux").to_pylist() if v is not None]
            assert not any(repr(v) in text for v in vals)


def run_config(n_files):
    with open(os.path.join(ROOT, "experiments", "F3", "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["archive"].update(base_url="https://x.test/EP/", s3_list_url="https://s3.test/")
    cfg["sample"].update(n_files=4, n_strata=2)
    cfg["run"].update(max_files=n_files, backoff_s=0, retries=1)
    assert "min_wall_span_s" not in cfg["run"] and "min_download_s" not in cfg["run"]   # no pacing
    return cfg


def test_run_end_to_end_fake_network(tmp_path):
    tables = [synth_table(n_ok=4 + k, n_held=2, n_tr=4, seed=10 + k) for k in range(6)]
    bodies = [parquet_bytes(t) for t in tables]
    cwd0 = os.getcwd()
    summ, out, rels, logs, cwds = fake_run(
        tmp_path, bodies, md5_override={2: "0" * 32},               # file 2: checksum error
        route_override={3: [500, bodies[3]],                        # file 3: one retry
                        4: [500]})                                  # file 4: fails for good

    assert summ["status"] == "done" and summ["stop_reason"] == "max_files reached"
    assert summ["files_attempted"] == 6 and summ["files_ok"] == 4 and summ["files_failed"] == 2
    assert summ["errors_by_stage"] == {"verify": 1, "download_attempt": 2, "download": 1}
    assert summ["files_failed_by_status"] == {"error:verify:DataError": 1,
                                              "error:download:HTTPError": 1}
    by_rel = {r["relpath"]: r for r in read_files_csv(out)}
    assert set(by_rel) == set(rels)                                 # failed files keep a line
    for k in (0, 1, 3, 5):
        r = by_rel[rels[k]]
        assert r["status"] == "ok"
        assert int(r["rows"]) == tables[k].num_rows
        assert int(r["held_out_rows"]) == 8
        assert int(r["kept_rows"]) == tables[k].num_rows - 8
        assert int(r["kept_sources"]) == 4 + k
        assert r["sha256"] == hashlib.sha256(bodies[k]).hexdigest()
        assert float(r["peak_rss_reduce_mb"]) > 0 and float(r["peak_rss_full_mb"]) > 0
        assert float(r["decode_full_cpu_s"]) >= 0
    assert by_rel[rels[3]]["attempts"] == "2"
    v = by_rel[rels[2]]                                             # verify error: timings kept
    assert v["status"] == "error:verify:DataError" and float(v["download_s"]) >= 0
    assert v["sha256"] == hashlib.sha256(bodies[2]).hexdigest() and v["rows"] == ""
    d = by_rel[rels[4]]
    assert d["status"] == "error:download:HTTPError" and d["attempts"] == "2"
    assert summ["held_out_rows_total"] == 32
    assert summ["batches"][0]["n"] == 4 and len(summ["batches"]) == 2
    dl = summ["download"]
    assert "CONTINUOUS" in dl["measurement"] and "NOT the sustained" in dl["measurement"]
    assert dl["window_s"] == 300 and "trend_first_vs_last_window" in dl
    assert dl["bytes_received_total"] >= sum(len(bodies[k]) for k in (0, 1, 2, 3, 5))
    assert "download_hours_extrapolated_at_measured_rate" in summ["extrapolation"]
    assert summ["metrics_all"]["peak_rss_reduce_mb"]["n"] == 4
    assert summ["metrics_all"]["peak_rss_full_decode_mb"]["n"] == 4
    with open(out / "f3_manifest.tsv", encoding="utf-8") as f:
        man = f.read().splitlines()
    assert man[0].split("\t")[:4] == ["url", "bytes", "last_modified", "sha256"]
    assert len(man) == 1 + 2 + 5                                    # listings + 5 downloads
    assert not (tmp_path / "scratch").exists()
    # working directory: the scratch folder during the run, restored afterwards
    assert cwds and all(os.path.normcase(c) == os.path.normcase(str(tmp_path / "scratch")) for c in cwds)
    assert os.getcwd() == cwd0
    assert summ["process"]["core_dumps"]
    assert_no_leak(out, logs, tables)
    assert set(os.listdir(out)) == {"f3_files.csv", "f3_errors.csv", "f3_manifest.tsv",
                                    "f3_batches.json", "f3_summary.json"}


def test_run_error_paths_no_leak_and_zero_kept(tmp_path):
    """Decode and reduce errors keep the measurements taken so far, carry no row value into
    any output, and a file whose rows are all held out is reduced to an empty result."""
    good = synth_table(n_ok=5, n_held=2, n_tr=4, seed=20)
    all_held = synth_table(n_ok=0, n_held=3, n_tr=4, seed=21)
    no_flux = synth_table(n_ok=4, n_held=2, n_tr=4, seed=22).drop(["g_flux"])
    t = synth_table(n_ok=4, n_held=2, n_tr=4, seed=23)
    sids = t.column("source_id").to_numpy()
    str_flux = t.set_column(t.column_names.index("g_flux"), "g_flux",
                            pa.array([f"x{int(s)}" for s in sids]))   # cast error quotes the value
    tables = [good, all_held, no_flux, str_flux]
    bodies = [parquet_bytes(x) for x in tables] + [b"PAR1 not a parquet file at all PAR1"]
    summ, out, rels, logs, _ = fake_run(tmp_path, bodies, n_files=5, n_strata=1)

    assert summ["status"] == "done" and summ["files_attempted"] == 5
    by_rel = {r["relpath"]: r for r in read_files_csv(out)}
    assert by_rel[rels[0]]["status"] == "ok"
    z = by_rel[rels[1]]
    assert z["status"] == "ok" and z["kept_rows"] == "0" and z["kept_sources"] == "0"
    assert z["held_out_rows"] == z["rows"] == "12"
    assert by_rel[rels[2]]["status"].startswith("error:decode:")
    r = by_rel[rels[3]]
    assert r["status"].startswith("error:reduce:")
    assert float(r["decode_subset_cpu_s"]) >= 0 and r["rows"] == "24"   # decode timings kept
    assert r["reduce_cpu_s"] == "" and r["peak_rss_reduce_mb"] == ""
    assert by_rel[rels[4]]["status"].startswith("error:decode:")
    assert summ["errors_by_stage"] == {"decode": 2, "reduce": 1}
    with open(out / "f3_errors.csv", encoding="utf-8") as f:
        errs = {e["relpath"]: e for e in csv.DictReader(f)}
    assert list(errs[rels[3]]) == ["utc", "seq", "stage", "relpath", "url", "error"]
    assert errs[rels[3]]["stage"] == "reduce" and errs[rels[3]]["error"]
    assert_no_leak(out, logs, tables)
    text = "\n".join(p.read_text(encoding="utf-8") for p in out.iterdir()) + "\n".join(logs)
    assert not any(f"x{int(s)}" in text for s in sids)


def test_run_fail_fast(tmp_path):
    tables = [synth_table(n_ok=2, n_held=1, n_tr=3, seed=30 + k) for k in range(8)]
    bodies = [parquet_bytes(t) for t in tables]
    summ, out, rels, _, _ = fake_run(tmp_path, bodies, route_override={k: [500] for k in range(8)},
                                     run_cfg={"retries": 0}, n_files=8)
    assert summ["status"] == "aborted: fail-fast"
    assert summ["stop_reason"] == "fail-fast: 5 consecutive file errors"
    assert summ["files_attempted"] == 5 and summ["files_failed"] == 5
    assert len(read_files_csv(out)) == 5


def file_sequence(pattern):
    """Opener wrapper: the n-th bulk-file request fails with HTTP 500 if pattern[n] == 'F'
    (listings pass), whatever file the sampler put in that place."""
    seq = list(pattern)

    def wrap(opener):
        def op(req, timeout=None):
            if req.full_url.endswith(".parquet") and seq.pop(0) == "F":
                raise urllib.error.HTTPError(req.full_url, 500, "err", {}, None)
            return opener(req, timeout=timeout)
        return op
    return wrap


@pytest.mark.parametrize("pattern, status, attempted, failed", [
    ("SFFFSSSS", "aborted: fail-fast", 4, 3),     # errors equal to the threshold stop the run
    ("FFSFFSFF", "done", 8, 6),                   # one success in between resets the counter
])
def test_run_fail_fast_threshold_and_reset(tmp_path, pattern, status, attempted, failed):
    tables = [synth_table(n_ok=2, n_held=1, n_tr=3, seed=40 + k) for k in range(8)]
    bodies = [parquet_bytes(t) for t in tables]
    summ, out, _, _, _ = fake_run(tmp_path, bodies, wrap=file_sequence(pattern), n_files=8,
                                  run_cfg={"retries": 0, "max_consecutive_file_errors": 3})
    assert summ["status"] == status
    assert (summ["files_attempted"], summ["files_failed"]) == (attempted, failed)
    assert [r["status"] == "ok" for r in read_files_csv(out)] == [c == "S" for c in pattern[:attempted]]
    if status == "done":
        assert summ["stop_reason"] == "max_files reached" and summ["consecutive_file_errors_at_end"] == 2
    else:
        assert summ["stop_reason"] == "fail-fast: 3 consecutive file errors"


def test_run_errors_carry_no_exception_message(tmp_path, monkeypatch):
    """Errors of every stage are recorded by stage and type; a message (here holding a
    sentinel and a held-out source id) never reaches an output file or the log."""
    tables = [synth_table(n_ok=3, n_held=2, n_tr=3, seed=60 + k) for k in range(3)]
    bodies = [parquet_bytes(t) for t in tables]
    held_id = int(HELD_CELLS[0] * SHIFT + 500)
    secret = f"SECRETMSG x'{held_id}' \"{SENTINEL}\""

    def boom(*a, **k):
        raise ValueError(secret)
    monkeypatch.setattr(f3, "reduce_reference", boom)
    summ, out, rels, logs, _ = fake_run(
        tmp_path, bodies, n_files=3, n_strata=1, route_override={0: [OSError(secret)]},
        extra_routes={"https://x.test/EP/_MD5SUM.txt": RuntimeError(secret)})
    assert summ["errors_by_stage"] == {"md5_listing": 1, "download_attempt": 1, "download": 1,
                                       "reduce": 2}
    assert summ["files_failed_by_status"] == {"error:download:OSError": 1,
                                              "error:reduce:ValueError": 2}
    with open(out / "f3_errors.csv", encoding="utf-8") as f:
        errs = list(csv.DictReader(f))
    assert {e["error"] for e in errs} == {"RuntimeError", "OSError", "ValueError"}
    text = "\n".join(p.read_text(encoding="utf-8") for p in out.iterdir()) + "\n".join(logs)
    assert "SECRETMSG" not in text and str(held_id) not in text
    assert_no_leak(out, logs, tables)


def test_run_byte_cap_counts_failed_attempts(tmp_path):
    tables = [synth_table(n_ok=6, n_held=2, n_tr=5, seed=50 + k) for k in range(6)]
    bodies = [parquet_bytes(t) for t in tables]
    listing_bytes = sum(len(f"{len(b)} {rel_of(k)}\n") for k, b in enumerate(bodies))
    md5_bytes = sum(len(f"{'0' * 32}  {rel_of(k)}\n") for k in range(len(bodies)))
    cap = listing_bytes + md5_bytes + int(2.6 * max(map(len, bodies)))
    summ, out, rels, _, _ = fake_run(
        tmp_path, bodies, route_override={k: [("partial", b), b] for k, b in enumerate(bodies)},
        run_cfg={"max_total_bytes": cap, "chunk_bytes": 256}, n_files=6)
    dl = summ["download"]
    assert summ["status"] == "done" and summ["stop_reason"] == "max_total_bytes reached"
    assert dl["max_total_bytes_reached"] and dl["bytes_received_total"] <= cap
    assert 1 <= summ["files_attempted"] < 6
    rows = read_files_csv(out)
    failed = sum(int(r["failed_attempt_bytes"]) for r in rows)
    ok = sum(int(r["bytes"]) for r in rows if r["status"] == "ok")
    assert failed > 0 and dl["failed_attempt_bytes_total"] == failed
    assert dl["bytes_received_total"] == listing_bytes + md5_bytes + ok + failed


def test_run_incomplete_read_counted_and_run_continues(tmp_path):
    """An IncompleteRead after N bytes: at least N and at most N plus one chunk are counted per
    attempt (a failed read is charged as a full chunk), the file is
    recorded as an error after its retries, and the run goes on with the other files."""
    tables = [synth_table(n_ok=3, n_held=1, n_tr=3, seed=70 + k) for k in range(4)]
    bodies = [parquet_bytes(t) for t in tables]
    summ, out, rels, logs, _ = fake_run(
        tmp_path, bodies, route_override={1: [("incomplete", bodies[1])]},
        run_cfg={"chunk_bytes": 100, "retries": 1}, n_files=4, n_strata=1)
    assert summ["status"] == "done" and summ["files_attempted"] == 4 and summ["files_ok"] == 3
    by_rel = {r["relpath"]: r for r in read_files_csv(out)}
    bad = by_rel[rels[1]]
    per_attempt = len(bodies[1]) // 2 + 7
    assert bad["status"] == "error:download:IncompleteRead" and bad["attempts"] == "2"
    fb = int(bad["failed_attempt_bytes"])
    assert 2 * per_attempt <= fb <= 2 * (per_attempt + 100)
    assert summ["errors_by_stage"] == {"download_attempt": 1, "download": 1}
    dl = summ["download"]
    listings = sum(len(f"{len(b)} {rel_of(k)}\n") + len(f"{'0' * 32}  {rel_of(k)}\n")
                   for k, b in enumerate(bodies))
    ok = sum(len(b) for k, b in enumerate(bodies) if k != 1)
    assert dl["failed_attempt_bytes_total"] == fb
    assert dl["bytes_received_total"] == listings + ok + fb
    assert not any(n.endswith(".parquet") for n in os.listdir(out))
    assert_no_leak(out, logs, tables)


def test_transfer_stops_one_chunk_before_cap(tmp_path):
    from lastlightout.f3run import ByteCapReached
    cfg = run_config(1)
    cfg["run"].update(chunk_bytes=300, max_total_bytes=1000)
    body = b"x" * 1000
    routes = {"https://x.test/a": body, "https://x.test/b": ("partial", body)}
    run = F3Run(cfg, str(tmp_path / "o"), scratch=str(tmp_path / "s"), opener=make_opener(routes, []),
                log=lambda s: None)
    with pytest.raises(ByteCapReached):
        run.download("https://x.test/a", str(tmp_path / "a"))
    assert run.bytes_received == 900 and run.cap_reached          # 3 reads; a 4th could cross 1000
    assert not (tmp_path / "a").exists()
    run.bytes_received = 0
    with pytest.raises(ConnectionResetError):                    # a foreign read error passes through
        run.download("https://x.test/b", str(tmp_path / "b"))
    assert 500 <= run.bytes_received <= 500 + 300 and not (tmp_path / "b").exists()


def test_disable_core_dumps():
    from lastlightout.f3run import disable_core_dumps
    s = disable_core_dumps()
    try:
        import resource
    except ImportError:
        assert s.startswith("unavailable")
        return
    assert s.startswith("disabled")
    assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)


def test_run_aborts_on_bad_listing(tmp_path):
    base = "https://x.test/EP/"
    routes = {base + "_data_file_sizes.txt": b"12 EpochPhotometry_000_001_001.parquet\n",
              "https://s3.test/?prefix=Gaia%2Fgdr4%2FPhotometry%2FEpochPhotometry%2Fdata%2F": 404}
    cfg = run_config(1)
    summ = F3Run(cfg, str(tmp_path / "o"), scratch=str(tmp_path / "s"), opener=make_opener(routes, []),
                 sleep=lambda s: None, log=lambda s: None).run()
    assert summ["status"].startswith("aborted") and summ["files_attempted"] == 0
    assert summ["errors_by_stage"]["listing"] == 1 and summ["errors_by_stage"]["run"] == 1


def test_scratch_inside_output_refused(tmp_path):
    with pytest.raises(ValueError):
        F3Run(run_config(1), str(tmp_path / "o"), scratch=str(tmp_path / "o" / "s"))


# ------------------------------------------------------------------ kernel bundle
def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def built_kernel(tmp_path, name):
    build = _load(os.path.join(ROOT, "kaggle", "f3", "build.py"), "f3_build")
    path = build.build(str(tmp_path / "dist"))
    return _load(path, name)


def test_kernel_bundle_byte_identical(tmp_path):
    k = built_kernel(tmp_path, "f3_kernel")
    assert set(os.listdir(tmp_path / "dist")) == {"f3_throughput.py", "kernel-metadata.json"}
    src = os.path.join(ROOT, "src", "lastlightout")
    blob = subprocess.run(["git", "-C", ROOT, "show", "HEAD:src/lastlightout/holdout.py"],
                          capture_output=True, check=True).stdout
    assert k.HOLDOUT_SHA256 == hashlib.sha256(blob).hexdigest()       # the committed module
    with open(os.path.join(src, "holdout.py"), "rb") as f:
        assert f.read() == blob
    assert set(k.BUNDLE) == {"__init__.py", "holdout.py", "archive.py", "f3.py", "f3run.py"}
    for name, (sha, b64) in k.BUNDLE.items():
        with open(os.path.join(src, name), "rb") as f:
            assert base64.b64decode(b64) == f.read()
    with open(os.path.join(ROOT, "experiments", "F3", "config.json"), "rb") as f:
        raw = f.read()
    assert k.CONFIG_SHA256 == hashlib.sha256(raw).hexdigest()
    assert k.load_bundled_config()["sample"] == json.loads(raw)["sample"]
    meta = json.load(open(os.path.join(ROOT, "kaggle", "f3", "kernel-metadata.json")))
    assert meta["id"] == "pavoras/lastlightout-f3-throughput" and meta["code_file"] == "f3_throughput.py"
    assert meta["enable_internet"] and meta["is_private"] and not meta["enable_gpu"]


def test_build_refuses_holdout_differing_from_head(tmp_path, monkeypatch):
    build = _load(os.path.join(ROOT, "kaggle", "f3", "build.py"), "f3_build_refuse")
    real = build.head_blob(build.HOLDOUT_REL)
    monkeypatch.setattr(build, "head_blob", lambda rel: real + b"# edited after the commit\n")
    with pytest.raises(RuntimeError, match="differs from HEAD"):
        build.build(str(tmp_path / "dist"))
    assert not (tmp_path / "dist").exists()                       # nothing written

    def no_git(rel):
        raise RuntimeError("cannot read with git")
    monkeypatch.setattr(build, "head_blob", no_git)
    with pytest.raises(RuntimeError):
        build.build(str(tmp_path / "dist2"))


def test_kernel_template_refuses_unbundled():
    t = _load(os.path.join(ROOT, "kaggle", "f3", "f3_throughput.py"), "f3_template")
    assert t.BUNDLE == {} and t.HOLDOUT_SHA256 == ""          # template stays unbundled in git
    with pytest.raises(RuntimeError, match="unbundled"):
        t.install_bundle("unused")


def test_kernel_install_checks(tmp_path, monkeypatch):
    k = built_kernel(tmp_path, "f3_kernel2")
    with pytest.raises(RuntimeError):            # package already imported in this process
        k.install_bundle(str(tmp_path / "a"))
    for name in [m for m in sys.modules if m == "lastlightout" or m.startswith("lastlightout.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    root = str(tmp_path / "ok")
    shas = k.install_bundle(root)
    k.check_imported_holdout(root)               # imported from root, sha256 as expected
    assert shas["holdout.py"] == k.HOLDOUT_SHA256
    with pytest.raises(RuntimeError, match="unexpected place"):
        k.check_imported_holdout(str(tmp_path / "elsewhere"))
    with open(os.path.join(root, "lastlightout", "holdout.py"), "ab") as f:
        f.write(b"\n# tampered after install\n")
    with pytest.raises(RuntimeError, match="does not match HOLDOUT_SHA256"):
        k.check_imported_holdout(root)           # mismatch aborts before any run
    for name in [m for m in sys.modules if m == "lastlightout" or m.startswith("lastlightout.")]:
        monkeypatch.delitem(sys.modules, name)
    sha, b64 = k.BUNDLE["holdout.py"]
    bad = base64.b64encode(base64.b64decode(b64) + b"\n# x\n").decode()
    monkeypatch.setitem(k.BUNDLE, "holdout.py", (sha, bad))
    with pytest.raises(RuntimeError, match="sha256"):
        k.install_bundle(str(tmp_path / "b"))
    monkeypatch.setitem(k.BUNDLE, "holdout.py", (sha, b64))
    monkeypatch.setattr(k, "HOLDOUT_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="hold-out"):
        k.install_bundle(str(tmp_path / "c"))
