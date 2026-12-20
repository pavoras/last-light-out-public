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
    g = fs.make_grid(5, 6, 5, seed=1)
    assert len(g) == 150
    assert (g.groupby(["beta_band", "lon_bin"]).size() == 5).all()
    assert (g.hemisphere == "N").sum() == 75
    edges = fs.beta_band_edges(5)
    ab = g.ecl_lat.abs().to_numpy()
    assert ((ab >= edges[g.beta_band]) & (ab <= edges[g.beta_band + 1])).all()
    assert ((g.ecl_lon >= g.lon_bin * 60) & (g.ecl_lon <= (g.lon_bin + 1) * 60)).all()
    assert g.equals(fs.make_grid(5, 6, 5, seed=1))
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


def fake_cone(n, rng):
    import pandas as pd
    cells = rng.integers(0, 786432, size=n)
    sid = cells * SHIFT + rng.integers(0, SHIFT, size=n)
    return pd.DataFrame({"source_id": sid.astype(np.int64),
                         "phot_g_mean_mag": rng.uniform(8, 20.5, size=n),
                         "random_index": np.arange(n)})


def test_pick_position_excludes_held_out():
    _need("pandas")
    rng = np.random.default_rng(0)
    cone = fake_cone(2000, rng)
    picked, c = fs.pick_position(cone, [15, 17, 19, 20.5], 20, np.random.default_rng(1))
    assert len(picked) == 20 and c["n_cone"] == 2000
    assert not is_held_out(picked.source_id.to_numpy()).any()
    assert c["n_held_out"] == int(is_held_out(cone.source_id.to_numpy()).sum())
    assert picked.mag_bin.value_counts().to_dict() == {0: 5, 1: 5, 2: 5, 3: 5}


def test_select_run_with_fake_tap(tmp_path):
    pd = _need("pandas", "astropy", "pyarrow")
    cfg = load_cfg()
    cfg["select"]["n_per_cell"] = 1                   # 30 positions
    import f1_select
    rng = np.random.default_rng(5)
    issued = []

    def fake_query(q):
        issued.append(q)
        if q.startswith("SELECT COUNT"):
            return archive.Response("POST tap " + q, 200, b"n\n123456\n", {})
        n = 50_000 if len(issued) == 1 else int(rng.integers(30, 400))
        buf = io.StringIO()
        fake_cone(n, rng).to_csv(buf, index=False)
        return archive.Response("POST tap " + q, 200, buf.getvalue().encode(), {"Last-Modified": ""})

    out = str(tmp_path / "sel")
    res = f1_select.run(out, cfg, query_fn=fake_query)
    src = pd.read_parquet(os.path.join(out, "sources.parquet"))
    assert list(src.columns) == ["source_id", "pos_id", "beta_band", "lon_bin", "hemisphere",
                                 "mag_bin", "G", "n_cone", "density_deg2", "capped"]
    assert not is_held_out(src.source_id.to_numpy()).any()
    assert src[src.pos_id == 0].n_cone.iloc[0] == 123456 and src[src.pos_id == 0].capped.all()
    assert len(issued) == 31
    assert "ORDER BY random_index" in issued[0] and "phot_g_mean_mag <= 20.5" in issued[0]
    man = open(os.path.join(out, "MANIFEST.tsv")).read().splitlines()
    assert len(man) == 32
    # report prints counts and the hash only: no source id, no magnitude value
    buf = io.StringIO()
    with redirect_stdout(buf):
        f1_select.report(res, cfg)
    text = buf.getvalue()
    assert res["sha"] in text
    for s in src.source_id:
        assert str(s) not in text
    assert not re.search(r"\b\d{1,2}\.\d{3,}\b", text)        # no magnitude-like values
    # rerun uses the cached responses: no new queries
    issued.clear()
    f1_select.run(out, cfg, query_fn=fake_query)
    assert issued == []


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
