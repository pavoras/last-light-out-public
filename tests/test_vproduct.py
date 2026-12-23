"""Tests of the reduced visit-level product V (S2/S3 spec section 1, tests of section 6)."""
import copy
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from samplenames import shard, stem  # noqa: E402
from lastlightout import kernels as K  # noqa: E402
from lastlightout import synth  # noqa: E402
from lastlightout import vproduct as VP  # noqa: E402
from lastlightout import vref  # noqa: E402
from lastlightout.detmath import A_MAG  # noqa: E402

CFG = VP.load_config()
CELL = int(synth.open_cells(1)[0])
HELD_CELL = 7                                   # held out (test_holdout)


def sid_of(cell, sub=0, low=1):
    return (int(cell) << 43) | (int(sub) << 39) | int(low)


def mk_rows(srcs):
    """srcs: list of dicts with sid, t (n,), f (3, n), e (3, n), optional flags (4, n)."""
    sid, t, f, e, fl = [], [], [], [], []
    for s in srcs:
        n = len(s["t"])
        sid.append(np.full(n, s["sid"], np.int64))
        t.append(np.asarray(s["t"], np.float64))
        f.append(np.asarray(s["f"], np.float32).reshape(3, n))
        e.append(np.asarray(s["e"], np.float32).reshape(3, n))
        fl.append(np.asarray(s.get("flags", np.zeros((4, n))), np.int32).reshape(4, n))
    t = np.concatenate(t)
    tb = np.stack([t, t, t])
    return VP.Rows(np.concatenate(sid), np.arange(t.size, dtype=np.int64) + 1, t, tb,
                   np.concatenate(f, axis=1), np.concatenate(e, axis=1), np.concatenate(fl, axis=1))


def one_source(t, f=1000.0, e=10.0, sid=None):
    n = len(t)
    return {"sid": sid or sid_of(CELL), "t": t, "f": np.full((3, n), f), "e": np.full((3, n), e)}


def encode_rows(rows, cfg=CFG):
    rows = VP.sort_rows(rows)
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    voff, vis = VP.visits_of(r0, r1v, rows, VP.mask_flags(rows, cfg), cfg)
    return rows, r0, r1v, voff, vis, VP.encode(voff, vis)


def all_outputs(res):
    out = {}
    for p in VP.PARTS:
        for name, d in (("h", res.header[p]), ("v", res.visits[p]), ("d", res.d[p])):
            for k, a in d.items():
                out[f"{p}.{name}.{k}"] = a
        for k, a in res.acc[p].arrays().items():
            out[f"{p}.acc.{k}"] = a
    return out


@pytest.fixture(scope="module")
def synth_table():
    return synth.make_table(n_sources=1500, seed=11, n_cells=3)


@pytest.fixture(scope="module")
def synth_res(synth_table):
    return VP.encode_file(synth_table, CFG)


# ----------------------------------------------------------------- 6.1 exact arithmetic
def test_layout_sizes():
    assert VP.VISIT_DTYPE.itemsize == 14
    assert VP.HEADER_DTYPE.itemsize == 32
    assert VP.D_DTYPE.itemsize == 24


def test_exact_bytes_of_a_known_visit():
    # two G transits 0.1 d apart, both flux 1000 e/s with error 10 -> one visit
    rows = mk_rows([one_source([1700.0, 1700.1])])
    _, _, _, voff, vis, enc = encode_rows(rows)
    assert voff.tolist() == [0, 1]
    m_exp = CFG["zero_points"][0] - A_MAG * (math.log(10.0) + math.asinh(1000.0 / 20.0))
    assert abs(vis["mv"][0, 0] - m_exp) < 1e-12
    assert abs(m_exp - (25.6874 - 2.5 * math.log10(1000.0))) < 1.2e-4    # Pogson + a/(4x^2)
    sig_exp = A_MAG * (10.0 / math.sqrt(2)) / math.sqrt(1000.0 ** 2 + 20.0 ** 2)
    assert abs(vis["sm"][0, 0] - sig_exp) < 1e-15
    assert abs(vis["tv"][0] - 1700.05) < 1e-9
    assert enc["t_q"][0] == round((1700.05 - 1660.0) * 32)
    # single visit: q = 0; k = floor(log2(16 / 7.7e-3)) = 11
    assert enc["q"][:, 0].tolist() == [0, 0, 0] and enc["k"][:, 0].tolist() == [11, 11, 11]
    assert enc["ref"][0, 0] == int(np.rint(vis["mv"][0, 0] * 65536))
    assert enc["eq"][0, 0] == int(np.rint(12 * math.log2(sig_exp / 1e-5)))
    assert enc["dg_q"][0] == 0 and enc["n_g"][0] == 2 and enc["n_xp"][0] == 0x22
    rec = VP.pack({"t_q": enc["t_q"], "g_q": enc["q"][0], "bp_q": enc["q"][1], "rp_q": enc["q"][2],
                   "eg_q": enc["eq"][0], "ebp_q": enc["eq"][1], "erp_q": enc["eq"][2],
                   "dg_q": enc["dg_q"], "n_g": enc["n_g"], "n_xp": enc["n_xp"]}, VP.VISIT_DTYPE)
    assert rec == bytes.fromhex("0205" "0000" "0000" "0000" "73" "73" "73" "00" "02" "22")


def test_decode_is_exact_dyadic():
    ref = np.array([[int(20.5 * 65536)], [-2**31], [int(19.0 * 65536)]], np.int32)
    k = np.array([[10], [255], [3]], np.uint8)
    q = np.array([[5, -7], [-32768, -32768], [1, -32768]], np.int16)
    eq = np.array([[0, 120], [255, 255], [12, 255]], np.uint8)
    m, sig = VP.decode(np.array([0, 2]), ref, k, q, eq)
    assert m[0].tolist() == [20.5 + 5 / 1024, 20.5 - 7 / 1024]
    assert np.isnan(m[1]).all() and np.isnan(sig[1]).all()
    assert m[2, 0] == 19.125 and np.isnan(m[2, 1])
    assert sig[0, 0] == 1e-5 and sig[0, 1] == 1e-5 * 1024.0 and sig[2, 0] == 2e-5


# ----------------------------------------------------------------- 6.2 row-order invariance
def test_row_order_invariance(synth_table, synth_res, tmp_path):
    rng = np.random.default_rng(5)
    shuffled = synth_table.take(rng.permutation(synth_table.num_rows))
    res2 = VP.encode_file(shuffled, CFG)
    a, b = all_outputs(synth_res), all_outputs(res2)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), k
    VP.write_outputs(synth_res, tmp_path / "a", "x", CFG)
    VP.write_outputs(res2, tmp_path / "b", "x", CFG)
    for f in sorted((tmp_path / "a").iterdir()):
        assert f.read_bytes() == (tmp_path / "b" / f.name).read_bytes(), f.name


def test_parallel_equals_single_thread(synth_table, synth_res):
    import numba
    n0 = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        res1 = VP.encode_file(synth_table, CFG)
    finally:
        numba.set_num_threads(n0)
    a, b = all_outputs(synth_res), all_outputs(res1)
    for k in a:
        assert a[k].tobytes() == b[k].tobytes(), k


# ----------------------------------------------------------------- 6.3 round trip
def test_round_trip_edge_cases():
    t1 = [1700.0, 1700.1, 1750.0, 1800.0, 1850.0]
    srcs = [
        one_source([1700.0], sid=sid_of(CELL, 0, 1)),                       # one visit
        {"sid": sid_of(CELL, 0, 2), "t": t1, "f": [[-30, 5, 40, -2, 10]] * 3,   # negative flux
         "e": [[10] * 5] * 3},
        {"sid": sid_of(CELL, 0, 3), "t": t1, "f": [[100] * 5, [np.nan] * 5, [50] * 5],
         "e": [[5] * 5, [np.nan] * 5, [5] * 5]},                               # BP absent
        {"sid": sid_of(CELL, 0, 4), "t": t1,                                   # 25 mag range
         "f": [[1e7, 1e7, 1.0, 1e3, 1e5]] * 3, "e": [[100, 100, 1, 3, 30]] * 3},
        one_source(list(1700.0 + 0.01 * np.arange(20)), sid=sid_of(CELL, 0, 5)),  # 20 transits
    ]
    rows, r0, r1v, voff, vis, enc = encode_rows(mk_rows(srcs))
    m, sig = VP.decode(voff, enc["ref"], enc["k"], enc["q"], enc["eq"])
    ok = np.isfinite(vis["mv"])
    assert (np.isfinite(m) == ok).all()
    kv = np.repeat(enc["k"], np.diff(voff), axis=1).astype(np.float64)
    step = np.where(ok, 2.0 ** -np.where(kv == 255, 0, kv), np.nan)
    assert np.all(np.abs(m - vis["mv"])[ok] <= 0.5 * step[ok] + 2 ** -17)
    inr = ok & (vis["sm"] >= 1e-5)                 # e_q floor: sigma below 1e-5 mag reads as 1e-5
    assert np.all(np.abs(np.log2(sig[inr] / vis["sm"][inr])) <= 1 / 24 + 1e-12)
    assert np.all(sig[ok & ~inr] == 1e-5) and (ok & ~inr).any()
    assert enc["k"][1, 2] == K.KABSENT and enc["ref"][1, 2] == K.REFABSENT
    big = slice(voff[3], voff[4])
    assert enc["k"][0, 3] < 16 and np.abs(enc["q"][0, big]).max() <= 32767
    assert enc["n_g"][-1] == 15 and enc["n_xp"][-1] == 0xFF                   # saturating counts


def test_round_trip_matches_reference(synth_table):
    rows = VP.extract_rows(synth_table)
    rows, r0, r1v, voff, vis, enc = encode_rows(rows)
    ref = vref.visits(r0, r1v, rows, VP.mask_flags(rows, CFG), CFG["visit_gap_d"], CFG["visit_tmax_d"],
                      CFG["_mode"], CFG["weight_cap"], CFG["_zpc"], CFG["_sb"])
    names = ("voff", "tv", "mv", "sm", "mall", "nu", "nmk", "wres")
    got = (voff, vis["tv"], vis["mv"], vis["sm"], vis["mall"], vis["nu"], vis["nmk"], vis["wres"])
    for n, a, b in zip(names, got, ref):
        assert a.shape == b.shape and a.tobytes() == b.tobytes(), n
    e2 = vref.encode(voff, vis["tv"], vis["mv"], vis["sm"], vis["mall"], vis["nu"], vis["nmk"])
    for k in ("ref", "k", "q", "eq", "t_q", "dg_q", "n_g", "n_xp"):
        assert np.array_equal(enc[k], e2[k]), k
    m, sig = VP.decode(voff, enc["ref"], enc["k"], enc["q"], enc["eq"])
    m2, sig2 = vref.decode(voff, enc["ref"], enc["k"], enc["q"], enc["eq"])
    assert m.tobytes() == m2.tobytes() and sig.tobytes() == sig2.tobytes()
    nused = VP.nused_of(enc["n_g"], enc["n_xp"])
    s1 = VP.scatter(voff, m, sig, nused, CFG["_cn"])
    s2 = vref.scatter(voff, m, sig, nused, CFG["_cn"])
    for a, b in zip(s1, s2):
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("mode", [1, 2])
def test_other_weightings_match_reference(synth_table, mode):
    rows = VP.sort_rows(VP.extract_rows(synth_table))
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    mflag = VP.mask_flags(rows, CFG)
    voff, vis = VP.visits_of(r0, r1v, rows, mflag, CFG, mode=mode)
    ref = vref.visits(r0, r1v, rows, mflag, 2.0, 4.0, mode, 4.0, CFG["_zpc"], CFG["_sb"])
    assert vis["mv"].tobytes() == ref[2].tobytes() and vis["sm"].tobytes() == ref[3].tobytes()


# ----------------------------------------------------------------- 6.4 visit rule
def test_visit_gap_rule():
    srcs = [one_source([1700.0, 1701.999], sid=sid_of(CELL, 0, 1)),
            one_source([1700.0, 1702.0], sid=sid_of(CELL, 0, 2)),
            one_source(list(1700.0 + 0.5 * np.arange(61)), sid=sid_of(CELL, 0, 3))]   # 30 d
    _, _, _, voff, vis, _ = encode_rows(mk_rows(srcs))
    nv = np.diff(voff).tolist()
    assert nv[0] == 1 and nv[1] == 2
    assert nv[2] == 8                     # splits every T_max = 4 d: 8 transits per visit
    assert vref.visit_slices(np.array([0.0, 1.999]), 2.0, 4.0) == [(0, 2)]


# ----------------------------------------------------------------- 6.5 mask
def test_masked_visit_kept_and_dg():
    cfg = copy.deepcopy(CFG)
    cfg["mask"]["acq"] = 1
    t = [1700.0, 1700.1, 1700.2, 1800.0, 1800.1]
    fl = np.zeros((4, 5), np.int32)
    fl[0, [1]] = 1                  # visit 1: one of three masked
    fl[0, [3, 4]] = 1               # visit 2: all masked
    src = {"sid": sid_of(CELL), "t": t, "f": [[1000, 1300, 1000, 900, 900]] * 3,
           "e": [[10] * 5] * 3, "flags": fl}
    _, _, _, voff, vis, enc = encode_rows(mk_rows([src]), cfg)
    assert np.diff(voff).tolist() == [2]
    nu = VP.nused_of(enc["n_g"], enc["n_xp"])
    assert nu[:, 0].tolist() == [2, 2, 2] and nu[:, 1].tolist() == [0, 0, 0]
    assert enc["n_g"][0] >> 4 == 1 and enc["n_g"][1] >> 4 == 2
    assert np.isfinite(vis["mv"][:, 1]).all()          # all-masked visit kept with all transits
    for j in range(2):
        assert enc["dg_q"][j] == int(np.clip(np.rint(4 * (vis["mall"][j] - vis["mv"][0, j]) / vis["sm"][0, j]),
                                             -127, 127))
    assert enc["dg_q"][0] < 0 and enc["dg_q"][1] == 0


def test_flag_lists_are_ored(synth_table):
    rows = VP.extract_rows(synth_table)
    col = synth_table.column("phot_ccd_proc_flags").combine_chunks()
    off = col.offsets.to_numpy().astype(np.int64)
    vals = col.values.to_numpy().astype(np.int32)
    assert np.array_equal(rows.flags[2], vref.or_lists(off, vals))


def test_list_band_column_rejected(synth_table):
    import pyarrow as pa
    bad = synth_table.set_column(synth_table.column_names.index("g_flux"), "g_flux",
                                 pa.array([[1.0]] * synth_table.num_rows))
    with pytest.raises(VP.SchemaError):
        VP.extract_rows(bad)


# ----------------------------------------------------------------- 6.8 D table
def _cell_with_epochs(bad_epoch=None, missing_sub=None, n_per_sub=4, n_ep=12, seed=0):
    rng = np.random.default_rng(seed)
    t_ep = 1700.0 + 30.0 * np.arange(n_ep)
    srcs = []
    for sub in range(16):
        for j in range(n_per_sub):
            f = np.full((3, n_ep), 5000.0) + rng.normal(0, 10, (3, n_ep))
            if bad_epoch is not None:
                f[:, bad_epoch] -= 200.0                  # whole cell fainter by 20 sigma
            t = t_ep.copy()
            keep = np.ones(n_ep, bool)
            if missing_sub is not None and sub == missing_sub:
                keep[missing_sub_epoch] = False
            srcs.append({"sid": sid_of(CELL, sub, j + 1), "t": t[keep], "f": f[:, keep],
                         "e": np.full((3, keep.sum()), 10.0)})
    return mk_rows(srcs)


missing_sub_epoch = 5


def _d_of(rows):
    res = VP.encode_file(rows, CFG)
    p = "dev" if res.d["dev"]["cell"].size else "val"
    return res, res.d[p], p


def test_d_bad_epoch_and_missing_subpixel():
    res, d, p = _d_of(_cell_with_epochs(bad_epoch=3, missing_sub=6))
    assert d["cell"].size == 12 and (d["cell"] == CELL).all()
    assert d["f_hi"][3] == 255 and d["f_hi"][[0, 1, 2, 4]].max() == 0
    assert d["med_z"][3] > 100
    full = 0xFFFF
    assert d["cover"][3] == full and d["cover"][missing_sub_epoch] == full & ~(1 << 6)
    assert d["n_exp"][0] == 64 and d["n_miss"][0] == 0
    assert d["n_exp"][missing_sub_epoch] == 60 and d["n_miss"][missing_sub_epoch] == 0
    assert (d["flags"] & 2).all() == 0 and d["n_src"][0] == 64
    P = res.acc[p].arrays()["P"]
    assert P[..., 0].sum() == d["n_exp"].sum() and P[..., 1].sum() == d["n_exp"].sum() - d["n_miss"].sum()


def test_d_edge_flag_for_split_cover():
    # only subpixels 0 and 15 (opposite corners) have bright sources -> two components
    srcs = []
    for sub in (0, 15):
        for j in range(3):
            srcs.append(one_source(list(1700.0 + 30 * np.arange(10)), f=5000.0, sid=sid_of(CELL, sub, j + 1)))
    _, d, _ = _d_of(mk_rows(srcs))
    assert (d["cover"] == 0x8001).all() and (d["flags"] & 1).all() and (d["flags"] & 2).all()
    assert K.cover_components(0x0003) == 1 and K.cover_components(0x8001) == 2
    assert K.cover_components(0xFFFF) == 1 and K.cover_components(0) == 0


def test_d_matches_reference(synth_table):
    rows = VP.sort_rows(VP.extract_rows(synth_table))
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    S = r0.size
    z = np.full((3, rows.n), np.nan)
    med = np.empty((3, S))
    K.transit_z(r0, r1v, rows.f, rows.e, CFG["_zpc"], CFG["_sb"], np.ones((3, S)),
                np.zeros((3, S)), z, med)
    z2, med2 = vref.transit_z(r0, r1v, rows.f, rows.e, CFG["_zpc"], CFG["_sb"], np.ones((3, S)))
    assert z.tobytes() == z2.tobytes() and med.tobytes() == med2.tobytes()
    cells = rows.sid[r0] >> 43
    cb = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    csoff = np.r_[cb, S].astype(np.int64)
    rng = np.random.default_rng(2)
    bright = rng.random(S) < 0.6
    elig = rng.random(S) < 0.8
    sp = ((rows.sid[r0] >> 39) & 15).astype(np.int64)
    loc = rng.integers(0, 3, S)
    crowd = rng.integers(0, 4, S)
    P = np.zeros((3, 4, 32, 2), np.int64)
    cap = rows.n
    dd = [np.empty(cap, dt) for dt in (np.uint32, np.uint16, np.uint16, np.uint16, np.int8, np.uint8,
                                        np.uint8, np.uint16, np.uint16, np.int8, np.int8, np.uint16, np.uint8)]
    nd = K.cell_epochs(csoff, cells[cb], r0, r1v, rows.t, z, bright, elig, sp, loc, crowd, P,
                       0.03, 20, 64.0, *dd)
    recs, P2 = vref.cell_epochs(csoff, cells[cb], r0, r1v, rows.t, z, bright, elig, sp, loc, crowd,
                                P.shape, 0.03, 20, 64.0)
    assert nd == len(recs) and np.array_equal(P, P2)
    keys = ("cell", "t_q", "n_src", "cover", "med_z", "f_hi", "f_lo", "n_exp", "n_miss",
            "med_z_bp", "med_z_rp", "n_bright", "flags")
    for i, k in enumerate(keys):
        assert dd[i][:nd].tolist() == [r[k] for r in recs], k


# ----------------------------------------------------------------- 6.9 accumulators
def test_accumulator_merge_order_independent(synth_res, tmp_path):
    from lastlightout import s2noise
    tbl2 = synth.make_table(n_sources=800, seed=12, n_cells=2)
    res2 = VP.encode_file(tbl2, CFG)
    VP.write_outputs(synth_res, tmp_path, stem(0), CFG)
    VP.write_outputs(res2, tmp_path, stem(1), CFG)
    pa_, pb_ = tmp_path / f"{stem(0)}.dev.s2acc.npz", tmp_path / f"{stem(1)}.dev.s2acc.npz"
    m1, meta1 = s2noise.merge_acc([pa_, pb_])
    m2, meta2 = s2noise.merge_acc([pb_, pa_])
    VP.save_npz_det(tmp_path / "m1.npz", m1, meta1)
    VP.save_npz_det(tmp_path / "m2.npz", m2, meta2)
    assert (tmp_path / "m1.npz").read_bytes() == (tmp_path / "m2.npz").read_bytes()
    a = synth_res.acc["dev"].arrays()
    assert m1["N"].sum() == a["N"].sum() + res2.acc["dev"].arrays()["N"].sum()
    with pytest.raises(ValueError):
        s2noise.merge_acc([pa_, tmp_path / f"{stem(0)}.val.s2acc.npz"])


def test_partition_by_cell(synth_res):
    for p, want in (("dev", "dev"), ("val", "val")):
        cells = np.unique(synth_res.header[p]["source_id"] >> 43)
        from lastlightout.s1draw import devval_of_cell
        assert all(devval_of_cell(CFG["devval_salt"], int(c)) == want for c in cells)


# ----------------------------------------------------------------- 6.11 hold-out
def test_held_out_source_raises_without_ids():
    sid = sid_of(HELD_CELL, 3, 12345)
    rows = mk_rows([one_source([1700.0, 1700.1], sid=sid_of(CELL)), one_source([1700.0], sid=sid)])
    with pytest.raises(VP.HoldoutViolation) as ei:
        VP.encode_file(rows, CFG)
    msg = str(ei.value)
    assert str(sid) not in msg and "12345" not in msg and str(HELD_CELL) not in msg


def test_skip_cells_produce_no_output(synth_table):
    rows = VP.extract_rows(synth_table)
    cells = np.unique(rows.sid >> 43)
    res = VP.encode_file(rows, CFG, skip_cells=[int(cells[0])])
    for p in VP.PARTS:
        assert not np.isin(res.header[p]["source_id"] >> 43, cells[0]).any()
        assert not np.isin(res.d[p]["cell"], cells[0]).any()
    assert res.stats["sources_skipped_cells"] > 0
    assert res.stats["rows_skipped_cells"] == int(np.isin(rows.sid >> 43, cells[0]).sum())


# ----------------------------------------------------------------- misc
def test_write_read_round_trip(synth_res, tmp_path):
    info = VP.write_outputs(synth_res, tmp_path, stem(0), CFG)
    for p in VP.PARTS:
        h, v = VP.read_v(tmp_path, stem(0), p)
        for k in VP.HEADER_COLS:
            assert np.array_equal(h[k], synth_res.header[p][k]), k
        for k in VP.VISIT_COLS:
            assert np.array_equal(v[k], synth_res.visits[p][k]), k
        assert info[p]["visits"] == synth_res.visits[p]["t_q"].size


def test_config_is_frozen_file():
    raw = Path(CFG["_path"]).read_bytes()
    assert VP.config_sha256_raw(CFG) == hashlib.sha256(raw).hexdigest()     # legacy hash
    names = [t["name"] for t in CFG["templates"]["t12"]]
    assert "fast_decline_slow_recovery" in names and "slow_decline_fast_recovery" in names


def test_config_hash_ignores_line_endings_and_layout(tmp_path):
    import json
    import shutil
    src = Path(CFG["_path"])
    for side in ("cn_table.json", "medvar_table.json"):
        if (src.parent / side).exists():
            shutil.copy(src.parent / side, tmp_path / side)
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    lf, crlf, compact = tmp_path / "lf.json", tmp_path / "crlf.json", tmp_path / "compact.json"
    lf.write_bytes(text.encode("utf-8"))
    crlf.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    compact.write_bytes(json.dumps(json.loads(text), separators=(",", ":")).encode("utf-8"))
    h = {VP.config_sha256(VP.load_config(p)) for p in (src, lf, crlf, compact)}
    assert len(h) == 1
    assert VP.config_sha256_raw(VP.load_config(lf)) != VP.config_sha256_raw(VP.load_config(crlf))
    changed = json.loads(text)
    changed["visit_gap_d"] = changed["visit_gap_d"] * 2
    other = tmp_path / "other.json"
    other.write_text(json.dumps(changed), encoding="utf-8")
    assert VP.config_sha256(VP.load_config(other)) not in h


def test_read_rows_by_row_group(synth_table, tmp_path):
    import pyarrow.parquet as pq
    p = tmp_path / shard(0)
    pq.write_table(synth_table, p, row_group_size=4000)
    assert pq.ParquetFile(p).num_row_groups > 2
    a, b = VP.read_rows(p), VP.extract_rows(synth_table)
    for k in ("sid", "tid", "t", "tb", "f", "e", "flags"):
        assert getattr(a, k).tobytes() == getattr(b, k).tobytes(), k
    info = VP.encode_paths([p], CFG, tmp_path / "o")
    assert info[0]["stem"] == stem(0) and info[0]["rows"] == synth_table.num_rows
