"""Tests of the S2 noise and artefact model (S2/S3 spec section 2, tests of section 6)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from samplenames import stem  # noqa: E402
from lastlightout import kernels as K  # noqa: E402
from lastlightout import s2noise as S2  # noqa: E402
from lastlightout import synth  # noqa: E402
from lastlightout import vproduct as VP  # noqa: E402
from lastlightout import vref  # noqa: E402

CFG = VP.load_config()


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("s2")
    infos = []
    for i, seed in enumerate((21, 22, 23)):
        res = VP.encode_file(synth.make_table(n_sources=1500, seed=seed, n_cells=3, noise_bad=0.0), CFG)
        infos.append(VP.write_outputs(res, d, stem(i), CFG))
    return d, infos


def test_cn_table_file_matches_simulation_rule():
    d = json.loads((Path(CFG["_path"]).parent / "cn_table.json").read_text(encoding="utf-8"))
    assert d["n"][0] == 3 and d["n"][-1] == 200 and len(d["c"]) == 198
    small = S2.simulate_cn(n_min=3, n_max=6, reps=d["reps"], seed=d["seed"])
    assert small["c"] == d["c"][:4]             # same generator stream for the first n
    c = np.asarray(d["c"])
    assert 0.5 < c[0] < 0.6 and abs(c[-1] - 1) < 0.01 and np.all(np.diff(c[:20]) > -0.02)


def test_hist_quantile():
    h = np.zeros(100)
    h[10] = 1
    h[20] = 1
    assert S2.hist_quantile(h, 0.5, 0.0, 10.0) == pytest.approx(1.1)
    hz = np.zeros(801)
    hz[400] = 10
    assert S2.hist_quantile(hz, 0.5, -20.0, 20.0, centred=True) == pytest.approx(0.0)


def _exit_hist(offset, visits=5000):
    h = np.zeros((1, 3, 3, 801), np.int64)
    h[0, 0, 0, 400 - offset] += visits // 2
    h[0, 0, 1, 400 + offset] += visits - visits // 2
    return {"gid": np.array([3]), "H_z": h}


@pytest.mark.parametrize("offsets, expected", [((19, 24), True), ((24, 24), False),
                                                ((12, 18), True), ((12, 12), False)])
def test_exit_uses_file_uncertainty_and_reports_point(offsets, expected):
    files = [_exit_hist(offset) for offset in offsets]
    hz = {"gid": files[0]["gid"], "H_z": sum(f["H_z"] for f in files)}
    row, = S2.exit_report(hz, CFG, per_file=files, n_boot=50)
    assert row["n"] == 10_000 and not .9 <= row["width"] <= 1.1
    # spec point rule: a width outside [0.9, 1.1] fails whatever its uncertainty
    assert row["pass"] is False and row["width_se"] is not None
    assert bool(row["width"] - 2 * row["width_se"] <= 1.1
                and row["width"] + 2 * row["width_se"] >= .9) is expected


def test_exit_skips_small_groups_and_empty_bootstrap_draws():
    hz = _exit_hist(20, 9999)
    files = [hz, _exit_hist(20, 0)]
    row, = S2.exit_report(hz, CFG, per_file=files, n_boot=50)
    assert row["pass"] is None and row["width"] == pytest.approx(1.009, abs=.0001)
    assert 1 < row["n_boot_valid"] < 50 and row["width_se"] == pytest.approx(0)
    row, = S2.exit_report(hz, CFG, per_file=files, n_boot=50, min_visits=9999)
    assert row["pass"] is True
    row, = S2.exit_report(hz, CFG, per_file=files, n_boot=1, min_visits=9999)
    assert row["width_se"] is None and row["pass"] is None


def test_j1_short_visit_medians_have_mean_errors():
    cells = synth.open_cells(10)
    cell = cells[VP.cell_partition(cells, CFG["devval_salt"]) == 0][0]
    # One single and two doubles with unequal errors. The last row is invalid in G.
    t = np.array([1700., 1703., 1703.1, 1706., 1706.1, 1706.2])
    f = np.tile(np.array([990, 999, 1001, 1010, 1012, np.nan], np.float32), (3, 1))
    e = np.tile(np.array([2, 2, 3, 4, 3, 2], np.float32), (3, 1))
    rows = VP.Rows(np.full(t.size, (int(cell) << 43) + 1, np.int64), np.arange(t.size), t,
                   np.tile(t, (3, 1)), f, e, np.zeros((4, t.size), np.int32))
    _, mean, median = S2.transit_stats(rows, CFG, S2.unit_model(CFG))["H_weighting"]
    assert mean.sum() == 3 and np.array_equal(median, mean)


def _hz_reference(voff, loc, tq, m, sig, nused, kap, cfl, mv, nmin, nbin, tbin_q, ntb):
    H = np.zeros((loc.max() + 1, 3, 3, nbin), np.int64)
    HT = np.zeros((loc.max() + 1, 3, ntb, K.ZT_EDGES.size + 1), np.int64)
    for i in range(voff.size - 1):
        for b in range(3):
            js = [j for j in range(voff[i], voff[i + 1]) if np.isfinite(m[b, j]) and nused[b, j] > 0]
            n = len(js)
            if n < max(nmin, 3):
                continue
            se = np.sqrt((kap[loc[i], b] * sig[b, js]) ** 2 + cfl[loc[i], b] ** 2)
            vmed = mv[n - 1] * np.median(se) ** 2 / (n - 1)
            for p, j in enumerate(js):
                others = m[b, [x for x in js if x != j]]
                z = (m[b, j] - np.median(others)) / np.sqrt(se[p] ** 2 + vmed)
                H[loc[i], b, min(nused[b, j], 3) - 1, vref.lin_bin(z, -20.0, 20.0, nbin)] += 1
                HT[loc[i], b, min(int(tq[j]) // tbin_q, ntb - 1), np.searchsorted(K.ZT_EDGES, z, "right")] += 1
    return H, HT


def test_hz_kernel_matches_reference():
    rng = np.random.default_rng(0)
    voff = np.array([0, 5, 9, 9, 21, 30])
    N = voff[-1]
    m = rng.normal(0, 1, (3, N))
    m[1, 5:9] = np.nan
    m[2, 22] = m[2, 23]                       # a tie
    sig = rng.uniform(0.4, 0.6, (3, N))
    nused = rng.integers(0, 5, (3, N)).astype(np.int32)
    tq = np.sort(rng.integers(0, 60000, N)).astype(np.uint16)
    loc = np.array([0, 1, 0, 1, 1])
    kap = np.full((2, 3), 1.3)
    cfl = np.array([[0.0, 0.2, 0.1], [0.3, 0.0, 0.0]])
    mv = CFG["_medvar"]
    for nmin in (3, 8):
        H = np.zeros((2, 3, 3, 801), np.int64)
        HT = np.zeros((2, 3, 32, K.ZT_EDGES.size + 1), np.int64)
        K.acc_hz(voff, loc, tq, m, sig, nused, kap, cfl, mv, nmin, H, HT, -20.0, 20.0, 2048, K.ZT_EDGES)
        H2, HT2 = _hz_reference(voff, loc, tq, m, sig, nused, kap, cfl, mv, nmin, 801, 2048, 32)
        assert np.array_equal(H, H2) and np.array_equal(HT, HT2) and H.sum() > 0
        assert H.sum() == HT.sum()


def _model(d, cfg=CFG, hc=True, files=3):
    acc, _ = S2.merge_acc(sorted(d.glob("*.dev.s2acc.npz"))[:files])
    model = S2.noise_model(acc, cfg, None)
    if hc:
        fp = S2.floor_pass([VP.read_v(d, stem(i), "dev") for i in range(files)], cfg, model)
        model = S2.noise_model(acc, cfg, hc=fp)
    return acc, model


def test_noise_model_on_white_noise(outputs):
    d, infos = outputs
    acc, meta = S2.merge_acc(sorted(d.glob("*.dev.s2acc.npz")))
    assert meta["part"] == "dev" and acc["N"].sum() == sum(i["dev"]["sources"] for i in infos)
    tab = S2.noise_table(acc, CFG)
    big = acc["gid"][acc["N"] >= 200]
    assert np.nanmedian(tab["kappa"][big]) == pytest.approx(1.0, abs=0.12)   # exact errors
    cfg = dict(CFG, groups=dict(CFG["groups"], min_dev_sources=300))
    acc, model = _model(d, cfg)
    assert np.all(model["cfloor"] == 0)                 # no excess, no floor
    hz, _ = S2.residual_pass([VP.read_v(d, stem(i), "dev") for i in range(3)], cfg, model)
    per_file = [S2.residual_pass([VP.read_v(d, stem(i), "dev")], cfg, model)[0] for i in range(3)]
    rep = S2.exit_report(hz, cfg, per_file=per_file, n_boot=20)
    assert hz["H_zt"].sum() == hz["H_z"].sum()
    good = [r for r in rep if r["n"] > 2000 and r["gid"] is not None and "time_bin" not in r]
    # leave-one-out reference with its finite-n variance: white noise gives width 1 at any n
    # (before: 0.8-1.0, the reference's own variance was ignored); the spread is kappa's
    # estimation noise from a few hundred sources per group
    w = [r["width"] for r in good]
    assert good and all(0.93 <= x <= 1.07 for x in w) and abs(np.median(w) - 1) < 0.03, w
    assert all("width_se" in r and abs(r["median"]) < 0.05 for r in good)
    tb = [r for r in rep if "time_bin" in r and r["gid"] is not None and r["n"] > 100]
    assert tb and sum(r["flag"] for r in tb) <= 0.02 * len(tb) + 1
    kw = S2.kappa_within(acc, CFG)
    assert np.median(list(kw.values())) == pytest.approx(1.0, abs=0.15)


def test_merged_groups_and_missing_model_is_an_error(outputs):
    d, _ = outputs
    acc, _ = S2.merge_acc(sorted(d.glob("*.dev.s2acc.npz")))
    model = S2.noise_model(acc, CFG, None)               # 20 000 minimum: everything merges
    present = acc["gid"]
    reps = model["rep"][present]
    assert np.all(reps >= 0) and np.unique(model["group"][present]).size == model["n_groups"]
    assert model["n_groups"] < present.size
    for r in np.unique(reps):                            # one model per merged group
        mem = present[reps == r]
        assert np.allclose(model["kappa"][mem], model["kappa"][mem[0]], equal_nan=True)
    gb, de, be, pr, ig = VP.split_gid(present[:1])
    missing = int(VP.make_gid(gb[0], de[0], 4 if be[0] != 4 else 3, pr[0], ig[0]))
    if np.isfinite(model["kappa"][missing]).any():
        pytest.skip("synthetic cells cover that beta band")
    with pytest.raises(S2.NoiseModelError):
        S2.source_noise([missing], model)
    nog = int(VP.make_gid(VP.n_gbins(CFG) - 1, de[0], be[0], pr[0], ig[0]))
    with pytest.raises(S2.NoiseModelError):
        S2.source_noise([nog], model)
    with pytest.raises(S2.NoiseModelError):
        S2.source_noise([missing], model, allow_fallback=False)
    # an empty magnitude bin next to populated ones borrows the nearest one, flagged
    gbins = np.unique(VP.split_gid(present)[0])
    hole = [b for b in range(1, VP.n_gbins(CFG) - 1) if b not in gbins and (b - 1 in gbins or b + 1 in gbins)]
    g0 = present[0]
    _, de, be, pr, ig = VP.split_gid([g0])
    hole = [b for b in hole if not np.isfinite(model["kappa"][int(VP.make_gid(b, de[0], be[0], pr[0], ig[0]))]).any()]
    if hole:
        gh = int(VP.make_gid(hole[0], de[0], be[0], pr[0], ig[0]))
        k, c, grp, flag = S2.source_noise([gh], model)
        assert flag[0] & 1 and np.isfinite(k[0, 0]) and grp[0] >= 0
    # synthetic groups stay below 20 000 within the merge span: flagged small (bit 1)
    _, _, _, fl = S2.source_noise(present, model)
    assert np.array_equal(fl >> 1 & 1, model["small"][present].astype(np.uint8))
    assert model["small"][present].any()
    # a borrowed model lies at most max_fallback_bins away; farther holes are errors
    far = dict(model, max_fallback_bins=0)
    if hole:
        with pytest.raises(S2.NoiseModelError):
            S2.source_noise([gh], far)


@pytest.fixture(scope="module")
def floor_outputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("s2floor")
    for i, seed in enumerate((41, 42)):
        res = VP.encode_file(synth.make_table(n_sources=2500, seed=seed, n_cells=3, noise_bad=0.0,
                                              rows_per_source=30.0, visit_floor_mag=0.004), CFG)
        VP.write_outputs(res, d, stem(i), CFG)
    return d


def test_additive_floor_is_estimated_and_used(floor_outputs):
    d = floor_outputs
    cfg = dict(CFG, groups=dict(CFG["groups"], min_dev_sources=400))
    acc, m0 = _model(d, cfg, hc=False, files=2)
    acc, model = _model(d, cfg, files=2)
    pres = acc["gid"][acc["N"] >= 300]
    bright = [g for g in pres if VP.split_gid([g])[0][0] <= 21]        # G < 15: floor dominates
    assert bright and all(model["floor_used"][g] for g in bright)
    c = np.array([model["cfloor"][g, 0] for g in bright])
    assert np.median(c) == pytest.approx(0.004, rel=0.3)
    items = [VP.read_v(d, stem(i), "dev") for i in range(2)]
    hz0, _ = S2.residual_pass(items, cfg, m0)
    hz1, _ = S2.residual_pass(items, cfg, model)
    w0 = {r["gid"]: r["width_nclass"] for r in S2.exit_report(hz0, cfg) if r["gid"] in bright and r["band"] == 0 and "time_bin" not in r}
    w1 = {r["gid"]: r["width_nclass"] for r in S2.exit_report(hz1, cfg) if r["gid"] in bright and r["band"] == 0 and "time_bin" not in r}
    # without the floor, kappa*sigma mis-scales visits of different transit counts: nclass
    # widths spread; with it they agree
    spread0 = np.median([max(x for x in w if x) / min(x for x in w if x) for w in w0.values()])
    spread1 = np.median([max(x for x in w if x) / min(x for x in w if x) for w in w1.values()])
    assert spread1 < spread0 and spread1 < 1.12


def test_exit_report_shows_a_calibration_step(tmp_path):
    t0 = 1660.0 + 10 * 64.0
    tbl = synth.make_table(n_sources=3000, seed=51, n_cells=2, noise_bad=0.0, rows_per_source=30.0,
                           step=(t0, t0 + 64.0, 0.01, 17.0, 18.0))        # ~1-1.5 sigma
    VP.write_outputs(VP.encode_file(tbl, CFG), tmp_path, stem(0), CFG)
    cfg = dict(CFG, groups=dict(CFG["groups"], min_dev_sources=1))
    acc, model = _model(tmp_path, cfg, files=1)
    hz, _ = S2.residual_pass([VP.read_v(tmp_path, stem(0), "dev")], cfg, model)
    rep = S2.exit_report(hz, cfg)
    tb = [r for r in rep if "time_bin" in r and r["gid"] is not None and r["band"] == 0]
    flagged = {(VP.split_gid([r["gid"]])[0][0], r["time_bin"]) for r in tb if r["flag"]}
    gb_step = {int(VP.gbin_of(np.array([int(17.25 * 65536)]), np.array([16]), CFG)[0]),
               int(VP.gbin_of(np.array([int(17.75 * 65536)]), np.array([16]), CFG)[0])}
    hit = {f for f in flagged if f[1] == 10}
    assert hit and all(f[0] in gb_step for f in hit)
    others = [f for f in flagged if f[1] != 10 or f[0] not in gb_step]
    assert len(others) <= 0.02 * len(tb) + 1


def test_val_never_mixed(outputs):
    d, _ = outputs
    with pytest.raises(ValueError):
        S2.merge_acc([d / f"{stem(0)}.dev.s2acc.npz", d / f"{stem(0)}.val.s2acc.npz"])
    acc, meta = S2.merge_acc([d / f"{stem(0)}.val.s2acc.npz"], expect_part="val")
    assert meta["part"] == "val"


def test_merge_map_small_groups_join_neighbour():
    g = [VP.make_gid(b, 0, 1) for b in (3, 4, 5, 6, 7)]
    nog = VP.make_gid(VP.n_gbins(CFG) - 1, 0, 1)
    n = [30_000, 5_000, 6_000, 12_000, 100]
    mm = S2.merge_map(g + [nog], n + [10], CFG)
    assert mm[int(g[0])] == g[0]
    assert mm[int(g[1])] == mm[int(g[2])] == mm[int(g[3])] == g[1]     # 5k + 6k + 12k >= 20k
    assert mm[int(g[4])] == g[1]                                        # tail joins the last run
    assert mm[int(nog)] == nog
    # span limit (max_merge_mag 2.0 = 4 bins): G = 6 cannot take the model of G = 12
    g = [VP.make_gid(b, 0, 1) for b in range(3, 16)]
    mm = S2.merge_map(g, [100] * len(g), CFG)
    gb = {int(x): b for x, b in zip(g, range(3, 16))}
    for x in g:
        assert gb[int(x)] - gb[int(mm[int(x)])] < 4
    assert len(set(mm.values())) == 4                  # 4 + 4 + 4 + 1 bins, all small


def test_transit_stats_and_mask_rule():
    tbl = synth.make_table(n_sources=800, seed=31, n_cells=2)
    st = S2.transit_stats(tbl, CFG, S2.unit_model(CFG))
    C = st["flag_counts"]
    assert C.shape[1:] == (4, 32, 2, 4)
    rows = VP.extract_rows(tbl)
    dev = VP.cell_partition(np.unique(rows.sid >> 43), CFG["devval_salt"]) == 0
    n_dev_rows = int(np.isin(rows.sid >> 43, np.unique(rows.sid >> 43)[dev]).sum())
    validg = np.isfinite(rows.f[0]) & np.isfinite(rows.e[0]) & (rows.e[0] > 0) & np.isfinite(rows.t)
    dev_rows = np.isin(rows.sid >> 43, np.unique(rows.sid >> 43)[dev])
    assert C[:, 0, 0, :, 0].sum() == int((validg & dev_rows).sum())
    assert st["H_ntr"].sum() == st["visits"] and st["H_dur"].sum() == st["visits"]
    assert st["H_gap"].sum() == n_dev_rows - st["sources"] - int((~np.isfinite(rows.t) & dev_rows).sum())
    assert st["H_weighting"].shape[0] == 3 and st["H_bias"].sum() > 0
    # rule: a bit whose set transits are isolated outliers 10x as often, never confirmed
    Cm = np.zeros((3, 4, 32, 2, 4), np.int64)
    Cm[:, 1, 5, 1, 0] = 20_000
    Cm[:, 1, 5, 1, 1] = 2_000
    Cm[:, 1, 5, 0, 0] = 1_000_000
    Cm[:, 1, 5, 0, 1] = 1_000
    Cm[:, 1, 5, 0, 2] = 100
    final = {"part": "dev", "provisional": False, "space": "flags"}
    mb = S2.mask_bits_from_counts(np.arange(3), Cm, meta=final)
    assert mb[1, 5] and mb.sum() == 1
    # meta is required (no silent default) and must be the dev flag counts' merge meta
    with pytest.raises(TypeError):
        S2.mask_bits_from_counts(np.arange(3), Cm)
    for bad in (None, {}, {"part": "val", "provisional": False},
                {"part": "dev", "provisional": False, "space": "beta"}):
        with pytest.raises(S2.MergeError):
            S2.mask_bits_from_counts(np.arange(3), Cm, meta=bad)


def test_flag_epochs():
    d = {"cell": np.array([5, 5], np.uint32), "t_q": np.array([3200, 6400], np.uint16),
         "f_hi": np.array([0, 100], np.uint8), "f_lo": np.array([0, 0], np.uint8),
         "n_exp": np.array([100, 100], np.uint16), "n_miss": np.array([1, 2], np.uint16),
         "flags": np.array([0, 1], np.uint8)}
    out = S2.flag_epochs(d, expect_fout=0.01, p_presence=0.9, gaps=[(1860.0, 1861.0)])
    assert len(out) == 1 and out[0]["t"] == 1860.0 and out[0]["edge"] and out[0]["gap_distance_d"] == 0.0


def test_mask_rule_end_to_end_from_lossless_rows():
    """A flag bit that marks isolated outliers (synthetic bad transits) is selected by the
    rule from J1 counts; random bits are not; the control check can veto it."""
    tbl = synth.make_table(n_sources=2500, seed=61, n_cells=3, noise_bad=0.02,
                           rows_per_source=30.0, bad_flag_bit=9)
    st = S2.transit_stats(tbl, CFG, S2.unit_model(CFG))
    C = st["flag_counts"]
    mb = S2.mask_bits_from_counts(st["gid"], C, min_set=50,       # small synthetic sample
                                  meta={"part": "dev", "provisional": True}, allow_provisional=True)
    assert mb[0, 9] and mb.sum() == 1, np.argwhere(mb)
    w = S2.mask_words(mb)
    assert w["acq"] == 1 << 9 and w["proc"] == w["ccd"] == w["xp"] == 0 and not w["control_checked"]
    ctrl = np.zeros((4, 32))
    ctrl[0, 9] = 0.2                       # removes 20 % of the control events' transits
    w2 = S2.mask_words(mb, ctrl)
    assert w2["acq"] == 0 and w2["vetoed"] == [("acq", 9)] and w2["control_checked"]


def test_j1_z_uses_the_group_kappa():
    # z = (m - med)/(kappa sigma): kappa = 2 from the model gives exactly the counts of
    # errors doubled with kappa = 1
    tbl = synth.make_table(n_sources=600, seed=62, n_cells=2, noise_bad=0.02,
                           rows_per_source=30.0, bad_flag_bit=9)
    rows = VP.extract_rows(tbl)
    ng = VP.n_gid(CFG)
    model = {"kappa": np.full((ng, 3), 2.0), "cfloor": np.zeros((ng, 3)),
             "group": np.zeros(ng, np.int64), "small": np.zeros(ng, bool)}
    a = S2.transit_stats(rows, CFG, model)
    import dataclasses
    unit = S2.unit_model(CFG)
    b = S2.transit_stats(dataclasses.replace(rows, e=rows.e * np.float32(2.0)), CFG, unit)
    c = S2.transit_stats(rows, CFG, unit)
    assert np.array_equal(a["flag_counts"], b["flag_counts"])
    assert not np.array_equal(a["flag_counts"], c["flag_counts"])
    # the floor enters as in the kernels: a large c pulls every |z| down, fewer outliers
    big = dict(unit, cfloor=np.full((ng, 3), 0.05))
    d = S2.transit_stats(rows, CFG, big)
    assert d["flag_counts"][..., 0, 1:].sum() < c["flag_counts"][..., 0, 1:].sum()


def test_borrowed_model_from_a_small_group_is_flagged_small():
    # closing review: a source borrowing from an undersized group got FALLBACK only
    ng = VP.n_gid(CFG)
    model = {"kappa": np.full((ng, 3), np.nan), "cfloor": np.zeros((ng, 3)),
             "group": np.full(ng, -1, np.int64), "small": np.zeros(ng, bool),
             "max_fallback_bins": 2}
    lender = int(VP.make_gid(6, 1, 2, 0, 1))
    model["kappa"][lender] = 1.2
    model["group"][lender] = 0
    model["small"][lender] = True
    hole = int(VP.make_gid(7, 1, 2, 0, 1))
    k, c, grp, flag = S2.source_noise([hole, lender], model)
    assert list(flag) == [3, 2] and np.allclose(k, 1.2) and list(grp) == [0, 0]
    model["small"][lender] = False
    assert list(S2.source_noise([hole], model)[3]) == [1]


def test_noise_model_floor_statistic_is_required():
    # closing review: omitting hc silently set the floor to zero
    import inspect
    p = inspect.signature(S2.noise_model).parameters["hc"]
    assert p.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        S2.noise_model({"gid": np.zeros(0, np.int64)}, CFG)
