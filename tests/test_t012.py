"""Tests of T012 (src/lastlightout/t012.py, scripts/t012.py) on synthetic V data only."""
import hashlib
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from samplenames import stem as stem_  # noqa: E402
import s2_batch as B  # noqa: E402
import t012 as X  # noqa: E402
import test_s2p1 as S1  # noqa: E402
from lastlightout import t012 as T, vproduct as VP  # noqa: E402

CFG = json.loads(X.CONFIG.read_text(encoding="utf-8"))
TABLE = T.model_table(json.loads(X.MODEL.read_text(encoding="utf-8")))
SALT = VP.load_config()["devval_salt"]
G0, NV, STEP_D = 17.2, 20, 40.0
GRP = np.ravel_multi_index((5, 1, 2, 2), T.shape_of_groups(CFG))     # G 17-17.5, D2, B3, n 16-31
FAINT, BRIGHT, ALL, KEPT, STRICT, GAP = 0, 1, 0, 1, 0, 1


def make(dm, t=None, cell=S1.DEV, g0=G0, noise=0.0):
    """V columns of sources with the magnitude offsets ``dm`` (sources, visits); one source
    per level-12 pixel, spread so that most are not adjacent."""
    ns, nv = dm.shape
    rng = np.random.default_rng(1)
    dm = dm + noise * rng.standard_normal(dm.shape)
    t = np.tile(np.arange(nv) * STEP_D, (ns, 1)) if t is None else t
    sid = np.sort((np.int64(cell) << 43) + ((np.arange(ns, dtype=np.int64) * 37 % 256) << 35)
                  + np.arange(ns))
    h = {k: np.zeros(ns, VP._EMPTY_DT[k]) for k in VP.HEADER_COLS}
    h.update(source_id=sid, gid=VP.make_gid(np.full(ns, 25), 1, 2).astype(np.uint16),
             n_visits=np.full(ns, nv, np.uint16), ref_g=np.full(ns, round(g0 * 65536), np.int32),
             k_g=np.full(ns, 12, np.uint8), k_bp=np.full(ns, 255, np.uint8),
             k_rp=np.full(ns, 255, np.uint8))
    v = {k: np.zeros(ns * nv, VP._EMPTY_DT[k]) for k in VP.VISIT_COLS}
    v.update(t_q=np.rint(t.ravel() * 32).astype(np.uint16),
             g_q=np.rint(dm.ravel() * 4096).astype(np.int16),
             eg_q=np.full(ns * nv, round(12 * np.log2(.003 / 1e-5)), np.uint8),
             n_g=np.full(ns * nv, 2, np.uint8))
    return h, v


def scores(h, value=1.0):
    n = h["source_id"].size
    return {"source_id": h["source_id"], **{k: np.full(n, value, np.float32) for k in T.SCORES}}


def count(h, v, sc=None, **cfg):
    return T.file_counts(h, v, sc or scores(h), TABLE, {**CFG, **cfg}, seed=3)


def test_normal_field():
    H, c = count(*make(np.zeros((300, NV)), noise=.004))
    assert c["sources_counted"] == 300 and H["n_hist"][GRP, NV] == 300 == H["n_hist"].sum()
    assert not H["deviating"].any() and H["longest"][GRP, :, :, :, :, 0].min() == 300
    assert not H["ref_deviating"].any() and H["ref_visits"][GRP, 0] > 0


def test_planted_runs():
    dm = np.zeros((6, NV))
    dm[0, 5:8] = .25                            # three in succession, 80 d
    dm[1, [5, 6, 8]] = .25                      # one normal visit between, 120 d
    dm[2, [5, 6, 9]] = .12                      # two normal visits between: separate
    dm[3, 5:10] = -.4                           # brighter
    dm[4, [2, 6, 7, 8]] = .25                   # one deviating visit outside, recurrent
    H, _ = count(*make(dm))
    a = (GRP, FAINT, 0, ALL)
    assert H["deviating"][a] == 13 and H["k"][a].tolist() == [2, 0, 0, 3, 1, 0]
    assert H["longest"][a][STRICT].tolist() == [2, 0, 2, 2, 0]
    assert H["longest"][a][GAP].tolist() == [2, 0, 1, 3, 0]
    assert H["span"][a][GAP][3].tolist() == [0, 2, 1] and H["span"][a][STRICT][2].tolist() == [2, 0, 0]
    assert H["span_one_outside"][a][GAP].sum() == 4
    assert H["n_hist_recurrent"][GRP, FAINT, 0, NV] == 2        # sources 2 and 4
    assert H["longest"][GRP, FAINT, 0, KEPT, GAP].tolist() == [2, 0, 0, 2, 0]
    assert H["deviating"][GRP, FAINT, 1:, ALL].tolist() == [10, 10, 0]
    b = (GRP, BRIGHT, 3, ALL)
    assert H["longest"][b][STRICT].tolist() == [5, 0, 0, 0, 1] and H["span"][b][STRICT][4, 2] == 1


def test_two_outside_are_not_kept():
    dm = np.zeros((1, NV))
    dm[0, [0, 4, 10, 11, 12]] = .3
    H, _ = count(*make(dm))
    a = (GRP, FAINT, 0, ALL, STRICT, 3)
    assert H["span"][a].sum() == 1 and H["span_one_outside"][a].sum() == 0


def test_width_and_absent_visits():
    """Below five widths nothing deviates; a visit without G does not interrupt a run."""
    dm = np.zeros((2, NV))
    dm[:, 5:9] = .2
    h, v = make(dm)
    v["g_q"][6] = -32768
    H, _ = count(h, v)
    assert H["longest"][GRP, FAINT, 0, ALL, STRICT].tolist() == [0, 0, 0, 1, 1]
    v["eg_q"][:] = round(12 * np.log2(.04 / 1e-5))
    assert not count(h, v)[0]["deviating"].any()
    # the width itself, on the flux scale
    h, v = make(dm)
    off, t, g, eg = __import__("lastlightout.detect", fromlist=["x"]).decode_v_float({**h, **v})[:4]
    med, n, d, z = T.visit_widths(off, g, eg, v["n_g"] & 15, TABLE, np.array(T.RANGE_EDGES), 5)
    s, r = TABLE[2]
    rel = 10 ** (-.4 * .2)
    want = T.A_MAG * (1 - rel) / (s * np.hypot(eg[5] * rel, r * eg[0] * np.sqrt(2)))
    assert np.isclose(z[5], want, rtol=2e-3) and n[0] == NV


def test_periodic_source_is_recurrent():
    dm = np.zeros((40, NV))
    dm[:, ::4] = .4
    H, _ = count(*make(dm))
    assert H["n_hist_recurrent"][GRP, FAINT, :, NV].tolist() == [40] * 4
    assert H["deviating"][GRP, FAINT, 0].tolist() == [200, 0] and not H["k"][GRP, FAINT, 0, KEPT].any()


def test_patch_wide_epoch():
    """All sources deviate at one epoch: the references of the deviating visits do as well."""
    dm = np.zeros((200, NV))
    dm[:, 7] = .3
    H, _ = count(*make(dm), random_visit_share=.2)
    n = H["ref_visits"][GRP]
    assert H["ref_all"][GRP, 1].sum() == 200 == H["ref_all"][GRP, 1, 6]     # 100 or more each
    assert H["ref_deviating"][GRP, 1, FAINT] == n[1] > 0
    assert abs(H["ref_expected"][GRP, 1, FAINT] / n[1] - 1 / NV) < .03
    assert H["ref_share"][GRP, 1, FAINT].tolist() == [0] * 7 + [200]
    single = np.zeros((200, NV))
    single[np.arange(200), np.arange(200) % NV] = .3
    H, _ = count(*make(single), random_visit_share=.2)
    assert H["ref_deviating"][GRP, 1, FAINT] / H["ref_visits"][GRP, 1] < .07


def test_reference_rules():
    """Brute force over time, magnitude, cell and pixel distance."""
    rng = np.random.default_rng(5)
    ns, nv = 120, 8
    t = np.argsort(rng.random((ns, 40)), axis=1)[:, :nv] * 5.0 + rng.choice([0, .25, .5, .75], (ns, nv))
    parts = [make(np.zeros((ns, nv)), np.sort(t, axis=1), c) for c in (S1.DEV, next(
        c for c, p in S1.PART.items() if p == 0 and c > S1.DEV))]
    h, v = ({k: np.concatenate([p[i][k] for p in parts]) for k in parts[0][i]} for i in (0, 1))
    h["ref_g"] = np.rint(rng.uniform(13, 19, 2 * ns) * 65536).astype(np.int32)
    H, _ = count(h, v, random_visit_share=1.0)
    med, tt = h["ref_g"] / 65536, v["t_q"].reshape(-1, nv) / 32
    bits = (h["source_id"] >> 35) & 255
    x, y = (sum(((bits >> (2 * i + o)) & 1) << i for i in range(4)) for o in (0, 1))
    cell = h["source_id"] >> 43
    got_all, got_model = [], []
    for s in np.flatnonzero(med >= 14.5):
        ok = ((np.arange(med.size) != s) & (cell == cell[s]) & (abs(med - med[s]) < 1.5)
              & (np.maximum(abs(x - x[s]), abs(y - y[s])) > 1))
        near = (abs(tt[None] - tt[s][:, None, None]) <= .5).any(2) & ok
        got_all += near.sum(1).tolist()
        got_model += (near & (med >= 14.5)).sum(1).tolist()
    for name, got in (("ref_all", got_all), ("ref_tested", got_model)):
        want = np.bincount(np.searchsorted(T.REF_EDGES, got, side="right"), minlength=7)
        assert H[name][:, 0].sum(0).tolist() == want.tolist()


def brute(n, q, gap):
    res = np.zeros((5, 4))
    for hit in itertools.product((0, 1), repeat=n):
        k = sum(hit)
        best = 0
        for a in range(n):
            for b in range(a, n):
                w = hit[a:b + 1]
                if w[0] and w[-1] and len(w) - sum(w) <= gap:
                    best = max(best, sum(w))
        pos = np.flatnonzero(hit)
        separate = k > 0 and 1 + int((np.diff(pos) > 2).sum())
        p = q ** k * (1 - q) ** (n - k)
        one, single = k - best <= 1, separate < 2
        res[min(best, 4)] += p * np.array([1, one, single, one and single])
    return res


@pytest.mark.parametrize("gap", [0, 1])
def test_expected_runs(gap):
    w = np.zeros(12)
    w[[5, 11]] = 2, 3
    got = T.expected_runs(w, .3, bool(gap))
    assert np.allclose(got, 2 * brute(5, .3, gap) + 3 * brute(11, .3, gap), atol=1e-4, rtol=0)       # run lengths are capped at 6


def test_expected_matches_independent_outliers():
    rng = np.random.default_rng(2)
    H, _ = count(*make(np.where(rng.random((6000, NV)) < .05, .3, 0.)))
    E = T.expectations(H)[GRP, FAINT, 0]
    for m in (STRICT, GAP):
        seen, want = H["longest"][GRP, FAINT, 0, ALL, m], E[ALL, m, :, 0]
        assert (abs(seen - want) < 4 * np.sqrt(want + 1)).all(), (seen, want)
        one = H["span_one_outside"][GRP, FAINT, 0, ALL, m, 2:].sum(1)
        assert (abs(one - E[ALL, m, 2:, 1]) < 4 * np.sqrt(E[ALL, m, 2:, 1] + 1)).all()


def test_scores_and_quantiles():
    dm = np.zeros((50, NV))
    dm[:5, 3:6] = .3
    h, v = make(dm)
    sc = scores(h)
    sc["d1_S"][:5] = 30
    sc["d1_S"][5] = np.nan
    sc = {k: a[::-1][:-1] for k, a in sc.items()}           # other order, one source missing
    H, c = count(h, v, sc)
    s = T.summarise(H, CFG)
    d = s["scores"]["17-18"]["d1_S"]
    assert c["sources_with_scores"] == 49 and d["run_3_or_more"]["sources"] == 4
    assert abs(d["run_3_or_more"]["quantiles"][2] / 30 - 1) < .06
    assert abs(d["all_others"]["quantiles"][2] - 1) < .08 and d["all_others"]["without_score"] == 1
    g = s["groups"]["all"]["fainter"]["0.2"]["all"]
    assert g["gap"]["longest"] == [45, 0, 0, 5, 0] and s["groups"]["G17.0-17.5 D2"]["sources"] == 50


# ------------------------------------------------------------------ files
def stamp(folder, unit, step, files, want, **extra):
    folder.mkdir(exist_ok=True)
    st = {"format": B.STAMP_FORMAT, "step": step, "unit": unit, "want": want, "complete": True,
          "files": {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in files},
          "sizes": {f: (folder / f).stat().st_size for f in files}, "counts": {}, **extra}
    st["content_sha256"] = B.content_sha256(st)
    (folder / B.stamp_name(unit, step)).write_text(json.dumps(st), encoding="utf-8")
    return st["content_sha256"]


def chain(root, cells):
    """A chain tree with one V file per cell; its validation file is unreadable on purpose."""
    (root / "m1").mkdir(parents=True)
    for f in ("cn_table.json", "medvar_table.json"):
        shutil.copy(ROOT / "experiments" / "S2" / f, root / "m1")
    shutil.copy(ROOT / "experiments" / "S2" / "config.json", root / "m1" / "frozen.json")
    stems = [stem_(i) for i in range(len(cells))]
    m1 = stamp(root / "m1", "m1", "M1", [], {}, frozen_config_file="frozen.json",
               frozen_config_sha256=B.config_sha(root / "m1" / "frozen.json"),
               shards=[{"name": f"{s}.parquet", "input_sha256": s} for s in stems])
    for stem, cell in zip(stems, cells):
        dm = np.zeros((40, NV))
        dm[:3, 5:8] = .3
        h, v = make(dm, cell=cell)
        j2, j4 = root / "j2", root / "j4"
        j2.mkdir(exist_ok=True)
        j4.mkdir(exist_ok=True)
        VP._write_parquet(j2 / f"{stem}.dev.src.parquet", h)
        VP._write_parquet(j2 / f"{stem}.dev.v.parquet", v)
        VP._write_parquet(j4 / f"{stem}.dev.b.parquet", scores(h))
        for d, f in ((j2, f"{stem}.val.v.parquet"), (j4, f"{stem}.val.b.parquet")):
            (d / f).write_bytes(b"not to be opened")
        sha = stamp(j2, stem, "J2", [f"{stem}.dev.src.parquet", f"{stem}.dev.v.parquet",
                                     f"{stem}.val.v.parquet"], {"m1_sha256": m1, "input_sha256": stem})
        stamp(j4, stem, "J4", [f"{stem}.dev.b.parquet", f"{stem}.val.b.parquet"], {"j2_sha256": sha})
    names = "".join(f"{s}.parquet\n" for s in sorted(stems))
    return hashlib.sha256(names.encode("ascii")).hexdigest()


KW = {"allow_dirty": True, "min_free_gb": 0.0, "log": lambda s: None}


@pytest.fixture
def context_with(monkeypatch):
    """The run with the file list of the test tree (the workers do not check the list)."""
    def use(sha):
        monkeypatch.setattr(X, "load_config", lambda: {**CFG, "files_sha256": sha})
    return use


def test_run_resume_summary(tmp_path, context_with, capsys):
    with pytest.raises(B.ChainError, match="file list"):
        chain(tmp_path / "other", [S1.DEV])
        X.run(tmp_path / "other", tmp_path / "o", **KW)
    context_with(chain(tmp_path / "c", [S1.DEV, S1.DEV]))
    out = tmp_path / "out"
    first = X.run(tmp_path / "c", out, only=stem_(0), **KW)
    assert B.ok(first), first["units"]
    with pytest.raises(B.ChainError):
        X.summary(tmp_path / "c", out, allow_dirty=True)            # incomplete
    m = X.run(tmp_path / "c", out, workers=2, threads=1, **KW)
    assert B.ok(m) and m["totals"]["skipped"] == 1 and m["counts"]["sources_counted"] == 80
    doc = X.summary(tmp_path / "c", out, allow_dirty=True)
    X.show(doc)
    assert doc["groups"]["all"]["fainter"]["0.1"]["all"]["strict"]["longest"] == [74, 0, 0, 6, 0]
    ids = {str(s >> k) for s in make(np.zeros((40, NV)))[0]["source_id"].tolist() for k in (0, 35)}
    text = capsys.readouterr().out + "".join(p.read_text() for p in out.glob("*.json"))
    assert not any(i in text for i in ids)
    lock = json.loads((out / X.LOCK).read_text())
    (out / X.LOCK).write_text(json.dumps({**lock, "code_sha256": "x"}))
    with pytest.raises(B.ChainError, match="belongs to another"):
        X.run(tmp_path / "c", out, **KW)


@pytest.mark.parametrize("cell", [S1.VAL, S1.HELD])
def test_val_and_held_out_refused(tmp_path, context_with, cell):
    context_with(chain(tmp_path / "c", [cell]))
    m = X.run(tmp_path / "c", tmp_path / "out", **KW)
    assert not B.ok(m) and not list((tmp_path / "out").glob("*.counts.json"))
    err = m["units"][0]["error"]
    assert "validation cell" in err if cell == S1.VAL else "HoldoutViolation" in err, err


def test_edited_scores_refused(tmp_path, context_with):
    context_with(chain(tmp_path / "c", [S1.DEV]))
    f = tmp_path / "c" / "j4" / f"{stem_(0)}.dev.b.parquet"
    f.write_bytes(f.read_bytes() + b"x")
    assert not B.ok(X.run(tmp_path / "c", tmp_path / "out", **KW))
