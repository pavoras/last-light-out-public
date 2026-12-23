"""Tests of T013 (src/lastlightout/t013.py, scripts/t013.py) on synthetic V data only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from samplenames import stem as stem_  # noqa: E402
import s2_batch as B  # noqa: E402
import t013 as X  # noqa: E402
import test_s2p1 as S1  # noqa: E402
import test_t012 as Q  # noqa: E402
from lastlightout import t012 as T, t013 as U  # noqa: E402

CFG = X.load_config()
NV, NS = 40, 200


def field(plant, *, nv=NV, bands=(1., 1.), n_xp=3, ns=NS):
    """Quiet field with the offsets ``plant(dm)``; BP and RP follow G by the factors ``bands``."""
    dm = np.zeros((ns, nv))
    plant(dm)
    h, v = Q.make(dm, noise=.003)
    for b, f in zip(("bp", "rp"), bands):
        h[f"ref_{b}"][:], h[f"k_{b}"][:] = round(17 * 65536), 12
        v[f"{b}_q"] = np.rint(f * dm.ravel() * 4096).astype(np.int16)
        v[f"e{b}_q"] = np.full(dm.size, round(12 * np.log2(.01 / 1e-5)), np.uint8)
    v["n_xp"][:] = n_xp | n_xp << 4
    return h, v


def survey(h, v, **kw):
    rows, lc, hist, counts = U.survey(h, v, Q.TABLE, CFG, 1)
    return rows, counts, {(r["definition"], r["source_id"]): r for r in rows if r["kind"] == "run"}, lc, hist


def doubts(r):
    return [k for k in U.DOUBT if r[k]]


def test_planted_dip_kept():
    def plant(dm):
        dm[50, 10:14] = .3
    h, v = field(plant)
    rows, counts, runs, lc, hist = survey(h, v)
    sid = int(h["source_id"][50])
    assert set(runs) == {("loose", sid), ("t012", sid)} and counts["controls"] == 2
    r = runs["t012", sid]
    assert r["survives"] and not doubts(r) and not r["shared_some"] and r["refs_min"] >= 100
    assert (r["run_visits"], r["span_d"], r["visits_before"], r["visits_after"]) == (4, 120, 10, 26)
    assert r["gap_before_d"] == r["gap_after_d"] == 40 and abs(r["depth"] - .3) < .01
    assert r["bp_state"] == r["rp_state"] == "same" and abs(r["bp_ratio"] - 1) < .05
    assert not any(r[k] for k in ("visits_lt32", "recurrent", "at_edge", "deviates_elsewhere"))
    c = [x for x in rows if x["kind"] == "control"]
    assert len(c) == 4 and all(x["partner"] == sid and x["survives"] and abs(x["depth"]) < .02 for x in c)
    assert all(abs(x["t_start"] - r["t_start"]) <= 40 and x["run_visits"] == 4 for x in c)
    assert len(np.unique(lc["source_id"])) == 3 and hist.sum() == NS
    assert all(set(x) == set(U.COLUMNS) for x in rows)


def test_patch_artefact_recognised():
    """An epoch at which part of the patch is faint, and one at which all of it moves."""
    def part(dm):
        dm[::4, 10:14] = .3
    rows, _, runs, *_ = survey(*field(part))
    t = [r for (d, _), r in runs.items() if d == "t012"]
    assert len(t) == 50 and all(r["shared_share"] == 1 and r["shared_lost"] and r["left_visits"] == 0 for r in t)
    assert all(r["common_same_cell"] == 49 and r["common_other_cells"] == 0 for r in t)

    def shift(dm):
        dm[:, 10:14] = .09                      # below every floor
        dm[50, 10:14] = .3
    _, _, runs, *_ = survey(*field(shift))
    r, = [r for (d, _), r in runs.items() if d == "t012"]
    assert r["ref_faint_max"] == 0 and abs(r["ref_shift_median"] - .09) < .01 and r["shared_lost"]


def test_dip_in_a_patch_with_an_artefact():
    """The artefact removes its own epoch only; the dip around it is kept."""
    def plant(dm):
        dm[::4, 12] = .3
        dm[50, 10:15] = .3
    h, v = field(plant)
    _, _, runs, *_ = survey(h, v)
    r = runs["t012", int(h["source_id"][50])]
    assert r["shared_visits"] == 1 and r["shared_some"] and r["survives"] and not r["shared_lost"]
    assert (r["run_visits"], r["left_visits"], r["left_span_d"]) == (5, 4, 160)


def test_sparse_and_untestable():
    def plant(dm):
        dm[5, 4:8] = .3
    h, v = field(plant, nv=12)
    r = survey(h, v)[2]["t012", int(h["source_id"][5])]
    assert r["visits_lt16"] and r["visits_lt32"] and r["survives"]
    h, v = field(plant, nv=12, ns=15)
    r = survey(h, v)[2]["t012", int(h["source_id"][5])]
    assert r["shared_untestable"] and r["untestable_visits"] == 4 and r["survives"]


def test_colour_states():
    def plant(dm):
        dm[50, 10:14] = .3
    for bands, n, want in (((0., 1.), 3, ("absent", "same")), ((-.5, .5), 3, ("opposite", "same")),
                           ((1., 1.), 2, ("unknown", "unknown"))):
        h, v = field(plant, bands=bands, n_xp=n)
        r = survey(h, v)[2]["t012", int(h["source_id"][50])]
        assert (r["bp_state"], r["rp_state"]) == want
        assert r["bp_contradicts"] == (want[0] != "same" and n > 2) and r["colour_unknown"] == (n == 2)
        assert abs(r["bp_depth_any"] - .3 * bands[0]) < .01


def test_neighbour_transits_recurrence():
    def plant(dm):
        dm[50, 10:14] = .3
        dm[51, 10:14] = -.3
        dm[80, [5, 6, 20, 21, 35, 36]] = .3
    h, v = field(plant)
    pix = h["source_id"] >> 35
    h["source_id"][51] = (pix[50] << 35) + (h["source_id"][50] & 0xffff) + 1        # same pixel
    assert (np.diff(h["source_id"]) > 0).all()
    v["n_g"][50 * NV + 10:50 * NV + 14] = 1 | 1 << 4
    _, _, runs, *_ = survey(h, v)
    r = runs["t012", int(h["source_id"][50])]
    assert r["neighbour_deviates"] and r["neighbour_deviating_visits"] == 4 and r["same_pixel"] == 1
    assert r["single_transit"] and r["flagged_transits"] and r["survives"]
    r = runs["loose", int(h["source_id"][80])]
    assert r["recurrent"] and r["separate_runs"] == 3 and r["median_interval_d"] == 600
    assert r["faint_elsewhere"] == 4 and ("t012", r["source_id"]) not in runs


def test_runs_and_tail_agree():
    rng = np.random.default_rng(4)
    from scipy.stats import binom
    off = np.arange(0, 20 * 401, 20)
    t = np.sort(rng.uniform(0, 1000, (400, 20)), 1).ravel()
    hit = rng.random(t.size) < .35
    r, span = T.runs(off, t, np.ones(t.size, bool), hit, np.arange(400))
    for s in range(400):
        k = slice(off[s], off[s + 1])
        a, b, size, sep = U.longest_run(hit[k], t[k])
        assert (size, sep) == (r[s, 3], r[s, 1])
        assert size == 0 or np.isclose(t[k][b] - t[k][a], span[s, 1])
    for k, n, p in ((3, 20, .004), (0, 5, .1), (30, 200, .1)):
        assert np.isclose(U.binom_tail(k, n, p), binom.sf(k - 1, n, p))


def test_t012_definition_matches_t012_counts():
    rng = np.random.default_rng(7)
    dm = np.where(rng.random((3000, NV)) < .06, .3, 0.)
    h, v = Q.make(dm)
    H, _ = Q.count(h, v)
    want = H["span_one_outside"].sum(0)[Q.FAINT, 2, Q.KEPT, Q.GAP, 3:, 2].sum()
    assert survey(h, v)[1]["t012_sources"] == want > 0


# ------------------------------------------------------------------ files
@pytest.fixture
def context_with(monkeypatch):
    def use(sha):
        monkeypatch.setattr(X, "load_config", lambda: {**CFG, "files_sha256": sha})
    return use


def test_run_resume_outputs(tmp_path, context_with, capsys):
    with pytest.raises(B.ChainError, match="repository"):
        X.run(tmp_path, ROOT / "experiments" / "x", **Q.KW)
    context_with(Q.chain(tmp_path / "c", [S1.DEV, S1.DEV]))
    c, out = tmp_path / "c", tmp_path / "out"
    assert B.ok(X.run(c, out, only=stem_(0), **Q.KW))
    with pytest.raises((B.ChainError, OSError)):
        X.summary(c, out, allow_dirty=True)             # incomplete
    m = X.run(c, out, **Q.KW)
    assert B.ok(m) and m["totals"]["skipped"] == 1, m["units"]
    assert m["counts"]["loose_sources"] == 6 and m["counts"]["controls"] == 12
    doc = X.summary(c, out, allow_dirty=True)
    X.show(doc)
    d = doc["definitions"]["loose"]
    assert d["run"]["all"]["sources"] == 6 and d["control"]["all"]["sources"] == 12
    assert sum(d["run"]["combinations"].values()) == 6 and d["run"]["all"]["per_million"] == 75000
    n = X.ids(c, out, allow_dirty=True)
    rows = list(csv.DictReader(open(out / "ids.csv")))
    text = capsys.readouterr().out + (out / "summary.json").read_text()
    assert len(rows) == n and sum(r["kind"] == "run" for r in rows) == 3    # same sources in both files
    assert not any(r["source_id"] in text for r in rows)
    got = X.sheet(c, out, definition="loose", allow_dirty=True)
    assert got["panels"] == got["sources"] + 12 and len(list((out / "sheet_loose").iterdir())) == 1
    key = list(csv.DictReader(open(out / "sheet_loose_key" / "key.csv")))
    assert [int(k["number"]) for k in key] == list(range(1, got["panels"] + 1))


@pytest.mark.parametrize("cell", [S1.VAL, S1.HELD])
def test_val_and_held_out_refused(tmp_path, context_with, cell):
    context_with(Q.chain(tmp_path / "c", [cell]))
    m = X.run(tmp_path / "c", tmp_path / "out", **Q.KW)
    assert not B.ok(m) and not list((tmp_path / "out").glob("*.parquet"))
    err = m["units"][0]["error"]
    assert "validation cell" in err if cell == S1.VAL else "HoldoutViolation" in err, err
