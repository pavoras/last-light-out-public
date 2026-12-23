"""Step 9: limit, its coverage, refusals, and the comparison with the dips found in ZTF. Synthetic inputs only."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import s9_compare_ztf as Z  # noqa: E402
import s9_limit as L  # noqa: E402
from lastlightout import s9  # noqa: E402

CFG = {**json.loads((ROOT / "experiments" / "S9" / "config.json").read_text(encoding="utf-8")), "bootstrap": 200}


def inputs(role="open", k=(0, 0), n=(1_300_000, 1_390_000), c=0.75, sd=0.01, seed=1):
    """Documents of one group, by path of the configuration."""
    rng, p = np.random.default_rng(seed), CFG["inputs"][role]
    lin = {"population_sha256": f"pop-{role}", "search_sha256": f"search-{role}"}
    v, least = {}, []
    for s in s9.SETS:
        for i, shape in enumerate(("box", "fast_fall", "gaussian")):
            for conv in ("all_starts", "centre_inside", "fully_inside"):
                for cell, drop in zip(s9.CELLS, (0, 0.1)):
                    v[f"{s} {shape} {conv} {cell}"] = c - drop - 0.05 * i + sd * rng.standard_normal(CFG["bootstrap"])
                least.append({"hosts_set": s, "shape": shape, "convention": conv, "depth_mag": 0.2, "duration_d": 300.0})
    text = ("# note\n" + pd.DataFrame(v).to_csv(index=False)).encode()
    docs = {"stars": {"applied": True, "files": CFG["files"][role], "population": {"RUWE given": n[0], "missing RUWE allowed": n[1]}, **lin},
            "selected": {"role": role, **lin, "selected": {"RUWE given": k[0], "missing RUWE allowed": k[1]}},
            "completeness": {"role": role, **lin, "least_favourable": least, "bootstrap_sha256": hashlib.sha256(text).hexdigest(),
                             "search_settings": {"level": 5}, "completeness_settings": "x", "code_sha256": "y"},
            "expected": {**lin, "sets": {"all": {"expected": 0.9, "low": 0.3, "high": 1.5, "others_high": 0.1}}}}
    return {**{p[a]: json.dumps(d).encode() for a, d in docs.items()}, p["bootstrap"]: text}


def reader(files, judged=(0, 0), undecidable=0):
    n = sum(judged)
    p = {"judged": n, "undecidable": undecidable, "smooth": judged[0], "artefacts": judged[1]}
    if n + undecidable:
        files = {**files, CFG["inputs"]["purity"]: json.dumps({"role": "open", "share_of_smooth_changes": {"survivor": p}}).encode()}

    def read(path, name):
        data = files[Path(path).relative_to(ROOT).as_posix()]
        return data, hashlib.sha256(data).hexdigest()
    return read


def changed(files, role, name, **new):
    p = CFG["inputs"][role][name]
    return {**files, p: json.dumps({**json.loads(files[p]), **new}).encode()}


# ------------------------------------------------------------------ formula
@pytest.mark.parametrize("k", [0, 1, 5, 20])
def test_limit_without_uncertainty_is_the_textbook_one(k):
    assert s9.upper(k, [1e6]) == pytest.approx(stats.chi2.ppf(0.95, 2 * k + 2) / 2 / 1e6, rel=1e-6)


@pytest.mark.parametrize("k", [0, 1, 5, 20])
def test_uncertainty_never_lowers_the_limit(k):
    e = 1e6 * (0.7 + 0.05 * np.random.default_rng(3).standard_normal(2000))
    assert s9.upper(k, e) > s9.upper(k, [e.mean()])


@pytest.mark.parametrize("e", [[], [0.0, 1.0], [np.nan, 1.0], [-1.0]])
def test_no_completeness_no_limit(e):
    with pytest.raises(ValueError):
        s9.upper(0, e)


def test_two_sided_interval():
    lo, hi = s9.poisson_interval(9)
    assert (lo, hi) == (pytest.approx(4.115, abs=1e-3), pytest.approx(17.085, abs=1e-3))
    assert s9.poisson_interval(0) == (0.0, pytest.approx(-math.log(0.025)))
    assert s9.lower(9, [1.0], 0.975) == pytest.approx(lo, rel=1e-6) and s9.lower(0, [1.0], 0.975) == 0


def test_coverage():
    cfg = {**CFG, "bootstrap": 2000}
    share = np.geomspace(0.3, 10, 400) / 1e6
    for n, c, sd in ((1_200_000, 0.6, 0.0), (1_400_000, 0.9, 0.0075), (1_300_000, 0.75, 0.03)):
        assert s9.coverage(share, n, c, sd, cfg)[0].min() >= 0.95


def test_coverage_agrees_with_drawn_samples():
    n, c, share, rng = 1_300_000, 0.7, 3e-6, np.random.default_rng(5)
    want = s9.coverage([share], n, c, 0.0, CFG)[0][0]
    k = rng.binomial(n, share * c, 20000)
    limit = np.array([s9.upper(i, [n * c]) for i in range(k.max() + 1)])
    assert np.mean(limit[k] >= share) == pytest.approx(want, abs=0.006)


def test_rate_needs_the_lower_bound_of_the_purity():
    e = 1e6 * np.ones(50)
    assert s9.purity(0, 0)["value"] is None and s9.rate(3, e, 0, 0) is None
    assert s9.rate(3, e, 5, 0) is None and s9.rate(0, e, 9, 0) is None
    r = s9.rate(3, e, 6, 0)
    assert r["value"] == pytest.approx(3e-6) and r["low"] < s9.poisson_interval(3)[0] / 1e6 and r["high"] > s9.poisson_interval(3)[1] / 1e6


# ------------------------------------------------------------------ result
def test_weaker_limit_is_quoted():
    r = L.result(CFG, "open", reader(inputs(k=(0, 2)), undecidable=2))
    w = r["weakest"]["share of stars"]
    assert (w["headline"]["set"], w["headline"]["shape"]) == ("missing_ruwe_allowed", "fast_fall")
    assert w["headline"]["limit_per_million"] == max(x["limit_per_million"] for x in r["limits"] if x["cell"] == "headline"
                                                     and x["convention"] == "fully_inside")
    assert w["least_favourable"]["limit_per_million"] > w["headline"]["limit_per_million"]
    assert w["headline"]["limit_per_million"] == pytest.approx(6.296 / 1.39 / 0.70, rel=0.01)
    assert not r["blind"] and "gaussian" not in {x["shape"] for x in r["limits"]}


def test_per_star_year_uses_all_starts():
    r = L.result(CFG, "open", reader(inputs()))
    a = next(x for x in r["limits"] if (x["set"], x["shape"], x["convention"], x["cell"]) == ("ruwe_given", "box", "all_starts", "headline"))
    years = (2005 + 900 / math.log(4)) / 365.25
    assert a["exposure"] == pytest.approx(1.3e6 * a["completeness"] * years)
    b = next(x for x in r["limits"] if (x["set"], x["shape"], x["convention"], x["cell"]) == ("ruwe_given", "box", "all_starts", "least_favourable"))
    assert b["exposure"] == pytest.approx(1.3e6 * b["completeness"] * 2305 / 365.25)


@pytest.mark.parametrize("k,judged,words", [
    ((0, 0), (0, 0), ["none was selected", "No such star was found", "No rate is given"]),
    ((1, 1), (1, 0), ["one was selected", "no larger than random order", "No rate is given"]),
    ((9, 9), (9, 0), ["9 were selected", "larger than random order", "in a million stars had a dim"])])
def test_sentences(k, judged, words):
    text = " ".join(L.result(CFG, "open", reader(inputs(k=k), judged))["sentences"])
    assert all(w in text for w in words) and "Of 1.30 million" in text


@pytest.mark.parametrize("x,want", [(2.301, "2.4"), (2.3, "2.3"), (12.01, "13"), (0.411, "0.42"), (99.5, "100")])
def test_printed_limit_is_rounded_up(x, want):
    assert s9.up(x) == want


def test_open_and_test_together():
    files = {**inputs("open", (1, 1), n=(2_300_000, 2_400_000)), **inputs("test")}
    r = L.result(CFG, "test", reader(files, undecidable=1))
    both = r["open_and_test_together"]
    assert r["blind"] and not both["blind"] and both["stars"]["ruwe_given"] == 3_600_000 and both["selected"]["ruwe_given"] == 1
    assert both["weakest"]["share of stars"]["headline"]["limit_per_million"] < r["weakest"]["share of stars"]["headline"]["limit_per_million"]
    other = changed(files, "test", "completeness", search_settings={"level": 6})
    assert "stars" not in L.result(CFG, "test", reader(other, undecidable=1))["open_and_test_together"]


@pytest.mark.parametrize("name,new", [
    ("stars", {"files": 1817}), ("stars", {"applied": False}), ("stars", {"population_sha256": "other"}),
    ("stars", {"population": {"RUWE given": 0, "missing RUWE allowed": 0}}),
    ("selected", {"role": "test"}), ("selected", {"search_sha256": "other"}),
    ("selected", {"selected": {"RUWE given": 2, "missing RUWE allowed": 1}}), ("selected", {"selected": {"RUWE given": None, "missing RUWE allowed": 1}}),
    ("completeness", {"role": "s1"}), ("completeness", {"bootstrap_sha256": "other"}), ("expected", {"population_sha256": "other"})])
def test_inputs_that_do_not_fit_are_refused(name, new):
    with pytest.raises((ValueError, TypeError)):
        L.result(CFG, "open", reader(changed(inputs(), "open", name, **new)))


def test_completeness_with_a_zero_or_a_missing_draw_is_refused():
    cfg = {**CFG, "bootstrap": 201}
    with pytest.raises(ValueError):
        L.result(cfg, "open", reader(inputs()))
    with pytest.raises(ValueError):
        L.result(CFG, "open", reader(inputs(c=0.1, sd=0.1)))


@pytest.mark.parametrize("judged,undecidable", [((1, 0), 0), ((2, 1), 0), ((0, 0), 0)])
def test_every_selected_star_must_be_inspected(judged, undecidable):
    with pytest.raises((ValueError, KeyError)):
        L.result(CFG, "open", reader(inputs(k=(1, 2)), judged, undecidable))


def test_random_order_at_its_upper_end():
    assert not s9.above_order(0, 0.1) and not s9.above_order(4, 1.5) and s9.above_order(5, 1.5)
    r = L.result(CFG, "open", reader(inputs()))
    assert r["expected_from_order"] == {"value": 0.9, "low": 0.3, "high": 1.6}


def test_selected_stars_are_counted(tmp_path):
    from lastlightout import testlock
    lo, _, _, test = testlock.ranges()
    free = [int(x) for x in lo[~test][:3]]
    for name in ("population", "search"):
        (tmp_path / f"{name}.parquet").write_bytes(name.encode())
    pd.DataFrame({"source_id": free, "ruwe_given": [True, False, True]}).to_parquet(tmp_path / "survivors.parquet")
    d = L.selected(tmp_path, "open")
    assert d["selected"] == {"RUWE given": 2, "missing RUWE allowed": 3} and d["search_sha256"] == hashlib.sha256(b"search").hexdigest()
    pd.DataFrame({"source_id": free[:0], "ruwe_given": np.zeros(0, bool)}).astype({"source_id": "int64"}).to_parquet(tmp_path / "survivors.parquet")
    assert L.selected(tmp_path, "open")["selected"] == {"RUWE given": 0, "missing RUWE allowed": 0}
    pd.DataFrame({"source_id": [int(lo[test][0])], "ruwe_given": [True]}).to_parquet(tmp_path / "survivors.parquet")
    with pytest.raises(testlock.LockedFile):
        L.selected(tmp_path, "test")


def test_uncommitted_input_is_refused(capsys):
    assert L.main(["limit", "--group", "test"]) == 2 and "refused" in capsys.readouterr().err


# ------------------------------------------------------------------ ZTF
def test_figure_is_converted():
    c = CFG["ztf"]["figure"]
    x = [c["x_1d"] + c["x_per_dex"] * math.log10(d) for d in (400, 300, 600)]
    y = [c["y_0"] - c["y_per_unit"] * f for f in (0.25, 0.2, 0.3)]
    m = tuple(c["legend_marker"])
    bars = [(x[1], y[0], x[2], y[0]), (x[0], y[1], x[0], y[2]), (m[0] - 6, m[1], m[0] + 6, m[1]), (m[0], m[1] + 6, m[0], m[1] - 6)]
    t = Z.convert([(x[0], y[0]), m], bars, c)
    assert len(t) == 1 and t.duration_d[0] == pytest.approx(400) and t.duration_to_d[0] == pytest.approx(600)
    assert t.depth_flux[0] == pytest.approx(0.25) and t.depth_to_flux[0] == pytest.approx(0.3) and t.depth_mag[0] == pytest.approx(0.3123, abs=1e-3)
    assert t.depth_bar[0] and Z.in_range(t, CFG["headline"]).all()
    with pytest.raises(ValueError):
        Z.convert([(x[0], y[0]), m], [bars[1], bars[0], *bars[2:]], c)


def test_list_is_read_and_matched():
    d = Z.published("Table\n   1- 19 I19    ---   source_id\n---\n 446400591305341056  49.0259  54.0903 3.696 0.781 1.1  59055.467 1 \n")
    assert d.source_id.tolist() == [446400591305341056] and d.dips.tolist() == [1] and d.distance_kpc[0] == 1.1
    m = pd.DataFrame({"dr3_source_id": [1, 1, 2], "source_id": [5, 6, 2], "probable_match": ["true", "false", "true"]})
    assert Z.matches(m).source_id_dr4.tolist() == [5, 2]
    with pytest.raises(ValueError):
        Z.matches(m.assign(probable_match="true"))


def test_public_table_of_candidates():
    r, s = Z.summary(CFG), pd.read_csv(Z.STARS)
    assert r == json.loads(Z.RESULT.read_text(encoding="utf-8")) and len(s) == r["candidates"] == 81
    assert not {"role", "part", "file"} & set(s.columns)          # nothing marks the stars in test files or held-out cells


def test_part_of_the_sample():
    from lastlightout import holdout, testlock
    lo, hi, paths, test = testlock.ranges()
    ids = np.array([lo[0] - 1, *lo[:200]])
    part = Z.sample_part(ids)
    held = holdout.is_held_out(ids[1:])
    assert part[0] == "none" and (part[1:][held] == "held-out").all() and ((part[1:] == "test") == (test[:200] & ~held)).all()
