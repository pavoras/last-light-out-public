"""Step 9: limit, its coverage, refusals, and the comparison with the dips found in ZTF. Synthetic inputs only."""
import hashlib
import io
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
from lastlightout import s9, testlock  # noqa: E402

ORDER = {"expected": 0.9, "low": 0.3, "high": 1.5, "others_high": 0.1}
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
    head = [{"hosts_set": s, "shape": a, "convention": "fully_inside", "recovered": x, "recovered_without_parallax_below_limit": x - 0.04}
            for s in s9.SETS for a, x in (("box", 0.84), ("fast_fall", 0.83), ("gaussian", 0.37), ("gaussian_total", 0.83))]
    rows = [{"hosts_set": s, "group": q, "set": "headline", "shape": shape, "convention": conv, "recovered": x, "low": x - 0.02, "high": x + 0.02}
            for s in s9.SETS for q, x in (("all", 0.8), ("G14.5-16", 0.9), ("G17-18", 0.8), ("G18-19", 0.7), ("n32-47", 0.3), ("density low", 0.2))
            for shape in ("box", "fast_fall", "gaussian") for conv in ("all_starts", "fully_inside")]
    text, table = (("# note\n" + pd.DataFrame(d).to_csv(index=False)).encode() for d in (v, rows))
    docs = {"stars": {"applied": True, "files": CFG["files"][role], "population": {"RUWE given": n[0], "missing RUWE allowed": n[1]}, **lin},
            "selected": {"role": role, **lin, "selected": {"RUWE given": k[0], "missing RUWE allowed": k[1]}},
            "completeness": {"role": role, **lin, "least_favourable": least, "headline": head,
                             "bootstrap_sha256": hashlib.sha256(text).hexdigest(), "table_sha256": hashlib.sha256(table).hexdigest()},
            "expected": {**lin, "sets": {"all": ORDER, "missing RUWE allowed": {**ORDER, "high": 1.9}}}}
    return {**{p[a]: json.dumps(d).encode() for a, d in docs.items()}, p["bootstrap"]: text, p["table"]: table}


def reader(files):
    def read(path, name):
        data = files[Path(path).relative_to(ROOT).as_posix()]
        return data, hashlib.sha256(data).hexdigest()
    return read


def changed(files, role, name, /, **new):
    p = CFG["inputs"][role][name]
    return {**files, p: json.dumps({**json.loads(files[p]), **new}).encode()}


def table_of(files, role, change):
    """The files with another table by brightness and its hash."""
    p = CFG["inputs"][role]["table"]
    data = change(pd.read_csv(io.BytesIO(files[p]), comment="#")).to_csv(index=False).encode()
    return changed({**files, p: data}, role, "completeness", table_sha256=hashlib.sha256(data).hexdigest())


def locked(files, left_out=None, drop=(), marks=("stars", "expected", "selected")):
    """The files with a lock on all but the results on the test files, which carry its hash."""
    test = set(CFG["inputs"]["test"].values())
    if left_out is not None:
        files = {**files, CFG["left_out"]: json.dumps(left_out).encode()}
    held = {**{k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k not in test}, "experiments/S9/config.json": "cfg"}
    files = {**files, CFG["lock"]: json.dumps({"inputs": {k: v for k, v in held.items() if k not in drop}}).encode()}
    for name in marks:
        files = changed(files, "test", name, lock_sha256=hashlib.sha256(files[CFG["lock"]]).hexdigest())
    return files


def final(k=(0, 0), k_open=(0, 0), cfg=CFG, change=lambda f: f, **kw):
    files = {**inputs("open", k_open, n=(2_300_000, 2_400_000)), **change(inputs("test", k))}
    return L.result(cfg, "test", reader(locked(files, **kw)), "cfg")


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


# ------------------------------------------------------------------ result
def test_weaker_limit_is_quoted():
    r = L.result(CFG, "open", reader(inputs(k=(0, 2))))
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


def text_of(r):
    return " ".join(r["sentences"])


@pytest.mark.parametrize("k,words", [
    ((0, 0), ["none was selected", "No such star was found"]),
    ((1, 1), ["one was selected", "no larger than random order"]),
    ((9, 9), ["9 were selected", "with a RUWE and with a missing RUWE allowed is larger than random order"])])
def test_sentences(k, words):
    text = text_of(L.result(CFG, "open", reader(inputs(k=k))))
    assert all(w in text for w in words) and "Of 1.30 million" in text and text.startswith("This result is not blind")


def test_sentences_say_what_was_measured():
    text = text_of(L.result(CFG, "open", reader(inputs())))
    for w in ("in the catalogue", "falls to its full depth at once", "first tenth of the duration", "loss in G magnitude at the faintest moment",
              "first to the last moment below the normal level", "recovered in 37 % of cases if its width at half depth", "in 83 % if its total length", "as frequent among the stars in which they are harder to find"):
        assert w in text
    f = inputs()
    head = json.loads(f[CFG["inputs"]["open"]["completeness"]])["headline"]
    for bad in (head[:3], [*head[:3], {**head[3], "recovered": float("nan")}, *head[4:]]):
        with pytest.raises((KeyError, ValueError)):
            L.result(CFG, "open", reader(changed(f, "open", "completeness", headline=bad)))


@pytest.mark.parametrize("k,sets,words,no_words", [
    ((0, 1), ("all", "missing RUWE allowed"), ["no larger than random order"], ["No such star was found"]),
    ((1, 9), ("all", "missing RUWE allowed"), ["with a missing RUWE allowed is larger"], ["no larger", "with a RUWE and"]),
    ((1, 2), ("all",), ['missing for the count "missing RUWE allowed"', "not computed"], ["no larger", "is larger"]),
    ((9, 9), ("all",), ["The number of stars with a RUWE is larger"], ["no larger"]),
    ((2, 2), ("missing RUWE allowed",), ['missing for the count "RUWE given"'], ["no larger"]),
    ((0, 0), (), ["No such star was found"], ["no larger"])])
def test_both_counts_are_judged(k, sets, words, no_words):
    f = changed(inputs(k=k), "open", "expected", sets={s: ORDER for s in sets})
    text = text_of(L.result(CFG, "open", reader(f)))
    assert all(w in text for w in words) and not any(w in text for w in no_words)


@pytest.mark.parametrize("x,want", [(2.301, "2.4"), (2.3, "2.3"), (12.01, "13"), (0.411, "0.42"), (99.5, "100")])
def test_printed_limit_is_rounded_up(x, want):
    assert s9.up(x) == want


def test_final_result_is_blind_and_of_the_test_files_alone():
    r = final(k_open=(1, 1))
    assert r["blind"] and r["files"] == 1116 and not r["files_left_out"] and r["stars"]["ruwe_given"] == 1_300_000
    assert not [k for k in r if "together" in k] and "not blind" not in text_of(r)


def test_files_left_out_are_named():
    from lastlightout import testlock
    a, b = [p for p, role in testlock.roles().values() if role == "test"][:2]
    free = next(p for p, role in testlock.roles().values() if role == "open")
    fewer = lambda n: lambda d: changed(d, "test", "stars", files=1116 - n)     # noqa: E731
    r = final(left_out={a: "checksum differs at the source"}, change=fewer(1))
    assert r["files"] == 1115 and list(r["files_left_out"]) == [a] and a in text_of(r)
    for bad, n in (({a: "x"}, 0), ({a: "x"}, 2), ({}, 0), ({free: "x"}, 1), ({a: ""}, 1), ({a: "x", Path(a).name: "x"}, 2)):
        with pytest.raises(ValueError):
            final(left_out=bad, change=fewer(n))
    with pytest.raises(ValueError):                        # present, but not in the lock
        final(left_out={b: "x"}, drop=(CFG["left_out"],), change=fewer(1))


def test_everything_fixed_must_be_in_the_lock():
    for path in ("experiments/S9/config.json", *(CFG["inputs"]["open"][k] for k in ("bootstrap", "table", "selected"))):
        with pytest.raises(ValueError, match=path):
            final(drop=(path,))
    for marks in (("stars", "expected"), ("expected", "selected"), ("stars", "selected")):
        with pytest.raises(ValueError, match="another lock"):
            final(marks=marks)


@pytest.mark.parametrize("n,want", [(2_300_000, 12), (2_000_000, 11), (2_199_999, 11), (2_200_000, 12)])
def test_ending_number(n, want):
    r = L.ending(CFG, reader(inputs(n=(n, n))))
    assert r["ends_at"] == want and r["ends_at"] > 5e-6 * n >= r["ends_at"] - 1
    with pytest.raises(ValueError):
        L.ending(CFG, reader(changed(inputs(), "open", "stars", files=1817)))


@pytest.mark.parametrize("name,new", [
    ("stars", {"files": 1817}), ("stars", {"applied": False}), ("stars", {"population_sha256": "other"}),
    ("stars", {"population": {"RUWE given": 0, "missing RUWE allowed": 0}}),
    ("selected", {"role": "test"}), ("selected", {"search_sha256": "other"}),
    ("selected", {"selected": {"RUWE given": 2, "missing RUWE allowed": 1}}), ("selected", {"selected": {"RUWE given": None, "missing RUWE allowed": 1}}),
    ("completeness", {"role": "s1"}), ("completeness", {"bootstrap_sha256": "other"}), ("completeness", {"table_sha256": "other"}), ("expected", {"population_sha256": "other"})])
def test_inputs_that_do_not_fit_are_refused(name, new):
    with pytest.raises((ValueError, TypeError)):
        L.result(CFG, "open", reader(changed(inputs(), "open", name, **new)))


def test_completeness_with_a_zero_or_a_missing_draw_is_refused():
    cfg = {**CFG, "bootstrap": 201}
    with pytest.raises(ValueError):
        L.result(cfg, "open", reader(inputs()))
    with pytest.raises(ValueError):
        L.result(CFG, "open", reader(inputs(c=0.1, sd=0.1)))


def test_all_dims_in_the_brightness_class_with_the_lowest_recovery():
    f = table_of(inputs(k=(0, 2)), "open", lambda d: d.assign(low=np.where((d.group == "G18-19") & (d["shape"] == "box"), 0.6, d.low)))
    r = L.result(CFG, "open", reader(f))
    b = r["further_limits"]["brightness_class"]
    assert (b["set"], b["shape"], b["class"], b["classes_with_too_few_hosts"]) == ("missing_ruwe_allowed", "box", "G18-19", [])
    assert b["limit_per_million"] == pytest.approx(6.296 / 1.39 / 0.6, rel=1e-3)
    assert "in stars of G 18-19" in text_of(r) and "(70 %, at least 60 %)" in text_of(r)


def test_a_brightness_class_without_a_value_is_named():
    values = ["set", "shape", "convention", "recovered", "low", "high"]
    r = L.result(CFG, "open", reader(table_of(inputs(), "open", lambda d: d.astype({"set": object}).mask(
        d.columns.isin(values) & (d.group == "G14.5-16").to_numpy()[:, None]))))
    assert r["further_limits"]["brightness_class"]["classes_with_too_few_hosts"] == ["G14.5-16"] and "for a value: G 14.5-16." in text_of(r)
    for drop in (lambda d: d[~d.group.str.startswith("G")], lambda d: d.assign(low=0.0), lambda d: d.assign(low=np.nan)):
        with pytest.raises(ValueError):
            L.result(CFG, "open", reader(table_of(inputs(), "open", drop)))


def test_losses_in_parallax_raise_the_limit_by_their_share():
    r = L.result(CFG, "open", reader(inputs(k=(1, 1))))
    p = r["further_limits"]["parallax_losses"]
    first = {(x["set"], x["shape"]): x["limit_per_million"] for x in r["limits"] if (x["convention"], x["cell"]) == ("fully_inside", "headline")}
    assert p["limit_per_million"] == pytest.approx(max(v * (0.84 / 0.80 if s == "box" else 0.83 / 0.79) for (_, s), v in first.items()))
    head = json.loads(inputs()[CFG["inputs"]["open"]["completeness"]])["headline"]
    for bad in ({**head[0], "recovered_without_parallax_below_limit": 0.9}, {k: v for k, v in head[0].items() if "without" not in k}):
        with pytest.raises((KeyError, ValueError)):
            L.result(CFG, "open", reader(changed(inputs(), "open", "completeness", headline=[bad, *head[1:]])))


def test_random_order_at_its_upper_end():
    assert not s9.above_order(0, 0.1) and not s9.above_order(4, 1.5) and s9.above_order(5, 1.5)
    r = L.result(CFG, "open", reader(inputs()))
    assert r["expected_from_order"]["ruwe_given"] == {"value": 0.9, "low": 0.3, "high": 1.6}
    assert r["expected_from_order"]["missing_ruwe_allowed"]["high"] == pytest.approx(2.0)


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


def test_uncommitted_input_is_refused(capsys, monkeypatch, tmp_path):
    blobs = testlock._blobs
    monkeypatch.setattr(testlock, "_blobs", lambda names: [
        b"another version" if n.endswith("selected_test.json") else x for n, x in zip(names, blobs(names))])
    monkeypatch.setattr(L, "HERE", tmp_path)
    assert L.main(["limit", "--group", "test"]) == 2
    err = capsys.readouterr().err
    assert "refused" in err and "selected_test.json: not committed" in err and not list(tmp_path.iterdir())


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
