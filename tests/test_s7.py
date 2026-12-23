"""Labels and inspection of the selected stars: rules on synthetic series."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s7_inspect as I  # noqa: E402
import s7_labels as L  # noqa: E402
from lastlightout import s7  # noqa: E402

CFG = L.load_config()
SEARCH = L.load_config(L.S5)["search"]


def times(rng, n=60):
    """Visits in pairs, 0.25 d apart or less, over the data window."""
    t = np.sort(rng.uniform(1700, 3700, n // 2))
    return np.sort(np.r_[t, t + 0.25])


def test_verdict_takes_an_explained_label_first():
    assert s7.verdict([]) == "unexplained"
    assert s7.verdict(["no_colour"]) == "undecidable"
    assert s7.verdict(["no_colour", "active"]) == "explained"
    with pytest.raises(ValueError):
        s7.verdict(["other"])


def test_period_finds_eclipses_and_no_period_in_noise():
    rng = np.random.default_rng(3)
    t = times(rng, 160)
    e = np.full(t.size, 0.01)
    noise = rng.normal(0, 0.01, t.size)
    p = s7.period(t, noise + 0.3 * ((t / 3.7) % 1 < 0.15), e, 1, CFG["period"])
    assert p["found"]
    k = p["period_d"] / 3.7
    assert min(abs(k - r) for r in (0.5, 1, 2, 3)) < 0.01
    assert not s7.period(t, noise, e, 1, CFG["period"])["found"]
    assert s7.period(t[:10], noise[:10], e[:10], 1, CFG["period"]) is None


def test_a_deep_run_is_not_a_period():
    rng = np.random.default_rng(3)
    t = times(rng, 80)
    e = np.full(t.size, 0.01)
    x = rng.normal(0, 0.01, t.size) + 1.2 * np.exp(-(((t - 2700) / 90) ** 4))      # edges reach beyond the faint visits
    out = s7.away(t, 2640, 2760, CFG["period"]["run_margin_d"])
    assert not ((t[out] > 2540) & (t[out] < 2860)).any() and out.sum() > 60
    assert not s7.period(t[out], x[out], e[out], 1, CFG["period"])["found"]


def visits_with_dim(noise, depth):
    """Visits of a star of G 16 with a dim in all bands; ``noise``: largest change outside the dim."""
    rng = np.random.default_rng(8)
    t = np.linspace(1700, 3650, 50) + rng.uniform(-9, 9, 50)
    dim = depth * ((t > 2500) & (t < 2900))
    v = {k: np.zeros(50) for k in L.VISITS}
    v.update(t=t, n_g=np.full(50, 2.0), n_bp=np.full(50, 2.0), n_rp=np.full(50, 2.0))
    shared = noise * rng.permutation(np.linspace(-1, 1, 50)) * (dim == 0)
    for m, e in (("g", "eg"), ("bp", "ebp"), ("rp", "erp")):
        v[m], v[e] = 16 + dim + shared, np.full(50, 0.004)
    return v


@pytest.mark.parametrize("noise,depth,share,name", [(0.002, 0.3, "1/3", "active_not_explaining"), (0.075, 0.2, "1/3", "active_not_explaining"),
                                                    (0.075, 0.2, "3/10", "active")])
def test_active_explains_only_with_scatter(noise, depth, share, name):
    """A run needs every faint visit beyond 3 times the scatter, so equal errors and a flat dim stay just below 1/3."""
    import pandas as pd
    rows = {t: pd.DataFrame({"cls": []}) for t in L.TABLES}
    rows["vari_rotation_modulation"] = pd.DataFrame({"best_rotation_period": [3.0]})
    cfg = {**CFG, "active": {**CFG["active"], "min_scatter_share": share}, "search": SEARCH}
    v = visits_with_dim(noise, depth)
    names, values = L.labels_of(v, 1, rows, (v["t"], np.arange(50) * 37.0 % 360), cfg, L.load_config(ROOT / CFG["colour"]["config"]))
    assert name in names and len({"active", "active_not_explaining"} & set(names)) == 1
    assert L.earlier(names) == "explained"
    assert s7.verdict(["active_not_explaining"]) == "unexplained"
    assert s7.verdict(["active_not_explaining", "no_colour"]) == "undecidable"


@pytest.mark.parametrize("shared,name", [(0, None), (1, "shared_epochs_not_explaining"), (99, "shared_epochs")])
def test_shared_epochs_explain_only_if_the_star_is_lost_without_them(shared, name):
    import pandas as pd
    v = visits_with_dim(0.002, 0.3)
    in_dim = np.flatnonzero(v["g"] > 16.1)
    assert in_dim.size > SEARCH["k_min"] + 1
    some = in_dim[1:1 + shared]
    v["testable"][some], v["many"][some], v["shift"][some] = 1, 1, 0.3
    names, values = L.labels_of(v, 1, {t: pd.DataFrame({"cls": []}) for t in (*L.TABLES, "vari_rotation_modulation")},
                                (v["t"], np.arange(50) * 37.0 % 360), {**CFG, "search": SEARCH}, L.load_config(ROOT / CFG["colour"]["config"]))
    assert [n for n in names if n.startswith("shared")] == ([name] if name else [])
    assert values["shared_visits"] == some.size and (values["L_without_shared"] >= SEARCH["level"]) == (name != "shared_epochs")
    assert (L.earlier(names) == "explained") == (shared > 0)
    assert s7.verdict(["shared_epochs"]) == "explained" and s7.verdict(["shared_epochs_not_explaining"]) == "unexplained"


def test_match_widens_and_groups_have_equal_numbers():
    import pandas as pd
    cfg = L.load_config(I.CONFIG)
    n = 200
    cand = pd.DataFrame({"source_id": np.arange(n), "file": "f", "g": np.r_[np.full(n - 60, 16.0), np.full(60, 18.3)], "visits": 50})
    flat, hosts = I.pick([(16.1, 50), (18.9, 50)], cand, cfg)
    assert len(flat) == cfg["min_group"] == len({h["slot"] for h in hosts})
    assert {f["match_step"] for f in flat if f["survivor"] == 0} == {0} and {f["match_step"] for f in flat if f["survivor"]} == {2}
    ids = [s["source_id"] for s in flat + hosts]
    assert len(set(ids)) == len(ids)
    few = 2 * cfg["min_group"]                                          # enough for the slots, none left for spares
    flat, hosts = I.pick([(16.0, 50)], cand[:few], cfg)
    assert len(flat) == len(hosts) == cfg["min_group"] and {s["match_step"] for s in flat + hosts} == {0}
    with pytest.raises(RuntimeError):
        I.pick([(16.0, 50)], cand[:3], cfg)


def test_judges_do_not_get_the_part_for_readers():
    text = I.for_judges(L.text(I.INSTRUCTIONS))
    assert "undecidable" in text and not any(w in text for w in ("planted", "control", "overstate", "purity"))
    with pytest.raises(RuntimeError):
        I.for_judges("no mark")


def test_match_angles_takes_the_nearest_transit():
    a = s7.match_angles(np.array([1.0, 2.0, 5.0]), np.array([2.04, 1.01, 1.97, np.nan]), np.array([40.0, 10.0, 30.0, 5.0]), 0.05)
    assert a[0] == 10 and a[1] == 30 and np.isnan(a[2])
    assert np.isnan(s7.match_angles(np.array([1.0]), np.empty(0), np.empty(0), 0.05)).all()
    assert s7.match_angles(np.array([1.0]), np.array([1.0]), np.array([7.0]), 0.05)[0] == 7


def test_scan_angle_effect_dim_and_coverage():
    rng = np.random.default_rng(5)
    n = 60
    angle, e = rng.uniform(0, 360, n), np.full(n, 0.01)
    inside = np.zeros(n, bool)
    wave = 0.15 - 0.15 * np.cos(2 * np.radians(angle))
    inside[np.flatnonzero(wave > 0.25)[:5]] = True          # the run lies where the wave is faint
    noise = rng.normal(0, 0.01, n)
    a = s7.scan_angle(wave + noise, e, inside, angle, 0.25, CFG["angle"])
    assert a["covered"] and a["effect"]
    b = s7.scan_angle(noise + 0.25 * inside, e, inside, angle, 0.25, CFG["angle"])
    assert b["covered"] and not b["effect"]
    away = np.where(inside, angle, 10.0)
    assert not s7.scan_angle(noise, e, inside, away, 0.25, CFG["angle"])["covered"]
    assert not s7.scan_angle(noise, e, inside, np.full(n, np.nan), 0.25, CFG["angle"])["covered"]


def test_published_events(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "stars.csv"
    a.write_text("source,source_id\nx,7\ny,7\n")
    b.write_text("source_id\n7\n8\n")
    assert L.published({"published": {str(a): {"id": "source_id", "name": "source"}, str(b): {"id": "source_id", "name": None}}}) == {7: "stars, x, y", 8: "stars"}


def test_roles_and_locks():
    with pytest.raises(RuntimeError):
        L.require([], [], "test", None)
    with pytest.raises(RuntimeError):
        L.require([], [], "s1", {"a": 1})


def test_common_judgement_and_end_point():
    assert s7.combine("jump", "jump") == "jump"
    assert s7.combine("jump", "flat") == "jump or flat"
    assert s7.combine("smooth change", "flat") == "undecidable"
    assert s7.combine("undecidable", "flat") == "undecidable"
    p = s7.purity(["smooth change"] * 2 + ["jump", "flat", "jump or flat", "undecidable"])
    assert (p["judged"], p["smooth"], p["artefacts"], p["undecidable"]) == (5, 2, 3, 1)
    assert p["low"] < 0.4 < p["high"]
    assert s7.end_point(p) and not s7.end_point(s7.purity(["jump"] * 4))
    assert not s7.end_point(s7.purity(["jump"] * 3 + ["smooth change"] * 3))
    assert s7.purity([])["purity"] is None


def test_evaluate(tmp_path):
    (tmp_path / "key").mkdir()
    stars = {f"s{i}": {"group": I.GROUPS[i % 3], "ruwe_given": i != 0} for i in range(18)}
    (tmp_path / "key" / "key.json").write_text(json.dumps(
        {"role": "s1", "level": 3, "config_sha256": L.X.sha(I.CONFIG), "stars": stars}))
    of = {"survivor": "jump", "flat": "flat", "planted": "Smooth change"}

    def form(name, rows):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([I.FORM, *rows])
        return tmp_path / name
    a = form("a.csv", [(n, of[s["group"]], "x") for n, s in stars.items()])
    d = I.evaluate(tmp_path, [a, a])
    assert d["end_point"]["judged"] == 5 and d["share_of_smooth_changes"]["survivor"]["judged"] == 6
    assert d["end_point"]["more_than_half_artefacts"] and d["share_of_smooth_changes"]["planted"]["purity"] == 1
    for bad in ([(n, "", "x") for n in stars], [(n, "flat", "") for n in stars], [("s0", "flat", "x")]):
        with pytest.raises(RuntimeError):
            I.evaluate(tmp_path, [a, form("b.csv", bad)])
