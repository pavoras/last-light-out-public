"""Dips of main-sequence stars found in ZTF (Tzanidakis et al. 2025, ApJ 991, 118) beside the range of this search.

    py scripts/s9_compare_ztf.py digitise --figure FILE.pdf   depth and duration of the candidates from their Fig. 6
    py scripts/s9_compare_ztf.py lookup --list FILE.txt --manifest FILE.tsv   catalogue values of the listed stars
    py scripts/s9_compare_ztf.py summary                      experiments/S9/ztf.json

FILE.pdf: MS_dippers_timescale_depth.pdf of the source of arXiv:2508.03964v1; FILE.txt: the machine-readable table of the
journal (apjadf5bbt2_mrt.txt). Both are named with their sha256 in experiments/S9/config.json; other files are refused.

The published list has no depth, duration or apparent brightness, and the figure has no names. The two tables written
here, ztf_dips.csv (figure) and ztf_stars.csv (list and gaia_source), can therefore not be joined star by star. The markers are the
values the authors plot; ``_from``/``_to`` are the ends of their bars, ``depth_bar`` marks a bar of depth with a length.
Stars of our sample are counted from catalogue values only. No light curve is read and no value derived from one is asked for;
stars in test files or held-out cells are given as a number and are not marked in the table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lastlightout import archive, holdout, s9, testlock  # noqa: E402
from t015_lookup import GAIA, kinds  # noqa: E402

HERE = ROOT / "experiments" / "S9"
CONFIG, DIPS, STARS, RESULT = HERE / "config.json", HERE / "ztf_dips.csv", HERE / "ztf_stars.csv", HERE / "ztf.json"
LIST = ["source_id", "ra", "dec", "mg0", "bp_rp0", "distance_kpc", "mjd_deepest", "dips"]


def load(path, want):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != want:
        raise ValueError(f"{Path(path).name}: not the file named in the configuration")
    return data


# ------------------------------------------------------------------ figure
def convert(points, bars, c):
    """Table of the candidates from marker centres (x, y) and error bars (x0, y0, x1, y1) in the units of the page, in the order in
    which they are drawn: all bars of duration, all bars of depth, those of the legend."""
    rows, n = [], len(points) - 1
    if len(bars) != 2 * n + 2 or math.dist(points[-1], c["legend_marker"]) > 0.1:
        raise ValueError("not the markers and bars of the figure")
    for (x, y), flat, up in zip(points, bars[:n], bars[n:]):
        if max(abs(flat[1] - y), abs(flat[3] - y), abs(up[0] - x), abs(up[2] - x)) > 0.05:
            raise ValueError("a bar beside its marker")
        ys = sorted((up[1], up[3]), reverse=True)
        d = [10 ** ((v - c["x_1d"]) / c["x_per_dex"]) for v in (x, flat[0], flat[2])]
        f = [(c["y_0"] - v) / c["y_per_unit"] for v in (y, *ys)]
        rows.append([*d, *f, -2.5 * math.log10(1 - f[0]), ys[0] - ys[1] > 0.1])
    names = ["duration_d", "duration_from_d", "duration_to_d", "depth_flux", "depth_from_flux", "depth_to_flux", "depth_mag",
             "depth_bar"]
    return pd.DataFrame(rows, columns=names).sort_values(["duration_d", "depth_flux"]).reset_index(drop=True)


def digitise(path, cfg):
    import pymupdf
    c = cfg["ztf"]["figure"]
    page = pymupdf.open(stream=load(path, c["sha256"]), filetype="pdf")[0]
    grey = [d for d in page.get_drawings() if d["color"] and np.allclose(d["color"], c["colour"], atol=0.002)]
    points = [((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2) for d in grey if d["type"] == "fs"]
    bars = [(*d["items"][0][1], *d["items"][0][2]) for d in grey if d["type"] == "s"]
    t = convert(points, bars, c)
    if len(t) != cfg["ztf"]["candidates"]:
        raise ValueError(f"{len(t)} candidates in the figure")
    t.round({k: 1 if k.startswith("duration") else 3 for k in t.columns[:-1]}).to_csv(DIPS, index=False, lineterminator="\n")


# ------------------------------------------------------------------ list
def published(text):
    """The machine-readable table as a frame."""
    rows = [x.split() for x in text.splitlines() if x[:19].strip().isdigit()]
    d = pd.DataFrame([[int(r[0]), *map(float, r[1:7]), int(r[7])] for r in rows], columns=LIST)
    if d.source_id.duplicated().any():
        raise ValueError("a star is listed twice")
    return d


def in_population(d, p):
    """Conditions of the population that the catalogue can tell: no number of visits, no neighbours, mean instead of median G."""
    kind, _ = kinds(d)
    return (d.g_cat >= p["g"][0]) & (d.g_cat < p["g"][1]) & (d.snr > p["min_snr"]) & (kind == "main_sequence") & (d.ruwe < p["max_ruwe"])


def matches(m):
    """DR4 number of every DR3 number: the one marked as probable match, two of them are refused."""
    m = m[m.probable_match.astype(str).str.lower() == "true"]
    if m.dr3_source_id.duplicated().any() or m.source_id.duplicated().any():
        raise ValueError("a star with two matches")
    return m[["dr3_source_id", "source_id"]].rename(columns={"source_id": "source_id_dr4"})


def lookup(path, manifest, cfg):
    d = published(load(path, cfg["ztf"]["list_sha256"]).decode("ascii"))
    if len(d) != cfg["ztf"]["candidates"]:
        raise ValueError(f"{len(d)} stars in the list")

    def ask(query):
        return archive.tap_sync(query, manifest_path=str(manifest))[0]
    m = ask("SELECT dr3_source_id, source_id, probable_match, angular_distance FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN "
            f"({','.join(map(str, d.source_id))})")
    d = d.merge(matches(m), "left", left_on="source_id", right_on="dr3_source_id").drop(columns="dr3_source_id")
    if d.source_id_dr4.isna().any():
        raise ValueError(f"{int(d.source_id_dr4.isna().sum())} listed stars have no match in DR4")
    g = ask(f"SELECT source_id, {GAIA} FROM gaiadr4.gaia_source WHERE source_id IN ({','.join(map(str, d.source_id_dr4))})")
    d = d.merge(g.rename(columns={"source_id": "source_id_dr4", "ra": "ra4", "dec": "dec4"}), "left", "source_id_dr4", validate="one_to_one")
    off = np.hypot((d.ra4 - d.ra) * np.cos(np.radians(d.dec)), d.dec4 - d.dec) * 3600
    if not off.max() <= cfg["ztf"]["max_offset_arcsec"] or off.isna().any():
        raise ValueError(f"a star is not in gaia_source, or {off.max():.1f} arcsec from its listed place")
    d["in_population"] = in_population(d, cfg["ztf"]["population"])
    out = d[["source_id", "source_id_dr4", *LIST[1:], "g_cat", "bp_rp", "parallax", "snr", "ruwe", "in_population"]].rename(columns={"g_cat": "g", "snr": "parallax_over_error"})
    out.round({"g": 3, "bp_rp": 3, "parallax": 3, "parallax_over_error": 1, "ruwe": 3}).to_csv(STARS, index=False, lineterminator="\n")


# ------------------------------------------------------------------ counts
def sample_part(ids):
    """Part of the 10 % sample of every star: s1, open, test, held-out (any file of the sample), or none."""
    lo, hi, paths, _ = testlock.ranges()
    at = np.searchsorted(lo, ids, side="right") - 1
    inside = (at >= 0) & (ids <= hi[np.maximum(at, 0)])
    out = np.array([testlock.role(paths[i]) if ok else "none" for i, ok in zip(at, inside)], object)
    out[inside & holdout.is_held_out(ids)] = "held-out"
    return out


def in_range(d, b):
    return d.depth_mag.between(*b["depth_mag"]) & d.duration_d.between(*b["duration_d"])


def rate(k, n):
    lo, hi = s9.poisson_interval(k)
    return {"stars": k, "per_million": 1e6 * k / n, "low": 1e6 * lo / n, "high": 1e6 * hi / n}


def summary(cfg):
    d, s, z = pd.read_csv(DIPS), pd.read_csv(STARS), cfg["ztf"]
    part = sample_part(s.source_id_dr4.to_numpy(np.int64))
    m = in_range(d, cfg["headline"])
    return {"candidates": len(d), "stars_searched": z["stars"],
            "other_number_in_dr4": int((s.source_id != s.source_id_dr4).sum()),
            "with_several_dips": {"list": int((s.dips > 1).sum()), "figure, with a bar of depth": int(d.depth_bar.sum())},
            "in_headline_range": rate(int(m.sum()), z["stars"]),
            "in_headline_range, no bar of depth": rate(int((m & ~d.depth_bar).sum()), z["stars"]),
            "quantiles": {k: d[k].quantile([0, .25, .5, .75, 1]).round(3).tolist() for k in ("duration_d", "depth_flux", "depth_mag")},
            "g": s.g.quantile([0, .5, 1]).round(2).tolist(), "distance_kpc": s.distance_kpc.quantile([0, .5, 1]).round(2).tolist(),
            "population_by_catalogue": int(s.in_population.sum()),
            "in_sample": {k: {"stars": int((part == k).sum()), "population_by_catalogue": int((s.in_population & (part == k)).sum())}
                          for k in ("s1", "open", "test", "held-out")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Comparison with the dips found in ZTF")
    ap.add_argument("cmd", choices=("digitise", "lookup", "summary"))
    ap.add_argument("--figure", type=Path)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--manifest", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "digitise" and not a.figure or a.cmd == "lookup" and not (a.list and a.manifest):
        ap.error("--figure, or --list and --manifest, needed")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if a.cmd == "digitise":
        digitise(a.figure, cfg)
    elif a.cmd == "lookup":
        lookup(a.list, a.manifest, cfg)
    else:
        out = summary(cfg)
        RESULT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
