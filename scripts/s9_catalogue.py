"""Catalogue of the 11 selected stars in ``catalogue/``: identifiers, positions, measured behaviour, one value per
visit, figures. Reads only the saved outputs of steps 7 and 9 on the listed stars, no file of the sample."""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REF_EPOCH, JD0 = 2017.5, 2455197.5              # gaia_source.ref_epoch of DR4; zero of the observation times, JD (TCB)
INK, SOFT, GRID, SHADE = "#191919", "#666666", "#e4e4e4", "#ececec"
BANDS = {"G": ("g", INK), "BP": ("bp", "#257de0"), "RP": ("rp", "#f47230")}

# What the visits show, written by hand from the tables. Days are days since J2010.0, depths against the usual level.
NOTES = {
    254224547389430912: "Fades slowly from about day 2,800, is 0.10 mag fainter near day 3,170 and has only partly recovered "
                        "(0.04-0.07 mag fainter) when the data end on day 3,573. A full recovery is not seen.",
    2015036889636032128: "Five visits between days 1,855 and 2,027 are 0.09-0.24 mag fainter; the next one is back within 0.04 mag. "
                         "The last visit of all (day 3,657) is again 0.13 mag fainter. Classified as a young star, which can explain it.",
    2199393279881922304: "Smooth single dip: fainter from about day 1,930, 0.09 mag at days 2,028-2,052, back by about day 2,340. One visit "
                         "on day 1,956 is 0.64 mag brighter in G alone and is probably a faulty measurement.",
    3081176144784466432: "Fainter by 0.06-0.14 mag from day 2,634 to 3,063, normal before and after. Classified as a solar-like variable "
                         "with a rotation period of 5.88 d, so slow changes of its star spots are a possible cause.",
    5309016534966182656: "Declines slowly from about day 2,150, is 0.07-0.17 mag fainter and uneven between days 2,469 and 2,717, and is back "
                         "by day 2,786 at a level about 0.03 mag below that of the first year.",
    5525022019495435776: "Drops within about 60 days to 0.34-0.42 mag below its level (days 3,163-3,177), stays 0.15-0.26 mag fainter until "
                         "day 3,380 and is back by day 3,478. Varies by up to 0.09 mag at other times. Listed as a young star in VSX.",
    345006167314358656: "Not a long dim: an eclipsing binary with a period of 0.30 d (DR4). Two of the visits in the run and one outside it "
                        "(day 2,411) fell into eclipses of 0.35-0.52 mag; the others in the run are at most 0.09 mag fainter.",
    733517432756388864: "Fainter by 0.07-0.17 mag from day 2,003 to 2,752, back by about day 2,920. Only three visits precede the run and "
                        "the third is already fainter, so its beginning and the level before it are poorly known. Classified as a solar-like variable.",
    3051567396162524928: "Fainter by 0.06-0.16 mag from day 1,974 to 2,510, back by day 2,660. Classified as a solar-like variable in DR4 "
                         "and as RS CVn type in VSX, so star spots are a possible cause.",
    5288693711775341312: "Drops within 32 days by about 1.8 mag and stays 0.9-2.2 mag fainter from day 1,924 to 2,208, back by day 2,270. "
                         "Known cataclysmic star of VY Scl type (VSX); this low state was reported in October 2015 (ATel 8190, 8191).",
    5622056463272520064: "Already fading at the first visit (day 1,768), 0.14 mag fainter at days 1,886-1,932, then recovers gradually until "
                         "about day 2,520. The beginning is not in the data. Classified as a solar-like variable.",
}


def sexagesimal(ra, dec, sep=""):
    """J name (truncated, as IAU names are) from degrees."""
    h = int(ra / 15 * 3600 * 100)
    d = int(abs(dec) * 3600 * 10)
    return (f"J{h // 360000:02d}{h // 6000 % 60:02d}{h // 100 % 60:02d}.{h % 100:02d}"
            f"{'-' if dec < 0 else '+'}{d // 36000:02d}{d // 600 % 60:02d}{d // 10 % 60:02d}.{d % 10}")


def load(folders):
    """One dict per star, in the order of the committed list."""
    import pandas as pd
    with open(ROOT / "experiments/S9/selected_stars.csv", encoding="utf-8") as f:
        listed = list(csv.DictReader(x for x in f if not x.startswith("#")))
    t = {n: pd.concat([pd.read_parquet(Path(d) / f"{n}.parquet") for d in folders]).set_index("source_id")
         for n in ("stars", "gaia_source", "labels", "vari_eclipsing_binary")}
    z = pd.concat([pd.read_parquet(Path(d) / "ztf.parquet", columns=["star"]) for d in folders]).star.value_counts()
    out = []
    for r in listed:
        i = int(r["source_id"])
        out.append({"id": i, "list": r, "v": t["stars"].loc[i], "g": t["gaia_source"].loc[i], "lab": t["labels"].loc[i],
                    "ecl": t["vari_eclipsing_binary"].frequency.get(i), "ztf": int(z.get(i, 0))})
    if {s["id"] for s in out} != set(NOTES) or len(t["stars"]) != len(out):
        raise SystemExit("the folders do not hold the listed stars")
    return out


def num(x, digits):
    return "" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def star_row(s):
    g, b, r = s["g"], s["lab"], s["list"]
    period = 1 / s["ecl"] if s["ecl"] else b.rotation_period_d
    kind = "eclipses" if s["ecl"] else "rotation" if period is not None and np.isfinite(period) else ""
    j = s["v"]
    return {
        "gaia_dr4_source_id": s["id"], "name": "Gaia " + sexagesimal(g.ra, g.dec), "ra_deg": f"{g.ra:.7f}", "dec_deg": f"{g.dec:.7f}",
        "ref_epoch": REF_EPOCH, "other_name": r["vsx"].split(",")[0] if "MASTER" in r["vsx"] else "",
        "search": "sealed files (blind)" if r["files"] == "sealed" else "open files (not blind)",
        "g_mag": num(g.g_cat, 3), "bp_rp": num(g.bp_rp, 3), "parallax_mas": num(g.parallax, 4),
        "parallax_error_mas": num(g.parallax / g.snr, 4), "ruwe": num(g.ruwe, 3),
        "run_first_day": num(b.t_first, 1), "run_last_day": num(b.t_last, 1), "run_first_year": num(2010 + b.t_first / 365.25, 2),
        "run_last_year": num(2010 + b.t_last / 365.25, 2), "depth_g_mag": num(b.depth, 3), "duration_d": num(b.duration, 0),
        "usual_g_mag": num(b.level, 3), "visits": len(j.v_t), "visits_faint_in_run": int(b.n_faint_in),
        "visits_faint_outside": int(b.n_faint_out), "statistic_l": num(b.L, 2), "scatter_outside_mag": num(b.scatter_outside, 3),
        "error_scale": num(b.s, 1), "colour_ratio": num(b.colour, 2), "gaia_dr4_class": b.classes or "",
        "vsx_type": {"no entry": ""}.get(r["vsx"], r["vsx"].split(", ")[-1]), "period_d": num(period, 4), "period_kind": kind,
        "ztf_points": s["ztf"], "verdict": r["verdict"], "labels": r["labels"], "behaviour": NOTES[s["id"]]}


def visit_rows(s):
    v, first, last = s["v"], s["lab"].t_first, s["lab"].t_last
    for k, t in enumerate(v.v_t):
        row = {"gaia_dr4_source_id": s["id"], "day": f"{t:.3f}", "bjd_tcb": f"{JD0 + t:.3f}"}
        for n, (b, _) in BANDS.items():
            m, e = v[f"v_{b}"][k], v[f"v_e{b}"][k]
            ok = np.isfinite(m)
            row |= {f"{n.lower()}_mag": num(m, 4), f"{n.lower()}_error": num(e, 4),
                    f"{n.lower()}_transits": int(v[f"v_n_{b}"][k]) if ok else 0}
        yield row | {"in_run": int(first <= t <= last)}


def write(path, rows):
    rows = list(rows)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def panel(ax, s, band, limits=None):
    """Change of one band against its median outside the run; points beyond the limits as triangles at the edge."""
    b, colour = BANDS[band]
    v, first, last = s["v"], s["lab"].t_first, s["lab"].t_last
    t, m, e = (np.asarray(v[k], float) for k in ("v_t", f"v_{b}", f"v_e{b}"))
    y = m - np.nanmedian(m[(t < first) | (t > last)])
    ax.axvspan(first, last, color=SHADE, lw=0, zorder=0)
    ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=1)
    if limits is None:
        a = y[np.isfinite(y)]
        lo, hi = np.percentile(a, [6, 94])
        inside = a[(a > lo - 2 * (hi - lo)) & (a < hi + 2 * (hi - lo))]
        limits = inside.min(), inside.max()
        pad = 0.08 * (limits[1] - limits[0])
        limits = limits[0] - pad, limits[1] + pad
    lo, hi = limits
    ok = (y >= lo) & (y <= hi)
    ax.errorbar(t[ok], y[ok], e[ok], fmt="o", ms=4, lw=0.8, color=colour, mec="white", mew=0.4, zorder=3)
    for far, mark, at in ((y < lo, "^", lo), (y > hi, "v", hi)):
        if far.any():
            ax.plot(t[far], np.full(far.sum(), at), mark, ms=6, mfc="white", mec=colour, zorder=4, clip_on=False)
    ax.set_ylim(hi, lo)
    ax.set_xlim(1640, 3700)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#c8c8c8")
    ax.tick_params(length=0, colors=SOFT, labelsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    return int((~ok & np.isfinite(y)).sum())


def years(ax):
    top = ax.secondary_xaxis("top", functions=(lambda d: 2010 + d / 365.25, lambda y: (y - 2010) * 365.25))
    top.set_xticks(range(2015, 2021))
    top.tick_params(length=0, colors=SOFT, labelsize=8.5)
    top.spines["top"].set_visible(False)


def figures(stars, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, axs = plt.subplots(4, 3, figsize=(13, 11.5), layout="constrained")
    for ax, s in zip(axs.flat, stars):
        panel(ax, s, "G")
        ax.set_title(f"{s['id']}  ({s['list']['files']})", loc="left", fontsize=9.5, color=INK)
    axs.flat[-1].axis("off")
    axs.flat[-1].text(0, 0.95, "Grey: the run of faint visits the search found.\nOne point per visit; bars are formal errors.\n"
                      "Open triangles: points beyond the scale.\nEvery panel has its own scale.", va="top", fontsize=10, color=SOFT)
    fig.supylabel("Change in G (mag), fainter is down", fontsize=10, color=SOFT)
    fig.supxlabel("Days since J2010.0", fontsize=10, color=SOFT)
    fig.savefig(out / "overview.png", dpi=110, metadata={"Software": None})
    plt.close(fig)
    for s in stars:
        fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, layout="constrained")
        beyond = 0
        for ax, band in zip(axs, BANDS):
            beyond += panel(ax, s, band)
            ax.set_ylabel(f"Change in {band} (mag)", fontsize=9.5, color=SOFT)
        years(axs[0])
        axs[-1].set_xlabel("Days since J2010.0", fontsize=9.5, color=SOFT)
        axs[0].set_title(f"Gaia DR4 {s['id']}", loc="left", fontsize=11.5, color=INK)
        if beyond:
            axs[-1].annotate("Open triangles: points beyond the scale", (1, 1.02), xycoords="axes fraction", ha="right", fontsize=8.5, color=SOFT)
        fig.savefig(out / f"{s['id']}.png", dpi=100, metadata={"Software": None})
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folders", nargs=2, required=True, help="saved outputs: open files, sealed files")
    ap.add_argument("--out", type=Path, default=ROOT / "catalogue")
    a = ap.parse_args(argv)
    stars = load(a.folders)
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    write(a.out / "stars.csv", map(star_row, stars))
    write(a.out / "light_curves.csv", (r for s in stars for r in visit_rows(s)))
    figures(stars, a.out / "figures")
    print(len(stars), "stars,", sum(len(s["v"].v_t) for s in stars), "visits")


if __name__ == "__main__":
    main()
