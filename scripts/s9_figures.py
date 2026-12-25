"""Two figures of the result: share of planted dims recovered, and the limits. Reads only committed tables."""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lastlightout import s9  # noqa: E402

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
DEPTHS = {"0.2": "#84b9f3", "0.3": "#257de0", "0.5": "#0e3d7e"}
SHAPES = {"box": "Box: drops at once, returns at once", "fast_fall": "Fast fall: drops fast, recovers steadily"}


def fainter(mag):
    return f"{100 * (1 - 10 ** (-0.4 * float(mag))):.0f} % fainter"


def axes_style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.tick_params(length=0, colors=SOFT, labelsize=10)
    ax.set_axisbelow(True)


def recovery(plt, path_in, path_out):
    with open(path_in, encoding="utf-8") as f:
        rows = list(csv.DictReader(x for x in f if not x.startswith("#")))
    rows = [r for r in rows if r["convention"] == "fully_inside" and r["hosts_set"] == "ruwe_given"
            and r["group"] == "all" and r["set"] == "fixed"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    for ax, (shape, title) in zip(axs, SHAPES.items()):
        axes_style(ax)
        ax.axvspan(300, 1200, color="#f4f4f4", lw=0, zorder=0)
        for depth, colour in DEPTHS.items():
            p = sorted((float(r["duration_d"]), 100 * float(r["recovered"]), 100 * float(r["low"]), 100 * float(r["high"]))
                       for r in rows if r["shape"] == shape and float(r["depth_mag"]) == float(depth))
            if len(p) != 4:
                raise SystemExit(f"{shape} {depth}: {len(p)} durations instead of 4")
            x, y, lo, hi = zip(*p)
            ax.fill_between(x, lo, hi, color=colour, alpha=0.12, lw=0)
            ax.plot(x, y, color=colour, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=fainter(depth))
        ax.set_xscale("log")
        ax.set_xticks([200, 300, 600, 1200], ["200", "300", "600", "1,200"])
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("duration of the planted dim (days)", color=SOFT, fontsize=10)
    axs[0].text(600, 4, "range of the question", ha="center", color=SOFT, fontsize=9)
    axs[1].legend(loc="lower right", bbox_to_anchor=(1, 0.08), frameon=False, fontsize=10, labelcolor=INK, title="depth of the dim",
                  title_fontproperties={"size": 10})
    fig.suptitle("Share of planted dims that the search recovers, whole dim inside the data", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path_out, dpi=160, facecolor="white")
    plt.close(fig)


def bounds(plt, test, opened, ztf, path_out):
    def worst(d, cell):
        return max(x["limit_per_million"] for x in d["limits"] if x["cell"] == cell and x["convention"] == "fully_inside")
    z = ztf["in_headline_range"]
    k = {n: d["selected"] if isinstance(d["selected"], int) else d["selected"]["ruwe_given"] for n, d in (("t", test), ("o", opened))}
    rows = [("Sealed files", f"{k['t']} stars selected, search fixed before", worst(test, "headline"), worst(test, "least_favourable")),
            ("Open files", f"{k['o']} stars selected, seen before going on", worst(opened, "headline"), worst(opened, "least_favourable"))]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    axes_style(ax)
    blue, orange = "#257de0", "#f47230"
    for y, (name, note, a, b) in zip((2, 1), rows):
        ax.annotate("", (0.032, y), (a, y), arrowprops={"arrowstyle": "->", "color": blue, "lw": 2, "shrinkA": 0, "shrinkB": 0})
        ax.plot([a], [y], "|", color=blue, ms=16, mew=2.5)
        ax.plot([b], [y], "|", color=blue, ms=16, mew=2.5, alpha=0.45)
        ax.text(a, y + 0.27, f"< {s9.up(a)}", ha="right", color=INK, fontsize=11, weight="bold")
        ax.text(b * 1.12, y, f"< {s9.up(b)} in the hardest case", va="center", color=SOFT, fontsize=9.5)
        ax.text(0.026, y + 0.08, name, ha="right", color=INK, fontsize=11)
        ax.text(0.026, y - 0.22, note, ha="right", color=SOFT, fontsize=9)
    ax.plot([z["low"], z["high"]], [0, 0], color=orange, lw=2, solid_capstyle="round")
    ax.plot([z["per_million"]], [0], "o", color=orange, ms=9, mec="white", mew=1.5)
    ax.annotate("", (0.75, 0), (z["high"] * 1.12, 0), arrowprops={"arrowstyle": "->", "color": SOFT, "lw": 1.2})
    ax.text(0.82, 0, "not corrected for dims the search missed", va="center", color=SOFT, fontsize=9.5)
    ax.text(z["per_million"], 0.27, f"{z['per_million']:.2f}", ha="center", color=INK, fontsize=11, weight="bold")
    ax.text(0.026, 0.08, "ZTF search (Tzanidakis et al.)", ha="right", color=INK, fontsize=11)
    ax.text(0.026, -0.22, f"{z['stars']} candidates, read from a figure", ha="right", color=SOFT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 130)
    ax.set_ylim(-0.6, 2.7)
    ax.set_yticks([])
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("stars with such a dim, per million (log scale)", color=SOFT, fontsize=10)
    fig.suptitle("How common can these dims be? Upper limits (95 %) and an earlier count", x=0.01, ha="left", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.34, right=0.98, top=0.88, bottom=0.16)
    fig.savefig(path_out, dpi=160, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="folder", default="experiments/S9")
    p.add_argument("--out", default="figures")
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)

    def load(name):
        with open(os.path.join(a.folder, name), encoding="utf-8") as f:
            return json.load(f)
    recovery(plt, os.path.join(a.folder, "completeness_test.csv"), os.path.join(a.out, "recovery.png"))
    bounds(plt, load("result_test.json"), load("result_open.json"), load("ztf.json"), os.path.join(a.out, "limits.png"))


if __name__ == "__main__":
    main()
