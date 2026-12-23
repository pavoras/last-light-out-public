"""Noise widths of the population stars by brightness, density class and ecliptic latitude.

    py scripts/noise_widths.py --table DIR --files open --result FILE [--config FILE] [--against FILE]

``--table``: folder of ``population_table.py`` with the step ``stars`` done. For every star the robust scatter of all
its visits about their median (1.4826 times the median absolute deviation), in magnitudes (``scatter_mag``) and in
units of the error that the noise model of S1 predicts for each visit (``width``; 1 = as predicted). Given are numbers
of stars and quantiles by class, for each of the three quantities alone and for all together; a class with fewer than
``LEAST`` stars has its number only. The classes of density (visit rows per sky cell) and latitude are those of S1.
``--against``: result of the same command for S1; the ratios of the medians are added, and for the cells of all three
quantities their distribution, which does not depend on how many stars each class has.

All population stars before the neighbour cut, with or without RUWE. The search is not read.
``--files test`` and ``--files rehearsal`` need ``--lock PATH`` (``lockedrun``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import population_table as Y  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import lockedrun as LR, sample, step5 as S, t012 as T, t016 as W  # noqa: E402

CONFIG = ROOT / "experiments" / "S5" / "config.json"
FORMAT = "llo-noise-widths/1"
ENTRY = B.entry_of("noise_widths.py", *(Path(p).name for p in Y.ENTRY))
BIN, LEAST = 0.5, 100
QUANTILES = (.05, .25, .5, .75, .95)
VALUES = ("scatter_mag", "width")
LATITUDE = ("0-10", "10-25", "25-45", "45-65", "65-90")
CLASSES = {"by brightness": ["G"], "by density": ["density"], "by latitude": ["latitude"], "by all three": ["G", "density", "latitude"]}


def widths(table, stem, lock=None):
    """One row per star: classes, scatter and width; None for a file without a star."""
    import pandas as pd
    path = Path(table) / "stars" / f"{stem}.parquet"
    if Y.EMPTY in sample.doc(path.with_suffix(".json"), lock=lock):
        return None
    t = sample.table(path, lock=lock, columns=["g", "density", "beta", "v_g", "v_eg", "v_ntr"]).combine_chunks()
    c = {k: t.column(f"v_{k}").combine_chunks() for k in ("g", "eg", "ntr")}
    off = np.r_[0, np.cumsum(c["g"].value_lengths().to_numpy())].astype(np.int64)
    med, _, dm, z = T.visit_widths(off, *(c[k].flatten().to_numpy() for k in ("g", "eg", "ntr")), X.model()[0], W.EDGES,
                                   Q.load_config()["min_visits"])
    if not np.array_equal(med, t.column("g").to_numpy()):
        raise B.ChainError("other median G")
    low = np.floor(med / BIN) * BIN
    return pd.DataFrame({"G": [f"{x:.1f}-{x + BIN:.1f}" for x in low], "density": t.column("density").to_numpy(),
                         "latitude": np.array(LATITUDE)[t.column("beta").to_numpy()],
                         "scatter_mag": S.robust_scatter(off, dm), "width": S.robust_scatter(off, z)})


def report(table, ranges, git, cfg, result, against=None, log=print, lock=None):
    import pandas as pd
    Q.outside_repo(table)
    code = Y.made_with(table, cfg, (), lock)
    d = pd.concat([w for w in (widths(table, s, lock) for s in ranges) if w is not None], ignore_index=True)
    if not np.isfinite(d[list(VALUES)].to_numpy()).all():
        raise B.ChainError("a star without a width")
    old = Y.load_config(against) if against else None
    if old and (old["format"], old["quantiles"], old["model_sha256"]) != (FORMAT, list(QUANTILES), X.R15.settings()["model_sha256"]):
        raise B.ChainError("the result to compare with was made in another way")
    doc = {"format": FORMAT, "code_sha256": git["code_sha256"], **LR.named(lock), "code_of_the_table_sha256": code, "files": len(ranges), "stars": len(d),
           "model_sha256": X.R15.settings()["model_sha256"], "quantiles": QUANTILES, "least": LEAST,
           **{k: S.by_class(d, c, VALUES, QUANTILES, LEAST) for k, c in CLASSES.items()}}
    if old:
        ratio = {k: S.against(doc[k], old[k], VALUES, QUANTILES.index(.5)) for k in CLASSES}
        cells = ratio["by all three"]
        doc["median over that of S1"] = {**ratio, "cells compared": len(cells), "quantiles over the cells": {
            v: [float(q) for q in np.quantile([r[v] for r in cells.values()], QUANTILES)] for v in VALUES if cells}}
    Path(result).parent.mkdir(parents=True, exist_ok=True)
    J.write_json_atomic(Path(result), B.clean_json(doc))
    for k in list(CLASSES)[:3]:
        for name, row in doc[k].items():
            m = {v: round(row[v][QUANTILES.index(.5)], 4) for v in VALUES if v in row}
            log(f"{name}: {row['stars']} stars, medians {m}" + (
                f", over S1 { {v: round(r, 3) for v, r in ratio[k].get(name, {}).items()} }" if old else ""))
    if old:
        log(f"{len(cells)} cells, ratio to S1 at the quantiles {QUANTILES}: {doc['median over that of S1']['quantiles over the cells']}")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Noise widths of the population stars")
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--files", required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--against", type=Path)
    ap.add_argument("--lock", type=Path, help="committed lock, for --files test or rehearsal")
    a = ap.parse_args(argv)
    try:
        git = B.git_state(ENTRY)
        B.check_dirty(git, False, False, "noise widths")
        cfg, lock = Y.given(a.files, a.config, a.lock)
        report(a.table, Y.file_list(a.files, lock), git, cfg, a.result, a.against, lambda s: print(s, flush=True), lock)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"noise widths refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
