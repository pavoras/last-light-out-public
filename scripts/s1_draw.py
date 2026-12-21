"""S1 subset draw from the S0 file index (PLAN.md S1, D008).

Usage:
  py scripts/s1_draw.py [--config experiments/S1/config.json] [--index PATH] [--outdir DIR]

Writes to OUTDIR (default from the config):
  files.txt       sorted relpaths of the drawn files, one per line (the list hashed before download)
  draw.csv        per drawn file: path, stratum, rows, bytes, |beta|, density, cut edge flags, cell counts
  strata.csv      per stratum: index / eligible / drawn files and rows, row target
  cut_cells.csv   open cut cells (path, edge, cell); held-out cut cells only counted
  summary.json    totals, tercile edges, sha256 of files.txt and of the config
Prints the same totals. Held-out cells are only counted, never listed. A rerun gives
byte-identical outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from lastlightout import s1draw as D                         # noqa: E402

INDEX_COLS = ["path", "region", "sector", "file_num", "bytes", "num_rows",
              "cell_min", "cell_max", "n_cells", "n_heldout_cells"]


def load_index(path: str) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=INDEX_COLS).to_pylist()


def _csv_bytes(header: list[str], rows: list[list]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("ascii")


def _write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def run(cfg: dict, files: list[dict], outdir: str, cfg_sha: str = "") -> dict:
    if abs(cfg["sky"]["obliquity_deg"] - D.OBLIQUITY_J2000_DEG) > 1e-9:
        raise ValueError("config obliquity differs from s1draw.OBLIQUITY_J2000_DEG")
    p = D.Params.from_config(cfg)
    paths = [f["path"] for f in files]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate paths in the index")
    drawn, table, info = D.draw(files, p)
    D.mark_cuts(drawn, files)
    cuts = D.cut_cells(drawn)

    tot = {"cells": 0, "cells_heldout": 0, "cells_cut_open": 0, "cells_cut_heldout": 0,
           "cells_dev": 0, "cells_val": 0}
    rows_out = []
    for f in drawn:
        n = D.cell_counts(f, p.devval_salt)
        f.update(n)
        tot["cells"] += int(f["n_cells"])
        for k in n:
            tot[k] += n[k]
        rows_out.append([f["path"], f["stratum"], int(f["num_rows"]), int(f["bytes"]),
                         f"{f['abs_beta']:.4f}", f"{f['density']:.2f}",
                         int(f["cut_first"]), int(f["cut_last"]), int(f["n_cells"]),
                         int(f["n_heldout_cells"]), n["cells_cut_open"], n["cells_cut_heldout"],
                         n["cells_dev"], n["cells_val"]])
    # held-out counts from the index and from holdout.py must agree
    mism = sum(1 for f in drawn if f["cells_heldout"] != int(f["n_heldout_cells"]))
    if mism:
        raise RuntimeError(f"held-out cell count differs from the index for {mism} files")

    open_cuts = [(path, edge, cell) for (path, edge, cell) in cuts
                 if not D.cell_is_held_out(cell)]

    os.makedirs(outdir, exist_ok=True)
    ftxt = D.files_txt(drawn)
    sha = hashlib.sha256(ftxt).hexdigest()
    _write(os.path.join(outdir, "files.txt"), ftxt)
    _write(os.path.join(outdir, "draw.csv"), _csv_bytes(
        ["path", "stratum", "rows", "bytes", "abs_beta_deg", "density_rows_per_cell",
         "cut_first", "cut_last", "n_cells", "n_heldout_cells", "cells_cut_open",
         "cells_cut_heldout", "cells_dev", "cells_val"], rows_out))
    hdr = list(table[0].keys())
    _write(os.path.join(outdir, "strata.csv"), _csv_bytes(hdr, [[t[k] for k in hdr] for t in table]))
    _write(os.path.join(outdir, "cut_cells.csv"), _csv_bytes(["path", "edge", "cell"],
                                                             [list(c) for c in open_cuts]))
    summary = {
        "config_sha256": cfg_sha,
        "files_txt_sha256": sha,
        "files": len(drawn),
        "rows": sum(int(f["num_rows"]) for f in drawn),
        "bytes": sum(int(f["bytes"]) for f in drawn),
        "index_files": len(files),
        "index_rows": info["total_rows"],
        "target_rows": round(info["target_rows"]),
        "excluded_fully_held_out": info["excluded_fully_held_out"],
        "density_tercile_edges": [round(x, 4) for x in info["density_tercile_edges"]],
        "cut_edges": len(cuts),
        "cut_edges_open": len(open_cuts),
        "cut_edges_heldout": len(cuts) - len(open_cuts),
        "files_cut_first": sum(1 for f in drawn if f["cut_first"]),
        "files_cut_last": sum(1 for f in drawn if f["cut_last"]),
        **{k: v for k, v in tot.items()},
        "strata_files_min": min(t["files_drawn"] for t in table),
        "strata_files_max": max(t["files_drawn"] for t in table),
    }
    _write(os.path.join(outdir, "summary.json"),
           (json.dumps(summary, indent=1, sort_keys=True) + "\n").encode("ascii"))
    return {"summary": summary, "table": table}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=os.path.join(REPO, "experiments", "S1", "config.json"))
    ap.add_argument("--index")
    ap.add_argument("--outdir")
    a = ap.parse_args(argv)
    with open(a.config, "rb") as fh:
        raw = fh.read()
    cfg = json.loads(raw)
    files = load_index(a.index or cfg["index"])
    res = run(cfg, files, a.outdir or cfg["outdir"], hashlib.sha256(raw).hexdigest())
    s = res["summary"]
    print(f"files {s['files']}  rows {s['rows']:,}  bytes {s['bytes']:,} ({s['bytes'] / 1e9:.1f} GB)")
    print(f"index: {s['index_files']} files, {s['index_rows']:,} rows; target rows {s['target_rows']:,}; "
          f"excluded fully held out {s['excluded_fully_held_out']}")
    print(f"density tercile edges (rows/cell): {s['density_tercile_edges']}")
    print(f"{'stratum':8} {'idx_files':>9} {'elig_rows':>14} {'target':>12} {'files':>5} {'rows':>12} {'GB':>6}")
    for t in res["table"]:
        print(f"{t['stratum']:8} {t['files_index']:9d} {t['rows_eligible']:14,d} {t['row_target']:12,d} "
              f"{t['files_drawn']:5d} {t['rows_drawn']:12,d} {t['bytes_drawn'] / 1e9:6.1f}")
    print(f"cells: {s['cells']} spanned, {s['cells_heldout']} held out, cut edges {s['cut_edges']} "
          f"({s['cut_edges_open']} open, {s['cut_edges_heldout']} held out), dev {s['cells_dev']}, val {s['cells_val']}")
    print(f"files.txt sha256 {s['files_txt_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
