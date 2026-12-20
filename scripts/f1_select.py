"""F1 (T001) source selection: grid of positions, each a HEALPix level-8 cell that is
not held out; one TAP query per cell (source_id range of the cell, G cut), up to N
sources per position spread over magnitude bins. Held-out cells are never queried.

Usage:  py scripts/f1_select.py OUTDIR [--config experiments/T001/config.json]

Writes to OUTDIR: sources.parquet, positions.parquet, source_list_sha256.txt,
select_config_used.json, raw/ (TAP responses, cached under a hash of cell and query
text: a changed query never reuses an old file), MANIFEST.tsv (one line per accepted
TAP response), queries.tsv (appended: one line per query actually sent, with outcome).
Every response is checked (CSV header, all sources inside the cell, none held out)
before anything from it is written.
Prints only counts per stratum and the sha256 of the sorted source_id list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from lastlightout import archive                        # noqa: E402
from lastlightout import f1select as fs                 # noqa: E402
from lastlightout import hpx                            # noqa: E402
from lastlightout.holdout import cell_is_held_out, is_held_out   # noqa: E402

QUERY_LOG_COLS = ["utc", "pos_id", "cell", "kind", "outcome", "bytes", "sha256", "raw_file", "query"]
FORMAT_ATTEMPTS = 3          # a response without the expected CSV header is re-sent, then fatal


def cache_key(cell: int, query: str) -> str:
    return hashlib.sha256(f"{int(cell)}\n{query}".encode("utf-8")).hexdigest()[:20]


def raw_path(outdir: str, cell: int, kind: str, query: str) -> str:
    return os.path.join(outdir, "raw", f"tap_cell{int(cell):06d}_{kind}_{cache_key(cell, query)}.csv")


def log_query(qlog: str, pos_id, cell, kind, outcome, content: bytes, raw_file: str, query: str):
    """Append one line for a query that was actually sent."""
    new = not os.path.exists(qlog) or os.path.getsize(qlog) == 0
    row = [archive._utc_now(), str(pos_id), str(cell), kind, outcome, str(len(content)),
           hashlib.sha256(content).hexdigest(), raw_file, " ".join(query.split())]
    with open(qlog, "a", encoding="utf-8", newline="\n") as f:
        if new:
            f.write("\t".join(QUERY_LOG_COLS) + "\n")
        f.write("\t".join(row) + "\n")


def _validate(df, cell: int, kind: str) -> None:
    """Hold-out / cell violations raise AssertionError (fatal, never retried); a COUNT
    reply that is not one non-negative integer raises TapFormatError (retried)."""
    if kind == "select":
        fs.check_cell_response(df, cell)       # no held-out source, all inside the cell
    elif len(df) != 1 or df["n"].dtype.kind not in "iu" or int(df["n"].iloc[0]) < 0:
        raise archive.TapFormatError(f"cell {cell}: COUNT response is not one non-negative integer "
                                     f"({len(df)} rows)")


def cached_query(query: str, *, outdir: str, cell: int, kind: str, pos_id: int,
                 query_fn=None) -> tuple[pd.DataFrame, bool]:
    """Run a TAP query once; the response is cached under a hash of (cell, query text).

    Returns (DataFrame, sent). A cached file is re-validated and nothing is sent or logged.
    A malformed response (no expected CSV header, header-only reply that is not well
    formed, COUNT reply that is not one integer) is logged as bad_format and re-sent
    (FORMAT_ATTEMPTS in all), then raises; it is never cached and never read as an empty
    cell. A well-formed header-only select reply is an empty cell: cached, and logged
    as ok_empty. A select response is checked for held-out or out-of-cell sources
    before anything from it is written.
    """
    expected = fs.SELECT_COLS if kind == "select" else fs.COUNT_COLS
    path = raw_path(outdir, cell, kind, query)
    if os.path.exists(path):
        with open(path, "rb") as f:
            df = archive.parse_tap_csv(f.read(), expected)
        _validate(df, cell, kind)
        return df, False
    query_fn = query_fn or archive.tap_sync_raw
    qlog = os.path.join(outdir, "queries.tsv")
    err = None
    for _ in range(FORMAT_ATTEMPTS):
        resp = query_fn(query)
        try:
            df = archive.parse_tap_csv(resp.content, expected)
            if len(df) == 0:
                archive.check_empty_tap_response(resp)
            _validate(df, cell, kind)
        except archive.TapFormatError as e:
            err = e
            log_query(qlog, pos_id, cell, kind, "bad_format", resp.content, "", query)
            continue
        except AssertionError:
            log_query(qlog, pos_id, cell, kind, "rejected_not_written", resp.content, "", query)
            raise
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(resp.content)
        os.replace(tmp, path)
        archive.record(resp, os.path.join(outdir, "MANIFEST.tsv"))
        log_query(qlog, pos_id, cell, kind, "ok_empty" if len(df) == 0 else "ok", resp.content,
                  os.path.basename(path), query)
        return df, True
    raise archive.TapFormatError(f"cell {cell} ({kind}): {FORMAT_ATTEMPTS} malformed responses; "
                                 f"last: {err}")


def run(outdir: str, cfg: dict, query_fn=None) -> dict:
    sc = cfg["select"]
    if sc.get("healpix_level", 8) != 8:
        raise ValueError("positions are HEALPix level-8 cells (the hold-out unit); healpix_level must be 8")
    os.makedirs(os.path.join(outdir, "raw"), exist_ok=True)
    grid = fs.make_grid(sc["n_beta_bands"], sc["n_lon_bins"], sc["n_per_cell"], sc["seed"],
                        sc["beta_band_scheme"])
    if any(cell_is_held_out(c) for c in grid["cell"]):          # make_grid excludes them
        raise AssertionError("grid contains a held-out cell")
    gmax, edges = sc["g_max"], sc["mag_bin_edges"]
    area = fs.CELL_AREA_DEG2
    rng = np.random.default_rng(sc["seed"] + 1)
    picked_all, pos_rows = [], []
    n_sent = 0
    for p in grid.itertuples():
        q = fs.cell_query(p.cell, gmax)
        cell_df, sent = cached_query(q, outdir=outdir, cell=p.cell, kind="select",
                                     pos_id=p.pos_id, query_fn=query_fn)
        n_sent += sent
        capped = len(cell_df) >= archive.TAP_ROW_CAP
        n_cell = len(cell_df)
        if capped:   # sample is the first 50,000 by random_index; get the true count
            qc = fs.cell_count_query(p.cell, gmax)
            cnt, sent = cached_query(qc, outdir=outdir, cell=p.cell, kind="count",
                                     pos_id=p.pos_id, query_fn=query_fn)
            n_sent += sent
            n_cell = int(cnt["n"].iloc[0])
        picked, counts = fs.pick_position(cell_df, edges, sc["n_per_position"], rng)
        picked = picked.assign(pos_id=p.pos_id, cell=p.cell, beta_band=p.beta_band,
                               lon_bin=p.lon_bin, hemisphere=p.hemisphere, n_cell=n_cell,
                               density_deg2=n_cell / area, capped=capped)
        if len(picked):              # an empty cell adds no rows (and no object dtypes)
            picked_all.append(picked)
        pos_rows.append(dict(pos_id=p.pos_id, cell=p.cell, n_redraws=p.n_redraws,
                             beta_band=p.beta_band, lon_bin=p.lon_bin,
                             hemisphere=p.hemisphere, ecl_lon=p.ecl_lon, ecl_lat=p.ecl_lat,
                             ra=p.ra, dec=p.dec, n_cell=n_cell, capped=capped,
                             density_deg2=n_cell / area,
                             n_eligible_in_sample=counts["n_eligible"],
                             n_picked=counts["n_picked"]))
    if not picked_all:
        raise RuntimeError("no sources selected in any cell")
    src = pd.concat(picked_all, ignore_index=True).rename(columns={"phot_g_mean_mag": "G"})
    src = src[["source_id", "pos_id", "cell", "beta_band", "lon_bin", "hemisphere", "mag_bin",
               "G", "n_cell", "density_deg2", "capped"]]
    if src["source_id"].duplicated().any():          # cells are distinct: cannot happen
        raise AssertionError("duplicate source_id across positions")
    if len(src) and is_held_out(src["source_id"].to_numpy(np.int64)).any():
        raise AssertionError("held-out source in the selection")
    src.to_parquet(os.path.join(outdir, "sources.parquet"), index=False)
    pos = pd.DataFrame(pos_rows)
    pos.to_parquet(os.path.join(outdir, "positions.parquet"), index=False)
    sha = fs.source_list_sha256(src["source_id"])
    with open(os.path.join(outdir, "source_list_sha256.txt"), "w") as f:
        f.write(sha + "\n")
    with open(os.path.join(outdir, "select_config_used.json"), "w") as f:
        json.dump(dict(cfg["select"], hpx_backend=hpx.backend(),
                       cell_area_deg2=area), f, indent=2)
    return dict(src=src, pos=pos, sha=sha, n_sent=n_sent,
                n_empty_cells=int((pos["n_cell"] == 0).sum()) if len(pos) else 0)


def report(res: dict, cfg: dict) -> None:
    src, pos = res["src"], res["pos"]
    labels = fs.MAG_BIN_LABELS
    print(f"positions (level-8 cells, none held out): {len(pos)}  capped cells: "
          f"{int(pos.capped.sum())}  centre redraws (held-out or repeated cell): "
          f"{int(pos.n_redraws.sum())}  TAP queries sent this run: {res.get('n_sent', 0)}  "
          f"empty cells (well-formed header-only reply): {res.get('n_empty_cells', 0)}")
    print(f"sources selected: {len(src)}  positions with <{cfg['select']['n_per_position']} "
          f"picked: {int((pos.n_picked < cfg['select']['n_per_position']).sum())}")
    t = pd.crosstab(src.beta_band, src.mag_bin).reindex(columns=range(len(labels)), fill_value=0)
    t.columns = labels
    print("count by |beta| band x magnitude bin:")
    print(t.to_string())
    print("count by longitude bin:", src.lon_bin.value_counts().sort_index().to_dict())
    print("count by hemisphere:", src.hemisphere.value_counts().sort_index().to_dict())
    dc = np.digitize(src.density_deg2, cfg["recover"]["density_class_edges_deg2"])
    print("count by density class:", pd.Series(dc).value_counts().sort_index().to_dict())
    print(f"sha256(sorted source_id list): {res['sha']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--config", default=os.path.join(REPO, "experiments", "T001", "config.json"))
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = json.load(f)
    report(run(a.outdir, cfg), cfg)


if __name__ == "__main__":
    main()
