"""F1 (T001) source selection: grid of positions, one TAP cone query per position,
held-out sources dropped, up to N sources per position spread over magnitude bins.

Usage:  py scripts/f1_select.py OUTDIR [--config experiments/T001/config.json]

Writes to OUTDIR: sources.parquet, positions.parquet, queries.tsv,
source_list_sha256.txt, raw/ (TAP responses, cached: rerunning reuses them),
MANIFEST.tsv (one line per TAP response).
Prints only counts per stratum and the sha256 of the sorted source_id list.
"""
from __future__ import annotations

import argparse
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


def cached_query(query: str, raw_path: str, manifest: str, query_fn=None):
    """Run a TAP query once; later runs read the saved response (no new manifest line)."""
    if os.path.exists(raw_path):
        with open(raw_path, "rb") as f:
            return archive.parse_tap_csv(f.read())
    query_fn = query_fn or archive.tap_sync_raw
    resp = query_fn(query)
    tmp = raw_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(resp.content)
    os.replace(tmp, raw_path)
    archive.record(resp, manifest)
    return archive.parse_tap_csv(resp.content)


def run(outdir: str, cfg: dict, query_fn=None) -> dict:
    sc = cfg["select"]
    os.makedirs(os.path.join(outdir, "raw"), exist_ok=True)
    manifest = os.path.join(outdir, "MANIFEST.tsv")
    grid = fs.make_grid(sc["n_beta_bands"], sc["n_lon_bins"], sc["n_per_cell"], sc["seed"],
                        sc["beta_band_scheme"])
    r, gmax, edges = sc["cone_radius_deg"], sc["g_max"], sc["mag_bin_edges"]
    area = fs.cap_area_deg2(r)
    rng = np.random.default_rng(sc["seed"] + 1)
    picked_all, pos_rows, qrows = [], [], []
    for p in grid.itertuples():
        q = fs.cone_query(p.ra, p.dec, r, gmax)
        qrows.append((p.pos_id, "cone", q))
        cone = cached_query(q, os.path.join(outdir, "raw", f"tap_pos{p.pos_id:03d}.csv"),
                            manifest, query_fn)
        capped = len(cone) >= archive.TAP_ROW_CAP
        n_cone = len(cone)
        if capped:   # sample is the first 50,000 by random_index; get the true count
            qc = fs.count_query(p.ra, p.dec, r, gmax)
            qrows.append((p.pos_id, "count", qc))
            cnt = cached_query(qc, os.path.join(outdir, "raw", f"tap_pos{p.pos_id:03d}_count.csv"),
                               manifest, query_fn)
            n_cone = int(cnt.iloc[0, 0])
        picked, counts = fs.pick_position(cone, edges, sc["n_per_position"], rng)
        picked = picked.assign(pos_id=p.pos_id, beta_band=p.beta_band, lon_bin=p.lon_bin,
                               hemisphere=p.hemisphere, n_cone=n_cone,
                               density_deg2=n_cone / area, capped=capped)
        picked_all.append(picked)
        pos_rows.append(dict(pos_id=p.pos_id, beta_band=p.beta_band, lon_bin=p.lon_bin,
                             hemisphere=p.hemisphere, ecl_lon=p.ecl_lon, ecl_lat=p.ecl_lat,
                             ra=p.ra, dec=p.dec, n_cone=n_cone, capped=capped,
                             n_held_out_in_sample=counts["n_held_out"],
                             n_eligible_in_sample=counts["n_eligible"],
                             n_picked=counts["n_picked"]))
    src = pd.concat(picked_all, ignore_index=True).rename(columns={"phot_g_mean_mag": "G"})
    src = src[["source_id", "pos_id", "beta_band", "lon_bin", "hemisphere", "mag_bin", "G",
               "n_cone", "density_deg2", "capped"]]
    if src["source_id"].duplicated().any():          # overlapping cones: keep first
        src = src.drop_duplicates("source_id", keep="first")
    src.to_parquet(os.path.join(outdir, "sources.parquet"), index=False)
    pos = pd.DataFrame(pos_rows)
    pos.to_parquet(os.path.join(outdir, "positions.parquet"), index=False)
    pd.DataFrame(qrows, columns=["pos_id", "kind", "query"]).to_csv(
        os.path.join(outdir, "queries.tsv"), sep="\t", index=False)
    sha = fs.source_list_sha256(src["source_id"])
    with open(os.path.join(outdir, "source_list_sha256.txt"), "w") as f:
        f.write(sha + "\n")
    with open(os.path.join(outdir, "select_config_used.json"), "w") as f:
        json.dump(cfg["select"], f, indent=2)
    return dict(src=src, pos=pos, sha=sha)


def report(res: dict, cfg: dict) -> None:
    src, pos = res["src"], res["pos"]
    labels = fs.MAG_BIN_LABELS
    print(f"positions: {len(pos)}  capped cones: {int(pos.capped.sum())}  "
          f"held-out sources dropped (in returned rows): {int(pos.n_held_out_in_sample.sum())}")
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
