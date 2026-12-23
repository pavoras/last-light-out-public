"""T014: how many stars with a reliable parallax does the 10 % sample hold?

A random sample of gaia_source (random_index is a random permutation) is matched to the files
of the draw by source_id range. Only catalogue columns are read, no light curve. Rows in
held-out cells are dropped on receipt and only counted.
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lastlightout import archive, holdout  # noqa: E402

COLS = ("source_id, phot_g_mean_mag AS g, bp_rp, parallax, parallax_error AS perr, ruwe, "
        "visibility_periods_used AS periods, logg, classprob_dsc_combmod_quasar AS p_qso")


def job(query, manifest=None, tries=12):
    """Run a query as an asynchronous job. Synchronous replies are cut off without an error
    when the query is slow, so no row list is taken from them here."""
    url = archive.TAP_URL + "/async"
    r = archive.request(url, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN",
                                   "QUERY": query}, timeout=60, describe=f"POST {url} QUERY={query}")
    here = r.content.decode().split("<uws:jobId><![CDATA[")[1].split("]]>")[0]
    while True:
        phase = archive.request(f"{url}/{here}/phase", timeout=60).content.decode().strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED") and tries > 1:      # 60 s limit, slow archive
            print(f"job {here}: {phase}, again", flush=True)
            time.sleep(60)
            return job(query, manifest, tries - 1)
        if phase in ("ERROR", "ABORTED"):
            raise SystemExit(f"job {here}: {phase}")
        time.sleep(5)
    r = archive.request(f"{url}/{here}/results/result", timeout=600)
    if manifest:
        archive.record(r, manifest)
    return pd.read_csv(io.BytesIO(r.content))


def in_files(ids, first, last):
    """True where an id lies in one of the disjoint ranges [first, last]."""
    o = np.argsort(first)
    first, last = first[o], last[o]
    if (first[1:] <= last[:-1]).any():
        raise ValueError("source_id ranges of the files overlap")
    k = np.searchsorted(first, ids, side="right") - 1
    return (k >= 0) & (ids <= last[np.maximum(k, 0)])


def kind(d):
    """White dwarf, evolved or main sequence from the absolute magnitude (no extinction)."""
    mg = d.g + 5 * np.log10(d.parallax) - 10
    wd = mg > 6 + 5 * d.bp_rp
    evolved = (mg < 4) & (d.bp_rp > 0.9) | (d.logg < 3.5)
    return np.select([d.bp_rp.isna(), wd, evolved], ["no_colour", "white_dwarf", "evolved"], "main_sequence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--files", required=True, help="list of the drawn files")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))

    total = int(job("SELECT COUNT(*) AS n FROM gaiadr4.gaia_source").iloc[0, 0])
    parts, held = [], 0
    for lo in range(0, cfg["sample"], cfg["chunk"]):
        where = (f"FROM gaiadr4.gaia_source WHERE random_index BETWEEN {lo} AND {lo + cfg['chunk'] - 1} "
                 f"AND phot_g_mean_mag >= {cfg['g_min']} AND phot_g_mean_mag < {cfg['g_max']} "
                 f"AND parallax > {cfg['snr'][0]} * parallax_error")
        expected = int(job("SELECT COUNT(*) AS n " + where).iloc[0, 0])
        df = job(f"SELECT {COLS} {where}", a.manifest)
        if len(df) != expected or len(df) >= archive.TAP_ROW_CAP or df.source_id.duplicated().any():
            raise SystemExit(f"{len(df)} rows received, {expected} expected")
        h = np.asarray(holdout.is_held_out(df.source_id.to_numpy("int64")))
        held += int(h.sum())
        parts.append(df[~h])
        print(lo, len(df), flush=True)
    d = pd.concat(parts, ignore_index=True)
    idx = pd.read_parquet(a.index)
    drawn = {x.strip() for x in open(a.files, encoding="utf-8") if x.strip()}
    idx = idx[idx[cfg["path_column"]].isin(drawn)]
    if len(idx) != len(drawn):
        raise SystemExit(f"{len(idx)} of {len(drawn)} drawn files found in the index")
    d["drawn"] = in_files(d.source_id.to_numpy("int64"), idx[cfg["first_column"]].to_numpy("int64"),
                          idx[cfg["last_column"]].to_numpy("int64"))
    d["kind"], d["snr"] = kind(d), d.parallax / d.perr
    scale = total / cfg["sample"]
    s = d[d.drawn]

    def millions(m):
        return {"sample": int(m.sum()), "millions": round(float(m.sum()) * scale / 1e6, 3)}

    ms = s.kind == "main_sequence"
    out = {"sources_in_catalogue": total, "sample": cfg["sample"], "held_out_rows_dropped": held,
           "open_rows": len(d), "open_rows_in_drawn_files": len(s), "scale": scale,
           "in_drawn_files": {f"snr_above_{t}": {k: millions((s.snr > t) & (s.kind == k)) for k in sorted(set(s.kind))}
                              for t in cfg["snr"]},
           "main_sequence_by_periods": {f"snr_above_{t}": {f"at_least_{n}": millions(ms & (s.snr > t) & (s.periods >= n))
                                                           for n in cfg["periods"]} for t in cfg["snr"]},
           "main_sequence_by_g": {f"snr_above_{t}": {str(g): millions(ms & (s.snr > t) & (s.g >= g) & (s.g < g + 0.5))
                                                     for g in np.arange(cfg["g_min"], cfg["g_max"], 0.5)} for t in cfg["snr"]},
           "main_sequence_strict": millions(ms & (s.snr > cfg["snr"][-1]) & (s.ruwe < 1.4)
                                            & (s.periods >= cfg["periods"][-1]) & ~(s.p_qso > 0.5))}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
