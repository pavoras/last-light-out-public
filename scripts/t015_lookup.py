"""T015: catalogue values and Gaia classes of the sources with a run of four faint visits.

    py scripts/t015_lookup.py --run DIR --out experiments/T015/lookup.json

DIR holds selected.parquet of the complete run. Single sources are written to DIR only
(lookup.parquet), counts to --out. Labels as in T014; every source keeps all of them.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lastlightout import archive, holdout, lockedarchive, sample, testlock  # noqa: E402

CHUNK = 100
GAIA = ("parallax_over_error AS snr, parallax, phot_g_mean_mag AS g_cat, bp_rp, ruwe, "
        "visibility_periods_used AS periods, logg, ra, dec, b")


def query(columns, table, ids, manifest, complete, lock=None):
    """``lock``: for sources of test files, needed for all tables but gaia_source."""
    if table != "gaia_source":              # the other tables are derived from light curves
        testlock.require_open_ids(ids, lock)

    def ask(q, chunk, **kw):
        kw.update(timeout=70, retries=4, backoff=15)
        return archive.tap_sync(q, **kw) if lock is None else lockedarchive.tap_sync(q, chunk, lock, **kw)
    parts = []
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i:i + CHUNK]
        d, _, capped = ask(f"SELECT source_id, {columns} FROM gaiadr4.{table} WHERE source_id IN "
                           f"({','.join(map(str, chunk))})", chunk, manifest_path=str(manifest))
        missing = sorted(set(chunk) - set(d.source_id))
        if capped:
            raise RuntimeError(f"{table}: reply at the row limit")
        if complete and missing:            # asked again alone: a reply cut off would now bring rows
            again = ask(f"SELECT source_id FROM gaiadr4.{table} WHERE source_id IN "
                        f"({','.join(map(str, missing))})", missing)[0]
            if len(again):
                raise RuntimeError(f"{table}: a reply was cut off")
        parts.append(d)
        print(table, i + len(chunk), len(ids), time.strftime("%H:%M:%S"), flush=True)
    return pd.concat(parts).drop_duplicates("source_id")


def kinds(d):
    """(kind of every source, absolute magnitude) from g_cat, parallax, snr, bp_rp and logg."""
    mg = d.g_cat + 5 * np.log10(d.parallax.where(d.parallax > 0) / 100)
    evolved = ((mg < 4) & (d.bp_rp > 0.9)) | (d.logg < 3.5)
    return np.select([d.g_cat.isna(), d.parallax.isna() | (d.snr <= 0), d.bp_rp.isna(), mg > 6 + 5 * d.bp_rp, evolved],
                     ["not_in_catalogue", "no_parallax", "no_colour", "white_dwarf", "evolved"], "main_sequence"), mg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = sample.table(a.run / "selected.parquet", total=True).to_pandas()
    d = d[np.isfinite(d.L_k4)].reset_index(drop=True)
    ids = d.source_id.to_numpy()
    if holdout.is_held_out(ids).any():
        raise RuntimeError("held-out source")
    man = a.run / "lookup_manifest.jsonl"
    for cols, table, complete in ((GAIA, "gaia_source", True),
                                  ("classifier_best_class_name AS cls", "vari_classifier_result", False)):
        d = d.merge(query(cols, table, ids, man, complete), "left", "source_id")
    d["kind"], mg = kinds(d)
    d["cls"] = d.cls.fillna("no class")
    d["mg"] = mg
    d.to_parquet(a.run / "lookup.parquet")
    head = d.depth_k4.between(.2, .5, "left") & d.duration_k4.between(300, 1200, "left")
    out = {"sources": len(d), "kinds": d.kind.value_counts().to_dict(), "classes": d.cls.value_counts().to_dict()}
    for L in (3, 4, 5):
        for name, m in (("all_runs", head | True), ("0.2-0.5 mag, 300-1200 d", head)):
            q = d[m & (d.L_unshared_k4 >= L)]
            e = {"all": len(q)}
            for label, c in (("visits>=32", q.visits >= 32), ("snr>10", q.snr > 10),
                             ("main_sequence", q.kind == "main_sequence"), ("ruwe<1.4", q.ruwe < 1.4)):
                q = q[c.loc[q.index]]
                e[f"and {label}"] = len(q)
            e["last_by_class"] = q.cls.value_counts().to_dict()
            e["last_recurrent"] = int((q.n_faint_out_k4 >= 2).sum())
            out[f"L>={L}, {name}"] = e
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
