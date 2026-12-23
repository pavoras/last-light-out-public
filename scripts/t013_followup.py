"""Follow-up of T013, defined after its result was seen (post hoc, exploratory).

For the sources with a run of faint visits (definition t012) of all S1 development files:
state of the colours, Gaia's own classes, significance of the parallax, and the result of
the blind inspection. In addition the share of sources with a significant parallax in a
random sample of the catalogue. Writes only counts.

    py scripts/t013_followup.py --run <folder of the T013 run> --out experiments/T013/followup.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from lastlightout import archive, holdout  # noqa: E402

BINS, NAMES = [-np.inf, 3, 5, 10, np.inf], ["below_3", "3_to_5", "5_to_10", "above_10"]


def colour_state(d):
    """Mean of the BP and RP depth over the G depth: follows (>= 0.5), constant (< 0.25), between, none."""
    b, r = d.bp_depth_any, d.rp_depth_any
    ratio = (b.fillna(r) + r.fillna(b)) / 2 / d.depth
    return pd.Series(np.select([ratio.isna(), ratio >= 0.5, ratio < 0.25],
                               ["none", "follows", "constant"], "between"), index=d.index)


def query(columns, table, ids, manifest):
    parts = []
    for i in range(0, len(ids), 150):
        d, _, capped = archive.tap_sync(
            f"SELECT source_id, {columns} FROM gaiadr4.{table} WHERE source_id IN "
            f"({','.join(map(str, ids[i:i + 150]))})", timeout=60, retries=3, backoff=10, manifest_path=manifest)
        assert not capped
        parts.append(d)
    return pd.concat(parts).drop_duplicates("source_id")


def table(rows, cols):
    t = pd.crosstab(rows, cols)
    return {str(k): {str(c): int(v) for c, v in r.items() if v} for k, r in t.iterrows()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.run, "*.rows.parquet")))]
    d = pd.concat([r[(r.definition == "t012") & (r.kind == "run")] for r in rows], ignore_index=True)
    ids = d.source_id.astype("int64").to_numpy()
    assert not holdout.is_held_out(ids).any()
    man = os.path.join(a.run, "followup_manifest.jsonl")
    d = (d.merge(query("classifier_best_class_name AS cls", "vari_classifier_result", ids, man), "left", "source_id")
          .merge(query("source_id AS s2", "vari_summary", ids, man), "left", "source_id")
          .merge(query("parallax, parallax_error", "gaia_source", ids, man), "left", "source_id"))
    d["colour"] = colour_state(d)
    d["snr"] = pd.cut(d.parallax / d.parallax_error, BINS, labels=NAMES).astype(str).replace("nan", "no_parallax")
    many = d[d.visits >= 32]
    near = many[many.parallax > 5 * many.parallax_error]
    key = pd.read_csv(os.path.join(a.run, "sheet_t012_key", "key.csv"))
    key["class"] = pd.read_csv(os.path.join(a.run, "sheet_t012_key", "judged.csv"))["class"].to_numpy()
    where = "FROM gaiadr4.gaia_source WHERE random_index < 1000000"
    bright = where + " AND phot_g_mean_mag BETWEEN 14.5 AND 19"
    count = {k: int(archive.tap_sync("SELECT COUNT(*) AS n " + q, timeout=70, retries=2, backoff=5)[0].iloc[0, 0])
             for k, q in {"g_14.5_19": bright, "parallax_snr_above_5": bright + " AND parallax > 5*parallax_error",
                          "parallax_snr_above_10": bright + " AND parallax > 10*parallax_error"}.items()}
    out = {"post_hoc": True, "files": len(rows), "runs": len(d),
           "colour": d.colour.value_counts().to_dict(),
           "in_vari_summary": d[d.s2.notna()].colour.value_counts().to_dict(),
           "class_by_colour": table(d.cls.fillna("no class"), d.colour),
           "parallax_snr_by_colour": table(d.snr, d.colour),
           "parallax_snr_by_colour_32_visits": table(many.snr, many.colour),
           "class_by_colour_32_visits_snr_above_5": table(near.cls.fillna("no class"), near.colour),
           "blind_inspection": table(key["class"], key.kind),
           "random_million_sources": count}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
