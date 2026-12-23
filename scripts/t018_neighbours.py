"""T018: share of population stars (T016) with a disturbing catalogued neighbour (rules: ledger T018)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lastlightout import holdout, hpx  # noqa: E402
from t014_count import job  # noqa: E402

RADIUS = 6.0            # arcsec; margin around the largest cut, 5 arcsec
CHUNK = 50


def pixels(ra, dec):
    """Level-12 pixels (source_id // 2**35) touched by a circle of RADIUS around the position."""
    t = np.radians(np.arange(0, 360, 15))
    r = np.concatenate([[0], np.full(t.size, RADIUS), np.full(t.size, RADIUS / 2)]) / 3600
    t = np.concatenate([[0], t, t])
    return set(hpx.ang2pix_nest_numpy(4096, (ra + r * np.cos(t) / np.cos(np.radians(dec))) % 360,
                                      dec + r * np.sin(t)).tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="directory of T016")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    look = pd.read_parquet(Path(a.run) / "lookup.parquet")
    d = look[(look.visits >= 32) & (look.snr > 10) & (look.kind == "main_sequence") & (look.ruwe < 1.4)]
    d = d.merge(pd.read_parquet(Path(a.run) / "sample.parquet", columns=["source_id", "v_g"]), on="source_id")
    assert not holdout.is_held_out(d.source_id.to_numpy()).any()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    parts, dropped = [], 0
    for i in range(0, len(d), CHUNK):
        f = work / f"part_{i:04d}.parquet"
        if not f.exists():
            px = sorted(set().union(*(pixels(r, e) for r, e in zip(d.ra[i:i + CHUNK], d.dec[i:i + CHUNK]))))
            where = " OR ".join(f"source_id BETWEEN {q << 35} AND {((q + 1) << 35) - 1}" for q in px)
            n = job(f"SELECT source_id, ra, dec, phot_g_mean_mag AS g FROM gaiadr4.gaia_source WHERE {where}",
                    str(work / "manifest.jsonl"))
            held = holdout.is_held_out(n.source_id.to_numpy())
            n = n[~held].assign(dropped=int(held.sum()))
            n.to_parquet(f)
            print(i, len(px), len(n), int(held.sum()), flush=True)
        n = pd.read_parquet(f)
        dropped += int(n.dropped.iloc[0]) if len(n) else 0
        parts.append(n)
    n = pd.concat(parts).drop_duplicates("source_id")
    d = d[d.source_id.isin(n.source_id)] if not d.source_id.isin(n.source_id).all() else d
    cut = {k: np.zeros(len(d), bool) for k in "abc"}
    for j, s in enumerate(d.itertuples()):
        dx = (n.ra.to_numpy() - s.ra + 180) % 360 - 180
        r = 3600 * np.hypot(dx * np.cos(np.radians(s.dec)), n.dec.to_numpy() - s.dec)
        near = (r < 5) & (n.source_id.to_numpy() != s.source_id)
        g, r = n.g.to_numpy()[near], r[near]
        g = np.where(np.isnan(g), 21.0, g)
        cut["a"][j] = ((r < 2.5) | (g < s.g_cat + 1)).any()
        cut["b"][j] = near.any()
        cut["c"][j] = ((r < 2.5) | (g < s.g_cat + 2.5)).any()
    scatter = np.array([1.4826 * np.nanmedian(np.abs(np.asarray(v, float) - np.nanmedian(v))) for v in d.v_g])
    sun = (d.bp_rp.between(0.5, 1.5)).to_numpy() & (scatter <= 0.02 * 1.0857)
    bins = pd.cut(d.g, [14.5, 16, 17, 18, 19], right=False).astype(str).to_numpy()
    groups = {"all": np.ones(len(d), bool), "sun_like_quiet": sun, **{b: bins == b for b in sorted(set(bins))}}
    out = {"stars": len(d), "sources_read": len(n), "dropped_held_out": dropped, "lost": {}}
    for name, m in groups.items():
        out["lost"][name] = {"stars": int(m.sum()), **{k: round(float(c[m].mean()), 3) for k, c in cut.items()}}
    lost = out["lost"]
    out["left_million"] = {
        "open_sample_of_5.0": {k: round(5.0 * (1 - lost["all"][k]), 2) for k in "abc"},
        "sun_like_quiet_in_test_files_of_1.6": {
            k: round(1.6 * sun.mean() * (1 - lost["sun_like_quiet"][k]), 2) for k in "abc"}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
