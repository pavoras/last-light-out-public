"""T017: share of quiet FGK stars among the population stars of T016 (definitions: ledger T017)."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

TEST_STARS, NEIGHBOUR = 1.6e6, 0.8     # population stars in the test files (T014, T016); assumed cut


def av(parallax_mas, b_deg, per_kpc, height=0.1):
    """V extinction of a dust layer with exponential height (kpc), Sun in the mid-plane."""
    d, sb = 1 / parallax_mas, np.maximum(np.abs(np.sin(np.radians(b_deg))), 1e-4)
    return per_kpc * height / sb * (1 - np.exp(-d * sb / height))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="directory of T016")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    look = pd.read_parquet(Path(a.run) / "lookup.parquet")
    d = look[(look.visits >= 32) & (look.snr > 10) & (look.kind == "main_sequence") & (look.ruwe < 1.4)]
    d = d.merge(pd.read_parquet(Path(a.run) / "sample.parquet", columns=["source_id", "v_g"]), on="source_id")
    scatter = np.array([1.4826 * np.nanmedian(np.abs(np.asarray(v, float) - np.nanmedian(v))) for v in d.v_g])
    quiet = scatter <= 0.02 * 1.0857
    out = {"population_stars": len(d), "quiet": int(quiet.sum()),
           "scatter_mag_percentiles_10_50_90": np.percentile(scatter, [10, 50, 90]).round(4).tolist(), "cases": {}}
    for name, k in (("observed", 0.0), ("dust_0.4", 0.4), ("dust_0.7", 0.7), ("dust_1.0", 1.0)):
        ext = av(d.parallax.to_numpy(), d.b.to_numpy(), k)
        colour = d.bp_rp.to_numpy() - 0.42 * ext
        fgk = (colour >= 0.5) & (colour <= 1.5)
        n = int((fgk & quiet).sum())
        f, e = n / len(d), np.sqrt(n * (1 - n / len(d))) / len(d)
        out["cases"][name] = {"fgk": int(fgk.sum()), "fgk_quiet": n, "share": round(f, 3), "share_error": round(e, 3),
                              "median_av": round(float(np.median(ext)), 2),
                              "median_mg0_fgk": round(float(np.median((d.mg.to_numpy() - 0.84 * ext)[fgk])), 2),
                              "test_files_million": round(f * TEST_STARS * NEIGHBOUR / 1e6, 2)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
