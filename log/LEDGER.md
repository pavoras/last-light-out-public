# Ledger

Every test or search tried, numbered T001…, written before it runs: hypothesis, data touched, settings (commit hash), outcome.

## T000 (2026-12-20): phase-0 access probes (not a test)

- Purpose: access and format checks only (`scripts/phase0/`, `docs/DATA.md`).
- Data touched: 18 TAP queries (counts, column lists, a 50,000-row sample of `phot_g_n_obs` from `all_source_photometry`); DataLink and data-server calls for 13 sources (sorted source_id list sha256 prefix `03aacbf84276c777`); bulk-archive listings; one 150,000,000-byte range read of `EpochPhotometry_000_001_001.parquet` for a speed test (deleted unread) and one Parquet footer (schema only).
- 2026-12-20, hosted notebook probe: the same file read in full once for throughput, schema, row and source counts and HEALPix range (`docs/DATA.md`); this file covers sky that includes held-out cells. Only counts and the schema were output; no flux or time was analysed or kept.
- Outcome: facts in `docs/DATA.md`. No light curve was analysed.

## T001 (2026-12-20): F1, recoverability of long dips from the Gaia sampling alone

- Question: what fraction of 30-, 100-, 300- and 600-day dips (box and triangular) can be covered by ≥1, ≥2, ≥3 visits with a visit outside the dip, per stratum and weighted to the target population (`PLAN.md` v0.2, F1)?
- Pass/stop thresholds: fixed in `PLAN.md` v0.2 before the computation.
- Data: transit times and flags of about 3,000 sources at about 150 positions outside held-out cells, via DataLink; fluxes dropped on receipt. Source list recorded by hash before download.
- Weights (2026-12-20): one aggregate TAP query over a 1 % random sample of `gaia_source` (`random_index < 18000000`, G <= 20.5), counts per |ecliptic latitude| band (floor(5 sin|beta|)) and half-magnitude bin; all sky, held-out cells included, counts only; stored as `experiments/T001/weights.json` (5,160,524 sample sources with G < 19).
- Sources without any epoch rows count as not recoverable in the value the verdict uses; the value excluding them is reported beside it.
- Settings: commit of the script and its config, recorded when it runs.
- Outcome: (pending)
