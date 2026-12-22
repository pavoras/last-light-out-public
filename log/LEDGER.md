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
- Selection (2026-12-20, commit 9bdc1be): 150 level-8 cells outside the hold-out (38 centre redraws), 3,000 sources, 150 per |beta| band x magnitude bin, 500 per longitude bin, 1,500 per hemisphere; density classes 1,180 / 1,220 / 600. sha256 of the sorted source_id list `3c7e178dd8afa6e38b80f68edd798203d26928457facfea5195e4b15cb511e09`, recorded before any epoch data were fetched.
- Settings: fetch and recovery at commit 4eabb85 (config `experiments/T001/config.json`); thresholds unchanged since commit c5b51c8 (14:50), which precedes the run.
- Outcome (2026-12-20): **PASS.** Weighted fraction of 300-d box dips (0.5 mag, G <= 19) with >= 2 in-dip visits and >= 1 visit outside: 0.912 (90 % stratified position bootstrap 0.907-0.916; threshold 0.30). 7 of 3,000 sources had no epoch rows (counted as not recoverable; conditional value 0.914). 250,349 transit rows used; 141 rows on the last mission day fell outside the window used and were dropped (end of window at 00:00 of 2020-01-20; negligible).
- Interpretation, after an independent adversarial review: the criterion saturates (median about 84 usable transits per source against the about 20 the plan assumed), so the value says only that deep long dips are sampled, not how well they can be detected. It is an upper bound: no noise, no per-transit flag rejection. About a quarter of dips lie partly outside the mission (start times over [start - 300 d, end]); with a visit required on both sides the value is 0.693 against a geometric ceiling of about 0.74. Short events are thinly sampled: >= 2 in-dip visits for 0.077 of 30-d box dips and 0.305 of 100-d triangular dips; 100-d box dips range from 0.48 (lowest |beta| band) to 0.88 (highest). Faint bin 19 < G <= 20.5 (not in the target value): 0.684. Density classes, hemispheres and longitude bins are flat (0.90-0.92).
- Consequence: F1 does not restrict the search by sky stratum. Sensitivity for later phases is taken from the duration- and band-resolved tables (30-d and 100-d rows per |beta| band), not from the single value; injection-recovery with real fluxes and noise (later phase) replaces this sampling bound.

## T002 (2026-12-20): F3 operations on the hosted notebook platform

- Question: per transit row, how much decode CPU, peak memory and reduction time does the bulk epoch photometry cost on the platform, and at what rate does it download? Feeds the feasibility decision on the full-archive search (PLAN F3).
- Data: 40 bulk Parquet files (further batches up to 400 files or 110 GB), sampled reproducibly by file size as a proxy for source density; file list recorded by sha256 in the run output. Rows of sources in held-out cells are dropped right after decoding and only counted.
- Output: per-file metrics and a summary (no per-source values); rate per 5-minute window (D005).
- Settings: commit 1b31ea9 (`experiments/F3/config.json`); kernel bundle built from it (sha256 of the bundled script prefix 76b21245), pushed 2026-12-20.
- Outcome (2026-12-20): run complete, 400 of 400 files read without error (84.6 GB, 1.455 billion transit rows, of which 310.6 million in held-out cells were dropped on read and only counted). Download: 115 MB/s while downloading, continuous over 66 min of wall time with 12 min of pure transfer; the last 5-minute window ran at 0.85 of the first (D005: not a two-hour sustained rate). Per transit row: decode of the reduction columns 0.11 µs CPU, decode of all columns 1.0 µs, hold-out check 0.09 µs, reference reduction 1.1 µs. Peak memory per file 0.8 GB (reduction) and 1.4 GB (all-column decode), against 33.7 GB available. Extrapolated to the full archive (7.075 TB, 121.8 billion rows): 17 h of download at the measured rate, 3.9 CPU-hours of decode and 38 CPU-hours of reduction; serially about 28 h on 4 cores, i.e. three 12-hour sessions, fewer if download and computation overlap.
- Interpretation: on this platform a full pass over the archive is feasible in compute and memory; the open points are whether the download rate holds over hours and whether moving the full volume through the platform is covered by its terms (D003). Result tables in `experiments/F3/result/`.


## T003 (2026-12-21): S0 file index of the epoch-photometry archive

- Question: rows, source_id ranges, level-8 cells and hold-out cell counts per archive file, and whether sources or cells continue across files (PLAN S0, file index and boundary check). Bookkeeping, no hypothesis.
- Data: the Parquet footers (metadata only, no data pages) of all 33,470 files, read by HTTP range requests from the archive on 2026-12-21; `_data_file_sizes.txt` and `_MD5SUM.txt` with manifest. Hold-out cells only counted.
- Settings: `src/lastlightout/s0index.py`, `scripts/s0_index.py` at the commit that adds this line. Index file sha256 prefix `cbeef83c07f0217e` (kept outside the repository; summary in `experiments/S0/index_summary.csv`).
- Outcome: 33,470 files, 0 failures, 121,845,163,512 rows (equal to the archive total). Row groups are sorted and disjoint within every file; consecutive files never overlap and never share a source. A level-8 cell continues into the next file at every file boundary within a sector (31,527 of 31,527) and at no sector or region boundary (0 of 155 and 0 of 1,787). Every file lies inside its region's range; region names decode as nested HEALPix pixels. 25,098 files contain held-out cells, 219 files hold only held-out cells; 157,869 distinct held-out cells.
- Consequence: see D008.

## T004 (2026-12-21): S1 subset draw

- Question: none (selection). Fixes the phase-S1 file subset before any of its data are downloaded.
- Data: the S0 file index (T003) only.
- Settings: `src/lastlightout/s1draw.py`, `scripts/s1_draw.py`, `experiments/S1/config.json` (salts, strata, targets) at the commit that adds this line. Five |beta| bands x three density terciles (rows per level-8 cell spanned; edges 288,468 and 750,016), weighted salted-hash draw proportional to rows, at least 12 files per stratum; files whose cells are all held out excluded (219).
- Outcome: 348 files, 1,292,703,616 rows, 75.1 GB; 12-44 files per stratum; 671 cut edge cells excluded (D009); 9,236 cells spanned, of which 1,862 held out (dropped on read, counted only), 4,591 development and 2,254 validation cells. sha256 of the sorted file list `662258f7878ba42793797ed26979af585db05ed16734fb850d1e638fc39ff130`.

## T005 (2026-12-21): S2 noise model, calibration runs on the S1 subset

- Entered after runs 1 and 2 had finished and before the result of run 3; this breaks the rule that the line comes first. These are calibration runs of the noise model, not tests of a hypothesis; nothing was searched.
- Question: does the S2 noise model give z widths of 0.9-1.1 in every group and band (exit criterion of S2)?
- Data: the 348 files of T004, development sources only (11,817,533 sources, 268,354,526 visits); held-out rows are dropped on read.
- Settings: `experiments/S2/config.json` and `experiments/S2/chain.json` at the commit of each run; per-shard transit statistics from commit 5985d2a.
- Run 1 (c3bb61f): visit weighting chosen automatically (median). Outcome: criterion not met, 481 of 1450 group-bands within the range. The choice rested on a constant error factor and switched off the noise floor.
- Run 2 (dc45599): inverse-variance weighting. Outcome: criterion not met, 384 of 1451. Widths grow with the number of transits per visit, most in BP and RP.
- Both runs judged raw groups, not the merged groups of the design. Run 3 (6594d23) repeats run 2 with the check per merged group, a minimum of 10,000 visits and a bootstrap over files. Outcome: criterion not met, 246 of 544 judged group-bands within the range (G 122 of 182, BP 61 of 181, RP 63 of 181), 144 below the minimum count. This is the reference for the noise model of T008.

## T006 (2026-12-22): S2P1, selection of the visit error model

- Question: which visit flux and error formula describe visits of every length in G, BP and RP? Selection of a noise model, no astrophysical hypothesis.
- Plan: `prereg/S2P1_visit_error.md`, fixed by the commit that adds it, before any of its measurements.
- Data: 15 measurement files of the T004 subset, development cells only. 15 confirmation files are read once, after the selection is committed.
- Settings: `src/lastlightout/s2p1.py`, `scripts/s2p1.py`, `experiments/S2/config.json` at the commit that adds this line.
- Outcome (measurement, 23a5c34): no model qualifies in any band, so none is selected and the confirmation files stay unread. G: with the unweighted mean the widths fit in all judged ranges (largest misfit 5 %), but visits of three or more transits are brighter than the source's other visits (median z/s 0.05-0.7), which fails the plan's median rule. BP, RP: within visits, differences of consecutive transits are 2.1-2.9 times wider than the quoted errors at G > 16, and 10-17 % of them exceed 5. The median comes closest and fails at n = 2, where it equals the mean. The formula check with Gaussian fluxes gives widths of 0.97-1.05 for the two means; for the median it falls to 0.6-0.9 in long G visits, where v(n) does not hold.

## T007 (2026-12-22): epoch dependence of the brightness offset of long visits

- Question: visits of three or more transits are brighter in G than the source's other visits (T006). Is this confined to the first month (scanning of the ecliptic poles), to isolated epochs (calibration), or present at all epochs (scan geometry)? Exploratory; it decides whether an offset can be corrected and enters the next model selection as background, not as a test.
- Data: the 15 measurement files of T006, development cells only. Two of them hold no development sources, which is why no class in T006 had more than 13 files. The confirmation files stay unread.
- Settings: `scripts/s2p1_epoch.py` at the commit that adds this line; 30-day bins, five |beta| bands, eight G ranges, transit classes 1, 2, 3-4, >= 5; cells with at least 300 visits are reported.
- Outcome (f0ff73c): 11,800 cells, epochs from about day 1,750 on; no cell of the first three 30-day bins reaches 300 long visits, so the first month is not tested. In G, visits of three or more transits are brighter than those of one or two in 58-100 % of the epoch bins of nearly every |beta| band with more than four bins, so the offset is not confined to single epochs. Its size (median over epoch bins) is 0.1-1.7 mmag at G 14.5-18, 0.7-3.0 mmag at G 18-20 and 2-6 mmag at G >= 20, largest in the middle |beta| band. In BP, long visits of faint sources are fainter instead, by up to 15 mmag at G 18-19 and 40 mmag at G >= 20; in RP by up to 4 mmag at G < 20. This fits an effect of scan geometry; the cause is not shown. The offset is small against a dimming of a few per cent, but it is significant in z because it adds up over many visits.

## T008 (2026-12-22): S2P2, a visit error model by simulation

- Question: does one noise model per band and G range (G: independent and shared noise; BP, RP: noise with a share of strongly deviating transits) predict the scatter of visits of every length? Selection of a noise model, no astrophysical hypothesis.
- Plan: `prereg/S2P2_simulated_error.md`, fixed by the commit that adds it. It was written with knowledge of the measurement files (T006, T007); only the confirmation files test it.
- Data: the 15 measurement files of T006, development cells only; then, once, the 15 confirmation files, still unread.
- Settings: `src/lastlightout/s2p2.py`, `scripts/s2p2.py`, `experiments/S2/config.json` at the commit that adds this line.
- Outcome, measurement (227650b; `experiments/S2P2/selection.json`): G has a model in all six ranges, with width ratios of 0.97-1.05 in the judged classes, r falling from 0.6 to 0 and s from 1.38 to 1.19-1.26. BP and RP have none under the plan: BP fails in two of six ranges, RP in all six. The widths predicted from visits of one transit hold for longer visits to within 7 % in BP and 12 % in RP (one judged class of RP outside 0.9-1.1), with 7-11 % of the transits deviating and quoted errors 1.5-2.4 times too small. The failures come from rule 3: 1-4 % of the visits with three or more transits deviate as a whole, which the model does not contain.
- Outcome, confirmation (d619fb1; `experiments/S2P2/confirmation.json`): the G model is confirmed. All six ranges count; in all 30 judged classes the width ratio lies within 0.94-1.06 and the median residual within the limits (largest 2.7 mmag at G 19-20, 5.1 mmag at G >= 20). Not covered: G < 14.5, the tails (1-6 % of the visits lie beyond 5 predicted widths, real variables included), and differences between sky density or latitude groups, over which the ranges are pooled. BP and RP were not computed from the confirmation files, which are used up.

## T009 (2026-12-22): S2P3, visits that deviate as a whole in BP and RP

- Question: does one additional share q of visits deviating as a whole complete the BP and RP visit error model of T008? Selection of a noise model, no astrophysical hypothesis.
- Plan: `prereg/S2P3_whole_visit.md`, fixed by the commit that adds it; written with knowledge of the measurement files.
- Data: the 15 measurement files of T006, development cells only; then, once, 15 other files (third in the ranking), not read before for this purpose.
- Settings: `src/lastlightout/s2p3.py`, `scripts/s2p3.py`, `experiments/S2/config.json` at the commit that adds this line.
- Outcome, measurement (565cb2e; `experiments/S2P3/selection.json`): BP has a model in all six ranges, with width ratios of 0.97-1.08 and q falling from 3 % at G 14.5-16 to 0.5 % at G >= 18. RP has none: four of six ranges fail, all of them at n = 2 with ratios of 1.10-1.12, as the plan expected, one also in rule 3 at n = 4; its other judged classes lie within 1.00-1.09. RP needs no further model for the search: visits of two transits do not support a candidate there, and the ranges can be used with a width about 10 % larger.
- Outcome, confirmation (85f4774; `experiments/S2P3/confirmation.json`): the BP model is confirmed. 6 ranges count; in the 30 judged classes the width ratio lies within 0.97-1.11, and rules fail in 2 classes (G 14.5-16, n = 2: rule1; G 16-17, n = 2: rule1). RP was not computed from these files, which are used up.

## T010 (2026-12-22): S1X draw, extension of the S1 subset to 10 % of the archive

- Question: none (selection). Fixes which further files are downloaded, before any of their data are read. No hypothesis is tested.
- Data: the S0 file index (T003) only.
- Settings: `src/lastlightout/s1draw.py`, `scripts/s1_draw.py`, `experiments/S1X/config.json` at the commit that adds this line. Same salts, strata, order and stop rule as T004; only the row target changes, from 1 % to 10 % of the index rows. The draw takes files in a fixed order within each stratum, so the larger draw contains the smaller one.
- Outcome of the draw: 3,282 files, 12,185,260,668 rows, 708.2 GB; 21-432 files per stratum. All 348 files of T004 are among them, in the same strata. The extension to download is the other 2,934 files: 10,892,557,052 rows, 633.1 GB. It spans 75,475 cells, of which 15,170 are held out, 37,397 are development and 18,424 validation cells; 5,596 cut edge cells are excluded as before (D009; 4,484 open, 1,112 held out). sha256 of the sorted lists: full draw `3283550bbb9cd2580cd4c03eef07c5ed43569fba7ac9d6d884eeed967d35cd90`, extension `b3c6234bbc71bffcbee1eaaad61238b90e40129ba1d8e8ee524a8cf7528e2513`.
- Hold-out: unchanged. Rows of held-out sources are dropped on read, before anything is stored, and only counted; every stored file is read again to check that none is left. The reduction code is the version used for the later files of T004 (2eb02da).
- Earlier tests: the confirmation uses of S2P1, S2P2 and S2P3 (T006, T008, T009) are unaffected. Their file lists were drawn from the 348 files of T004 and stay as recorded; no file of the extension was read for them. The extension files have not been used for any selection or test; each later use gets its own ledger line.

## T011 (2026-12-22): coverage of published dips and fades by Gaia's own tables

- Question: what share of dips and fades of 100 days or more discovered by surveys other than Gaia is absent from the DR4 variability tables, and what share could be confirmed by a survey other than the discovering one? No light curve is searched.
- Data: published event lists of other surveys, resolved to DR4 source identifiers by position; `vari_summary` and the other DR4 variability, microlensing and alert tables for these identifiers only. Events in held-out cells are dropped by code and only counted.
- Settings: `experiments/T011/config.json`, committed before the tables are queried. Reported by magnitude (G < 14.5, 14.5-17, 17-19, fainter), sky region and event date (before or after March 2018), with exact binomial intervals. Known biases: published events are the more conspicuous ones and favour the north and the years after 2018.
- Use: decides whether the full pass can find anything outside Gaia's tables (D011). It cannot establish that a single event is new.
- Outcome: 237 events with a unique match outside the held-out cells, from 299 published ones. Slow trends and dips of other surveys (85, of which 72 are slow trends from ASAS-SN, mostly bright red giants): none is missing in `vari_summary` (0 of 85, 95 % interval 0-4 %); 17 have no class, no specific table and no alert; for 82 nothing in the tables points to a dip. At 14.5 <= G < 19 the sample is small: 16 events (9 of them young stars), none missing in `vari_summary`, 3 without any class, 13 without a sign of a dip. R CrB stars: 1 of 123 missing. Microlensing events: 2 of 21 missing, 19 of 21 without an unusual spread. In no group of fades is absence from `vari_summary` a useful selection; known fades are listed there but seldom labelled as such.
- Limits: the sample is dominated by bright pulsating giants; only 7 events at 14.5 <= G < 19 are not young stars, too few to decide for ordinary stars. 12 matches are ambiguous. Changed after the tables had been queried: a source with several classifier rows is reduced to one (R CrB first, then the most probable class), and a crash on empty matches was fixed; the settings are unchanged.
- Prior work found on the way (read in part, claims not checked): an all-sky search of the DR4 light curves for dimmings of 100 days or more at G < 19, preselected from `vari_summary` by skewness and range, version 1.0 of 2026-12-07 with 76 stars (doi:10.5281/zenodo.24943346). It covers most of the first target of D011; its stated recovery is 72-88 % for 1-2 mag over about 300 d, 34-51 % at about 100 d and 13-31 % for 0.3-0.5 mag. Its public description names five stars, one of which lies in a held-out cell; its published list is all-sky. Stars on that list must therefore be removed by code from the held-out cells before the final test, or counted there as known.

## T012 (2026-12-22): one-sided outlier runs and reference stars on the S1 development cells

- Question: how often do sources at 14.5 <= G < 19 show one, two, three or more consecutive visits fainter than their median by at least 0.1 mag and five predicted widths, compared with the same count for brighter visits and with independent outliers? How many reference stars does a shared-epoch test find per visit?
- Data: visit series and D1/D3 scores of the S1 development cells from run 3 of T005; validation cells, held-out cells and the files of T010 are not read.
- Settings: `scripts/t012.py` and `experiments/T012/config.json`, committed before the run.
- Use: design of the detector rule and the veto (D011). Counts per group only; no source is named as a candidate, and no rate of events is derived.
- Outcome (0dce610): 2,226,286 sources with 14.5 <= G < 19 and at least 5 visits, 92.9 million visits. The share of visits fainter by at least 0.1 mag (0.2 mag) and five widths is 0.41 % (0.19 %); brighter visits are more frequent (0.74 %, 0.37 %). Runs of three or more such visits, one normal visit between them allowed, are 8 times as frequent at 0.1 mag as independent outliers would give (15,147 against 1,931 sources). At 0.2 mag, without repeated runs, with at most one deviating visit elsewhere and lasting more than 100 days, 722 sources remain, 324 per million; two-visit runs over more than 100 days: 482 per million. Of the 722 sources, 411 have fewer than 16 visits although such sources are only 0.6 % of the sample; with 32 visits or more the rate is 84 per million (144 sources).
- Shared epochs: 99.4 % of the deviating visits have at least 20 reference stars. For 13 % of them more than 20 % of the reference visits deviate at the same time; the mean share is 17 %, against 1.0 % for random visits of the same cells.
- Use: the rule needs a minimum number of visits and the shared-epoch test before anything is counted; known variables and neighbour effects must be separated too, so that what remains can be tested for purity (D011). The origin of the remaining runs (real variables or artefacts) is not known. Limits: scores and visit weights come from the older noise model; counts are not a rate of events.

## T013 (2026-12-22): survey of artefacts among the sources with runs of faint visits

- Question: are the runs of faint visits found in T012 real variability or artefacts? How often does each known sign of an artefact occur among these sources, compared with ordinary sources of the same file, magnitude and number of visits?
- Data: visit series of the S1 development cells from run 3 of T005, the same as in T012; validation cells, held-out cells and the files of T010 are not read.
- Settings: `src/lastlightout/t013.py`, `scripts/t013.py` and `experiments/T013/config.json`, committed before the run. Two definitions: that of T012 (three or more visits fainter by at least 0.2 mag and five widths, one normal visit allowed between them, no second run, at most one faint visit elsewhere, more than 100 d) and a loose one (two or more visits, at least 0.15 mag, no further condition). Two controls without a run per source, measured at as many consecutive visits near the same time.
- Labels: every label that applies is recorded, and no source is removed. Number of visits (below 16, below 32); shared epochs, from at least 20 quiet reference stars of the same level-8 cell outside the source's own and adjacent level-12 pixels, and whether the run still meets its definition without the shared visits; depth in BP and RP, from visits of three or more transits; visits of a single transit; transits set aside by the flag mask; other sources in the same or adjacent level-12 pixels that deviate at the same epochs; recurrence; deviating visits elsewhere; runs at the start or end of the series.
- Inspection: a random 100 of the sources that keep their run after the shared-epoch test and have at least 16 visits, mixed with 40 controls, judged without knowledge of which is which. The classes of the DR4 variability tables are added afterwards from the list of identifiers.
- Not tested, because the visit series do not contain it: dependence on scan angle and field of view, and neighbours closer than the level-12 pixel (about 51 arcsec). A source without any label of doubt is therefore not shown to be real.
- Use: design of the detector rule and the vetoes (D011). No source is claimed as a candidate and no rate of events is derived. The thresholds of the labels were set in advance and are not calibrated; the controls give the rate at which each label occurs in ordinary sources.
- Outcome: open.
