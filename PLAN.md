# Last Light Out: research plan

Version 0.2.1, 2026-12-20. Phase F (feasibility). The full search plan is deferred until phase F has decided whether, and at what scope, the search goes ahead (D002, D003).

## Current scope (D012, 2026-12-22)

The project now answers one question on the 10 % sample: how often do ordinary stars with a reliable parallax dim by 0.1-0.5 mag for 100 days or more, with measured completeness? The full pass (phase P), all other targets, detectors D4-D6 and GPU code are dropped. The text below is the earlier, wider plan; it is kept as a record and is valid only where D012 keeps it. A rewritten plan for this scope follows.

## Aim

Search the epoch photometry of Gaia DR4 for rare or unexplained variable-star behaviour, first of all long, non-periodic dimming events, with artefacts of the scanning law and processing removed, and report every result honestly, including nulls.

## Why a feasibility phase first

An evaluation of the access facts (`docs/DATA.md`), the published DR4 work of the first weeks and the resources of the project gave three reasons not to start a full-sky search now:

1. Sampling. Sources have about 42 field-of-view transits in the median, grouped in visits. A 100-day event in a source with 20 visits covers about one visit on average, so the fraction of events that can be recovered at all may be low. This must be measured before a search is designed around it.
2. Confirmation. A dimming found only in Gaia data cannot be called real without independent evidence. Whether public surveys (ZTF, ASAS-SN, ATLAS and others) can decide candidate events must be measured.
3. Operations. A full pass over the 7.075 TB of epoch photometry needs streaming compute whose access, terms and throughput are not yet established.

## Target population

Sources in `gaia_source` with G ≤ 19 (provisional; F1 also reports G 19–20.5). Results of phase F are weighted to this population by magnitude and ecliptic latitude; source density is reported per stratum but not used as a weight, because one cell per position leaves rare density classes unsampled in some latitude bands.

## Hold-out, fixed now (content-blind)

- Unit: HEALPix level-8 cell (nested), cell = `source_id // 2**43`.
- A cell is held out if `int(sha256(f"{SALT}:{cell}").hexdigest(), 16) % 5 == 0`, with `SALT = a3f4d71c83d99db44562e86752711e9e`. Expected share 20 %.
- Fixed on 2026-12-20, before any search. Phase-0 probes read epoch rows of a handful of sources for format checks only (listed in `log/LEDGER.md` as T000). No phase-F work selects sources in held-out cells; F2 queries exclude them in ADQL.
- The loader that enforces the lock, the treatment of sources near cell boundaries and the single opening are specified and reviewed before any bulk search.

## Phase F: three tests (target: four weeks, decided without waiting for outside replies)

### F1, recoverability from the sampling alone (T001)

- Sources: about 150 sky positions in five |ecliptic latitude| bands and six longitude bins, outside held-out cells; about 20 sources per position spread over magnitude and density; transit times via DataLink (about 6 h of anonymous calls). Only times and per-transit flags are kept; fluxes are dropped on receipt.
- Definitions: a transit is one field-of-view row; a visit is a group of transits with gaps under 2 days.
- Events: dips of 30, 100, 300 and 600 days, box-shaped and triangular, start times uniform over the mission (and beyond its edges for events partly covered). For each source and event, report the number of in-dip visits (≥1, ≥2, ≥3) and whether there is a visit before and after.
- Faint sources: for each magnitude bin, count in-dip transits as lost when the dipped source would fall below G 20.7.
- Reported per stratum and weighted to the target population.
- Decision threshold, fixed before the computation: F1 passes if, weighted to the target population, at least 30 % of 300-day box dips of depth 0.5 mag have ≥2 in-dip visits and at least one visit outside the dip. Below 10 %: the dimming search is not continued in this form. In between: the search is restricted to the strata that pass.

### F2, decidability by independent data

- Positive control: about 20 published long-dimming events, checked with the same procedure.
- Candidates: about 120 objects selected from DR4 summary tables (`science_alerts`, `vari_summary`, `vari_classifier_result`, `spurious_signal`, `vari_unsupervised`), stratified by event epoch (2014–2017 versus 2018 onward), magnitude, declination (north or south of −30°) and crowding, about equal numbers per stratum, reweighted to the target population.
- Each candidate is scored confirmed (independent data show the event), refuted (independent data cover the epoch with sufficient precision and show no event), or undecidable. Coverage counts only with at least 3 independent epochs inside and 3 outside the event, photometric precision no worse than one third of the depth, and no unresolved neighbour within the survey's resolution.
- Decision threshold, fixed now: F2 passes if, weighted to the target population, at most 60 % of candidates are undecidable. Otherwise the search is limited to the strata where most candidates are decidable, or stopped.
- Whether a candidate is already published is recorded but does not enter the score.

### F3, operations

- Terms of use of the archive and of the compute platform for streamed bulk reads (read 2026-12-20; see D003).
- On the platform that would run the search: rows per file, decode CPU seconds per transit row, peak memory, sustained download rate over at least two hours, and time for a fixed reference reduction (per-source summary of times and fluxes), on files sampled by source density outside held-out cells. Throughput is reported per transit row so that it transfers to any volume.

## Data discipline in phase F

- Every ADQL query, DataLink batch, external light curve and bulk file read in phase F is recorded in `log/LEDGER.md` (query text or source-list hash, counts).
- Every download writes a manifest line (url, bytes, Last-Modified, sha256).
- Phase F is exploratory. Any later confirmatory test is designed and registered before it touches the held-out cells.

## Phase S (1 % subset) and phase P (single full pass)

**Changed by D011 (2026-12-22):** first target are non-periodic dips and fades of 100 days or more at 14.5 <= G < 19; the sample is 10 % of the files; the coverage of Gaia's own variability tables is checked first; phase P starts only after a gate. Where the text below differs, D011 holds.

Replaces F2 and "After phase F". Values marked (a) are assumptions that phase S measures before they are fixed; the others come from `docs/DATA.md`, T001 and T002. The table under "Compute and wall time" gives the transfer volume of every step.

### Scope

One-off events lasting months to years in G, BP and RP: dips, fades, disappearances, brightenings, and microlensing outside DPAC's selection (brightenings with constant baseline, G0 < 19, tE > 20 d, 1 < BP−RP < 4). Population: every non-held-out ("open") source in the epoch files with ≥ 8 clean G transits (provisional) and G ≤ 20.5, whether or not it is in `gaia_source` (817 M entries of `all_source_photometry` are not; they carry a flag). About 0.46 bn open sources have G < 19 (T001 weights: 5.16 M in a 0.9 % sample, times 0.8). Every source keeps the score of every search detector (T1–T4, D1–D3, D6 below). Paczyński fits (D4) and periodograms (D5) refine and annotate sources above the loose thresholds; they are not scores for every source.

Rule for the design: the archive is read in full once. Phase P therefore stores, for every open source, the inputs of every search detector and of the planned vetting, and everything that cannot be redone from the stored products is decided in phase S (list under phase P).

### Phase S

**S0 Preconditions.**
- Hold-out loader reviewed. It guards the auxiliary tables too: held-out rows are dropped and only counted.
- File index, built on the hosted platform from the Parquet footers of all 33,470 files and `_MD5SUM.txt`: rows, source_id range, level-8 cells touched, whether held-out cells occur. It is the work ledger for S, P and the final test.
- Boundary check: are files sorted by source_id, do ranges overlap, does a source or a level-8 cell continue in the next file? All later processing works on complete cells with carry-over across files; a source is scored once.
- Population and auxiliary join, staged on the hosted platform from the bulk files (TAP truncates silently at 50,000 rows): per source mean G, BP, RP, `in_gaia_source`, primary/secondary, `spurious_signal` and `vari_*` summary columns. Completeness is verified: each epoch source has one row; unmatched sources are counted and flagged. `science_alerts`, `alerts_mixedin_sourceids` and `gaia_gaps` are downloaded in full.
- Platform limits are taken from the platform's published documentation and terms, not probed by tests (D007): session length, working-disk and dataset quotas, and whether parallel sessions are allowed; without a documented allowance, one session runs at a time. Measured only in the course of regular work: one representative output shard pulled to the archive disk and hash-verified, with the pull rate from the platform and the copy rate inside the local network, and recovery after an interruption. The platform is treated as transient storage only.
- Controls: the 19 published events are resolved to DR4 identifiers by position, and hold-out status is recomputed from them before epoch data are requested. At present 4 are held out and 1 is unresolved; 14 remain, 4 of them microlensing.
- *Exit:* index covers every file once; boundary rule fixed; join complete; loader tests pass; limits recorded.

**S1 Subset.** 335 files (1.0 %: 71 GB, 1.2 bn rows, about 0.94 bn open; about 22 M open sources, 4.6 M with G < 19).
- Files are drawn by salted hash in 15 strata (five |β| bands × three row-density classes), proportional to rows, at least 12 per stratum. Cells cut by the edge of a drawn file (they continue in the neighbouring file of the same sector, D008) are excluded from analysis instead of being completed from the neighbouring files (D009); no incomplete cell is processed.
- The list is hashed before download. Development and validation are assigned by level-8 cell (salted hash, two thirds to one third).
- All open rows are kept lossless in reduced form: 19–55 GB at 20–58 bytes per row, to be measured. A copy stays on the hosted platform only while its quota allows; the primary copy goes to the archive disk and is downloaded once to the main laptop and copied to the second laptop over the local network.
- Storage measurement: every phase-P product is encoded for the subset with the production encoder, list-valued flags included; sizes and visits per source are reported per stratum and scaled by rows. Product sizes and session counts are fixed from these numbers only.

Patches instead of random sources: patches are phase P's work unit and allow neighbour-based artefact tests; the cost is clustering, so uncertainties come from a bootstrap over files.

Controls come by DataLink (about 3,000 open sources, 6 h): alert sources where a catalogued star faded or brightened, the verified published events, DPAC microlensing events, known RCB stars and dippers; as negatives, literature constants and galaxies.

**S2 Noise and artefact model (no injections).** Groups: G bin (0.5 mag) × density × scan pattern × primary/secondary. Per group:
- observed scatter over quoted error, per band;
- outlier rate per bit of the four flag columns, which fixes the per-transit mask;
- probability p that an expected transit is present, by magnitude, crowding and epoch;
- a patch-epoch table (per level-8 cell and visit: median normalised residual, fractions beyond ±3σ, fraction of expected sources missing), compared with `gaia_gaps`.

Raw series are used; DPAC's outlier rejection is only a flag. Data are streamed cell by cell with reused buffers; peak memory and run time, including surrogate generation with its repetitions and sorting, are benchmarked on the densest files against 32 GB before the null runs are sized. *Exit:* normalised residuals of the low-variability majority have robust width 0.9–1.1 in every group.

**S3 Detectors,** all on visit-level series (a visit is a group of transits with gaps under 2 days).

*Computed in P for every source (cost linear in visits):*
- T1 dip, T2 brightening: scan statistic over a fixed set of window lengths (dyadic, 20–1300 d) with box, triangular and fast-rise templates, in two scalings (group noise; the source's robust scatter), so that neither a long event nor a noisy source hides a window.
- T3 fade/disappearance: change point, trend, and visits missed relative to level-10 neighbours of similar brightness in the same level-8 cell.
- T4 smooth bump, the stand-in for the microlensing bank: symmetric bump templates (12 log-spaced widths, 10–2000 d; peaks up to one width outside the window), plus the summed positive excess and the lag-1 correlation of visit residuals, which respond to broad, blended magnifications below the T2 threshold.

*Computed after P from the stored visit series (product V), again for every source:* D1–D3, the same searches with the noise scale taken outside the tested window and all window lengths; D6, isolation score within the group; colour change per window, labelled grey or reddened.

*Refinement above the loose thresholds:* D4 Paczyński fits with blending and parallax, no colour or G0 cut (on V); D5 Lomb-Scargle, 0.0004–25 d⁻¹, scan-law comb marked, on the transit rows (C, W) of tight candidates, controls and a random comparison sample (≤ 10⁶ sources).

**S4 Sensitivity and false alarms, measured before any candidate list is opened.**

*Injections* go into real open light curves on their real sampling; hosts are random, variables included. The signal is applied to the source's mean flux and the transit's residual is rescaled to the group noise at the new brightness. Only the additional loss is simulated: an observed transit is kept with probability p(new)/p(original), capped at 1, since the original incompleteness is already in the data; for brightenings missing transits stay missing. Eligibility (≥ 8 clean transits) is applied again; hosts that drop out count as misses. A recovery must overlap the injected event in time and have its direction. Grid:
- dips of 30–1000 d, box, triangular and asymmetric, 0.05–2 mag, including partly covered events;
- steps, ramps and complete disappearance;
- microlensing with tE 20–1000 d, u0 0.05–1, parallax 0–0.5, blending 0.2–1, peaks inside and outside the window;
- outbursts of 0.3–3 mag over 10–300 d.

250 injections per event cell and stratum (4 magnitude ranges × 5 |β| bands × 3 densities; about 2.5 M light curves; binomial standard error ≤ 0.032).

Recovery targets at the tight threshold, fixed now:

| Event | Stratum | Target |
|---|---|---|
| Box dip ≥ 0.2 mag (G ≤ 17) or ≥ 0.5 mag (17 < G ≤ 19), 100–600 d | each \|β\| band | ≥ 0.8 × the T001 sampling ceiling (300 d, weighted: ≥ 0.73) |
| Same, 19 < G ≤ 20.5 | weighted | ≥ 0.5, else no claims in this stratum |
| Step ≥ 0.3 mag at least 200 d before the end; disappearance | G ≤ 19 | ≥ 0.85 |
| Microlensing, tE 40–320 d, u0 < 0.5, fully covered | G0 ≤ 19 | ≥ 0.7 |
| Microlensing, tE > 320 d, or peak outside the window, or G0 19–20.5 | each | ≥ 0.3, else dropped from claims |
| DPAC microlensing events, G0 < 19 | open sky | ≥ 0.9 |
| Alert and published events, ≥ 3 in-event visits, ≥ 0.5 mag | open sky | ≥ 0.8 |
| 30-d events | all | reported, no target (ceiling 0.08) |

*Structured null.* Surrogates keep each host's real timestamps, masks and gaps and the measured patch-epoch residual field of its cell. Whole-visit residual blocks (three bands together) are placed on them from quiet donor stars of the same group and scan-angle class. Surrogates pass the whole pipeline, vetoes included. Their score tails are compared with untouched real control patches; a group whose real tail exceeds the surrogate tail more than threefold at the 10⁻⁴ level is excluded from claims.

False-alarm budget:
- At most 1 chance detection per 10⁶ sources, all detectors counted jointly, shown at the level the data allow. Independent trials are limited by supply: one surrogate per quiet host, each donor block used once, gives about 1.5–2 × 10⁷ (a) in the subset (0.94 bn open transit rows cannot give more). Only these count towards n. The stated rate is the exact one-sided 95 % binomial (Clopper-Pearson) upper bound for k exceedances in n trials; for k = 0 it is 1 − 0.05^(1/n), below 10⁻⁶ only for n ≥ 3 × 10⁶. It is stated for all sources together (about 2 × 10⁻⁷ at k = 0) and for each of 12 families of groups (magnitude range × density); where a family has fewer trials, the weaker bound it supports is the claim. Single groups (about 300, some 10⁴–10⁵ trials each) are only checked at the 10⁻⁴ level. Up to ten further resamples per host with reused blocks smooth the per-group threshold estimates; they are not counted in n. The bound holds under the null model; the tail comparison above tests the model.
- On validation cells, at most 2 real candidates per 10⁵ target sources after vetoes.
- No file or group holds more than five times its share; thresholds are recomputed leaving each file out.
- A stratum where targets and budget cannot both hold is excluded from claims.

*Vetoes* (`spurious_signal` correlations at 0.5–0.8, sig24/sig35 cuts, secondary flag, gap adjacency, excess factor, patch-epoch veto) are chosen and frozen on development cells only. A filter becomes a veto if it removes ≥ 50 % of development detections in some group and loses ≤ 5 % of known real events, measured against matched non-event sources; otherwise it is an annotation. Colour discriminates only if it separates known RCB declines from microlensing with AUC ≥ 0.9. Validation cells are evaluated once with everything frozen.

**S5 Subset search and decidability.** Thresholds and vetoes go into the ledger; then the validation lists are opened and cross-matched, and the actual validation candidates and the verified controls are scored confirmed, refuted or undecidable under the F2 rules. Threshold unchanged: at most 60 % undecidable, else claims are limited to decidable strata. Novelty is stated only after full-text reading.

**S6 Rehearsal and freeze.**
- Equivalence: on the subset, D1–D3, D6, D4 fits and every veto are run once from the lossless rows and once from the encoded products V, B, D and X alone. Recovery per injected family and stratum may differ by at most 0.01, and the tight candidate lists must overlap by ≥ 99 %. This fixes the quantisation, the visit definition and the per-transit mask.
- Margin for transit-level data, shown on validation cells before P is started: sources are ranked by their T1–T4 statistics relative to the tight thresholds. Product C takes those above half the tight value (≤ 2 % of sources), product W those above a quarter (≤ 8 % more). Under every declared variant (noise scales × 0.8–1.25, all window lengths, D1–D3 and D6 in place of T1–T4, tight thresholds lowered to 0.7 of their value) the tight selection must lie inside C for 100 % of real validation candidates and ≥ 99.9 % of recovered injections, and inside C + W for all of them. If not, the margins are widened and re-measured. P is not started until this is shown.
- The phase-P code runs on the subset on the hosted platform and on 10 files on each laptop; integer-quantised outputs must be byte-identical on all three machines.
- *Entry to P:* S4 evaluated; equivalence and retention passed; a triage of the 200 top candidates per detector shows no artefact needing a quantity absent from the products; cost ≤ 15 µs CPU per open row, decoding included; measured product sizes fit the archive disk, and the pull of session outputs is shown to keep up.
- Frozen: loader, index, boundary rule, per-transit flag mask, visit grouping, within-visit weighting, encodings, T1–T4, loose thresholds and margins, schema, environment, auxiliary join. Not frozen: noise tables, D1–D6, tight thresholds, vetoes and vetting, which all work from stored products.

### Phase P: the single pass

Per file: stream, verify MD5, drop held-out rows (counted per file), compute on complete cells, write, delete.

| Product | Content | Sources | Size before measurement (a) |
|---|---|---|---|
| V | visit series of every open source, no magnitude or transit cut: per visit the time, mean G, BP and RP flux (quantised in log flux, not residuals), their errors, transits used and masked, and the difference between masked and unmasked G mean; 13 bytes per visit | 2.2 bn, 17–25 visits each | 486–715 GB |
| B | feature vector: counts, robust location/scatter/shape, best window per trigger T1–T4 in both scalings, colour slopes, missed-visit statistics; 88 bytes | 1.5 bn | 132 GB |
| C | lossless transit rows (all flags): trigger allowance ≤ 2 % (30 M), plus, reserved on top, a 0.5 % random sample (7.5 M) and control and alert sources (< 0.1 M) | about 38 M | 113–165 GB |
| W | transit rows of the wider margin (next ≤ 8 %), quantised to 1/16 of the noise, with the flag bits any mask could use; enough for D5 and transit-level vetoes | about 120 M | 60–90 GB |
| A | lossless transit rows of sources with < 8 clean G transits | 0.7 bn | 15–20 GB |
| D | patch-epoch table with expected visits per cell | 0.63 M cells | < 1 GB |
| X | auxiliary join (S0) | 2.2 bn | 45–60 GB |

Total 852–1,183 GB before measurement, i.e. 43–60 output sessions of 20 GB. V replaces both the coarse binned light curve and the former optional product E (quantised transits of G ≤ 19 sources), which is dropped: V covers every source at the time resolution all search detectors use. Lossless transit rows of all sources (1.9–5.6 TB) cannot be stored.

What can be changed after P without reading the archive again:

| Later change | Recoverable from | |
|---|---|---|
| Noise tables, groups, scalings | V, X | yes |
| New or changed triggers and detectors on visit series; all thresholds; a failed retention or sensitivity target | V | yes: rerun at home from the archive disk |
| Neighbour and missed-visit statistics, patch-epoch table, vetoes | V (all sources of a cell), D, X | yes |
| Eligibility (minimum transits, magnitude limit) | V, A | yes |
| D5 or transit-level vetoes for sources outside C | W (margin shown in S6); beyond W by DataLink, about 10⁴ sources per day | yes inside C + W. Rule: a later change that puts more than 2 × 10⁴ candidates outside C + W is not adopted |
| Per-transit flag mask | C, W and A only | no: frozen in S2, tested in S6; V carries the masked count and the unmasked difference as a warning |
| Visit grouping, within-visit weighting, quantisation | — | no: frozen in S, fixed by the S6 equivalence test |
| Anything inside a visit for all sources (events under a few days, periodograms, per-transit scan angle) | C only | no: outside the scope, see "Left out" |
| Hold-out cells, cell boundary rule | — | no: fixed in S0 |

Where products live: the archive disk at home (2.2 TB free) is the primary store of all products. Each session writes at most about 20 GB; its output is pulled to the archive disk and hash-verified against the session ledger right after the session, and a file range counts as done only then. Hosted copies are transient: deleted after verification, or kept only while the quota allows. A session whose output is lost before verification is rerun for its file range alone.

Pull rate: 20 GB take 28 min at 12 MB/s, and the line carries 43 GB per hour. Sessions in series deliver 20 GB every 2–2.7 h (2.1–3.4 MB/s on average), two parallel sessions twice that; up to four parallel sessions stay within the line. P is therefore paced by the platform, not by the download: 98–115 h of session time in series, with 20–27 h of pulling inside that time.

Follow-up runs at home on the two laptops (CPU only, compiled array code, no GPU assumed), as independent jobs per file range taken from the shared queue; each laptop copies its working set from the archive disk once and returns scores to it.
- D1–D3, D6 on V for 1.5 bn sources at 0.5 ms: 210 CPU-hours.
- D4 on V: point-lens fits for the ≤ 30 M sources of the trigger allowance at 10 ms (a), 83 CPU-hours; parallax fits for ≤ 10⁶ survivors at 0.2 s (a), 56 CPU-hours.
- D5 for ≤ 10⁶ sources at 0.2 s (a): 56 CPU-hours.
- Together about 400 CPU-hours: 1.5–3 days on the two laptops (a: 12 cores).
- Working sets: main laptop two thirds of V (324–477 GB), the needed columns of X and D (≤ 60 GB) and the subset (19–55 GB), 403–592 GB against about 800 GB free; second laptop one third of V with the same extras, 241–353 GB. C and W are read from the archive disk per job.
- Only a bounded subset may go back to a hosted GPU: periodograms for all 30 M trigger sources would need an upload of ≤ 11 GB (quantised transit rows) and 8–25 GPU-hours. This is not part of the plan unless that upload is explicitly budgeted.

Archive disk total: products 852–1,183 GB, reduced subset 19–55 GB, detector scores about 30 GB (a), final-test products 231–321 GB (held-out rows are 27 % of the open ones): 1.13–1.59 TB of 2.2 TB.

**Hold-out (decision).** Held-out rows are dropped in P and never computed on. The final test is a separate, planned pass with frozen, reviewed code over only the files that contain held-out rows, run once after all exploration is finished. In the F3 sample 301 of 400 files contain such rows (77 % of bytes): about 5.45 TB, 13 h of transfer and 127 CPU-hours on the hosted platform; its products (231–321 GB) are pulled to the archive disk like those of P, and the frozen follow-up runs on them at home (about 110 CPU-hours). The file list comes from the index and the per-file counts of P. The test is pre-registered after the last possible change: when the detectors, tight thresholds and vetoes have been fixed on the phase-P products; nothing changes between registration and the test. Sealed, encrypted held-out outputs written during P were not chosen: they put computation on reserved data inside the exploratory pass and make the barrier depend on key custody.

### Compute and wall time

Transfer columns: archive→hosted; hosted→home (down, 12 MB/s); home→hosted (up).

| Step | Where | Wall time | Archive→hosted | Down | Up |
|---|---|---|---|---|---|
| S0 index, join, limit tests | hosted CPU | 1–2 days | ≤ 1.5 TB (a) | < 0.1 GB | < 0.01 GB |
| S1 subset, storage measurement | hosted CPU | < 3 h | 71 GB | 19–55 GB (0.4–1.3 h), to the archive disk | 0 |
| S1 controls (DataLink) | main laptop | 6 h | 0 (archive→home 0.05 GB) | 0 | 0 |
| S2 noise model | main laptop | 1–2 days | 0 | 0 | 0 |
| S3–S4 detectors, injections | main laptop | 3–5 days | 0 | 0 | 0 |
| S4 structured null (about 30 CPU-h) | second laptop | 1 day | 0 | 0 | 0 |
| D5, D4 on the subset | hosted GPU, on the hosted subset copy while it exists; else at home for sources above the loose thresholds | 10–20 GPU-h | 0 | < 0.1 GB | < 0.1 GB |
| S5 | main laptop | 5–8 days | 0 (surveys→home < 1 GB) | 0 | 0 |
| S6 | hosted CPU, both laptops | 1 day | 71 GB (archive→home 2.1 GB, shared locally) | hashes | < 0.1 GB |
| P: ≤ 392 CPU-h, 17 h download | hosted CPU, 43–60 sessions of about 2–2.7 h | 98–115 h of session time in series, half with two parallel sessions if the platform's documentation allows them; no day count is claimed before that | 7.075 TB | 852–1,183 GB, 28 min per session, 20–27 h in total | 0 |
| D1–D3, D6, D4 on V; D5 on C, W (about 400 CPU-h) | both laptops | 1.5–3 days (a), after 5–7 h (a) of copying working sets from the archive disk | 0 | 0 | 0 |
| Optional periodograms on a hosted GPU, only if budgeted | hosted GPU | 8–25 GPU-h | 0 | < 1 GB | ≤ 11 GB |
| Final test (127 CPU-h hosted, 110 CPU-h at home) | hosted CPU, 4 sessions; both laptops | 40 h, then 1 day | 5.45 TB | 231–321 GB (5.3–7.4 h) | 0 |

Total download to home is 1.10–1.56 TB; total upload stays below 1 GB unless the optional GPU run is budgeted. The P budget follows from the entry gate: 15 µs for each of about 94 bn open rows. Phase P uses no GPU: its triggers are linear in the number of visits, and every many-parameter search runs afterwards on stored products. Work units are independent (file ranges; surrogate and injection batches) and are taken from a shared queue; a ledger holds result hashes, and the merge verifies that each unit ran exactly once. The first two hours of P are the sustained-rate test of D005.

### Risks and checks

| Risk | Check |
|---|---|
| Rate, session or storage limits differ | documented limits read in S0; two-hour test in P; resumable per file |
| A session's output is lost before it is pulled | output pulled and hash-verified after every session; hosted copy deleted only after verification; rerun of that file range alone |
| Archive disk fails (single local copy) | hashes of all products in the ledger; the reduced subset and compact results also on the laptops; a second disk is the only full protection |
| Pulls fall behind the sessions | pull rate measured in S0; at most four parallel sessions; the next session waits for the verification of the last |
| Product sizes exceed storage | measured in S1; the margins of C and W are not cut below what S6 requires, V never |
| Cells or sources split across files | boundary check; complete-cell processing |
| Calibration faults mimic events | patch-epoch veto; structured null; no 30-d bin of candidate mid-times above three times its share |
| Scan-angle and blending artefacts | detection rate against `spurious_signal` and neighbour distance; negative controls |
| A frozen choice (mask, visit, quantisation) loses events | S6 equivalence test against lossless rows; everything else is redone from V |
| Overfitted thresholds or vetoes | development/validation by cell; final hold-out test |
| Subset unrepresentative | per-group rates in P against the subset prediction; groups off by a factor 3 are held back |
| Machines disagree; archive reissued | byte identity on three machines; manifests, per-file redo |

### Left out

Events under 30 d (sampling ceiling 0.08); anything inside a visit for all sources, including periodic classification (DPAC's main product; D5 runs on the subset and product C); binary-lens fits; CCD-level photometry, epoch astrometry and epoch spectra (not in bulk); detectors on sources with < 8 clean transits (rows kept in A); supernova-like new sources (labelled, not pursued); classifiers trained on DPAC labels (they learn the known classes).

---
