# Last Light Out: research plan

Version 0.2.1, 2026-12-20. Phase F (feasibility). The full search plan is deferred until phase F has decided whether, and at what scope, the search goes ahead (D002, D003).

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

## After phase F

Decision (logged in `log/DECISIONS.md`): continue with a reduced search (archive-led selection of long dimmings plus DataLink light curves for selected sources, then bulk files if permitted), change course, or stop. A full plan with targets, injection-recovery design, artefact controls and multiple-testing rules is written only then.
