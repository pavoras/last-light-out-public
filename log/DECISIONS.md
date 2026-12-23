# Decisions

Scientific and methodological decisions, numbered, newest at the bottom.

## D001 (2026-12-20): Project setup and conventions
Last Light Out searches the Gaia DR4 epoch data for rare or unexplained variable-star behaviour. It adopts the conventions of an earlier project: a ledger of every test tried (`log/LEDGER.md`), pre-registration of tests before the data that test them are looked at (`prereg/`), a hold-out locked in the data loader by code, manifests (url, bytes, Last-Modified, sha256) for every download, and adversarial review of every pre-registration and every code path near the hold-out.
Method rules carried over from that search: every applicable class is reported for a case (no first-match rule order); thresholds are set per group and tested for robustness against single outlier groups; noise scales are estimated without injected signals present; sensitivity (recovery of injections and known objects) is measured before any search; novelty is claimed only after reading the full texts of prior work.

## D002 (2026-12-20): feasibility phase before any full search

An evaluation of the measured access facts, the DR4 literature of the first weeks and the available storage and compute found the original full-sky plan too heavy and its premises unmeasured: sparse and clustered sampling (median about 42 transits, lower quartile about 3), strong early competition in generic variability mining, and no established streaming compute. Decision: a two-week feasibility phase F with three tests (F1 recoverability from sampling, F2 independent confirmability, F3 operations), as set out in `PLAN.md` v0.1. The detailed full-search plan is deferred until phase F is judged. Pilot regions read in phase F are excluded from any later hold-out.

## D003 (2026-12-20): phase F revised after review; hold-out fixed; terms

- A review of `PLAN.md` v0.1 found that F1 had no decision threshold and was not an upper bound, that F2 confused "confirmable" with "confirmed" and was biased toward bright, alerted objects, that a few pilot regions do not sample the scanning law, that full-sky summary queries could steer a later hold-out, that per-file throughput does not transfer, that box dips overstate recoverability, and that two weeks over the turn of the year are unrealistic. `PLAN.md` v0.2 addresses each: F1 on about 150 positions over ecliptic latitude and longitude with ≥1/2/3-visit reporting, triangular and 30-day dips, a faint-source loss and fixed pass/stop thresholds; F2 scored confirmed / refuted / undecidable on a stratified sample with a fixed threshold and published events as a positive control; F3 per transit row on the target platform; four weeks.
- Hold-out fixed now, content-blind: HEALPix level-8 cells selected by a salted hash (20 %), defined in `PLAN.md` before any search. Phase-F work excludes these cells.
- Terms (read 2026-12-20): the bulk archive is provided for offline analysis and no fair-use limit was found; streaming multi-terabyte volumes through a hosted notebook platform is not clearly covered by that platform's terms, so phase F keeps hosted volumes small. Data licence CC BY-NC 3.0 IGO; DR4 results will credit ESA/Gaia/DPAC and cite the mission paper and the DR4 content paper.

## D004 (2026-12-20): F1 weighting by magnitude and ecliptic latitude only

- A review of the F1 code showed that with one HEALPix level-8 cell per position (30 positions per latitude band), density classes that are rare within a band are often not sampled at all, so weighting by density as well would either abort or impute unsampled strata. F1 is therefore weighted by magnitude bin and |ecliptic latitude| band only; recoverability is still reported per density class. Uncertainty comes from a bootstrap over positions within each latitude band. Changed before any source was selected.

## D005 (2026-12-20): F3 download rate measured continuously, not over two hours

- PLAN F3 asks for the sustained download rate over at least two hours. At the rate seen in the phase-0 probe (about 100 MB/s) two hours of continuous download move about 700 GB, far more than phase F should move through a hosted notebook platform (D003).
- F3 therefore downloads continuously up to a file cap (400 files, about 90 GB; hard byte cap 110 GB including failed attempts) and reports the rate per 5-minute window and its trend. The summary states the duration actually measured; the extrapolated download time for the full archive is labelled as resting on that rate.
- The two-hour sustained rate is measured on the first production run, whose first two hours serve as that test.

## D006 (2026-12-21): phase S and a single full pass P replace "After phase F"; final test as a separate pass

- Phase F showed that a full pass over the epoch photometry is operationally feasible (T002: 400 files, 0 errors, about 17 h download and 42 CPU-hours extrapolated). The archive will be read in full once. Before that, phase S develops and validates every detector, noise model, injection-recovery measurement and veto on a stratified 1 % file subset (development and validation files kept apart). `PLAN.md` now holds phases S and P.
- P stores, for every open source, a compact visit-level series together with summary products, so detectors, thresholds and vetoes defined later can be re-run without reading the archive again. Choices that cannot be redone from stored products (flag mask, visit grouping, within-visit weighting, quantisation, loose-selection margin) are frozen in S; P does not start until the S validation files show that the final selection lies inside the stored margin.
- The hold-out stays untouched during exploration: P drops held-out rows and only counts them. The final test is a separate, planned pass with frozen, reviewed code over only the archive files that contain held-out rows, run once after all exploration is finished.
- The plan went through three independent review rounds before adoption; open measurements (platform storage limits, visits per source, sizes marked as assumptions) are taken in S0/S1 before they are relied on.

## D007 (2026-12-21): hosted-platform limits from documentation, not from tests

- S0 originally measured the hosted platform's limits (quotas, parallel sessions, output retention) with small tests. Deliberately running into a free service's limits is not appropriate use of it. The limits are therefore taken from the platform's published documentation and terms; where the documentation does not allow parallel sessions, sessions run one at a time.
- Rates and recovery are still measured, but only during regular work: the first output shard is pulled and hash-verified, and interruptions are handled when they occur. Session counts and wall times in `PLAN.md` that assumed two parallel sessions are upper-bound speeds, not commitments.

## D008 (2026-12-21): boundary rule; file index built from footers

- T003 shows that no source spans two files, while level-8 cells continue across file boundaries inside a sector and never across sectors or regions. Processing therefore works per sector, or per file with the cut cells completed from the neighbouring files of the same sector; a cell is complete once its sector's files that touch it are read. Every source is scored once because it lies in exactly one file.
- The file index needs only Parquet footers (0.54 GB for the whole archive), so it was built from home rather than on the hosted platform as PLAN S0 foresaw; the result is the same.

## D009 (2026-12-21): S1 excludes cut edge cells instead of completing them

- A drawn file spans about 270 level-8 cells on average; only its first and last cell can continue into a neighbouring file (D008). Completing them would add up to two neighbouring files per drawn file, roughly tripling the download for about 1 % more cells. The cut edge cells are therefore excluded from the S1 analysis and listed; every analysed cell is complete. Neighbour-based artefact tests use the complete interior cells.
- The draw takes a file into a stratum only while that brings the stratum's rows closer to its target; the minimum of 12 files per stratum raises the subset to 348 files and 1.29 bn rows (1.06 % of the archive).

## D010 — Noise model and detector statistics (S2/S3) fixed for the first run (2026-12-21)
Commit 64c0e29. After three adversarial review rounds and a closing check:
- Dip scores D1/D2 include the variance of the baseline median and are mapped as Student t with nu = 0.37 n_out + 10; they then pass, like every detector score, through the group-wise empirical normalisation. Null 99.9 % quantiles on simulated white noise: 3.0-4.3 (n = 8-200); 4.2-4.9 when the true scatter is twice the model.
- Normalisation is empirical per (magnitude group, visit class) cell with a generalised Pareto tail fitted to the top 10 % and anchored at the cell maximum; scores beyond the data gain at most one decade and are flagged. Cells with fewer than 1000 sources are merged with neighbours (merge span <= 2 mag, fallback <= 1 mag) or marked unnormalised and excluded from ranking. Every score carries status bits (beyond data, merged, unnormalised, fallback, small group); no default silently fills a missing noise model, floor or flag.
- An additive noise floor c_g per group enters all kernels and the isolated-transit statistic.
- Leave-one-file-out normalisation excludes the scored file by key.
Reason: the first version fired far too often on noise (null quantiles up to 11.8) and gave spurious significance in sparse cells. Not yet checked on real data: whether min_cell = 1000 fits, the identifiability of c_g, and the GPD fit on real score distributions; these are the first checks of the S2 run.

## D011 — One first target, a larger sample, tables checked first, and a gate before the full pass (2026-12-22)
Changes phase S of the plan; follows an external-view review of the whole path and an adversarial review of the change.
- *First target:* non-periodic dips and fades of 100 days or more at 14.5 <= G < 19. The other classes stay in the plan and come second. G < 14.5 supports no claim (no confirmed error model).
- *Noise:* the G model of T008 enters the chain with a width factor per group (density, latitude) measured on development data and checked on fresh files. BP and RP modelling ends with T009; their visits of one or two transits are shown, not counted.
- *First check, before more is built:* what share of dips and fades discovered by other surveys is missing from Gaia's own variability tables, and what share could be confirmed by a survey other than the discovering one. If nearly all are in the tables, preselected sources are the better search and the full pass loses its main reason.
- *Order after that:* survey of artefacts on S1 development cells with the existing D1/D3 scores (used to design rules and vetoes only; no candidate from it is claimed, and no rate, before the sensitivity is measured), then the G model in the chain, detector rule and shared-epoch veto, injections with transits replayed, false-alarm measurement, freeze.
- *Detector rule:* open between three deviating visits and a second tier of two that needs independent confirmation; decided on measured one-sided outlier runs and injections. Requiring three visits lowers the sampling ceiling of T001 from 0.65 to 0.37 at 100 d and from 0.91 to 0.85 at 300 d. The measured depth cut lies below the claimed depth.
- *Sample:* 10 % of the files (T010). Test files among the 2,934 new ones: sha256("LLO-S1X-role-2026-12-22:" + path) mod 8 < 3, whole files, about 15 M sources with G < 19 (estimate). They stay closed until code, thresholds and comparison lists are frozen in a committed lock; the loader enforces it. The other new files serve exploration. The held-out 20 % of the sky stays for the final test.
- *Gate:* the full pass is no longer automatic. It goes ahead in the strata where all of these hold, measured on the test files: (1) recovery and false-alarm targets of the plan are met; (2) at least two thirds of the decidable candidates are confirmed by independent data; (3) the purity in (2) also holds in every published class of candidates, measured by blind inspection of a random sample of at least 100 per class (all, if fewer), with its 95 % interval; the number of candidates is not limited: every candidate is classified by code and kept in the catalogue; (4) at least one new, independently confirmed event is expected from the full pass, with its uncertainty stated; (5) the undecidable share is at most 60 %, or the internal evidence below has proved itself.
- *Events that no other survey can decide* (before 2018, faint, far south) are expected among the new ones and are not dropped. Every candidate is confirmed, refuted or undecidable. Undecidable ones are graded on Gaia's own evidence: the event in G, BP and RP, in both fields of view and in several visits, no neighbour or scan-angle effect, no shared epoch. The grade is trusted only where, on decidable events of similar brightness, sky density and depth, at least two thirds of the well-graded ones prove real. Such events are published as candidates, never as confirmed, and can be followed up by new observations or later data releases.
Reasons: at 0.2 mag the search is limited by deviating visits, not by the noise width (T008); 1 % of the files is too small to show whether unlisted events exist; a gate on a count of new hits in the test files would fail by chance even if the full pass were worthwhile.

## D012 — Scope reduced to one measurement on the 10 % sample; full pass and other targets dropped (2026-12-22)
Replaces the goals of phases S and P in the plan and the gate of D011. Follows an independent review of the whole project.
- *Question:* how often do ordinary stars with a reliable parallax dim by 0.1-0.5 mag for 100 days or more, at 14.5 <= G < 19, with the completeness measured by injection and recovery? The result is a rate or an upper limit. A null is a result.
- *Why:* within three weeks of the release many public searches of the DR4 epoch photometry appeared, at least two of which state that they read all files; the head start on finding individual objects is gone. No rate with measured completeness for long, shallow dims in millions of stars was found. The closest published limit known to us covers about 21,000 nearby stars (below 0.018 % for depths of 10-40 %). These statements rest on the authors' own descriptions, not on a check of their data.
- *Dropped, with reasons:*
  - the single full pass (phase P) and its gate: the 10 % sample (T010) already bounds the rate far below the published limit, if enough stars are usable; ten times more stars do not remove the main uncertainty, which is purity;
  - all other targets (periodic signals, short dips, brightenings, microlensing, vanishing stars): competition or missing means of confirmation;
  - GPU code and further speed work on the search: the measurement needs an estimated 15 CPU-hours for the whole archive, a tenth of that for the sample;
  - detectors D4-D6 (periods, unusual shapes) and a separate survey of missing visits as a target.
- *Kept:* the download and reduction of the 10 % sample; the noise model of T008; the search statistics with the noise scale outside the tested window (branch `search-code`, tested on simulated series, not reviewed); injections, false-alarm measurement, artefact vetoes, test files closed until a committed lock (D011), the hold-out.
- *Points at which the project ends:* (1) 2026-12-31: fewer than 3 million usable stars expected, or an expected limit less than ten times sharper than 0.018 %, or the number published by others. (2) 2027-01-20, on the 1 % subset: recovery below 50 % at 0.3 mag and 300 d, or more than 5 unexplained cases per million stars, or fewer than two thirds real in a blind inspection. (3) 2027-02-28: no complete draft. At any time: a calibrated rate for more than a million stars published by others. New work is searched for daily.
- *Correction to the use of T011:* no published event was missing from `vari_summary`, but only 7 events that are not young stars lie at 14.5 <= G < 19. For the target of this decision it therefore remains open whether Gaia's own tables contain such events.
- The plan is rewritten for this scope before further code is built. The pool software moves to a repository of its own; the version here stays as it is, because it produced and still produces the data of this project.
