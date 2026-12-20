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
