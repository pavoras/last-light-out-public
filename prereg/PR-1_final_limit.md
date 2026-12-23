# PR-1: the limit from the test files

Status: draft until end point 2 is decided. Fixed by the commit that fills the places marked [ ] and is named in the lock of the test files. Places are filled with values and hashes only; the text above them is not changed.

## Question
What is the largest share of main-sequence stars that can have shown a single smooth dim of 0.2-0.5 mag lasting 300-1,200 d within the 5.5 years of Gaia DR4 photometry, given the number found in stars not searched before? Any number of selected stars, zero included, gives a result.

## Data
The 1,116 test files (`docs/TEST_FILES.md`). They are closed by `testlock` and opened once, with a committed lock that names the code commit and every file below. The held-out 20 % of the sky is dropped from every file and stays closed.

## Earlier contact with the test files
Before the split of 2026-12-22, or without regard to it (`docs/TEST_FILES.md`):
- *First probe of the archive:* epoch photometry of 50 random stars was fetched, two of them in test files. Only size, time and number of rows were printed; the reply was not decoded.
- *T001:* observation times and flags of 80 stars, no flux. *T002:* 13 test files decoded; only row counts and timings kept. *T000, T014:* numbers of observations and catalogue values.
- *T011:* from Gaia's tables, range, scatter and skewness of 10 published events, variability class or flag and flux percentiles of 11; flux scatter of 4,465 random stars.

After it: catalogue values of the 81 dimming stars found in ZTF, two of which lie in test files and in the population (`experiments/S9/ztf.json`).

No light curve of a star in a test file was looked at; those of two were transferred. T011 influenced which question is asked (D011, D012). The thresholds come from S1 only.

*What follows.* The test is blind to the result of the search: no threshold was set on these files, and neither a selected star nor their number is known. It is not blind in the choice of the question, and it is known that a few published events lie in these files. If the search selects one of them it counts like any other star; this can raise the limit, not lower it. The table of selected stars marks them.

## Settings
| File | sha256 |
|---|---|
| `experiments/S5/config.json` (population, neighbour cut, statistic, random order) | [ ] |
| `experiments/S6/settings.json` and the completeness settings and results of the open files that it names | [ ] [ ] [ ] |
| `experiments/S7/labels.json`, `experiments/S7/inspection.json` | [ ] [ ] |
| `experiments/S7/inspection_open.json` (purity; absent if no star was selected), `experiments/S7/selected_open.json` | [ ] [ ] |
| `experiments/S5/neighbours.json`, `experiments/S5/expected.json` | [ ] [ ] |
| `experiments/S9/config.json` (formula), `experiments/S9/coverage.json` | [ ] [ ] |

## Selection
Main-sequence stars of complete open cells, median G 14.5-19, parallax over error above 10, RUWE below 1.4, 32 visits or more, after the neighbour cut. Selected: run statistic L >= 5, at most one faint visit outside the run. No veto; no star is removed by label or inspection. A second count allows a missing RUWE.

## Chain
All commands of `docs/STEP5.md` with `--files test --lock experiments/S9/lock.json`, results in `experiments/S9/`, in this order:
1. `extension_series.py`, `population_table.py catalogue`, `stars`, `table`, `noise_widths.py`, `neighbour_cut.py fetch`, `table`: N.
2. `run_search.py search` (prints a hash only) and `expected`.
3. `s6_completeness.py run --role test --result experiments/S9/completeness_test.json`: C, with the hosts, grid and seeds of the settings. The results of 1 to 3 are committed before the next step.
4. `run_search.py reveal`, once; `s9_limit.py selected --group test`: k.
5. `s9_limit.py limit --group test`: the result. Then labels and table of the selected stars.

The chain has run before, unchanged, on the validation cells of S1 (steps 1, 2 and 4) and on the open files (`s9_limit.py limit --group open`).

## Formula
N population stars after the cut, k of them selected, C_b (b = 1 to 2,000) the bootstrap values of the completeness (files, then their stars) for dims fully inside the data, averaged over a log-uniform mix of 0.2-0.5 mag and 300-1,200 d. The limit is the R that solves

mean over b of P(Poisson(R N C_b) <= k) = 0.05.

- N is a count and has no uncertainty. k holds all selected stars, whatever was measured; nothing is subtracted for chance; hosts with a run of their own count as not recovered. This can only raise the limit.
- *Averaging.* P(Poisson(m) <= k) is convex in m for m > k, and the limit lies there. The limit is therefore never below the one at the mean of C.
- *Coverage.* For 1.2-1.4 million stars, true shares of 0.3-10 per million and a completeness of 0.6-0.9 measured with an error of 0-0.03, the limit is above the true share in at least 95.0 % of simulated cases (`experiments/S9/coverage.json`).
- *Which completeness.* That of the test files, whatever the open files gave; both are reported.
- *Which limit.* Four are computed: box and fast fall, with and without stars that lack a RUWE, each with its own N, k and C. The highest is the headline. The same is done for the least favourable cell of the grid.
- *Per star-year:* N C T with C over all starts and T = 2,005 d plus the duration of the dim (mean of the mix 649 d).
- *Rate:* k P / (N C) with the purity P of the open files, only if k > 0 and the lower end of the two-sided 95 % interval (Clopper-Pearson) of P exceeds 0.5, which takes six judged stars or more. Its interval multiplies the ends of the 97.5 % intervals of k / (N C) and P.
- *Open and test files together:* k and N C_b added, marked as not blind, only if search and completeness settings are the same.

## Conditions at end point 2
The test files are opened only if none of these holds.
| Condition (open files) | Ends the project if | Value |
|---|---|---|
| recovery at 0.3 mag and 300 d over all starts, for each of box and fast fall | below 50 % for either | [ ] [ ] |
| unexplained stars, plain count | [12] or more, fixed from the star count before the list was opened | [ ] |
| judged stars; share judged artefacts | five or more judged, and more than half artefacts | [ ] [ ] |

## What is reported
Always: N, k with and without RUWE, the number expected from random order, completeness of both shapes and of the Gaussian, all limits, the table of selected stars with labels. The sentences are written by `s9.sentences`; the main one is:

> With 95 % confidence fewer than [ ] in a million such stars had a single smooth dim with a peak depth of 0.2-0.5 mag and a total duration of 300-1,200 d that began and ended within the 5.5 years of data (July 2014 to January 2020), if depths and durations are spread evenly in their logarithms, and fewer than [ ] in a million if all dims had the least favourable depth and duration tested.

- *k = 0:* "No such star was found; this excludes a larger share, not the existence of such stars."
- *Few:* k or more expected from random order (upper end of its interval) with a probability of 5 % or more: "The number is no larger than random order allows. None of the selected stars is claimed as a dim; all are listed."
- *Many:* otherwise: "The number is larger than random order allows. The limit is then set by the selected stars and holds whatever they are." No star is called a discovery on the strength of this test.

## If something fails
- *Crash before step 4:* the same command again, same code and lock. No step before 4 shows a number of selected stars.
- *A file that cannot be computed:* the chain does not go on without it. If it is unreadable at the source, a new lock before step 4 leaves it out of N, k and C, and the result names it.
- *A bug found before step 4:* corrected, reviewed, recorded; new lock, all affected steps again.
- *Stop during step 4 after the opening was recorded:* reported; the list is not opened again without a recorded decision.
- *A bug found after step 4:* the registered result is reported, the corrected one beside it, marked as not blind.

## What is not done
No change of level, cuts, shapes, grid or formula after step 4, and no other threshold presented as a result. No star is taken out of k. No background is subtracted. No limit for dims that raise or remove the RUWE, that repeat, or that are cut by the ends of the data. No use of the held-out sky.
