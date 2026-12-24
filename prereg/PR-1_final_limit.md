# PR-1: the limit from the test files

Fixed at two times, by commits that fill the places [ ] with values and hashes only; the places in the sentence at the end of part B are filled by the program after the opening. **Part A and the minimums before the list of selected stars of the open files is opened; part B, with everything else, before that of the test files**, by the lock `experiments/S9/lock.json`. 

## Question
How large can the share of main-sequence stars be that had a single dim of 0.2-0.5 mag lasting 300-1,200 d within the 5.5 years of Gaia DR4 photometry, given the number found in stars not searched before? Any number, zero included, gives a result, provided the minimums below are met.

- *Shapes:* box (at once to full depth, stays, returns at once) and fast fall (to full depth in the first tenth of the duration, back in the rest, both evenly in magnitude).
- *Depth:* loss in G magnitude at the faintest moment. *Duration:* from the first to the last moment below the normal level.
- *Stars:* complete open cells of the sky, median G 14.5-19, 32 visits or more; in the catalogue parallax over error above 10, RUWE below 1.4, a colour, M_G and BP-RP on the main sequence; neighbour cut. A second count allows a missing RUWE.
- *Selected:* run statistic L >= 5, at most one faint visit outside the run. No veto; no star is removed by label or inspection.

## Part A: conditions at end point 2 (open files)
The test files are opened only if none of these holds. Stars with RUWE after the neighbour cut; values as measured, without their intervals.

| Condition | Ends the project if | Value |
|---|---|---|
| recovery at 0.3 mag and 300 d over all starts, box; fast fall | below 50 % for either | 62.3 %; 54.8 % (`experiments/S6/completeness_open.json`): does not hold |
| unexplained stars; a star that cannot be decided and has no explaining label counts | floor(5 N / 1,000,000) + 1 or more, N = 2,525,211 stars: 13 (`experiments/S9/ending.json`) | at most 6, the number of selected stars (`experiments/S7/selected_open.json`), whatever their labels: does not hold |
| judged stars; share judged artefacts | five or more judged, more than half artefacts | 6 judged, none an artefact (`experiments/S7/inspection_open.json`): does not hold |

The last two values were filled with part B.

## Minimums
Fixed with part A. The test is run as planned only if all of these hold for the test files. Their values come from steps 1 and 2 of the chain, committed before the list is opened. They do not give the number of selected stars. (The number expected from random order is weakly related to it, since the selected stars are shuffled as well; no minimum uses its size.) The comparison is made by hand and not by the program: values and outcome are committed to the ledger before the opening, so that the order can be checked in the history. If a minimum is not met, the list stays closed and no limit from the test files is given; the ledger says why, and N, C, the expected numbers and the results of the open files are reported. No minimum is lowered afterwards.

| Quantity, test files | Minimum | Reason | Open files, for comparison |
|---|---|---|---|
| N, stars with a RUWE after the neighbour cut | 1,000,000 | below it the limit at C = 84 % is 3.6 per million or more even if no star is selected | 2,525,211 in 1,818 files, in proportion 1.55 million in 1,116 |
| C, dims fully inside, box; fast fall | 60 % each | lower end of the simulated range | 84.5 %; 83.7 % |
| standard error of C, from the bootstrap values | at most 0.03 | upper end of the simulated range | 0.002; 0.003 |
| recovery at 0.3 mag and 300 d over all starts, box; fast fall | 50 % each | the condition of part A, for the files that give the number | 62.3 %; 54.8 % |
| hosts in every brightness class, both counts | 20 | otherwise the limit by brightness lacks a class | 596 |
| median `width` of the noise over that of S1 (`experiments/S5/noise_s1.json`), classes of 0.5 mag | 0.8-1.25 in every class | thresholds and noise model come from S1 | 0.98-1.00 |
| number expected from random order | present for both counts | otherwise the number of selected stars cannot be compared with it | present |

Should N of either count exceed 2.5 million, or C exceed 0.9, the result says beside the main sentence that its coverage was not simulated.

*What the test can decide.* With N = 1.55 million and C = 84 % the limit is 2.3 per million if no star is selected, 7.0 with four and 15 with twelve. If the test files are like the open ones, random order alone selects about 1.5 stars, and about nine are needed before their number counts as above random order, because the upper end of the interval decides. The test can exclude shares of a few per million, and none below about 2 per million. The number found in ZTF, 0.14 per million without correction for what that search missed and therefore a lower bound (`experiments/S9/ztf.json`), is lower; the test cannot check it.

## Part B: test files
**Data.** The 1,116 test files (`docs/TEST_FILES.md`), closed by `testlock`, opened once. The held-out 20 % of the sky is dropped from every file and stays closed.

**Earlier contact.** Before the split of 2026-12-22 or without regard to it:
- photometry of 50 random stars was transferred, two of them in test files, and not decoded; T001: times and flags of 80 stars, no flux; T002: 13 test files decoded, only row counts and timings kept; T000, T014: numbers of observations and catalogue values;
- T011: from Gaia's tables, range, scatter and skewness of 10 published events, variability class or flag and flux percentiles of 11, flux scatter of 4,465 random stars;
- after the split: catalogue values of the 81 dimming stars of ZTF, two of them in test files and in the population (`experiments/S9/ztf.json`).

No light curve of a star in a test file was looked at. No threshold was set on these files; thresholds come from S1. The test is blind to the result of the search, not to the choice of the question (T011 influenced it), and a few published events are known to lie in these files. If one is selected it counts like any star, which can only raise the limit; the table marks it.

**Settings** (inputs of the lock; first 16 digits of the sha256, in full in the lock)

| File | sha256 |
|---|---|
| `experiments/S5/config.json`, `neighbours.json`, `expected.json`, `noise_s1.json` | `3583d116f23f4132` `234723515e54aea4` `2a5ee8d42c84a4ce` `86cabb5e352189d3` |
| `experiments/S6/settings.json`; completeness settings, results, table by brightness and bootstrap values of the open files | `e0391ea471b09761` `6f5ee5ac638b90fe` `cf7547753d3f2854` `cfa140b536c7008b` `4e783e87b0571f3f` |
| `experiments/S7/labels.json`, `inspection.json`, `selected_open.json`; `inspection_open.json` as the evidence of end point 2, not read by the limit | `3c4a89717626fb6a` `0a1048d378734e2b` `5508a7812f421f85` `25c49361e0ec24e3` |
| `experiments/S9/config.json`, `ending.json`; `left_out.json` (only if a file cannot be read) | `bcef7f56c7838869` `ab6d3717b789663e`, none |
| `experiments/T013/config.json`, `experiments/T015/config.json`; `experiments/S2P2/confirmation.json`; `experiments/S3/config.json`; `cn_table.json`, `medvar_table.json` of `experiments/S2/` | `d19932cef11747a0` `e4ba8841693a8fbd` `3fe3fd52cb6b2aeb` `a012ec23e994955d` `9c02615b73f3c07a` `4a512fb3db2997e2` |

**Chain.** The commands of `docs/STEP5.md` with `--files test --lock experiments/S9/lock.json`, results in `experiments/S9/`:
1. series, population table, noise widths, neighbour cut: N; `run_search.py search` (prints a hash only) and `expected`;
2. `s6_completeness.py run --role test`: C. The first complete run counts; it is not repeated with another seed or number of hosts. All results so far are committed;
3. `run_search.py reveal`, once; `s9_limit.py selected`: k;
4. `s9_limit.py limit --group test`: the result; then labels, table and inspection of the selected stars, the inspection blind by two judges as for the open files. Labels and inspection take a lock of their own, `experiments/S9/labels_lock.json`, made after the result is committed: the settings above plus what only they read (`experiments/T025/config.json`, `experiments/T011/events.csv`, `experiments/S9/ztf_stars.csv`, `experiments/T021/config.json`, `docs/INSPECTION.md`, the frozen settings of S1). No limit and no sentence of the result reads them, so an error in their programs may be corrected then; it is reported.

The lock is made only after steps 1 and 3 have run unchanged on the validation cells of S1 and step 4 on the open files, except for two parts that S1 cannot rehearse: the visit series, which exist for S1 and were computed for the open files by the same program at c6b4ef4, since when only the handling of the lock was added, and `s9_limit.py selected`, which ran on the open files. With a lock both have run in the tests of the program only. This was done on 2026-12-24, steps 1 and 3 with the results in 3f4020f and the outcome in 0d20acd (T027), step 4 in 6664ec8 (`experiments/S9/result_open.json`).

**Formula.** C_b (b = 1 to 2,000) are the bootstrap values (files, then their stars) of the completeness of the test files for dims fully inside the data, averaged over depths and durations log-uniform in the range. The limit is the R that solves

mean over b of P(Poisson(R N C_b) <= k) = 0.05.

- N is a count without uncertainty. k holds all selected stars; nothing is subtracted for chance; hosts with a run of their own count as not recovered. This can only raise the limit.
- P is convex in the mean above k, where the limit lies, so it is never below the limit at the mean of C. That alone does not prove a coverage of 95 %. In simulated cases, 1.0-2.5 million stars, true shares of 0.3-40 per million and C of 0.6-0.9 measured to 0-0.03, it covers the true share in at least 95.0 % (`experiments/S9/coverage.json`). Coverage is claimed for these cases only. They assume that the measured C has a normal error with mean zero and known relative size. An error common to all hosts, for example in the noise model, is not in them.
- *Not in the 95 %:* systematic errors of planting (shape, noise at lower brightness) and the assumptions below.
- Four limits are computed: both shapes, with and without stars that lack a RUWE, each with its own N, k and C. The highest is the headline. The same for the least favourable cell of the grid.
- *Brightness:* the limit once more for all dims in the brightness class whose recovery has the lowest lower end of its 95 % interval (G 14.5-16, 16-17, 17-18, 18-19; a class with fewer than 20 hosts has no value and is named). N and k stay those of all stars; for C stands that lower end, because bootstrap values are kept for all hosts together only. The highest of both shapes and both counts is given.
- *Parallax:* the headline limit once more with the dims that lower parallax over error to 10 or less counted as lost: each of the four limits times C over C without these dims (`recovered_without_parallax_below_limit`), the highest of them.
- *Per star-year:* N C T, C over all starts, T = 2,005 d plus the duration (mean of the mix 649 d).

**Assumptions**
- Dims are as frequent among stars in which they are harder to find (faint, more variable, few visits) as among the others. C is an average over all stars searched. In the development cells fast falls are recovered in 83 % of cases over all stars and in 69 % at G 18-19 (T016). If all dims sit in the faintest class, the headline is too low; the limit by brightness shows by how much. No such limit is given for the more variable stars and those with few visits; of fast falls of 0.2 mag and 300 d, the weakest cell, 39 % are recovered at 32-47 visits and 85 % at 48 or more (T016).
- Stars that had a dim and still pass the cuts resemble the stars in which dims are planted. Parallax, RUWE, colour, neighbours and the visits kept in the archive are those of the star as it was observed; the planted dim does not change them.

**Reported in any case, once the list is opened:** N, k and the number expected from random order for both counts; completeness of both shapes; that of a symmetric dim (Gaussian in flux) of 300-1,200 d, once as width at half depth and once as total length (twice that width); all limits, those by brightness and with the losses in parallax included; the selected stars with labels. The sentences are written by `s9.sentences`. The main one:

> With 95 % confidence fewer than [ ] in a million stars with these values in the catalogue had a single dim of 0.2-0.5 mag lasting 300-1,200 d that began and ended within the 5.5 years of data (July 2014 to January 2020), if depths and durations are spread evenly in their logarithms, and fewer than [ ] in a million if all dims had the least favourable depth and duration tested. This holds if such dims are as frequent among the stars in which they are harder to find, the faint, the more variable and those with few visits, as among the others. If all of them were in stars of G [ ], the brightness class with the lowest assured recovery ([ ] %, at least [ ] %), the limit is [ ] in a million of all stars. If the dims that lower parallax over error to 10 or less count as not found, it is [ ] in a million. The limits hold for dims of two shapes: [as above].

A count is *above random order* if its k or more have a probability below 5 % at the upper end of the interval of its own expected number.
- *None in both counts:* "No such star was found; this excludes a larger share, not the existence of such stars."
- *Neither count above:* "The number is no larger than random order allows. None of the selected stars is claimed as a dim; all are listed."
- *One or both above:* the count is named; "The limit is then set by the selected stars and holds whatever they are." No star is called a discovery on the strength of this test.
- *Expected number missing for a count with selected stars, the other not above:* this is said, and no statement on random order is made for it.

**If something fails**
- *Crash before the list is opened:* the same command again, same code and lock.
- *Unreadable file:* listed with its reason in `left_out.json`; new lock before the list is opened, steps 1 and 2 again. It is left out of N, k and C, and the result names it.
- *Bug found before the list is opened:* corrected, reviewed, recorded; new lock, affected steps again.
- *Stop after the opening was recorded:* reported; not opened again without a recorded decision.
- *Bug found later:* the registered result is reported, the corrected one beside it, marked as not blind.

## What is not done
- No change of level, cuts, shapes, grid or formula after the opening, and no other threshold presented as a result. No limit from open and test files together: it would be too low, because the test files are opened only if the open files hold few stars (D015).
- No rate or share of real dims (D017). Stars that cannot be judged drop out of the purity: six smooth changes and six undecidable stars give a purity of 1. Judged smooth changes include repeated dims and dims outside the range, and the test files are opened only if the purity of the open files is not low. The purity decides at end point 2 and nothing else.
- Not covered by the limit: symmetric or other shapes; repeated dims; dims cut by the ends of the data; dims whose visits are missing in the archive; and dims that take their star out of the population, by raising or removing the RUWE, by lowering parallax over error to 10 or less (estimated for 3-5 % of recovered dims, `parallax_below_limit`), by shifting colour or absolute magnitude over the cuts, or by making the catalogue brightness so low that a neighbour counts as disturbing.
- No use of the held-out sky.
