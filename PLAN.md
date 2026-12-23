# Last Light Out: research plan
Version 1.4, 2026-12-23. Scope of decisions D012 to D017; D014 to D017 were taken before any open extension file was searched. **[E]** marks estimates; all other numbers name their source and include the corrections of the review of T014-T016.

**Headline range:** true dims of **0.2-0.5 mag lasting 300-1,200 d**. 0.2 mag is the lowest tested depth at which both shapes are recovered in more than 60 % of cases at every tested duration in the range (L >= 5, fully inside the data). At 0.15 mag and 300 d the fast fall drops to 49 %, at 0.1 mag to 3 % (T016).

**Decision sample:** the open extension files, about 2.7 million population stars before the neighbour cut (cautious count 2.3), 2.3 million (2.0) after it (T018).

## 1. Question
*What share of ordinary main-sequence stars with a reliable parallax, 14.5 <= G < 19, becomes fainter by an amount and for a time in the headline range and recovers within the 5.5 years of Gaia DR4 epoch photometry, with measured completeness?*

- The answer is an **upper limit on the share of stars**. The same limit per star-year is given second. No share or rate of real events is computed (D017).
- Outside the question: dims touching the ends of the data, permanent steps, slow fades, dims of 100 d. At 200 d and 0.3 mag, 55 % (box) and 41 % (fast fall) are recovered over all starts (L >= 5, T016); this is tabulated, not claimed.
- The data show that a star became fainter, not why. **Dims caused by star spots are included in the limit at every depth.** It is a limit on long dims, not on dust.
- **The limit counts every selected population star**, whatever its measured depth and duration and whatever its label. Impurity makes such a limit weaker, not wrong, **provided that all rules and thresholds are frozen before the test files are read**. What can then still make it wrong is an unmeasured loss of real dims.

## 2. Population
Fixed from catalogue columns and the number of visits, never from the shape of a light curve.

| Condition | Value | Reason |
|---|---|---|
| Brightness | 14.5 <= median G < 19 | range of the confirmed noise model (T008) |
| Parallax over error | > 10 | error of M_G below 0.22 mag; keeps giants out |
| Main sequence | neither white dwarf nor evolved, cuts of T014 and T015 | the numbers below rest on these cuts |
| RUWE | < 1.4, value present | removes many close pairs |
| BP-RP | value present | without it the star cannot be placed on the main sequence |
| Neighbours | no source within 2.5 arcsec; none within 5 arcsec brighter than G + 1 [E] | 22 of 100 inspected runs were jumps of G between two levels in crowded fields (T013) |
| Visits | >= 32 usable; no visit is removed by a flag | of 129 runs in the headline range 48 remain with this cut (T015); the outlier flag of DR4 is not used, since a real dim can set it |

- **Missing RUWE or colour:** excluded from numerator and denominator alike. A missing RUWE is commoner among selected stars (14 %) than among others (6 %) (T015); including them would add 7 % more stars but raise the selected ones from 31 to 40 (L >= 3) (T016). A dim that removes the RUWE or raises it above 1.4 would be lost without a trace in the completeness. **The result therefore holds for stars with RUWE < 1.4 in the catalogue and does not cover dims that change the RUWE.** A second count with missing RUWE allowed is always made, and the weaker of the two limits is quoted. A missing colour concerns 3 of 1,172 stars with a good parallax, but 5 of 12 selected ones, all with fewer than 32 visits (T015, T016).
- **Sources absent from `gaia_source`** have no parallax and are outside the population. They are 15 % of the stars with runs but 0.6 % of ordinary sources in this brightness range (T015).
- **Neighbour cut:** it costs stars, not completeness. The radii were fixed before the count. It removes 14 % of the population stars (T018). A stricter cut, any source within 5 arcsec, would remove 29 %; it is kept as a flag.
- **Variable stars stay in.** The variability class was derived from light curves that contain the event; removing stars by class would remove dims without a measured loss. The robust scatter *outside* the run is given for every survivor.
- **Denominator:** stars of complete open cells that meet all conditions and were scored.

| Part | Role | Population stars before the neighbour cut (cautious count) |
|---|---|---|
| S1 development cells | design only, already used in T012, T013, T015, T016 | 0.35 M (0.30) |
| S1 validation cells | one rehearsal of the frozen chain | 0.18 M (0.15) |
| Extension, open files (5 of 8) | completeness, survivors, purity, expected number from order alone | 2.7 M (2.3) |
| Extension, test files (3 of 8, D011) | **the final number, read once** | 1.6 M (1.4) |
| Held-out 20 % of the sky | stays closed | - |

The open 10 % holds 5.2 million by the catalogue (T014) and 5.0 million by the visits (T016); the parts in the table, scaled from planning values, add up to 4.8. With visibility periods in both counts the second is **4.3 million**, the cautious number, in brackets throughout; the difference is not explained. After the neighbour cut 4.3 (3.7) million of 5.0 (4.3) remain (T018).

## 3. Statistic
For a pair (first, last visit), level b (median) and scatter factor s >= 1 come from the visits outside it, at least 8 and 25 % of all.

1. A visit is faint at level L if it lies below b by at least 0.07 mag and by L times s times its predicted error.
2. The depth d is the median of the visits inside that are faint at level 3. Visits too imprecise to show d at level 3 are ignored, apart from their share in b and s.
3. The pair is a run if both ends are faint, it holds at least four faint visits, and at most one other visit per four faint ones (at least one is allowed).
4. The two nearest informative visits on each side are normal at the **fixed** level 3, not at L; otherwise permanent steps pass.
5. The statistic of the star is the largest L at which a run exists. The star is described by the longest valid pair that contains this run.

- **Starting level L >= 5.** Selected population stars in the development cells fall from 31 at L >= 3 to 11 at L >= 4 and 5 at L >= 5, most of these eclipsing (T015): 88, 31 and 14 per million. The price at 0.3 mag and 300 d over all starts is 63 to 62 % (box) and 58 to 55 % (fast fall) (T016). A higher level does not remove chance selections (T022), so the level stays at 5.
- **No condition on groups of visits or on gaps.** A minimum of two groups (separated by more than 30 d) would remove none of the 708 runs of T015; a gap limit of 400 d removes none of the selected population stars and none of the planted dims (T019). Both are labels.
- **Single dims only: at most one faint visit (level 3) outside the run.** Without this rule 31, 11 and 5 population stars of the development cells are selected at L >= 3, 4 and 5; with it 13, 1 and 0 (T019). Those removed become faint repeatedly. For box and fast fall the rule costs less than 0.2 % of the recovered dims of 0.3 mag and 300 d and at most 0.4 % in any tested cell; other shapes are priced in step 6. It was fitted to the stars it is counted on, so **the development cells give no bound on the background after the rule**; before it, 5 of about 352,000 stars were selected (14 per million). The background is first measured in the open extension files. **The result concerns stars with a single dim of smooth shape**; repeated dims and dims with separated parts are outside the question, and the number of stars removed by the rule is published.

## 4. Vetoes
**There is none.** Colour and shared epochs were tested against conditions fixed in advance and failed (T021): colour cost 3-9 % of the recovered dims (3 % allowed), shared epochs removed none of the 13 stars at L >= 3. **None is added later.** Completeness is therefore that of T016 and T020.
- *Colour label:* c = depth in BP and RP over depth in G, over the whole run; "jump in G alone" by the rule of T025. In its first form the label failed its condition (T023); the second form met it on newly drawn stars: at most 0.75 % of recovered grey or dust-like dims get the label, at least 97.5 % of planted jumps do (T025). *Shared-epoch label:* quiet reference stars of the same cell deviate at the faint visits; it met its condition narrowly (T023). **Both may explain a star**, shared epochs only if the star would no longer be selected without the shared visits (D017). Dust and spots both have c near 1 [E], so colour cannot separate them. No further work on labels.
- *Scan angle:* a label for the survivors, derived from transit times or taken from epoch astrometry (contents to be confirmed).
- A star without BP or RP visits in the run stays in the count.

## 5. Labels of the survivors
Labels split the count; they do not change the limit. All that apply are given.
- *Explained:* active (scatter factor outside the run above 2, or a rotation period), but only if the scatter outside the run is at least one third of the depth, otherwise the label is shown and explains nothing (D016); eclipsing by class or period search; young; cataclysmic, Be or long-period variable; shared epochs, but only if the star would no longer be selected without the shared visits, otherwise shown without effect (D017); jump in G alone by colour; scan-angle effect.
- *Undecidable:* no colour in the run, or angle not covered. *Unexplained:* none of the explained labels. **Undecidable stars without an explained label count as unexplained at the end points.**

## 6. Completeness
- *Hosts:* random population stars, variable ones included; open extension files for the decision, test files for the final number, same frozen code.
- *Dims:* depth 0.08-0.6 mag, duration 80-1,500 d, log-uniform, plus fixed cells at 0.3 mag and 200, 300, 600 and 1,200 d. **Box and fast fall are given side by side everywhere**; dust-like and grey colours. *One check of another shape:* a Gaussian, whose recovery is reported beside the headline in two readings: 300-1,200 d as full width at half depth, and as total length, taken as twice that width. For the comparison of section 9 the grid is also given in depth as a share of the flux, 10-50 %, and from 80 d on.
- *Three conventions, always named:* all starts (from one duration before the data to their end; used for end point 2), centre inside the data, fully inside (headline). Each is measured, none is converted from another: a fast fall of 1,200 d over the end of the data is still found often enough to raise the value for all starts by 28 % over the geometric one.
- *Noise:* the dim multiplies the flux; residuals keep their size in units of the predicted error at the new brightness; outliers beyond five widths follow the more cautious rule of T016. A dim of 0.5 mag takes stars to G 19.5, but the hosts end near 18.8: the error curve is taken from all stars down to G 20, where the noise model is confirmed (T008). Level and scatter of the star are computed again with the dim in place, group quantities are not.
- *Recovered:* selected at any measured depth and duration, overlapping the planted dim, in a star without a run of its own, median G still in range.
- *Known* (T016, L >= 5, fully inside): 84 % (box) and 83 % (fast fall) averaged over 0.2-0.5 mag and 300-1,200 d.
- True dims define the range. A fast fall is measured inside it in only 34 % of cases (L >= 3), a box in 81 % (T016); for 0.3 mag and 300 d, at the edge of the range, it is 0.2 and 43 %. Count and completeness therefore both use all selected stars, whatever is measured.
- *Published events:* the seven in this range that are not young stars (T011) are run and reported; too few for a test.

## 7. False alarms and purity
- *Null:* the residuals of each star are put in random order in blocks of visits less than 30 d apart. **It sets no threshold and is no condition.** A higher level does not remove these selections: 0.7 per million series at L >= 5, 0.3 at L >= 7 (T022). They come almost only from the 0.14 % of stars with four or more faint visits. The number expected from order alone is computed on the searched files themselves, after the neighbour cut, for all stars and with missing RUWE allowed: at least 1,000 orders of every star with two or more faint visits, counted against all visits or against those outside the run, and a sample of the others as a check; interval by resampling stars. It is reported beside the survivors and **not subtracted from the limit**. Forecast before the neighbour cut: 0.7 per million (0.2-1.3), or 0.9 stars in the test files and 1.6 in the open files.
- *Single survivors:* no star is explained or supported by its own share of random orders. That share is small for every selected star, also for those selected by chance.
- *What order alone does not cover:* scan-angle effects, blends, spots and binaries can place faint visits next to each other. Only labels and inspection can tell these from dims.
- *Checks for artefacts:* survivors by calendar time, scan angle, density and file; the same rule for brightenings, not subtracted.
- *Blind inspection:* all survivors, as many flat controls and as many recovered injections, mixed; judged as smooth change, jump, flat or undecidable. It tests whether the star changed, not why. The 1 % left at most one unexplained population star (T015), so purity can only be measured on the open extension files.

## 8. The number
- *Headline:* the largest share R of stars at which k or fewer are selected with a probability of 5 % or more, where the number selected has the mean R N C. N is the number of population stars after the neighbour cut, all of them scored; it is a count and has no uncertainty. C is the completeness for dims fully inside the data, **measured on the same files as k** (test files for the final number). The probability is averaged over the bootstrap values of C; this never gives a lower limit than the mean of C alone (`src/lastlightout/s9.py`). k are all selected stars, also those whose dim was measured outside the range. The sentence says: **a single dim of box or fast-fall shape that begins and ends within the 5.5 years of data, in stars with parallax over error > 10 and RUWE < 1.4 in the catalogue, averaged over a log-uniform mix of depths and durations in the headline range**; the limit for the least favourable cell stands in the same sentence. Duration is the time from the first to the last moment below the normal level, depth the loss in G magnitude at the faintest moment. The limit does not hold for a symmetric dim whose width at half depth is 300-1,200 d: 37 % of these are recovered, against 83 % if that is the total length (950 development stars, D015). Of the two shapes, and of the two counts with and without missing RUWE, each with its own N, k and C, the weaker limit is quoted.
- *What the headline assumes, and two further limits (D017):* dims are as frequent among stars in which they are harder to find (faint, more variable, few visits) as among the others. Beside it stands the limit for all dims in the brightness class whose 95 % interval of the recovery has the lowest lower end, computed with that end. In the development cells fast falls are recovered in 83 % of cases over all stars and in 69 % at G 18-19 (T016). The headline is also given with the dims that lower parallax over error to 10 or less counted as lost.
- *Second:* the same limit per star-year. It is not the headline divided by 5.5 years: it takes the completeness over all starts, and as time the 2,005 days of data plus the duration of the dim. The open files get a limit of their own, marked as **not blind**. No limit is computed from open and test files together (D015).
- *Table of the survivors* of open and test files with labels and, where they exist, light curves of other surveys.
- *Not in the 95 %:* systematic errors of planting and of judging.

Forecast for the test files, 1.37 million stars after the neighbour cut (cautious count 1.18), L >= 5, weaker shape [E]:

| Survivors | 0, best case | 1 | 2 | 4 | 5 |
|---|---|---|---|---|---|
| Limit per million stars, average | 3 (3) | 4 (5) | 6 (6) | 8 (9) | 9 (11) |
| The same, least favourable cell (fast fall, 0.2 mag, 300 d, 64 %) | 3 (4) | 5 (6) | 7 (8) | 10 (12) | 12 (14) |

## 9. Comparison with published work
The reference is the search of ZTF light curves for dimming main-sequence stars (Tzanidakis et al. 2025, ApJ 991, 118, [arXiv:2508.03964](https://arxiv.org/abs/2508.03964)).

| | ZTF search | Here |
|---|---|---|
| Stars | 63 million FGK dwarfs, declination above -30 degrees (their Sect. 2) | main-sequence stars, 14.5 <= G < 19, whole sky, 10 % sample |
| Result | 81 candidates, 3-2,000 d, mostly 10-50 % deep (their Sect. 4.1, Fig. 6); no rate or limit is given | limit on the share of stars, with completeness |
| Completeness | measured for the automatic score; not for the later cuts and the visual selection (their Sect. 3.5, 3.6) | measured for the whole selection |
| Range covered (their Fig. 5, read by eye [E]) | efficiency near 1 above 40 % depth and 50 d; 0.5-0.7 at 24-30 %; 0.1-0.2 at 17 % and 100-300 d; the figure ends near 400 d | 17-37 % (0.2-0.5 mag), 300-1,200 d |

- **What is new is the range:** shallow and long dims, where that search is insensitive or shows no efficiency.
- *Same axes:* our recovery is shown against depth in flux and duration, beside the ranges of their figure.
- *Same objects:* the recovery of dims with the depth and duration of their candidates in our range is given, and the number of such dims expected in our sample if they were found completely (a lower bound) [E]. Nine of the 81 candidates are 0.2-0.5 mag deep and last 300-1,200 d (read from the vector graphic of their Fig. 6; the published list has neither depth nor duration): **0.14 per million (0.07-0.27)** before any correction. Two of the nine carry a bar of depth, which marks stars with several dips; without them it is seven, 0.11 per million (0.04-0.23). The figure has such bars on 26 stars, the published list has 20 with several dips; this difference is unexplained. Eight candidates lie in our open and test files, five of them in the population by their catalogue values (`experiments/S9/ztf.json`). If the true share is near these values, the limit lies above it: it then excludes a much larger hidden population and does not measure the actual one.
- An unreviewed [draft](https://github.com/wintermute422/gaia-dr4-fgk-dimming-search) gives a limit of 0.019 % for 21,187 quiet nearby stars at 100-300 d. It is cited; no factor between the two numbers is claimed, since populations and selection differ. The plan before D014 required a factor of ten.

## 10. Steps
Each step that reads data has its ledger entry before it runs. Steps 5 to 9 follow each other as fast as the computing and the reviews allow; the latest dates are those of section 11.

| Step | Input | Output | What ends it | Reviewed before |
|---|---|---|---|---|
| 1-4: done | S1 development cells, catalogue | star counts (T017, T018), no veto (T021), labels (T023, T025), null (T022), lock of the test files | - | - |
| 5. Visit series, catalogue values, noise widths | open extension files | series and population table; noise widths by brightness, density and latitude | nothing: the statistic fits the scatter of each star | passed |
| 6. Completeness and number expected from order alone, settings committed | step 5 | completeness, both shapes, three conventions; expected number | one of the two shapes below 50 % | rules, grid, seeds |
| 7. Survivors opened, labels, blind inspection | steps 5, 6 | survivors, unexplained stars, purity | section 11 | labels, inspection protocol |
| **End point 2** | steps 6, 7 | decision | section 11 | - |
| 8. Pre-registration and rehearsal | S1 validation cells | committed lock: code, thresholds, formula, wording of the result for zero, few and many survivors | chain does not run unchanged: repaired, reviewed again | pre-registration |
| 9. Test files, opened once | test files | **the number** | - | step 8 passed |
| 10. Draft with code and tables | all | complete draft | no complete draft | every number against its file |

The order within steps 6 and 7 is fixed, and nothing is changed after the survivors have been seen. The level, the gap and the single-dim rule were chosen on the development cells; this biases the forecasts, not the final limit.

## 11. End points
- **31 December:** fewer than 3 million population stars, or the number published by others. With 4.3 (3.7) million stars the first is not met.
- **End point 2 (latest 20 January), on the decision sample:**
  - recovery below 50 % at 0.3 mag and 300 d **for either of the two shapes, over all starts**, where recovered means *selected at any depth and duration*; the measured value decides, not its interval;
  - more than 5 unexplained stars per million as a plain count, at any measured depth and duration: **12 or more in 2.3 million** (11 in 2.0). The number is the smallest whole one above 5 per million times the stars with RUWE after the neighbour cut, computed and committed before the survivors are opened (`s9_limit.py ending`); undecidable stars without an explained label count. At a true rate of 5.7 per million this ends the project with a chance of 66 %, at 2.8 with 3 %;
  - from five judged stars on, more than half judged artefacts (jump or flat); undecidable ones are not counted as judged. Judged are all selected stars that can be judged, those with an explaining label included; the condition can therefore decide at any number from five on, whatever the number of unexplained stars.
- **Which of these can happen:** recovery only if the completeness on the open files is clearly lower than in T016 (62 and 55 % at 0.3 mag and 300 d over all starts); purity at any number of judged stars from five on; the count of unexplained stars is the main test. Chance order alone practically never produces 12 stars [E].
- **Differences from D012:** recorded in D013 and D014. The 3 million include development and open files; the final number rests on 1.37 million (1.18) stars of the test files.
- **31 January:** no complete draft. **At any time:** a calibrated rate for more than a million stars published by others.
- After step 9 nothing is tuned. An error found later is corrected, both numbers are given, and the result is no longer called independent.

## 12. Dropped, and why
- *Limits for quiet stars and for FGK stars, the comparison by a factor of ten, further shapes, more work on labels:* D014.
- *Search of the whole archive, other kinds of variability, brightenings as a target:* D012. *Dims of 100 d:* four visits rarely fall inside.
- *A filter on the run against all visits:* keeps 4 % of dims of 0.3 mag and 1,200 d (simulated). *A count in the measured range:* depends on the shape. *24 groups with separate limits:* one level for all stars; the results are shown by brightness and density. *Scan-angle veto:* need not shown; added after the search it would be tuning. *Held-out sky:* the number of stars is not what limits the result.
