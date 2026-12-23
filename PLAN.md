# Last Light Out: research plan
Version 1.0, 2026-12-23. Replaces version 0.2.1; scope of decisions D012 and D013. **[E]** marks estimates; all other numbers name their source and include the corrections of the review of T014-T016.

**Headline range:** true dims of **0.2-0.5 mag lasting 300-1,200 d**. 0.2 mag is the lowest tested depth at which both shapes are recovered in more than 60 % of cases at every tested duration in the range (L >= 5, fully inside the data). At 0.15 mag and 300 d the fast fall drops to 49 %, at 0.1 mag to 3 % (T016).

**Decision sample:** the open extension files, about 2.7 million population stars before the neighbour cut (cautious count 2.3), 2.3 million (2.0) after it (T018).

## 1. Question
*What share of ordinary main-sequence stars with a reliable parallax, 14.5 <= G < 19, becomes fainter by an amount and for a time in the headline range and recovers within the 5.5 years of Gaia DR4 epoch photometry, with measured completeness?*

- The answer is an **upper limit on the share of stars**. A rate per star-year is given second. A share or rate of real events is quoted only if enough survivors can be judged.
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
- **Neighbour cut:** it costs stars, not completeness. The radii were fixed before the count. It removes 14 % of the population stars (T018). For the comparison subset (section 9) any source within 5 arcsec counts; this removes 29 %.
- **Variable stars stay in.** The variability class was derived from light curves that contain the event; removing stars by class would remove dims without a measured loss. A second result is given for **quiet stars**: robust scatter *outside* the run of at most 2 %.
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
- *Colour label:* c = depth in BP and RP over depth in G, over the whole run; "jump in G alone" if the 95 % upper bound of c is below 0.5. *Shared-epoch label:* quiet reference stars of the same cell deviate at the faint visits (T013). Both had a fault (outliers in BP and RP; a median shifted by the dim) and are repaired and tested on new stars (T023). **A label that fails that test explains no star.** Dust and spots both have c near 1 [E], so colour cannot separate them.
- *Scan angle:* a label for the survivors, derived from transit times or taken from epoch astrometry (contents to be confirmed).
- A star without BP or RP visits in the run stays in the count.

## 5. Labels of the survivors
Labels split the count; they do not change the limit. All that apply are given.
- *Explained:* active (scatter factor outside the run above 2, or a rotation period); eclipsing by class or period search; young; cataclysmic, Be or long-period variable; shared epochs; jump in G alone by colour; scan-angle effect.
- *Undecidable:* no colour in the run, or angle not covered. *Unexplained:* none of the explained labels. **Undecidable stars without an explained label count as unexplained at the end points.**

## 6. Completeness
- *Hosts:* random population stars, variable ones included; open extension files for the decision, test files for the final number, same frozen code.
- *Dims:* depth 0.08-0.6 mag, duration 80-1,500 d, log-uniform, plus fixed cells at 0.3 mag and 200, 300, 600 and 1,200 d. **Box and fast fall are given side by side everywhere**; dust-like and grey colours. For the comparison: a Gaussian of 300 d full width at half maximum, 0.2-0.5 mag at the peak. *Other shapes:* a Gaussian, a dim with two minima and one with 30 % internal scatter are planted in step 6; their loss is reported beside the headline.
- *Three conventions, always named:* all starts (from one duration before the data to their end; used for the end point of 20 January), centre inside the data (comparison), fully inside (headline). Each is measured, none is converted from another: a fast fall of 1,200 d over the end of the data is still found often enough to raise the value for all starts by 28 % over the geometric one.
- *Noise:* the dim multiplies the flux; residuals keep their size in units of the predicted error at the new brightness; outliers beyond five widths follow the more cautious rule of T016. A dim of 0.5 mag takes stars to G 19.5, but the hosts end near 18.8: the error curve is taken from all stars down to G 20, where the noise model is confirmed (T008). Level and scatter of the star are computed again with the dim in place, group quantities are not.
- *Recovered:* selected at any measured depth and duration, overlapping the planted dim, in a star without a run of its own, median G still in range.
- *Known* (T016, L >= 5, fully inside): 84 % (box) and 83 % (fast fall) averaged over 0.2-0.5 mag and 300-1,200 d.
- True dims define the range. A fast fall is measured inside it in only 34 % of cases (L >= 3), a box in 81 % (T016); for 0.3 mag and 300 d, at the edge of the range, it is 0.2 and 43 %. Count and completeness therefore both use all selected stars, whatever is measured.
- *Published events:* the seven in this range that are not young stars (T011) are run and reported; too few for a test.

## 7. False alarms and purity
- *Null:* the residuals of each star are put in random order in blocks of visits less than 30 d apart. **It sets no threshold and is no condition.** A higher level does not remove these selections: 0.7 per million series at L >= 5, 0.3 at L >= 7 (T022). They come almost only from the 0.14 % of stars with four or more faint visits. The number expected from order alone is computed on the searched files themselves, after the neighbour cut, for all stars, for comparable stars (section 9) and with missing RUWE allowed: at least 1,000 orders of every star with two or more faint visits, counted against all visits or against those outside the run, and a sample of the others as a check; interval by resampling stars. It is reported beside the survivors and **not subtracted from the limit**. Forecast before the neighbour cut: 0.7 per million (0.2-1.3), or 0.9 stars in the test files and 1.6 in the open files; among comparable stars 0.3-0.5 and 0.4-0.8 [E].
- *Single survivors:* no star is explained or supported by its own share of random orders. That share is small for every selected star, also for those selected by chance.
- *What order alone does not cover:* scan-angle effects, blends, spots and binaries can place faint visits next to each other. Only labels and inspection can tell these from dims.
- *Checks for artefacts:* survivors by calendar time, scan angle, density and file; the same rule for brightenings, not subtracted.
- *Blind inspection:* all survivors, as many flat controls and as many recovered injections, mixed; judged as smooth change, jump, flat or undecidable. It tests whether the star changed, not why. The 1 % left at most one unexplained population star (T015), so purity can only be measured on the open extension files.

## 8. The number
- *Headline:* 95 % Poisson upper bound for k survivors, divided by stars times completeness for dims fully inside the data, averaged over the uncertainty of both (bootstrap over files and hosts). Its sentence says: **a single dim of smooth shape, in stars with RUWE < 1.4 in the catalogue, averaged over a log-uniform mix of depths and durations in the headline range**; the limit for the least favourable cell stands in the same sentence. Of the two shapes, and of the two counts with and without missing RUWE, the weaker limit is quoted.
- *Second:* events per star-year; the same limits for quiet stars and for FGK stars. If nothing is changed after the open files are read, also a limit from open and test files together, 3.7 million stars (cautious 3.2), marked as **not blind**: 1.0 (1.1) per million with no star left, 1.6 (1.8) with one [E].
- *Rate:* only if the lower 95 % bound of the purity exceeds one half.

Forecast for the test files, 1.37 million stars after the neighbour cut (cautious count 1.18), L >= 5, weaker shape [E]:

| Survivors | 0, best case | 1 | 2 | 4 | 5 |
|---|---|---|---|---|---|
| Limit per million stars, average | 3 (3) | 4 (5) | 6 (6) | 8 (9) | 9 (11) |
| The same, least favourable cell (fast fall, 0.2 mag, 300 d, 64 %) | 3 (4) | 5 (6) | 7 (8) | 10 (12) | 12 (14) |

## 9. Comparison with the published limit
The closest published number is a draft that is not peer reviewed ([repository](https://github.com/wintermute422/gaia-dr4-fgk-dimming-search), commit 9001ec8, read on 23 December 2026). It is read again before each use.

| | Published | Here |
|---|---|---|
| Stars | 21,187 **quiet** FGK stars, within 100 pc, G < 14; scatter <= 2 %; variables, binaries, neighbours < 5 arcsec removed | main-sequence stars, 14.5 <= G < 19, variable ones included |
| Depth | peak 10-40 % in flux (0.11-0.55 mag) | headline range |
| Duration | full width at half maximum of a Gaussian, **100-300 d** | headline range |
| Position | centre anywhere inside the star's time span | fully inside; measured separately for the comparison |
| Limit (95 %, zero events) | 0.019 % (earlier 0.018 %); 0.015-0.016 % at 300 d; 0.018-0.037 % at 500 d; 0.047-0.093 % at 700 d; at least ten times weaker at 1,000 d | section 8 |

- **The numbers can be compared at about 300 d and at peak depths of 0.2-0.5 mag only**, for FGK stars (BP-RP 0.5-1.5, corrected for extinction), quiet by the scatter outside the run, without a neighbour within 5 arcsec, both with the **centre inside the data**, counting all survivors of that subset. **One shape is used, the published Gaussian**; the weakest limit over peaks of 0.2-0.5 mag is quoted and decides. Reference: 0.015 %, the best published cell at 300 d.
- Their removal by variability class is not copied (section 2), which makes our number the more cautious one. Brightness and distance do not overlap: this is another population, not a repetition with more stars. The published search counts any deep event, ours single dims only; beyond 300 d it loses sensitivity, and there the new content is the duration range, not a factor.
- *Completeness (T020):* the Gaussian of 300 d, centre inside, is recovered in 73.7 % of the quiet sun-like stars at 0.2 mag, in 71.3 % at 0.3 mag and in 68.5 % at 0.5 mag, confirmed with independent code. **Ten times sharper means at most 15 per million.** The test files hold 0.66-0.75 million comparable stars (T017, T018).
- *Limits with 0 / 1 / 2 / 3 comparable stars left in the test files [E]:* **6-7 / 9-10 / 12-14 / 15-17 per million at 0.5 mag, the weakest, which decides**; 5-6 / 9-10 / 11-13 / 14-16 at 0.2 mag.
- The standard is met with at most two stars left; on the cautious star count (0.57-0.65 million) two stars give 14-16, so it is then met with one for certain and with two only on the upper half of that range. How many will be left is not known: the development cells give no bound after the rule on faint visits.

## 10. Steps
Each step that reads data has its ledger entry before it runs. Times for one ordinary computer [E]. Dates are targets; the latest dates of D012 (20 January, 28 February) stay in force.

| Step, by | Input | Output | What ends it | Reviewed before | Compute |
|---|---|---|---|---|---|
| 1, 2. Comparison subset and neighbour cut: done (T017, T018) | 950 population stars of T016, catalogue around them | 4.3 M stars left; 0.66-0.75 M comparable stars in the test files | fewer than 3 M, or fewer than 0.35 M comparable stars: not met | - | - |
| **End point 1, 31 Dec** | steps 1, 2; section 9; new publications | one-page forecast | section 11 | - | - |
| 3. Vetoes and Gaussian: done (T020, T021) | the 950 hosts of T016 | no veto; Gaussian 74-68 % at 300 d | - | reviewed | - |
| 3b. Labels repaired and null tried out, 23 Dec (T022, T023) | S1 development cells, new hosts | which labels may explain a star; rate of selections from random order | nothing | colour code, null code | 3 h |
| 4. Lock of the test files: done | list of file roles (D011) | loader that refuses every test file | - | lock code, two rounds | - |
| 5. Visit series, catalogue values and noise widths of the open extension files, 1 Jan | open extension files | series and population table; report of noise widths by brightness, density and latitude | nothing: the statistic fits the scatter of each star | step 4 passed | 12 h |
| 6. Settings committed, then completeness and number expected from order alone, 3 Jan | step 5 | completeness, both shapes, three conventions; loss for other shapes; expected number | one of the two shapes below 50 % | rules, grid, seeds | 6 h |
| 7. Survivors opened, labels, blind inspection, 4 Jan | steps 5, 6 | survivors, unexplained stars, comparable stars left, purity | section 11 | labels, inspection protocol | 2 h |
| **End point 2, 5 Jan (latest 20 Jan)** | steps 6, 7 | decision | section 11 | - | - |
| 8. Pre-registration and rehearsal, 12 Jan | S1 validation cells | committed lock: code, thresholds, formula, wording of the result for zero, few and many survivors | chain does not run unchanged: repaired, reviewed again | pre-registration, two rounds | 1 h |
| 9. Test files, opened once, 15 Jan | test files | **the number** | - | step 8 passed | 12 h |
| 10. Draft with code and tables, 31 Jan (latest 28 Feb) | all | complete draft | no complete draft | every number against its file | - |

The order within steps 6 and 7 is fixed, and nothing is changed after the survivors have been seen. The level, the gap and the single-dim rule were chosen on the development cells; this biases the forecasts, not the final limit.

## 11. End points
- **31 December:** fewer than 3 million population stars, or the number published by others. With 4.3 (3.7) million stars the first is not met. The project then passes provisionally; the limits for 0 to 3 stars left are those of section 9.
- **End point 2 (latest 20 January), on the decision sample:**
  - recovery below 50 % at 0.3 mag and 300 d **for either of the two shapes, over all starts**, where recovered means *selected at any depth and duration*;
  - more than 5 unexplained stars per million as a plain count, at any measured depth and duration: **12 or more in 2.3 million** (11 in 2.0; fixed from the star count before the survivors are opened). At a true rate of 5.7 per million this ends the project with a chance of 66 %, at 2.8 with 3 %;
  - from five judged stars on, more than half judged artefacts (jump or flat); undecidable ones are not counted as judged. The condition can decide at 5 to 11 judged stars only; from 12 unexplained stars on the count ends the project anyway.
  - an expected limit above 15 per million in the comparison of section 9: comparable stars left in the open files, scaled to the test files by the number of comparable stars, rounded to the nearest whole number, with the measured completeness of the Gaussian. As the numbers stand (test files 0.61 times the open ones), up to three stars left in the open files pass, four pass only if the test files hold about 0.62 million comparable stars or more, five do not [E].
- **Which of these can happen:** recovery only if the completeness on the open files is clearly lower than in T016 (62 and 55 % at 0.3 mag and 300 d over all starts); purity only between 5 and 11 judged stars; the two counts on the open files are the real tests. Chance order alone hardly triggers them: more than three comparable stars in the open files with a probability of about 1 % (7 % at the upper end of the rate), 12 stars of all kinds practically never [E].
- **Differences from D012:** recorded in D013. The comparison is like for like and stricter than all stars against 0.018 %. The 3 million include development and open files; the final number rests on 1.37 million (1.18) stars of the test files.
- **28 February:** no complete draft. **At any time:** a calibrated rate for more than a million stars published by others.
- After step 9 nothing is tuned. An error found later is corrected, both numbers are given, and the result is no longer called independent.

## 12. Dropped, and why
- *Search of the whole archive, other kinds of variability, brightenings as a target:* D012. *Dims of 100 d:* four visits rarely fall inside.
- *A filter on the run against all visits:* keeps 4 % of dims of 0.3 mag and 1,200 d (simulated). *A count in the measured range:* depends on the shape. *24 groups with separate limits:* one level for all stars; the results are shown by brightness and density. *Scan-angle veto:* need not shown; added after the search it would be tuning. *Held-out sky:* the number of stars is not what limits the result.
