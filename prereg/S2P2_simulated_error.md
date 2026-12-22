# S2P2: a visit error model that predicts visits of every length

Status: fixed by the commit that adds this file. Successor of S2P1 (`prereg/S2P1_visit_error.md`), which selected no model (ledger T006, T007). The rules below were written with knowledge of the S2P1 measurement files; they are therefore a proposal that only the confirmation files can test. Those files have not been read.

## What S2P1 showed
- G, G >= 14.5: the unweighted mean with one scale s and a shared part r describes the widths of all classes. Visits of three or more transits are brighter than shorter ones by a few mmag at most epochs. The offset is small against the dimmings searched for, and it is limited here in mmag, not in units of the error.
- BP, RP: the pattern of widths fits single transits that deviate strongly in a small share of cases. The median resists them from three transits on and equals the mean below that.
- v(n), the factor for the error of a median, does not hold for transits of unequal error. It is replaced by simulation.
- `phot_ccd_proc_flags` bit 7 marks transits rejected as outliers in the Gaia processing. It depends on the flux, so a real event can set it. It is not used.

## Model
The simulated transit is the source's median flux plus noise, drawn on the real visits with the real quoted errors sigma_i:
- G: s (sigma_i x_i + r sigma_t y_v), x and y standard normal, y shared within a visit, sigma_t the source's median quoted error. Visit flux: unweighted mean.
- BP, RP: s sigma_i x_i with probability 1 - p, otherwise s k sigma_i x_i. No shared part. Visit flux: median.
Parameters per band and G range (14.5-16, 16-17, 17-18, 18-19, 19-20, >= 20). For G, r is the S2P1 fit of the unweighted mean. For BP and RP, p and k come from a maximum-likelihood fit of the two-part distribution to the S2P1 histogram of z for n = 1 alone (r = 0, median); visits with n >= 2 do not enter the fit. That fit ignores the noise of the source's other visits, which makes k too small. The simulation is therefore run for the fitted p times 0.85, 1 and 1.2 combined with the fitted k times 1, 1.25, 1.6, 2 and 2.5, and the pair is kept whose simulated distribution of |z|/W for n = 1 has the largest likelihood for the observed one, again from n = 1 alone (40 logarithmic classes of |z|/W up to 30, half a count added per class). A choice at the upper end of k is reported. A fit that does not converge gives no model for the range; the range then counts as not judged, not as failed.
Observed and simulated visits pass the same code: leave-one-out median of the source's other visits, division by the same independent-noise error. Since every noise term is proportional to s, s is set after the simulation: for G by the geometric mean of W_observed/W_simulated over the judged classes, for BP and RP by that ratio at n = 1.

## Judgement
Classes of n: 1, 2, 3, 4, >= 5; n >= 8 is also reported by itself. A class is judged with at least 10,000 visits and at least five files of 500 or more. A range is judged with at least four judged classes. W is (q84 - q16)/2.
A range passes if in every judged class
1. W_observed/W_simulated lies within 0.9-1.1; for BP and RP this is a prediction for every class but n = 1;
2. the median residual of the visits is at most 3 mmag in G at G < 19 and 10 mmag at G >= 19; in BP and RP at most 0.1 W_observed;
3. for BP and RP with n >= 3, the share of visits beyond 5 W_simulated exceeds the simulated share by at most one percentage point.
A band has a model if at most one of its judged ranges fails and at least three pass. Ranges that fail or are not judged, and all of G < 14.5, get no model.

## Confirmation
Parameters, including s, are frozen in a committed file. The 15 confirmation files are then read once. Only ranges with a model are simulated and scored. A range counts if at least four of its classes are judged in the confirmation files. A band is confirmed if at least three ranges and at least two thirds of those with a model count, and if, over the judged classes of the ranges that count, rule 1 holds in at least 90 % and with limits 0.8-1.25 in all, and rules 2 and 3 hold in at least 90 %. In a confirmed band only the ranges that count keep their model. The start of the confirmation is recorded in a committed lock file before a confirmation file is opened. A band that is not confirmed gets no model from this data, and the confirmation files are used up.

## Reported without deciding
Shares beyond 5 W_simulated, observed and simulated, in all classes and bands; standard errors of the width ratios and of the medians by a bootstrap over files (200 draws, seed 1); number of files that contribute.

## Consequence for the search
In BP and RP only visits of three or more transits can support a candidate; shorter ones are shown but not counted. A candidate must survive the removal of any single visit. Deviations that recur in the same source without forming one event are counted per source, because a rare artefact that repeats can pass both this model and that removal. The G offset sets a lower limit to the amplitude of slow changes that can be claimed; it is fixed with the injections.
