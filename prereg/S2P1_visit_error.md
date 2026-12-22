# S2P1: which visit error describes visits of every length?

Status: fixed by the commit that adds this file. Written after S2 runs 1 and 2 (ledger T005) and before any measurement described here. It selects the noise model; it tests no astrophysical hypothesis.

## Background
With inverse-variance weighting the median width of the visit z over groups is 1.00/1.15/1.63 in BP and 1.00/1.22/2.33 in RP for visits of 1/2/3 or more transits; in G 1.07/1.12/1.12. Single deviating transits, weights that depend on the measured flux, underestimated errors and noise shared within a visit can all produce this, and can occur together. A first draft tried to name the cause by thresholds on four signatures; a review showed with synthetic data that the signatures overlap. The model is therefore chosen by how well it predicts, and the signatures are reported without deciding anything.

## Data
S1 subset (T004), development cells only, read through the loader that drops held-out rows. Each of the 15 strata (five |beta| bands, three density terciles) gives one measurement file, the one with the smallest sha256("S2P1:" + file name), and one confirmation file, the one with the second smallest. Both lists are written by code from the T004 draw. sha256 of the lists:
- measurement: 446c527b71ca306e75dea706669c1e575c02a20fc32ac8ba0af0bd1fa3e37144
- confirmation: e509cca345fa6d6fc736c97bdf7c7491b365c27a887729134e0b74a9dd428f29
The confirmation files are read once, only after the selected model has been committed.

## Candidates
Visit flux, on identical transits: inverse-variance mean (current weights and cap), unweighted mean, or median. Error of a visit:

sigma_v^2 = s^2 (sigma_est^2 + r^2 sigma_t^2)

- sigma_est: error of the visit flux from the quoted transit errors for independent noise: sqrt(Q)/W, sqrt(sum sigma^2)/n, and v(n) times the latter for the median, with v(1) = v(2) = 1 and v(n) from the simulated table.
- sigma_t: the source's median quoted transit error in the band. r is the part shared within a visit, on the grid 0 to 1 in steps of 0.1, then 1.25, 1.5, 2, 2.5, 3.
- s: one scale. s and r are fitted per band and G range (< 13, 13-14.5, 14.5-16, 16-17, 17-18, 18-19, 19-20, >= 20).
z is the visit flux minus the leave-one-out median of the source's other visits, divided by the error of that difference (baseline error from the same model). Sources need at least 8 usable visits in the band.

## Selection (measurement files)
Classes of n: 1, 2, 3, 4, 5-7, >= 8. The width is W = (q84 - q16)/2 of z. A class is judged with at least 10,000 visits and at least five files that supply 500 visits or more each. A band and G range is judged with at least four judged classes, one of them with n >= 5.
1. For each estimator and r, s is the geometric mean of W over the judged classes, all classes with equal weight.
2. For each estimator, r is the grid value with the smallest largest |ln(W/s)| over the judged classes.
3. A band and G range passes for an estimator if in every judged class W/s lies within 0.9-1.1 and the median of z/s within -0.1 to 0.1.
4. Per band, an estimator qualifies if at most one judged G range fails and at least three pass. Among those, the one with the smallest achieved error at n = 3 is selected: the median over visits, pooled over the ranges that pass for every qualifying estimator, of s sqrt(sigma_est^2 + r^2 sigma_t^2)/sigma_t times W/s at n = 3 of its range. A failed range and a range that is not judged get no model. If no estimator qualifies, no model is selected for the band, and the result is reported as such.

## Confirmation (confirmation files, once)
The selected estimator, s and r are fixed in a committed file. Only ranges with a model are scored. A band is confirmed if, over their judged classes, W/s lies within 0.9-1.1 and the median of z/s within -0.1 to 0.1 in at least 90 %, and W/s within 0.8-1.25 in all. A band that is not confirmed gets no model from this experiment; the confirmation files are then used up.

## Reported without deciding
Per band, G range and class: median of z, share with |z| > 5; standard errors of W by a bootstrap over files (200 draws, seed 1). Within visits, for consecutive transits, the width and the share beyond 5 of (f2 - f1)/sqrt(s1^2 + s2^2). The median signed difference inverse-variance minus unweighted mean in units of the latter's error. For BP and RP, W also for the half of the sources with the smaller scatter in G. Per mask bit, the counters that the mask rule of the design needs and that a visit alone supplies. The same z widths for Gaussian fluxes drawn with the quoted errors on the same visits (seeded), evaluated with s = 1 and r = 0, as a check of the formulas; it should give W = 1.

## Limits
A model that passes describes the central 68 % of the visits, not the tails; the shares beyond 5 show how far the tails depart. r also absorbs brightness changes common to most sources of a group. How much of a long dimming event survives is measured later by injections, before any search.
