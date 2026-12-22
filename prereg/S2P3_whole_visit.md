# S2P3: visits that deviate as a whole in BP and RP

Status: fixed by the commit that adds this file. Successor of S2P2 (`prereg/S2P2_simulated_error.md`, ledger T008) for BP and RP. Written with knowledge of the measurement files; only the confirmation files can test it.

## What S2P2 showed
Single deviating transits, fitted on visits of one transit, predict the widths of longer visits to within 7 % (BP) and 12 % (RP). One to four per cent of the visits with three or more transits deviate as a whole, which that model does not contain. A visit of one transit cannot tell the two kinds apart: its share of deviating transits is the sum of both.

## Model
As in S2P2 for BP and RP (median; p, k and s per band and G range), with one more parameter q: with probability q a visit receives a shared term s k sigma_t y, y standard normal, sigma_t the source's median quoted error in the band. In such a visit the single transits carry only the normal noise. In all other visits a transit deviates by itself with probability (P - q)/(1 - q), so that the total share of deviating transits stays P. P and k are the values S2P2 chose from n = 1. The strength k is the same for both kinds, so q is the only new parameter. It is taken from 0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06 (values above P are left out) by the largest likelihood of the simulated for the observed distribution of |z|/W at n >= 5, with the classes of S2P2. s is set at n = 1 after q is chosen. The classes n = 2, 3 and 4 enter neither q nor s and are predictions.

## Data, judgement, confirmation
Measurement: the 15 files of S2P1. Confirmation: the file with the third smallest sha256("S2P1:" + file name) in each stratum, not read before; sha256 of the list: a5093235fa6f7b6234d8cd9cffb9c64801a195171c9bcf054f9e68a4a6c5fb96.
Classes, limits, rules 1 to 3 and the confirmation are those of S2P2, for BP and RP only; as there, ranges that do not count in the confirmation keep no model. In the class n >= 5, which sets q, rule 3 is no prediction. A choice of q at the upper end is reported. The confirmation is run once, for the bands with a model.

## Expected weakness
Moving part of P into whole visits narrows the simulated widths at n = 2. An estimate from the S2P2 numbers gives width ratios of about 1.11-1.14 there in the four brightest ranges of RP, above the limit of 1.1. RP may therefore fail. The limits are kept.

## Limits
q is the value that describes the scatter best, not a measured frequency of an effect. Real changes of a star's colour or brightness that last one visit are part of q. The model therefore describes how often a visit deviates, not why. It is used to rate how much a single BP or RP visit can support a candidate, never to remove one. All |beta| bands and densities are pooled in a range.
