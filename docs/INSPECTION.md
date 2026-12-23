# Inspection of light curves: instructions for the judges

You get a folder of figures, one star per figure, and a form (`form.csv`). The figures mix stars of several kinds, and nothing in a figure or its name says which. How many there are of each kind is not told. Two judges work independently: do not talk about the figures, look at the other form, the key or any other information on the stars before both forms are complete.

## What a figure shows

Three panels over the same time axis: G on top, BP and RP beneath. A point is one visit, with its error. Values are magnitudes relative to the median of the star in that band; fainter is down. If a star is faint for more than half of its visits, the line at zero lies at the faint level and the normal level above it. BP and RP have larger errors than G and sometimes miss visits. The time axis is the same in all figures. The magnitude axes have the same limits unless points lie beyond them; a triangle on the edge is a point far outside.

## The question

Did the star itself become fainter for a while? Not why. A regular, repeated or unusual change of the star is still a change of the star.

| judgement | use it if |
|---|---|
| `smooth change` | G is fainter over several visits in a row, and BP and RP become fainter with it as far as their errors show. The shape does not matter: a gradual change and a sudden one in all three bands both belong here. BP and RP may change by a different amount than G. |
| `jump` | G moves to another level, but BP and RP stay where they were, although their errors are small enough to show the change. |
| `flat` | No change beyond the scatter, or only single faint points without a neighbour in time that agrees. |
| `undecidable` | The points do not allow a decision, for example because BP and RP are missing or too noisy where G changes. |

Give exactly one judgement for every star, spelled as in the table, and one line in `remark` that says what in the figure led to it. Judge every figure once, in the order of the form, and do not go back after the form is complete.

<!-- end of the text for the judges -->

# For readers

The judges get only the text above, the figures and the form. The figures are those of the selected stars, of flat controls (stars without a run) and of dims planted in the series of real stars, matched in brightness and number of visits. All names are random.

## Common judgement of both judges

Fixed before the first figure was drawn:

- equal judgements stand;
- `jump` and `flat` together count as an artefact ("jump or flat");
- every other pair counts as `undecidable`.

There is no discussion and no third judge. `undecidable` does not count as judged. All selected stars are inspected, also those with a label that explains them; labels play no part in the judgement. The purity is the share of `smooth change` among the judged stars, with its exact 95 % interval. Counts are given for the selected stars with a RUWE, which decide, and for all. If five or more of those with a RUWE are judged and more than half of these are artefacts (`jump`, `flat` or "jump or flat"), the condition of section 11 of the plan is met. Because stars with an explaining label are judged as well, this can happen at any number of unexplained stars. The purity serves this condition only; no rate is computed from it (D017).

The number of unexplained stars comes from the labels, not from the judges. `active` and `shared_epochs` explain a star only if they account for its run: the scatter is at least a third of the depth (D016), or the star would no longer be selected without the shared visits (D017). Otherwise the star is listed with `active_not_explaining` or `shared_epochs_not_explaining`, which leave the verdict as it is.

The other two groups show what the judges can do: stars without a dim should be `flat`, stars with a planted dim should be `smooth change`. Their results are published with those of the selected stars. The planted dims are boxes and fast falls in real data, so the score on them may overstate the skill on real stars.
