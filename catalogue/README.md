# The 11 selected stars

This folder describes the stars that the two searches of this project selected, so that others can find them, check them or observe them. Six come from the files that were open while the method was made, five from the files that stayed sealed until the final test.

**Selected does not mean detected.** The search marked stars with a run of faint visits. It looked for single dims of 0.2-0.5 mag lasting 300-1,200 days, and none of the 11 has both a measured depth and a measured duration in that range. One is an eclipsing binary caught in eclipse by chance, one is a known cataclysmic star in a low state, two are listed as young stars. For most of the others star spots are a plausible cause that we did not test. The light curves were judged by eye and compared with a few catalogues; nobody has studied the stars themselves any further.

![G band light curves of the 11 stars](figures/overview.png)

## Files
- `stars.csv`: one row per star.
- `light_curves.csv`: one row per star and visit, 495 rows.
- `figures/<source_id>.png`: G, BP and RP of one star; `figures/overview.png`: G of all.

They are made by `scripts/s9_catalogue.py`; the sentences in `behaviour` were written by hand from the light curves.

## How to identify a star
Use `gaia_dr4_source_id`. It is unique within Gaia DR4 and need not be the same in other releases. `ra_deg` and `dec_deg` are ICRS positions at epoch J2017.5; for a comparison with observations of another year, take the proper motion from the archive. `name` is made from the position and is only a readable label, not an official designation.

All data of a star are in the Gaia archive (https://gea.esac.esa.int/archive/), for example

```sql
SELECT * FROM gaiadr4.gaia_source WHERE source_id = 254224547389430912
```

The full epoch photometry, one value per transit, is offered there through DataLink (`docs/DATA.md`).

## Columns of `stars.csv`
| Column | Meaning |
|---|---|
| `gaia_dr4_source_id`, `name`, `ra_deg`, `dec_deg`, `ref_epoch` | see above; `ref_epoch` in Julian years (TCB) |
| `other_name` | name in the variable star index VSX, if it is not just a survey number |
| `search` | open files (seen while the method was made) or sealed files (blind) |
| `g_mag`, `bp_rp`, `parallax_mas`, `parallax_error_mas`, `ruwe` | from `gaiadr4.gaia_source`; not corrected for extinction or parallax zero point |
| `run_first_day`, `run_last_day` | first and last faint visit of the run, days since J2010.0 |
| `run_first_year`, `run_last_year` | the same as decimal years |
| `depth_g_mag` | median G of the faint visits in the run minus `usual_g_mag` |
| `duration_d` | length of the run in days, with half of the gap to the nearest visit that is precise enough and not faint added at each end |
| `usual_g_mag` | median G of the visits outside the run |
| `visits`, `visits_faint_in_run`, `visits_faint_outside` | number of visits; faint ones by the rule of the search |
| `statistic_l` | search statistic; stars with 5 or more and at most one faint visit outside the run were selected |
| `scatter_outside_mag` | robust scatter of G outside the run (1.4826 times the median absolute deviation) |
| `error_scale` | scatter outside the run divided by the scatter expected from the noise model of the search (not from the errors in `light_curves.csv`), at least 1; real changes of the star raise it |
| `colour_ratio` | depth in BP and RP together, divided by the depth in G; near 1 means that the dim is also there in BP and RP. Differences between BP and RP cancel in it; see `light_curves.csv` |
| `gaia_dr4_class` | best class in `gaiadr4.vari_classifier_result`; empty: none |
| `vsx_type` | type in VSX, looked up on 2026-12-25; empty: no entry |
| `period_d`, `period_kind` | period from the Gaia DR4 tables of eclipsing binaries or of rotation; empty: none |
| `ztf_points` | number of ZTF measurements found (g and r); 0: too far south for ZTF, not looked up. The values are not repeated here |
| `verdict`, `labels` | result of rules fixed beforehand (`PLAN.md`, D016, D017). "Unexplained" means only that none of these rules applied; `active_not_explaining` means that `error_scale` is above 2 or a rotation period is known, but the scatter outside the run is less than a third of the depth |
| `behaviour` | what the visits show, in words |

## Columns of `light_curves.csv`
Transits of a star less than two days apart are joined to one visit of at most four days. `day` is the mean time in days since J2010.0 and `bjd_tcb` the same as barycentric Julian date (TCB); both are rounded to 1/32 day, too coarse for periods of hours. For each band there are the weighted mean magnitude, its error and the number of transits used. The errors follow from the published flux errors alone and are too small, above all for bright stars. The number of transits is capped at 15. No transit was left out because of its warning flags. Empty: no measurement. `in_run` is 1 between the first and the last faint visit. Single points in BP and RP can be off by several tenths of a magnitude, in a few cases by one magnitude or more.

## Not checked
SIMBAD was searched by position (5 arcsec) on 26 December 2026. It has entries for four of the stars: 5288693711775341312 (MASTER OT J072703.91-631952.8, candidate hot subdwarf there, 10 papers), 5525022019495435776 (2MASS J08440322-4152061, candidate young star, 2 papers), and 2015036889636032128 and 3051567396162524928 (listed only as stars, with 1 and 2 papers). These papers were not read. The other seven have no entry. No spectra were looked at and no other archive than VSX and ZTF was searched.

## Licence and credit
Data derived from Gaia DR4: CC BY-NC 3.0 IGO, credit ESA/Gaia/DPAC. The visits are our own reduction of the epoch photometry. Please cite Gaia as described in `docs/DATA.md`, and this repository for the selection.
