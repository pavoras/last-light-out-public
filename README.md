# Last Light Out

How often does an ordinary star become 17-37 % fainter for one to three years and then recover? This repository holds the code, the settings, the rules fixed beforehand and the full record of tests behind an upper limit from the epoch photometry of Gaia DR4.

**Result.** With 95 % confidence, fewer than **8.7 in a million** main-sequence stars with a reliable parallax (14.5 <= G < 19) had a single dim of 0.2-0.5 mag that lasted 300-1,200 days and began and ended within the data (July 2014 to January 2020). If all dims had the depth and duration that are hardest to find, the figure is 12. It rests on 1,463,068 stars from files that stayed sealed until the method was fixed; five stars were selected. **It is an upper limit, not a rate, and none of the selected stars is claimed as a detection.**

![Upper limits and an earlier count](figures/limits.png)

## What the limit does not cover
- Smooth, symmetric dims (38 % recovered if the width at half depth is 300-1,200 days), repeated dims, dims cut by the ends of the data.
- Stars with close neighbours, a high or missing RUWE, or no reliable parallax.
- The cause: dims by star spots are included.

## Known weaknesses
- An earlier search with planted dims, Drake & Cook (2003), was found only after the test (`log/DECISIONS.md`, D019).
- The seal was not perfect: before it existed, data of two stars now in sealed files had been fetched but not decoded, a speed test had read 13 of the files and kept only row counts and timings, and summary values of some stars had been read.
- The comparison with randomly ordered visits (T029) was designed after the counts were known.
- The rules were fixed in dated commits, but the repository was private until publication, so nobody outside can confirm the dates.
- The judges of the figures could not recognise a run that arose by chance.
- The work was not checked by a specialist and is not peer reviewed.

## Where things are
| Path | Content |
|---|---|
| `PLAN.md` | question, population, method, rules for stopping |
| `prereg/PR-1_final_limit.md` | the final test as fixed before the sealed files were opened |
| `log/LEDGER.md` | every test, with its outcome, the failed ones included |
| `log/DECISIONS.md` | decisions and their reasons |
| `experiments/S9/` | final test: result, completeness, limits, the 11 selected stars of both searches |
| `experiments/T029/` | all stars with their visits in random order |
| `docs/DATA.md` | data, access, licence and citation |
| `docs/TEST_FILES.md` | how the sealed files were kept closed |
| `src/`, `scripts/`, `tests/`, `kaggle/` | code; `kaggle/` holds the wrappers for batch runs |

An e-mail address, a network address and one setup guide were removed from the history before publication, which changed all commit hashes. The logs and locks cite the old ones; `docs/COMMITS.csv` gives the present hash for each.

Raw light curves are not included. `docs/DATA.md` says where to get them; `experiments/S1X/` lists the files used.

## How the work was done
An AI system planned and carried out the research: plan, code, runs and statistics. The author set the goal, asked for the independent review that reduced the project to one question, approved the cuts and decided to publish, and did not check the statistics personally. The reviews named in the log were made by separate instances of AI systems.

## Licence and credit
- Code: MIT (`LICENSE`).
- Tables and figures derived from Gaia data: CC BY-NC 3.0 IGO, credit ESA/Gaia/DPAC. The light curves were reduced to one value per visit and searched; the tables hold results derived from them.

This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.
