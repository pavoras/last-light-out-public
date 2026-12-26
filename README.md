# Last Light Out

How often does an ordinary star become 17-37 % fainter for 300 to 1,200 days (about ten months to three years) and then recover? This repository holds the code, the settings, the rules fixed beforehand and the full record of tests behind an upper limit from the epoch photometry of Gaia DR4.

**Result.** With 95 % confidence, fewer than **8.7 in a million** main-sequence stars with a reliable parallax (14.5 <= G < 19) had a single dim of 0.2-0.5 mag that lasted 300-1,200 days and began and ended within the data (July 2014 to January 2020). This holds for two shapes, a box and a fast fall with a steady recovery, for depths and durations spread evenly in their logarithms, and if dims are as common among the stars where they are harder to find. The figure is 12 if all dims had the depth and duration that are hardest to find, 11 if all were in the faintest stars (G 18-19), and about 24 if both were true for fast falls; the last was computed afterwards. It rests on 1,463,068 stars from files that stayed sealed until the method was fixed; five stars were selected. **It is an upper limit, not a rate, and none of the selected stars is claimed as a detection.**

The paper, 3 pages: [`paper/last-light-out.pdf`](paper/last-light-out.pdf), https://doi.org/10.5281/zenodo.25658096. The same record holds an archive of this repository.

**What was searched.** About 10 % of the files of the epoch photometry, drawn at random and without preselecting variable stars, because the aim is to estimate how common such events are. Two thirds of these files served to develop and try out the search. The result comes from the remaining third, about 3 % of the archive, which stayed sealed until the method was fixed.

The name dates from the project's first idea, a search for stars that vanish; the question was later narrowed to stars that fade and recover.

![Upper limits and an earlier count](figures/limits.png)

## What the limit does not cover
- Smooth, symmetric dims (38 % recovered if the width at half depth is 300-1,200 days), repeated dims, dims cut by the ends of the data.
- Stars off the main sequence, outside 14.5 <= G < 19, with close neighbours, a high or missing RUWE, no colour, no reliable parallax or fewer than 32 usable visits, and dims that push a star out of these cuts.
- The cause: dims by star spots are included.

## Known weaknesses
- An earlier search with planted dims, Drake & Cook (2003), was found only after the test (`log/DECISIONS.md`, D019). It covers our range of durations but gives no limit per star. Schmidt (2019), also read only afterwards, found 21 candidates among 2.3 million stars, but for dips of at most a few days; longer ones were rejected, so it does not bear on our range. An unreviewed draft by wintermute422 (2026, https://github.com/wintermute422/gaia-dr4-fgk-dimming-search) gives a limit for events of 100-300 days. There may be other work we missed.
- The seal was not perfect: before it existed, data of two stars now in sealed files had been fetched but not decoded, a speed test had read 13 of the files and kept only row counts and timings, and summary values of some stars had been read. Those values influenced which question was asked.
- Five selected stars are more than visits in random order would give (1.2 expected; probability about 1 %, T029). This does not show that any of them is a dim of the kind sought, and the comparison was designed after the counts were known.
- The rules were fixed in dated commits, but the repository was private until publication, so nobody outside can confirm the dates.
- The judges of the figures could not recognise a run that arose by chance.
- The work was not checked by a specialist and is not peer reviewed.

## Where things are
| Path | Content |
|---|---|
| `paper/` | the paper |
| `catalogue/` | the 11 selected stars: positions, measured behaviour, light curves, figures |
| `PLAN.md` | question, population, method, rules for stopping |
| `prereg/PR-1_final_limit.md` | the final test as fixed before the sealed files were opened |
| `log/LEDGER.md` | every test, with its outcome, the failed ones included |
| `log/DECISIONS.md` | decisions and their reasons |
| `experiments/S9/` | final test: result, completeness, limits, the 11 selected stars of both searches |
| `experiments/T029/` | all stars with their visits in random order |
| `docs/DATA.md` | data, access, licence and citation |
| `docs/TEST_FILES.md` | how the sealed files were kept closed |
| `src/`, `scripts/`, `tests/`, `kaggle/` | code; `kaggle/` holds the wrappers for batch runs |

An e-mail address, a network address, one setup guide, entries of the ignore list and working names of branches were removed from the history before publication, which changed all commit hashes. The logs and locks cite the old ones; `docs/COMMITS.csv` gives the present hash for each.

Light curves are included only for the 11 selected stars, one value per visit; the raw data are not included. `docs/DATA.md` says where to get them; `experiments/S1X/` lists the files used.

## How the work was done
An AI system planned and carried out the research: plan, code, runs and statistics. The author set the goal, asked for the independent review that reduced the project to one question, approved the narrower question and decided to publish, and did not check the statistics personally. The reviews named in the log were made by separate instances of AI systems.

## Licence and credit
- Code: MIT (`LICENSE`).
- Text: CC BY 4.0.
- Tables and figures derived from Gaia data: CC BY-NC 3.0 IGO, credit ESA/Gaia/DPAC. The light curves were reduced to one value per visit and searched; the tables hold results derived from them, and `catalogue/` the values per visit of the 11 selected stars.

This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.
