# Test files of the 10 % sample

The 10 % sample has 3,282 files of the Gaia DR4 epoch photometry (`experiments/S1X/files.txt`). 348 of them are the first 1 % sample S1, on which methods and thresholds are developed. The other 2,934 were split on 2026-12-22, before any of them was searched: a file is a **test file** if `int(sha256("LLO-S1X-role-2026-12-22:" + path), 16) mod 8 < 3`, else **open**. This gives 1,116 test files and 1,818 open ones. The rate of dims is measured on the test files, once, with code and settings fixed beforehand. The held-out 20 % of the sky (`src/lastlightout/holdout.py`) is a separate reservation and is dropped from every file.

## How they are kept closed

- `src/lastlightout/testlock.py` gives the role of a file by its name and of a source by its id (`experiments/S1X/ranges.csv`: first and last source id of each file, from the file footers; the ranges are disjoint).
- `src/lastlightout/sample.py` is the only reader of the sample and of everything computed from single files. It checks the name before the first byte is read and the source ids after decoding. A static test (`tests/test_testlock.py`) lists every other function that reads files, with the reason.
- A test file opens only with a committed lock file, given explicitly, that names the code commit and the sha256 of all frozen inputs. Each opening is recorded in `experiments/S1X/openings.csv`.
- A session on a remote computer hands its new lines for that record over at its end, together with `session.json`. A session with a lock that was started and left no `session.json` is recorded as an opening of all files it was given, whatever lines it did hand over.
- Requests for light curves of single sources are refused for sources in test files, and so are the results of catalogue queries on columns derived from light curves. Counted as derived: all `vari_*` tables, `all_source_flags` (`phot_variable_*`), the alert tables, and from `all_source_photometry` the scatter, median and percentiles of the flux. Free are the columns of `gaia_source` used here: position, parallax, proper motion, RUWE, mean magnitudes and colour, number of observations, neighbours. The mean magnitude, its error and the number of observations do come from the same measurements, but give no light curve; the flux error follows the scatter, and no query of this project asks for it.
- The download and reduction jobs process test files without the lock. They write the reduced rows, counts and hashes, and show nothing.

This guards against mistakes, not against intent: whoever can change the code can read the files.

## What was read of them before

Before the split was made on 2026-12-22, or without regard to it, these tests touched sources or files that are now test files:

| Test | What was read | What for |
|---|---|---|
| T002 | 13 test files were decoded; only row counts and timings were kept | speed of download and decoding |
| First probe of the archive | epoch photometry of 50 random stars was fetched, two of them in test files; only size, time and number of rows were printed, the reply was not decoded | speed of the interface |
| T001 | observation times and flags of 80 stars, no flux | sampling of long events |
| T011 | `vari_summary` range, scatter and skewness of 10 published events, variability class or flag and flux percentiles of 11 (`experiments/T011/events.csv`); flux scatter of 4,465 random stars | whether published events are in Gaia's own variability tables |
| Comparison with the 81 dimming stars of arXiv:2508.03964 (`scripts/s9_compare_ztf.py`), after the split | values of `gaia_source` only; two of the listed stars that belong to the population lie in test files. That these two were found dimming by another survey is therefore known; their Gaia light curves were not read | how often the published stars fall in the range asked about |
| T000, T014 | numbers of observations and catalogue values | size and coverage of the sample |

No light curve of a star in a test file was looked at; those of two were transferred. T011 influenced which question is asked (D011, D012). The thresholds come from S1 only. A repetition of T001, T002 or T011 as it was is now refused for these stars, except the speed test, which is finished.
