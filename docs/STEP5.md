# Step 5: series, population and search of the open extension files

The 1,818 open files of the extension (`docs/TEST_FILES.md`) go through the same chain as S1, with the settings frozen on S1: visit series, population table with neighbour cut, run statistic. Settings: `experiments/S5/config.json`. The number and the identity of the selected stars stay closed until the settings of step 6 are committed.

`CHAIN` is the root of the visit series of the extension, `TABLE` a folder outside the repository, `M1` the frozen settings of S1 (content hash in the configuration). `open` stands for all open files, taken from the split; test files are refused by name before a byte is read.

## Commands in order

| | Command | Reads | Writes |
|---|---|---|---|
| 1 | `extension_series.py --m1 M1 --out CHAIN` | reduced files, list of cut cells of the draw | `CHAIN/m1`, `CHAIN/j2` |
| 2 | `population_table.py catalogue --chain CHAIN --files open --config experiments/S5/config.json --out TABLE` | `gaia_source` | `TABLE/catalogue` |
| 3 | `population_table.py stars ...` (same options) | 1, 2 | `TABLE/stars` |
| 4 | `population_table.py table ... --result experiments/S5/population.json` | 3 | `TABLE/stars.parquet`, counts |
| 5 | `neighbour_cut.py fetch --out TABLE --files open` | 3, `gaia_source` | `TABLE/neighbours` |
| 6 | `neighbour_cut.py table --out TABLE --files open --result experiments/S5/neighbours.json` | 4, 5 | `TABLE/population.parquet`, counts |
| 7 | `run_search.py search --table TABLE --files open` | 3, 6 | `TABLE/search`, `TABLE/search.parquet`; prints its sha256 |
| 8 | `run_search.py expected --table TABLE --files open --result experiments/S5/expected.json` | 3, 6, 7 | `TABLE/expected`, expected numbers |
| 9 | after step 6 is fixed: `run_search.py reveal --table TABLE` | 6, 7 | the selected stars, on the screen |

Every step works file by file and goes on where it was stopped. Steps 1, 3, 7 and 8 run in one process unless `--workers` says otherwise. Step 1 needs all open files in reduced form; files that were fetched unreduced have to be reduced first. With `--partial` it computes those that are there, and the same command adds the others later. Step 2 needs only `CHAIN/m1`; the steps after it need the series of all files.

## What is computed

- **Series.** The computation of S1, unchanged. Both parts of the sky split are used: development and validation cells have different roles in S1 only. Held-out cells and cells cut by the ends of a file are left out.
- **Population.** As in T016 and T022 (32 visits, parallax over error above 10, main sequence, RUWE below 1.4). Stars without RUWE are kept and flagged (`ruwe_given`).
- **Neighbours.** `cut_neighbour`: a source within 2.5 arcsec, or one within 5 arcsec that is brighter than the star's G plus 1 mag. `any_5arcsec`: any source within 5 arcsec, for the comparison subset. Sources without G count with 21.0. Four files at a time take one query that joins their stars with the sources of the same level-9 sky pixel, and one or more for the level-12 pixels beyond the edge of such a pixel. Every reply must end with a row that is known beforehand, so that a reply cut off on the way is noticed. Sources in held-out cells are dropped on receipt and counted; a star at the edge of such a cell can keep a neighbour unseen.
- **Search.** L >= 5 and at most one faint visit outside the run, after the neighbour cut. `search.parquet` has one row for every population star, so that its size tells nothing.
- **Expected number.** Blocks of visits less than 30 d apart are put in random order, as in T022: 2,000 orders for every star with two or more faint visits by either count, 200 for a fifth of the others, drawn by hash and weighted by the whole. The interval comes from 2,000 resamplings of the stars (Poisson weights). It cannot show what the sampled stars miss: `others_high` is the 95 % upper limit of their part when it is counted from their series alone. Sets: all stars, missing RUWE allowed, and comparable stars (BP-RP 0.5-1.5 for four assumptions on dust, scatter outside the run at most 2 %, no source within 5 arcsec) by the star's own scatter.

## The closed list

Step 7 prints the end of its work and the sha256 of `search.parquet`, nothing else. Step 9 is refused unless `experiments/S6/settings.json` is committed, unchanged on disk, and has `"format": "llo-step6/1"` and `"search_sha256"` with the printed value. The file is not encrypted: this guards against a look by mistake, not against intent. Step 8 reports expected numbers from random orders only. No step prints a number of selected stars of the extension.

## Checks on S1

- *Same series.* The computation with today's code, on one S1 file with the validation cells left out, returns the stored series of the development cells byte for byte (32,642 sources). One open extension file, the largest at hand, was computed as a smoke test; nothing was selected from it.
- *Same population.* The table of S1 is identical to that of T022, down to the hash of the file: 356,020 stars with RUWE, 377,569 with those without.
- *Same selection.* Without the neighbour cut the statistic selects the stars of T015 and T019: 11, 5, 4 and 3 at L >= 4, 5, 6 and 7, and 1, 0, 0 and 0 with the rule on faint visits (`run_search.py check-s1`, on a table made with `neighbour_cut.py table --not-applied`, which is refused for the extension).
- *Same background.* Expected number for the 356,020 stars: 0.26 (0.19-0.36), or 0.7 per million; T022 has 0.68 per million (0.19-1.26). None of it comes from the stars with fewer than two faint visits (their part is at most 0.09).
- *Same neighbours.* For the 121 stars of T018 in nine S1 files (26 with a source within 5 arcsec) both flags are those of the separate search around each star. In 24 S1 files with 45,061 stars 14.1 % are cut and 24.7 % have a source within 5 arcsec (T018: 14.2 % and 28.9 % of 950 stars). The share depends on the field.
- *Several processes.* The files of steps 3 and 7 are identical with one and two processes, for four S1 files.

## Time and disk

Extrapolated from S1 on a computer that was also busy with other work; the extension has 5.2 times as many files and, with both parts of the split, about 7 times as many stars. One process.

| Step | Measured on S1 | 1,818 files | Peak memory | Disk |
|---|---|---|---|---|
| 1 series | 21-39 s per file | 11-20 h | 1.8 GB, largest file | 20 GB |
| 2 catalogue | 15-29 s per file, 2 requests | 8-15 h, 3,700 requests, 0.9 GB received | not measured | 0.6 GB |
| 3 stars | 0.7 s per file | 0.6 h | 0.6 GB | 1.0 GB |
| 4 table | 27 s | 3 min | about 1 GB (estimate) | 0.2 GB |
| 5 neighbours | 16 s per file, four files in one query | 8 h, or up to 15 h when the archive often refuses; about 1,500 requests, 1.3 GB received | not measured | 0.1 GB |
| 6 table | 11 s | 1 min | 1.0 GB | 0.2 GB |
| 7 search | 0.3 s per file | 0.3 h | 1.3 GB | 0.2 GB |
| 8 expected | 2.2 s per file | 1.7 h | 1.0 GB | below 0.1 GB |

The memory of steps 6 to 8 was measured with the S1 tables repeated seven times. Steps 1 and 2 can run side by side as soon as `CHAIN/m1` is there. In all about 23 GB, and one to two days, most of it step 1 and the archive.
