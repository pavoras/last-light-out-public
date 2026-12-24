# Step 5: series, population and search of the open extension files

The 1,818 open files of the extension (`docs/TEST_FILES.md`) go through the same chain as S1, with the settings frozen on S1: visit series, population table with neighbour cut, run statistic. Settings: `experiments/S5/config.json`. The number and the identity of the selected stars stay closed until the settings of step 6 are committed.

`CHAIN` is the root of the visit series of the extension, `TABLE` a folder outside the repository, `M1` the frozen settings of S1 (content hash in the configuration). `open` stands for all open files, taken from the split; test files are refused by name before a byte is read, unless they are named with a lock (section "Test files").

## Commands in order

| | Command | Reads | Writes |
|---|---|---|---|
| 1 | `extension_series.py --m1 M1 --out CHAIN` | reduced files, list of cut cells of the draw | `CHAIN/m1`, `CHAIN/j2` |
| 2 | `population_table.py catalogue --chain CHAIN --files open --config experiments/S5/config.json --out TABLE` | `gaia_source` | `TABLE/catalogue` |
| 3 | `population_table.py stars ...` (same options) | 1, 2 | `TABLE/stars` |
| 4 | `population_table.py table ... --result experiments/S5/population.json` | 3 | `TABLE/stars.parquet`, counts |
| 4a | `noise_widths.py --table TABLE --files open --against experiments/S5/noise_s1.json --result experiments/S5/noise.json` | 3 | noise widths by class, beside those of S1 |
| 5 | `neighbour_cut.py fetch --out TABLE --files open` | 3, `gaia_source` | `TABLE/neighbours` |
| 6 | `neighbour_cut.py table --out TABLE --files open --result experiments/S5/neighbours.json` | 4, 5 | `TABLE/population.parquet`, counts |
| 7 | `run_search.py search --table TABLE --files open` | 3, 6 | `TABLE/search`, `TABLE/search.parquet`; prints its sha256 |
| 8 | `run_search.py expected --table TABLE --files open --result experiments/S5/expected.json` | 3, 6, 7 | `TABLE/expected`, expected numbers |
| 9 | after step 6 is fixed: `run_search.py reveal --table TABLE` | 6, 7 | the selected stars, on the screen and in `TABLE/survivors.parquet` |

Every step works file by file and goes on where it was stopped. Steps 1, 3, 7 and 8 run in one process unless `--workers` says otherwise. Step 1 needs all open files in reduced form; files that were fetched unreduced have to be reduced first. With `--partial` it computes those that are there, and the same command adds the others later. In step 2 a file with as many stars as fit in one reply (50,000) or more is asked for in parts. Step 2 needs only `CHAIN/m1`; the steps after it need the series of all files.

`TABLE`, `TABLE/neighbours` and `TABLE/search` each belong to one state of code and settings, written to `run.lock`: after a change of either, a step refuses to continue there or to join the parts. Steps 4a to 9 refuse a population table of other settings than those of the configuration, steps 7 to 9 also neighbours of other settings. The limits of the look-ups can be raised without this.

`TABLE/catalogue` has a lock of its own, so that the long fetch of step 2 outlives other work on the code. It holds what decides which values are asked for and stored: columns, limit of the parallax ratio, parts and salt of the split, the five functions of `population_table.py` that ask, check and store, and the modules `archive`, `holdout`, `s1draw` and `vproduct`. After a change elsewhere, for example in step 3, `TABLE/run.lock` and `TABLE/stars` are deleted and steps 3 and 4 are run again; the catalogue values stay.

## What is computed

- **Series.** The computation of S1, unchanged. Both parts of the sky split are used: development and validation cells have different roles in S1 only. Held-out cells and cells cut by the ends of a file are left out.
- **Population.** As in T016 and T022 (32 visits, parallax over error above 10, main sequence, RUWE below 1.4). Stars without RUWE are kept and flagged (`ruwe_given`).
- **Neighbours.** `cut_neighbour`: a source within 2.5 arcsec, or one within 5 arcsec that is brighter than the star's G plus 1 mag. `any_5arcsec`: any source within 5 arcsec, for the comparison subset. Sources without G count with 21.0. Four files at a time take one query that joins their stars with the sources of the same level-9 sky pixel, and one or more for the level-12 pixels beyond the edge of such a pixel. Every reply must end with a row that is known beforehand, so that a reply cut off on the way is noticed. Sources in held-out cells are dropped on receipt and counted; a star at the edge of such a cell can keep a neighbour unseen. A source that is not in `gaia_source` cannot be seen at all. If none of the files of one query holds a star of the population, the program stops with an error before anything is written for them; it happened once, in the rehearsal, whose validation cells leave some files empty. `--group 8` joins them with others; the size of the groups does not enter the result.
- **Noise widths.** Robust scatter of all visits of a star, in magnitudes and in units of the error that the noise model of S1 predicts, as quantiles by brightness (0.5 mag), density class, ecliptic latitude and all three together, for all population stars before the neighbour cut. Classes with fewer than 100 stars have their number only. Ratios of the medians to those of S1 (`experiments/S5/noise_s1.json`) stand beside them; the cells of all three quantities are the fair comparison, since the classes are filled differently in the two samples. The search is not read.
- **Search.** L >= 5 and at most one faint visit outside the run, after the neighbour cut. `search.parquet` has one row for every population star, so that its size tells nothing.
- **Expected number.** Blocks of visits less than 30 d apart are put in random order, as in T022: 2,000 orders for every star with two or more faint visits by either count, 200 for a fifth of the others, drawn by hash and weighted by the whole. The interval comes from 2,000 resamplings of the stars (Poisson weights). It cannot show what the sampled stars miss: `others_high` is the 95 % upper limit of their part when it is counted from their series alone. Sets: all stars, missing RUWE allowed, and comparable stars (BP-RP 0.5-1.5 for four assumptions on dust, scatter outside the run at most 2 %, no source within 5 arcsec) by the star's own scatter. Among the comparable stars the case with 0.7 mag of V extinction per kpc is the main one (`deciding` in the configuration, the main case of T017); the observed colour, 0.4 and 1.0 mag per kpc stand beside it. All sets of comparable stars are side information since D014: the numbers that decide are those of all stars.

## The closed list

Step 7 prints the end of its work and the sha256 of `search.parquet`, nothing else. Step 9 takes no other settings than `experiments/S6/settings.json` and is refused unless this file has these keys:

| Key | Value |
|---|---|
| `format` | `llo-step6/1` |
| `search_sha256` | printed by step 7 |
| `s5_config_sha256` | sha256 of `experiments/S5/config.json` |
| `deciding_case` | as in that configuration: `dust_0.7` |
| `completeness_settings`, `completeness_results` | paths, from the root of the repository, of two files in `experiments/S6/`: settings and results of the completeness |
| `completeness_settings_sha256`, `completeness_results_sha256` | sha256 of these two files |
| `expected_sha256` | sha256 of `experiments/S5/expected.json`, the result of step 8 |

All five files have to be committed and unchanged on disk. Hashes of files in the repository are those of the committed bytes (`git show HEAD:FILE | sha256sum`). Population table, neighbours, search and expected number must have been made with the settings of that configuration, and search and expected number with the code in use, committed, and from the present population table.

Every opening is written to `TABLE/revealed.jsonl` with time, commit and all hashes. The list can be opened again with the same files; with others it is refused. The selected stars, with all columns that are printed, are then also written to `TABLE/survivors.parquet`, the input of the labels. The number of selected comparable stars in the set named by `deciding_case` is printed first, the other cases of dust apart from it. By decision D014 none of these sets decides at the end points: all population stars with a RUWE after the neighbour cut do. The words "deciding" and "not deciding" in the output mean the case of dust only.

The file is not encrypted: this guards against a look by mistake, not against intent. Step 8 reports expected numbers from random orders only. No step prints a number of selected stars of the extension.

## Test files

The 1,116 test files take the same programs and the same code as the open files, with two more options at every command: `--files test --lock LOCK`. The table and the visit series get folders of their own, the results go to `experiments/S9/`.

| Files | `--files` | Lock | Series | Parts of the split | Expected number of `reveal` |
|---|---|---|---|---|---|
| open files | `open` | none, refused | step 1 | both | `experiments/S5/expected.json` |
| rehearsal | `rehearsal` | needed | those of S1, step 1 is left out | validation cells of S1 | `experiments/S8/expected.json` |
| test files | `test` | needed | step 1 with `--files test --lock LOCK` | both | `experiments/S9/expected.json` |

**The lock** is that of `docs/TEST_FILES.md`: for the test files `experiments/S9/lock.json`, the only one that the final limit takes; for the rehearsal any other path in the repository. It is committed, and valid for the code of `src/` and `scripts/` as it is on disk. Every step, the first included, demands these inputs (`src/lastlightout/lockedrun.py`), so that no file is opened with a lock that the last step would refuse:

- `experiments/S5/config.json`, the only configuration that is taken;
- `experiments/S6/settings.json` and the two completeness files that it names;
- for the test files also the other inputs that the pre-registration names: `neighbours.json` and `expected.json` of `experiments/S5/` (and `noise_s1.json` there, which the programs do not demand: checked by hand when the lock is made), the bootstrap values and the table by brightness beside the completeness results, `labels.json` and `inspection.json` of `experiments/S7/`, `config.json` and `ending.json` of `experiments/S9/`;
- for the test files every path under `inputs.open` of `experiments/S9/config.json`, `experiments/S7/selected_open.json` included also when no star was selected; `inspection_open.json` of `experiments/S7/` if a star, missing RUWE allowed, was selected in the open files. `completeness_results` in the settings of step 6 must be the path that this configuration names;
- the pre-registration, a file of `prereg/` with `final_limit` in its name;
- `experiments/T013/config.json`, `experiments/T015/config.json`, `experiments/S2P2/confirmation.json`, `experiments/S3/config.json` and the tables of `experiments/S2` that it names, which the chain reads.

A test file that cannot be read at its source is left out by a new lock: `experiments/S9/left_out.json`, {file: reason}, is then an input as well. Every step leaves these files out, and the results name them (`files_left_out`); a file that is not a test file is refused. The number of files that every step expects follows from the lock; if the file is there and not an input, all steps refuse.

All inputs should lie in the repository; one outside is named by its path on one computer, and the lock would not hold on another. The frozen settings of S1 and the list of cut cells are held by their hashes in `experiments/S5/config.json`.

**What is bound to the lock.** Visit series, `run.lock` of every folder but the catalogue, and every result file carry the sha256 of the lock. A step refuses series or tables of another lock, of none, or of the rehearsal. The values of `TABLE/catalogue` come from `gaia_source`, not from light curves, and are not bound to the lock: they outlive a new one. A new lock means all series again: step 1, with the same `CHAIN`, makes them anew instead of skipping them. It also needs a new table folder, to which only `TABLE/catalogue` and `TABLE/catalogue_manifest.tsv` may be copied; steps 3 to 9 refuse the old one and say so.

**Openings.** Every program writes one line per test file and process to `experiments/S1X/openings.csv` before it reads the first byte. The file is part of the repository and is committed after each run.

**Reveal.** `run_search.py reveal --table TABLE --files test --lock LOCK` asks for all that the open files need, except that the search is not the one named in the settings of step 6 and the expected number is the committed `experiments/S9/expected.json`, of all files that the lock names. The completeness of the test files, `experiments/S9/completeness_test.json` (command below), must be committed before: its role, the hashes of population table, search and settings, and the settings of the search must be those of the table that is opened, so that it cannot be computed after the number of selected stars is known. For the rehearsal the same holds with `experiments/S8/completeness_rehearsal.json` (role `s1`). For the test files it also carries out the final limit (`s9_limit.py limit --group test`) with made-up numbers of selected stars, so that whatever that step would refuse is refused before the opening; for this `experiments/S9/completeness_test_bootstrap.csv` and `experiments/S9/neighbours.json` must be committed as well. For the rehearsal the record is `TABLE/revealed.jsonl`.

The list is opened once. The opening is written to `experiments/S9/revealed.jsonl` and then to `TABLE/revealed.jsonl`, which `s6_completeness.py losses` reads; only then are the stars written to `TABLE/survivors.parquet` and printed. If the program stops in between, the same command completes the opening, with the same lock and the same files, as long as `survivors.parquet` is not there; both records then have a second line with `completion`. Every other call is refused, also if the record stands in any commit of a local or remote-tracking branch or of a tag but not on the disk, and if the history cannot be read or is not complete. **The record is committed and pushed at once**: the deletion of a record that was never committed cannot be detected. When the list is on the disk, the record in `experiments/S9/` gets a line with `finished` (after a stop just before it, the next start adds it); from then on every opening is refused, from another table folder too. A record whose last line was cut off stops every call: how to go on is then decided and written down (pre-registration, "If something fails"). Before the opening, `git fetch` brings the records of other copies.

**Completeness.** `s6_completeness.py run` follows step 7 and comes before the reveal. `OUT` is a folder of its own outside the repository.

| Files | Command |
|---|---|
| open files | `s6_completeness.py run --table TABLE --role open --out OUT --result experiments/S6/completeness_open.json` |
| rehearsal | `s6_completeness.py run --table TABLE --role s1 --lock LOCK --out OUT --result experiments/S8/completeness_rehearsal.json` |
| test files | `s6_completeness.py run --table TABLE --role test --lock LOCK --out OUT --result experiments/S9/completeness_test.json` |

`--role s1` without a lock is for a table of the development cells. A table made with a lock is taken with that lock only, and then only with the completeness settings that the settings of step 6 name (`--config`, default `experiments/S6/completeness.json`). Beside each result stand `.csv` and `_bootstrap.csv` of the same name; all three are committed. For open files, test files and the rehearsal the result does not tell how many dims are lost in stars with a run of their own, since this depends on the selected stars. After the reveal, and with the same code, `s6_completeness.py losses` with the same `--table`, `--role`, `--lock` and `--out` and another `--result FILE.csv` writes that part.

**Order.** The rehearsal can start only after steps 1 to 8 for the open files and after step 6 of the plan, since its lock needs their results:

1. steps 1 to 8 with the open files, `experiments/S5/expected.json` committed;
2. completeness of the open files, `experiments/S6/settings.json`;
3. a lock for the rehearsal, with `experiments/S5/config.json`, `experiments/S6/settings.json`, the two completeness files that it names, the pre-registration, and the settings that the chain reads (last item of the list above);
4. the rehearsal: steps 2 to 8, completeness (role `s1`), `reveal`. A change of code that it leads to comes before the next item, since steps 7 to 9 of the open files then have to be made with the new code. The hashes of the new results (`search_sha256`, `expected_sha256`) are then renewed in `experiments/S6/settings.json`, and a lock made before does not hold any more;
5. `experiments/S9/ending.json`, then step 9 with the open files, their inspection, `selected_open.json` and the limit for the open files;
6. `experiments/S9/lock.json`, and steps 1 to 9 with the test files.

**Rehearsal.** The validation cells of S1 run through steps 2 to 9 with `--chain` set to the chain of S1, a table folder of their own and the same kind of lock. The parts of the split are the only setting that is not that of the configuration; it is set in the code, and recorded in `run.lock`. The rehearsal writes nothing to `openings.csv`, since no test file is opened. If it leads to a change of code, a new lock is needed.

**In a session on another computer.** Needed are a clone of the repository with its history (the lock is compared with the commit it names and with `HEAD`), the reduced files, `CHAIN/m1` and the list of cut cells. Only steps 2 and 5 use the network, and only to the archive. The clone writes `openings.csv` for itself: it is copied to the output of the session at the end, also after a failure, and its new lines are appended to the file in the repository and committed. Results for `experiments/` come back the same way. `reveal` runs in the main copy of the repository only, after both are committed; in a clone its record would be lost with the session.

**Labels.** `t015_lookup.query` and `f1fetch.run_fetch` take `lock=` for the stars of test files. The requests go through `src/lastlightout/lockedarchive.py`, which records the opening before it asks.

A synthetic repository with one file of each kind goes through rehearsal, test run and every refusal in `tests/test_lockedrun.py`.

## Checks on S1

Population, statistic and random order are computed by the same code as in T022 and T015. The agreement below shows that nothing was changed on the way; it is no independent confirmation of those results. The rehearsal ran without the neighbour cut and without validation cells, so that both are tested on synthetic data and on the samples named below only.

- *Same series.* The computation with today's code, on one S1 file with the validation cells left out, returns the stored series of the development cells byte for byte (32,642 sources). One open extension file, the largest at hand, was computed as a smoke test; nothing was selected from it.
- *Same population.* The table of S1 is identical to that of T022, down to the hash of the file: 356,020 stars with RUWE, 377,569 with those without.
- *Same selection.* Without the neighbour cut the statistic selects the stars of T015 and T019: 11, 5, 4 and 3 at L >= 4, 5, 6 and 7, and 1, 0, 0 and 0 with the rule on faint visits (`run_search.py check-s1`, on a table made with `neighbour_cut.py table --not-applied`, which is refused for the extension).
- *Same background.* Expected number for the 356,020 stars: 0.26 (0.19-0.35), or 0.7 per million; T022 has 0.68 per million (0.19-1.26). In 14.2 million random orders of stars with fewer than two faint visits none was selected; the 95 % upper limit of their part is 0.09. With missing RUWE allowed: 0.42 (0.25-0.63) for 377,569 stars. Deciding comparable set: 0.11 (0.07-0.16) for 229,180 stars. All from the run with the orders of the configuration, `experiments/S5/expected_s1.json`.
- *Same neighbours.* For the 121 stars of T018 in nine S1 files (26 with a source within 5 arcsec) both flags are those of the separate search around each star. In 24 S1 files with 45,061 stars 14.1 % are cut and 24.7 % have a source within 5 arcsec (T018: 14.2 % and 28.9 % of 950 stars). The share depends on the field.
- *Noise widths.* `experiments/S5/noise_s1.json` (377,569 stars): the median width is 0.82 to 1.02 times the predicted error in the brightness classes, 0.94 to 0.98 by density and 0.90 to 0.97 by latitude; 127 of the 135 cells have 100 stars or more. The stored visits have steps of 0.12 mmag and more, so that ratios of `scatter_mag` are coarse for bright stars.
- *Several processes.* The files of steps 3 and 7 are identical with one and two processes, for four S1 files.

## Time and disk

Extrapolated from S1 on a computer that was also busy with other work; the extension has 5.2 times as many files and, with both parts of the split, about 7 times as many stars. One process.

| Step | Measured on S1 | 1,818 files | Peak memory | Disk |
|---|---|---|---|---|
| 1 series | 21-39 s per file | 11-20 h | 1.8 GB, largest file | 20 GB |
| 2 catalogue | 15-29 s per file, 2 requests | 8-15 h, 3,700 requests, 0.9 GB received | not measured | 0.6 GB |
| 3 stars | 0.7 s per file | 0.6 h | 0.6 GB | 1.0 GB |
| 4 table | 27 s | 3 min | about 1 GB (estimate) | 0.2 GB |
| 4a noise widths | 52 s | 6 min | not measured | below 0.1 MB |
| 5 neighbours | 16 s per file, four files in one query | 8 h, or up to 15 h when the archive often refuses; about 1,500 requests, 1.3 GB received | not measured | 0.1 GB |
| 6 table | 11 s | 1 min | 1.0 GB | 0.2 GB |
| 7 search | 0.3 s per file | 0.3 h | 1.3 GB | 0.2 GB |
| 8 expected | 2.2 s per file | 1.7 h | 1.0 GB | below 0.1 GB |

The memory of steps 6 to 8 was measured with the S1 tables repeated seven times. Steps 1 and 2 can run side by side as soon as `CHAIN/m1` is there. In all about 23 GB, and one to two days, most of it step 1 and the archive.
