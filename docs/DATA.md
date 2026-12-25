# Gaia DR4 data access: measured notes

All measurements: 2026-12-20, anonymous, one PC on a home connection, generic User-Agent, no account.
Probe scripts: `scripts/phase0/`. Raw probe responses and a per-download manifest (`MANIFEST.tsv`) are kept outside the repository. Manifest lines for a few early curl responses were written afterwards (their timestamps are the backfill time).

## 1. Release and products

- Gaia DR4 was released on 2026-12-02 (announced date; Gaia ESA Archive release notes v4.0 dated 2026-12-02, v4.0.1 on 2026-12-09). It covers about 5.5 years (66 months) of observations (25 July 2014 to 20 January 2020).
- Source: <https://www.cosmos.esa.int/web/gaia/dr4> (table last updated 2026-09-14; the page says one final description update is pending) and <https://www.cosmos.esa.int/web/gaia-users/archive/release-notes>.
- Products (record counts and sizes as stated on the DR4 page and in `_catalogue_sizes.txt`):

| Product | Records | Size | Route |
|---|---|---|---|
| gaia_source | 2,000,033,276 (measured) | 586 GB | TAP, bulk |
| all_source_photometry | 2,793,009,568 (measured) | 755 GB | TAP, bulk |
| epoch_photometry (G, BP, RP per transit) | 121,845,163,512 | 7.2 TB | DataLink, bulk (all files) |
| epoch_photometry_ccd | 121,845,163,512 | 23 TB | DataLink; bulk only for a golden sample (1.4 TB) or on request |
| epoch_astrometry | 129,625,750,708 | 62 TB | DataLink; bulk golden sample (3.6 TB) or on request |
| XP epoch spectra / RVS epoch spectra | 121 billion / 6.9 billion | 119 TB / 49 TB | DataLink; golden samples only in bulk |
| XP mean spectra / RVS mean spectra | 1.82 billion / 250 million | 22 TB / 1.8 TB | bulk |
| vari_* tables (over 20; e.g. vari_summary 137 GB, vari_epoch_flags 158 GB) | | | TAP, bulk |
| crowded_field_epoch_photometry | | 15 GB | bulk |

- Announced but not yet out: `cluster_members`, `cluster_means`, `epoch_photometry_time_delays` (marked "Expected in 2027"); known-issues list and some tools are to follow.
- Note: the DR4 page speaks of about 2.8 billion sources. This matches `all_source_photometry` (2.79 billion rows); `gaia_source` has 2.00 billion rows. In `all_source_photometry`, 817,377,583 rows have `in_gaia_source = false` and 1,975,631,985 have `true` (measured; they sum to the table total). The `true` count is 24.4 million below the gaia_source row count; the reason was not investigated.

## 2. DataLink

- Endpoint: `https://gea.esac.esa.int/data-server/datalink/links?ID=Gaia+DR4+<source_id>` (links table) and `https://gea.esac.esa.int/data-server/data?ID=Gaia+DR4+<source_id>[,...]&RETRIEVAL_TYPE=<type>&LINKING_PARAMETER=SOURCE_ID&FORMAT=<fmt>&DATA_STRUCTURE=<s>` (data).
- Retrieval types listed in the help page (21): EPOCH_PHOTOMETRY, EPOCH_PHOTOMETRY_CCD, EPOCH_PHOTOMETRY_CROWDED_FIELD, EPOCH_ASTROMETRY (and _BRIGHT, _CROWDED_FIELD), spectra, images, flags, MCMC_GSP_PHOT. Formats: votable (default), votable_plain, fits, csv, ecsv. Data structures: DATAMODEL_STANDARD (default), DATAMODEL_GAIA. Help: <https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products>.
- Stated limit (help page): 50 sources per call anonymous, 5000 registered. The page gives no rate limit. Not tested: a call with 51 sources.
- Measured:

| Call | Result |
|---|---|
| links, 1 source | 200, 92 s, 4 KB |
| EPOCH_PHOTOMETRY, 1 source, FORMAT=votable, DATAMODEL_GAIA | 200, 14 s, 21 KB (BINARY2, base64) |
| EPOCH_PHOTOMETRY, 50 sources, same | 200, 338 s, 828 KB (about 6.8 s and 16.6 KB per source) |
| EPOCH_PHOTOMETRY, FORMAT=csv (default structure) | HTTP 500, "getOutputStream() has already been called" (reproducible, 4 sources) |
| EPOCH_PHOTOMETRY, DATA_STRUCTURE=INDIVIDUAL | HTTP 500 ("INDIVIDUAL has been deprecated") |
| EPOCH_PHOTOMETRY_CCD, FORMAT=csv, 1 source | 200, 20 s, 65 KB (76 transit rows) |
| EPOCH_ASTROMETRY, FORMAT=csv, 1 source | 200, 24 s, 161 KB |

- A source without epoch data returned an empty (0 byte) response with CSV.
- 500 sources: not attempted, because 50 sources took 338 s.
- Consequence at the measured rate: 50 sources per call and about 7 s per source give roughly 500 sources per hour (single stream). DataLink is suitable for follow-up of hundreds of sources, not for surveys.

## 3. TAP / ADQL

- Endpoint: `https://gea.esac.esa.int/tap-server/tap` (sync, async; ADQL 2.0/2.1). Capabilities (read 2026-12-20): output limit default and hard 50,000 rows; execution duration default and hard 3600 s; retention 129,600 s; upload limit 100 MB. The release notes mention a one-minute timeout for anonymous users; this was not measured (the capabilities document does not state it).
- Measured sync queries (anonymous): `TOP 10` in 2.0 s; `COUNT(*)` over gaia_source 12 s; over all_source_photometry 11.5 s; `SUM` of two columns over 2.8 billion rows 17.6 s; a 50,000-row sample (1.3 MB) in 4.2 s. A request for `TOP 60000` returned exactly 50,000 rows (the row cap is enforced silently).
- Synchronous replies can be cut off without an error (2026-12-22, slow archive): three queries on random_index returned 8,193, 8,193 and 16,385 rows where about 20,000 were due. Row lists that matter come from asynchronous jobs and are checked against a separate COUNT(*) (`scripts/t014_count.py`).
- Async: an anonymous job was accepted (303 to a job URL), completed, result readable; its reported executionDuration was 60 s and it expires after about 2 days.
- Epoch tables are not queryable in TAP: `gaiadr4.epoch_photometry` gives "Unknown table". The TAP schema `gaiadr4` has 368 tables (column lists via `/tap/tables`). Per-source summary statistics for G, BP, RP are in `all_source_photometry` (110 columns, e.g. `phot_g_n_obs`, `phot_g_flux_standard_deviation`, Stetson index, harmonic amplitude, `phot_g_const_prob`); `gaia_source` (123 columns) has `phot_variable_flag`, `phot_variable_score`, `ruwe`, `random_index`.

## 4. Bulk files

- Listing: S3-style bucket `https://gaia-dr4.eu-1.cdn77-storage.com/?prefix=<prefix>&delimiter=/` (the page `https://cdn.gea.esac.esa.int/Gaia/` is a JavaScript front end for it). Files are served at `https://cdn.gea.esac.esa.int/Gaia/gdr4/...`. HEAD and range requests work anonymously.
- Top level `Gaia/gdr4/`: All-source, Astrophysical_parameters, Auxiliary, Bright_stars, Cross_match, Crowded_fields, Extra-galactic, GaiaSource, GaiaSourceWithRv, Golden_sample, Non-single_stars, Performance_verification, Photometry, Reference_frame, Science_Alerts, Simulation, Solar_system, Source_environment, Spectroscopy, SpuriousSignal, Variability; plus `_catalogue_sizes.txt` and `_citation.txt`.
- Products marked "(*)" in `_catalogue_sizes.txt` (epoch_photometry_ccd, epoch_astrometry, epoch_image, XP/RVS epoch spectra) are bulk-downloadable only on justified request to the Gaia Helpdesk; golden-sample subsets are in `Golden_sample/`. `epoch_photometry` has no such mark.
- Epoch photometry: `Gaia/gdr4/Photometry/EpochPhotometry/` with `_MD5SUM.txt`, `_data_file_sizes.txt` and `data/region=<id>/sector_NNN/EpochPhotometry_<region>_<sector>_<NNN>.parquet`.
  - From `_data_file_sizes.txt` (read, not downloaded): 33,470 files, 7.075 TB (SI) in total; 1788 regions (HEALPix tiles of level 12 in source_id terms, hierarchical; region names are strings such as `000`, `A0121`, `B333`); 3 sectors per region at most; file size min 95 kB, median 221 MB, max 245 MB; up to 79 files per region.
  - Columns (from the Parquet footer of one file): solution_id, source_id, transit_id, g_n_obs, g_obs_time, g_flux, g_flux_error, g_flux_over_error, g_mag, bp_obs_time, bp_flux, bp_flux_error, bp_flux_over_error, bp_mag, rp_obs_time, rp_flux, rp_flux_error, rp_flux_over_error, rp_mag, transit_acq_flags, transit_proc_flags, phot_ccd_proc_flags, xp_ccd_info_flags. One row per source and transit; the band values are arrays. Format: Parquet with embedded VOTable metadata (VOParquet). MD5 per file is in `_MD5SUM.txt`.
- Number of rows per file and the exact partitioning rule (which source_id range lies in which region) were not read (no Parquet reader installed; the documentation was not found).

## 5. Counts

- Sources in `all_source_photometry`: 2,793,009,568. With `phot_g_n_obs > 0`: 2,750,168,309 (measured). No `has_epoch_photometry` flag exists in gaia_source or all_source_photometry. Correction (2026-12-21): the bulk table `All-source/AllSourceFlags` has a column `has_epoch_photometry` (seen in the Parquet footer of one file); it was not searched for in TAP before. The number of sources with epoch photometry is therefore not measured directly; 2.75 billion is an upper-bound proxy.
- Epoch rows: 121,845,163,512, i.e. about 44 transit rows per source if all 2.75 billion sources have light curves (arithmetic, not measured).
- `phot_g_n_obs` counts CCD-level observations: its sum over the table is 1.002e12, i.e. 8.2 per transit. Distribution of `phot_g_n_obs` in a 50,000-source sample (random_index_as < 3e6; sample-based): 5%: 4, 25%: 25, median 343, 75%: 614, 95%: 900, 99%: 1201. Dividing by 8.2 gives approximate transits per source: median about 42, 25% about 3, 75% about 75, 95% about 110, 99% about 146. One checked source (n_obs 400) had 76 transit rows in the CCD product. Approximate.

## 6. Licence and citation

- Gaia data are under CC BY-NC 3.0 IGO (<https://www.cosmos.esa.int/web/gaia-users/license>; the page states "Gaia data are distributed under the CC BY-NC 3.0 IGO license"). Commercial use is referred to the ESA space science archive terms.
- ESA's terms for its science archives (<https://www.cosmos.esa.int/web/esdc/terms-and-conditions>, read 2026-12-25) name the same licence for all data and data products in them, so for DR4 too. They ask for a request to ESA before any use with a financial gain, and forbid implying an endorsement by ESA. Neither page treats derived tables separately; tables and figures derived here are released under the same licence, with the credit below and a note of what was changed.
- Credit for figures and tables: ESA/Gaia/DPAC. Acknowledgement asked for with DR4 (<https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/>, read 2026-12-25): "This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement."
- To cite: Gaia Collaboration et al. (2016b), The Gaia mission; Gaia Collaboration et al. (2026b), Gaia Data Release 4: content and properties; as appropriate the papers on validation and on the epoch photometry.
- Related paper found by search (not read): arXiv 2612.02808, "Gaia Data Release 4: The Gaia ESA archive".

## 7. Download speed

- One Range request of 150,000,000 bytes from `.../EpochPhotometry/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet` (file size 225,906,003 B): 8.1 s, 18.4 MB/s (147 Mbit/s), single stream, 2026-12-20. File deleted after the test; manifest line kept.
- At that rate the full epoch-photometry set (7.075 TB) takes about 4.4 days of continuous transfer; a single measurement, the rate varies with load.

## 8. Accounts

- Everything above worked without an account: TAP sync and async, DataLink (up to 50 sources), the bulk files.
- An account (not created) adds, per the help pages, 5000 sources per DataLink call instead of 50 (and a documented sequential-download recipe beyond that), user space and larger quotas. The current quota page could not be read (the URL tried returned 404); older FAQ figures (anonymous async 90 min and 3,000,000 rows; user space 20 GB output and 1 GB tables) predate DR4 and are not verified for DR4.

## Unverified

- Sync timeout for anonymous TAP queries; DataLink behaviour above 50 sources; current account quotas; DR4 citation wording; rows per Parquet file; exact count of sources with epoch photometry; whether the DataLink slowness (7 s per source) is typical or load dependent.

## Hosted notebook probe (2026-12-20)

One file of the bulk archive (`region=000/sector_001/EpochPhotometry_000_001_001.parquet`) read once from a hosted notebook (4 CPUs, 33.7 GB RAM, 20.9 GB persistent working disk, Python 3.13 with numpy 2.1, pandas 2.3, pyarrow 23, polars 1.35, astropy 7.2):
- HTTP 200, Last-Modified Tue, 24 Nov 2026 16:11:29 GMT, 225,906,003 bytes in 2.3 s (about 97 MB/s), sha256 `088a55e17347489cadd43d6fa55d9030d31619bdcbf564def8d1bd546582692c`.
- 3,750,039 rows (one per field-of-view transit) in 2 row groups; 205,745 distinct sources (about 18 transit rows per source in this file); 70,692 distinct HEALPix level-12 indices between 0 and 78,360.
- 23 columns: `solution_id, source_id, transit_id, g_n_obs, g_obs_time, g_flux, g_flux_error, g_flux_over_error, g_mag`, the same five per band for BP and RP (`*_obs_time, *_flux, *_flux_error, *_flux_over_error, *_mag`), `transit_acq_flags, transit_proc_flags` (int32), `phot_ccd_proc_flags, xp_ccd_info_flags` (lists of int32).
- At this rate, transferring the full 7.075 TB would take about 20 hours of pure download time; decode and reduction cost per transit row is still to be measured (F3).

## Flag bits of the epoch photometry (GDR4 documentation, release 1.0, read 2026-12-22)

Bit 0 is the least significant bit. Sources: `chap_datamodel/sec_dm_photometry/ssec_dm_epoch_photometry_ccd.html` and `ssec_dm_epoch_photometry.html` under https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/. Only the bits looked up so far:

- `phot_ccd_proc_flags`, 12 entries per transit (SM, AF1-AF9, BP, RP): 4 calibration replaced by a neighbouring one; 6 excluded from the mean source photometry by pre-filtering on flags; **7 rejected as an outlier when the mean source photometry was accumulated**; 12 crowding information available (BP, RP); 14 truncation or multiple gates (BP, RP).
- `transit_proc_flags`: 10 colour missing or dubious; 13 anomalously high samples in some windows.
- `transit_acq_flags`: 0 RP window truncated; 1 BP window truncated; 6 AF2-9 windows two-dimensional; 12 AF2-9 windows trimmed across scan; 13 always set.
- `xp_ccd_info_flags`: 0 numerical saturation; 1 hot column.

Bit 7 depends on the measured flux itself: a real short event can set it. It must not be used as a quality mask in a search for events.
