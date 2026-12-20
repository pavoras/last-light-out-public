"""F1 (T001) fetch: transit times and per-transit flags by DataLink, batches of 50.

Usage:  py scripts/f1_fetch.py SOURCES_PARQUET OUTDIR [--config ...] [--max-batches N]

Keeps only source_id, transit_id, g_obs_time, the *_flags columns and g_valid
(g_flux present and finite). Flux, magnitude and error columns are dropped in
memory before anything is written. Resumable: finished batches are skipped.
Ids of a batch that return no rows are requested once more (fetch.retry_batch_size
ids per call, 1 = singly); ids still without rows are recorded per batch as
no_epoch_rows in batches/batch_<k>.json. G validity is derived per response; with
recover.require_g_valid a response with rows but without g_flux stops the fetch (batch
left undone). Duplicate source ids in the list are an error. Prints progress counts only.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from lastlightout import archive              # noqa: E402
from lastlightout.f1fetch import run_fetch    # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sources")
    ap.add_argument("outdir")
    ap.add_argument("--config", default=os.path.join(REPO, "experiments", "T001", "config.json"))
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--allow-empty-batch", action="store_true",
                    help="accept a batch where no source returns rows (default: stop, batch undone)")
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = json.load(f)
    fc = cfg["fetch"]
    fetch = functools.partial(archive.datalink_epoch, timeout=fc["timeout_s"],
                              retries=fc["retries"], backoff=fc["backoff_s"],
                              min_interval=fc["min_interval_s"])
    run_fetch(a.sources, a.outdir, fetch_fn=fetch, batch_size=fc["batch_size"],
              max_batches=a.max_batches, allow_empty_batch=a.allow_empty_batch,
              retry_batch_size=fc.get("retry_batch_size", 1),
              require_g_valid=cfg["recover"]["require_g_valid"])


if __name__ == "__main__":
    main()
