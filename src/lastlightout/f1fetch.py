"""F1 (T001) epoch-time fetch loop: DataLink batches of <=50, reduced in memory.

Raw responses are never written to disk; only the reduced per-batch Parquet
(times, flags, g_valid) and a manifest line (sha256 of the raw bytes) are.
Resumable: a batch whose Parquet exists is skipped.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import archive
from .epoch import VALID_COL, assert_no_photometry, dumps_meta, reduce_votable
from .f1select import source_list_sha256
from .holdout import is_held_out


def batch_path(outdir: str, k: int) -> str:
    return os.path.join(outdir, "batches", f"batch_{k:05d}.parquet")


def received_columns(meta: dict) -> list[str]:
    """Column names (names only, no values) of all tables in one DataLink response."""
    return sorted({c for t in meta.get("tables", []) for c in t.get("columns", [])})


def update_meta(meta_p: str, meta: dict, cols: list[str]) -> None:
    """votable_meta.json: FIELD metadata of the first non-empty response, plus the union
    of column names received over all batches (``columns_received``)."""
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            old = json.load(f)
        union = sorted(set(old.get("columns_received", [])) | set(cols))
        if not old.get("tables") and meta.get("tables"):
            old = dict(meta)
        if union == old.get("columns_received"):
            return
        old["columns_received"] = union
        new = old
    else:
        new = dict(meta, columns_received=cols)
    tmp = meta_p + ".tmp"
    with open(tmp, "w") as f:
        f.write(dumps_meta(new))
    os.replace(tmp, meta_p)


def load_ids(sources_parquet: str) -> np.ndarray:
    ids = pd.read_parquet(sources_parquet, columns=["source_id"])["source_id"].to_numpy(np.int64)
    return np.unique(ids)                      # sorted, unique


def run_fetch(sources_parquet: str, outdir: str, fetch_fn=None, manifest_path: str | None = None,
              batch_size: int = 50, max_batches: int | None = None, log=print,
              allow_empty_batch: bool = False) -> dict:
    """fetch_fn(list_of_ids) -> archive.Response (content bytes, url, headers).

    A batch for which no requested source returns rows raises (and stays undone) unless
    allow_empty_batch: an empty answer for all ids is more likely a service fault than data.
    """
    if batch_size > archive.DATALINK_MAX_IDS:
        raise ValueError("anonymous DataLink takes at most 50 ids per call")
    fetch_fn = fetch_fn or archive.datalink_epoch
    manifest_path = manifest_path or os.path.join(outdir, "MANIFEST.tsv")
    ids = load_ids(sources_parquet)
    if is_held_out(ids).any():
        raise RuntimeError("source list contains held-out sources; refusing to fetch")
    sha = source_list_sha256(ids)
    os.makedirs(os.path.join(outdir, "batches"), exist_ok=True)
    plan_p = os.path.join(outdir, "plan.json")
    plan = dict(source_list_sha256=sha, n_sources=int(len(ids)), batch_size=batch_size)
    if os.path.exists(plan_p):
        with open(plan_p) as f:
            old = json.load(f)
        if old != plan:
            raise RuntimeError("existing fetch plan in OUTDIR differs from this source list/batch size")
    else:
        with open(plan_p, "w") as f:
            json.dump(plan, f, indent=2)
    batches = [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]
    meta_p = os.path.join(outdir, "votable_meta.json")
    stats = dict(n_batches=len(batches), done_before=0, fetched=0, rows=0, sources_with_rows=0,
                 sources_without_rows=0, unexpected_ids=0)
    for k, b in enumerate(batches):
        p = batch_path(outdir, k)
        if os.path.exists(p):
            stats["done_before"] += 1
            continue
        if max_batches is not None and stats["fetched"] >= max_batches:
            break
        resp = fetch_fn([int(x) for x in b])
        df, meta = reduce_votable(resp.content)          # fluxes dropped here, in memory
        n_unexp = int((~df["source_id"].isin(b)).sum()) if len(df) else 0
        if n_unexp:
            df = df[df["source_id"].isin(b)]
        if len(df) == 0 and not allow_empty_batch:
            raise RuntimeError(f"batch {k + 1}: no rows for any of {len(b)} sources "
                               f"({len(resp.content)} bytes received); batch left undone")
        assert_no_photometry(df)
        tmp = p + ".tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, p)
        archive.record(resp, manifest_path)
        cols = received_columns(meta)
        update_meta(meta_p, meta, cols)
        with open(os.path.join(outdir, "batches", f"batch_{k:05d}.json"), "w") as f:
            json.dump(dict(layout=meta.get("layout"), n_ids=int(len(b)), rows=int(len(df)),
                           sources_with_rows=int(df["source_id"].nunique()) if len(df) else 0,
                           unexpected_rows_dropped=n_unexp, columns_received=cols,
                           g_valid_present=VALID_COL in df.columns), f)
        n_with = int(df["source_id"].nunique()) if len(df) else 0
        stats["fetched"] += 1
        stats["rows"] += int(len(df))
        stats["sources_with_rows"] += n_with
        stats["sources_without_rows"] += int(len(b)) - n_with
        stats["unexpected_ids"] += n_unexp
        log(f"batch {k + 1}/{len(batches)}: rows {len(df)}, sources with rows {n_with}/{len(b)}, "
            f"layout {meta.get('layout')}")
    done = sum(os.path.exists(batch_path(outdir, k)) for k in range(len(batches)))
    stats["done_total"] = done
    log(f"done {done}/{len(batches)} batches (skipped {stats['done_before']} already done, "
        f"fetched {stats['fetched']} now)")
    return stats
