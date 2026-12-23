"""F1 (T001) epoch-time fetch loop: DataLink batches of <=50, reduced in memory.

Raw responses are never written to disk; only the reduced per-batch Parquet
(times, flags, g_valid) and a manifest line (sha256 of the raw bytes) are.
Resumable: a batch whose Parquet exists is skipped.
"""
from __future__ import annotations

import json
import os
from functools import partial

import numpy as np
import pandas as pd

from . import archive, testlock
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


def duplicate_ids(ids) -> list[int]:
    """Ids that occur more than once (sorted)."""
    u, c = np.unique(np.asarray(ids, dtype=np.int64), return_counts=True)
    return [int(x) for x in u[c > 1]]


def duplicate_transits(df: pd.DataFrame) -> int:
    """Number of rows repeating a (source_id, transit_id) pair already present (rows
    without a transit_id are not compared)."""
    if not len(df) or "transit_id" not in df.columns:
        return 0
    d = df[df["transit_id"].notna()]
    return int(d.duplicated(subset=["source_id", "transit_id"]).sum())


def load_ids(sources_parquet: str) -> np.ndarray:
    """Sorted source ids of the list; a duplicate id is an error (it would be fetched
    once but counted twice downstream)."""
    ids = pd.read_parquet(sources_parquet, columns=["source_id"])["source_id"].to_numpy(np.int64)
    dup = duplicate_ids(ids)
    if dup:
        raise RuntimeError(f"source list has {len(dup)} duplicate source ids (e.g. {dup[:3]}); "
                           f"refusing to fetch")
    return np.sort(ids)


def _fetch_reduced(fetch_fn, ids, require_g_valid: bool = True,
                   where: str = "") -> tuple[pd.DataFrame, dict, int, object]:
    """One DataLink call, reduced in memory; rows for ids not requested are dropped.
    g_valid is derived here, per response, before any concatenation: a response with
    rows but without g_flux (no g_valid column) raises if require_g_valid, and a
    g_valid with missing values always raises.
    Returns (df, meta, n_unexpected_rows, response)."""
    resp = fetch_fn([int(x) for x in ids])
    df, meta = reduce_votable(resp.content)          # fluxes dropped here, in memory
    if len(df) and VALID_COL not in df.columns and require_g_valid:
        raise RuntimeError(f"{where}: response has {len(df)} rows but no g_flux column, so G "
                           f"validity is unknown; batch left undone (columns received: "
                           f"{received_columns(meta)})")
    if VALID_COL in df.columns and df[VALID_COL].isna().any():
        raise RuntimeError(f"{where}: g_valid missing for {int(df[VALID_COL].isna().sum())} rows; "
                           f"batch left undone")
    n_unexp = int((~df["source_id"].isin(ids)).sum()) if len(df) else 0
    if n_unexp:
        df = df[df["source_id"].isin(ids)]
    return df, meta, n_unexp, resp


def ids_without_rows(ids, df) -> list[int]:
    have = set(df["source_id"].astype("int64").tolist()) if len(df) else set()
    return [int(x) for x in ids if int(x) not in have]


def run_fetch(sources_parquet: str, outdir: str, fetch_fn=None, manifest_path: str | None = None,
              batch_size: int = 50, max_batches: int | None = None, log=print,
              allow_empty_batch: bool = False, retry_batch_size: int = 1,
              require_g_valid: bool = True, lock=None) -> dict:
    """fetch_fn(list_of_ids) -> archive.Response (content bytes, url, headers).

    A batch for which no requested source returns rows raises (and stays undone) unless
    allow_empty_batch: an empty answer for all ids is more likely a service fault than data.

    Per-id completeness: ids of a batch that return no rows are requested once more in
    calls of ``retry_batch_size`` ids (1 = singly). Ids still without rows are recorded
    in the batch record (batch_<k>.json, key ``no_epoch_rows``) together with the ids
    retried and those recovered by the retry. The batch record is written before the
    batch Parquet (whose presence marks the batch done), so a done batch always has it.

    G validity (g_valid) is derived per response. With require_g_valid every response
    with rows must carry g_flux; in any case the responses of one batch must agree on
    whether g_valid is present, so the concatenated batch never has missing values.
    Duplicate source ids in the list and duplicate (source_id, transit_id) rows in a
    batch are errors (batch left undone). ``lock``: committed lock, for sources of test files.
    """
    if batch_size > archive.DATALINK_MAX_IDS:
        raise ValueError("anonymous DataLink takes at most 50 ids per call")
    if not 1 <= retry_batch_size <= archive.DATALINK_MAX_IDS:
        raise ValueError("retry_batch_size must be 1..50")
    if fetch_fn is None and lock is None:
        fetch_fn = archive.datalink_epoch
    elif fetch_fn is None:
        from . import lockedarchive
        fetch_fn = partial(lockedarchive.datalink_epoch, lock=lock)
    manifest_path = manifest_path or os.path.join(outdir, "MANIFEST.tsv")
    ids = load_ids(sources_parquet)
    if is_held_out(ids).any():
        raise RuntimeError("source list contains held-out sources; refusing to fetch")
    testlock.require_open_ids(ids, lock)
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
                 sources_without_rows=0, unexpected_ids=0, retried=0, recovered_on_retry=0,
                 retry_calls=0)
    for k, b in enumerate(batches):
        p = batch_path(outdir, k)
        if os.path.exists(p):
            stats["done_before"] += 1
            continue
        if max_batches is not None and stats["fetched"] >= max_batches:
            break
        df, meta, n_unexp, resp = _fetch_reduced(fetch_fn, b, require_g_valid,
                                                 f"batch {k + 1} (call 1)")
        if len(df) == 0 and not allow_empty_batch:
            raise RuntimeError(f"batch {k + 1}: no rows for any of {len(b)} sources "
                               f"({len(resp.content)} bytes received); batch left undone")
        responses, metas, frames = [resp], [meta], [df]
        empty_first = ids_without_rows(b, df)
        for i in range(0, len(empty_first), retry_batch_size):   # per-id retry
            sub = empty_first[i:i + retry_batch_size]
            d2, m2, u2, r2 = _fetch_reduced(fetch_fn, sub, require_g_valid,
                                            f"batch {k + 1} (retry call {len(responses)})")
            responses.append(r2)
            metas.append(m2)
            frames.append(d2)
            n_unexp += u2
        nonempty = [f for f in frames if len(f)]
        if len({VALID_COL in f.columns for f in nonempty}) > 1:
            raise RuntimeError(f"batch {k + 1}: some responses carry g_flux and some do not; G "
                               f"validity would be missing for part of the rows; batch left undone")
        df = pd.concat(nonempty, ignore_index=True) if len(nonempty) > 1 else (nonempty[0] if nonempty else df)
        if VALID_COL in df.columns and df[VALID_COL].isna().any():     # excluded by the checks above
            raise AssertionError(f"batch {k + 1}: g_valid has missing values after concatenation")
        n_dup = duplicate_transits(df)
        if n_dup:
            raise RuntimeError(f"batch {k + 1}: {n_dup} duplicate (source_id, transit_id) rows; "
                               f"batch left undone")
        no_rows = ids_without_rows(b, df)
        recovered = sorted(set(empty_first) - set(no_rows))
        assert_no_photometry(df)
        cols = sorted({c for m in metas for c in received_columns(m)})
        layouts = sorted({m.get("layout") for m in metas if m.get("layout") not in (None, "empty")})
        rec = dict(layout=",".join(layouts) or "empty", n_ids=int(len(b)), rows=int(len(df)),
                   sources_with_rows=int(df["source_id"].nunique()) if len(df) else 0,
                   unexpected_rows_dropped=n_unexp, columns_received=cols,
                   g_valid_present=VALID_COL in df.columns,
                   retry_batch_size=int(retry_batch_size), retry_calls=len(responses) - 1,
                   retried=[int(x) for x in empty_first], recovered_on_retry=recovered,
                   no_epoch_rows=no_rows)
        rec_p = os.path.join(outdir, "batches", f"batch_{k:05d}.json")
        with open(rec_p + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(rec_p + ".tmp", rec_p)              # record first, then the done marker
        tmp = p + ".tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, p)
        for r_, m_ in zip(responses, metas):
            archive.record(r_, manifest_path)
            update_meta(meta_p, m_, received_columns(m_))
        n_with = rec["sources_with_rows"]
        stats["fetched"] += 1
        stats["rows"] += int(len(df))
        stats["sources_with_rows"] += n_with
        stats["sources_without_rows"] += len(no_rows)
        stats["unexpected_ids"] += n_unexp
        stats["retried"] += len(empty_first)
        stats["recovered_on_retry"] += len(recovered)
        stats["retry_calls"] += len(responses) - 1
        log(f"batch {k + 1}/{len(batches)}: rows {len(df)}, sources with rows {n_with}/{len(b)} "
            f"(retried {len(empty_first)}, recovered {len(recovered)}, no epoch rows {len(no_rows)}), "
            f"layout {rec['layout']}")
    done = sum(os.path.exists(batch_path(outdir, k)) for k in range(len(batches)))
    stats["done_total"] = done
    log(f"done {done}/{len(batches)} batches (skipped {stats['done_before']} already done, "
        f"fetched {stats['fetched']} now); ids without epoch rows after retry this run: "
        f"{stats['sources_without_rows']}")
    return stats
