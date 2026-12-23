"""J2 (S2S3_impl job table): encode each shard of the M1 shard list with the frozen M1
config into V (source header + visits), the patch-epoch table D and the S2 accumulators
(H_s, H_w, P), per partition.

    py scripts/s2_j2.py [--results ...] [--m1 F:/LastLightOut/s2/m1] [--out F:/LastLightOut/s2/j2]
                        [--files-list ... | --no-files-check] [--partial] [--slice K/N]
                        [--cut-cells ... | --no-cut-cells] [--workers 3] [--allow-dirty]

Inputs: the verified M1 stamp (content hash, file hashes) and its frozen config (canonical
hash = the stamp's); the shards of the M1 list, found in ``--results`` with the sha256
M1 recorded (else refused); the cut list, whose hash must equal M1's. Each shard is read
once into memory, hashed, decoded from the same bytes through ``f3.read_drop_holdout``
(held-out rows dropped and counted), then ``f3.check_no_holdout`` (``encode_file`` asserts
again). Transit z of D uses kappa = 1 (the noise model comes after J2, from its H_s).

Outputs per shard and partition p (dev, val): ``<stem>.<p>.src.parquet``,
``<stem>.<p>.v.parquet``, ``<stem>.<p>.d.parquet`` and ``<stem>.<p>.s2acc.npz`` (merge_acc
input with format, key space, code, config, cut-list and input hashes), and the stamp
``<stem>.j2.json``. Validation files are never opened by M2.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
from lastlightout import testlock  # noqa: E402

FORMAT = "llo-s2-j2/1"
ACC_FORMAT = "llo-s2-j2acc/1"
SCRIPT = "s2_j2.py"
DEFAULT_OUT = B.DEFAULT_ROOT / "j2"
COUNT_KEYS = ("shard_rows", "held_out_rows_dropped", "open_rows", "sources_skipped_cells",
              "dev_sources", "val_sources", "dev_visits", "val_visits", "dev_d_records",
              "val_d_records")


def acc_name(stem: str, part: str) -> str:
    return f"{stem}.{part}.s2acc.npz"


def compute(job: dict) -> dict:
    import pyarrow as pa
    from lastlightout import sample, vproduct as VP
    lock = job.get("lock")
    w = job["want"]
    buf = sample.read(job["path"], lock=lock, retries=job.get("read_retries", 5),
                      backoff_s=job.get("read_backoff_s", 2.0))
    if hashlib.sha256(buf).hexdigest() != w["input_sha256"]:
        raise B.ChainError("shard sha256 differs from the M1 shard list")
    pa.set_cpu_count(max(1, int(os.environ.get("NUMBA_NUM_THREADS", "1"))))
    cfg = VP.load_config(job["config"])
    if VP.config_sha256(cfg) != w["config_sha256"]:
        raise B.ChainError("frozen config changed during the run")
    res = sample.decode_shard(buf, list(VP.INPUT_COLS), lock)
    del buf
    n_rows, n_held = res.n_rows, res.n_held_out
    rows = VP.extract_rows(res.kept)
    del res
    n_open = int(rows.n)
    fr = VP.encode_file(rows, cfg, skip_cells=job["cut_cells"])
    del rows
    stem = job["unit"]
    rec = job.get("record", {})
    counts = {"shard_rows": int(n_rows), "held_out_rows_dropped": int(n_held),
              "open_rows": n_open, "sources_skipped_cells": int(fr.stats["sources_skipped_cells"])}
    for p in VP.PARTS:
        for kind, cols in (("src", fr.header[p]), ("v", fr.visits[p]), ("d", fr.d[p])):
            VP._write_parquet(B.new_tmp(job, f"{stem}.{p}.{kind}.parquet"), cols)
        meta = {"format": ACC_FORMAT, "space": "s2acc", "part": p, "model": "none",
                "code_sha256": w["code_sha256"], "config_sha256": w["config_sha256"],
                "cut_cells_sha256": w["cut_cells_sha256"], "m1_sha256": w["m1_sha256"],
                "shard": stem, "input_sha256": w["input_sha256"],
                "commit": rec.get("commit"), "dirty": bool(rec.get("dirty"))}
        VP.save_npz_det(B.new_tmp(job, acc_name(stem, p)), fr.acc[p].arrays(), meta)
        counts[f"{p}_sources"] = int(fr.header[p]["source_id"].size)
        counts[f"{p}_visits"] = int(fr.visits[p]["t_q"].size)
        counts[f"{p}_d_records"] = int(fr.d[p]["cell"].size)
    return {"counts": counts}


def run(results=J.DEFAULT_RESULTS, m1=B.DEFAULT_ROOT / "m1", out=DEFAULT_OUT,
        cut_cells=J.DEFAULT_CUTS, *, no_cut_cells=False, files_list=J.DEFAULT_FILES,
        no_files_check=False, partial=False, slice_=(0, 1), allow_dirty=False, git_info=None,
        log=print, lock=None, **runner) -> dict:
    git = dict(git_info) if git_info is not None else B.git_state(B.entry_of(SCRIPT))
    B.check_dirty(git, False, allow_dirty, "J2")
    m1st, cfg_path = B.m1_lineage(m1, lock)
    testlock.settings(lock, None if no_cut_cells else cut_cells,
                      None if no_files_check else files_list)
    found, rep = J.discover(results, files_list, partial, no_files_check, lock)
    by = {s["name"]: s for s in found}
    cuts, cuts_sha = J.load_cut_cells(cut_cells, no_cut_cells)
    if cuts_sha != m1st["cut_cells_sha256"]:
        raise B.ChainError("J2: cut-cell list differs from the one M1 used")
    bad = sum(1 for s in m1st["shards"] if s["name"] not in by
              or by[s["name"]]["expected_sha256"] != s["input_sha256"])
    if bad:
        raise B.ChainError(f"J2: {bad} of {len(m1st['shards'])} M1 shards missing among the "
                           "results or with another sha256")
    k, n = slice_
    units = []
    for s in m1st["shards"]:
        if J.slice_of(s["name"], n) != k:
            continue
        stem = Path(s["name"]).stem
        want = {"format": FORMAT, "code_sha256": git["code_sha256"],
                "m1_sha256": m1st["content_sha256"], "config_sha256": m1st["frozen_config_sha256"],
                "cut_cells_sha256": cuts_sha, "input_sha256": s["input_sha256"], "shard": stem}
        job = {"compute": ("s2_j2", "compute"), "code_entry": B.entry_of(SCRIPT),
               "path": by[s["name"]]["path"], "config": str(cfg_path),
               "cut_cells": cuts.get(s["name"], [])}
        units.append({"name": stem, "stamp": B.stamp_name(stem, "J2"), "want": want, "job": job})
    return B.run_units("J2", units, out, slice_=slice_, git=git, log=log, lock=lock, count_keys=COUNT_KEYS,
                       manifest_extra={"m1_sha256": m1st["content_sha256"], "input_set": rep},
                       **runner)


def main() -> int:
    ap = argparse.ArgumentParser(description="J2: encode V, D and the S2 accumulators")
    B.common_args(ap)
    ap.add_argument("--m1", type=Path, default=B.DEFAULT_ROOT / "m1")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    try:
        slice_ = J.parse_slice(a.slice)
        fl = J.resolve_files_list(a.files_list, a.no_files_check)
        m = run(a.results, a.m1, a.out, a.cut_cells, no_cut_cells=a.no_cut_cells, files_list=fl,
                no_files_check=a.no_files_check, partial=a.partial, slice_=slice_,
                allow_dirty=a.allow_dirty, **B.runner_kw(a))
    except (ValueError, B.ChainError, J.DiscoveryError, J.CutListError, J.DirtyTreeError) as exc:
        print(f"J2 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
