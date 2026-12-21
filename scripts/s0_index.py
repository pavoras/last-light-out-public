"""S0 file index of the DR4 epoch-photometry bulk archive from Parquet footers only.

Usage:
  py scripts/s0_index.py OUTDIR --pilot          # 20 files spread over regions
  py scripts/s0_index.py OUTDIR                  # all files (resumable)

OUTDIR must hold raw/_data_file_sizes.txt and raw/_MD5SUM.txt (downloaded with a
manifest beforehand). Records are appended to OUTDIR/records.jsonl as they arrive, so an
interrupted run continues where it stopped; failures go to OUTDIR/failures.jsonl and are
retried on the next run. At the end the index is written as Parquet with a CSV summary
and a manifest of the outputs.

Only the footer of each file is requested (range requests on the file tail); data pages
are never read. Hold-out membership appears only as counts; no cell id is printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from lastlightout import s0index as S                       # noqa: E402
from lastlightout.archive import write_manifest_line         # noqa: E402

KNOWN = "data/region=000/sector_001/EpochPhotometry_000_001_001.parquet"
log = logging.getLogger("s0_index")


def pilot_selection(paths: list[str], n: int = 20) -> list[str]:
    """KNOWN plus files spread evenly over the region list (deterministic)."""
    regions = sorted({S.parse_path(p)[0] for p in paths})
    by_region = {}
    for p in sorted(paths):
        by_region.setdefault(S.parse_path(p)[0], []).append(p)
    out = [KNOWN] if KNOWN in paths else []
    step = len(regions) / (n - len(out))
    i = 0
    while len(out) < n and i < len(regions):
        files = by_region[regions[int(i * step) % len(regions)]]
        p = files[(i * 7) % len(files)]          # vary the position inside the region
        if p not in out:
            out.append(p)
        i += 1
    return out


def finalize(outdir: str, prefix: str, recs: list[dict], sizes: dict, md5s: dict,
             counter: S.HeldOutCounter, run_s: float, n_failed: int) -> dict:
    import pyarrow.parquet as pq
    chk = S.boundary_checks(recs, sizes, md5s)
    merged = chk.pop("_merged_spans")
    chk["files_failed"] = n_failed
    chk["files_stats_missing"] = sum(1 for r in recs if not r["stats_ok"])
    chk["heldout_cells_sum_over_files"] = sum(r["n_heldout_cells"] for r in recs)
    chk["heldout_cells_distinct_in_spans"] = S.heldout_in_spans(merged, counter)
    chk["files_with_heldout_cells"] = sum(1 for r in recs if r["n_heldout_cells"] > 0)
    chk["files_without_heldout_cells"] = sum(1 for r in recs if r["n_heldout_cells"] == 0)
    chk["files_all_cells_heldout"] = sum(
        1 for r in recs if r["n_cells"] > 0 and r["n_heldout_cells"] == r["n_cells"])
    chk["heldout_cells_total_sky"] = counter.total
    chk["requests_total"] = sum(r.get("n_requests", 0) for r in recs)
    chk["run_seconds"] = round(run_s, 1)

    idx_path = os.path.join(outdir, f"{prefix}index.parquet")
    pq.write_table(S.records_to_table(recs), idx_path, compression="zstd")
    sum_path = os.path.join(outdir, f"{prefix}summary.csv")
    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in chk.items():
            w.writerow([k, v])
    reg_path = os.path.join(outdir, f"{prefix}regions.csv")
    regs = {}
    for r in recs:
        d = regs.setdefault(r["region"], {"files": 0, "rows": 0, "bytes": 0, "sectors": set()})
        d["files"] += 1
        d["rows"] += r["num_rows"]
        d["bytes"] += r["bytes"]
        d["sectors"].add(r["sector"])
    with open(reg_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["region", "healpix_level", "files", "sectors", "rows", "bytes"])
        for reg in sorted(regs):
            d = regs[reg]
            w.writerow([reg, S.region_pixel(reg)[0], d["files"], len(d["sectors"]),
                        d["rows"], d["bytes"]])
    man = os.path.join(outdir, "outputs_manifest.tsv")
    for p in (idx_path, sum_path, reg_path):
        with open(p, "rb") as f:
            write_manifest_line(man, p, f.read())
    for k, v in chk.items():
        log.info("check %s = %s", k, v)
    return chk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--guess", type=int, default=65536, help="tail bytes of the first request")
    ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    if a.workers > 4:
        ap.error("at most 4 concurrent connections")

    handlers = [logging.StreamHandler(sys.stdout)]
    if a.log:
        handlers.append(logging.FileHandler(a.log, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)

    raw = os.path.join(a.outdir, "raw")
    with open(os.path.join(raw, "_data_file_sizes.txt"), encoding="utf-8") as f:
        sizes = S.parse_sizes(f.read())
    with open(os.path.join(raw, "_MD5SUM.txt"), encoding="utf-8") as f:
        md5s = S.parse_md5(f.read())
    for p in sizes:
        S.parse_path(p)                       # every path must follow the scheme
    paths = sorted(sizes)
    todo_set = pilot_selection(paths) if a.pilot else paths
    prefix = "pilot_" if a.pilot else ""

    jsonl = os.path.join(a.outdir, "records.jsonl")
    fail_path = os.path.join(a.outdir, "failures.jsonl")
    done = S.load_records(jsonl)
    todo = [p for p in todo_set if p not in done]
    log.info("files selected %d, already indexed %d, to do %d, workers %d, guess %d",
             len(todo_set), len(todo_set) - len(todo), len(todo), a.workers, a.guess)
    counter = S.HeldOutCounter()

    lock = threading.Lock()
    failures = {}
    t0 = time.monotonic()
    last = [t0]
    n_ok = 0
    with open(jsonl, "a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(S.index_one, p, sizes[p], md5s.get(p), counter, a.guess): p
                for p in todo}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:                      # recorded, retried next run
                failures[p] = f"{type(e).__name__}: {e}"
                with open(fail_path, "a", encoding="utf-8") as ff:
                    ff.write(json.dumps({"path": p, "error": failures[p],
                                         "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
                log.info("FAILED %s: %s", p, failures[p])
                continue
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
                done[p] = rec
                n_ok += 1
            if a.pilot:
                log.info("pilot %s rows=%d rg=%d footer=%dB req=%d %.2fs stats=%s",
                         p, rec["num_rows"], rec["num_row_groups"], rec["footer_bytes"],
                         rec["n_requests"], rec["fetch_s"], rec["stats_ok"])
            now = time.monotonic()
            if now - last[0] >= 60 or n_ok + len(failures) == len(todo):
                last[0] = now
                k = n_ok + len(failures)
                rate = k / (now - t0)
                eta = (len(todo) - k) / rate if rate > 0 else float("nan")
                log.info("progress %d/%d done, %d failed, %.1f files/s, ETA %.0f min",
                         k, len(todo), len(failures), rate, eta / 60)
    run_s = time.monotonic() - t0
    recs = [done[p] for p in todo_set if p in done]
    missing = len(todo_set) - len(recs)
    log.info("indexed %d of %d selected files, %d failed this run, %.1f s",
             len(recs), len(todo_set), len(failures), run_s)
    if a.pilot:
        fb = [r["footer_bytes"] for r in recs]
        ts = [r["fetch_s"] for r in recs]
        if fb:
            log.info("pilot footer bytes min/median/max %d/%d/%d; fetch s min/median/max %.2f/%.2f/%.2f",
                     min(fb), sorted(fb)[len(fb) // 2], max(fb),
                     min(ts), sorted(ts)[len(ts) // 2], max(ts))
        if any(not r["stats_ok"] for r in recs):
            log.info("STOP: source_id statistics missing in %d pilot files",
                     sum(1 for r in recs if not r["stats_ok"]))
    finalize(a.outdir, prefix, recs, sizes, md5s, counter, run_s, missing)
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
