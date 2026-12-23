"""Benchmark of the V construction and S2 accumulation on a synthetic archive-schema shard.

    py scripts/s2_bench.py gen  OUT_DIR [--n-sources 205000] [--rows-per-source 16.5] [--n-cells 10]
    py scripts/s2_bench.py run  OUT_DIR --threads N      (one measurement, prints JSON)
    py scripts/s2_bench.py all  OUT_DIR [--threads 1,8]  (gen if missing, then run per thread count)

``run`` reads the shard like a worker would (Parquet -> rows), encodes it (V, D, S2
accumulators), writes the outputs and runs J1 (transit statistics); it reports wall seconds
and microseconds per input row per stage, the peak resident memory of its own process,
and the bytes per visit and per source actually written. Each ``run`` is a fresh process,
so the peak includes reading the shard. Synthetic data only: nothing here reads archive files.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def peak_rss_bytes() -> int:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, "peak_wset"):
            return int(mi.peak_wset)
    except ImportError:
        pass
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def cmd_gen(out: Path, n_sources: int, rps: float, n_cells: int, seed: int) -> None:
    import pyarrow.parquet as pq
    from lastlightout import synth
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tbl = synth.make_table(n_sources=n_sources, rows_per_source=rps, n_cells=n_cells, seed=seed)
    pq.write_table(tbl, out / "synth.parquet", compression="zstd")
    print(json.dumps({"rows": tbl.num_rows, "gen_s": round(time.perf_counter() - t0, 1)}))


def cmd_run(out: Path, threads: int) -> dict:
    import numba
    import numpy as np
    import pyarrow.parquet as pq
    from lastlightout import s2noise, synth, vproduct as VP
    numba.set_num_threads(threads)
    cfg = VP.load_config()
    # compile (or load the cache) on a small table so that timings exclude JIT
    small = synth.make_table(n_sources=300, seed=99, n_cells=1)
    VP.encode_file(small, cfg)
    s2noise.transit_stats(small, cfg, s2noise.unit_model(cfg))
    base_rss = peak_rss_bytes()
    t0 = time.perf_counter()
    rows = VP.read_table_rows(out / "synth.parquet")
    t_read = time.perf_counter() - t0
    peaks = {"after_read": peak_rss_bytes()}
    tm: dict = {}
    t1 = time.perf_counter()
    res = VP.encode_file(rows, cfg, timers=tm)
    t_enc = time.perf_counter() - t1
    peaks["after_encode"] = peak_rss_bytes()
    t2 = time.perf_counter()
    info = VP.write_outputs(res, out / f"v_t{threads}", "synth", cfg)
    t_write = time.perf_counter() - t2
    t3 = time.perf_counter()
    st = s2noise.transit_stats(rows, cfg, s2noise.unit_model(cfg))
    t_j1 = time.perf_counter() - t3
    peaks["after_j1"] = peak_rss_bytes()
    R = rows.n
    nv = np.concatenate([res.header[p]["n_visits"] for p in VP.PARTS]).astype(np.int64)
    bytes_v = sum(info[p]["bytes_v"] for p in VP.PARTS)
    bytes_h = sum(info[p]["bytes_src"] for p in VP.PARTS)
    us = lambda s: round(1e6 * s / R, 3)  # noqa: E731
    return {
        "threads": threads, "rows": R, "sources": int(nv.size), "visits": int(nv.sum()),
        "visits_per_source": {"mean": round(float(nv.mean()), 2), "median": float(np.median(nv)),
                              "p10": float(np.percentile(nv, 10)), "p90": float(np.percentile(nv, 90))},
        "rows_per_source": round(R / nv.size, 2),
        "seconds": {"read_extract": round(t_read, 2), "encode_file": round(t_enc, 2),
                    "write": round(t_write, 2), "j1_transit_stats": round(t_j1, 2),
                    **{k: round(v, 2) for k, v in tm.items()}},
        "us_per_row": {"prep_sort_csr": us(tm.get("prep", 0)), "v_construction": us(tm.get("v", 0)),
                       "s2_accumulation_and_D": us(tm.get("s2", 0)), "encode_file_total": us(t_enc),
                       "read_extract": us(t_read), "j1_transit_stats": us(t_j1)},
        "peak_rss_mb": round(peak_rss_bytes() / 2**20, 1),
        "rss_before_read_mb": round(base_rss / 2**20, 1),
        "peak_rss_mb_by_stage": {k: round(v / 2**20, 1) for k, v in peaks.items()},
        "bytes": {"v_file": bytes_v, "src_file": bytes_h,
                  "per_visit_compressed": round(bytes_v / max(int(nv.sum()), 1), 2),
                  "per_source_header_compressed": round(bytes_h / max(nv.size, 1), 2),
                  "per_visit_raw": VP.VISIT_BYTES, "per_source_header_raw": VP.HEADER_BYTES,
                  "d_records": sum(info[p]["d_records"] for p in VP.PARTS),
                  "d_file": sum(info[p]["bytes_d"] for p in VP.PARTS)},
        "j1_visits": st["visits"],
        "cpu": os.cpu_count(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "run", "all"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-sources", type=int, default=205_000)
    ap.add_argument("--rows-per-source", type=float, default=16.5)
    ap.add_argument("--n-cells", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", default="1")
    a = ap.parse_args()
    if os.name == "nt":               # stay out of the way of other work on a desktop
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except (ImportError, OSError):
            pass
    if a.cmd == "gen":
        cmd_gen(a.out, a.n_sources, a.rows_per_source, a.n_cells, a.seed)
    elif a.cmd == "run":
        print(json.dumps(cmd_run(a.out, int(a.threads))))
    else:
        if not (a.out / "synth.parquet").exists():
            subprocess.run([sys.executable, __file__, "gen", str(a.out), "--n-sources", str(a.n_sources),
                            "--rows-per-source", str(a.rows_per_source), "--n-cells", str(a.n_cells),
                            "--seed", str(a.seed)], check=True)
        for t in a.threads.split(","):
            subprocess.run([sys.executable, __file__, "run", str(a.out), "--threads", t], check=True)


if __name__ == "__main__":
    main()
