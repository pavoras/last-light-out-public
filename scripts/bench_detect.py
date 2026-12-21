"""Benchmark of the S3 per-source detector kernels on synthetic product-V columns.

Synthetic data only (no archive access): Gaia-like irregular sampling (clusters of 1-4
visits a few days apart, clusters 25-70 d apart, 40-80 visits per source over <= 2000 d),
white noise at a magnitude-dependent error, quantised exactly as product V. Reports
microseconds per source and per visit, single- and multi-threaded, the split by detector,
peak resident memory, and a cross-check of the kernels against the numpy reference.

    py scripts/bench_detect.py --sources 1000000 --out bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def synth_v(n_src, seed=1, n_lo=40, n_hi=80):
    """Synthetic V columns (dict as accepted by ``detect.v_columns``) of pure noise."""
    rng = np.random.default_rng(seed)
    nv = rng.integers(n_lo, n_hi + 1, n_src)
    off = np.zeros(n_src + 1, np.int64)
    np.cumsum(nv, out=off[1:])
    N = int(off[-1])
    src = np.repeat(np.arange(n_src), nv)
    first = np.zeros(N, bool)
    first[off[:-1]] = True
    gap = np.where(rng.random(N) < 0.63, rng.uniform(25.0, 70.0, N), rng.uniform(2.5, 8.0, N))
    gap[first] = 0.0
    cs = np.cumsum(gap)
    rel = cs - np.repeat(cs[off[:-1]], nv)
    total = np.repeat(rel[off[1:] - 1], nv)
    span = np.repeat(rng.uniform(1700.0, 1990.0, n_src), nv)
    t = 1660.0 + np.repeat(rng.uniform(5.0, 40.0, n_src), nv) + rel * span / total
    t_q = np.rint((t - 1660.0) * 32.0).astype(np.uint16)
    gmag = rng.uniform(13.0, 20.5, n_src)
    sig = np.sqrt(0.002 ** 2 + (0.02 * 10 ** (0.4 * (gmag - 20.5))) ** 2)
    out = dict(off=off, t_q=t_q)
    ref = np.zeros((n_src, 3), np.int32)
    kk = np.zeros((n_src, 3), np.uint8)
    for b, (name, ename, mult, dm) in enumerate((("g_q", "eg_q", 1.0, 0.0),
                                                  ("bp_q", "ebp_q", 3.0, 0.4),
                                                  ("rp_q", "erp_q", 3.0, -0.6))):
        s = sig * mult
        k = np.minimum(16, np.floor(np.log2(16.0 / s))).astype(np.int64)
        kk[:, b] = k
        ref[:, b] = np.rint((gmag + dm) * 65536.0)
        e = np.clip(np.rint(12.0 * np.log2(s / 1e-5)), 0, 254).astype(np.uint8)
        q = np.rint(rng.standard_normal(N) * np.repeat(s * 2.0 ** k, nv))
        out[name] = np.clip(q, -32767, 32767).astype(np.int16)
        out[ename] = np.repeat(e, nv)
    absent = rng.random(N) < 0.05
    out["bp_q"][absent] = -32768
    out["ebp_q"][absent] = 255
    out["n_g"] = np.where(rng.random(N) < 0.02, 0x20, 0x02).astype(np.uint8)
    out["n_xp"] = np.full(N, 0x11, np.uint8)
    out["ref"] = ref
    out["k"] = kk
    return out


def synth_chunks(n_src, chunk=100_000):
    """``synth_v`` built in chunks (bounded temporaries) and concatenated."""
    parts = [synth_v(min(chunk, n_src - i), seed=1 + i // chunk) for i in range(0, n_src, chunk)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "off"}
    nv = np.concatenate([np.diff(p["off"]) for p in parts])
    out["off"] = np.zeros(n_src + 1, np.int64)
    np.cumsum(nv, out=out["off"][1:])
    return out


def _slice(v, n):
    m = int(v["off"][n])
    out = {k: (a[:m] if a.shape[0] == v["t_q"].shape[0] else a[:n]) for k, a in v.items()
           if k != "off"}
    out["off"] = v["off"][:n + 1]
    return out


def _time(fn, repeat=1):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=1_000_000)
    ap.add_argument("--single", type=int, default=200_000, help="sources of the 1-thread runs")
    ap.add_argument("--d-sources", type=int, default=100_000)
    ap.add_argument("--transits-per-visit", type=float, default=3.0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    import numba
    import psutil
    from lastlightout import detect as D, detect_kernels as K, detect_post as DP, detect_ref as R

    cfg = D.load_config()
    L, W, par = D.params(cfg)
    tab = D.sigma_table()
    nthr = numba.config.NUMBA_NUM_THREADS
    res = dict(numba=numba.__version__, numpy=np.__version__, threads=nthr,
               threading_layer=None, sources=a.sources)

    t0 = time.perf_counter()
    small = synth_v(2000, seed=7)
    D.run_v(small, 1.0, 0.0, cfg=cfg, sig_table=tab, noise_flag=0)
    fl = D.decode_v_float(small, tab)
    D.run_float(*fl, 1.0, 0.0, cfg=cfg, noise_flag=0)
    D.run_d(fl[0], fl[1], fl[2], fl[3], 1.0, 0.0, cfg=cfg, noise_flag=0)
    res["compile_or_cache_load_s"] = round(time.perf_counter() - t0, 2)
    res["threading_layer"] = numba.threading_layer()

    # cross-check against the numpy reference
    F, I = D.run_v(_slice(small, 100), 1.0, 0.0, cfg=cfg, sig_table=tab, noise_flag=0)
    worst = 0.0
    for s in range(100):
        sl = slice(fl[0][s], fl[0][s + 1])
        Fr, Ir = R.detect_source(fl[1][sl], fl[2][sl], fl[3][sl], 1.0, 0.0, L, W, par)
        cols = R.TIE_FREE_F
        assert np.array_equal(np.isnan(F[s, cols]), np.isnan(Fr[cols])), s
        worst = max(worst, float(np.nanmax(np.abs(F[s, cols] - Fr[cols]))))
    res["max_abs_diff_vs_numpy_reference"] = worst

    v = synth_chunks(a.sources)
    res["rss_after_data_gb"] = round(psutil.Process().memory_info().rss / 2 ** 30, 3)
    nvis = int(v["off"][-1])
    res["visits"] = nvis
    res["visits_per_source"] = round(nvis / a.sources, 2)
    c = D.v_columns(v)
    n = a.sources
    kap = np.ones((n, 3))
    cfl = np.zeros((n, 3))
    F = np.empty((n, K.NF))
    I = np.empty((n, K.NI), np.int32)
    e0 = np.empty(0)

    def run(nn, lengths, widths):
        m = int(c["off"][nn])
        K.detect_v(c["off"][:nn + 1], c["t_q"][:m], c["g_q"][:m], c["bp_q"][:m], c["rp_q"][:m],
                   c["eg_q"][:m], c["ebp_q"][:m], c["erp_q"][:m], c["n_g"][:m], c["n_xp"][:m],
                   c["ref"][:nn], c["k"][:nn], tab, kap[:nn], cfl[:nn], lengths, widths, par,
                   D._tables(cfg)[0], F[:nn], I[:nn])

    def report(label, nn, sec):
        m = int(c["off"][nn])
        res[label] = dict(sources=nn, seconds=round(sec, 3),
                          us_per_source=round(1e6 * sec / nn, 3),
                          us_per_visit=round(1e6 * sec / m, 4),
                          us_per_transit_row=round(1e6 * sec / (m * a.transits_per_visit), 4))

    ns = min(a.single, n)
    numba.set_num_threads(1)
    report("T1-T4+colour, 1 thread", ns, _time(lambda: run(ns, L, W)))
    report("  T1/T2 scan share (no T4), 1 thread", ns, _time(lambda: run(ns, L, e0)))
    report("  T4 share (no scan), 1 thread", ns, _time(lambda: run(ns, e0, W)))
    report("  prep+T3+E+/rho+colour only, 1 thread", ns, _time(lambda: run(ns, e0, e0)))
    numba.set_num_threads(nthr)
    report(f"T1-T4+colour, {nthr} threads", n, _time(lambda: run(n, L, W), repeat=2))
    res["scored_fraction"] = float((I[:, K.I_STATUS] & 1).mean())

    # D1-D3 on decoded floats of a subset
    nd = min(a.d_sources, n)
    fl = D.decode_v_float(_slice(v, nd), tab)
    Fd = np.empty((nd, DP.ND_F))
    Id = np.empty((nd, DP.ND_I), np.int32)
    dpar = np.array([cfg["min_visits"], cfg["d_min_outside"], cfg["d_min_outside_frac"],
                     cfg["d_scale_dof_per_visit"], cfg["d_scale_dof_prior"]],
                    np.float64)
    dcn, dmv = D._tables(cfg)
    dl = np.array(cfg["d_lengths_d"])
    one = np.ones(nd)
    zero = np.zeros(nd)

    def rund(nn):
        m = int(fl[0][nn])
        DP.d123_float(fl[0][:nn + 1], fl[1][:m], fl[2][:m], fl[3][:m], one[:nn], zero[:nn],
                      dl, dpar, dcn, dmv, Fd[:nn], Id[:nn])

    def reportd(label, nn, sec):
        m = int(fl[0][nn])
        res[label] = dict(sources=nn, seconds=round(sec, 3),
                          us_per_source=round(1e6 * sec / nn, 3),
                          us_per_visit=round(1e6 * sec / m, 4))

    nd1 = max(1, nd // 5)
    numba.set_num_threads(1)
    reportd("D1-D3, 1 thread", nd1, _time(lambda: rund(nd1)))
    numba.set_num_threads(nthr)
    reportd(f"D1-D3, {nthr} threads", nd, _time(lambda: rund(nd)))

    # D6 brute force
    rng = np.random.default_rng(3)
    ref = rng.random((cfg["d6"]["reference_size"], 16)).astype(np.float32)
    qq = rng.random((2000, 16)).astype(np.float32)
    out = np.empty(2000)
    DP.knn_kth(qq[:4], ref, cfg["d6"]["kth"], out[:4])      # compile outside the timing
    sec = _time(lambda: DP.knn_kth(qq, ref, cfg["d6"]["kth"], out))
    res[f"D6 brute force, {nthr} threads, 16 features, {ref.shape[0]} reference"] = dict(
        queries=2000, seconds=round(sec, 3), us_per_source=round(1e6 * sec / 2000, 1))

    p = psutil.Process()
    mi = p.memory_info()
    res["peak_rss_gb"] = round(getattr(mi, "peak_wset", mi.rss) / 2 ** 30, 3)
    res["v_columns_gb"] = round(sum(x.nbytes for x in c.values()) / 2 ** 30, 3)
    res["output_arrays_gb"] = round((F.nbytes + I.nbytes) / 2 ** 30, 3)
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
