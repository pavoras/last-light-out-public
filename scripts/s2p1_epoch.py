"""When are visits with many transits brighter? (ledger T007, exploratory)

  s2p1_epoch.py run     --strata draw.csv --lists DIR --shards DIR --out DIR [--cut-cells F]
  s2p1_epoch.py report  --out DIR

Reads the 15 S2P1 measurement files only. Per visit: residual in mmag of the visit flux
(G: unweighted mean, BP and RP: median) against the leave-one-out median of the source's
other visits. Histograms by band, G range, |beta| band, 30-day epoch bin and transit class.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2p1 as P  # noqa: E402
from lastlightout import kernels as K, s2p1 as S, testlock, vproduct as VP  # noqa: E402

EPOCH_D, N_EPOCH = 30.0, 80
CLASSES = ("1", "2", "3-4", ">=5")
HALF = 100                       # bins per sign, log spaced from 0.05 to 5000 mmag
EDGE = 0.05 * 10 ** np.linspace(0, 5, HALF)
EDGES = np.concatenate([[-np.inf], -EDGE[::-1], EDGE, [np.inf]])
SHAPE = (3, 8, 5, N_EPOCH, len(CLASSES), EDGES.size - 1)


@njit(cache=True)
def _fill(r0, end, nvis, start, group, beta, t, f, e, mask, t0, edges, H, clipped):
    size = max(1, nvis.max())
    fl, tv, cl = np.empty(size), np.empty(size), np.empty(size, np.int64)
    buf = np.empty(max(1, (end - r0).max()))
    v1 = 0
    for s in range(r0.size):
        v0 = v1
        v1 += nvis[s]
        if group[s] < 0:
            continue
        for b in range(3):
            bit = 1 if b == 0 else 2
            k = 0
            for j in range(v0, v1):
                stop = start[j + 1] if j + 1 < v1 else end[s]
                n, total = 0, 0.
                for u in range(start[j], stop):
                    if not (mask[u] & bit) and K._valid(f[b, u], e[b, u]):
                        buf[n] = f[b, u]
                        total += buf[n]
                        n += 1
                if n == 0:
                    continue
                if b:
                    K._isort(buf, n)
                    fl[k] = K._median_sorted(buf, n)
                else:
                    fl[k] = total / n
                tv[k] = t[start[j]]
                cl[k] = 0 if n == 1 else (1 if n == 2 else (2 if n <= 4 else 3))
                k += 1
            if k < S.MIN_VISITS_SOURCE:
                continue
            med = np.median(fl[:k])
            if med <= 0:
                continue
            d = S._residuals(fl[:k])
            for i in range(k):
                ep = int((tv[i] - t0) // EPOCH_D)
                if ep < 0 or ep >= N_EPOCH:
                    clipped[0] += 1
                    continue
                x = 1085.7362 * d[i] / med
                H[b, group[s], beta[s], ep, cl[i], np.searchsorted(edges, x) - 1] += 1


def histograms(rows, cfg, skip_cells=(), t0=None):
    VP.assert_open(rows.sid)
    rows = VP.sort_rows(rows)
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    cells, inv = np.unique(rows.sid[r0] >> 43, return_inverse=True)
    keep = (VP.cell_partition(cells, cfg["devval_salt"]) == 0) & ~np.isin(cells, list(skip_cells))
    H, clipped = np.zeros(SHAPE, np.uint32), np.zeros(1, np.int64)
    beta = VP.cell_beta_band(cells, cfg)[inv] if cells.size else np.zeros(0, np.int64)
    r0, r1, r1v, beta = (a[keep[inv]] for a in (r0, r1, r1v, beta))
    for sl, block, first, end in S._chunks(rows, r0, r1, r1v, 250_000):
        mask = VP.mask_flags(block, cfg)
        off, vis = VP.visits_of(first, end, block, mask, cfg)
        nv = np.diff(off)
        enc = VP.encode(off, vis)
        group = np.searchsorted(S.G_EDGES, enc["ref"][0] / 65536., side="right")
        group[enc["k"][0] == K.KABSENT] = -1
        start = np.empty(nv.sum(), np.int64)
        K.visit_starts(first, end, block.t, cfg["visit_gap_d"], cfg["visit_tmax_d"], nv, start)
        _fill(first, end, nv, start, group, beta[sl], block.t, block.f, block.e, mask,
              t0, EDGES, H, clipped)
    return H, {"dev_sources": int(r0.size), "visits_outside_epochs": int(clipped[0])}


def run(a):
    import pyarrow as pa
    from lastlightout import f3
    names, _ = P.lists(a.strata, a.lists)
    cfg = VP.load_config(P.CONFIG)
    cuts, _ = J.load_cut_cells(a.cut_cells)
    git = B.git_state(B.entry_of("s2p1_epoch.py"))
    if git["dirty"]:
        raise SystemExit("commit the current code first")
    a.out.mkdir(parents=True, exist_ok=True)
    for name in names["measure"]:
        testlock.require_open(name)
        dest = a.out / f"{Path(name).stem}.npz"
        path, sha = P.find_shard(a.shards, name)
        meta = {"input_sha256": sha, "code_sha256": git["code_sha256"]}
        if dest.exists():
            with np.load(dest) as z:
                if json.loads(str(z["meta"])) .items() >= meta.items():
                    continue
        with open(path, "rb") as f:
            res = f3.read_drop_holdout(f, columns=list(VP.INPUT_COLS))
        f3.check_no_holdout(res.kept)
        H, counts = histograms(VP.extract_rows(res.kept), cfg, cuts.get(name, []), a.t0)
        del res
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, H=H, meta=json.dumps({**meta, **counts}))
        tmp.replace(dest)
        print(dest.stem, counts, flush=True)


def quantile(h, q):
    c = np.cumsum(h, dtype=float)
    if c[-1] == 0:
        return None
    k = int(np.searchsorted(c, q * c[-1]))
    lo, hi = EDGES[k], EDGES[k + 1]
    if not np.isfinite(lo + hi):
        return None
    return float(lo + (hi - lo) * (q * c[-1] - (c[k - 1] if k else 0)) / h[k])


def report(a):
    """Median residual and count per cell, for cells with at least 300 visits."""
    files = sorted(p for p in a.out.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    for p in files:
        testlock.require_open(p)
    H = sum(np.load(p)["H"].astype(np.int64) for p in files)
    out = {"files": len(files), "epoch_days": EPOCH_D, "t0": a.t0, "classes": CLASSES,
           "g_ranges": S.G_LABELS, "cells": []}
    for i in np.argwhere(H.sum(axis=-1) >= 300):
        h = H[tuple(i)]
        out["cells"].append([*map(int, i), int(h.sum()), quantile(h, .5)])
    J.write_json_atomic(a.out / "report.json", out)
    print(len(files), "files", len(out["cells"]), "cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    for k in ("strata", "lists", "shards", "out"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--cut-cells", type=Path, default=J.DEFAULT_CUTS)
    ap.add_argument("--t0", type=float, default=1660.0, help="start of the first epoch bin, days")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)
