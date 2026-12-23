"""T023: repaired labels and completeness on population stars not used before.

    py scripts/t023_labels.py draw       [--table DIR] [--out DIR]
    py scripts/t023_labels.py neighbours [--out DIR]
    py scripts/t023_labels.py extract    --chain DIR [--out DIR]
    py scripts/t023_labels.py run        [--out DIR] [--result DIR]

draw        stars from the population table of T022 (``--table``, read only), with their visit series
neighbours  catalogue sources around them, as in T018, through ``archive.tap_sync``; every reply is compared with a count
extract     BP and RP visits and the numbers of the reference stars, as in T021
run         first the stars of T016: recovered dims and the old labels must be those of T016 and T021. Then the same
            on the new stars, with the conditions of the ledger, and the completeness of T020. Counts only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
import t018_neighbours as N  # noqa: E402
import t019_rules as R  # noqa: E402
import t020_gauss as G  # noqa: E402
import t021_vetoes as Y  # noqa: E402
from lastlightout import archive, holdout, sample, t013 as U, t016 as W, t021 as Z, t023 as V  # noqa: E402

STEP, FORMAT = "T023", "llo-t023/1"
CONFIG = ROOT / "experiments" / "T023" / "config.json"
COUNTS22 = ROOT / "experiments" / "T022" / "population.json"
DEFAULT_OUT, TABLE = X.DEFAULT_OUT.parent / "T023", X.DEFAULT_OUT.parent / "T022"
ENTRY = B.entry_of("t023_labels.py", *(Path(p).name for p in (*Y.ENTRY, *G.ENTRY)), "t018_neighbours.py", "t014_count.py")
LABELS = [*(f"{k}_{d}" for k in ("colour_mean", "colour_median", "colour_typical") for d in ("grey", "dust", "jump")), "shared_median", "shared_level",
          "no_band_visit", "no_bound"]


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def start(out, allow_dirty, create=False):
    Q.outside_repo(out)
    git, cfg = B.git_state(ENTRY), load_config()
    B.check_dirty(git, False, allow_dirty, STEP)
    P.lock(out, {"format": FORMAT, **{k: cfg[k] for k in ("seed", "n_draw", "neighbour_cut")},
                 "stars_sha256": sample.doc(COUNTS22, total=True)["stars_sha256"], "t013_config_sha256": P.json_sha(Q.CONFIG)}, create=create)
    return git, cfg


# ------------------------------------------------------------------ stars
def chosen(d, used, cfg):
    """Rows of the drawn stars: RUWE given, not in ``used``, smallest hashes."""
    d = d[d.ruwe_given & (d.ruwe < 1.4) & ~d.source_id.isin(used)]
    u = W.hashes(cfg["seed"], d.source_id.to_numpy())
    return d.iloc[np.argsort(u)[:cfg["n_draw"]]].sort_values("source_id").reset_index(drop=True)


def draw(table, out, *, allow_dirty=False, log=print):
    import pyarrow as pa
    import pyarrow.compute as pc
    _, cfg = start(out, allow_dirty, True)
    if X.sha(Path(table) / "stars.parquet") != sample.doc(COUNTS22, total=True)["stars_sha256"]:
        raise B.ChainError("not the population table of T022")
    old = X.load_hosts(X.DEFAULT_OUT, X.DEFAULT_RESULT, X.load_config())
    used = old["rows"].source_id[old["first"]]
    d = chosen(sample.table(Path(table) / "stars.parquet", total=True).to_pandas(), used, cfg)
    if len(d) != cfg["n_draw"] or len(used) != 950 or holdout.is_held_out(d.source_id.to_numpy()).any():
        raise B.ChainError("wrong number of stars, or a held-out star")
    tabs = []
    for stem, q in d.groupby("file"):
        t = sample.table(Path(table) / "stars" / f"{stem}.parquet")
        tabs.append(t.filter(pc.is_in(t.column("source_id"), pa.array(q.source_id.to_numpy()))).append_column(
            "file", pa.array([stem] * len(q), pa.string())))
    tab = pa.concat_tables(tabs, promote_options="permissive").sort_by("source_id").combine_chunks()
    if not np.array_equal(tab.column("source_id").to_numpy(), d.source_id):
        raise B.ChainError("series of other stars")
    X.write_parquet(tab, Path(out) / "drawn.parquet")
    log(f"{len(d)} stars of {len(tabs)} files")


def ask(what, where, out):
    d, _, capped = archive.tap_sync(f"SELECT {what} FROM gaiadr4.gaia_source WHERE {where}", timeout=100, retries=4, backoff=15,
                                    manifest_path=str(Path(out) / "neighbours_manifest.tsv"))
    if capped:
        raise B.ChainError("reply at the row limit")
    return d


def neighbours(out, *, allow_dirty=False, log=print):
    _, cfg = start(out, allow_dirty)
    d = sample.table(Path(out) / "drawn.parquet", total=True, columns=["source_id", "ra", "dec", "g_cat"]).to_pandas()
    folder, parts = Path(out) / "neighbours", []
    folder.mkdir(exist_ok=True)
    for i in range(0, len(d), N.CHUNK):
        path = folder / f"part_{i:04d}.parquet"
        if not path.is_file():
            px = sorted(set().union(*(N.pixels(r, e) for r, e in zip(d.ra[i:i + N.CHUNK], d.dec[i:i + N.CHUNK]))))
            where = " OR ".join(f"source_id BETWEEN {q << 35} AND {((q + 1) << 35) - 1}" for q in px)
            n = ask("source_id, ra, dec, phot_g_mean_mag AS g", where, out)
            if len(n) != int(ask("COUNT(*) AS n", where, out).n.iloc[0]):
                raise B.ChainError("a reply was cut off")
            n = n.astype({"source_id": np.int64, "ra": float, "dec": float, "g": float})
            held = holdout.is_held_out(n.source_id.to_numpy())
            tmp = B.tmp_path(path)
            n[~held].assign(dropped=int(held.sum())).to_parquet(tmp)
            tmp.replace(path)
            log(f"{i + N.CHUNK}/{len(d)}: {len(n)} sources, {int(held.sum())} held out")
        parts.append(sample.table(path, total=True).to_pandas())
    dropped = sum(int(p.dropped.iloc[0]) for p in parts)
    n = pd.concat(parts).drop_duplicates("source_id")
    if not d.source_id.isin(n.source_id).all():
        raise B.ChainError("a star is missing among the sources around it")
    cut = V.near(*(d[k].to_numpy() for k in ("ra", "dec", "g_cat", "source_id")), *(n[k].to_numpy() for k in ("ra", "dec", "g", "source_id")),
                 cfg["neighbour_cut"])
    tmp = B.tmp_path(Path(out) / "cut.parquet")
    d[["source_id"]].assign(cut=cut).to_parquet(tmp)
    tmp.replace(Path(out) / "cut.parquet")
    J.write_json_atomic(Path(out) / "cut.json", {"drawn": len(d), "sources_read": len(n), "held_out_dropped": dropped,
                                                 "removed": int(cut.sum()), "left": int((~cut).sum())})
    log(f"neighbour cut removes {cut.sum()} of {len(d)}")


def hosts(out, old):
    """As ``t016_forecast.load_hosts``, for the stars left after the cut; error curve, noise table and rule of ``old``."""
    import pyarrow as pa
    tab = sample.table(Path(out) / "drawn.parquet", total=True)
    cut = sample.table(Path(out) / "cut.parquet", total=True).to_pandas()
    if not np.array_equal(tab.column("source_id").to_numpy(), cut.source_id):
        raise B.ChainError("cut of other stars")
    tab = tab.filter(pa.array(~cut.cut.to_numpy())).combine_chunks()
    c = {k: tab.column(f"v_{k}").combine_chunks() for k in X.SERIES}
    rows = tab.select([n for n in tab.column_names if not n.startswith("v_")]).to_pandas()
    if holdout.is_held_out(rows.source_id.to_numpy()).any() or rows.source_id.isin(old["rows"].source_id).any():
        raise B.ChainError("held-out star, or one of T016")
    return {**{k: old[k] for k in ("curve", "table", "rule")}, "rows": rows, "first": np.ones(len(rows), bool),
            "off": np.r_[0, np.cumsum(c["t"].value_lengths().to_numpy())].astype(np.int64),
            "series": {k: a.flatten().to_numpy() for k, a in c.items()}, "doc": {"sources": len(rows)}}


def extract(chain, out, *, allow_dirty=False, log=print):
    import pyarrow as pa
    git, _ = start(out, allow_dirty)
    out, tcfg = Path(out), Q.load_config()
    old = X.load_hosts(X.DEFAULT_OUT, X.DEFAULT_RESULT, X.load_config())
    d = hosts(out, old)["rows"]
    _, j2, l13, salt = Q.context(chain, git)
    if l13["j2_set_sha256"] != old["doc"]["lineage"]["j2_set_sha256"]:
        raise B.ChainError("the visit files are not those of T016")
    (out / "parts").mkdir(exist_ok=True)
    t0, new = time.perf_counter(), 0
    for i, (stem, q) in enumerate(d.groupby("file")):
        path = out / "parts" / f"{stem}.parquet"
        if path.is_file():
            continue
        h, v = B.read_v_verified(Path(chain) / "j2", stem, "dev", j2[stem]["files"])
        sid = h["source_id"].astype(np.int64)
        P.check_dev(sid, salt)
        S = U.Shard(h, v, old["table"], tcfg)
        src = np.flatnonzero(np.isin(sid, q.source_id))
        if len(src) != len(q):
            raise B.ChainError("a star is missing in its file")
        col = {k: [] for k in Y.VISIT}
        for s in src:
            u = S.visits(s)
            values = {"t": S.t[u], "bp": S.bp[u], "ebp": S.ebp[u], "n_bp": S.ntr["bp"][u], "rp": S.rp[u], "erp": S.erp[u],
                      "n_rp": S.ntr["rp"][u], **dict(zip(Y.REFS, Z.references(S, s, tcfg["shared"])))}
            for k, a in values.items():
                col[k].append(np.asarray(a, float))
        X.write_parquet(pa.table({"source_id": pa.array(sid[src], pa.int64()),
                                  **{k: pa.array(a, pa.list_(pa.float64())) for k, a in col.items()}}), path)
        new += 1
        if new in (3, 10) or new % 40 == 0:
            log(f"[{i + 1}/{d.file.nunique()}] {(time.perf_counter() - t0) / new:.1f} s per file")
    log("complete")


def bands_of(out, H, curves):
    """As ``t021_vetoes.bands_of``; the change of the band errors with magnitude (``curves``) is that of the sample of T016."""
    import pyarrow as pa
    tab = pa.concat_tables([sample.table(p, total=True) for p in sorted((Path(out) / "parts").glob("*.parquet"))])
    tab = tab.sort_by("source_id").combine_chunks()
    if not np.array_equal(tab.column("source_id").to_numpy(), H["rows"].source_id):
        raise B.ChainError("incomplete extract, or one of other stars")
    v = {k: tab.column(k).combine_chunks().flatten().to_numpy(zero_copy_only=False) for k in Y.VISIT}
    if not np.array_equal(v["t"], H["series"]["t"]):
        raise B.ChainError("the visits are not those of the table")
    ns, res = len(H["rows"]), {}
    host = np.repeat(np.arange(ns), np.diff(H["off"]))
    for b, (m, e, k) in Y.BANDS.items():
        i = np.flatnonzero(np.isfinite(v[m]))
        o = np.r_[0, np.cumsum(np.bincount(host[i], minlength=ns))]
        mag, err = v[m][i], v[e][i]
        scale = Z.scatter_factor(o, mag, err, H["rule"].cn)
        med = np.array([np.median(mag[a:c]) if c > a else np.nan for a, c in zip(o, o[1:])])
        res[b] = {"off": o, "index": i, "t": v["t"][i], "m": mag, "e": err * np.repeat(scale, np.diff(o)),
                  "n": v[k][i].astype(np.int64), "scale": scale, "med": med, "curve": curves[b]}
    return res, (v["testable"] > 0, v["many"] > 0, v["shift"], v["refs"].astype(np.int64))


# ------------------------------------------------------------------ planted dims
def cells(cfg, c16):
    """(shape, depth, duration): the grid of T021, then the Gaussians."""
    m = W.cells(c16)
    return [(m[i]["shape"], m[i]["depth_mag"], m[i]["duration_d"]) for i in Y.picked(cfg, c16)] + \
        [("gaussian", a, d) for a in cfg["depths_mag"] for d in cfg["durations_d"]]


def batches(H, cfg, c16, tcfg):
    """Planted dims as from ``t016.planted``, with the cell number of ``cells``."""
    pick, sid, med = Y.picked(cfg, c16), H["rows"].source_id.to_numpy(), H["rows"].g.to_numpy()
    for b in W.planted(H["off"], H["series"], med, sid, H["curve"], H["table"], c16, tcfg, H["rule"], pick=pick):
        yield {**b, "c": pick.index(b["c"])}
    series, lev, n = [H["series"][k] for k in X.SERIES], np.array(c16["levels"]), cfg["centres"]
    span = G.spans(H["off"], series[0])
    centre = G.centres(cfg["seed"], sid, span, len(cfg["durations_d"]), n)
    host = np.repeat(np.arange(len(sid)), n)
    for c, (shape, m, d) in enumerate(cells(cfg, c16)):
        if shape != "gaussian":
            continue
        s = centre[:, cfg["durations_d"].index(d)].ravel() - d / 2
        for q in (slice(a, a + W.BATCH) for a in range(0, s.size, W.BATCH)):
            h, one = host[q], np.ones(host[q].size)
            run, new = W.described(*W.plant(H["off"], *series, med, H["table"], W.EDGES, h, s[q], d * one, m * one, W.GAUSSIAN,
                                            *H["curve"], c16["outlier_widths"]), H["table"], tcfg, H["rule"], c16["k_min"])
            yield {"c": c, "host": h, "start": s[q], "duration": d * one, "run": run, "series": new,
                   "use": np.stack([one > 0, (s[q] >= span[h, 0]) & (s[q] + d <= span[h, 1])]), "found": run["L"][:, None] >= lev,
                   "seen": (run["median"] >= tcfg["g_min"]) & (run["median"] < tcfg["g_max"])}


def plant(H, bands, refs, cfg, c16, tcfg, log=print):
    """Counts per host, cell and convention (``trials``) and level: ``hits`` without the rule of T019, ``recovered`` with it,
    ``labels`` (.., LABELS) of these."""
    rule, off, lev, meta = H["rule"], H["off"], np.array(c16["levels"]), cells(cfg, c16)
    before = W.runs(off, *(H["series"][k] for k in X.SERIES), H["table"], tcfg, rule, c16["k_min"])[0][:, None] >= lev
    shape = (len(H["rows"]), len(meta), 2, lev.size)
    C = {"trials": np.zeros(shape[:3]), "hits": np.zeros(shape), "recovered": np.zeros(shape), "labels": np.zeros((*shape, len(LABELS)))}
    numbers, done = {**{s: i for i, s in enumerate(W.SHAPES)}, "gaussian": W.GAUSSIAN}, None
    for b in batches(H, cfg, c16, tcfg):
        h, r, c = b["host"], b["run"], b["c"]
        name, depth, dur = meta[c]
        if c != done:
            done = c
            log(f"{name} {depth:g} mag {dur:g} d")
        o, j = Y.gather(off, h)
        if not np.array_equal(o, b["series"][0]):
            raise ValueError("merged visits")
        hit = b["found"] & ~before[h] & b["seen"][:, None]
        kept = hit & (r["n_faint_out"] <= cfg["max_faint_out"])[:, None]
        got = {}
        for k, f in cfg["band_over_g"].items():
            v = [Y.band_visits(bands[x], off, h, o, b["start"], b["duration"], np.full(h.size, depth * q), numbers[name],
                               c16["outlier_widths"]) for x, q in zip(Y.BANDS, f)]
            for how, f in (("mean", Z.colour), ("median", V.colour), ("typical", partial(V.colour, typical=True))):
                _, bound, visits = f(b["series"], r, v, cfg["min_other_visits"], rule.cn, cfg["confidence"])
                got[f"colour_{how}_{k}"] = bound < cfg["max_c"]
        got["no_band_visit"], got["no_bound"] = visits == 0, np.isnan(bound)
        ref, share = [a[j] for a in refs[:3]], tcfg["shared"]["shift_share"]
        got["shared_median"] = np.add.reduceat(Z.shared_visits(b["series"], r, r["median"], ref, rule, share), o[:-1]) > 0
        got["shared_level"] = np.add.reduceat(V.shared_visits(b["series"], r, ref, rule, share), o[:-1]) > 0
        flags = np.stack([got[k] for k in LABELS], -1)
        for x, u in enumerate(b["use"]):
            np.add.at(C["trials"], (h[u], c, x), 1)
            np.add.at(C["hits"], (h[u], c, x), hit[u])
            np.add.at(C["recovered"], (h[u], c, x), kept[u])
            np.add.at(C["labels"], (h[u], c, x), kept[u][:, :, None] & flags[u][:, None])
    return C


# ------------------------------------------------------------------ result
def conventions(shape):
    return G.CONVENTIONS if shape == "gaussian" else W.CONVENTIONS


def table(C, first, weights, cfg, c16):
    """Rows per label, cell, convention and level: share of the recovered dims, with interval."""
    base = np.broadcast_to(C["recovered"][first][..., None], C["labels"][first].shape)
    v, lo, hi, _ = W.ratio(C["labels"][first], base, weights[:, first], c16["confidence"])
    n = C["recovered"][first].sum(0)
    return [{"label": k, "shape": s, "depth_mag": m, "duration_d": d, "convention": conventions(s)[x], "level": lev,
             "recovered": int(n[c, x, l]), "share": v[c, x, l, q], "low": lo[c, x, l, q], "high": hi[c, x, l, q]}
            for q, k in enumerate(LABELS) for c, (s, m, d) in enumerate(cells(cfg, c16)) for x in range(2) for l, lev in enumerate(c16["levels"])]


def shares(C, first, weights, cfg, c16):
    """Completeness by (shape, depth, duration, convention, level, rule): value, low, high."""
    out = {}
    for rule, k in (("without", "hits"), ("max_faint_out", "recovered")):
        T = np.broadcast_to(C["trials"][first][..., None], C[k][first].shape)
        v, lo, hi, _ = W.ratio(C[k][first], T, weights[:, first], c16["confidence"])
        for (c, (s, m, d)), x, (l, lev) in ((a, b, q) for a in enumerate(cells(cfg, c16)) for b in range(2) for q in enumerate(c16["levels"])):
            out[s, m, d, conventions(s)[x], lev, rule] = v[c, x, l], lo[c, x, l], hi[c, x, l]
    return out


def compare(new, old, against, names):
    """Rows new against old with the difference in standard errors (width of the two 95 % intervals)."""
    rows = []
    for k in new:
        if k in old:
            a, b = new[k], old[k]
            se = np.hypot(a[2] - a[1], b[2] - b[1]) / (2 * 1.959964)
            rows.append({"against": against, **dict(zip(names, k)), "new": a[0], "new_low": a[1], "new_high": a[2], "old": b[0],
                         "old_low": b[1], "old_high": b[2], "difference": a[0] - b[0], "in_standard_errors": (a[0] - b[0]) / se if se else 0.0})
    return rows


def t020_cells(rows):
    return {(r["host_set"], r["shape"], r["depth_mag"], r["full_width_d"], r["convention"], r["level"]): (r["share"], r["low"], r["high"])
            for r in rows}


def check_t021(rows):
    """The old labels on the stars of T016 are those in vetoes.csv of T021."""
    d = pd.read_csv(Y.CONFIG.parent / "vetoes.csv", comment="#", dtype={"share": str}, keep_default_na=False)
    names = {**{("removed_by_colour", k): f"colour_mean_{k}" for k in ("grey", "dust", "jump")}, ("any_shared_visit", ""): "shared_median"}
    new = {(r["label"], r["shape"], r["depth_mag"], r["duration_d"], r["convention"], r["level"]): r["share"] for r in rows}
    n = 0
    for r in d.itertuples():
        k = names.get((r.quantity, r.dim))
        if k:
            if f"{new[k, r.shape, float(r.depth_mag), float(r.duration_d), r.convention, float(r.level)]:.5g}" != r.share:
                raise B.ChainError("the old labels differ from T021")
            n += 1
    return n


def conditions(rows, cfg):
    """The conditions of the ledger: worst cell and all cells that fail."""
    k, out = cfg["condition"], {}
    use = [r for r in rows if r["level"] == k["level"] and r["convention"] == W.CONVENTIONS[0] and r["shape"] in W.SHAPES]

    def judge(labels, limit, most):
        q = sorted((r for r in use if r["label"] in labels), key=lambda r: r["share"], reverse=most)
        bad = [r for r in q if (r["share"] > limit if most else r["share"] < limit)]
        short = lambda r: {i: r[i] for i in ("label", "shape", "depth_mag", "duration_d", "recovered", "share", "low", "high")}  # noqa: E731
        return {"limit": limit, "cells": len(q), "met": "no" if bad or not q else "yes", "worst": short(q[0]), "failing": [short(r) for r in bad]}
    out["colour_on_grey_and_dust"] = judge(("colour_median_grey", "colour_median_dust"), k["max_true"], True)
    out["colour_on_jumps"] = judge(("colour_median_jump",), k["min_jump"], False)
    out["review_formula_on_grey_and_dust"] = judge(("colour_typical_grey", "colour_typical_dust"), k["max_true"], True)
    out["review_formula_on_jumps"] = judge(("colour_typical_jump",), k["min_jump"], False)
    out["shared_epochs"] = judge(("shared_level",), k["max_shared"], True)
    met = {q: v["met"] == "yes" for q, v in out.items()}
    out["colour_label_explains_a_star"] = "yes" if met["colour_on_grey_and_dust"] and met["colour_on_jumps"] else "no"
    # not the first run: this formula was added after it
    out["colour_label_with_review_formula"] = "yes" if met["review_formula_on_grey_and_dust"] and met["review_formula_on_jumps"] else "no"
    out["shared_label_explains_a_star"] = "yes" if met["shared_epochs"] else "no"
    return out


def run(out, result, *, allow_dirty=False, log=print):
    git, cfg = start(out, allow_dirty)
    result, c16, tcfg, cfg20, cfg21 = Path(result), X.load_config(), Q.load_config(), G.load_config(), Y.load_config()
    if any(cfg[k] != cfg21[k] for k in ("depths_mag", "durations_d", "band_over_g", "min_other_visits", "max_c", "confidence", "max_faint_out")):
        raise B.ChainError("settings differ from T021")
    # stars of T016
    A = X.load_hosts(X.DEFAULT_OUT, X.DEFAULT_RESULT, c16)
    ids = X.read_sample(X.DEFAULT_OUT)[1].column("source_id").to_numpy()
    bands, refs = Y.bands_of(Y.DEFAULT_OUT, A, ids, cfg21, c16)
    curves = {b: a["curve"] for b, a in bands.items()}
    C, first, pick = plant(A, bands, refs, cfg, c16, tcfg, log), A["first"], Y.picked(cfg, c16)
    same = R.check_t016({k: a[:, :len(pick)] for k, a in C.items()}, pick, first, X.DEFAULT_OUT, X.DEFAULT_RESULT, c16)
    weights = W.resample(A["doc"]["sources"], first.size, c16["bootstrap"], c16["seed"])
    rows_old = table(C, first, weights, cfg, c16)
    same21 = check_t021(rows_old)
    log(f"equal to T016: {same} values, to T021: {same21}")
    old = shares(C, first, weights, cfg, c16)
    # new stars
    H = hosts(out, A)
    bands, refs = bands_of(out, H, curves)
    log(f"new stars: {len(H['rows'])}")
    C, first = plant(H, bands, refs, cfg, c16, tcfg, log), H["first"]
    weights = W.resample(first.size, first.size, c16["bootstrap"], cfg["seed"])
    rows = table(C, first, weights, cfg, c16)
    names = ("shape", "depth_mag", "duration_d", "convention", "level", "rule")
    comp = compare(shares(C, first, weights, cfg, c16), old, "T016 stars, same centres or starts per star", names)
    C20 = G.count(H, cfg20, c16, tcfg, log)
    sets = {"population": first, "quiet_sunlike": G.quiet_sunlike(H["rows"], H["off"], H["series"]["g"], cfg20)}
    new20 = t020_cells(G.table(C20, sets, weights, cfg20, c16))
    old20 = t020_cells(pd.read_csv(G.CONFIG.parent / "completeness.csv", comment="#").to_dict("records"))
    comp20 = compare(new20, old20, "T020", ("host_set", "shape", "depth_mag", "duration_d", "convention", "level"))
    if len(comp20) != len(old20):
        raise B.ChainError("cells of T020 are missing")
    note = "low, high: 95 % from the bootstrap over hosts"
    X.write_csv([{"stars": s, **r} for s, q in (("new", rows), ("T016", rows_old)) for r in q], result / "labels.csv", (
        "share of the recovered dims (at most one faint visit outside the run) that get the label; " + note,
        "colour_mean: T021, colour_median: repaired, first run; colour_typical: formula of the review, added after the first run; _grey, _dust, _jump: kind of dim. shared_median: T021, shared_level: repaired",
        "Gaussian: other seed than T020, duration = full width"))
    X.write_csv(comp, result / "completeness_t016.csv", ("share of planted dims recovered, new stars and those of T016; " + note,))
    X.write_csv([{"rule": "max_faint_out", **r} for r in comp20], result / "completeness_t020.csv", ("share recovered with the rule; " + note,))

    def spread(q):
        z = np.array([r["in_standard_errors"] for r in q])
        return {"cells": z.size, "mean": float(z.mean()), "largest": float(np.abs(z).max()), "above_2": int((np.abs(z) > 2).sum())}
    J.write_json_atomic(result / "summary.json", B.clean_json({
        "code_sha256": git["code_sha256"], "config_sha256": hashlib.sha256(B.canonical(cfg)).hexdigest(), "t016_config_sha256": X.config_sha(),
        "neighbour_cut": sample.doc(Path(out) / "cut.json", total=True), "hosts": {k: int(m.sum()) for k, m in sets.items()},
        "hosts_by_g": np.histogram(H["rows"].g, [14.5, 16, 17, 18, 19])[0].tolist(),
        "t016_hosts_by_g": np.histogram(A["rows"].g[A["first"]], [14.5, 16, 17, 18, 19])[0].tolist(),
        "hosts_selected_without_dim": dict(zip(map(str, c16["levels"]), C20["before"].sum(0).tolist())),
        "values_equal_to_t016": same, "values_equal_to_t021": same21, "conditions": conditions(rows, cfg),
        "difference_in_standard_errors": {"level 5, T016 grid": spread([r for r in comp if r["level"] == 5]),
                                          "level 5, T020 population": spread([r for r in comp20 if r["level"] == 5 and r["host_set"] == "population"])}}))
    log("complete")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("draw", "neighbours", "extract", "run"))
    ap.add_argument("--chain", type=Path, help="extract: root of run 3 of T005")
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--result", type=Path, default=CONFIG.parent)
    a = ap.parse_args(argv)
    if a.cmd == "extract" and a.chain is None:
        ap.error("extract needs --chain")

    def log(s):
        print(s, flush=True)
    try:
        {"draw": lambda: draw(a.table, a.out, log=log), "neighbours": lambda: neighbours(a.out, log=log),
         "extract": lambda: extract(a.chain, a.out, log=log), "run": lambda: run(a.out, a.result, log=log)}[a.cmd]()
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"{STEP} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
