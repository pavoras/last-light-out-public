"""T021: cost and use of two vetoes, colour and shared epochs, on the planted dims of T016.

    py scripts/t021_vetoes.py extract --chain DIR [--out DIR]
    py scripts/t021_vetoes.py run     [--out DIR] [--result DIR]

extract  BP and RP visits of the sample of T016, and per visit of a host the numbers of its reference
         stars (``lastlightout.t021``); one file per file of S1, development cells only. A run that was
         stopped goes on with the next file. ``--out`` holds single sources and lies outside the repository
run      the dims of T016 with BP and RP added, both vetoes, further shapes; counts only

A dim is recovered as in T016 with the rule of T019. The recovered dims without the rule must equal
the counts of T016 host by host, or nothing is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
import t019_rules as Y  # noqa: E402
from lastlightout import holdout, sample, t013 as U, t016 as W, t021 as Z  # noqa: E402

STEP, FORMAT = "T021", "llo-t021/1"
CONFIG = ROOT / "experiments" / "T021" / "config.json"
DEFAULT_OUT = X.DEFAULT_OUT.parent / "T021"
ENTRY = B.entry_of("t021_vetoes.py", *(Path(p).name for p in Y.ENTRY))
BANDS = {"bp": ("bp", "ebp", "n_bp"), "rp": ("rp", "erp", "n_rp")}
REFS = ("testable", "many", "shift", "refs")
VISIT = ("t", *BANDS["bp"], *BANDS["rp"], *REFS)
FLAT = np.array([[1.0, 0.0]]), np.array([-np.inf, np.inf])      # noise table of a band: its errors as given
FURTHER = {"two_minima": (W.TWO_MINIMA, "fast_fall"), "box_scatter": (0, "box"), "fast_fall_scatter": (1, "fast_fall")}


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ extract
def extract(chain, t016, out, *, allow_dirty=False, log=print):
    import pyarrow as pa
    Q.outside_repo(out)
    git, out, tcfg = B.git_state(ENTRY), Path(out), Q.load_config()
    B.check_dirty(git, False, allow_dirty, STEP)
    H = X.load_hosts(t016, X.DEFAULT_RESULT, X.load_config())
    _, j2, l13, salt = Q.context(chain, git)
    if l13["j2_set_sha256"] != H["doc"]["lineage"]["j2_set_sha256"]:
        raise B.ChainError("the visit files are not those of T016")
    P.lock(out, {"format": FORMAT, "sample_sha256": H["doc"]["sample_sha256"], "j2_set_sha256": l13["j2_set_sha256"],
                 "t013_config_sha256": P.json_sha(Q.CONFIG)}, create=True)
    (out / "parts").mkdir(exist_ok=True)
    ids, hosts = X.read_sample(t016)[1].column("source_id").to_numpy(), H["rows"].source_id.to_numpy()
    t0, new = time.perf_counter(), 0
    for i, stem in enumerate(sorted(j2)):
        path = out / "parts" / f"{stem}.parquet"
        if path.is_file():
            continue
        h, v = B.read_v_verified(Path(chain) / "j2", stem, "dev", j2[stem]["files"])
        sid = h["source_id"].astype(np.int64)
        P.check_dev(sid, salt)
        S = U.Shard(h, v, H["table"], tcfg)
        src = np.flatnonzero(np.isin(sid, ids))
        col = {k: [] for k in VISIT}
        for s in src:
            u = S.visits(s)
            values = {"t": S.t[u], "bp": S.bp[u], "ebp": S.ebp[u], "n_bp": S.ntr["bp"][u], "rp": S.rp[u], "erp": S.erp[u],
                      "n_rp": S.ntr["rp"][u], **dict(zip(REFS, Z.references(S, s, tcfg["shared"]) if sid[s] in hosts else [[]] * 4))}
            for k, a in values.items():
                col[k].append(np.asarray(a, float))
        X.write_parquet(pa.table({"source_id": pa.array(sid[src], pa.int64()),
                                  **{k: pa.array(a, pa.list_(pa.float64())) for k, a in col.items()}}), path)
        new += 1
        if new in (3, 10) or new % 40 == 0:
            log(f"[{i + 1}/{len(j2)}] {(time.perf_counter() - t0) / new:.1f} s per file")
    log("complete")


def bands_of(out, H, ids, cfg, c16):
    """Per band the visits of the hosts that have it: dict with off, index (visit of the host series), t, m,
    e (scaled with the scatter of the star), n, scale (per host), med, curve; and the reference numbers per visit."""
    import pyarrow as pa
    files = sorted((Path(out) / "parts").glob("*.parquet"))
    tab = pa.concat_tables([sample.table(p, total=True) for p in files]).combine_chunks()
    if len(files) != H["doc"]["files"] or tab.num_rows != len(ids):
        raise B.ChainError("incomplete extract")
    tab = tab.sort_by("source_id").combine_chunks()
    sid = tab.column("source_id").to_numpy()
    if not np.array_equal(sid, ids) or holdout.is_held_out(sid).any():
        raise B.ChainError("extract of another sample")
    flat = {k: tab.column(k).combine_chunks() for k in VISIT}
    n = flat["t"].value_lengths().to_numpy()
    off = np.r_[0, np.cumsum(n)]
    own = np.isin(sid, H["rows"].source_id.to_numpy())
    mine = np.repeat(own, n)
    v = {k: a.flatten().to_numpy(zero_copy_only=False) for k, a in flat.items()}
    if not np.array_equal(v["t"][mine], H["series"]["t"]) or v["refs"].size != mine.sum():
        raise B.ChainError("the visits are not those of the sample")
    out, host = {}, np.repeat(np.arange(own.sum()), n[own])
    for b, (m, e, k) in BANDS.items():
        ok = np.isfinite(v[m])
        rows = [(np.median(v[m][a:c][q]), np.median(v[e][a:c][q] * np.sqrt(v[k][a:c][q])))
                for a, c in zip(off, off[1:]) if (q := ok[a:c]).any()]
        curve = W.error_curve(*np.array(rows).T, c16["error_curve_step"])
        i = np.flatnonzero(ok[mine])
        o = np.r_[0, np.cumsum(np.bincount(host[i], minlength=own.sum()))]
        mag, err = v[m][mine][i], v[e][mine][i]
        scale = Z.scatter_factor(o, mag, err, H["rule"].cn)
        med = np.array([np.median(mag[a:c]) if c > a else np.nan for a, c in zip(o, o[1:])])
        out[b] = {"off": o, "index": i, "t": v["t"][mine][i], "m": mag, "e": err * np.repeat(scale, np.diff(o)),
                  "n": v[k][mine][i].astype(np.int64), "scale": scale, "med": med, "curve": curve}
    return out, (v["testable"] > 0, v["many"] > 0, v["shift"], v["refs"].astype(np.int64))


# ------------------------------------------------------------------ planted dims
def gather(off, h):
    """(offsets, index) of the visits of the hosts ``h`` one after the other."""
    n = off[h + 1] - off[h]
    o = np.r_[0, np.cumsum(n)]
    return o, np.repeat(off[h] - o[:-1], n) + np.arange(o[-1])


def band_visits(b, host_off, h, o, start, dur, depth, shape, outlier):
    """(magnitude, error, transits) of a band on the visits of planted series; ``depth`` per series, in this band."""
    has = b["off"][h + 1] > b["off"][h]
    q = h[has]
    ob, j = gather(b["off"], q)
    m, e = b["m"][j], b["e"][j]
    if np.any(depth):
        ob, _, m, e, _ = W.plant(b["off"], b["t"], b["m"], b["e"], b["n"], b["med"], FLAT[0], FLAT[1], q, start[has], dur[has],
                                 depth[has], shape, *b["curve"], outlier)
    at = np.repeat(o[:-1][has] - host_off[q], np.diff(ob)) + b["index"][j]
    out = np.full((3, o[-1]), np.nan)
    out[0, at], out[1, at], out[2, at] = m, e / np.repeat(b["scale"][q], np.diff(ob)), b["n"][j]
    return out


def picked(cfg, c16):
    return [i for i, c in enumerate(W.cells(c16)) if c["cell"] == "grid" and c["depth_mag"] in cfg["depths_mag"]
            and c["duration_d"] in cfg["durations_d"]]


def plant(H, bands, refs, pick, cfg, c16, tcfg, log=print):
    """Counts per host, cell and convention (``trials``), and per level: ``hits`` without the rule of T019,
    ``recovered`` with it, of these ``no_band`` (no visit with BP or RP in the run), ``no_bound``, ``shared``
    (removed), ``any_shared``, and ``colour`` (removed; .., colour of dim)."""
    sid, lev, rule, off = H["rows"].source_id.to_numpy(), np.array(c16["levels"]), H["rule"], H["off"]
    args = (off, H["series"], H["rows"].g.to_numpy(), sid, H["curve"], H["table"], c16, tcfg, rule)
    before = W.runs(off, *(H["series"][k] for k in X.SERIES), H["table"], tcfg, rule, c16["k_min"])[0][:, None] >= lev
    shape = (len(sid), len(pick), 2, lev.size)
    C = {"trials": np.zeros(shape[:3]), "colour": np.zeros((*shape, len(cfg["band_over_g"]))),
         **{k: np.zeros(shape) for k in ("hits", "recovered", "no_band", "no_bound", "shared", "any_shared")}}
    meta, done = W.cells(c16), None
    for b in W.planted(*args, pick=pick):
        if b["c"] != done:
            done = b["c"]
            log(f"{meta[done]['shape']} {meta[done]['depth_mag']:g} mag {meta[done]['duration_d']:g} d")
        h, r, c, one = b["host"], b["run"], pick.index(b["c"]), np.ones(b["host"].size)
        o, j = gather(off, h)
        if not np.array_equal(o, b["series"][0]):
            raise ValueError("merged visits")
        hit = b["found"] & ~before[h] & b["seen"][:, None]
        kept = hit & (r["n_faint_out"] <= cfg["max_faint_out"])[:, None]
        colour = []
        for k in cfg["band_over_g"].values():
            v = [band_visits(bands[x], off, h, o, b["start"], b["duration"], meta[b["c"]]["depth_mag"] * f * one,
                             W.SHAPES.index(meta[b["c"]]["shape"]), c16["outlier_widths"]) for x, f in zip(BANDS, k)]
            _, bound, visits = Z.colour(b["series"], r, v, cfg["min_other_visits"], rule.cn, cfg["confidence"])
            colour.append(bound < cfg["max_c"])
        drop = Z.shared_visits(b["series"], r, r["median"], [a[j] for a in refs[:3]], rule, tcfg["shared"]["shift_share"])
        some = np.add.reduceat(drop, o[:-1]) > 0
        lost = np.zeros(hit.shape, bool)
        i = np.flatnonzero(some & hit.any(1))
        if i.size:
            oi, ji = gather(o, i)
            L, out = Z.without((oi, *(a[ji] for a in b["series"][1:])), drop[ji], rule, c16["k_min"])
            lost[i] = ~((L[:, None] >= lev) & (out <= cfg["max_faint_out"])[:, None])
        sums = {"hits": hit, "recovered": kept, "no_band": kept & (visits == 0)[:, None], "no_bound": kept & np.isnan(bound)[:, None],
                "shared": kept & lost, "any_shared": kept & some[:, None], "colour": kept[:, :, None] & np.stack(colour, -1)[:, None]}
        for x, u in enumerate(b["use"]):
            np.add.at(C["trials"], (h[u], c, x), 1)
            for k, a in sums.items():
                np.add.at(C[k], (h[u], c, x), a[u])
    return C


def further(H, pick, cfg, c16, tcfg, log=print):
    """Recovered dims (host, shape of FURTHER, cell, convention, level) at the starts of T016."""
    off, series, sid, lev = H["off"], [H["series"][k] for k in X.SERIES], H["rows"].source_id.to_numpy(), np.array(c16["levels"])
    med, win, n, rule = H["rows"].g.to_numpy(), c16["data_window_d"], c16["starts"], H["rule"]
    S = W.starts(c16["seed"], sid, c16["durations_d"], n, win)
    before = W.runs(off, *series, H["table"], tcfg, rule, c16["k_min"])[0][:, None] >= lev
    grid = [(m, d) for m in cfg["depths_mag"] for d in cfg["durations_d"]]
    out, host = np.zeros((len(sid), len(FURTHER), len(grid), 2, lev.size)), np.repeat(np.arange(len(sid)), n)
    total = gather(off, host)[0]
    for a, (name, (shape, _)) in enumerate(FURTHER.items()):
        for c, (m, d) in enumerate(grid):
            log(f"{name} {m:g} mag {d:g} d")
            s = S[:, c16["durations_d"].index(d)].ravel()
            key = hashlib.sha256(f"{cfg['seed']}:{name}:{m:g}:{d:g}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(key[:16], "big"))
            for q in (slice(i, i + W.BATCH) for i in range(0, s.size, W.BATCH)):
                h, one = host[q], np.ones(host[q].size)
                size = total[q.start + h.size] - total[q.start]
                f = np.maximum(0.0, 1 + cfg["scatter"] * rng.standard_normal(size)) if "scatter" in name else np.ones(size)
                r = W.described(*W.plant(off, *series, med, H["table"], W.EDGES, h, s[q], d * one, m * one, shape, *H["curve"],
                                         c16["outlier_widths"], f), H["table"], tcfg, rule, c16["k_min"])[0]
                hit = (r["L"][:, None] >= lev) & ~before[h] & ((r["t_first"] <= s[q] + d) & (r["t_last"] >= s[q]) & (
                    r["median"] >= tcfg["g_min"]) & (r["median"] < tcfg["g_max"]) & (r["n_faint_out"] <= cfg["max_faint_out"]))[:, None]
                for x, u in enumerate((one > 0, (s[q] >= win[0]) & (s[q] + d <= win[1]))):
                    np.add.at(out, (h[u], a, c, x), hit[u])
    return out


# ------------------------------------------------------------------ result
def table(C, more, pick, first, weights, cfg, c16):
    """One row per quantity, shape, cell, convention and level: share of the recovered dims, with interval."""
    rows, meta, base = [], W.cells(c16), C["recovered"]
    items = {("no_band_visit_in_run", ""): C["no_band"], ("no_colour_bound", ""): C["no_bound"],
             ("removed_by_shared_epochs", ""): C["shared"], ("any_shared_visit", ""): C["any_shared"],
             **{("removed_by_colour", k): C["colour"][..., i] for i, k in enumerate(cfg["band_over_g"])}}

    def add(name, colour, shape, cells_, top, bottom, lost=False):
        v, lo, hi, _ = W.ratio(top[first], bottom[first], weights[:, first], c16["confidence"])
        if lost:
            v, lo, hi = 1 - v, 1 - hi, 1 - lo
        n, t = bottom[first].sum(0), C["trials"][first].sum(0)
        for (i, (m, d, c)), x, l in ((a, x, l) for a in enumerate(cells_) for x in range(2) for l in range(len(c16["levels"]))):
            rows.append({"quantity": name, "dim": colour, "shape": shape, "depth_mag": m, "duration_d": d,
                         "convention": W.CONVENTIONS[x], "level": c16["levels"][l], "completeness_without_veto": n[i, x, l] / t[c, x],
                         "recovered": int(n[i, x, l]), "share": v[i, x, l], "low": lo[i, x, l], "high": hi[i, x, l]})
    for shape in W.SHAPES:
        at = [i for i, c in enumerate(pick) if meta[c]["shape"] == shape]
        cells_ = [(meta[pick[i]]["depth_mag"], meta[pick[i]]["duration_d"], i) for i in at]
        for (name, colour), a in items.items():
            add(name, colour, shape, cells_, a[:, at], base[:, at])
        for k, (name, (_, like)) in enumerate(FURTHER.items()):
            if like == shape:
                add("lost_against_" + like, "", name, cells_, more[:, k], base[:, at], lost=True)
    return rows


def conditions(rows, removed, stars, cfg):
    k = cfg["condition"]

    def cell(name, dim):
        return {r["shape"]: [r["share"], r["low"], r["high"]] for r in rows if (r["quantity"], r["dim"]) == (name, dim) and
                r["level"] == k["level"] and r["convention"] == W.CONVENTIONS[0] and
                (r["depth_mag"], r["duration_d"]) == (k["depth_mag"], k["duration_d"])}
    use = cell("removed_by_colour", "jump")
    cost = {d: cell("removed_by_colour", d) for d in ("grey", "dust")}
    shared = cell("removed_by_shared_epochs", "")
    worst = max(v[0] for d in cost.values() for v in d.values())
    out = {"colour": {"use": use, "use_met": min(v[0] for v in use.values()) >= k["min_removed"], "cost": cost,
                      "cost_met": worst <= k["max_cost"]},
           "shared_epochs": {"use": {"stars": stars, "removed": removed}, "use_met": removed >= k["min_removed"] * stars,
                             "cost": shared, "cost_met": max(v[0] for v in shared.values()) <= k["max_cost"]}}
    for d in out.values():
        d["becomes_veto"] = "yes" if d["use_met"] and d["cost_met"] else "no"
        d.update({q: "yes" if d[q] else "no" for q in ("use_met", "cost_met")})
    return out


def development_stars(path, cfg, c16):
    """(removed, stars) of T015 at the least level with the rule of T019; shared visits as judged there."""
    d = sample.table(path, total=True).to_pandas()
    if holdout.is_held_out(d.source_id.to_numpy()).any():
        raise B.ChainError("held-out source")
    lev = cfg["development"]["min_level"]
    d = d[W.members(d, c16["population"])[0] & (d.L_k4 >= lev) & (d.n_faint_out_k4 <= cfg["max_faint_out"])]
    if len(d) != cfg["development"]["stars"]:
        raise B.ChainError("not the number of stars of T019")
    return int((d.L_unshared_k4 < lev).sum()), len(d)


def run(t016, t015, out, result, *, allow_dirty=False, log=print):
    result, git = Path(result), B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    cfg, c16, tcfg = load_config(), X.load_config(), Q.load_config()
    H = X.load_hosts(t016, X.DEFAULT_RESULT, c16)
    removed, stars = development_stars(Path(t015) / "lookup.parquet", cfg, c16)
    bands, refs = bands_of(out, H, X.read_sample(t016)[1].column("source_id").to_numpy(), cfg, c16)
    first, pick = H["first"], picked(cfg, c16)
    C = plant(H, bands, refs, pick, cfg, c16, tcfg, log)
    checked = Y.check_t016(C, pick, first, Path(t016), X.DEFAULT_RESULT, c16)
    log(f"equal to T016: {checked} values")
    more = further(H, pick, cfg, c16, tcfg, log)
    weights = W.resample(H["doc"]["sources"], first.size, c16["bootstrap"], c16["seed"])
    rows = table(C, more, pick, first, weights, cfg, c16)
    few, n = refs[3] < tcfg["shared"]["min_references"], np.diff(H["off"])
    per_host = np.add.reduceat(few, H["off"][:-1])[first] / n[first]
    result.mkdir(parents=True, exist_ok=True)
    X.write_csv(rows, result / "vetoes.csv", (
        "share: of the dims recovered with at most one faint visit outside the run; low, high: 95 % from the bootstrap over hosts",
        "removed_by_colour: dim = grey, dust or jump (G alone); lost_against_..: dims of this shape missing against the plain shape"))
    J.write_json_atomic(result / "summary.json", B.clean_json({
        "code_sha256": git["code_sha256"], "config_sha256": hashlib.sha256(B.canonical(cfg)).hexdigest(),
        "t016_config_sha256": X.config_sha(), "sample_sha256": H["doc"]["sample_sha256"], "values_equal_to_t016": checked,
        "hosts": int(first.sum()), "conditions": conditions(rows, removed, stars, cfg),
        "reference_stars": {"hosts_with_too_few_at_every_visit": int((per_host == 1).sum()),
                            "hosts_with_too_few_at_some_visit": int((per_host > 0).sum()), "share_of_visits_with_too_few":
                            float(few[np.repeat(first, n)].mean())},
        "hosts_without_visits": {b: int((np.diff(a["off"])[first] == 0).sum()) for b, a in bands.items()},
        "band_visits_per_visit": {b: float(np.diff(a["off"])[first].sum() / n[first].sum()) for b, a in bands.items()},
        "median_scatter_in_quoted_errors": {b: float(np.median(a["scale"][first & (np.diff(a["off"]) > 1)])) for b, a in bands.items()}}))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("extract", "run"))
    ap.add_argument("--chain", type=Path, help="extract: root of run 3 of T005")
    ap.add_argument("--t016", type=Path, default=X.DEFAULT_OUT)
    ap.add_argument("--t015", type=Path, default=X.DEFAULT_OUT.parent / "T015")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--result", type=Path, default=CONFIG.parent)
    a = ap.parse_args(argv)
    if a.cmd == "extract" and a.chain is None:
        ap.error("extract needs --chain")

    def log(s):
        print(s, flush=True)
    try:
        if a.cmd == "extract":
            extract(a.chain, a.t016, a.out, log=log)
        else:
            run(a.t016, a.t015, a.out, a.result, log=log)
    except (ValueError, KeyError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"{STEP} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
