"""T022: rate of selected stars when the residuals of each star are in random order (design only).

    py scripts/t022_null.py run     [--table DIR] [--t016 DIR] [--t015 DIR] [--result DIR]

Stars: population of the S1 development cells (RUWE given) from ``population_table.py``. Order and errors:
``lastlightout.t022``. Every star has the same number of series in each of the two modes (blocks, single visits).
Parts of ``stars_per_part`` stars are written to DIR/null and not computed again; ``--result`` gets counts only.
Before the first part the table is compared with T016 (its population stars, their G and visits) and the stars
selected in the real order with those of T015.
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

import population_table as Y  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t015_runs as R15  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import holdout, sample, t016 as W, t022 as Z  # noqa: E402

STEP = "T022"
CONFIG = Y.CONFIG
ENTRY = B.entry_of("t022_null.py", *(Path(p).name for p in Y.ENTRY))
RULES = ("without", "max_faint_out")


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def load_stars(out):
    """(columns, offsets, series) of the population stars with a RUWE."""
    import pyarrow as pa
    import pyarrow.compute as pc
    want = ["source_id", "g", "visits", *(f"v_{k}" for k in X.SERIES)]
    tabs = []
    for p in sorted((Path(out) / "stars").glob("*.parquet")):
        t = sample.table(p, columns=[*want, "ruwe_given"])
        tabs.append(t.filter(pc.field("ruwe_given")).select(want))
    tab = pa.concat_tables(tabs).combine_chunks()
    sid = tab.column("source_id").to_numpy()
    if holdout.is_held_out(sid).any() or np.unique(sid).size != sid.size:
        raise B.ChainError("held-out source, or a source twice")
    c = {k: tab.column(f"v_{k}").combine_chunks() for k in X.SERIES}
    off = np.r_[0, np.cumsum(c["t"].value_lengths().to_numpy())].astype(np.int64)
    return len(list((Path(out) / "stars").glob("*.json"))), {k: tab.column(k).to_numpy() for k in want[:3]}, off, {k: a.flatten().to_numpy() for k, a in c.items()}


def check_t016(d, t016, c16):
    """The population stars of the sample of T016 are exactly those of the table."""
    H = X.load_hosts(t016, X.DEFAULT_RESULT, c16)
    own = H["rows"][H["first"]]
    drawn = X.read_sample(t016)[1].column("source_id").to_numpy()
    i = np.flatnonzero(np.isin(d["source_id"], drawn))
    i = i[np.argsort(d["source_id"][i])]
    if not (np.array_equal(d["source_id"][i], own.source_id) and np.array_equal(d["g"][i], own.g) and
            np.array_equal(d["visits"][i], own.visits)):
        raise B.ChainError("the population stars of T016 are not those of the table")
    return i.size


def check_t015(sid, L, out, t015, c16, levels, max_out):
    """Stars selected in the real order at every level, without and with the rule, are those of T015."""
    d = sample.table(Path(t015) / "lookup.parquet", total=True).to_pandas()
    d = d[W.members(d, c16["population"])[0] & np.isfinite(d.L_k4)]
    n = {}
    for l in levels:
        for name, a, b in ((RULES[0], L >= l, d.L_k4 >= l), (RULES[1], (L >= l) & (out <= max_out),
                                                              (d.L_k4 >= l) & (d.n_faint_out_k4 <= max_out))):
            if set(sid[a]) != set(d.source_id[b]):
                raise B.ChainError("the stars selected in the real order are not those of T015")
            n.setdefault(name, {})[f"{l:g}"] = int(a.sum())
    return n


def groups(d, faint, few, c15):
    """{(split, group): mask} by brightness and number of visits."""
    out = {("all", "all"): np.ones(len(faint), bool)}
    for name, key, e in (("G", "g", [*c15["g_edges"], 19.0]), ("visits", "visits", [32, 48, np.inf])):
        out.update({(name, f"{a:g}-{b:g}"): (d[key] >= a) & (d[key] < b) for a, b in zip(e, e[1:])})
    few_, rows = faint <= few, {}
    for (s, g), m in out.items():
        rows[s, g, "all"], rows[s, g, f"0-{few}"], rows[s, g, f">={few + 1}"] = m, m & few_, m & ~few_
    return rows


def parts(d, series, sid_seeds, mode, repeats, gap, cfg, rule, folder, lineage, log):
    """(hits, same, low) of all stars; one file per part."""
    off, t, x, p = series
    n, each, done, t0, new = off.size - 1, cfg["stars_per_part"], [], time.perf_counter(), 0
    for a in range(0, n, each):
        b, path = min(n, a + each), folder / f"{mode}_{a:07d}.npz"
        if path.is_file():
            v, _ = sample.arrays(path, total=True)
            if str(v["lineage"]) != lineage or not np.array_equal(v["source_id"], d["source_id"][a:b]):
                raise B.ChainError("a part of other settings")
        else:
            s = slice(off[a], off[b])
            h, same, low = Z.count(off[a:b + 1] - off[a], t[s], x[s], p[s], sid_seeds[a:b], repeats, gap, cfg["min_flux"],
                                   rule, cfg["k_min"], cfg["levels"], cfg["max_faint_out"], cfg["batch"])
            v = {"source_id": d["source_id"][a:b], "hits": h, "same": same, "low": low}
            tmp = B.tmp_path(path)
            with open(tmp, "wb") as f:
                np.savez_compressed(f, lineage=np.array(lineage), **v)
            tmp.replace(path)
            new += 1
            if new in (1, 3) or new % 10 == 0:
                log(f"{mode} {b}/{n}, {(time.perf_counter() - t0) / new:.1f} s per part")
        done.append((v["hits"], v["same"], v["low"]))
    return tuple(np.concatenate(q) for q in zip(*done))


def quantiles(x):
    return {f"{100 * q:g}%": float(v) for q, v in zip((0, .01, .05, .25, .5, .75, .95, 1), np.quantile(x, (0, .01, .05, .25, .5, .75, .95, 1)))}


def verdict(rows, cfg):
    """The decision rule of the ledger, on the series in blocks with the rule on faint visits."""
    few = cfg["few"]
    r = {q["faint_visits"]: q for q in rows if (q["mode"], q["split"], q["rule"], q["level"]) ==
         (Z.MODES[0], "all", RULES[1], cfg["level"])}
    a, b = r[f"0-{few}"]["selected"], r[f">={few + 1}"]["selected"]
    return {"level": cfg["level"], f"selected_from_stars_with_0-{few}": a, f"selected_from_stars_with_{few + 1}_or_more": b,
            "share_from_0-%d" % few: a / (a + b) if a + b else None}


def run(table, t016, t015, result, *, allow_dirty=False, log=print):
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    Q.outside_repo(table)
    cfg, c16, c15, tcfg = load_config(), X.load_config(), R15.load_config(), Q.load_config()
    if cfg["population"] != c16["population"]:
        raise B.ChainError("population settings differ from T016")
    P.lock(table, Y.settings(cfg))
    files, d, off, ser = load_stars(table)
    if files != 348:
        raise B.ChainError("incomplete table")
    hosts = check_t016(d, t016, c16)
    log(f"{len(d['g'])} stars, {off[-1]} visits; {hosts} stars of T016 contained")
    model, rule = X.model()
    a, series = W.described(off, *(ser[k] for k in X.SERIES), model, tcfg, rule, cfg["k_min"])
    if not np.array_equal(a["median"], d["g"]):
        raise B.ChainError("other median G")
    real = check_t015(d["source_id"], a["L"], a["n_faint_out"], t015, c16, cfg["levels"], cfg["max_faint_out"])
    log(f"selected in the real order: {real}")
    off, t, x, p = series
    faint = Z.faint_visits(off, x, p, rule.l_min, rule.faint_mag, rule.s_min, rule.cn, rule.min_outside, rule.min_outside_frac)
    one = rule._replace(k_min=np.array([cfg["k_min"]]))
    repeats = -(-cfg["min_series"] // len(faint))
    lineage = hashlib.sha256(B.canonical({"config": cfg, "code": git["code_sha256"], "stars": hashlib.sha256(
        d["source_id"].tobytes()).hexdigest()})).hexdigest()
    folder = Path(table) / "null"
    folder.mkdir(exist_ok=True)
    rng, few, rows, rows2 = np.random.default_rng(int(Z.seeds(cfg["seed"], "bootstrap", [0])[0])), cfg["few"], [], []
    top, more = 7, {}
    for mode, gap in zip(Z.MODES, (cfg["block_gap_d"], 0.0)):
        hits, same, low = parts(d, series, Z.seeds(cfg["seed"], mode, d["source_id"]), mode, repeats, gap, cfg, one, folder,
                                lineage, log)
        nb, total = Z.blocks(off, t, gap), len(faint) * repeats
        more[mode] = {"series": total, "blocks_per_star": quantiles(nb), "stars_with_5_blocks_or_fewer": int((nb <= 5).sum()),
                      "series_in_the_real_order": int(same.sum()), "stars_with_a_series_in_the_real_order": int((same > 0).sum()),
                      "visits_at_the_least_flux": int(low.sum()), "stars_with_visits_at_the_least_flux": int((low > 0).sum())}
        for (s, g, f), m in groups(d, faint[:, 0], few, c15).items():
            for (l, lev), (r, name) in ((u, v) for u in enumerate(cfg["levels"]) for v in enumerate(RULES)):
                rows.append({"mode": mode, "split": s, "group": g, "faint_visits": f, "level": lev, "rule": name,
                             **Z.rate(hits[m, l, r], repeats, cfg["bootstrap"], rng, cfg["confidence"])})
        for i, j in np.ndindex(top + 1, top + 1):
            m = (np.minimum(faint[:, 0], top) == i) & (np.minimum(faint[:, 1], top) == j)
            if m.any():
                rows2.append({"mode": mode, "faint_visits": i, "faint_visits_against_the_others": j, "stars": int(m.sum()),
                              "series": int(m.sum()) * repeats,
                              **{f"selected_L{lev:g}": int(hits[m, l, 1].sum()) for l, lev in enumerate(cfg["levels"])},
                              "stars_selected_L5": int((hits[m, cfg["levels"].index(cfg["level"]), 1] > 0).sum())})
    result = Path(result)
    X.write_csv(rows, result / "rates.csv", (
        "selected series per million; rule: without, or with at most one faint visit outside the run (max_faint_out)",
        "faint_visits: number in the real order, as in T019; low, high: exact Poisson interval of the series; low_stars, "
        "high_stars: bootstrap over the stars, 95 %"))
    X.write_csv(rows2, result / "by_faint_visits.csv", (
        f"selected series with the rule; last class of both counts: {top} or more",
        "faint_visits: against median and scatter of all visits (T019); .._against_the_others: largest number of visits that are "
        "faint together against level and scatter of the other visits"))
    J.write_json_atomic(result / "summary.json", B.clean_json({
        "config_sha256": P.json_sha(CONFIG), "code_sha256": git["code_sha256"], "lineage": lineage, "stars": len(faint),
        "stars_of_t016_contained": hosts, "series_per_star": repeats, "stars_by_faint_visits": dict(zip(
            [*map(str, range(top)), f">={top}"], np.bincount(np.minimum(faint[:, 0], top), minlength=top + 1).tolist())),
        "selected_in_the_real_order": real, "modes": more, "decision": verdict(rows, cfg)}))
    log("complete")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="T022: selections from random order")
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--table", type=Path, default=Y.DEFAULT_OUT)
    ap.add_argument("--t016", type=Path, default=X.DEFAULT_OUT)
    ap.add_argument("--t015", type=Path, default=R15.DEFAULT_OUT)
    ap.add_argument("--result", type=Path, default=CONFIG.parent)
    a = ap.parse_args(argv)
    try:
        run(a.table, a.t016, a.t015, a.result, log=lambda s: print(s, flush=True))
    except (ValueError, KeyError, TypeError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"{STEP} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
