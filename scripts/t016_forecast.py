"""T016: share of population stars and first completeness of the run statistic (design only).

    py scripts/t016_forecast.py draw    --chain DIR [--out DIR]
    py scripts/t016_forecast.py lookup  [--out DIR] [--result DIR]
    py scripts/t016_forecast.py inject  [--out DIR] [--result DIR]
    py scripts/t016_forecast.py limit   [--out DIR] [--result DIR]

draw    one pass over the ``*.dev.*`` files of S1: random sample of the sources T015 counted, by
        a hash of the source number (``lastlightout.t016``), with their visit series
lookup  catalogue values as in T015, one file per chunk of the sample; a run that was stopped
        goes on with the next chunk. Share of sources per population condition
inject  dims of two shapes in the visit series of the population members; completeness
limit   number of stars x completeness, 95 % limits for 0 to 5 selected stars

One process; files and chunks that are complete are not computed again. ``--out`` holds single
sources and must lie outside the repository; ``--result`` gets counts only. The vetoes are not
applied: every completeness is an upper bound for the search with vetoes, every limit a lower
bound for the limit it can reach.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t015_runs as R15  # noqa: E402

STEP, FORMAT = "T016", "llo-t016/1"
CONFIG = ROOT / "experiments" / "T016" / "config.json"
T015_SUMMARY = ROOT / "experiments" / "T015" / "summary.json"
DEFAULT_OUT, DEFAULT_RESULT = Path("F:/LastLightOut/runs/T016"), CONFIG.parent
ENTRY = B.entry_of("t016_forecast.py", "t015_runs.py", "t015_lookup.py", "t013.py", "t012.py")
DRAW_VERSION = 1            # to be raised with every change of the code that decides the sample
NOTE = ("vetoes (shared epochs, scan angle, colour, eclipses) and the neighbour cut are not applied: "
        "the completeness is an upper bound for the search with vetoes")
ASSUMED = (
    "(a) the planned numbers of stars are estimates before the neighbour cut and probably too high; 'scaled': times "
    "measured over planned number of the development cells",
    "(b) all numbers of stars have the mix of G, visits and sky of the S1 sample; scatter between files is not included",
    "(c) 'as planned' has no error of the number of stars, 'development' and 'scaled' have that of the measured share",
    "(d) main sequence as in T015: everything that is not a white dwarf or evolved, wider than the band of the plan",
    "(e) the vetoes cost nothing; the plan expects about 15 % together",
    "completeness and limits hold for the shape given in the row")
COUNTED = ("_in_bin: k = stars with a run measured at {} mag and {} d; _any: k = all selected stars, whatever the measured "
           "depth and duration; a limit is valid only with the k it belongs to")
SERIES = ("t", "g", "eg", "ntr")


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def model():
    from lastlightout import runstat as RS, t012 as T
    return T.model_table(json.loads(P.MODEL.read_text(encoding="utf-8"))), RS.load_rule(R15.RULE)


def start(out, allow_dirty):
    Q.outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    return git, {"format": FORMAT, "code_sha256": git["code_sha256"],
                 "t016_config_sha256": config_sha(), **R15.settings()}


def config_sha():
    return hashlib.sha256(B.canonical(load_config())).hexdigest()


def draw_lineage(j2_set_sha256):
    """What decides the sample; the content of the lock of --out."""
    cfg, s = load_config(), R15.settings()
    return {"format": FORMAT, "draw_version": DRAW_VERSION, **{k: cfg[k] for k in ("seed", "n_sample", "hash_share")},
            **{k: s[k] for k in ("t013_config_sha256", "rule_sha256", "model_sha256")}, "j2_set_sha256": j2_set_sha256}


def t015_summary():
    return json.loads(T015_SUMMARY.read_text(encoding="utf-8"))


def counted(cfg):
    return COUNTED.format(*("-".join(f"{x:g}" for x in cfg["right_bin"][k]) for k in ("depth_mag", "duration_d")))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_parquet(tab, path):
    import pyarrow.parquet as pq
    tmp = B.tmp_path(path)
    pq.write_table(tab, tmp, compression="zstd")
    tmp.replace(path)


def write_csv(rows, path, notes):
    import pandas as pd
    d = pd.DataFrame(rows)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"# {n}\n" for n in notes))
        d.to_csv(f, index=False, float_format="%.5g", lineterminator="\n")
    return d


# ------------------------------------------------------------------ draw
def draw(chain, out, *, allow_dirty=False, log=print):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from lastlightout import t016 as W, testlock
    out, cfg = Path(out), load_config()
    git, lineage = start(out, allow_dirty)
    _, j2, l13, salt = Q.context(chain, git)
    lineage["j2_set_sha256"] = l13["j2_set_sha256"]
    known = t015_summary()
    if known["lineage"]["j2_set_sha256"] != lineage["j2_set_sha256"]:
        raise B.ChainError("the visit files are not those of T015")
    locked = draw_lineage(lineage["j2_set_sha256"])
    P.lock(out, locked, create=True)
    (out / "parts").mkdir(exist_ok=True)
    (table, rule), tcfg = model(), Q.load_config()
    parts, t0, new = [], time.perf_counter(), 0
    for i, stem in enumerate(sorted(j2)):
        path = out / "parts" / f"{stem}.parquet"
        testlock.require_open(path)
        parts.append(path)
        if path.is_file():
            continue
        h, v = B.read_v_verified(Path(chain) / "j2", stem, "dev", j2[stem]["files"])
        P.check_dev(h["source_id"].astype(np.int64), salt)
        u = W.hashes(cfg["seed"], h["source_id"])
        keep = u < cfg["hash_share"]
        if keep.any():
            col, n, ser = W.series(*B.subset_v(h, v, keep), table, tcfg, rule)
        else:
            col = {k: np.empty(0, np.float64 if k == "g" else np.int64)
                   for k in ("source_id", "g", "density", "beta", "visits")}
            n, ser = np.empty(0, np.int64), {k: np.empty(0, np.int64 if k == "ntr" else float) for k in SERIES}
        o = pa.array(np.r_[0, np.cumsum(n)].astype(np.int32))
        write_parquet(pa.table({**col, "hash": u[np.isin(h["source_id"], col["source_id"])],
                                **{f"v_{k}": pa.ListArray.from_arrays(o, pa.array(ser[k])) for k in SERIES}}), path)
        new += 1
        if new % 20 == 0:
            log(f"[{i + 1}/{len(j2)}] {(time.perf_counter() - t0) / new:.1f} s per file")
    tab = pa.concat_tables([pq.read_table(p) for p in parts])
    n, total, share = cfg["n_sample"], known["counts"]["stars"], cfg["hash_share"]
    below = tab.num_rows
    off = (below - share * total) / (share * (1 - share) * total) ** .5
    if below < n:
        raise B.ChainError(f"{below} sources below the hash limit, {n} are needed: raise hash_share")
    if len(pc.unique(tab.column("source_id"))) != below:
        raise B.ChainError("a source in two files")
    if abs(off) > 5:
        raise B.ChainError("the number of sources below the hash limit does not fit the number of T015")
    tab = tab.take(pc.sort_indices(tab, [("hash", "ascending")])[:n]).sort_by("source_id").combine_chunks()
    write_parquet(tab, out / "sample.parquet")
    visits = tab.column("visits").to_numpy()
    doc = {"format": FORMAT, "lineage": lineage, "draw": locked, "files": len(j2), "t015_sources": total, "sources": n,
           "below_hash_limit": below,
           "deviation_from_t015_in_sigma": off, "visits": int(visits.sum()),
           "sources_32_visits_or_more": int((visits >= 32).sum()), "sample_sha256": sha(out / "sample.parquet")}
    J.write_json_atomic(out / "sample.json", doc)
    log(f"sample: {n} of {total} sources, {doc['visits']} visits, {doc['sources_32_visits_or_more']} with >= 32")
    return doc


def read_sample(out):
    """(sample.json, table) of a complete draw with the present settings of the draw."""
    import pyarrow.parquet as pq
    locked = draw_lineage(t015_summary()["lineage"]["j2_set_sha256"])
    P.lock(out, locked)
    doc = json.loads((Path(out) / "sample.json").read_text(encoding="utf-8"))
    if doc["draw"] != locked or doc["sample_sha256"] != sha(Path(out) / "sample.parquet"):
        raise B.ChainError("sample of other settings, or a changed file")
    return doc, pq.read_table(Path(out) / "sample.parquet")


# ------------------------------------------------------------------ lookup
def fetch(out, name, columns, table, ids, log):
    """All chunks of one table. The file name holds the hash of the query, so that a chunk of
    another sample is never taken. Rows that are absent are asked for a second time."""
    import pandas as pd
    import t015_lookup as L
    folder, parts = Path(out) / "lookup", []
    folder.mkdir(exist_ok=True)
    for i in range(0, len(ids), L.CHUNK):
        chunk = ids[i:i + L.CHUNK]
        key = hashlib.sha256(json.dumps([columns, table, chunk.tolist()]).encode()).hexdigest()[:20]
        path = folder / f"{name}_{i // L.CHUNK:03d}_{key}.parquet"
        if not path.is_file():
            with contextlib.redirect_stdout(io.StringIO()):
                d = L.query(columns, table, chunk, Path(out) / "lookup_manifest.tsv", True)
            if not d.source_id.isin(chunk).all():
                raise B.ChainError("a reply with other sources")
            tmp = B.tmp_path(path)
            d.to_parquet(tmp)
            tmp.replace(path)
            log(f"{name} {i + len(chunk)}/{len(ids)}")
        parts.append(pd.read_parquet(path))
    full = [p for p in parts if len(p)]
    return pd.concat(full) if full else parts[0]


def lookup(out, result, *, allow_dirty=False, log=print):
    import numpy as np
    import t015_lookup as L
    from lastlightout import holdout, t016 as W
    out, cfg = Path(out), load_config()
    _, lineage = start(out, allow_dirty)
    doc, tab = read_sample(out)
    d = tab.select(["source_id", "g", "density", "beta", "visits"]).to_pandas()
    ids = d.source_id.to_numpy()
    if holdout.is_held_out(ids).any():
        raise B.ChainError("held-out source")
    for name, cols, table in (("gaia", L.GAIA, "gaia_source"),
                              ("class", "classifier_best_class_name AS cls", "vari_classifier_result")):
        d = d.merge(fetch(out, name, cols, table, ids, log), "left", "source_id", validate="one_to_one")
    num = [c for c in d.columns if c != "cls"]
    d[num[1:]] = d[num[1:]].astype(np.float64)              # a column without any value arrives as text
    d["kind"], d["mg"] = L.kinds(d)
    tmp = B.tmp_path(out / "lookup.parquet")
    d.to_parquet(tmp)
    tmp.replace(out / "lookup.parquet")
    one, _ = W.members(d, cfg["population"])
    res = {"format": FORMAT, "lineage": lineage, "sample_sha256": doc["sample_sha256"],
           "lookup_sha256": sha(out / "lookup.parquet"), "population_settings": cfg["population"],
           "_note": "development_cells: share x number of sources of T015, before the neighbour cut; intervals exact, 95 %",
           **W.population(d, cfg, doc["t015_sources"], cfg["confidence"]),
           "classes_of_population": d.cls[one].fillna("no class").value_counts().to_dict()}
    J.write_json_atomic(Path(result) / "lookup.json", B.clean_json(res))
    for k, r in {**res["conditions"], "missing RUWE allowed": res["second_set_missing_ruwe_allowed"]}.items():
        log(f"{k}: {r['sources']}, {r['share']:.4f} ({r['share_low']:.4f}-{r['share_high']:.4f}), "
            f"development cells {r['development_cells']:.0f}")
    return res


# ------------------------------------------------------------------ inject
def load_hosts(out, result, cfg):
    """Hosts of the planted dims (population members, missing RUWE allowed) after a check of all files:
    dict with doc (sample.json), look (lookup.json), rows, first (RUWE given), off, series, curve, table, rule."""
    import numpy as np
    import pandas as pd
    from lastlightout import t016 as W
    out = Path(out)
    doc, tab = read_sample(out)
    look = json.loads((Path(result) / "lookup.json").read_text(encoding="utf-8"))
    if look["sample_sha256"] != doc["sample_sha256"] or look["lookup_sha256"] != sha(out / "lookup.parquet") or \
            look["population_settings"] != cfg["population"]:
        raise B.ChainError("lookup.parquet is not that of lookup.json, the sample and the config")
    d = pd.read_parquet(out / "lookup.parquet")
    if not np.array_equal(d.source_id, tab.column("source_id").to_numpy()):
        raise B.ChainError("look-up of another sample")

    def lists(t):
        c = {k: t.column(f"v_{k}").combine_chunks() for k in SERIES}
        return (np.r_[0, np.cumsum(c["t"].value_lengths().to_numpy())].astype(np.int64),
                {k: a.flatten().to_numpy() for k, a in c.items()})
    off, ser = lists(tab)
    e1 = np.array([np.median(ser["eg"][a:b] * np.sqrt(ser["ntr"][a:b])) for a, b in zip(off, off[1:])])
    curve = W.error_curve(d.g.to_numpy(), e1, cfg["error_curve_step"])
    one, two = W.members(d, cfg["population"])
    if not one.any():
        raise B.ChainError("no population member in the sample")
    off, ser = lists(tab.filter(two))
    table, rule = model()
    return {"doc": doc, "look": look, "rows": d[two].reset_index(drop=True), "first": one[two], "off": off, "series": ser,
            "curve": curve, "table": table, "rule": rule}


def inject(out, result, *, allow_dirty=False, log=print):
    import numpy as np
    from lastlightout import t016 as W
    out, cfg, tcfg = Path(out), load_config(), Q.load_config()
    _, lineage = start(out, allow_dirty)
    H = load_hosts(out, result, cfg)
    doc, look, d, curve = H["doc"], H["look"], H["rows"], H["curve"]
    g, nh = d.g.to_numpy(), len(d)
    t0 = time.perf_counter()
    C = W.inject(H["off"], H["series"], g, d.source_id.to_numpy(), curve, H["table"], cfg, tcfg, H["rule"])
    sets = {"ruwe_below": H["first"], "ruwe_below_or_missing": np.ones(nh, bool)}
    weights = W.resample(doc["sources"], nh, cfg["bootstrap"], cfg["seed"])
    rows = W.completeness(C, sets, W.host_groups(g, d.visits.to_numpy(), R15.load_config()), weights, cfg)
    tmp = B.tmp_path(out / "host_counts.npz")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, first=sets["ruwe_below"], **C)
    tmp.replace(out / "host_counts.npz")
    tabc = write_csv(rows, Path(result) / "completeness.csv", (
        NOTE, *ASSUMED[1:2], *ASSUMED[3:], "selected: any measured depth and duration; right_bin: measured inside the bin of the "
        "headline; lost_median_outside: not recovered because the median G leaves the range of the search",
        "headline: depth and duration log-uniform within the bin; over all starts dims are weighted with the range of starts"))
    res = {"format": FORMAT, "lineage": lineage, "sample_sha256": doc["sample_sha256"],
           "host_counts_sha256": sha(out / "host_counts.npz"), "_note": NOTE,
           "conventions": {"all_starts": "starts uniform from one duration before the data window to its end",
                           "fully_inside": "dims whose start and end lie in the data window"},
           "hosts": {k: int(m.sum()) for k, m in sets.items()},
           "hosts_selected_without_dim": {k: dict(zip(map(str, cfg["levels"]), C["before"][m].sum(0).tolist()))
                                          for k, m in sets.items()},
           "error_of_one_transit": {"g": curve[0].tolist(), "mag": (10 ** curve[1]).tolist()},
           "error_ratio_per_depth": {f"G{x:g}": {f"{m:g}": W.error_ratio(curve, x, m) for m in cfg["depths_mag"]}
                                     for x in (15, 16, 17, 18, 18.9)},
           "lookup_sha256": look["lookup_sha256"], "assumptions": ASSUMED,
           "headline": [r for r in rows if r["group"] == "all" and r.get("cell") == "headline"],
           "least_favourable": [r for r in rows if r["group"] == "all" and r.get("least_favourable_for")]}
    J.write_json_atomic(Path(result) / "inject.json", B.clean_json(res))
    log(NOTE)
    log(f"hosts {res['hosts']}, {time.perf_counter() - t0:.0f} s")
    q = tabc[(tabc.group == "all") & (tabc.hosts_set == "ruwe_below")]
    if "cell" not in q:
        log("too few hosts for a completeness")
        return res
    q = q[(q.cell == "headline") | (q.least_favourable_for.fillna("") != "")]
    log(q[["level", "shape", "cell", "depth_mag", "duration_d", "convention", "selected", "right_bin", "lost_median_outside",
           "least_favourable_for"]].to_string(index=False, float_format="%.3g"))
    return res


# ------------------------------------------------------------------ limit
def limit(out, result, *, allow_dirty=False, log=print):
    import numpy as np
    from lastlightout import t016 as W
    out, cfg = Path(out), load_config()
    _, lineage = start(out, allow_dirty)
    doc, _ = read_sample(out)
    done = json.loads((Path(result) / "inject.json").read_text(encoding="utf-8"))
    if done["sample_sha256"] != doc["sample_sha256"] or done["host_counts_sha256"] != sha(out / "host_counts.npz"):
        raise B.ChainError("completeness of another sample")
    if done["lineage"]["t016_config_sha256"] != lineage["t016_config_sha256"]:
        raise B.ChainError("the config changed since inject")
    with np.load(out / "host_counts.npz") as f:
        C = {k: f[k] for k in f.files}
    first = C.pop("first")
    weights = W.resample(doc["sources"], first.size, cfg["bootstrap"], cfg["seed"])
    rows = W.limits(C, {"ruwe_below": first, "ruwe_below_or_missing": np.ones(first.size, bool)}, weights,
                    doc["sources"], doc["t015_sources"], cfg)
    d = write_csv(rows, Path(result) / "limits.csv", (
        NOTE, counted(cfg), "a: dims per million star-years; b: stars with a dim fully inside the data, per million", *ASSUMED,
        f"t016_config_sha256 {lineage['t016_config_sha256']}, code_sha256 {lineage['code_sha256']}"))
    log(NOTE)
    log(counted(cfg))
    log("a: dims per million star-years; b: stars with a dim fully inside the data, per million")
    q = d[d.hosts_set == "ruwe_below"]
    if "cell" not in q:
        log("too few hosts for a limit")
        return rows
    q = q[(q.level == cfg["levels"][0]) & (q.cell == "headline")]
    log(q[["shape", "stars_of", "stars", "b_limit_k0_in_bin", "b_limit_k0_any", "b_limit_k5_in_bin", "b_limit_k5_any"]]
        .to_string(index=False, float_format="%.3g"))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="T016: population share and completeness for the forecast")
    ap.add_argument("cmd", choices=("draw", "lookup", "inject", "limit"))
    ap.add_argument("--chain", type=Path, help="draw: root of run 3 of T005")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    ap.add_argument("--allow-dirty", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    if a.cmd == "draw" and a.chain is None:
        ap.error("draw needs --chain")
    try:
        if a.cmd == "draw":
            draw(a.chain, a.out, allow_dirty=a.allow_dirty)
        else:
            {"lookup": lookup, "inject": inject, "limit": limit}[a.cmd](a.out, a.result, allow_dirty=a.allow_dirty)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"{STEP} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
