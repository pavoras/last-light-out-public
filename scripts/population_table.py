"""Table of the population stars of a list of files: catalogue values joined with the visit series.

    py scripts/population_table.py catalogue --chain DIR [--files LIST] [--config FILE] [--out DIR]
    py scripts/population_table.py stars     --chain DIR [--files LIST] [--config FILE] [--out DIR]
    py scripts/population_table.py table     --chain DIR [--files LIST] [--config FILE] [--out DIR] --result FILE

catalogue  gaia_source by the id range of every file, parallax over error above the limit, no other condition;
           held-out and validation cells are dropped on receipt and only counted
stars      the same stars in the V files: those T015 counts, with their visits; conditions of the population
           one after the other. A missing RUWE is kept (``ruwe_given`` False), all other conditions are applied
table      stars.parquet (one row per star, no visits) and the counts

``--files``: archive paths, one per line (default: S1). Test files are refused (``testlock``). ``--chain``: root
of the run with the V files (folders m1, j2) of the same files; for files beyond S1 ``visit_files`` is the one
place that has to know their stamps. Every step goes on where it was stopped. ``--out`` holds single stars and
lies outside the repository. The series are read through ``sample`` only, the archive through ``archive`` only.

Not done here: the neighbour cut. Its place is after ``table``, on the stars of stars.parquet (positions are in it).
A synchronous reply can be cut off without an error; every reply is therefore compared with a count of its range.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t015_lookup as L  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import archive, holdout, sample, t016 as W, testlock, vproduct as VP  # noqa: E402

EMPTY, MANY = "files without a star", 1000
STEP, FORMAT = "population", "llo-population/1"
CONFIG = ROOT / "experiments" / "T022" / "config.json"
FILES = ROOT / "experiments" / "S1" / "files.txt"
DEFAULT_OUT = Path("F:/LastLightOut/runs/T022")
ENTRY = B.entry_of("population_table.py", *(Path(p).name for p in X.ENTRY))
# parallax_error is parallax / snr, the galactic latitude follows from the position: not asked for, to save bytes
COLUMNS = "parallax_over_error AS snr, parallax, phot_g_mean_mag AS g_cat, bp_rp, ruwe, logg, ra, dec"
NAMES = ["source_id", *(c.split(" AS ")[-1].strip() for c in COLUMNS.split(","))]
NUMBERS = NAMES[1:]


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_list(path):
    """{stem: (first id, last id)} of the listed files; a test file is refused."""
    names = [x.strip() for x in Path(path).read_text(encoding="ascii").splitlines() if x.strip()]
    lo, hi, paths, _ = testlock.ranges()
    at, out = {p: i for i, p in enumerate(paths)}, {}
    for n in names:
        testlock.require_open(n)
        i = at[testlock.file_of(n)[0]]
        out[PurePosixPath(n).stem] = (int(lo[i]), int(hi[i]))
    if len(out) != len(names) or not out:
        raise B.ChainError("a file is listed twice, or none")
    return dict(sorted(out.items()))


def visit_files(chain, files, git):
    """(stamps by stem, salt of the split) of the V files."""
    _, j2, _, salt = Q.context(chain, git)
    if not set(files) <= set(j2):
        raise B.ChainError("files without visit series in this chain")
    return j2, salt


def settings(cfg):
    keep = {k: cfg[k] for k in ("population",)}
    return {"format": FORMAT, "columns": COLUMNS, **keep, **X.R15.settings()}


def start(chain, files, out, cfg, allow_dirty):
    Q.outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    ranges = file_list(files)
    j2, salt = visit_files(chain, ranges, git)
    P.lock(out, settings(cfg), create=True)
    return git, ranges, j2, salt


# ------------------------------------------------------------------ catalogue
def where(first, last, cfg):
    return (f"FROM gaiadr4.gaia_source WHERE source_id BETWEEN {first} AND {last} "
            f"AND parallax_over_error > {cfg['population']['min_snr']:g}")


def used(manifest):
    """(requests, bytes) so far."""
    if not Path(manifest).is_file():
        return 0, 0
    with open(manifest, encoding="utf-8") as f:
        rows = [line.split("\t") for line in f][1:]
    return len(rows), sum(int(r[1]) for r in rows)


def ask(query, manifest, cfg, names):
    n, size = used(manifest)
    if n >= cfg["limits"]["requests"] or size >= cfg["limits"]["bytes"]:
        raise B.ChainError(f"limit of the look-up reached: {n} requests, {size} bytes")
    d, _, capped = archive.tap_sync(query, timeout=100, retries=4, backoff=15, manifest_path=str(manifest))
    if capped:
        raise B.ChainError("reply at the row limit: divide the range")
    if list(d.columns) != names:
        raise B.ChainError("reply with other columns")
    return d


def fetch_range(first, last, manifest, cfg, tries=3):
    """All rows of one range; asked again if the number of rows is not that of the count."""
    w = where(first, last, cfg)
    n = int(ask("SELECT COUNT(*) AS n " + w, manifest, cfg, ["n"]).n.iloc[0])
    for _ in range(tries):
        d = ask(f"SELECT source_id, {COLUMNS} {w}", manifest, cfg, NAMES)
        if len(d) == n:
            break
    else:
        raise B.ChainError(f"{len(d)} rows received, {n} counted")
    d["source_id"] = d.source_id.astype(np.int64)
    d[NUMBERS] = d[NUMBERS].astype(np.float64)
    d["parallax_error"] = d.parallax / d.snr
    if n and (d.source_id.duplicated().any() or d.source_id.min() < first or d.source_id.max() > last or not
              (d.snr > cfg["population"]["min_snr"]).all()):
        raise B.ChainError("a reply with other sources")
    return d


def drop_closed(d, salt):
    """(rows of open development cells, counts)."""
    held = holdout.is_held_out(d.source_id.to_numpy())
    cell, inv = np.unique(d.source_id.to_numpy() >> 43, return_inverse=True)
    val = VP.cell_partition(cell, salt).astype(bool)[inv] & ~held
    keep = d[~held & ~val].sort_values("source_id").reset_index(drop=True)
    return keep, {"rows": len(d), "held_out": int(held.sum()), "validation": int(val.sum()), "kept": len(keep)}


def catalogue(ranges, salt, out, cfg, log=print):
    folder, manifest, t0, new = Path(out) / "catalogue", Path(out) / "catalogue_manifest.tsv", time.perf_counter(), 0
    folder.mkdir(exist_ok=True)
    for i, (stem, (a, b)) in enumerate(ranges.items()):
        path = folder / f"{stem}.parquet"
        if path.is_file():
            continue
        d, counts = drop_closed(fetch_range(a, b, manifest, cfg), salt)
        J.write_json_atomic(folder / f"{stem}.json", counts)
        tmp = B.tmp_path(path)
        d.to_parquet(tmp)
        tmp.replace(path)
        new += 1
        if new in (1, 5) or new % 20 == 0:
            log(f"[{i + 1}/{len(ranges)}] {counts['rows']} rows, {(time.perf_counter() - t0) / new:.1f} s per range, "
                "requests and bytes so far {} {}".format(*used(manifest)))
    log("catalogue complete")


# ------------------------------------------------------------------ stars
def population(d, cfg):
    """(mask with missing RUWE allowed, counts of the conditions one after the other)."""
    p = cfg["population"]
    many = (d.visits >= p["min_visits"]) & (d.snr > p["min_snr"])
    main = many & (d.kind == "main_sequence")
    ruwe = W.ruwe_class(d, p)
    one, two = W.members(d, p)
    return two, {"parallax ratio, counted by T015": len(d), "and visits": int(many.sum()),
                 **{f"of these {k}": int((many & (d.kind == k)).sum()) for k in ("no_colour", "white_dwarf", "evolved")},
                 "and main sequence": int(main.sum()), "and RUWE": int(one.sum()),
                 "RUWE missing": int((main & (ruwe == "missing")).sum()), "RUWE above": int((main & (ruwe == "above")).sum())}


def join(d, h, v, model, tcfg, cfg):
    """(rows of the population stars, visits per star, series, counts) of one file."""
    keep = np.isin(h["source_id"], d.source_id.to_numpy())
    col, n, ser = W.series(*B.subset_v(h, v, keep), model[0], tcfg, model[1])
    off = np.r_[0, np.cumsum(n)].astype(np.int64)
    import pandas as pd
    r = pd.DataFrame(col).merge(d, "left", "source_id", validate="one_to_one")
    r["kind"], r["mg"] = L.kinds(r)
    mask, counts = population(r, cfg)
    r["ruwe_given"] = r.ruwe.notna()
    vis = np.repeat(mask, np.diff(off))
    return r[mask].reset_index(drop=True), n[mask], {k: a[vis] for k, a in ser.items()}, \
        {"in the visit file": int(keep.sum()), **counts}


def stars(chain, ranges, j2, salt, out, cfg, log=print):
    import pyarrow as pa
    folder, model, tcfg = Path(out) / "stars", X.model(), Q.load_config()
    folder.mkdir(exist_ok=True)
    t0, new = time.perf_counter(), 0
    for i, stem in enumerate(ranges):
        path = folder / f"{stem}.parquet"
        if path.is_file():
            continue
        d = sample.table(Path(out) / "catalogue" / f"{stem}.parquet").to_pandas()
        h, v = B.read_v_verified(Path(chain) / "j2", stem, "dev", j2[stem]["files"])
        P.check_dev(h["source_id"].astype(np.int64), salt)
        if not np.isin(h["source_id"], d.source_id.to_numpy()).any():
            # a file without a whole development cell (cells cut by its ends are left out of the visit files)
            if len(h["source_id"]) > MANY:
                raise B.ChainError(f"no star with a parallax in {stem}")
            J.write_json_atomic(folder / f"{stem}.json", {EMPTY: 1})
            continue
        r, n, ser, counts = join(d, h, v, model, tcfg, cfg)
        o = pa.array(np.r_[0, np.cumsum(n)].astype(np.int32))
        tab = pa.Table.from_pandas(r, preserve_index=False)
        for k in X.SERIES:
            tab = tab.append_column(f"v_{k}", pa.ListArray.from_arrays(o, pa.array(ser[k])))
        J.write_json_atomic(folder / f"{stem}.json", counts)
        X.write_parquet(tab, path)
        new += 1
        if new == 5 or new % 40 == 0:
            log(f"[{i + 1}/{len(ranges)}] {(time.perf_counter() - t0) / new:.1f} s per file")
    log("stars complete")


# ------------------------------------------------------------------ table
def table(ranges, out, result, git, cfg, log=print):
    import pyarrow as pa
    out, counts, tabs = Path(out), {}, []
    for stem in ranges:
        for folder in ("catalogue", "stars"):
            for k, n in sample.doc(out / folder / f"{stem}.json").items():
                c = counts.setdefault(folder, {})
                c[k] = c.get(k, 0) + n
        if EMPTY in sample.doc(out / "stars" / f"{stem}.json"):
            continue
        t = sample.table(out / "stars" / f"{stem}.parquet")
        tabs.append(t.select([c for c in t.column_names if not c.startswith("v_")]).append_column(
            "file", pa.array([stem] * t.num_rows, pa.string())))
    tab = pa.concat_tables(tabs, promote_options="permissive").combine_chunks()
    sid = tab.column("source_id").to_numpy()
    if holdout.is_held_out(sid).any() or np.unique(sid).size != sid.size:
        raise B.ChainError("held-out source, or a source in two files")
    c = counts["stars"]
    if tab.num_rows != c["and RUWE"] + c["RUWE missing"]:
        raise B.ChainError("rows and counts disagree")
    X.write_parquet(tab, out / "stars.parquet")
    requests, size = used(out / "catalogue_manifest.tsv")
    doc = {"format": FORMAT, "code_sha256": git["code_sha256"], "settings": settings(cfg), "files": len(ranges),
           "files_sha256": hashlib.sha256("".join(f"{s}\n" for s in ranges).encode()).hexdigest(),
           "requests": requests, "bytes": size, **counts, "stars_sha256": X.sha(out / "stars.parquet"),
           "_note": "before the neighbour cut"}
    J.write_json_atomic(Path(result), B.clean_json(doc))
    log(json.dumps(doc, indent=1))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Population stars of a list of files")
    ap.add_argument("cmd", choices=("catalogue", "stars", "table"))
    ap.add_argument("--chain", type=Path, required=True)
    ap.add_argument("--files", type=Path, default=FILES)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--result", type=Path, help="table: JSON file for the counts")
    a = ap.parse_args(argv)
    if a.cmd == "table" and a.result is None:
        ap.error("table needs --result")

    def log(s):
        print(s, flush=True)
    try:
        cfg = load_config(a.config)
        git, ranges, j2, salt = start(a.chain, a.files, a.out, cfg, False)
        if a.cmd == "catalogue":
            catalogue(ranges, salt, a.out, cfg, log)
        elif a.cmd == "stars":
            stars(a.chain, ranges, j2, salt, a.out, cfg, log)
        else:
            table(ranges, a.out, a.result, git, cfg, log)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"{STEP} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
