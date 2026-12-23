"""Table of the population stars of a list of files: catalogue values joined with the visit series.

    py scripts/population_table.py catalogue --chain DIR [--files LIST] [--config FILE] [--out DIR]
    py scripts/population_table.py stars     --chain DIR [--files LIST] [--config FILE] [--out DIR]
    py scripts/population_table.py table     --chain DIR [--files LIST] [--config FILE] [--out DIR] --result FILE

catalogue  gaia_source by the id range of every file, parallax over error above the limit, no other condition;
           held-out and validation cells are dropped on receipt and only counted
stars      the same stars in the V files: those T015 counts, with their visits; conditions of the population
           one after the other. A missing RUWE is kept (``ruwe_given`` False), all other conditions are applied
table      stars.parquet (one row per star, no visits) and the counts

``--files``: archive paths, one per line (default: S1), or ``open`` for the open files of the extension. Test files
are refused (``testlock``), except with ``--files test --lock PATH``; ``--files rehearsal --lock PATH`` is the same
run on the validation cells of S1 (``lockedrun``). A table of either belongs to its lock. ``--chain``: root of the run with the V files (folders m1, j2) of the same files; that
of the extension is written by ``extension_series.py`` and needs a configuration with ``m1_sha256`` and
``cut_cells_sha256``. ``parts`` in the configuration: parts of the sky split that belong to the population, for S1
the development cells only, whatever is asked for; the extension uses both. Every step goes on where it was
stopped; ``--out`` belongs to one state of code and settings, its folder catalogue to one of ``catalogue_lock``.
``--out`` holds single stars and lies outside the repository. The series are read through ``sample`` only, the
archive through ``archive`` only.

Not done here: the neighbour cut (``neighbour_cut.py``), on the stars of stars.parquet (positions are in it).
A synchronous reply can be cut off without an error; every reply is therefore compared with a count of its range.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from lastlightout import archive, holdout, lockedrun as LR, sample, t016 as W, testlock, vproduct as VP  # noqa: E402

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


def held(files, lock, config):
    """The checked lock of the final run or of its rehearsal; None for all other files, which take no lock."""
    used = [Q.CONFIG, X.R15.CONFIG, P.MODEL, *(p for p in VP.config_files(X.R15.RULE) if p.is_file())]
    return LR.held(files, lock, config, used)


def given(files, config, lock):
    """(configuration, checked lock or None). The rehearsal takes the validation cells, nothing else."""
    lock, cfg = held(files, lock, config), load_config(config)
    return ({**cfg, "parts": ["val"]} if str(files) == "rehearsal" else cfg), lock


def file_list(path, lock=None):
    """{stem: (first id, last id)} of the listed files; a test file is refused without a lock."""
    if str(path) in LR.KINDS:
        if lock is None:
            raise testlock.LockedFile(f"--files {path} needs --lock")
        names = LR.files_of(path, lock)
    elif str(path) == "open":
        names = [p for p, role in testlock.roles().values() if role == "open"]
    else:
        names = [x.strip() for x in Path(path).read_text(encoding="ascii").splitlines() if x.strip()]
    lo, hi, paths, _ = testlock.ranges()
    at, out = {p: i for i, p in enumerate(paths)}, {}
    for n in names:
        if str(path) != "test":             # those are recorded when they are read
            testlock.require_open(n)
        i = at[testlock.file_of(n)[0]]
        out[PurePosixPath(n).stem] = (int(lo[i]), int(hi[i]))
    if len(out) != len(names) or not out:
        raise B.ChainError("a file is listed twice, or none")
    return dict(sorted(out.items()))


def extension(files):
    """False for files of S1, True for open files or for test files of the extension; a mixture is refused."""
    roles = {testlock.role(f) for f in files}
    if roles not in ({"s1"}, {"open"}, {"test"}):
        raise B.ChainError("files of one kind only: S1, open files or test files of the extension")
    return roles != {"s1"}


def visit_files(chain, files, git, cfg, series=True, lock=None):
    """(stamps by stem, salt of the split) of the V files; for the extension without stamps if not ``series``.
    Those of the extension were made with the frozen settings of S1: its M1, the same for all files, and the list of
    cut cells of the extension."""
    if extension(files):
        m1, frozen = B.m1_lineage(Path(chain) / "m1")
        want = {"m1_sha256": cfg["m1_sha256"], "config_sha256": m1["frozen_config_sha256"],
                "cut_cells_sha256": cfg["cut_cells_sha256"]}

        def check(stem, st):
            if any(st["want"].get(k) != v for k, v in want.items()):
                raise B.ChainError("x: visit series of other settings")
            if lock is not None and st.get("record", {}).get("lock_sha256") != lock.sha256:
                raise B.ChainError("x: visit series of another lock (make them again: extension_series.py with this lock)")
        if m1["content_sha256"] != want["m1_sha256"]:
            raise B.ChainError("the settings are not those frozen on S1")
        shards = [{"name": f"{f}.parquet"} for f in files]
        j2 = B.shard_stamps(Path(chain) / "j2", "J2", shards, check, lock=lock) if series else None
        return j2, json.loads(Path(frozen).read_text(encoding="utf-8"))["devval_salt"]
    if cfg.get("parts", ["dev"]) != (["dev"] if lock is None else ["val"]):
        raise B.ChainError("validation cells of S1: only for the rehearsal, and nothing else there")
    if lock is not None and B.m1_lineage(Path(chain) / "m1")[0]["content_sha256"] != cfg["m1_sha256"]:
        raise B.ChainError("the settings are not those frozen on S1")
    _, j2, _, salt = Q.context(chain, git)
    if not set(files) <= set(j2):
        raise B.ChainError("files without visit series in this chain")
    return j2, salt


def settings(cfg):
    keep = {k: cfg[k] for k in ("population", "parts", "m1_sha256", "cut_cells_sha256") if k in cfg}
    return {"format": FORMAT, "columns": COLUMNS, **keep, **X.R15.settings()}


def start(chain, files, out, cfg, allow_dirty, series=True, lock=None):
    Q.outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    ranges = file_list(files, lock)
    j2, salt = visit_files(chain, ranges, git, cfg, series, lock)
    P.lock(Path(out) / "catalogue", catalogue_lock(salt, cfg), create=not series)
    if series:
        of_this_lock(out, lock)
        P.lock(out, {**settings(cfg), "code_sha256": git["code_sha256"], **LR.mark(lock)}, create=True)
    return git, ranges, j2, salt


def catalogue_lock(salt, cfg):
    """What decides which values are asked for and stored: columns, limit of the parallax ratio, parts and salt of the
    split, and as code the functions of the step and the modules for the archive, the held-out cells and the split.
    Other changes of the code leave the fetched values valid."""
    code = J.code_sha256(ROOT, [f"src/lastlightout/{m}.py" for m in ("archive", "holdout", "s1draw", "vproduct")])
    own = "".join(inspect.getsource(f) for f in (where, ask, fetch_range, drop_closed, catalogue))
    return {"format": "llo-catalogue/1", "columns": COLUMNS, "min_snr": cfg["population"]["min_snr"],
            "parts": cfg.get("parts", ["dev"]), "salt": salt, "code_sha256": hashlib.sha256((code + own).encode()).hexdigest()}


def of_this_lock(out, lock):
    """Refuse a folder that was begun with another lock, or without one."""
    path = Path(out) / P.LOCK
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("lock_sha256") != LR.mark(lock).get("lock_sha256"):
        raise B.ChainError(f"the population table in {out} belongs to another lock, or to none. A new lock needs a new folder; only "
                           "catalogue and catalogue_manifest.tsv may be copied to it")


def made_with(out, cfg, ranges=(), lock=None):
    """Refuse a folder of other settings; its code may be older. Returns the sha256 of that code, if it is stated.
    The table of S1 files always is that of the development cells and has no settings of the extension, except in a rehearsal.
    A table made with a lock is used with that lock only, any other table without one."""
    if lock is None and ranges and not extension(ranges):
        cfg = {"population": cfg["population"]}
    of_this_lock(out, lock)
    doc = json.loads((Path(out) / P.LOCK).read_text(encoding="utf-8"))
    code = doc.pop("code_sha256", None)
    doc.pop("lock_sha256", None)
    if doc != settings(cfg):
        raise B.ChainError("the population table was made with other settings")
    return code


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
    """All rows of one range; asked again if the number of rows is not that of the count, divided if there are too
    many for one reply."""
    import pandas as pd
    w = where(first, last, cfg)
    n = int(ask("SELECT COUNT(*) AS n " + w, manifest, cfg, ["n"]).n.iloc[0])
    if n >= archive.TAP_ROW_CAP:
        if first == last:
            raise B.ChainError("one id with a reply at the row limit")
        mid = (first + last) // 2
        d = pd.concat([fetch_range(a, b, manifest, cfg, tries) for a, b in ((first, mid), (mid + 1, last))], ignore_index=True)
        if len(d) != n:
            raise B.ChainError(f"{len(d)} rows received in parts, {n} counted")
        return d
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


def drop_closed(d, salt, parts=("dev",)):
    """(rows of open cells of these parts of the split, counts)."""
    held = holdout.is_held_out(d.source_id.to_numpy())
    cell, inv = np.unique(d.source_id.to_numpy() >> 43, return_inverse=True)
    val = VP.cell_partition(cell, salt).astype(bool)[inv] & ~held
    keep = d[~held & (np.isin("dev", parts) & ~val | np.isin("val", parts) & val)].sort_values("source_id").reset_index(drop=True)
    return keep, {"rows": len(d), "held_out": int(held.sum()), "validation": int(val.sum()), "kept": len(keep)}


def catalogue(ranges, salt, out, cfg, log=print):
    folder, manifest, t0, new = Path(out) / "catalogue", Path(out) / "catalogue_manifest.tsv", time.perf_counter(), 0
    folder.mkdir(exist_ok=True)
    for i, (stem, (a, b)) in enumerate(ranges.items()):
        path = folder / f"{stem}.parquet"
        if path.is_file():
            continue
        d, counts = drop_closed(fetch_range(a, b, manifest, cfg), salt, cfg.get("parts", ["dev"]))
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


def check_part(sid, salt, part):
    """Refuse held-out cells and cells of the other part."""
    if part == "dev":
        return P.check_dev(sid, salt)
    VP.assert_open(sid)
    if not VP.cell_partition(np.unique(sid >> 43), salt).all():
        raise B.ChainError("a source of a development cell in a validation file")


def each(fn, jobs, workers=1):
    """fn(job) of every job, in this process or in several (each job is one file)."""
    if workers <= 1:
        yield from map(fn, jobs)
        return
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), J.low_priority) as ex:
        yield from ex.map(fn, jobs)


def stars_of(job):
    """The population stars of one file; False if they are there already."""
    import pandas as pd
    import pyarrow as pa
    chain, out, stem, files, salt, cfg, lock = job
    folder = Path(out) / "stars"
    path = folder / f"{stem}.parquet"
    if path.is_file():
        return False
    d = sample.table(Path(out) / "catalogue" / f"{stem}.parquet", lock=lock).to_pandas()
    model, tcfg, rows, lens, sers, counts, seen = X.model(), Q.load_config(), [], [], [], {}, 0
    for part in cfg.get("parts", ["dev"]):
        h, v = B.read_v_verified(Path(chain) / "j2", stem, part, files, lock=lock)
        check_part(h["source_id"].astype(np.int64), salt, part)
        seen += len(h["source_id"])
        if np.isin(h["source_id"], d.source_id.to_numpy()).any():
            r, n, ser, c = join(d, h, v, model, tcfg, cfg)
            rows.append(r)
            lens.append(n)
            sers.append(ser)
            counts = {k: counts.get(k, 0) + c[k] for k in c}
    if not rows:
        # a file without a whole cell of the population (cells cut by its ends are left out of the visit files)
        if seen > MANY:
            raise B.ChainError(f"no star with a parallax in {stem}")
        J.write_json_atomic(folder / f"{stem}.json", {EMPTY: 1})
        return True
    o = pa.array(np.r_[0, np.cumsum(np.concatenate(lens))].astype(np.int32))
    tab = pa.Table.from_pandas(pd.concat(rows, ignore_index=True), preserve_index=False)
    for k in X.SERIES:
        tab = tab.append_column(f"v_{k}", pa.ListArray.from_arrays(o, pa.array(np.concatenate([s[k] for s in sers]))))
    J.write_json_atomic(folder / f"{stem}.json", counts)
    X.write_parquet(tab, path)
    return True


def stars(chain, ranges, j2, salt, out, cfg, log=print, workers=1, lock=None):
    (Path(out) / "stars").mkdir(exist_ok=True)
    t0, new = time.perf_counter(), 0
    jobs = [(str(chain), str(out), stem, j2[stem]["files"], salt, cfg, LR.path(lock)) for stem in ranges]
    for i, done in enumerate(each(stars_of, jobs, workers)):
        new += done
        if done and (new == 5 or new % 40 == 0):
            log(f"[{i + 1}/{len(ranges)}] {(time.perf_counter() - t0) / new:.1f} s per file")
    log("stars complete")


# ------------------------------------------------------------------ table
def table(ranges, out, result, git, cfg, log=print, lock=None):
    import pyarrow as pa
    out, counts, tabs = Path(out), {}, []
    for stem in ranges:
        for folder in ("catalogue", "stars"):
            for k, n in sample.doc(out / folder / f"{stem}.json", lock=lock).items():
                c = counts.setdefault(folder, {})
                c[k] = c.get(k, 0) + n
        if EMPTY in sample.doc(out / "stars" / f"{stem}.json", lock=lock):
            continue
        t = sample.table(out / "stars" / f"{stem}.parquet", lock=lock)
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
    doc = {"format": FORMAT, "code_sha256": git["code_sha256"], **LR.named(lock), "settings": settings(cfg), "files": len(ranges),
           "files_sha256": hashlib.sha256("".join(f"{s}\n" for s in ranges).encode()).hexdigest(),
           "requests": requests, "bytes": size, **counts, "stars_sha256": X.sha(out / "stars.parquet"),
           "_note": "before the neighbour cut"}
    Path(result).parent.mkdir(parents=True, exist_ok=True)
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
    ap.add_argument("--workers", type=int, default=1, help="stars: number of processes")
    ap.add_argument("--lock", type=Path, help="committed lock, for --files test or rehearsal")
    a = ap.parse_args(argv)
    if a.cmd == "table" and a.result is None:
        ap.error("table needs --result")

    def log(s):
        print(s, flush=True)
    try:
        cfg, lock = given(a.files, a.config, a.lock)
        git, ranges, j2, salt = start(a.chain, a.files, a.out, cfg, False, a.cmd != "catalogue", lock)
        if a.cmd == "catalogue":
            catalogue(ranges, salt, a.out, cfg, log)
        elif a.cmd == "stars":
            stars(a.chain, ranges, j2, salt, a.out, cfg, log, a.workers, lock)
        else:
            table(ranges, a.out, a.result, git, cfg, log, lock)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"{STEP} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
