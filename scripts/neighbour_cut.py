"""Neighbour cut on the population table: which stars have a disturbing source in the catalogue.

    py scripts/neighbour_cut.py fetch --out DIR --files open [--config FILE]
    py scripts/neighbour_cut.py table --out DIR --files open [--config FILE] --result FILE [--not-applied]

``--out``: folder of ``population_table.py`` with the steps ``stars`` and ``table`` done. ``--files test`` and
``--files rehearsal`` need ``--lock PATH``, as there.

fetch  for ``--group`` files at a time (a query takes about as long for four files as for one) one query that joins
       the stars with a parallax with the sources of the same level-9 pixel within 5.4 arcsec, and one or more for the
       few level-12 pixels beyond the edge of such a pixel. A synchronous reply can be cut off without an error: every
       star comes with itself as its last row, so that each population star without this row shows a cut reply; the
       other queries end with the row of one star of the group. Replies at the row limit, or stopped by the time
       limit, divide the group, then the range of ids.
       Sources in held-out cells are dropped on receipt and counted, as in T018.
table  population.parquet = stars.parquet with ``cut_neighbour`` and ``any_5arcsec``, and the counts.
       ``--not-applied`` (S1 only, for the rehearsal): both columns False, nothing is fetched

The folder neighbours belongs to one state of code and settings, for both steps.
"""
from __future__ import annotations

import argparse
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
import t016_forecast as X  # noqa: E402
from lastlightout import archive, holdout, lockedrun as LR, sample, step5 as S  # noqa: E402

CONFIG = ROOT / "experiments" / "S5" / "config.json"
FORMAT = "llo-neighbours/1"
ENTRY = B.entry_of("neighbour_cut.py", *(Path(p).name for p in Y.ENTRY))
JOINED = ["star", "apart", "source_id", "dist", "g"]
SINGLE = ["source_id", "ra", "dec", "g", "apart"]
RADIUS = 0.0015             # degrees
RANGES = 400                # ranges of ids in one query


def settings(cfg):
    return {"format": FORMAT, "min_snr": cfg["population"]["min_snr"], "neighbours": cfg["neighbours"]}


def start(out, ranges, cfg, fetching, lock=None):
    """State of the code. A population table of other settings, and parts of other code or settings, are refused."""
    Q.outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, False, "neighbours")
    Y.made_with(out, cfg, ranges, lock)
    P.lock(Path(out) / "neighbours", {**settings(cfg), "code_sha256": git["code_sha256"], **LR.mark(lock)}, create=fetching)
    return git


def between(name, ranges):
    return " OR ".join(f"{name}.source_id BETWEEN {a} AND {b}" for a, b in ranges)


def pairs_query(ranges, min_snr):
    p = 1 << S.JOIN
    dist = "DISTANCE(POINT('ICRS', n.ra, n.dec), POINT('ICRS', a.ra, a.dec))"
    return (f"SELECT a.source_id AS star, ABS(n.source_id - a.source_id) AS apart, n.source_id, {dist} AS dist, "
            f"n.phot_g_mean_mag AS g FROM gaiadr4.gaia_source AS a JOIN gaiadr4.gaia_source AS n "
            f"ON n.source_id / {p} = a.source_id / {p} WHERE ({between('a', ranges)}) "
            f"AND ({between('n', [(a >> S.JOIN << S.JOIN, ((b >> S.JOIN) + 1 << S.JOIN) - 1) for a, b in ranges])}) "
            f"AND a.parallax_over_error > {min_snr:g} AND ABS(n.dec - a.dec) < {RADIUS} AND {dist} < {RADIUS} "
            "ORDER BY star, apart DESC")


def joined(ranges, manifest, cfg):
    """All pairs of the ranges; divided, in the end at a level-9 pixel, if the reply is too long or takes too long."""
    import pandas as pd
    try:
        return Y.ask(pairs_query(ranges, cfg["population"]["min_snr"]), manifest, cfg, JOINED)
    except (B.ChainError, archive.ArchiveError) as exc:
        first, last = ranges[0]
        a, b = first >> S.JOIN, last >> S.JOIN
        if len(ranges) == 1 and a == b or not ("row limit" in str(exc) or "HTTP 408" in str(exc)):
            raise
        mid = (a + b + 1) // 2 << S.JOIN
        half = (len(ranges) + 1) // 2
        two = (ranges[:half], ranges[half:]) if len(ranges) > 1 else ([(first, mid - 1)], [(mid, last)])
        return pd.concat([joined(r, manifest, cfg) for r in two], ignore_index=True)


def sources(px, mark, manifest, cfg):
    """All sources of level-12 pixels; ``mark``: the id of a star, whose row ends every reply."""
    import pandas as pd
    parts, cuts = [], np.r_[0, np.flatnonzero(np.diff(px) != 1) + 1, len(px)]
    runs = [(px[a] << S.FINE, (px[b - 1] + 1 << S.FINE) - 1) for a, b in zip(cuts, cuts[1:])] if len(px) else []
    for i in range(0, len(runs), RANGES):
        w = " OR ".join([f"source_id BETWEEN {a} AND {b}" for a, b in runs[i:i + RANGES]] + [f"source_id = {mark}"])
        for _ in range(3):
            d = Y.ask("SELECT source_id, ra, dec, phot_g_mean_mag AS g, "
                      f"ABS(source_id - {mark}) AS apart FROM gaiadr4.gaia_source WHERE {w} ORDER BY apart DESC", manifest, cfg, SINGLE)
            if len(d) and int(d.source_id.iloc[-1]) == mark:
                break
        else:
            raise B.ChainError("a reply without its last row")
        parts.append(d)
    if not parts:
        return pd.DataFrame({k: np.empty(0, np.int64 if k == "source_id" else float) for k in SINGLE})
    return pd.concat(parts, ignore_index=True).drop_duplicates("source_id")


def match(stars, d, n, over, cfg):
    """(flags per star, counts) from the joined pairs ``d``, the sources ``n`` of the pixels beyond the edge and the
    (star, pixel) pairs ``over``."""
    import pandas as pd
    sid = stars.source_id.to_numpy()
    order = np.argsort(sid)
    d = d[np.isin(d.star.to_numpy(np.int64), sid)]
    if not np.isin(sid, d.star[d.apart == 0].to_numpy(np.int64)).all():
        raise B.ChainError("a star without its own row: the reply was cut off")
    d = d[d.apart != 0]
    star = order[np.searchsorted(sid[order], d.star.to_numpy(np.int64))]
    n = n.assign(px=n.source_id.to_numpy(np.int64) >> S.FINE)
    m = pd.DataFrame({"i": over[0], "px": over[1]}).merge(n, on="px")
    near = S.distance(stars.ra.to_numpy()[m.i], stars.dec.to_numpy()[m.i], m.ra.to_numpy(float), m.dec.to_numpy(float))
    star = np.r_[star, m.i.to_numpy(np.int64)]
    dist = np.r_[3600 * d["dist"].to_numpy(float), near]
    g, other = np.r_[d.g.to_numpy(float), m.g.to_numpy(float)], np.r_[d.source_id.to_numpy(np.int64), m.source_id.to_numpy(np.int64)]
    held = holdout.is_held_out(other)
    k = ~held & (other != sid[star])
    cut, any_ = S.flags(len(stars), stars.g_cat.to_numpy(), star[k], dist[k], g[k], cfg["neighbours"])
    return pd.DataFrame({"source_id": sid, "cut_neighbour": cut, "any_5arcsec": any_}), {
        "stars": len(stars), "cut": int(cut.sum()), "any within 5 arcsec": int(any_.sum()),
        "held-out neighbours dropped": int((held & (dist < cfg["neighbours"]["far_arcsec"])).sum())}


def fetch(ranges, out, cfg, log=print, group=4, lock=None):
    import pandas as pd
    folder, manifest, t0 = Path(out) / "neighbours", Path(out) / "neighbours_manifest.tsv", time.perf_counter()
    folder.mkdir(exist_ok=True)
    todo = [s for s in ranges if not (folder / f"{s}.parquet").is_file()
            and Y.EMPTY not in sample.doc(Path(out) / "stars" / f"{s}.json", lock=lock)]
    for i in range(0, len(todo), group):
        stems = todo[i:i + group]
        stars = {s: sample.table(Path(out) / "stars" / f"{s}.parquet", lock=lock,
                                 columns=["source_id", "ra", "dec", "g_cat"]).to_pandas() for s in stems}
        over = {s: S.beyond(d.source_id.to_numpy(), d.ra.to_numpy(), d.dec.to_numpy()) for s, d in stars.items()}
        pairs = joined([ranges[s] for s in stems], manifest, cfg)
        px = np.unique(np.concatenate([p for _, p in over.values()]))
        n = sources(px, int(pd.concat(stars.values()).source_id.iloc[0]), manifest, cfg)
        for s in stems:
            tab, counts = match(stars[s], pairs, n, over[s], cfg)
            J.write_json_atomic(folder / f"{s}.json", counts)
            tmp = B.tmp_path(folder / f"{s}.parquet")
            tab.to_parquet(tmp)
            tmp.replace(folder / f"{s}.parquet")
        if i // group in (0, 4) or i // group % 20 == 19:
            log(f"[{i + len(stems)}/{len(todo)}] {(time.perf_counter() - t0) / (i + len(stems)):.1f} s per file, requests and "
                "bytes so far {} {}".format(*Y.used(manifest)))
    log("neighbours complete")


def table(ranges, out, result, git, cfg, not_applied=False, log=print, lock=None):
    import pandas as pd
    out, counts, parts = Path(out), {}, []
    d = sample.table(out / "stars.parquet", total=True, lock=lock).to_pandas()
    if set(d.file) - set(ranges):
        raise B.ChainError("the table holds other files")
    for stem in () if not_applied else ranges:
        if Y.EMPTY in sample.doc(out / "stars" / f"{stem}.json", lock=lock):
            continue
        for k, n in sample.doc(out / "neighbours" / f"{stem}.json", lock=lock).items():
            counts[k] = counts.get(k, 0) + n
        parts.append(sample.table(out / "neighbours" / f"{stem}.parquet", lock=lock).to_pandas())
    if not_applied:
        d["cut_neighbour"] = d["any_5arcsec"] = False
    else:
        n = pd.concat(parts, ignore_index=True)
        if len(n) != len(d) or not np.array_equal(np.sort(n.source_id), np.sort(d.source_id)):
            raise B.ChainError("stars and neighbours do not fit")
        d = d.merge(n, "left", "source_id", validate="one_to_one")
    left = ~d.cut_neighbour
    requests, size = Y.used(out / "neighbours_manifest.tsv")
    tmp = B.tmp_path(out / "population.parquet")
    d.to_parquet(tmp, compression="zstd")
    tmp.replace(out / "population.parquet")
    doc = {"format": FORMAT, "applied": not not_applied, "code_sha256": git["code_sha256"], **LR.named(lock), "neighbours": cfg["neighbours"], "files": len(ranges), **counts,
           "requests": requests, "bytes": size, "population": {
               "RUWE given, before the cut": int(d.ruwe_given.sum()), "RUWE given": int((left & d.ruwe_given).sum()),
               "RUWE given, none within 5 arcsec": int((~d.any_5arcsec & d.ruwe_given).sum()),
               "missing RUWE allowed, before the cut": len(d), "missing RUWE allowed": int(left.sum())},
           "population_sha256": X.sha(out / "population.parquet")}
    Path(result).parent.mkdir(parents=True, exist_ok=True)
    J.write_json_atomic(Path(result), B.clean_json(doc))
    log(json.dumps(doc, indent=1))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Neighbour cut of the population stars")
    ap.add_argument("cmd", choices=("fetch", "table"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--not-applied", action="store_true")
    ap.add_argument("--group", type=int, default=4, help="fetch: files in one query")
    ap.add_argument("--lock", type=Path, help="committed lock, for --files test or rehearsal")
    a = ap.parse_args(argv)
    if a.cmd == "table" and a.result is None:
        ap.error("table needs --result")

    def log(s):
        print(s, flush=True)
    try:
        cfg, lock = Y.given(a.files, a.config, a.lock)
        ranges = Y.file_list(a.files, lock)
        if a.not_applied and (a.cmd == "fetch" or lock is not None or Y.extension(ranges)):
            raise B.ChainError("the cut is left out for S1 only, in the table")
        git = start(a.out, ranges, cfg, a.cmd == "fetch" or a.not_applied, lock)
        if a.cmd == "fetch":
            fetch(ranges, a.out, cfg, log, a.group, lock)
        else:
            table(ranges, a.out, a.result, git, cfg, a.not_applied, log, lock)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"neighbours refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
