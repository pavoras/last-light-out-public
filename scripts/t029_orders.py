"""T029: every population star in random order, not only a fifth of those with fewer than two faint visits.

    py scripts/t029_orders.py run     --table DIR --files open --out DIR [--workers 1]
    py scripts/t029_orders.py summary --table DIR --files open --out DIR --result FILE
    (test files: --files test --lock experiments/T029/lock.json)

``--table``: the finished table of ``run_search.py expected``; it is read, never written to. ``--files``: open, test, or a
file with a list of open files.

run      stars, series, statistic, blocks, number of orders and seed of every star are those of ``run_search.py expected``; only
         ``share_others`` is that of experiments/T029/config.json. All stars are computed again. The hits of those that had random
         orders before must be the same, else the run stops. OUT/FILE.npz: source_id, orders, hits. Goes on where it was stopped
summary  for the stars with a RUWE and with a missing one allowed: expected number, its limits, stars with hits, largest shares,
         probability of k or more selected stars. The numbers of the committed earlier result are first computed again from its
         part of the orders and must be the same

The interval. The expected number is the sum over all stars of p, the share of its random orders in which a star is selected; hits
divided by orders estimates it without bias. It is asked for exactly these stars, and all of them are put in random order, so that only
the finite number of orders is uncertain. The stars with n orders each have H hits together. H is a sum of independent draws, yes or no,
with unequal chances, which scatters no more than a Poisson number of the same mean. The exact Poisson limits of H, divided by n, are
therefore limits of the sum of p, however unequal the stars are. With K numbers of orders each limit takes the K-th part of the error, and
the limits are added up: ``low`` and ``high``.
``over_stars_low`` and ``over_stars_high`` come from resampling the stars. They only describe how much a few stars carry; they are no
limits and enter no probability.
The probability of k or more selected stars is that of a Poisson number (``poisson``), at the expected number and at ``high``. It cannot be
too small if k is at least that mean plus one (``bound_holds``), since every star counts once at most. ``exact`` beside it is the
probability for unequal draws, one for each star with its share of hits as chance.

The test files need the lock of T029. The guard of the final run (``lockedrun.held``) takes the lock of the final limit only and is not
used here: the lock is opened by ``testlock``, and everything read is an input of it. The table keeps the lock it was made with; that one
must be the lock of the committed earlier result.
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

import compiled; compiled.start(__name__)  # noqa: E402,E702
import run_search as RS  # noqa: E402
from run_search import B, J, LR, P, Q, R15, S, X, Y, Z, sample, testlock  # noqa: E402
from lastlightout import vproduct as VP  # noqa: E402

CONFIG = ROOT / "experiments" / "T029" / "config.json"
ENTRY = B.entry_of("t029_orders.py", *(Path(p).name for p in RS.ENTRY))
SETS = {"RUWE given": "all", "missing RUWE allowed": "missing RUWE allowed"}        # name here: name in the earlier result


def load(files, lock):
    """(settings of T029, settings of the search with all stars, earlier result or None, checked lock or None)."""
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    files = str(files)
    before = ROOT / cfg["before"][files] if files in cfg["before"] else None
    if files in LR.KINDS:
        if files != "test":
            raise testlock.LockError("open files or the test files only")
        if lock is None:
            raise testlock.LockedFile("--files test needs --lock")
        lock = testlock.open_lock(lock)
        if lock.path != cfg["lock"]:
            raise testlock.LockError(f"the test files take {cfg['lock']} only")
        lock.check(CONFIG, RS.CONFIG, before, Q.CONFIG, X.R15.CONFIG, P.MODEL, *(p for p in VP.config_files(X.R15.RULE) if p.is_file()))
    elif lock is not None:
        raise testlock.LockError("a lock belongs to the test files")
    return cfg, Y.load_config(RS.CONFIG), before and json.loads(before.read_text(encoding="utf-8")), lock


def check_table(table, search, before, lock):
    """The random orders in the table are those of the committed result, or for a list of files at least of these settings."""
    doc = json.loads((Path(table) / "expected" / P.LOCK).read_text(encoding="utf-8"))
    code, own = doc.pop("code_sha256"), doc.pop("lock_sha256", None)
    pop = X.sha(Path(table) / "population.parquet")
    if doc != {"format": "llo-search/1", "population_sha256": pop, "settings": {k: search[k] for k in RS.OWN}, **R15.settings()}:
        raise B.ChainError("random orders of other settings, or of another population")
    if (own is None) != (lock is None):
        raise B.ChainError("table with a lock for files without one, or the other way round")
    if before and (code, own, pop) != (before["code_sha256"], before.get("lock_sha256"), before["population_sha256"]):
        raise B.ChainError("the table is not that of the committed expected number")
    return pop


def start(table, files, out, lock=None, allow_dirty=False):
    """Checks before the first star is read; settings and files."""
    Q.outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, "T029")
    cfg, search, before, lock = load(files, lock)
    ranges = Y.file_list(files, lock)
    pop = check_table(table, search, before, lock)
    P.lock(out, {"format": cfg["format"], "code_sha256": git["code_sha256"], "population_sha256": pop, "settings": cfg,
                 "search": {k: search[k] for k in RS.OWN}, **R15.settings(), **LR.mark(lock)}, create=True)
    return cfg, search, before, lock, ranges, git, pop


def same_as_before(sid, orders, hits, old):
    """Stars that had random orders before; refused unless their number of orders and hits are unchanged."""
    had = old["orders"] > 0
    if not np.array_equal(old["source_id"], sid) or not np.array_equal(old["orders"][had], orders[had]):
        raise B.ChainError("other stars, or numbers of orders, than before")
    bad = int((old["hits"][had] != hits[had]).sum())
    if bad:
        raise B.ChainError(f"{bad} of {int(had.sum())} stars with other hits than before")
    return int(had.sum())


def one_file(job):
    """(stars, stars compared, seconds) of one file; None if it was there already or holds no star."""
    table, out, stem, search, share, lock = job
    path, old = Path(out) / f"{stem}.npz", Path(table) / "expected" / f"{stem}.npz"
    if path.is_file():
        return None
    t0, got = time.perf_counter(), RS.series_of(table, stem, lock)
    if got is None:
        if old.is_file():
            raise B.ChainError("a file without a star had random orders before")
        return None
    c, s = {**search["orders"], "share_others": share}, search["search"]
    sid, _, (off, t, x, p), rule = got
    f = sample.table(Path(table) / "search" / f"{stem}.parquet", columns=RS.NEEDED[:3], lock=lock).to_pandas()
    if not np.array_equal(f.source_id, sid):
        raise B.ChainError("other stars than in the search")
    _, orders = RS.strata(f.faint_all.to_numpy(), f.faint_others.to_numpy(), sid, c)
    if (orders == 0).any():
        raise B.ChainError("a star without random orders")
    hits, one, n = np.zeros(sid.size, np.int64), rule._replace(k_min=np.array([s["k_min"]])), np.diff(off)
    for times in np.unique(orders).tolist():
        i = np.flatnonzero(orders == times)
        v = np.isin(np.repeat(np.arange(n.size), n), i)
        h = Z.count(np.r_[0, np.cumsum(n[i])].astype(np.int64), t[v], x[v], p[v], Z.seeds(c["seed"], "blocks", sid[i]), times,
                    c["block_gap_d"], c["min_flux"], one, s["k_min"], [s["level"]], s["max_faint_out"], c["batch"])[0]
        hits[i] = h[:, 0, 1]
    same = same_as_before(sid, orders, hits, sample.arrays(old, lock=lock)[0])
    tmp = B.tmp_path(path)
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, source_id=sid, orders=orders, hits=hits)
    tmp.replace(path)
    return sid.size, same, time.perf_counter() - t0


def run(table, files, out, lock=None, workers=1, log=print, allow_dirty=False):
    cfg, search, _, lock, ranges, _, _ = start(table, files, out, lock, allow_dirty)
    jobs, t0, done = [(str(table), str(out), s, search, cfg["share_others"], LR.path(lock)) for s in ranges], time.perf_counter(), []
    for i, r in enumerate(Y.each(one_file, jobs, workers)):
        if r:
            done.append(r)
        if r and (len(done) in (1, 5) or len(done) % 100 == 0 or i + 1 == len(jobs)):
            stars, same, sec = map(sum, zip(*done))
            log(f"[{i + 1}/{len(jobs)}] {stars} stars, {same} compared with before and the same, "
                f"{1e3 * sec / stars:.2f} ms per star and process, {time.perf_counter() - t0:.0f} s")
    log(f"end: {len(done)} files new")
    return done


def limits(hits, orders, confidence):
    """Limits of the sum of the shares over the stars: exact Poisson limits for each number of orders, added up."""
    from scipy import stats
    kinds = np.unique(orders).tolist()
    a, low, high = (1 - confidence) / 2 / len(kinds), 0.0, 0.0
    for n in kinds:
        h = int(hits[orders == n].sum())
        low += float(stats.gamma.ppf(a, h)) / n if h else 0.0
        high += float(stats.gamma.ppf(1 - a, h + 1)) / n
    return low, high


def at_least(k, p):
    """Probability of k or more hits in independent draws with the chances ``p``."""
    below, out = np.r_[1.0, np.zeros(k - 1)], 0.0       # probability of 0 ... k-1 hits so far, and of k or more
    for x in p:
        out += below[-1] * x
        below = below * (1 - x) + np.r_[0.0, below[:-1]] * x
    return float(out)


def numbers(hits, orders, cfg, c, rng):
    """Expected number of selected stars, its limits and the probabilities; see the head of this file."""
    from scipy import stats
    a, share = (1 - c["confidence"]) / 2, hits / orders
    seen, mean = np.sort(share[hits > 0])[::-1], float(share.sum())
    low, high = limits(hits, orders, c["confidence"])
    draws = np.array([rng.poisson(1.0, seen.size) @ seen for _ in range(c["bootstrap"])])       # a description only

    def poisson(k, m):
        return {"poisson": float(stats.poisson.sf(k - 1, m)), "bound_holds": bool(k >= m + 1)}
    by = {str(n): (orders == n) for n in np.unique(orders).tolist()}
    return {"stars": int(hits.size), "orders": int(orders.sum()), "expected": mean, "low": low, "high": high,
            "over_stars_low": float(np.quantile(draws, a)), "over_stars_high": float(np.quantile(draws, 1 - a)),
            "per_million": 1e6 * mean / hits.size, "stars_with_hits": int(seen.size),
            "stars_by_orders": {n: {"stars": int(m.sum()), "hits": int(hits[m].sum()), "with_hits": int((hits[m] > 0).sum()),
                                    "expected": float(share[m].sum())} for n, m in by.items()},
            "largest_shares": seen[:cfg["largest"]].tolist(),
            "probability": {f"{k} or more": {"at_expected": {**poisson(k, mean), "exact": at_least(k, seen)}, "at_high": poisson(k, high)}
                            for k in cfg["at_least"]}}


def rng_of(c, name):
    return np.random.default_rng(int(Z.seeds(c["seed"], "bootstrap:" + name, [0])[0]))


def again(d, sets, before, c):
    """The committed earlier numbers, from the part of the orders that was made then."""
    many, orders = RS.strata(d.faint_all.to_numpy(), d.faint_others.to_numpy(), d.source_id.to_numpy(), c)
    hits = np.where(orders > 0, d.hits.to_numpy(), 0)
    for name, m in sets.items():
        old = before["sets"][SETS[name]]
        new = S.expected(hits[m], orders[m], many[m], c["bootstrap"], rng_of(c, SETS[name]), c["confidence"])
        if set(new) != set(old) or not all(np.isclose(new[k], old[k], rtol=1e-9, atol=0) for k in old):
            raise B.ChainError("the committed expected number does not come out again")


def summary(table, files, out, result, lock=None, log=print, allow_dirty=False):
    import pandas as pd
    cfg, search, before, lock, ranges, git, pop_sha = start(table, files, out, lock, allow_dirty)
    c, frames = search["orders"], []
    for s in ranges:
        path = Path(out) / f"{s}.npz"
        if path.is_file():
            frames.append(pd.DataFrame(sample.arrays(path, lock=lock)[0]))
        elif (Path(table) / "expected" / path.name).is_file():
            raise B.ChainError("files without random orders: the run is not complete")
    d = pd.concat(frames, ignore_index=True)
    s = sample.table(Path(table) / "search.parquet", total=True, columns=RS.NEEDED, lock=lock).to_pandas()
    pop = RS.population(table, RS.FLAGS, lock)
    d = d.merge(s, "left", "source_id", validate="one_to_one").merge(pop, "left", "source_id", validate="one_to_one")
    if len(d) != len(pop) or d.scatter_out.isna().any() or d.cut_neighbour.isna().any():
        raise B.ChainError("random orders and population do not fit")
    left = ~d.cut_neighbour.to_numpy(bool)
    sets = dict(zip(SETS, (left & d.ruwe_given.to_numpy(bool), left)))
    if before:
        again(d, sets, before, c)
    doc = {"format": cfg["format"], "code_sha256": git["code_sha256"], **LR.named(lock), "settings": cfg, "files": len(ranges),
           "population_sha256": pop_sha, "earlier_numbers_the_same": bool(before), "sets": {
               k: numbers(d.hits.to_numpy()[m], d.orders.to_numpy()[m], cfg, c, rng_of(c, "T029:" + k)) for k, m in sets.items()}}
    Path(result).parent.mkdir(parents=True, exist_ok=True)
    J.write_json_atomic(Path(result), B.clean_json(doc))
    log(json.dumps(doc["sets"], indent=1))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T029: random orders of all stars")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--table", type=Path, required=True)
        p.add_argument("--files", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--lock")
        p.add_argument("--allow-dirty", action="store_true")
        if name == "run":
            p.add_argument("--workers", type=int, default=1)
        else:
            p.add_argument("--result", type=Path, required=True)
    a = vars(ap.parse_args(argv))
    try:
        {"run": run, "summary": summary}[a.pop("cmd")](**a)
    except (B.ChainError, J.DirtyTreeError, testlock.LockError, testlock.LockedFile, testlock.UnknownFile) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
