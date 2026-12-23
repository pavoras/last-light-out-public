"""Run statistic of the population stars, number expected from random order, and the closed list of selected stars.

    py scripts/run_search.py search   --table DIR --files open [--config FILE] [--workers 1]
    py scripts/run_search.py expected --table DIR --files open [--config FILE] [--workers 1] --result FILE
    py scripts/run_search.py reveal   --table DIR [--files open]
    py scripts/run_search.py check-s1 --table DIR [--t015 DIR]

``--table``: folder of ``population_table.py`` and ``neighbour_cut.py`` with population.parquet.

search    the statistic of every population star, before and after the neighbour cut, goes to DIR/search/<file>.parquet,
          the selected ones (column ``selected``: level, rule on faint visits outside the run, neighbour cut) with all
          others to DIR/search.parquet. Printed are the end of the work and the sha256 of that file, nothing else: the
          file holds all stars, so that not even its size tells how many are selected
expected  the residuals of every star with two or more faint visits, by either count, are put in random order many
          times, those of a sample of the others a few times (``lastlightout.t022``); the expected number of selected
          stars, with an interval from resampling the stars, for all stars, for comparable stars and with missing RUWE
          allowed. Of the search only the counts of faint visits and the scatter outside the run are read
reveal    number and identity of the selected stars, those of the deciding comparable set first. Refused unless
          experiments/S6/settings.json has the keys of ``KEYS``: format, search_sha256 (printed by ``search``),
          s5_config_sha256 and expected_sha256 (experiments/S5/config.json and expected.json), deciding_case (that of
          the configuration), completeness_settings and completeness_results (two files in experiments/S6/, paths from
          the root of the repository) and their completeness_settings_sha256 and completeness_results_sha256. All five
          files must be committed and unchanged; hashes are those of the committed bytes. Table, neighbours, search
          and expected number must have been made with that configuration, the last two with the code in use. Every
          opening is written to DIR/revealed.jsonl; one with other files or code than the first is refused. The selected
          stars with all printed columns then also stand in DIR/survivors.parquet
check-s1  S1 only: the stars selected without the neighbour cut are those of T015 and T019, and their number that of T022

``--files test --lock PATH`` and ``--files rehearsal --lock PATH`` (all but check-s1): the test files, or the validation
cells of S1, with a committed lock (``lockedrun``). ``reveal`` then also needs their expected number, committed as the
file of ``NUMBERS``, and their completeness, committed as the file of ``COMPLETE``, both of the table that is opened, and
search, table and expected number of the same lock. For the test files it also refuses what ``s9_limit.py limit`` would
refuse afterwards (``last_step``). It opens the list once: the opening is written down, for the test files also in ``ONCE``
in the repository, before any file with selected stars exists. Only an opening that was stopped before survivors.parquet
was there can be completed, with the same lock and files; this adds a line with ``completion``. Every other call is refused,
also when the record is gone from the disk but stands in the history of the repository.

Both long steps go on where they were stopped, file by file. A folder belongs to one state of code and settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import compiled; compiled.start(__name__)  # noqa: E402,E702
import neighbour_cut as N  # noqa: E402
import population_table as Y  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t015_runs as R15  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import lockedrun as LR, sample, step5 as S, t016 as W, t022 as Z, testlock  # noqa: E402

CONFIG = ROOT / "experiments" / "S5" / "config.json"
EXPECTED = ROOT / "experiments" / "S5" / "expected.json"
SETTINGS = ROOT / "experiments" / "S6" / "settings.json"
SETTINGS_FORMAT = "llo-step6/1"
COMPLETENESS = LR.COMPLETENESS
NUMBERS = {"test": "experiments/S9/expected.json", "rehearsal": "experiments/S8/expected.json"}
COMPLETE = {"test": "experiments/S9/completeness_test.json", "rehearsal": "experiments/S8/completeness_rehearsal.json"}
ONCE = "experiments/S9/revealed.jsonl"
KEYS = ("format", "search_sha256", "s5_config_sha256", "deciding_case", *COMPLETENESS,
        *(f"{k}_sha256" for k in COMPLETENESS), "expected_sha256")
ENTRY = B.entry_of("run_search.py", "compiled.py", "neighbour_cut.py", *(Path(p).name for p in Y.ENTRY))
OWN = ("search", "orders", "comparable")
NEEDED = ["source_id", "faint_all", "faint_others", "scatter_out"]
FLAGS = ["source_id", "ruwe_given", "cut_neighbour", "any_5arcsec"]
PLACE = ["ra", "dec", "bp_rp", "parallax"]


def start(table, files, cfg, allow_dirty=False, lock=None):
    Q.outside_repo(table)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, "search")
    ranges = Y.file_list(files, lock)
    same_settings(table, cfg, ranges, lock)
    pop = Path(table) / "population.parquet"
    folder = Path(table) / "search"
    P.lock(folder, {"format": "llo-search/1", "code_sha256": git["code_sha256"], "population_sha256": X.sha(pop),
                    "settings": {k: cfg[k] for k in OWN}, **R15.settings(), **LR.mark(lock)}, create=True)
    return git, ranges


def same_settings(table, cfg, ranges=(), lock=None):
    """Refuse a population table, or neighbours, of other settings than those of the configuration, or of another lock."""
    Y.made_with(table, cfg, ranges, lock)
    doc = json.loads((Path(table) / "neighbours" / P.LOCK).read_text(encoding="utf-8"))
    if any(doc.get(k) != v for k, v in N.settings(cfg).items()):
        raise B.ChainError("the neighbours were made with other settings")
    if doc.get("lock_sha256") != LR.mark(lock).get("lock_sha256"):
        raise B.ChainError("the neighbours belong to another lock, or to none; a new lock needs a new folder")


def series_of(table, stem, lock=None):
    """(ids, described run, merged series, rule) of the stars of one file; None for a file without a star."""
    path = Path(table) / "stars" / f"{stem}.parquet"
    if not path.is_file():
        if Y.EMPTY in sample.doc(path.with_suffix(".json"), lock=lock):
            return None
        raise B.ChainError("stars of a file are missing")
    t = sample.table(path, lock=lock, columns=["source_id", "g", *(f"v_{k}" for k in X.SERIES)]).combine_chunks()
    c = {k: t.column(f"v_{k}").combine_chunks() for k in X.SERIES}
    off = np.r_[0, np.cumsum(c["t"].value_lengths().to_numpy())].astype(np.int64)
    model, rule = X.model()
    a, merged = W.described(off, *(c[k].flatten().to_numpy() for k in X.SERIES), model, Q.load_config(), rule, 4)
    if not np.array_equal(a["median"], t.column("g").to_numpy()):
        raise B.ChainError("other median G")
    return t.column("source_id").to_numpy(), a, merged, rule


# ------------------------------------------------------------------ search
def search_file(job):
    import pandas as pd
    import pyarrow as pa
    table, stem, lock = job
    path = Path(table) / "search" / f"{stem}.parquet"
    if path.is_file():
        return False
    got = series_of(table, stem, lock)
    if got is None:
        return False
    sid, a, (off, t, x, p), rule = got
    faint = Z.faint_visits(off, x, p, rule.l_min, rule.faint_mag, rule.s_min, rule.cn, rule.min_outside, rule.min_outside_frac)
    d = pd.DataFrame({"source_id": sid, **a, "faint_all": faint[:, 0], "faint_others": faint[:, 1],
                      "scatter_out": S.scatter_outside(off, t, x, a["t_first"], a["t_last"])})
    X.write_parquet(pa.Table.from_pandas(d, preserve_index=False), path)
    return True


def search(table, ranges, cfg, log=print, workers=1, lock=None):
    import pyarrow as pa
    c, t0, new, out = cfg["search"], time.perf_counter(), 0, Path(table) / "search.parquet"
    if c["k_min"] != 4:
        raise B.ChainError("the statistic is that of four faint visits")
    for i, done in enumerate(Y.each(search_file, [(str(table), s, LR.path(lock)) for s in ranges], workers)):
        new += done
        if done and (new == 5 or new % 100 == 0):
            log(f"[{i + 1}/{len(ranges)}] {(time.perf_counter() - t0) / new:.1f} s per file")
    d = pa.concat_tables([sample.table(p, lock=lock) for p in (Path(table) / "search" / f"{s}.parquet" for s in ranges) if p.is_file()])
    pop = population(table, FLAGS, lock).sort_values("source_id")
    order = np.argsort(d.column("source_id").to_numpy())
    if not np.array_equal(d.column("source_id").to_numpy()[order], pop.source_id):
        raise B.ChainError("search and population do not fit")
    d = d.take(pa.array(order))
    for k in FLAGS[1:]:
        d = d.append_column(k, pa.array(pop[k].to_numpy(bool)))
    d = d.append_column("selected", pa.array((d.column("L").to_numpy() >= c["level"]) & ~pop.cut_neighbour.to_numpy(bool)
                                             & (d.column("n_faint_out").to_numpy() <= c["max_faint_out"])))
    X.write_parquet(d, out)
    sha = X.sha(out)
    log(f"search done, sha256 {sha}")
    return sha


def population(table, columns, lock=None):
    return sample.table(Path(table) / "population.parquet", total=True, columns=columns, lock=lock).to_pandas()


# ------------------------------------------------------------------ expected number
def strata(faint_all, faint_others, sid, c):
    """(stars with few or more faint visits by either count, orders per star)."""
    many = np.maximum(faint_all, faint_others) >= c["few"]
    drawn = W.hashes(c["seed"], sid) < c["share_others"]
    return many, np.where(many, c["each"], np.where(drawn, c["each_other"], 0))


def expected_file(job):
    table, stem, cfg, lock = job
    path, c, s = Path(table) / "expected" / f"{stem}.npz", cfg["orders"], cfg["search"]
    if path.is_file():
        return False
    got = series_of(table, stem, lock)
    if got is None:
        return False
    sid, _, (off, t, x, p), rule = got
    f = sample.table(Path(table) / "search" / f"{stem}.parquet", columns=NEEDED[:3], lock=lock).to_pandas()
    if not np.array_equal(f.source_id, sid):
        raise B.ChainError("other stars than in the search")
    _, orders = strata(f.faint_all.to_numpy(), f.faint_others.to_numpy(), sid, c)
    hits, one = np.zeros(sid.size, np.int64), rule._replace(k_min=np.array([s["k_min"]]))
    n = np.diff(off)
    for times in np.unique(orders[orders > 0]).tolist():
        i = np.flatnonzero(orders == times)
        v = np.isin(np.repeat(np.arange(n.size), n), i)
        h = Z.count(np.r_[0, np.cumsum(n[i])].astype(np.int64), t[v], x[v], p[v], Z.seeds(c["seed"], "blocks", sid[i]), times,
                    c["block_gap_d"], c["min_flux"], one, s["k_min"], [s["level"]], s["max_faint_out"], c["batch"])[0]
        hits[i] = h[:, 0, 1]
    tmp = B.tmp_path(path)
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, source_id=sid, orders=orders, hits=hits)
    tmp.replace(path)
    return True


def expected(table, ranges, cfg, result, log=print, workers=1, held=None):
    import pandas as pd
    (Path(table) / "expected").mkdir(exist_ok=True)
    lock = json.loads((Path(table) / "search" / P.LOCK).read_text(encoding="utf-8"))
    P.lock(Path(table) / "expected", lock, create=True)
    c, t0, new = cfg["orders"], time.perf_counter(), 0
    for i, done in enumerate(Y.each(expected_file, [(str(table), s, cfg, LR.path(held)) for s in ranges], workers)):
        new += done
        if done and (new == 5 or new % 100 == 0):
            log(f"[{i + 1}/{len(ranges)}] {(time.perf_counter() - t0) / new:.1f} s per file")
    paths = [p for p in (Path(table) / "expected" / f"{s}.npz" for s in ranges) if p.is_file()]
    d = pd.concat([pd.DataFrame(sample.arrays(p, lock=held)[0]) for p in paths], ignore_index=True)
    s = sample.table(Path(table) / "search.parquet", total=True, columns=NEEDED, lock=held).to_pandas()
    pop = population(table, [*FLAGS, *PLACE], held)
    d = d.merge(s, "left", "source_id", validate="one_to_one").merge(pop, "left", "source_id", validate="one_to_one")
    if len(d) != len(pop) or d.scatter_out.isna().any() or d.cut_neighbour.isna().any():
        raise B.ChainError("random orders and population do not fit")
    many, _ = strata(d.faint_all.to_numpy(), d.faint_others.to_numpy(), d.source_id.to_numpy(), c)
    left = ~d.cut_neighbour.to_numpy()
    sets = {"all": left & d.ruwe_given.to_numpy(), "missing RUWE allowed": left,
            **{f"comparable, {k}": left & m for k, m in S.comparable(d, cfg["comparable"]).items()}}
    rows = {}
    for k, m in sets.items():
        rng = np.random.default_rng(int(Z.seeds(c["seed"], "bootstrap:" + k, [0])[0]))
        rows[k] = S.expected(d.hits.to_numpy()[m], d.orders.to_numpy()[m], many[m], c["bootstrap"], rng, c["confidence"])
    doc = {"format": "llo-expected/1", "deciding": f"comparable, {cfg['comparable']['deciding']}", "code_sha256": lock["code_sha256"],
           **LR.named(held),
           "settings": {k: cfg[k] for k in OWN}, "files": len(ranges),
           "population_sha256": X.sha(Path(table) / "population.parquet"), "sets": rows}
    Path(result).parent.mkdir(parents=True, exist_ok=True)
    J.write_json_atomic(Path(result), B.clean_json(doc))
    log(json.dumps(rows, indent=1))
    return doc


# ------------------------------------------------------------------ after the settings of step 6
def committed(path, name):
    """(bytes with LF, sha256) of a file of this repository, committed and unchanged."""
    path, root = Path(path).resolve(), testlock.ROOT.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise testlock.LockError(f"no {name}")
    data = testlock._lf(path.read_bytes())
    try:
        same = testlock._blobs([f"HEAD:{path.relative_to(root).as_posix()}"])[0] == data
    except testlock.LockError:
        same = False
    if not same:
        raise testlock.LockError(f"{name}: not committed as it is on disk")
    return data, hashlib.sha256(data).hexdigest()


def step6():
    """(settings of step 6, their sha256), with all keys."""
    data, sha = committed(SETTINGS, "settings of step 6")
    doc = json.loads(data)
    if not isinstance(doc, dict):
        raise testlock.LockError("no settings of step 6")
    for k in KEYS:
        if k not in doc:
            raise testlock.LockError(f"the settings of step 6 have no {k}")
    folder, seen = SETTINGS.parent.resolve(), {SETTINGS.resolve()}
    for k in COMPLETENESS:
        p = (testlock.ROOT / doc[k]).resolve() if isinstance(doc[k], str) else testlock.ROOT.resolve()
        if not p.is_relative_to(folder) or not p.is_file() or p in seen:
            raise testlock.LockError(f"{k} in the settings of step 6 names no file of its own in experiments/S6")
        seen.add(p)
    return doc, sha


def checked(table, files="open", held=None):
    """(configuration, commit, hashes), after a comparison of all that the settings of step 6 name with what is there.
    With a lock the search is not the one that they name, and the expected number is that of these files."""
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, False, "reveal")
    (want, sha), table = step6(), Path(table)
    (c, config_sha), (e, expected_sha) = committed(CONFIG, "configuration of step 5"), committed(EXPECTED, "expected number")
    cfg, numbers = json.loads(c), json.loads(e)
    have = {"format": SETTINGS_FORMAT, "deciding_case": cfg["comparable"]["deciding"]}
    shas = {"search_sha256": X.sha(table / "search.parquet"), "s5_config_sha256": config_sha, "expected_sha256": expected_sha,
            **{f"{k}_sha256": committed(testlock.ROOT / want[k], k)[1] for k in COMPLETENESS}}
    for k, v in {**have, **shas}.items():
        if want[k] != v and not (held is not None and k == "search_sha256"):
            raise testlock.LockError(f"{k} in the settings of step 6 is not that of the file or configuration in use")
    if held is not None:
        Y.of_this_lock(table, held)
        numbers, sha_ = committed(testlock.ROOT / NUMBERS[files], "expected number of these files")
        numbers, shas["expected_sha256"], cfg = json.loads(numbers), sha_, Y.given(files, CONFIG, held)[0]
        shas["completeness_of_these_files_sha256"] = completeness_of(files, table, cfg, want["completeness_settings"], held)
        if numbers["files"] != len(Y.file_list(files, held)):
            raise testlock.LockError("expected number: not of all files that the lock names")
    same_settings(table, cfg, (), held)
    own, pop = {k: cfg[k] for k in OWN}, X.sha(table / "population.parquet")
    lock = json.loads((table / "search" / P.LOCK).read_text(encoding="utf-8"))
    for name, d in (("search", lock), ("expected number", numbers)):
        if d["settings"] != own:
            raise testlock.LockError(f"{name}: computed with other settings")
        if d["population_sha256"] != pop:
            raise testlock.LockError(f"{name}: population with another sha256")
        if d.get("code_sha256") != git["code_sha256"]:
            raise testlock.LockError(f"{name}: computed with other code")
        if d.get("lock_sha256") != LR.mark(held).get("lock_sha256"):
            raise testlock.LockError(f"{name}: of another lock, or of none; make it again with this lock")
    return cfg, git["commit"], {"settings": sha, **{k.removesuffix("_sha256"): v for k, v in shas.items()}, "population": pop,
                                  "code": git["code_sha256"], **LR.mark(held)}


def completeness_of(files, table, cfg, settings, held):
    """sha256 of the completeness of these files; refused unless it is committed and of the table that is opened, so
    that it cannot be computed after the number of selected stars is known."""
    name = "completeness of these files"
    data, sha = committed(testlock.ROOT / COMPLETE[files], name)
    d = json.loads(data)
    want = {"format": "llo-completeness/1", "role": LR.KINDS[files], "population_sha256": X.sha(table / "population.parquet"),
            "search_sha256": X.sha(table / "search.parquet"),
            "completeness_settings": hashlib.sha256(B.canonical(json.loads(committed(testlock.ROOT / settings, "settings")[0]))).hexdigest(),
            "search_settings": {k: cfg[k] for k in ("search", "population", "neighbours")}, **R15.settings(), **LR.mark(held)}
    for k, v in want.items():
        if d.get(k) != v:
            raise testlock.LockError(f"{name}: {k} is not that of the table or settings in use")
    return sha


def last_step(shas, held):
    """Refuse what ``s9_limit.py limit`` would refuse after the opening: its own computation, with made-up numbers of
    selected stars in place of those that are not known yet. Its code is fixed by the lock."""
    import s9_limit as F
    data, sha = committed(F.CONFIG, "configuration of the final limit")
    cfg = json.loads(data)
    made_up = cfg["inputs"]["test"]["selected"]
    for k in (0, 1, 20):
        doc = {"role": "test", "population_sha256": shas["population"], "search_sha256": shas["search"], **LR.mark(held),
               "selected": {"RUWE given": k, "missing RUWE allowed": k}}

        def read(path, name):
            return (json.dumps(doc).encode(), "made up") if name == made_up else committed(path, name)
        try:
            F.result(cfg, "test", read, sha)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise testlock.LockError(f"the final limit would be refused after the opening: {type(exc).__name__}: {exc}") from None


def history():
    """All versions of ``ONCE`` in any commit of any local or remote-tracking branch or tag, as lists of lines."""
    if testlock._git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise testlock.LockError("the history of the repository is not complete: an earlier opening could not be seen")
    rows = [x.split(" ", 1) for x in testlock._git("rev-list", "--objects", "--full-history", "--all", "HEAD", "--", ONCE).decode().splitlines()]
    return [x.decode("utf-8").splitlines() for x in testlock._blobs(r[0] for r in rows if r[1:] == [ONCE])]


def interrupted(table, records, shas, past):
    """False if the list was never opened, True if an opening with the same lock and files stopped before the list was
    there; all else is refused. ``past``: versions of the first record in the history of the repository. A record of
    the test files whose list was written has a line with ``finished``, so that another table folder does not help."""
    known, there = any(p.exists() for p in records), (Path(table) / "survivors.parquet").exists()
    if not known and not past and not there:
        return False
    if there or not records[0].exists():
        raise testlock.LockError("the list was opened before. It is opened once; see survivors.parquet and revealed.jsonl")
    texts = {p: p.read_text(encoding="utf-8") for p in records if p.exists()}
    lines = {p: x.splitlines() for p, x in texts.items()}
    try:
        if any(x and not x.endswith("\n") for x in texts.values()):     # empty: a stop before the first line
            raise ValueError("cut off")
        rows = {p: [json.loads(x) for x in v] for p, v in [*lines.items(), *((f"history {i}", v) for i, v in enumerate(past))]}
    except ValueError:
        raise testlock.LockError("a record of the opening is damaged, its last line perhaps cut off; how to go on needs a decision "
                                 "that is written down") from None
    if any(x.get("finished") for v in rows.values() for x in v):
        raise testlock.LockError("the list was opened before, and written. It is opened once")
    if any(x["sha256"] != shas for p in lines for x in rows[p]) or any(not set(v) <= set(lines[records[0]]) for v in past):
        raise testlock.LockError("the list was opened before with another lock, other files or code")
    return True


def opening(path, commit, shas, first=False, **more):
    """Write down an opening of the list; refused if it was opened before with other files or code. ``first``: or at all.
    ``more``: further keys of the line, ``completion`` or ``finished``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and any(json.loads(x)["sha256"] != shas for x in path.read_text(encoding="utf-8").splitlines()):
        raise testlock.LockError("the list was opened before with other files or code")
    if first:
        path.touch(exist_ok=False)          # of two at the same time only one goes on
    row = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit, "sha256": shas}
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({**row, **more}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def close(table, record, shas) -> None:
    """Add the line with ``finished`` if a stop came between the writing of the list and that line; the opening then counts as
    done for every folder. A record of another lock or search, or a damaged one, is left to ``interrupted``."""
    if not (Path(table) / "survivors.parquet").exists() or not record.exists():
        return
    text = record.read_text(encoding="utf-8")
    try:
        rows = [json.loads(x) for x in text.splitlines()]
    except ValueError:
        return
    if rows and text.endswith("\n") and all(r["sha256"] == shas and not r.get("finished") for r in rows):
        opening(record, rows[-1]["commit"], shas, finished=True)


def reveal(table, log=print, files="open", held=None):
    (cfg, commit, shas), path = checked(table, files, held), Path(table) / "search.parquet"
    records, again = [Path(table) / "revealed.jsonl"], False
    if files == "test":
        records.insert(0, testlock.ROOT / ONCE)
    if held is not None:
        if files == "test":
            close(table, records[0], shas)
        again = interrupted(table, records, shas, history() if files == "test" else [])
    if files == "test":
        last_step(shas, held)
    d = sample.table(path, total=True, lock=held).to_pandas()
    d = d.merge(population(table, ["source_id", "file", *PLACE], held), "left", "source_id", validate="one_to_one")
    first = cfg["comparable"]["deciding"]
    same = S.comparable(d, cfg["comparable"])
    same = {first: same.pop(first), **same}
    for k, m in same.items():
        d[k] = m
    s = d[d.selected]
    shown = s[["source_id", "file", "ruwe_given", *same, "L", "depth", "duration", "t_first", "t_last", "median"]].reset_index(drop=True)
    for p in records:               # before anything of the list is written or printed
        opening(p, commit, shas, held is not None and not again, **({"completion": True} if again else {}))
    if again:
        log("completion of an opening that was interrupted; recorded as such")
    tmp = B.tmp_path(Path(table) / "survivors.parquet")
    try:
        shown.to_parquet(tmp)
        with open(tmp, "rb+") as f:         # on the disk before the record says that it is there
            os.fsync(f.fileno())
        tmp.replace(Path(table) / "survivors.parquet")
    finally:
        tmp.unlink(missing_ok=True)
    if files == "test":
        opening(records[0], commit, shas, finished=True)
    c, left = cfg["search"], ~d.cut_neighbour
    log(json.dumps({f"deciding: selected, comparable, {first}": int(s[first].sum()),
                    "selected": int(s.ruwe_given.sum()), "selected, missing RUWE allowed": len(s),
                    "removed by the rule on faint visits": int(((d.L >= c["level"]) & (d.n_faint_out > c["max_faint_out"]) & left & d.ruwe_given).sum()),
                    "side information, not deciding": {f"selected, comparable, {k}": int(s[k].sum()) for k in same if k != first}}, indent=1))
    log(shown.rename(
        columns={k: f"{k} ({'deciding' if k == first else 'side'})" for k in same}).to_string(index=False))
    return s


# ------------------------------------------------------------------ S1
def check_s1(table, t015, log=print):
    d = sample.table(Path(table) / "search.parquet", total=True).to_pandas()
    if d.cut_neighbour.any():
        raise B.ChainError("with neighbour cut: not comparable")
    c22, c16 = Y.load_config(), X.load_config()
    d = d[d.ruwe_given]
    want = json.loads((ROOT / "experiments" / "T022" / "summary.json").read_text(encoding="utf-8"))
    import t022_null as N
    real = N.check_t015(d.source_id.to_numpy(), d.L.to_numpy(), d.n_faint_out.to_numpy(), t015, c16, c22["levels"], c22["max_faint_out"])
    by = np.bincount(np.minimum(d.faint_all, 7), minlength=8).tolist()
    if len(d) != want["stars"] or real != want["selected_in_the_real_order"] or by != list(want["stars_by_faint_visits"].values()):
        raise B.ChainError("other numbers than in T022")
    log(f"{len(d)} stars; selected sets as in T015 and T019: {real}")
    return real


def main(argv=None):
    ap = argparse.ArgumentParser(description="Search of the population stars")
    ap.add_argument("cmd", choices=("search", "expected", "reveal", "check-s1"))
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--files")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--t015", type=Path, default=R15.DEFAULT_OUT)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lock", type=Path, help="committed lock, for --files test or rehearsal")
    a = ap.parse_args(argv)
    if a.cmd in ("search", "expected") and a.files is None or a.cmd == "expected" and a.result is None:
        ap.error("--files (and --result) needed")
    if a.cmd == "reveal" and a.config != CONFIG:
        ap.error("reveal takes the configuration of the repository")
    if a.cmd == "reveal" and a.files not in (None, "open", *LR.KINDS) or a.cmd == "check-s1" and a.lock is not None:
        ap.error("reveal: --files open, test or rehearsal; check-s1: no lock")

    def log(s):
        print(s, flush=True)
    try:
        if a.cmd == "reveal":
            files = a.files or "open"
            reveal(a.table, log, files, Y.held(files, a.lock, CONFIG))
        elif a.cmd == "check-s1":
            check_s1(a.table, a.t015, log)
        else:
            cfg, lock = Y.given(a.files, a.config, a.lock)
            _, ranges = start(a.table, a.files, cfg, lock=lock)
            if a.cmd == "search":
                search(a.table, ranges, cfg, log, a.workers, lock)
            else:
                expected(a.table, ranges, cfg, a.result, log, a.workers, lock)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"{a.cmd} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
