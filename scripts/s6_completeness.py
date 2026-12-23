"""Step 6: completeness of the search on random population stars.

    py scripts/s6_completeness.py curve    --chain DIR --result FILE
    py scripts/s6_completeness.py run      --table DIR --role open --out DIR --result FILE [--workers 4] [--lock FILE]
    py scripts/s6_completeness.py losses   --table DIR --role open --out DIR --result FILE [--lock FILE]
    py scripts/s6_completeness.py check-t016 --out DIR [--t016 DIR]

``--table``: folder of ``run_search.py`` after its step ``search``. ``--config``: settings, default
experiments/S6/completeness.json. ``--out`` holds single stars and lies outside the repository.

curve       error of one transit against G, from S1 files down to G 20; its values stand in the settings
run         hosts: the ``n_hosts`` stars with RUWE of population.parquet with the smallest hash after the neighbour cut, and
            the stars without RUWE among them in the order of the hash; all files must have the role ``--role``. Dims are
            planted part by part (``lastlightout.s6``); a stopped run goes on with the next part. Writes FILE, the same name
            with .csv (all cells) and _bootstrap.csv (values of the bootstrap of the averages and the least favourable cells)
losses      open files, test files and the rehearsal, after the list of selected stars was opened (``run_search.py reveal``): the loss by stars with
            a run of their own, which ``run`` leaves joined to the dims without a run
check-t016  a run with the settings experiments/S6/check_t016.json on S1 must repeat the counts of T016 star by star

Whether a star has a run without a dim is read from search.parquet, not computed again. ``s6.selected`` must give the column
``selected`` of that file for every star, else the run is refused. For open and test files nothing about stars with a run of their own is
printed or written outside ``--out``.

Test files (``--role test``) and the rehearsal on the validation cells of S1 (``--role s1``) take the ``--lock`` with which
their table was made (``lockedrun``), and the settings that this lock names. The rehearsal is reported like test files.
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

import compiled; compiled.start(__name__)  # noqa: E402,E702
import population_table as Y  # noqa: E402
import run_search as R  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import lockedrun as LR, s6 as C6, sample, t013 as U, t016 as W, testlock  # noqa: E402

FORMAT = "llo-completeness/1"
CONFIG = ROOT / "experiments" / "S6" / "completeness.json"
CHECK = ROOT / "experiments" / "S6" / "check_t016.json"
ENTRY = B.entry_of("s6_completeness.py", "compiled.py", *(Path(p).name for p in R.ENTRY))
HOST = ["source_id", "file", "g", "density", "visits", "snr", "ruwe_given"]
CLOSED = "the loss by stars with a run of their own is part of lost_no_run_or_own_run until the list of selected stars is opened"
SIDE = ("recovered_without_parallax_below_limit: side value, the recovered share if dims that would lower the parallax over its error below the "
        "limit count as lost; the completeness itself is for stars with these values in the catalogue")


def curve_of(cfg):
    c = cfg["error_curve"]
    return np.array([c["g"], np.log10(c["mag"])])


# ------------------------------------------------------------------ error curve
def curve(chain, result, cfg, log=print):
    """Every ``every``-th S1 file, development cells, all sources in the range of G, whatever their parallax."""
    git, c = B.git_state(ENTRY), cfg["error_curve"]
    B.check_dirty(git, False, False, "curve")
    _, j2, _, salt = Q.context(chain, git)
    tcfg, (model, _), g, e = {**Q.load_config(), "g_max": c["g_max"]}, X.model(), [], []
    stems = sorted(j2)[::c["every"]]
    for stem in stems:
        h, v = B.read_v_verified(Path(chain) / "j2", stem, "dev", j2[stem]["files"])
        P.check_dev(h["source_id"].astype(np.int64), salt)
        keep = W.hashes(cfg["seed"] + ":curve", h["source_id"]) < c["share"]
        if keep.any():
            a, b = C6.transit_errors(U.Shard(*B.subset_v(h, v, keep), model, tcfg))
            g.append(a)
            e.append(b)
    g, e = np.concatenate(g), np.concatenate(e)
    x, y = W.error_curve(g, e, c["step"])
    doc = {"g": x.tolist(), "mag": (10**y).tolist(), "files": len(stems), "stars": int(g.size), "g_max": c["g_max"],
           "code_sha256": git["code_sha256"]}
    J.write_json_atomic(Path(result), doc)
    log(json.dumps(doc))


# ------------------------------------------------------------------ hosts
def check_search(table, cfg5, lock=None):
    """(level reached without a dim by star, sha256 of search.parquet), after a check that the file belongs to the population table
    and settings and that ``s6.selected`` gives its column ``selected``."""
    table = Path(table)
    made = sample.doc(table / "search" / P.LOCK, total=True)
    if made["settings"] != {k: cfg5[k] for k in R.OWN} or made["population_sha256"] != X.sha(table / "population.parquet"):
        raise B.ChainError("the search was made with other settings or another population table")
    d = sample.table(table / "search.parquet", total=True, lock=lock,
                     columns=["source_id", "L", "n_faint_out", "cut_neighbour", "selected"]).to_pandas()
    if not np.array_equal(C6.selected(d, cfg5["search"]) & ~d.cut_neighbour, d.selected):
        raise B.ChainError("the selection is not that of the search")
    return d.set_index("source_id").L, X.sha(table / "search.parquet")


def choose(pop, cfg):
    """Hosts among the rows of the population table after the neighbour cut."""
    pop = pop[~pop.cut_neighbour].reset_index(drop=True)
    u = W.hashes(cfg["seed"], pop.source_id)
    given = np.sort(u[pop.ruwe_given.to_numpy(bool)])
    if given.size < cfg["n_hosts"]:
        raise B.ChainError("fewer population stars than hosts")
    return pop[u <= given[cfg["n_hosts"] - 1]].sort_values("source_id").reset_index(drop=True)


def hosts(table, out, role, cfg, cfg5, lock=None, log=print, listed=None):
    """hosts.parquet: chosen stars with visit series and level without a dim. ``listed``: files that the lock names."""
    import pyarrow as pa
    table, path = Path(table), Path(out) / "hosts.parquet"
    if path.is_file():
        return
    pop = sample.table(table / "population.parquet", total=True, lock=lock, columns=[*HOST, "cut_neighbour"]).to_pandas()
    if {testlock.role(f) for f in pop.file.unique()} != {role}:
        raise B.ChainError(f"the population table holds other files than those of the role {role}")
    if listed is not None and not set(pop.file) <= set(listed):
        raise B.ChainError("the population table holds files that the lock does not name")
    level, _ = check_search(table, cfg5, lock)
    d, tabs = choose(pop, cfg)[HOST], []
    for stem, q in d.groupby("file", sort=True):
        t = sample.table(table / "stars" / f"{stem}.parquet", lock=lock, columns=["source_id", "g", *(f"v_{k}" for k in X.SERIES)])
        t = t.filter(pa.array(np.isin(t.column("source_id").to_numpy(), q.source_id))).sort_by("source_id")
        if not np.array_equal(t.column("source_id").to_numpy(), q.source_id) or not np.array_equal(t.column("g").to_numpy(), q.g):
            raise B.ChainError("series and population table do not fit")
        tabs.append(pa.Table.from_pandas(q.assign(L=level.loc[q.source_id].to_numpy()), preserve_index=False).append_column(
            "v_t", t.column("v_t")).append_column("v_g", t.column("v_g")).append_column("v_eg", t.column("v_eg")).append_column(
            "v_ntr", t.column("v_ntr")))
    X.write_parquet(pa.concat_tables(tabs).sort_by("source_id").combine_chunks(), path)
    log(f"{len(d)} hosts, {int(d.ruwe_given.sum())} of them with RUWE, in {d.file.nunique()} files")


def load_hosts(out, lock=None, rows=slice(None)):
    """(columns, offsets, series) of the hosts."""
    t = sample.table(Path(out) / "hosts.parquet", total=True, lock=lock)
    n = t.num_rows
    a, b, _ = rows.indices(n)
    t = t.slice(a, b - a).combine_chunks()
    c = {k: t.column(f"v_{k}").combine_chunks() for k in X.SERIES}
    off = np.r_[0, np.cumsum(c["t"].value_lengths().to_numpy())].astype(np.int64)
    d = t.select([k for k in t.column_names if not k.startswith("v_")]).to_pandas()
    if not np.array_equal(np.diff(off), d.visits):
        raise B.ChainError("series of another length")
    return d, off, {k: x.flatten().to_numpy() for k, x in c.items()}


# ------------------------------------------------------------------ dims
def part_path(out, i):
    return Path(out) / "parts" / f"part_{i:04d}.npz"


def part(job):
    out, i, cfg, cfg5, lock = job
    path = part_path(out, i)
    if path.is_file():
        return False
    n = cfg["hosts_per_part"]
    d, off, vis = load_hosts(out, lock, slice(i * n, (i + 1) * n))
    model, rule = X.model()
    C = C6.inject(off, vis, d.g.to_numpy(), d.source_id.to_numpy(), d.L.to_numpy() >= cfg5["search"]["level"], d.snr.to_numpy(),
                  curve_of(cfg), model, cfg, cfg5["search"], Q.load_config(), rule, cfg5["population"]["min_snr"])
    tmp = B.tmp_path(path)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, source_id=d.source_id.to_numpy(), **C)
    tmp.replace(path)
    return True


def counts(out, numbers, lock=None):
    """The parts of these numbers one after the other."""
    parts = [sample.arrays(part_path(out, i), total=True, lock=lock)[0] for i in numbers]
    if not parts:
        raise B.ChainError("no part is there")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def results(out, cfg, lock=None):
    """(host columns, offsets, series, rows of the table, replicates)."""
    d, off, vis = load_hosts(out, lock)
    C = counts(out, range(-(-len(d) // cfg["hosts_per_part"])), lock)
    if not np.array_equal(C.pop("source_id"), d.source_id):
        raise B.ChainError("parts of other hosts")
    sets = {"ruwe_given": d.ruwe_given.to_numpy(bool), "missing_ruwe_allowed": np.ones(len(d), bool)}
    weights = C6.resample(d.file.to_numpy(), cfg["bootstrap"], cfg["seed"])
    parts = C6.groups(d.g.to_numpy(), d.visits.to_numpy(), d.density.to_numpy(), X.R15.load_config())
    return (d, off, vis, *C6.table(C, sets, parts, weights, cfg))


def summary(rows, keep, cfg):
    """Numbers of the headline: averages, least favourable cells, precision, condition of end point 2."""
    main = [r for r in rows if r["group"] == "all" and "set" in r]
    head = [{**r, "recovered_without_parallax_below_limit": r["recovered"] - r["parallax_below_limit"]} for r in main if r["set"] == "headline"]
    e, first = cfg["end_point"], [r for r in main if r["hosts_set"] == "ruwe_given"]
    cell = {r["shape"]: r for r in first if r["set"] == "fixed" and r["convention"] == e["convention"]
            and r["depth_mag"] == e["depth_mag"] and r["duration_d"] == e["duration_d"]}
    half = max((r["high"] - r["low"]) / 2 for r in head if r["hosts_set"] == "ruwe_given" and r["convention"] == "fully_inside")
    met = {s: cell[s]["recovered"] >= e["least"] for s in e["shapes"]}
    return {"headline": head, "least_favourable": [r for r in main if r["least_favourable"]],
            "largest_half_width_of_headline_interval": half, "half_width_small_enough": bool(half <= cfg["half_width"]),
            "end_point_2": {**e, "recovered": {s: cell[s]["recovered"] for s in e["shapes"]}, "at_least": {s: bool(v) for s, v in met.items()},
                            "met_for_all_shapes": bool(all(met.values()))}}


def files_name(role, lock):
    """``--files`` of the other steps for this role; files of S1 with a lock are the rehearsal."""
    return "rehearsal" if role == "s1" and lock is not None else role


def named_settings(config, lock):
    """Refuse, with a lock, other settings than those that the settings of step 6 name; the lock holds these."""
    if lock is not None and testlock._rel(config) != json.loads(lock.read(LR.STEP6))["completeness_settings"]:
        raise testlock.LockError("not the settings of the completeness that the lock names")


def lineage(table, role, cfg, cfg5, git, lock=None):
    made = sample.doc(Path(table) / "search" / P.LOCK, total=True)
    if made.get("lock_sha256") != LR.mark(lock).get("lock_sha256"):
        raise B.ChainError("the search belongs to another lock, or to none")
    return {"format": FORMAT, "role": role, "code_sha256": git["code_sha256"],
            "completeness_settings": hashlib.sha256(B.canonical(cfg)).hexdigest(),
            "search_settings": {k: cfg5[k] for k in ("search", "population", "neighbours")},
            "population_sha256": made["population_sha256"], "search_sha256": X.sha(Path(table) / "search.parquet"), **X.R15.settings(),
            **LR.mark(lock)}


def run(table, role, out, result, config=CONFIG, *, workers=1, lock=None, allow_dirty=False, log=print):
    Q.outside_repo(out)
    git, out, result, t0 = B.git_state(ENTRY), Path(out), Path(result), time.perf_counter()
    B.check_dirty(git, False, allow_dirty, "completeness")
    if role != "s1":
        R.committed(config, "settings of the completeness")
    files = files_name(role, lock)
    cfg5, lock = Y.given(files, R.CONFIG, lock)
    named_settings(config, lock)
    cfg, closed = Y.load_config(config), role != "s1" or lock is not None
    ranges = [p.stem for p in (Path(table) / "stars").glob("*.parquet")] if role == "s1" else ()
    R.same_settings(table, cfg5, ranges, lock)
    made = lineage(table, role, cfg, cfg5, git, lock)
    Y.of_this_lock(out, lock)
    P.lock(out, made, create=True)
    hosts(table, out, role, cfg, cfg5, lock, log, None if lock is None else Y.file_list(files, lock))
    (out / "parts").mkdir(exist_ok=True)
    n = -(-len(load_hosts(out, lock)[0]) // cfg["hosts_per_part"])
    new = 0
    for i, done in enumerate(Y.each(part, [(str(out), i, cfg, cfg5, LR.path(lock)) for i in range(n)], workers)):
        new += done
        if done and (new in (1, 5) or new % 20 == 0):
            log(f"[{i + 1}/{n}] {time.perf_counter() - t0:.0f} s")
    d, off, vis, rows, keep = results(out, cfg, lock)
    if closed:
        rows = C6.hide_own(rows)
    given = d.ruwe_given.to_numpy(bool)
    doc = {**made, **LR.named(lock), "hosts": {"ruwe_given": int(given.sum()), "missing_ruwe_allowed": len(d)}, "files_with_hosts": int(d.file.nunique()),
           "conventions": list(C6.CONVENTIONS), **summary(rows, keep, cfg),
           "error_of_hosts_over_curve": C6.curve_check(curve_of(cfg), d.g.to_numpy(), off, vis, cfg["min_hosts"]),
           "_note": [SIDE, *([CLOSED] if closed else [])]}
    notes = (f"role {role}; recovered: selected by the search, touching the dim, median G in range, star without a run of its own; low, high: "
             f"{100 * cfg['confidence']:g} % from resampling files and hosts", "lost_*: shares of all dims, in the order in which they are "
             "tested; with recovered they add up to 1", "parallax_below_limit: estimate, part of the recovered dims (see lastlightout.s6)",
             *([CLOSED] if closed else []))
    X.write_csv(rows, result.with_suffix(".csv"), notes)
    X.write_csv([dict(zip((" ".join(k) for k in keep), v)) for v in np.stack(list(keep.values()), 1).tolist()],
                result.with_name(result.stem + "_bootstrap.csv"), ("one row per draw of files and hosts; column: set of hosts, shape, convention, cell",))
    doc["bootstrap_sha256"] = X.sha(result.with_name(result.stem + "_bootstrap.csv"))
    doc["table_sha256"] = X.sha(result.with_suffix(".csv"))
    J.write_json_atomic(result, B.clean_json(doc))
    log(f"done, {time.perf_counter() - t0:.0f} s")
    for r in [*doc["headline"], *doc["least_favourable"]]:
        if r["hosts_set"] == "ruwe_given":
            side = r.get("recovered_without_parallax_below_limit")
            log(("{set} {shape} {convention} {depth_mag} {duration_d}: {recovered:.4f} ({low:.4f}-{high:.4f})".format(**r)) + (f"; without parallax below the limit {side:.4f}" if side is not None else ""))
    log(json.dumps(doc["end_point_2"]))
    return doc


def opened(table, lock=None):
    """Refuse unless the list of selected stars of this population table and this search was opened."""
    path, table = Path(table) / "revealed.jsonl", Path(table)
    have = {"search": X.sha(table / "search.parquet"), "population": X.sha(table / "population.parquet"), **LR.mark(lock)}
    lines = bytes(sample.read(path, total=True)).decode().splitlines() if path.is_file() else []
    if not any(all(json.loads(x)["sha256"].get(k) == v for k, v in have.items()) for x in lines):
        raise testlock.LockError("the list of selected stars of this search was not opened")


def losses(table, role, out, result, config=CONFIG, lock=None, log=print):
    """Shares lost by stars with a run of their own; refused until the list of selected stars of the same files was opened."""
    files = files_name(role, lock)
    if files == "s1":
        raise B.ChainError("S1 files without a lock have these losses in the results")
    lock = Y.held(files, lock, R.CONFIG)
    named_settings(config, lock)
    opened(table, lock)
    R.checked(table, files, lock)
    out, cfg = Path(out), Y.load_config(config)
    made = sample.doc(out / P.LOCK, total=True)
    if made["role"] != role:
        raise B.ChainError("completeness of files of another role")
    if made.get("lock_sha256") != LR.mark(lock).get("lock_sha256"):
        raise B.ChainError("the completeness belongs to another lock, or to none")
    if made["completeness_settings"] != hashlib.sha256(B.canonical(cfg)).hexdigest() or \
            made["search_sha256"] != X.sha(Path(table) / "search.parquet"):
        raise B.ChainError("completeness with other settings or of another search")
    rows = [r for r in results(out, cfg, lock)[3] if r["group"] == "all" and r.get("set") in ("headline", "fixed")]
    X.write_csv(rows, result, ("lost_own_run: dims in stars with a run at the level of the search without a dim",))
    log(f"{len(rows)} rows")


# ------------------------------------------------------------------ T016
def check_t016(out, t016, log=print):
    """Dims planted and recovered per star against the counts of T016, which had no rule on faint visits; the parts that are there."""
    cfg, c16 = Y.load_config(CHECK), X.load_config()
    d, _, _ = load_hosts(out)
    old = sample.arrays(Path(t016) / "host_counts.npz", total=True)[0]
    look = sample.table(Path(t016) / "lookup.parquet", total=True).to_pandas()
    both = W.members(look, c16["population"])
    if not np.array_equal(look.source_id[both[1]], d.source_id) or not np.array_equal(old["first"], d.ruwe_given):
        raise B.ChainError("other hosts than in T016")
    C = counts(out, [i for i in range(-(-len(d) // cfg["hosts_per_part"])) if part_path(out, i).is_file()])
    old = {k: v[np.isin(d.source_id, C["source_id"])] for k, v in old.items()}
    log(f"{len(C['source_id'])} of {len(d)} stars")
    level, conv, n = c16["levels"].index(5.0), [0, 2], 0
    new_cells = {(c["shape"], c["set"], c.get("depth_mag"), c.get("duration_d")): i for i, c in enumerate(C6.cells(cfg))}
    pairs = [(i, new_cells[c["shape"], *(("headline", None, None) if c["cell"] == "headline" else ("fixed", c["depth_mag"], c["duration_d"]))])
             for i, c in enumerate(W.cells(c16))]
    a, b = map(list, zip(*pairs))
    hits = C["hits"][:, b][:, :, conv]
    for name, x, y in (("dims", C["dims"][:, b][:, :, conv], old["dims"][:, a]),
                       ("weights", C["trials"][:, b][:, :, conv], old["trials"][:, a]),
                       ("recovered without the rule", hits[..., C6.FOUND] + hits[..., C6.FAINT], old["hits"][..., level, 0][:, a]),
                       ("median outside", hits[..., C6.MEDIAN], old["hits"][..., level, 2][:, a])):
        bad = int((np.abs(x - y) > 1e-6).sum())
        log(f"{name}: {x.size} counts compared, {bad} differ")
        n += bad
    if n:
        raise B.ChainError("not the counts of T016")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Completeness of the search")
    ap.add_argument("cmd", choices=("curve", "run", "losses", "check-t016"))
    ap.add_argument("--chain", type=Path)
    ap.add_argument("--table", type=Path)
    ap.add_argument("--role", choices=("s1", "open", "test"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--t016", type=Path, default=X.DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lock", type=Path, help="committed lock, for test files or the rehearsal")
    a = ap.parse_args(argv)
    need = {"curve": ("chain", "result"), "run": ("table", "role", "out", "result"), "losses": ("table", "role", "out", "result"),
            "check-t016": ("out",)}[a.cmd]
    if any(getattr(a, k) is None for k in need):
        ap.error("needed: " + ", ".join(f"--{k}" for k in need))
    if a.cmd in ("curve", "check-t016") and a.lock is not None:
        ap.error("curve, check-t016: no lock")

    J.low_priority()

    def log(s):
        print(s, flush=True)
    try:
        if a.cmd == "curve":
            curve(a.chain, a.result, Y.load_config(a.config), log)
        elif a.cmd == "run":
            run(a.table, a.role, a.out, a.result, a.config, workers=a.workers, lock=a.lock, log=log)
        elif a.cmd == "losses":
            losses(a.table, a.role, a.out, a.result, a.config, a.lock, log)
        else:
            check_t016(a.out, a.t016, log)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"{a.cmd} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
