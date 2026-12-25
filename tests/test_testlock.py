import ast
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lastlightout import testlock as L

ROOT = Path(__file__).resolve().parents[1]
BY_ROLE = collections.defaultdict(list)
for _path, _role in L.roles().values():
    BY_ROLE[_role].append(_path)
TEST, OPEN, S1 = (sorted(BY_ROLE[k])[0] for k in ("test", "open", "s1"))
FORMS = ("{p}", "F:/x/{n}", "F:\\x\\{n}", "{n}", "{s}", "{s}.j1.npz", "j2/{s}.dev.v.parquet", "{s}.val.src.parquet",
         "{s}.dev.s2acc.npz", "{s}.t015.json", "{s}.rows.parquet", "parts/{s}.parquet", "{s}.j1.npz.host.12.tmp",
         "results/s1y-0001/{n}")


def forms(path):
    n = path.rsplit("/", 1)[1]
    return [f.format(p=path, n=n, s=n.removesuffix(".parquet")) for f in FORMS]


# ------------------------------------------------------------------ roles and names
def test_counts_and_lists():
    assert {k: len(v) for k, v in BY_ROLE.items()} == {"s1": 348, "open": 1818, "test": 1116}
    sha = {k: hashlib.sha256("".join(f"{p}\n" for p in sorted(v)).encode()).hexdigest() for k, v in BY_ROLE.items()}
    assert sha == {"s1": L.LISTS["s1"][1],
                   "open": "8d296e4c3023fce046723f4ba4350d7de1551bc0cf7f89b9f65b77eac8fa6b53",
                   "test": "8ce90c4b43620a1939aff82c93617410fcbc27d9df0d3e7681cb71a78c55001a"}
    for p in BY_ROLE["test"] + BY_ROLE["open"]:
        assert (int(hashlib.sha256(("LLO-S1X-role-2026-12-22:" + p).encode()).hexdigest(), 16) % 8 < 3) == (p in BY_ROLE["test"])


@pytest.mark.parametrize("path,role", [(TEST, "test"), (OPEN, "open"), (S1, "s1")])
def test_every_form_of_a_name(path, role):
    for name in forms(path):
        for n in (name, Path(name)):
            assert L.role(n) == role, name
            if role == "test":
                with pytest.raises(L.LockedFile):
                    L.require_open(n)
            else:
                L.require_open(n)


def test_unknown_or_ambiguous_names_raise():
    stem, other = Path(OPEN).stem, Path(S1).stem
    for name in ("", "x.parquet", "s1y-0001", "F:/LastLightOut/pool/results/s1-0001", "result.json", stem.lower(),
                 "EpochPhotometry_999_001_001.parquet", stem + "9.parquet", stem + "_copy.parquet", f"{stem}/result.json",
                 f"{stem}/{other}.parquet", f"{stem}+{other}.npz", OPEN.replace("sector_", "sector_9"), "EPOCHP~1.PAR"):
        with pytest.raises(L.UnknownFile):
            L.require_open(name)


def test_missing_or_changed_list_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ROOT", tmp_path)
    L.roles.cache_clear()
    try:
        with pytest.raises(L.UnknownFile, match="missing"):
            L.role(OPEN)
        for rel, _ in L.LISTS.values():
            (tmp_path / rel).parent.mkdir(parents=True)
            (tmp_path / rel).write_bytes((ROOT / rel).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        assert L.role(TEST) == "test"               # line ends do not matter
        L.roles.cache_clear()
        (tmp_path / L.LISTS["s1"][0]).write_text(TEST + "\n")
        with pytest.raises(L.UnknownFile, match="pinned"):
            L.role(TEST)
    finally:
        L.roles.cache_clear()


# ------------------------------------------------------------------ source ids
def test_ranges_and_ids():
    lo, hi, paths, test = L.ranges()
    assert len(paths) == 3282 and (lo <= hi).all() and (hi[:-1] < lo[1:]).all()
    assert {p for p, t in zip(paths, test) if t} == set(BY_ROLE["test"])
    t, o = int(np.flatnonzero(test)[0]), int(np.flatnonzero(~test)[0])
    L.require_open_ids([lo[o], hi[o]])
    L.require_open_ids([])
    L.require_open_ids([1, 2**62])                  # outside the sample
    for ids in ([lo[t]], [hi[t]], np.array([lo[o], hi[t]], np.uint64), [[lo[o]], [lo[t]]]):
        with pytest.raises(L.LockedFile):
            L.require_open_ids(ids)
    for ids in ([1.5], ["1"], np.array([2**63], np.uint64)):
        with pytest.raises(L.UnknownFile):
            L.require_open_ids(ids)


def test_single_source_fetches_refuse_test_stars(monkeypatch, tmp_path):
    from lastlightout import archive, f1fetch
    import t015_lookup
    lo, _, _, test = L.ranges()
    sid = int(lo[test][0])
    monkeypatch.setattr(archive, "request", lambda *a, **k: pytest.fail("request sent"))
    monkeypatch.setattr(archive, "tap_sync", lambda *a, **k: pytest.fail("query sent"))
    monkeypatch.setattr(f1fetch, "load_ids", lambda *a, **k: np.array([sid]))
    monkeypatch.setattr(f1fetch, "is_held_out", lambda ids: np.zeros(len(ids), bool))
    for call in (lambda: archive.datalink_epoch([sid]),
                 lambda: f1fetch.run_fetch("sources.parquet", str(tmp_path / "out")),
                 lambda: t015_lookup.query("source_id", "vari_summary", [sid], [], True)):
        with pytest.raises(L.LockedFile):
            call()


# ------------------------------------------------------------------ lock file
def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                          cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Temporary repository: frozen code and inputs (one of them outside), then a committed lock."""
    L.roles(), L.ranges()                          # from the real lists
    root = tmp_path / "repo"
    monkeypatch.setattr(L, "ROOT", root)
    monkeypatch.setattr(L, "_caller", lambda: "scripts/b.py")
    monkeypatch.setattr(L, "_CHECKED", {})
    for name, text in (("src/a.py", "A = 1\n"), ("scripts/b.py", "B = 1\n"), ("cfg.json", "{}\n"), ("other.json", "[]\n")):
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        (root / name).write_bytes(text.encode())
    outside = tmp_path / "cuts.csv"
    outside.write_bytes(b"path,cell\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "code")
    commit = git(root, "rev-parse", "HEAD")
    doc = {"format": L.LOCK_FORMAT, "commit": commit, "code_sha256": L.code_sha256(commit),
           "inputs": {"cfg.json": sha(b"{}\n"), str(outside): sha(b"path,cell\n")}}

    def write(add=True, **change):
        L._CHECKED.clear()
        (root / "lock.json").write_text(json.dumps({**doc, **change}))
        if add:
            git(root, "add", "lock.json")
            git(root, "commit", "-qm", "lock", "--allow-empty")
        return root / "lock.json"
    write.doc, write.outside = doc, outside
    return root, write


def refused(lock, match=None):
    L._CHECKED.clear()                             # as a new process
    with pytest.raises(L.LockError, match=match):
        L.require_open(TEST, lock=lock)


def test_valid_lock_opens(repo, monkeypatch):
    root, write = repo
    refused(root / "lock.json", "missing")
    refused(write(add=False), "not committed")
    git(root, "add", "lock.json")
    refused(root / "lock.json", "not committed")   # staged only
    lock = write()
    L.require_open(TEST, lock=lock)
    L.require_open(TEST, lock="lock.json")         # relative to the repository
    lo, _, _, test = L.ranges()
    L.require_open_ids([lo[test][0]], lock=lock)
    with pytest.raises(L.LockedFile):
        L.require_open(TEST)                       # never without the argument
    with pytest.raises(L.LockedFile):
        L.require_open_ids([lo[test][0]])
    monkeypatch.setenv("GIT_DIR", str(root / "elsewhere"))
    L._CHECKED.clear()
    L.require_open(TEST, lock=lock)
    with pytest.raises(L.UnknownFile):
        L.require_open("x.parquet", lock=lock)


def test_openings_are_recorded_first(repo, monkeypatch):
    root, write = repo
    lock = write()
    L.require_open(OPEN, lock=lock)
    assert not (root / L.LOG).exists()             # open files are not recorded
    L.require_open(TEST, lock=lock)
    L.require_open(Path(TEST).name, lock=lock)     # once per process
    head, line = (root / L.LOG).read_text().splitlines()
    assert head + "\n" == L.LOG_HEADER
    assert line.split(",")[1:] == [TEST, sha(lock.read_bytes()), "scripts/b.py"]
    L._CHECKED.clear()                             # the next process
    L.require_open(TEST, lock=lock)
    assert len((root / L.LOG).read_text().splitlines()) == 3
    monkeypatch.setattr(L, "LOG", "src")           # a folder: cannot be written
    refused(lock, "recorded")


def test_edited_lock_is_refused(repo):
    root, write = repo
    lock = write()
    lock.write_text(lock.read_text() + "\n")
    refused(lock, "differs")
    git(root, "update-index", "--assume-unchanged", "lock.json")
    refused(lock, "differs")


@pytest.mark.parametrize("change", [
    {"format": "x"}, {"commit": "HEAD"}, {"commit": "0" * 40}, {"code_sha256": "0" * 64}, {"force": "yes"},
    {"inputs": {}}, {"inputs": "cfg.json"}, {"inputs": {"cfg.json": 1}}, {"inputs": {"no.json": "0" * 64}},
    {"inputs": {"cfg.json": "0" * 64}}, {"inputs": {"../cuts.csv": sha(b"path,cell\n")}},
    {"inputs": {"./cfg.json": sha(b"{}\n")}}, {"inputs": {"C:/none/x.csv": "0" * 64}}])
def test_wrong_content_is_refused(repo, change):
    refused(repo[1](**change))


@pytest.mark.parametrize("name", ["src/a.py", "scripts/b.py", "src/new.py", "cfg.json"])
def test_later_change_is_refused(repo, name):
    root, write = repo
    lock = write()
    (root / name).write_text("C = 1\n")
    refused(lock)
    git(root, "add", name)
    git(root, "commit", "-qm", "later")
    refused(lock)


def test_changed_input_outside_is_refused(repo):
    lock = repo[1]()
    repo[1].outside.write_bytes(b"path,cell\nx,1\n")
    refused(lock, "differs from the lock")


def test_settings_come_from_the_lock(repo):
    root, write = repo
    lock = write()
    L.settings(None, "anything")                   # no lock, no test file: nothing to compare
    L.settings(lock, "cfg.json", root / "cfg.json", write.outside)
    assert L.open_lock(lock).read("cfg.json") == b"{}\n"
    for other in ("other.json", root / "other.json", root.parent / "x.csv", None):
        with pytest.raises(L.LockError, match="not an input"):
            L.settings(lock, "cfg.json", other)
    (root / "cfg.json").write_text("[1]")          # changed during the run
    with pytest.raises(L.LockError, match="differs"):
        L.settings(lock, "cfg.json")


def test_commit_of_another_branch_is_refused(repo):
    root, write = repo
    git(root, "checkout", "-qb", "side")
    git(root, "commit", "-qm", "side", "--allow-empty")
    side = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-q", "-")
    refused(write(commit=side), "merge-base")


def test_lock_outside_the_repository_is_refused(repo, tmp_path_factory):
    other = tmp_path_factory.mktemp("o") / "lock.json"
    other.write_bytes(repo[1]().read_bytes())
    refused(other, "outside")


def test_other_callers_are_refused(tmp_path):
    """This test file, a script elsewhere and ``python -c`` are not programs of src/ or scripts/."""
    with pytest.raises(L.LockError, match="programs of src"):
        L.require_open(TEST, lock="lock.json")
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r})\nfrom lastlightout import testlock as L\n"
            f"try:\n    L.require_open({TEST!r}, lock='lock.json')\nexcept L.LockError as e:\n    print(e)\n")
    (tmp_path / "x.py").write_text(code)
    for args in (["-c", code], [str(tmp_path / "x.py")]):
        out = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT).stdout
        assert "programs of src/ and scripts/" in out


# ------------------------------------------------------------------ readers stop before the first byte
def test_readers_refuse_a_test_file(tmp_path):
    import s2_batch as B
    import s2_j1 as J
    import s2_j2 as J2
    import s2_m2 as M2
    import s2_m3 as M3
    import s2p1 as P1
    import s2p2 as P2
    import s2p3 as P3
    import t012
    from lastlightout import sample, vproduct as VP
    stem = Path(TEST).stem
    path = tmp_path / f"{stem}.parquet"            # does not exist: any attempt to open it is another error
    job = {"path": str(path), "want": {"input_sha256": "", "config_sha256": VP.config_sha256(VP.load_config(P1.CONFIG))}}
    unit = {"stem": stem, "name": path.name, "files": {f"{stem}.dev.s2acc.npz": ""}}
    for call in (lambda: J2.compute(job), lambda: P1.compute(job), lambda: P2.compute(job), lambda: P3.compute(job),
                 lambda: J.load_j1(tmp_path / f"{stem}.j1.npz"), lambda: VP.read_rows(path), lambda: VP.read_v(tmp_path, stem, "dev"),
                 lambda: J.output_meta_if_complete(tmp_path / f"{stem}.j1.npz", {}),
                 lambda: VP.encode_paths([path], {}, tmp_path),
                 lambda: B.read_v_verified(tmp_path, stem, "dev", dict.fromkeys(B.v_names(stem, "dev"), "")),
                 lambda: B.shard_stamps(tmp_path, "J2", [unit]), lambda: t012.read_scores(tmp_path, stem, {f"{stem}.dev.b.parquet": ""}, ""),
                 lambda: M2.merge_dev_acc({"shards": [unit], "j2_dir": tmp_path}),
                 lambda: M3._read({"j3_dir": tmp_path, "j3_files": {stem: {f"{stem}.dev.j3.npz": ""}}}, stem),
                 *(lambda f=f, k=k: f(path, **k) for f in (sample.read, sample.table, sample.arrays, sample.doc)
                   for k in ({}, {"total": True})),
                 lambda: sample.shard(path), lambda: sample.shard(path, stream=True), lambda: sample.rows(path)):
        with pytest.raises(L.LockedFile):
            call()
    r = J.process_shard({**job, "want": {"code_sha256": J.code_sha256()}, "min_free_bytes": 0})
    assert r["status"] == "failed" and "LockedFile" in r["error"]


def test_content_under_another_name_is_refused(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lastlightout import sample, vproduct as VP
    lo, _, _, test = L.ranges()
    for part, bad in ((~test, False), (test, True)):
        ids = lo[part][:3]
        for stem in (Path(OPEN).stem, "all"):
            pq.write_table(pa.table({"source_id": ids}), tmp_path / f"{stem}.parquet")
            VP.save_npz_det(tmp_path / f"{stem}.npz", {"sid": ids}, {})
            for call in (lambda: sample.table(tmp_path / f"{stem}.parquet", total=stem == "all"),
                         lambda: sample.arrays(tmp_path / f"{stem}.npz", total=stem == "all")):
                if bad:
                    with pytest.raises(L.LockedFile):
                        call()
                else:
                    call()
    with pytest.raises(L.UnknownFile):
        sample.table(tmp_path / "all.parquet")     # a run-level table is named as such


def test_folder_walks_skip_test_files(tmp_path):
    import s2_j1 as J
    done = tmp_path / "results" / "s1y-0001"
    done.mkdir(parents=True)
    names = [Path(p).name for p in (TEST, OPEN)]
    for n in names:
        (done / n).write_bytes(b"closed")
    (done / "result.json").write_text(json.dumps({"files": {n: {"sha256": "0"} for n in names}}))
    (tmp_path / "files.txt").write_text(f"{OPEN}\n{TEST}\n")
    for kw in ({"no_files_check": True}, {"files_list": tmp_path / "files.txt"}):
        found, rep = J.discover(tmp_path / "results", **kw)
        assert [f["name"] for f in found] == [names[1]] and rep["test_files_skipped"] == 1
        assert rep["missing_from_files_list"] == rep["not_in_files_list"] == 0
    assert L.skip_test(names) == ([names[1]], 1)


# ------------------------------------------------------------------ rehearsal of the chain with a lock
def test_chain_with_a_lock_in_a_temporary_repository(tmp_path):
    import pyarrow.parquet as pq
    from lastlightout import synth
    root, results = tmp_path / "repo", tmp_path / "results"
    skip = shutil.ignore_patterns("__pycache__", "*.nbi", "*.nbc")
    for d in ("src", "scripts", "experiments/S2", "experiments/S3"):
        shutil.copytree(ROOT / d, root / d, ignore=skip)
    paths = sorted([S1, OPEN, TEST])
    lines, files = ["path,sid_min,sid_max,role"], {}
    (results / "job").mkdir(parents=True)
    d = synth.make_rows(n_sources=700, seed=5, n_cells=18, rows_per_source=40.0)
    tab = synth.to_table(d)
    sid = d["source_id"]
    cut = np.array_split(np.unique(sid), len(paths))
    for p, ids in zip(paths, cut):
        f = results / "job" / Path(p).name
        a, b = np.searchsorted(sid, ids[0]), np.searchsorted(sid, ids[-1], "right")
        pq.write_table(tab.slice(a, b - a), f, compression="zstd")
        lines.append(f"{p},{ids[0]},{ids[-1]},{L.role(p)}")
        files[f.name] = {"size": f.stat().st_size, "sha256": sha(f.read_bytes())}
    (results / "job" / "result.json").write_text(json.dumps({"files": files}))
    pins = {L.LISTS["s1"]: f"{S1}\n", L.LISTS["all"]: "".join(f"{p}\n" for p in paths), L.RANGES: "\n".join(lines) + "\n"}
    code = (root / "src/lastlightout/testlock.py").read_text(encoding="utf-8")
    for (rel, old), text in pins.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.encode())
        assert old in code
        code = code.replace(old, sha(text.encode()))
    (root / "src/lastlightout/testlock.py").write_bytes(code.encode())
    listed = tmp_path / "files.txt"
    listed.write_bytes("".join(f"{p}\n" for p in paths).encode())
    cuts = tmp_path / "cuts.csv"
    cuts.write_bytes(b"path,cell\n" + f"{OPEN},1\n".encode())
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "code")

    def run(out, *extra):
        r = subprocess.run([sys.executable, "-B", str(root / "scripts/s2_chain.py"), "--root", str(tmp_path / out), "--results",
                            str(results), "--files-list", str(listed), "--workers", "2", "--threads", "1", "--min-free-gb", "0",
                            "--continue-on-failed-checks", *extra], capture_output=True, text=True, cwd=root)
        man = json.loads((tmp_path / out / "chain_manifest.json").read_text())
        return r, man
    stem = Path(TEST).stem
    # without a lock the test file is left out
    r, man = run("open", "--cut-cells", str(cuts), "--to", "J1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert man["steps"][0]["done"] == 2 and not list((tmp_path / "open").rglob(f"{stem}*"))
    # with a lock the whole chain runs on all three
    commit = git(root, "rev-parse", "HEAD")
    show = json.loads(subprocess.run([sys.executable, "-B", "-c", (
        f"import sys, json; sys.path.insert(0, {str(root / 'src')!r})\nfrom lastlightout import testlock as L\n"
        f"print(json.dumps(L.code_sha256({commit!r})))")], capture_output=True, text=True, check=True).stdout)
    inside = [p.relative_to(root).as_posix() for d in ("S2", "S3") for p in (root / "experiments" / d).rglob("*.json")]
    key = {"format": L.LOCK_FORMAT, "commit": commit, "code_sha256": show, "inputs": {
        **{p: sha((root / p).read_bytes().replace(b"\r\n", b"\n")) for p in inside},
        **{str(p): sha(p.read_bytes()) for p in (listed, cuts)}}}
    (root / "lock.json").write_text(json.dumps(key))
    r, man = run("early", "--cut-cells", str(cuts), "--lock", "lock.json")
    assert r.returncode == 2 and "not committed" in man["steps"][0]["error"]
    git(root, "add", "lock.json")
    git(root, "commit", "-qm", "lock")
    r, man = run("other", "--no-cut-cells", "--lock", "lock.json")
    assert r.returncode == 2 and "not an input of the lock" in man["steps"][0]["error"]
    assert not (root / L.LOG).exists()
    r, man = run("all", "--cut-cells", str(cuts), "--lock", "lock.json")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert [s["status"] for s in man["steps"]] == ["ok"] * 7 and man["steps"][0]["done"] == 3
    log = [x.split(",") for x in (root / L.LOG).read_text().splitlines()[1:]]
    assert log and {x[1] for x in log} == {TEST} and {x[2] for x in log} == {sha((root / "lock.json").read_bytes())}
    assert all(x[3].startswith("scripts/s2_") for x in log)


# ------------------------------------------------------------------ no reader beside sample.py
READERS = {"read_table", "read_pandas", "read_parquet", "ParquetFile", "ParquetDataset", "read_row_group", "read_row_groups",
           "iter_batches", "read_schema", "read_metadata", "scan_parquet", "parquet_scan", "open_dataset", "read_drop_holdout",
           "read_table_rows", "load_npz", "read_bytes_retry", "reduce_file", "read_csv", "read_json", "read_pickle",
           "read_feather", "read_hdf", "read_orc", "read_fwf", "read_excel", "read_bytes", "read_text", "ZipFile", "genfromtxt",
           "loadtxt", "fromfile", "memmap", "memory_map", "mmap", "open_file", "DictReader", "copyfileobj"}
LOADERS = {"np", "numpy", "pickle", "joblib", "marshal"}
MODULES = {"duckdb", "polars", "fastparquet", "pyarrow.dataset", "dask", "vaex", "h5py", "sqlite3", "pickle", "joblib", "shelve",
           "marshal", "astropy.table", "linecache", "fileinput"}
READER_MODULE = "src/lastlightout/sample.py"


def reader(n):
    """Name of the reader that a node mentions, else None. Any mention counts, so that an alias
    or a function passed on is seen too; ``open`` for writing and ``json.load`` of an open file do not."""
    if isinstance(n, ast.Attribute):
        of = n.value.id if isinstance(n.value, ast.Name) else ""
        if n.attr in READERS or (n.attr == "load" and of in LOADERS):
            return n.attr
        return "open" if n.attr == "open" and not getattr(n, "writes", False) else None
    if isinstance(n, ast.Name):
        return n.id if n.id in READERS or (n.id == "open" and not getattr(n, "writes", False)) else None
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return n.value if getattr(n, "looked_up", False) and n.value in READERS | {"open", "load"} else None
    if isinstance(n, ast.ImportFrom):
        every = [n.module or "", *(f"{n.module}.{a.name}" for a in n.names)]
        return next((x for x in every if x in MODULES or x.split(".")[0] in MODULES), None) or next(
            (a.name for a in n.names if a.name in READERS or (a.name == "load" and n.module in LOADERS)), None)
    if isinstance(n, ast.Import):
        return next((a.name for a in n.names if a.name in MODULES or a.name.split(".")[0] in MODULES), None)
    return None


def mark(tree):
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Name) and f.id == "getattr" and len(n.args) > 1:
            n.args[1].looked_up = True
        if "open" in (getattr(f, "attr", ""), getattr(f, "id", "")):
            first = isinstance(f, ast.Attribute) and not (isinstance(f.value, ast.Name) and f.value.id in ("io", "gzip", "bz2", "lzma"))
            mode = [k.value for k in n.keywords if k.arg == "mode"] or n.args[0 if first else 1:][:1]
            f.writes = bool(mode) and isinstance(mode[0], ast.Constant) and isinstance(mode[0].value, str) and bool(
                re.fullmatch(r"[rbt+]*[wxa][bt]*", mode[0].value))


def readers(tree):
    """{outermost function, or "<module>": names of the readers it uses}."""
    mark(tree)
    out, units = collections.defaultdict(set), []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            units += [(f"{n.name}.{getattr(m, 'name', '')}", m) for m in n.body]
        else:
            units.append((n.name if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) else "<module>", n))
    for name, n in units:
        for m in ast.walk(n):
            if (r := reader(m)):
                out[name].add(r)
    return dict(out)


# {reason: functions with the readers they may use}
ALLOW = {
    "results of the 1 % sample, catalogue columns that are not derived from light curves": """
        scripts/t013_followup.py:main read_csv read_parquet
        scripts/t014_count.py:job read_csv
        scripts/t014_count.py:main open read_parquet
        scripts/t017_subset.py:main read_parquet
        scripts/t018_neighbours.py:main read_parquet
        """,
    "single stars fetched by number; ids pass require_open_ids": """
        scripts/f1_fetch.py:main open
        scripts/f1_recover.py:check_plan open
        scripts/f1_recover.py:validate_batch open
        scripts/f1_recover.py:load_epochs open read_parquet
        scripts/f1_recover.py:load_weights open
        scripts/f1_recover.py:main open read_parquet
        scripts/f1_select.py:main open
        src/lastlightout/f1fetch.py:update_meta open
        src/lastlightout/f1fetch.py:load_ids read_parquet
        src/lastlightout/f1fetch.py:run_fetch open
        """,
    "catalogue queries and published tables; columns derived from light curves pass require_open_ids first": """
        scripts/f1_select.py:cached_query open
        scripts/t011.py:<module> open
        scripts/t011.py:get open
        scripts/t011.py:tap read_csv
        scripts/t011.py:member open
        scripts/t011.py:sample ZipFile open read_csv
        scripts/t011.py:resolve read_csv
        scripts/t011.py:tables read_csv
        scripts/t011.py:summary read_csv
        src/lastlightout/archive.py:parse_tap_csv read_csv
        """,
    "first probes of the archive interfaces: id lists read; the replies are saved and not decoded": """
        scripts/phase0/datalink_probe.py:ids DictReader
        scripts/phase0/dl_epoch.py:<module> DictReader
        scripts/phase0/probe_lib.py:manifest open
        scripts/phase0/tap_probe2.py:<module> DictReader
        """,
    "download and reduction jobs: must run for test files and show nothing; they write open rows, counts and hashes": """
        scripts/pool_coord.py:<module> read_json
        scripts/pool_coord.py:main read_json
        scripts/pool_worker.py:<module> read_json
        scripts/pool_worker.py:main read_json
        src/lastlightout/pool/cache.py:<module> read_json
        src/lastlightout/pool/cache.py:prepare_cache copyfileobj open read_json
        src/lastlightout/pool/coordinator.py:<module> read_json sqlite3
        src/lastlightout/pool/coordinator.py:move_file copyfileobj open
        src/lastlightout/pool/coordinator.py:Coordinator.enqueue read_json
        src/lastlightout/pool/coordinator.py:Coordinator._verify_result read_json
        src/lastlightout/pool/fetchreduce.py:<module> read_json
        src/lastlightout/pool/fetchreduce.py:verify_output read_drop_holdout
        src/lastlightout/pool/fetchreduce.py:reduce_file ParquetFile read_drop_holdout read_row_group read_schema
        src/lastlightout/pool/fetchreduce.py:_resume_records read_json
        src/lastlightout/pool/fetchreduce.py:_take_over open
        src/lastlightout/pool/fetchreduce.py:_Pipeline._reducer reduce_file
        src/lastlightout/pool/fetchreduce.py:fetch_reduce open
        src/lastlightout/pool/fetchreduce.py:verify_result read_json
        src/lastlightout/pool/ingest.py:ingest_data open read_drop_holdout
        src/lastlightout/pool/inputs.py:load_shard read_drop_holdout
        src/lastlightout/pool/protocol.py:Client.request open
        src/lastlightout/pool/protocol.py:hash_file open
        src/lastlightout/pool/protocol.py:read_json read_text
        src/lastlightout/pool/resources.py:<module> read_json
        src/lastlightout/pool/resources.py:HostWrites.__init__ read_json
        src/lastlightout/pool/worker.py:<module> read_json
        src/lastlightout/pool/worker.py:verify_environment read_json
        src/lastlightout/pool/worker.py:Worker.run_attempt open
        """,
    "settings, stamps, manifests and lists: numbers of a run and hashes, nothing of single stars": """
        scripts/run_shares.py:main open
        scripts/s1_draw.py:main open
        scripts/s1_queue.py:main open
        scripts/s2_batch.py:read_stamp read_text
        scripts/s2_batch.py:load_chain_config read_text
        scripts/s2_batch.py:run_units read_text
        scripts/s2_j1.py:read_files_list read_bytes
        scripts/s2_j1.py:discover read_text
        scripts/s2_j1.py:load_cut_cells DictReader open
        scripts/s2_j1.py:run read_text
        scripts/s2_m1.py:j1_outputs read_text
        scripts/s2_m1.py:compute read_text
        scripts/s2p1.py:lists DictReader open read_bytes
        scripts/s2p1.py:find_shard read_text
        scripts/s2p1.py:confirm_lock read_text
        scripts/s2p2.py:fit read_bytes
        scripts/s2p2.py:context read_bytes
        scripts/s2p2.py:confirm_lock read_text
        scripts/s2p2.py:has_record read_text
        scripts/s2p3.py:lists DictReader open
        scripts/s2p3.py:derive read_bytes
        scripts/s2p3.py:context read_bytes
        scripts/s2p3.py:confirm_lock read_text
        scripts/t012.py:load_config read_text
        scripts/t012.py:compute read_text
        scripts/t012.py:context read_text
        scripts/t012.py:lock read_text
        scripts/t013.py:load_config read_text
        scripts/t013.py:compute read_text
        scripts/t013.py:context read_text
        scripts/t015_runs.py:load_config read_text
        scripts/t015_runs.py:compute read_text
        scripts/t016_forecast.py:load_config read_text
        scripts/t016_forecast.py:model read_text
        scripts/t016_forecast.py:t015_summary read_text
        scripts/t016_forecast.py:read_sample read_text
        scripts/t016_forecast.py:load_hosts read_text
        scripts/t016_forecast.py:limit read_text
        scripts/t019_rules.py:load_config read_text
        scripts/t020_gauss.py:load_config read_text
        scripts/t021_vetoes.py:load_config read_text
        scripts/t022_null.py:load_config read_text
        scripts/t023_labels.py:load_config read_text
        scripts/population_table.py:load_config read_text
        scripts/population_table.py:file_list read_text
        scripts/population_table.py:used open
        scripts/population_table.py:visit_files read_text
        scripts/population_table.py:made_with read_text
        scripts/run_search.py:expected read_text
        scripts/run_search.py:same_settings read_text
        scripts/t029_orders.py:load read_text
        scripts/t029_orders.py:check_table read_text
        scripts/run_search.py:committed read_bytes
        scripts/run_search.py:checked read_text
        scripts/run_search.py:opening read_text
        scripts/run_search.py:check_s1 read_text
        src/lastlightout/detect.py:load_config open
        src/lastlightout/f3run.py:load_config open
        src/lastlightout/runstat.py:load_rule open
        src/lastlightout/vproduct.py:load_config read_text
        src/lastlightout/vproduct.py:load_medvar read_text
        src/lastlightout/vproduct.py:load_cn read_text
        src/lastlightout/vproduct.py:config_files read_text
        """,
    "file index from footers (row counts and id ranges)": """
        scripts/s0_index.py:finalize open
        scripts/s0_index.py:main open
        scripts/s1_draw.py:load_index read_table
        scripts/s1x_ranges.py:main read_bytes read_table
        src/lastlightout/s0index.py:metadata_from_footer read_metadata
        src/lastlightout/s0index.py:load_records open
        """,
    "hash of code, of settings or of a whole file, no content shown": """
        scripts/s1_queue.py:_sha256 open
        scripts/s1_queue.py:_checked_text open
        scripts/s2_batch.py:chain_config_sha read_text
        scripts/s2_j1.py:sha256_file open
        scripts/s2_j1.py:_package_imports read_bytes
        scripts/s2_j1.py:code_sha256 read_bytes
        scripts/s2p1.py:committed_bytes read_bytes
        scripts/t012.py:json_sha read_text
        scripts/t016_forecast.py:sha read_bytes
        src/lastlightout/vproduct.py:config_sha256 read_text
        src/lastlightout/vproduct.py:config_sha256_raw read_bytes
        """,
    "reads the download queue only; the fetched bytes are checked and stored, never opened as a table": """
        scripts/fetch_raw.py:<module> sqlite3
        """,
    "moves test files by name; compares hashes, reads job records and the queue": """
        scripts/s1x_move_tests.py:<module> sqlite3
        scripts/s1x_move_tests.py:file_sha256 open
        scripts/s1x_move_tests.py:plan read_text
        """,
    "container formats used by sample.py; read_table_rows alone only for synthetic tables": """
        scripts/s2_bench.py:cmd_run read_table_rows
        scripts/s2_j1.py:<module> read_bytes_retry
        scripts/s2_j1.py:output_meta_if_complete ZipFile
        src/lastlightout/vproduct.py:save_npz_det ZipFile
        src/lastlightout/vproduct.py:load_npz load
        src/lastlightout/vproduct.py:read_table_rows ParquetFile read_row_group
        """,
    "small result tables of a whole run in the repository": """
        scripts/t019_rules.py:check_t016 read_csv read_text
        scripts/t023_labels.py:check_t021 read_csv
        scripts/t023_labels.py:run read_csv
        """,
    "step 9: committed numbers and completeness of whole groups of files; no star, no light curve": """
        scripts/s9_limit.py:load read_csv
        """,
    "figures of step 9: the committed tables of completeness and limits; no star, no light curve": """
        scripts/s9_figures.py:recovery open DictReader
        scripts/s9_figures.py:main open
        """,
    "catalogue: saved outputs of steps 7 and 9 on the 11 listed stars, written after the lists were opened": """
        scripts/s9_catalogue.py:load open DictReader read_parquet
        """,
    "step 9: published figure and list of another survey, named by sha256, and the two small tables made from them": """
        scripts/s9_compare_ztf.py:load read_bytes
        scripts/s9_compare_ztf.py:digitise open
        scripts/s9_compare_ztf.py:summary read_csv
        scripts/s9_compare_ztf.py:main read_text
        """,
    "decoder without a name of its own; called by sample.py and by the download jobs": """
        src/lastlightout/f3.py:read_drop_holdout read_table
        """,
    "state of the computer": """
        src/lastlightout/f3.py:_rss_bytes_now open
        src/lastlightout/f3.py:_vmhwm_bytes open
        src/lastlightout/pool/thermal.py:libre_web open
        src/lastlightout/pool/thermal.py:power_status read_text
        src/lastlightout/pool/worker.py:cpu_flags read_text
        """,
    "finished speed test on archive files: writes counts and timings (docs/TEST_FILES.md)": """
        src/lastlightout/f3run.py:hash_file open
        src/lastlightout/f3run.py:F3Run.process ParquetFile read_drop_holdout read_schema
        """,
    "the lock itself: pinned lists, frozen inputs": """
        src/lastlightout/testlock.py:_pinned read_bytes
        src/lastlightout/testlock.py:_on_disk read_bytes
        src/lastlightout/testlock.py:_code_on_disk read_bytes
        src/lastlightout/testlock.py:Lock.read read_bytes
        """,
    "settings and lists of step 7, inputs of the lock; the forms of the judges hold random names": """
        scripts/s7_labels.py:text read_text
        scripts/s7_labels.py:published read_csv
        scripts/s7_inspect.py:judgements open DictReader
        """,
    "replies of the archive and of ZTF on the listed stars, whose ids passed the lock before the request": """
        scripts/s7_labels.py:scan_angles read_csv
        scripts/s7_labels.py:ztf read_csv
        """,
    "record of the openings of the list, and the lock that a folder belongs to": """
        scripts/run_search.py:interrupted read_text
        scripts/run_search.py:close read_text
        scripts/population_table.py:of_this_lock read_text
        """,
    "the list just written, opened only to flush it to the disk; nothing is read": """
        scripts/run_search.py:reveal open
        """,
}


def sources():
    for p in sorted([*(ROOT / "scripts").rglob("*.py"), *(ROOT / "src").rglob("*.py")]):
        yield p.relative_to(ROOT).as_posix(), ast.parse(p.read_bytes())


def allowed():
    out = {}
    for reason, text in ALLOW.items():
        for line in text.split("\n"):
            if line.strip():
                key, *names = line.split()
                assert key not in out and reason
                out[key] = set(names)
    return out


def test_no_reader_beside_the_one_module():
    ok, found = allowed(), {}
    for rel, tree in sources():
        if rel != READER_MODULE:
            found.update({f"{rel}:{f}": names for f, names in readers(tree).items()})
    new = {k: sorted(v - ok.get(k, set())) for k, v in found.items() if v - ok.get(k, set())}
    assert not new, f"reads files outside sample.py; use sample.py, or give a reason in ALLOW: {new}"
    old = {k: sorted(v - found.get(k, set())) for k, v in ok.items() if v - found.get(k, set())}
    assert not old, f"entries of ALLOW without a reader: {old}"


@pytest.mark.parametrize("code,want", [
    ("def f(p):\n    return pq.read_table(p)\n", {"f": {"read_table"}}),
    ("def f(d):\n    for p in d.glob('*'):\n        testlock.require_open(p)\n    return pq.read_pandas(d)\n", {"f": {"read_pandas"}}),
    ("def f(p):\n    return pickle.loads(Path(p).read_bytes())\n", {"f": {"read_bytes"}}),
    ("def f(p):\n    return [json.loads(q.read_text()) for q in p.parent.glob('*.json')]\n", {"f": {"read_text"}}),
    ("def f(p):\n    return pd.concat(map(pd.read_csv, p))\n", {"f": {"read_csv"}}),
    ("import pyarrow as pa\nimport pyarrow.dataset\n", {"<module>": {"pyarrow.dataset"}}),
    ("from pyarrow import dataset\n", {"<module>": {"pyarrow.dataset"}}),
    ("from pyarrow.parquet import read_table as r\n", {"<module>": {"read_table"}}),
    ("from numpy import load\n", {"<module>": {"load"}}),
    ("class A:\n    def g(self, p):\n        return np.load(p)\n", {"A.g": {"load"}}),
    ("def f(p):\n    return getattr(pq, 'read_table')(p)\n", {"f": {"read_table"}}),
    ("def f(p):\n    return fetchreduce.reduce_file(p)\n", {"f": {"reduce_file"}}),
    ("def f(p):\n    with open(p) as a, open(p, 'rb') as b, p.open() as c:\n        pass\n", {"f": {"open"}}),
    ("def f(p, m):\n    return open(p, m)\n", {"f": {"open"}}),
    ("def f(p):\n    with open(p, 'w') as a, p.open('wb') as b, open(p, mode='ab') as c:\n        json.dump(1, a)\n", {}),
    ("import duckdb\n", {"<module>": {"duckdb"}})])
def test_the_scan_finds(code, want):
    assert readers(ast.parse(code)) == want

def test_derived_values_of_test_stars_are_refused(monkeypatch):
    import pandas as pd
    from lastlightout import archive
    lo, _, _, test = L.ranges()
    closed, free = int(lo[test][0]), int(lo[~test][0])

    def reply(col, value):
        monkeypatch.setattr(archive, "tap_sync_raw", lambda *a, **k: archive.Response("", 200, b""))
        monkeypatch.setattr(archive, "parse_tap_csv", lambda *a, **k: pd.DataFrame({col: [value]}))
    q = "SELECT source_id, range_mag_g_fov FROM gaiadr4.vari_summary"
    reply("source_id", closed)
    with pytest.raises(L.LockedFile):
        archive.tap_sync(q)
    archive.tap_sync("SELECT source_id, ruwe FROM gaiadr4.gaia_source")
    reply("source_id", free)
    archive.tap_sync(q)
    reply("n", 5)
    with pytest.raises(ValueError):
        archive.tap_sync("SELECT COUNT(*) AS n FROM gaiadr4.vari_summary")
