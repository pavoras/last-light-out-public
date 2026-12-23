import ast
import collections
import hashlib
import json
import subprocess
from pathlib import Path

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


# ------------------------------------------------------------------ lock file
def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                          cwd=root, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Temporary repository: frozen code and thresholds, then a committed lock."""
    L.roles()                                      # from the real lists
    monkeypatch.setattr(L, "ROOT", tmp_path)
    for name, text in (("src/a.py", "A = 1\n"), ("scripts/b.py", "B = 1\n"), ("cfg.json", "{}\n")):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(text.encode())
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "code")
    commit = git(tmp_path, "rev-parse", "HEAD")
    doc = {"format": L.LOCK_FORMAT, "commit": commit, "code_sha256": L.code_sha256(commit), "thresholds": "cfg.json",
           "thresholds_sha256": hashlib.sha256(b"{}\n").hexdigest()}

    def write(add=True, **change):
        (tmp_path / "lock.json").write_text(json.dumps({**doc, **change}))
        if add:
            git(tmp_path, "add", "lock.json")
            git(tmp_path, "commit", "-qm", "lock", "--allow-empty")
        return tmp_path / "lock.json"
    return tmp_path, write


def refused(lock, match=None):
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
    with pytest.raises(L.LockedFile):
        L.require_open(TEST)                       # never without the argument
    monkeypatch.setenv("GIT_DIR", str(root / "elsewhere"))
    L.require_open(TEST, lock=lock)
    with pytest.raises(L.UnknownFile):
        L.require_open("x.parquet", lock=lock)


def test_edited_lock_is_refused(repo):
    root, write = repo
    lock = write()
    lock.write_text(lock.read_text() + "\n")
    refused(lock, "differs")
    git(root, "update-index", "--assume-unchanged", "lock.json")
    refused(lock, "differs")


@pytest.mark.parametrize("change", [{"format": "x"}, {"commit": "HEAD"}, {"commit": "0" * 40}, {"code_sha256": "0" * 64},
                                    {"thresholds": "no.json"}, {"thresholds": "../x"}, {"thresholds_sha256": "0" * 64},
                                    {"force": "yes"}, {"thresholds": 1}])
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
    from lastlightout import vproduct as VP
    stem = Path(TEST).stem
    path = tmp_path / f"{stem}.parquet"            # does not exist: any attempt to open it is another error
    job = {"path": str(path), "want": {}}
    unit = {"stem": stem, "name": path.name, "files": {f"{stem}.dev.s2acc.npz": ""}}
    for call in (lambda: J2.compute(job), lambda: P1.compute(job), lambda: P2.compute(job), lambda: P3.compute(job),
                 lambda: J.load_j1(tmp_path / f"{stem}.j1.npz"), lambda: VP.read_rows(path), lambda: VP.read_v(tmp_path, stem, "dev"),
                 lambda: J.output_meta_if_complete(tmp_path / f"{stem}.j1.npz", {}), lambda: P1.find_shard(tmp_path, path.name),
                 lambda: VP.encode_paths([path], {}, tmp_path),
                 lambda: B.read_v_verified(tmp_path, stem, "dev", dict.fromkeys(B.v_names(stem, "dev"), "")),
                 lambda: B.shard_stamps(tmp_path, "J2", [unit]), lambda: t012.read_scores(tmp_path, stem, {f"{stem}.dev.b.parquet": ""}, ""),
                 lambda: M2.merge_dev_acc({"shards": [unit], "j2_dir": tmp_path}),
                 lambda: M3._read({"j3_files": {stem: {}}}, stem),
                 lambda: list(P2.read_histograms(tmp_path, {stem: {}}, {}))):
        with pytest.raises(L.LockedFile):
            call()
    r = J.process_shard({**job, "want": {"code_sha256": J.code_sha256()}, "min_free_bytes": 0})
    assert r["status"] == "failed" and "LockedFile" in r["error"]
    done = tmp_path / "results" / "s1y-0001"
    done.mkdir(parents=True)
    (done / path.name).write_bytes(b"closed")
    (done / "result.json").write_text(json.dumps({"files": {path.name: {"sha256": "0"}}}))
    with pytest.raises(L.LockedFile):
        J.discover(tmp_path / "results", None, no_files_check=True)


# ------------------------------------------------------------------ no reader without the lock
READERS = {"read_table", "read_parquet", "ParquetFile", "ParquetDataset", "read_row_group", "read_schema", "read_metadata",
           "scan_parquet", "parquet_scan", "read_drop_holdout", "read_table_rows", "load_npz", "load_npz_bytes", "read_parquet_bytes",
           "read_verified", "read_bytes_retry"}
MODULES = {"duckdb", "polars", "fastparquet", "pyarrow.dataset"}
FOLDERS = ("pool/results", "pool/s2", "fetch_reduce.json", "EpochPhotometry_", "*.parquet")
GUARDS = {"require_open"}
POOL = "download and reduction job: must run for test files, shows nothing; writes open rows, counts and hashes"
CALLER = "bytes or path given by a caller that holds the lock"
MODEL = "reads the noise model, no shard"
TOTAL = "table over all files of a run whose per-file inputs passed the lock"
SOURCES = "single sources fetched by number, no archive file"
SPEED = "throughput test on archive files, finished: writes counts and timings"
INDEX = "file index from footers"
ALLOW = {
    "src/lastlightout/pool/fetchreduce.py": POOL, "src/lastlightout/pool/ingest.py": POOL,
    "src/lastlightout/pool/inputs.py": POOL,
    "src/lastlightout/f3.py": "decoder used by the download job; its other callers hold the lock",
    "src/lastlightout/f3run.py": SPEED,
    "src/lastlightout/s0index.py": INDEX,
    "scripts/s1_draw.py:load_index": INDEX, "scripts/s2_bench.py": "synthetic table",
    **{f"scripts/s2_batch.py:{f}": CALLER for f in ("read_verified", "load_npz_bytes", "read_parquet_bytes")},
    "src/lastlightout/vproduct.py:load_npz": CALLER,
    "src/lastlightout/vproduct.py:read_table_rows": "body of read_rows, which holds the lock; used alone for a synthetic table",
    "scripts/s2_batch.py:load_model_npz": MODEL, "scripts/s2_m3.py:compute": MODEL,
    "scripts/t015_lookup.py": TOTAL, "scripts/t019_rules.py": TOTAL,
    **{f"scripts/t016_forecast.py:{f}": TOTAL for f in ("read_sample", "fetch", "load_hosts", "limit")},
    "src/lastlightout/f1fetch.py": SOURCES, "scripts/f1_recover.py": SOURCES,
}


def called(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def names_reader(node):
    """A use of a reader: any mention, so that an alias or a function passed on counts too."""
    if isinstance(node, ast.Attribute):
        return node.attr in READERS or (node.attr in ("load", "memmap", "fromfile") and isinstance(node.value, ast.Name)
                                        and node.value.id in ("np", "numpy"))
    if isinstance(node, ast.Name):
        return node.id in READERS
    if isinstance(node, ast.ImportFrom):
        return node.module in MODULES or any(a.name in READERS or f"{node.module}.{a.name}" in MODULES for a in node.names)
    if isinstance(node, ast.Import):
        return any(a.name in MODULES for a in node.names)
    return False


def unlocked(tree):
    """Outermost functions ("<module>" for the rest) that use a reader with no guard on an earlier line."""
    out = []
    units, rest = [], []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            units += [(f"{n.name}.{getattr(m, 'name', '')}", [m]) for m in n.body]
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            units.append((n.name, [n]))
        else:
            rest.append(n)
    for name, nodes in [*units, ("<module>", rest)]:
        every = [m for n in nodes for m in ast.walk(n)]
        reads = [m.lineno for m in every if names_reader(m)]
        guards = [m.lineno for m in every if isinstance(m, ast.Call) and called(m) in GUARDS]
        if reads and not (guards and min(guards) < min(reads)):
            out.append(name)
    return out


def sources():
    for p in sorted([*(ROOT / "scripts").rglob("*.py"), *(ROOT / "src").rglob("*.py")]):
        yield p.relative_to(ROOT).as_posix(), ast.parse(p.read_bytes())


def test_no_reader_without_the_lock():
    used, bad = set(), []
    for rel, tree in sources():
        for name in unlocked(tree):
            key = next((k for k in (rel, f"{rel}:{name}") if k in ALLOW), None)
            used.add(key)
            if key is None:
                bad.append(f"{rel}:{name}")
    assert not bad, "reads parquet or npz without testlock.require_open before it: " + ", ".join(bad)
    assert not set(ALLOW) - used, "entries of ALLOW without a reader"


def test_scripts_that_name_result_folders_hold_the_lock():
    bad = []
    for rel, tree in sources():
        text = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and "\n" not in n.value]
        if any(f in t for f in FOLDERS for t in text) and rel not in FOLDERS_ALLOW and not any(
                isinstance(n, ast.Call) and called(n) in GUARDS for n in ast.walk(tree)):
            bad.append(rel)
    assert not bad, bad


FOLDERS_ALLOW = {"src/lastlightout/pool/cache.py": POOL, "src/lastlightout/pool/protocol.py": POOL,
                 "src/lastlightout/f3.py": ALLOW["src/lastlightout/f3.py"],
                 "scripts/s0_index.py": INDEX, "src/lastlightout/s0index.py": INDEX,
                 "scripts/phase0/speed.py": "download speed of one file outside the sample"}


@pytest.mark.parametrize("code,want", [
    ("def f(p):\n    return pq.read_table(p)\n", ["f"]),
    ("def f(p):\n    testlock.require_open(p)\n    return pq.read_table(p)\n", []),
    ("def f(p):\n    t = pq.read_table(p)\n    testlock.require_open(p)\n", ["f"]),
    ("from pyarrow.parquet import read_table as r\nr('x')\n", ["<module>"]),
    ("def f(p):\n    return map(pd.read_parquet, p)\n", ["f"]),
    ("class A:\n    def g(self, p):\n        return np.load(p)\n", ["A.g"]),
    ("import duckdb\n", ["<module>"]),
    ("def f(p):\n    return json.load(p)\n", [])])
def test_the_scan_finds(code, want):
    assert unlocked(ast.parse(code)) == want
