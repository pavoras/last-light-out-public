"""Test files and rehearsal behind the lock (src/lastlightout/lockedrun.py, lockedarchive.py and the programs of
step 5): one synthetic repository with three synthetic files. The way of the test files is gone with every program as a
process of its own, as in earnest; the rehearsal and the refusals run one after the other in one process (``SERVE``)."""
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import extension_series as E  # noqa: E402
import population_table as Y  # noqa: E402
import run_search as R  # noqa: E402
import t015_lookup as LU  # noqa: E402
from lastlightout import archive, f1fetch, holdout, lockedarchive as LA, lockedrun as LR, testlock as L  # noqa: E402
import test_s9 as T9  # noqa: E402
from test_s6 import SMALL  # noqa: E402
from test_testlock import OPEN, S1, TEST, git, sha  # noqa: E402

PREREG = "prereg/PR-9_final_limit.md"
LOCK, OPEN_IN, TEST_IN = T9.CFG["lock"], T9.CFG["inputs"]["open"], T9.CFG["inputs"]["test"]
BOOT, PURITY = OPEN_IN["bootstrap"], LR.INSPECTED
S6 = ("experiments/S6/completeness.json", OPEN_IN["completeness"])
# keys of the completeness that reveal compares
CHECKED = ("format", "role", "population_sha256", "search_sha256", "completeness_settings", "search_settings", *Y.X.R15.settings())


def made_up(role, k=(0, 0)):
    """The made-up inputs of the final limit, the tables with the line ends that ``s6_completeness.py`` writes."""
    d, p = T9.inputs(role, k), T9.CFG["inputs"][role]
    for k in ("bootstrap", "table"):
        d[p[k]] = d[p[k]].replace(b"\r\n", b"\n")
    return T9.changed(d, role, "completeness", **{f"{k}_sha256": sha(d[p[k]]) for k in ("bootstrap", "table")})


# an archive that answers from the synthetic catalogue; it stands in scripts/, so that a lock works below it
FAKE = r'''
import os, re, runpy, sys
from pathlib import Path
import pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
from lastlightout import archive
SKY = pd.read_csv(sys.argv[1])


def tap_sync(q, *, manifest_path=None, **k):
    r = [[int(x) for x in m] for m in re.findall(r"BETWEEN (\d+) AND (\d+)", q)]
    d = SKY[sum(SKY.source_id.between(a, b).astype(int) for a, b in r) > 0].sort_values("source_id")
    if "COUNT" in q:
        d = pd.DataFrame({"n": [len(d)]})
    elif "JOIN" in q:
        d = pd.DataFrame({"star": d.source_id, "apart": 0, "source_id": d.source_id, "dist": 0., "g": 15.})
    elif "parallax_over_error >" not in q:
        last = int(re.findall(r"source_id = (\d+)", q)[-1])
        d = pd.DataFrame({"source_id": [last], "ra": 1., "dec": 1., "g": 15., "apart": 0})
    return d.reset_index(drop=True), None, False


def stop_after(n, real=os.fsync):
    """The program is killed after the n-th record of an opening of the list."""
    left = [n]

    def fsync(f):
        real(f)
        if sys._getframe(1).f_code.co_name == "opening":
            left[0] -= 1
            if not left[0]:
                os._exit(9)
    os.fsync = fsync


if __name__ == "__main__":
    archive.tap_sync = tap_sync
    if "STOP_AFTER" in os.environ:
        stop_after(int(os.environ["STOP_AFTER"]))
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
'''

# the programs one after the other in one process: a command per line; each one checks its lock anew
SERVE = r'''
import contextlib, importlib, io, json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
import compiled; compiled.start(__name__)
import fake_archive
from lastlightout import archive, testlock

if __name__ == "__main__":
    archive.tap_sync = fake_archive.tap_sync
    for line in sys.stdin:
        name, *argv = json.loads(line)
        testlock._CHECKED.clear()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = importlib.import_module(name.removesuffix(".py")).main(argv)
            except SystemExit as e:                 # argparse
                code = e.code
        print(json.dumps([code, out.getvalue(), err.getvalue()]), flush=True)
'''


class Repo:
    """The synthetic repository with its chains, and the commands."""

    def __init__(self, base):
        self.base, self.root, self.code, self.server = base, base / "repo", None, None

    def write(self, rel, doc):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(doc if isinstance(doc, bytes) else (doc if isinstance(doc, str) else json.dumps(doc)).encode())

    def commit(self, *paths):
        git(self.root, "add", *(paths or ["."]))
        git(self.root, "commit", "-qm", "x")

    def lock(self, *names, leave_out=()):
        """Write and commit locks of the present code; ``leave_out``: for each the input that it lacks."""
        commit = git(self.root, "rev-parse", "HEAD")
        if self.code is None:           # the code stays the same in all tests
            self.code = json.loads(subprocess.run([sys.executable, "-B", "-c", (
                f"import sys, json; sys.path.insert(0, {str(self.root / 'src')!r})\nfrom lastlightout import testlock as L\n"
                f"print(json.dumps(L.code_sha256({commit!r})))")], capture_output=True, text=True, check=True).stdout)
        inside = [p.relative_to(self.root).as_posix() for p in (self.root / "experiments").rglob("*.json")]
        inside = [p for p in inside if p not in (LOCK, *TEST_IN.values()) and "/S8/" not in p and not (
            p.startswith("experiments/S9/") and p not in LR.FIXED)]
        hashes = {p: sha((self.root / p).read_bytes().replace(b"\r\n", b"\n")) for p in [*inside, PREREG, BOOT, OPEN_IN["table"]]}
        for name, gone in zip(names, leave_out or [None] * len(names)):
            assert gone is None or gone in hashes
            self.write(name, {"format": L.LOCK_FORMAT, "commit": commit, "code_sha256": self.code,
                              "inputs": {p: h for p, h in hashes.items() if p != gone}})
        self.commit(*names)

    def alone(self, *a, stop=None):
        """A program as a process of its own."""
        env = os.environ if stop is None else {**os.environ, "STOP_AFTER": str(stop)}
        a = [str(self.root / "scripts" / a[0]), *map(str, a[1:])]
        return subprocess.run([sys.executable, "-B", str(self.root / "scripts/fake_archive.py"), str(self.base / "sky.csv"), *a],
                              capture_output=True, text=True, cwd=self.root, env=env)

    def run(self, *a):
        if self.server is None:
            self.err = open(self.base / "server.txt", "w")
            self.server = subprocess.Popen([sys.executable, "-B", str(self.root / "scripts/serve.py"), str(self.base / "sky.csv")],
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, cwd=self.root)
        self.server.stdin.write(json.dumps([str(x) for x in a]) + "\n")
        self.server.stdin.flush()
        line = self.server.stdout.readline()
        assert line, (a, (self.base / "server.txt").read_text()[-3000:])
        return subprocess.CompletedProcess(a, *json.loads(line))

    def close(self):
        if self.server is not None:
            self.server.stdin.close()
            self.server.wait()
            self.server.stdout.close()
            self.err.close()

    def ok(self, *a, alone=False):
        r = (self.alone if alone else self.run)(*a)
        assert r.returncode == 0, (a, r.stdout[-3000:] + r.stderr[-3000:])
        return r.stdout

    def refused(self, word, *a):
        r = self.run(*a)
        assert r.returncode == 2 and word in r.stderr and not r.stdout, (a, r.stdout[-2000:] + r.stderr[-2000:])

    def series(self, *more):
        return ("extension_series.py", "--results", self.base / "results", "--m1", self.base / "s1/m1", "--out",
                self.base / "x", "--cut-cells", self.base / "cuts.csv", "--min-free-gb", 0, *more)

    def steps(self, chain, files, lock, table, folder):
        """{name: command} from the catalogue to the expected number."""
        who = ("--files", files, *(("--lock", lock) if lock else ()))
        pop = lambda k: ("population_table.py", k, "--chain", self.base / chain, "--out", table, "--config",
                         self.root / LR.CONFIG, *who)
        res = lambda n: ("--result", self.root / folder / n)
        return {"catalogue": pop("catalogue"), "stars": pop("stars"), "table": (*pop("table"), *res("population.json")),
                "noise": ("noise_widths.py", "--table", table, *who, *res("noise.json")),
                "fetch": ("neighbour_cut.py", "fetch", "--out", table, *who),
                "cut": ("neighbour_cut.py", "table", "--out", table, *who, *res("neighbours.json")),
                "search": ("run_search.py", "search", "--table", table, *who),
                "expected": ("run_search.py", "expected", "--table", table, *who, *res("expected.json"))}


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    import pyarrow.parquet as pq
    from lastlightout import synth
    base = tmp_path_factory.mktemp("final")
    r = Repo(base)
    skip = shutil.ignore_patterns("__pycache__", "*.nbi", "*.nbc")
    for d in ("src", "scripts", *(f"experiments/{k}" for k in ("S2", "S3", "S2P2", "T012", "T013", "T015", "T016", "T022"))):
        shutil.copytree(ROOT / d, r.root / d, ignore=skip)
    r.write("scripts/fake_archive.py", FAKE)
    r.write("scripts/serve.py", SERVE)
    paths = sorted([S1, OPEN, TEST])
    # a group of stars that are fainter by 0.4 mag for 300 days: something to select
    d = synth.make_rows(n_sources=700, seed=5, n_cells=18, rows_per_source=150.0, step=(2500., 2800., .4, 14., 16.))
    tab, sid = synth.to_table(d), d["source_id"]
    lines, files = ["path,sid_min,sid_max,role"], {}
    (base / "results" / "job").mkdir(parents=True)
    for p, ids in zip(paths, np.array_split(np.unique(sid), 3)):
        f = base / "results" / "job" / Path(p).name
        a, b = np.searchsorted(sid, ids[0]), np.searchsorted(sid, ids[-1], "right")
        pq.write_table(tab.slice(a, b - a), f, compression="zstd")
        lines.append(f"{p},{ids[0]},{ids[-1]},{L.role(p)}")
        files[f.name] = {"size": f.stat().st_size, "sha256": sha(f.read_bytes())}
    (base / "results" / "job" / "result.json").write_text(json.dumps({"files": files}))
    pins = {L.LISTS["s1"]: f"{S1}\n", L.LISTS["all"]: "".join(f"{p}\n" for p in paths), L.RANGES: "\n".join(lines) + "\n"}
    code = (r.root / "src/lastlightout/testlock.py").read_text(encoding="utf-8")
    for (rel, old), text in pins.items():
        r.write(rel, text)
        assert old in code
        code = code.replace(old, sha(text.encode()))
    r.write("src/lastlightout/testlock.py", code)
    ids = np.unique(sid)
    sky = pd.DataFrame({"source_id": ids, **{k: 1. for k in Y.NAMES if k != "source_id"}})
    sky = sky.assign(ra=10 + np.arange(ids.size) * .01, dec=20., parallax=5., snr=50., ruwe=1., g_cat=15., logg=4.5)
    sky[Y.NAMES].to_csv(base / "sky.csv", index=False)
    (base / "s1results" / "job").mkdir(parents=True)
    shutil.copy(base / "results" / "job" / Path(S1).name, base / "s1results" / "job")
    (base / "s1results" / "job" / "result.json").write_text(json.dumps({"files": {Path(S1).name: files[Path(S1).name]}}))
    (base / "cuts.csv").write_bytes(b"path,cell\n" + f"{OPEN},1\n".encode())
    listed = base / "s1.txt"
    listed.write_bytes(f"{S1}\n".encode())
    t13 = json.loads((r.root / "experiments/T013/config.json").read_text(encoding="utf-8"))
    r.write("experiments/T013/config.json", {**t13, "files_sha256": sha(f"{Path(S1).name}\n".encode())})
    git(r.root, "init", "-q")
    r.commit()
    out = subprocess.run([sys.executable, "-B", str(r.root / "scripts/s2_chain.py"), "--root", str(base / "s1"), "--results",
                          str(base / "s1results"), "--files-list", str(listed), "--no-cut-cells", "--workers", "1", "--threads", "1",
                          "--min-free-gb", "0", "--continue-on-failed-checks", "--to", "J2"], capture_output=True, text=True, cwd=r.root)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    cfg = json.loads((ROOT / LR.CONFIG).read_text(encoding="utf-8"))
    cfg["orders"].update(each=50, each_other=4, bootstrap=50)
    cfg.update(cut_cells_sha256=sha((base / "cuts.csv").read_bytes()), m1_sha256=Y.B.m1_lineage(base / "s1/m1")[0]["content_sha256"])
    cfg["population"]["min_visits"] = 20
    r.write(LR.CONFIG, cfg)
    for p in (S6[0], *LR.FIXED):
        r.write(p, {"p": p})
    for p, data in made_up("open").items():
        r.write(p, data)
    r.write(LR.LIMIT, {**T9.CFG, "files": {**T9.CFG["files"], "test": 1}})
    r.write(S6[0], {**SMALL, "n_hosts": 2, "hosts_per_part": 1, "min_hosts": 1})
    r.write(PREREG, "text\n")
    s = lambda p: sha((r.root / p).read_bytes())
    r.write(LR.STEP6, {"format": R.SETTINGS_FORMAT, "search_sha256": "that of the open files", "s5_config_sha256": s(LR.CONFIG),
                       "deciding_case": cfg["comparable"]["deciding"], "expected_sha256": s("experiments/S5/expected.json"),
                       **{k: p for k, p in zip(LR.COMPLETENESS, S6)}, **{f"{k}_sha256": s(p) for k, p in zip(LR.COMPLETENESS, S6)}})
    r.commit()
    r.lock("lock.json", LOCK)
    yield r
    r.close()


def log(repo):
    p = repo.root / L.LOG
    return [x.split(",") for x in p.read_text().splitlines()[1:]] if p.exists() else []


def test_refused_before_anything_is_opened(repo):
    """No lock, one that is not committed, one without an input that the last step needs, a lock with other files."""
    t = repo.base / "early"
    both = lambda files, lock: (repo.series("--files", files, *(("--lock", lock) if lock else ())),
                                *repo.steps("x", files, lock, t, "experiments/S9").values())
    for cmd in both("test", None):
        repo.refused("needs --lock", *cmd)
    repo.refused("needs --lock", *repo.steps("s1", "rehearsal", None, t, "experiments/S8")["stars"])
    repo.refused("needs --lock", "run_search.py", "reveal", "--table", t, "--files", "test")
    for cmd in both("open", "lock.json")[::3]:
        repo.refused("a lock belongs to", *cmd)
    repo.refused("a lock belongs to", "run_search.py", "reveal", "--table", t, "--lock", "lock.json")
    shutil.copy(repo.root / "lock.json", repo.root / "new.json")
    repo.refused("not committed", *repo.series("--files", "test", "--lock", "new.json"))
    (repo.root / "new.json").unlink()
    gone = (LR.CONFIG, LR.STEP6, *S6, PREREG, BOOT, OPEN_IN["table"], *LR.FIXED, OPEN_IN["selected"], "experiments/T013/config.json",
            "experiments/S2P2/confirmation.json")
    names = [f"part{i}.json" for i in range(len(gone))]
    repo.lock(*names, leave_out=gone)
    for i, (p, name) in enumerate(zip(gone, names)):
        cmd = (repo.series("--files", "test", "--lock", name), repo.steps("x", "test", name, t, "experiments/S9")["search"],
               ("run_search.py", "reveal", "--table", t, "--files", "test", "--lock", name))[i % 3]
        repo.refused("pre-registration is not" if p == PREREG else f"{Path(p).name} is not an input of the lock", *cmd)
    for cmd in both("test", "lock.json"):
        repo.refused(f"takes {LOCK} as lock", *cmd)
    other = repo.base / "other.json"
    shutil.copy(repo.root / LR.CONFIG, other)
    cmd = list(repo.steps("x", "test", LOCK, t, "experiments/S9")["search"])
    repo.refused("takes experiments/S5/config.json only", *cmd, "--config", other)
    assert not t.exists() and not (repo.base / "x").exists() and not log(repo)


def full(repo, chain, files, lock, table, folder, alone=False):
    for k, cmd in repo.steps(chain, files, lock, table, folder).items():
        text = repo.ok(*cmd, alone=alone)
        assert "selected" not in text, k
    key = sha((repo.root / lock).read_bytes())
    for name in ("population", "noise", "neighbours", "expected"):
        assert json.loads((repo.root / folder / f"{name}.json").read_text())["lock_sha256"] == key, name
    for f in (table, table / "neighbours", table / "search", table / "expected"):
        assert json.loads((f / "run.lock").read_text())["lock_sha256"] == key
    return pd.read_parquet(table / "population.parquet"), pd.read_parquet(table / "search.parquet")


def completeness(files, table, out, result, lock="lock.json", role=None):
    return ("s6_completeness.py", "run", "--table", table, "--role", role or LR.KINDS[files], "--out", out, "--result", result,
            *(("--lock", lock) if lock else ()))


def with_numbers(repo):
    """Two stars in one file do not give the final limit: the numbers that it reads, made up; all the rest is that of the run."""
    d, made = json.loads((repo.root / TEST_IN["completeness"]).read_text()), made_up("test")
    m = json.loads(made[TEST_IN["completeness"]])
    columns = lambda b: set(pd.read_csv(io.BytesIO(b), comment="#").columns)
    for k in ("headline", "least_favourable"):
        assert set(m[k][0]) <= set(d[k][0]) and {x["shape"] for x in m[k]} <= {x["shape"] for x in d[k]}
    for k in ("bootstrap", "table"):
        assert columns(made[TEST_IN[k]]) <= columns((repo.root / TEST_IN[k]).read_bytes())
        repo.write(TEST_IN[k], made[TEST_IN[k]])
    repo.write(TEST_IN["completeness"], {**d, **{k: m[k] for k in ("headline", "least_favourable", "bootstrap_sha256", "table_sha256")}})
    repo.commit("experiments/S9")


def completeness_first(repo, files, table, show):
    """Refused without the completeness, before it is committed, and with a wrong value of any key; then committed."""
    out, result = table.with_name(f"{table.name}_c"), repo.root / R.COMPLETE[files]
    run = completeness(files, table, out, result, show[-1])
    for name in ("population", "noise", "neighbours", "expected"):
        d = json.loads((repo.root / R.NUMBERS[files]).with_name(f"{name}.json").read_text())
        assert d["files_left_out"] == {} and d["files"] == 1
    repo.refused("no completeness of these files", *show)
    # the lock of the table, and the settings that it names
    repo.refused("needs --lock" if files == "test" else "another lock", *completeness(files, table, out, result, None))
    repo.refused("a lock belongs to", *completeness(files, table, out, result, role="open"))
    repo.refused("", *completeness(files, table, out, result, role={"test": "s1", "rehearsal": "test"}[files]))
    repo.refused("not the settings of the completeness", *run, "--config", repo.root / LR.CONFIG)
    shutil.rmtree(out, ignore_errors=True)
    text = repo.ok(*run)
    good = json.loads(result.read_text())
    assert good["lock_sha256"] == sha((repo.root / show[-1]).read_bytes()) and good["files_left_out"] == {}
    assert json.loads((out / "run.lock").read_text())["lock_sha256"] == good["lock_sha256"]
    assert "own_run" not in text + result.with_suffix(".csv").read_text().split("\n", 9)[-1] and "lost_own_run" not in result.read_text()
    losses = ("s6_completeness.py", "losses", *run[2:-3], table / "losses.csv", *run[-2:])
    repo.refused("not opened", *losses)
    repo.refused("completeness of these files: not committed", *show)
    for k in CHECKED if files == "test" else ["role"]:
        repo.write(R.COMPLETE[files], {**good, k: "other"})
        repo.commit()
        repo.refused(f"completeness of these files: {k} is not", *show)
    repo.write(R.COMPLETE[files], good)
    repo.commit()
    return losses


def test_rehearsal(repo):
    """The whole way on validation cells of S1."""
    t, folder, before = repo.base / "tr", "experiments/S8", log(repo)
    pop, found = full(repo, "s1", "rehearsal", "lock.json", t, folder)
    assert len(pop) and set(pop.file) == {Path(S1).stem} and log(repo) == before
    salt = json.loads(next((repo.base / "s1/m1").glob("*config*.json")).read_text(encoding="utf-8"))["devval_salt"]
    assert Y.VP.cell_partition(np.unique(pop.source_id.to_numpy() >> 43), salt).all()
    show = ("run_search.py", "reveal", "--table", t, "--files", "rehearsal", "--lock", "lock.json")
    repo.refused("not committed", *show)
    repo.commit(folder)
    losses = completeness_first(repo, "rehearsal", t, show)
    out = repo.ok(*show)
    repo.ok(*losses)
    assert "lost_own_run" in (t / "losses.csv").read_text()
    repo.refused("have these losses in the results", *losses[:-2])
    s = pd.read_parquet(t / "survivors.parquet")
    assert set(s.source_id) == set(found.source_id[found.selected]) and '"selected":' in out
    repo.refused("opened before", *show)
    # tables of the rehearsal are not taken for those of the test files
    repo.refused("made with other settings", "run_search.py", "search", "--table", t, "--files", "test", "--lock", LOCK)
    assert not (repo.root / R.ONCE).exists()


def stamp(repo):
    return json.loads(next((repo.base / "x/j2").glob(f"{Path(TEST).stem}*.json")).read_text(encoding="utf-8"))


def limit(repo, t):
    """The last step on the result of ``reveal``."""
    repo.ok("s9_limit.py", "selected", "--group", "test", "--table", t, "--lock", LOCK)
    repo.commit(TEST_IN["selected"])
    repo.ok("s9_limit.py", "limit", "--group", "test")
    d = json.loads((repo.root / "experiments/S9/result_test.json").read_text())
    assert d["blind"] and d["selected"]["missing_ruwe_allowed"] == len(pd.read_parquet(t / "survivors.parquet"))
    return d


def test_test_files(repo):
    """The whole way of the test file: refusals, an opening that is killed, the final limit, and all again with a new lock."""
    t, folder, test, once = repo.base / "tt", "experiments/S9", ("--files", "test", "--lock", LOCK), repo.root / R.ONCE
    show, before = ("run_search.py", "reveal", "--table", t, *test), len(log(repo))
    repo.refused("no open file", *repo.series("--only", Path(S1).stem))
    (repo.base / "results/job" / Path(OPEN).name).unlink()          # not needed for the test files
    repo.ok(*repo.series(*test), alone=True)
    st = stamp(repo)
    key = sha((repo.root / LOCK).read_bytes())
    assert st["record"]["lock_sha256"] == st["want"]["lock_sha256"] == key
    assert "1 complete" in repo.ok(*repo.series(*test), alone=True) and stamp(repo) == st
    pop, found = full(repo, "x", "test", LOCK, t, folder, alone=True)
    assert set(pop.file) == {Path(TEST).stem} and found.selected.any()
    rows = log(repo)[before:]
    assert rows and {x[1] for x in rows} == {TEST} and {x[2] for x in rows} == {key}
    # one row for every program that opened it
    assert {Path(x[3]).name for x in rows} >= {"extension_series.py"} and len(rows) == len({tuple(x) for x in rows})
    repo.refused("not committed", *show)
    repo.commit(folder)
    losses = completeness_first(repo, "test", t, show)
    # what the last step would refuse
    repo.refused("the final limit would be refused after the opening", *show)
    with_numbers(repo)
    keep = (repo.root / TEST_IN["bootstrap"]).read_bytes()
    repo.write(TEST_IN["bootstrap"], keep + b"\n")
    repo.commit(folder)
    repo.refused("bootstrap values or table of another completeness", *show)
    repo.write(TEST_IN["bootstrap"], keep)
    repo.commit(folder)
    # an expected number of fewer files
    p = repo.root / folder / "expected.json"
    keep = p.read_bytes()
    p.write_text(json.dumps({**json.loads(keep), "files": 0}))
    repo.commit(folder)
    repo.refused("not of all files", *show)
    p.write_bytes(keep)
    repo.commit(folder)
    # not taken for the rehearsal, nor without a lock
    repo.refused("made with other settings", "run_search.py", "search", "--table", t, "--files", "rehearsal", "--lock", "lock.json")
    repo.refused("in the settings of step 6 is not that", "run_search.py", "reveal", "--table", t)
    # settings of step 6 that changed after the lock
    keep = (repo.root / S6[1]).read_bytes()
    (repo.root / S6[1]).write_bytes(b"{}")
    repo.refused("differs from HEAD", *show)
    (repo.root / S6[1]).write_bytes(keep)
    assert not once.exists() and not list(t.glob("survivors*")) and not (t / "revealed.jsonl").exists()

    # killed after the first record, and after both: no file with selected stars; completed, and then closed
    read = lambda p: [json.loads(x) for x in p.read_text().splitlines()]
    for n in (1, 2):
        dead = repo.alone(*show, stop=n)
        assert dead.returncode == 9 and not dead.stdout and not list(t.glob("survivors*"))
        assert len(read(once)) == 1 and (t / "revealed.jsonl").exists() == (n == 2)
        keep = once.read_bytes()
        d = json.loads(keep)
        once.write_text(json.dumps({**d, "sha256": {**d["sha256"], "lock_sha256": "other"}}) + "\n")
        repo.refused("opened before with another lock", *show)
        once.unlink()
        if n == 2:
            repo.refused("opened before", *show)
        once.write_bytes(keep)
        assert "completion of an opening" in repo.ok(*show)
        first, second, last = read(once)
        assert last["finished"] is True and last["sha256"] == first["sha256"]
        assert "completion" not in first and second["completion"] is True and first["sha256"] == second["sha256"]
        assert read(t / "revealed.jsonl")[-1] == {**second, "time": read(t / "revealed.jsonl")[-1]["time"]}
        assert set(pd.read_parquet(t / "survivors.parquet").source_id) == set(found.source_id[found.selected])
        repo.refused("opened before", *show)
        (t / "survivors.parquet").unlink()
        repo.refused("opened before, and written", *show)
        (t / "survivors.parquet").write_bytes(b"")
        # a stop between the list and the line "finished": the next start adds the line, another folder does not help then
        once.write_text("".join(x + "\n" for x in once.read_text().splitlines()[:-1]))
        assert not any(x.get("finished") for x in read(once))
        repo.refused("opened before", *show)
        assert read(once)[-1]["finished"] is True and read(once)[-1]["sha256"] == first["sha256"]
        (t / "survivors.parquet").unlink()
        repo.refused("opened before, and written", *show)
        (t / "survivors.parquet").write_bytes(b"")
        for p in (once, t / "revealed.jsonl", t / "survivors.parquet"):
            p.unlink()

    # opened once, without a stop
    out = repo.ok(*show, alone=True)
    s = pd.read_parquet(t / "survivors.parquet")
    assert set(s.source_id) == set(found.source_id[found.selected]) and all(str(i) in out for i in s.source_id)
    cases = json.loads((repo.root / LR.CONFIG).read_text())["comparable"]["av_per_kpc"]
    assert list(s.columns[:3]) == ["source_id", "file", "ruwe_given"] and set(cases) <= set(s.columns)
    (row, last), (beside,) = read(once), read(t / "revealed.jsonl")
    assert last == {**row, "time": last["time"], "finished": True}
    # the same line beside the table, with the keys that the losses by own runs are bound to
    assert {**beside, "time": row["time"]} == row and "completion" not in row
    assert {k: row["sha256"][k] for k in ("search", "population")} == {k: sha((t / f"{k}.parquet").read_bytes()) for k in ("search", "population")}
    assert row["sha256"]["lock_sha256"] == key and "source_id" not in json.dumps(row)
    repo.ok(*losses)
    assert "lost_own_run" in (t / "losses.csv").read_text()
    repo.refused("needs --lock", *losses[:-2])
    repo.refused("opened before", *show)
    assert PURITY not in limit(repo, t)["inputs_sha256"]
    # as if it had not been opened, for a new lock at the same place: now two stars are selected in the open files
    once.unlink()
    (repo.root / TEST_IN["selected"]).unlink()
    some = made_up("open", (1, 2))[OPEN_IN["selected"]]
    repo.write(OPEN_IN["selected"], some)
    repo.commit()
    repo.lock(LOCK)
    repo.refused("inspection_open.json is not an input", *repo.series(*test))
    repo.write(PURITY, b"{}")
    repo.commit()
    repo.lock(LOCK)
    steps = repo.steps("x", "test", LOCK, t, folder)
    for k in ("stars", "table"):
        repo.refused("extension_series.py with this lock", *steps[k])
    repo.ok(*repo.series(*test), alone=True)                        # not skipped: made again
    new = sha((repo.root / LOCK).read_bytes())
    assert new != key and stamp(repo)["record"]["lock_sha256"] == stamp(repo)["want"]["lock_sha256"] == new
    for k in ("stars", "table", "noise", "fetch", "cut", "search", "expected"):
        repo.refused("A new lock needs a new folder", *steps[k])
    repo.refused("A new lock needs a new folder", *show)
    result, new_c = repo.root / TEST_IN["completeness"], repo.base / "t2_c"
    repo.refused("A new lock needs a new folder", *completeness("test", t, new_c, result, LOCK))
    t2 = repo.base / "t2"
    shutil.copytree(t / "catalogue", t2 / "catalogue")
    times = lambda: {p.name: p.stat().st_mtime_ns for p in (t2 / "catalogue").glob("*.parquet")}
    asked = times()
    full(repo, "x", "test", LOCK, t2, folder)
    assert asked and times() == asked                               # the catalogue is not asked again
    show = ("run_search.py", "reveal", "--table", t2, *test)
    repo.commit()
    repo.refused("completeness of these files: ", *show)            # that of the first lock
    repo.refused("A new lock needs a new folder", *completeness("test", t2, t.with_name("tt_c"), result, LOCK))
    repo.ok(*completeness("test", t2, new_c, result, LOCK))
    with_numbers(repo)
    repo.ok(*show)
    assert PURITY not in limit(repo, t2)["inputs_sha256"]             # demanded by the lock, not read by the limit
    # a committed record that is gone from the disk, or was changed there
    repo.commit(R.ONCE)
    keep = once.read_bytes()
    for p in (once, t2 / "revealed.jsonl", t2 / "survivors.parquet"):
        p.unlink()
    repo.refused("opened before", *show)
    repo.commit(R.ONCE)
    repo.refused("opened before", *show)
    once.write_bytes(b"")
    repo.refused("opened before", *show)
    assert not (t2 / "survivors.parquet").exists()
    once.write_bytes(keep)                                          # its list was written: closed, also without the list
    repo.refused("opened before, and written", *show)
    assert not (t2 / "survivors.parquet").exists()


def test_missing_test_file(repo):
    f = repo.base / "results/job" / Path(TEST).name
    keep = f.read_bytes()
    f.unlink()
    try:
        repo.refused("not among the finished jobs" if (repo.base / "results/job" / Path(OPEN).name).exists() else "no file",
                     *repo.series("--files", "test", "--lock", LOCK))
    finally:
        f.write_bytes(keep)


def test_files_left_out(monkeypatch, tmp_path):
    """The lock decides on the number of files."""
    class Held:
        inputs, doc = {}, {}

        def read(self, p):
            return json.dumps(self.doc).encode()
    test = [p for p, r in L.roles().values() if r == "test"]
    L.ranges()
    monkeypatch.setattr(L, "open_lock", lambda k: k)
    monkeypatch.setattr(L, "ROOT", tmp_path)
    assert LR.files_of("test", Held()) == test and len(Y.file_list("test", Held())) == len(test)
    (tmp_path / LR.LEFT_OUT).parent.mkdir(parents=True)
    (tmp_path / LR.LEFT_OUT).write_text("{}")
    with pytest.raises(L.LockError, match="not an input"):
        LR.files_of("test", Held())
    Held.inputs = {LR.LEFT_OUT: "x"}
    Held.doc = {TEST: "damaged at the source"}
    got = Y.file_list("test", Held())
    Held.sha256 = "h"
    assert LR.named(Held()) == {"lock_sha256": "h", "files_left_out": Held.doc}
    assert len(got) == len(test) - 1 and Path(TEST).stem not in got
    assert len(Y.file_list("rehearsal", Held())) == 348
    for Held.doc in ([TEST], {TEST: " "}, {OPEN: "a"}, {"x": "a"}, {}, {TEST: "a", Path(TEST).name: "a"}):
        with pytest.raises((L.LockError, L.UnknownFile)):
            LR.files_of("test", Held())


class Inputs:
    """A lock with these documents as inputs."""
    def __init__(self, docs, path=LOCK):
        self.docs, self.path = docs, path

    def read(self, p):
        if p not in self.docs:
            raise L.LockError(f"{Path(p).name} is not an input of the lock")
        return self.docs[p]

    def check(self, *paths):
        for p in paths:
            self.read(p)


@pytest.mark.parametrize("k", [(0, 0), (0, 1), (2, 3)])
def test_what_the_final_limit_reads(k):
    """Every file that the final limit reads of the open files must be in the lock, whether or not a star was selected."""
    docs = {**made_up("open", k), LR.LIMIT: json.dumps(T9.CFG).encode(), **({PURITY: b""} if k[1] else {})}
    step6 = {"completeness_results": OPEN_IN["completeness"]}
    LR.last_step(Inputs(docs), step6)
    for p in docs:
        with pytest.raises(L.LockError, match=f"{Path(p).name} is not an input"):
            LR.last_step(Inputs({q: d for q, d in docs.items() if q != p}), step6)
    with pytest.raises(L.LockError, match="completeness_results"):
        LR.last_step(Inputs(docs), {"completeness_results": S6[0]})
    with pytest.raises(L.LockError, match="as lock"):
        LR.last_step(Inputs(docs, "lock.json"), step6)
    for bad in ({}, {"selected": {"missing RUWE allowed": None}}, {"selected": {"missing RUWE allowed": -1}}, []):
        with pytest.raises(L.LockError, match="would refuse"):
            LR.last_step(Inputs({**docs, OPEN_IN["selected"]: json.dumps(bad).encode()}), step6)


def test_record_in_the_history(monkeypatch, tmp_path):
    """An opening is seen in every commit of every local or remote-tracking ref; without a full history it is refused."""
    root, far = tmp_path / "a", tmp_path / "far"
    root.mkdir()
    monkeypatch.setattr(L, "ROOT", root)
    with pytest.raises(L.LockError, match="git"):
        R.history()
    git(root, "init", "-q", "-b", "main")
    write = lambda text: ((root / R.ONCE).parent.mkdir(parents=True, exist_ok=True), (root / R.ONCE).write_bytes(text.encode()))
    (root / "a").write_text("a")
    git(root, "add", "a")
    git(root, "commit", "-qm", "x")
    (root / "a").write_text("b")
    git(root, "commit", "-qam", "x")
    assert R.history() == []
    shas, line = {"lock_sha256": "h"}, json.dumps({"sha256": {"lock_sha256": "h"}})
    records = [root / R.ONCE, tmp_path / "revealed.jsonl"]
    assert R.interrupted(tmp_path, records, shas, []) is False
    # on another branch, then only on a remote-tracking one, then only behind a tag
    git(root, "checkout", "-qb", "side")
    write(line + "\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "x")
    git(root, "rm", "-q", R.ONCE)
    git(root, "commit", "-qm", "x")
    git(root, "checkout", "-q", "main")
    assert not (root / R.ONCE).exists() and R.history() == [[line]]
    git(tmp_path, "clone", "-q", "--bare", str(root), str(far))
    git(root, "tag", "old", "side")
    git(root, "branch", "-qD", "side")
    assert R.history() == [[line]]
    git(root, "tag", "-d", "old")
    assert R.history() == []
    git(root, "remote", "add", "far", str(far))
    git(root, "fetch", "-q", "far", "side:refs/remotes/far/side", "--no-tags")
    past = R.history()
    assert past == [[line]]
    with pytest.raises(L.LockError, match="opened before"):
        R.interrupted(tmp_path, records, shas, past)
    for text, good in ((f"{line}\n", True), ("", False), (f"{json.dumps({'sha256': {'lock_sha256': 'new'}})}\n", False)):
        write(text)
        if good:
            assert R.interrupted(tmp_path, records, shas, past) is True
        else:
            with pytest.raises(L.LockError, match="opened before"):
                R.interrupted(tmp_path, records, shas, past)
    done = json.dumps({**json.loads(line), "finished": True})
    for text, versions, why in ((f"{line}\n{done}\n", past, "and written"), (f"{line}\n", [[line, done]], "and written"),
                                (f"{line}\n{done[:20]}", past, "damaged"), (line[:9], [], "damaged")):
        write(text)
        with pytest.raises(L.LockError, match=why):
            R.interrupted(tmp_path, records, shas, versions)
    write(line + "\n")
    (tmp_path / "survivors.parquet").write_bytes(b"")
    with pytest.raises(L.LockError, match="opened before"):
        R.interrupted(tmp_path, records, shas, past)
    git(tmp_path, "clone", "-q", "--depth", "1", root.as_uri(), "short")
    monkeypatch.setattr(L, "ROOT", tmp_path / "short")
    with pytest.raises(L.LockError, match="not complete"):
        R.history()


# ------------------------------------------------------------------ without a repository
def test_kinds_and_mixtures(tmp_path):
    with pytest.raises(L.LockedFile):
        Y.file_list("test")
    assert Y.extension([TEST]) and Y.extension([OPEN]) and not Y.extension([S1])
    for mixed in ([TEST, OPEN], [TEST, S1], [OPEN, S1]):
        with pytest.raises(Y.B.ChainError, match="one kind"):
            Y.extension(mixed)
    with pytest.raises(Y.B.ChainError, match="open files or the test files"):
        E.run(tmp_path, tmp_path, tmp_path / "o", tmp_path, files="rehearsal")


def test_single_stars_need_the_lock(monkeypatch, tmp_path):
    """Labels and light curves of single stars: refused without a lock, recorded with one before anything is sent."""
    lo, _, _, test = L.ranges()
    closed, seen = int(lo[test][0]), []

    def check(ids, lock=None):
        seen.append("record")
        if lock != "lock":
            raise L.LockedFile("closed")
    ok = archive.Response("", 200, f"source_id,a\n{closed},1\n".encode())
    monkeypatch.setattr(archive, "tap_sync_raw", lambda *a, **k: seen.append("sent") or ok)
    monkeypatch.setattr(archive, "request", lambda *a, **k: seen.append("sent") or ok)
    for call in (lambda **k: LU.query("a", "vari_summary", [closed], tmp_path / "m", True, **k),
                 lambda **k: LA.tap_sync("q", [closed], k.get("lock")), lambda **k: LA.datalink_epoch([closed], k.get("lock"))):
        with pytest.raises(L.LockedFile):
            call()
    assert not seen
    monkeypatch.setattr(L, "require_open_ids", check)
    assert LU.query("a", "vari_summary", [closed], tmp_path / "m", True, lock="lock").a.tolist() == [1]
    assert seen[-2:] == ["record", "sent"]
    assert LA.datalink_epoch([closed], "lock") is ok and seen[-2:] == ["record", "sent"]
    with pytest.raises(ValueError, match="asked for"):
        LA.tap_sync("q", [closed + 1], "lock")
    # a lock opens no held-out cell
    held_out = next(i for i in range(closed, closed + (400 << 43), 1 << 43) if holdout.is_held_out(i))
    n = len(seen)
    for ask in (lambda ids: LA.tap_sync("q", ids, "lock"), lambda ids: LA.datalink_epoch(ids, "lock")):
        for ids in ([held_out], [closed, held_out]):
            with pytest.raises(L.LockedFile, match="held-out"):
                ask(ids)
    assert len(seen) == n
    monkeypatch.undo()
    pd.DataFrame({"source_id": [closed]}).to_parquet(tmp_path / "s.parquet")
    with pytest.raises(L.LockedFile):
        f1fetch.run_fetch(str(tmp_path / "s.parquet"), str(tmp_path / "o"), fetch_fn=lambda *a: pytest.fail("sent"))


def test_close_only_its_own_opening(tmp_path):
    """The missing line is added for the same lock and search only, and never to a record that is cut off."""
    record, row = tmp_path / "once.jsonl", {"time": "t", "commit": "c", "sha256": {"lock": "1"}}
    good = json.dumps(row) + "\n"

    def after(text, shas, there=True):
        record.write_bytes(text.encode())
        (tmp_path / "survivors.parquet").touch() if there else (tmp_path / "survivors.parquet").unlink(missing_ok=True)
        R.close(tmp_path, record, shas)
        return record.read_text(encoding="utf-8")
    for text, shas, there in ((good, {"lock": "2"}, True), (good, {"lock": "1"}, False), (good[:-1], {"lock": "1"}, True),
                              (good[:20], {"lock": "1"}, True), ("", {"lock": "1"}, True),
                              (good + json.dumps({**row, "sha256": {"lock": "2"}}) + "\n", {"lock": "1"}, True)):
        assert after(text, shas, there) == text
    done = after(good, {"lock": "1"})
    assert done.startswith(good) and json.loads(done.splitlines()[1])["finished"] is True
    assert after(done, {"lock": "1"}) == done
    record.write_text(good[:-1], encoding="utf-8")
    (tmp_path / "survivors.parquet").unlink()
    with pytest.raises(L.LockError, match="damaged"):
        R.interrupted(tmp_path, [record], {"lock": "1"}, [])
    record.write_text("", encoding="utf-8")
    assert R.interrupted(tmp_path, [record], {"lock": "1"}, []) is True
