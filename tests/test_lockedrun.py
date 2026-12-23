"""Test files and rehearsal behind the lock (src/lastlightout/lockedrun.py, lockedarchive.py and the programs of
step 5): one synthetic repository with three synthetic files, all programs run as they are run in earnest."""
import hashlib
import json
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
from lastlightout import archive, f1fetch, lockedarchive as LA, lockedrun as LR, testlock as L  # noqa: E402
from test_s6 import SMALL  # noqa: E402
from test_testlock import OPEN, S1, TEST, git, sha  # noqa: E402

PREREG = "prereg/PR-9_final_limit.md"
BOOT = "experiments/S6/results_bootstrap.csv"
S6 = ("experiments/S6/completeness.json", "experiments/S6/results.json")
# keys of the completeness that reveal compares
CHECKED = ("format", "role", "population_sha256", "search_sha256", "completeness_settings", "search_settings", *Y.X.R15.settings())

# an archive that answers from the synthetic catalogue; it stands in scripts/, so that a lock works below it
FAKE = r'''
import re, runpy, sys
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


if __name__ == "__main__":
    archive.tap_sync = tap_sync
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
'''


class Repo:
    """The synthetic repository with its chains, and the commands."""

    def __init__(self, base):
        self.base, self.root = base, base / "repo"

    def write(self, rel, doc):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((doc if isinstance(doc, str) else json.dumps(doc)).encode())

    def commit(self, *paths):
        git(self.root, "add", *(paths or ["."]))
        git(self.root, "commit", "-qm", "x")

    def lock(self, name, leave_out=(), add=()):
        """Write and commit a lock of the present code."""
        commit = git(self.root, "rev-parse", "HEAD")
        code = subprocess.run([sys.executable, "-B", "-c", (
            f"import sys, json; sys.path.insert(0, {str(self.root / 'src')!r})\nfrom lastlightout import testlock as L\n"
            f"print(json.dumps(L.code_sha256({commit!r})))")], capture_output=True, text=True, check=True).stdout
        inside = [p.relative_to(self.root).as_posix() for p in (self.root / "experiments").rglob("*.json")]
        inside = [p for p in [*inside, PREREG, BOOT, *add] if p not in leave_out]
        self.write(name, {"format": L.LOCK_FORMAT, "commit": commit, "code_sha256": json.loads(code), "inputs": {
            p: sha((self.root / p).read_bytes().replace(b"\r\n", b"\n")) for p in inside}})
        self.commit(name)

    def run(self, script, *args):
        a = [str(self.root / "scripts" / script), *map(str, args)]
        return subprocess.run([sys.executable, "-B", str(self.root / "scripts/fake_archive.py"), str(self.base / "sky.csv"), *a],
                              capture_output=True, text=True, cwd=self.root)

    def ok(self, *a):
        r = self.run(*a)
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
    r.write(BOOT, "a\n1\n")
    for p in (*S6, *LR.FIXED, *LR.IF_THERE):
        r.write(p, {"p": p})
    r.write(S6[0], {**SMALL, "n_hosts": 2, "hosts_per_part": 1, "min_hosts": 1})
    r.write(PREREG, "text\n")
    s = lambda p: sha((r.root / p).read_bytes())
    r.write(LR.STEP6, {"format": R.SETTINGS_FORMAT, "search_sha256": "that of the open files", "s5_config_sha256": s(LR.CONFIG),
                       "deciding_case": cfg["comparable"]["deciding"], "expected_sha256": s("experiments/S5/expected.json"),
                       **{k: p for k, p in zip(LR.COMPLETENESS, S6)}, **{f"{k}_sha256": s(p) for k, p in zip(LR.COMPLETENESS, S6)}})
    r.commit()
    r.lock("lock.json")
    return r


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
    for i, p in enumerate((LR.CONFIG, LR.STEP6, *S6, PREREG, BOOT, *LR.FIXED, *LR.IF_THERE, "experiments/T013/config.json", "experiments/S2P2/confirmation.json")):
        repo.lock(f"part{i}.json", leave_out=[p])
        cmd = (repo.series("--files", "test", "--lock", f"part{i}.json"),
               repo.steps("x", "test", f"part{i}.json", t, "experiments/S9")["search"],
               ("run_search.py", "reveal", "--table", t, "--files", "test", "--lock", f"part{i}.json"))[i % 3]
        repo.refused("pre-registration is not" if p == PREREG else "not an input of the lock", *cmd)
    other = repo.base / "other.json"
    shutil.copy(repo.root / LR.CONFIG, other)
    cmd = list(repo.steps("x", "test", "lock.json", t, "experiments/S9")["search"])
    repo.refused("takes experiments/S5/config.json only", *cmd, "--config", other)
    assert not t.exists() and not (repo.base / "x").exists() and not log(repo)


def full(repo, chain, files, lock, table, folder):
    for k, cmd in repo.steps(chain, files, lock, table, folder).items():
        text = repo.ok(*cmd)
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


def completeness_first(repo, files, table, show):
    """Refused without the completeness, before it is committed, and with a wrong value of any key; then committed."""
    out, result = table.with_name(f"{table.name}_c"), repo.root / R.COMPLETE[files]
    run = completeness(files, table, out, result)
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
    assert good["lock_sha256"] == sha((repo.root / "lock.json").read_bytes()) and good["files_left_out"] == {}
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


def test_rehearsal_and_test_files(repo):
    """The whole way with the same commands, on validation cells of S1 and on the test file."""
    # rehearsal
    t, folder = repo.base / "tr", "experiments/S8"
    pop, found = full(repo, "s1", "rehearsal", "lock.json", t, folder)
    assert len(pop) and set(pop.file) == {Path(S1).stem} and not log(repo)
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
    # the test file
    t, folder = repo.base / "tt", "experiments/S9"
    repo.refused("no open file", *repo.series("--only", Path(S1).stem))
    test = ("--files", "test", "--lock", "lock.json")
    (repo.base / "results/job" / Path(OPEN).name).unlink()          # not needed for the test files
    repo.ok(*repo.series(*test))
    st = json.loads(next((repo.base / "x/j2").glob(f"{Path(TEST).stem}*.json")).read_text(encoding="utf-8"))
    assert st["record"]["lock_sha256"] == sha((repo.root / "lock.json").read_bytes())
    pop, found = full(repo, "x", "test", "lock.json", t, folder)
    assert set(pop.file) == {Path(TEST).stem} and found.selected.any()
    rows = log(repo)
    assert rows and {x[1] for x in rows} == {TEST} and {x[2] for x in rows} == {st["record"]["lock_sha256"]}
    # one row for every program that opened it
    assert {Path(x[3]).name for x in rows} >= {"extension_series.py"} and len(rows) == len({tuple(x) for x in rows})
    show = ("run_search.py", "reveal", "--table", t, *test)
    repo.refused("not committed", *show)
    repo.commit(folder)
    losses = completeness_first(repo, "test", t, show)
    # an expected number of fewer files
    p = repo.root / folder / "expected.json"
    keep = p.read_bytes()
    p.write_text(json.dumps({**json.loads(keep), "files": 0}))
    repo.commit(folder)
    repo.refused("not of all files", *show)
    p.write_bytes(keep)
    repo.commit(folder)
    # tables of the one are not taken for the other, nor without a lock
    repo.refused("", "run_search.py", "reveal", "--table", repo.base / "tr", *test)
    repo.refused("", "run_search.py", "reveal", "--table", t, "--files", "rehearsal", "--lock", "lock.json")
    repo.refused("", "run_search.py", "reveal", "--table", t)
    # another lock: every step refuses series and tables of the first
    repo.lock("second.json", leave_out=["experiments/S2/config.json"])
    steps = repo.steps("x", "test", "second.json", t, "experiments/none")
    for k in ("stars", "table", "noise", "fetch", "cut", "search", "expected"):
        repo.refused("lock", *steps[k])
    repo.refused("lock", "run_search.py", "reveal", "--table", t, "--files", "test", "--lock", "second.json")
    repo.refused("another lock", *completeness("test", t, t.with_name("other_c"), t.with_name("c.json"), "second.json"))
    assert not (repo.root / R.ONCE).exists() and not (t / "survivors.parquet").exists()
    # settings of step 6 that changed after the lock
    keep = (repo.root / S6[1]).read_bytes()
    (repo.root / S6[1]).write_bytes(b"{}")
    repo.refused("differs from HEAD", *show)
    (repo.root / S6[1]).write_bytes(keep)
    # opened once
    out = repo.ok(*show)
    s = pd.read_parquet(t / "survivors.parquet")
    assert set(s.source_id) == set(found.source_id[found.selected]) and all(str(i) in out for i in s.source_id)
    cases = json.loads((repo.root / LR.CONFIG).read_text())["comparable"]["av_per_kpc"]
    assert list(s.columns[:3]) == ["source_id", "file", "ruwe_given"] and set(cases) <= set(s.columns)
    row, = [json.loads(x) for x in (repo.root / R.ONCE).read_text().splitlines()]
    # the same line beside the table, with the keys that the losses by own runs are bound to
    assert (t / "revealed.jsonl").read_bytes() == (repo.root / R.ONCE).read_bytes()
    assert {k: row["sha256"][k] for k in ("search", "population")} == {k: sha((t / f"{k}.parquet").read_bytes()) for k in ("search", "population")}
    assert row["sha256"]["lock_sha256"] == st["record"]["lock_sha256"] and "source_id" not in json.dumps(row)
    repo.ok(*losses)
    assert "lost_own_run" in (t / "losses.csv").read_text()
    repo.refused("needs --lock", *losses[:-2])
    (t / "survivors.parquet").unlink()
    repo.refused("opened before", *show)
    assert not (t / "survivors.parquet").exists()


def test_missing_test_file(repo):
    f = repo.base / "results/job" / Path(TEST).name
    keep = f.read_bytes()
    f.unlink()
    try:
        repo.refused("not among the finished jobs" if (repo.base / "results/job" / Path(OPEN).name).exists() else "no file",
                     *repo.series("--files", "test", "--lock", "lock.json"))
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
    monkeypatch.undo()
    pd.DataFrame({"source_id": [closed]}).to_parquet(tmp_path / "s.parquet")
    with pytest.raises(L.LockedFile):
        f1fetch.run_fetch(str(tmp_path / "s.parquet"), str(tmp_path / "o"), fetch_fn=lambda *a: pytest.fail("sent"))
