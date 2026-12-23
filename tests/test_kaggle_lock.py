"""Stages of the Kaggle runs with a lock (kaggle/run): what is refused, and rehearsal and test files through both stages
in the synthetic repository of test_lockedrun.py, each session as a kernel in a clone of its own. The archive is
replaced in that repository; nothing is sent or downloaded."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kaggle" / "run"), str(ROOT / "tests")]

import build  # noqa: E402
import chain as H  # noqa: E402
import common as C  # noqa: E402
import kernel as K  # noqa: E402
import pull  # noqa: E402
import series as S  # noqa: E402
from lastlightout import lockedrun as LR, testlock as L  # noqa: E402
from test_lockedrun import LOCK, OPEN, S1, TEST, repo, sha  # noqa: E402,F401

REHEARSAL = "experiments/S8/lock.json"
COMMANDS = {k: [C.read_json(ROOT / f"kaggle/run/commands/{k}_{i}.json") for i in (1, 2)] for k in ("rehearsal", "test")}
FETCH = '''"""Reduction jobs replaced by copies of synthetic files."""
import hashlib, json, shutil
from pathlib import Path
JOB = Path({job!r})


def fetch_reduce(out, *, files, **k):
    recs = []
    for f in files:
        name = f["relpath"].split("/")[-1]
        shutil.copy(JOB / name, Path(out) / name)
        data = (JOB / name).read_bytes()
        recs.append(dict(relpath=f["relpath"], bytes=f["bytes"], output=name, output_bytes=len(data), last_modified="x", rows=1,
                         output_sha256=hashlib.sha256(data).hexdigest(), held_out_rows_dropped=0, download_s=0, reduce_s=0))
    (Path(out) / "fetch_reduce.json").write_text(json.dumps({{"files": recs}}))
'''


# ------------------------------------------------------------------ refusals
def test_lists_of_commands_are_accepted_with_their_lock_only():
    for kind, role, lock in (("rehearsal", "s1", REHEARSAL), ("test", "test", LOCK)):
        for c in COMMANDS[kind]:
            H.check_commands(c, role, lock)
            for r, k in (("open", None), (role, "experiments/S8/other.json"), ({"s1": "test", "test": "s1"}[role], lock)):
                with pytest.raises(ValueError):
                    H.check_commands(c, r, k)


@pytest.mark.parametrize("command", [
    ["scripts/run_search.py", "reveal", "--table", "{table}"], ["scripts/run_search.py", "--table", "{table}", "reveal"],
    ["scripts/run_search.py", "check-s1", "--table", "{table}"], ["scripts/s6_completeness.py", "losses", "--table", "{table}"],
    ["scripts/s9_limit.py", "selected", "--group", "test"], ["scripts/s9_limit.py", "limit", "--group", "test"],
    ["scripts/s7_inspect.py", "draw"], ["scripts/s7_labels.py", "stars"], ["scripts/extension_series.py", "--m1", "x"], ["-c", "1"]])
def test_steps_that_open_or_need_the_selected_stars_are_refused(command):
    for role, lock, more in (("open", None, []), ("test", LOCK, ["--files", "test", "--role", "test", "--lock", LOCK])):
        with pytest.raises(ValueError, match="is not run here"):
            H.check_commands([command + more], role, lock)


def test_every_command_names_the_lock_and_the_files():
    base = ["scripts/run_search.py", "search", "--table", "{table}"]
    H.check_commands([base + ["--files", "test", "--lock", LOCK]], "test", LOCK)
    for more in ([], ["--files", "test"], ["--files", "open", "--lock", LOCK], ["--files", "test", "--lock", LOCK, "--lock", "x"],
                 ["--files", "test", "--lock", LOCK, "--fil=open"], ["--files", "test", "--lock", LOCK, "--lo", "x"]):
        with pytest.raises(ValueError):
            H.check_commands([base + more], "test", LOCK)
    H.check_commands([base + ["--files", "open"]])
    for more in (["--files", "test"], ["--files=rehearsal"], ["--files", "open", "--lock", LOCK]):
        with pytest.raises(ValueError):
            H.check_commands([base + more])


def test_test_files_need_a_lock_when_built_and_in_the_session(tmp_path):
    paths = sorted(p for p, r in L.roles().values() if r == "test")
    m = tmp_path / "m.csv"

    def write(names):
        m.write_text("relpath,bytes,md5,md5_listing_sha256\n" + "".join(f"{p},1,0,0\n" for p in names))
    write(paths)
    with pytest.raises(ValueError, match="without a lock"):
        S.read_manifest(m, "test")
    for role, lock in (("open", LOCK), ("s1", REHEARSAL), ("s1", None)):
        with pytest.raises(ValueError, match="is not accepted"):
            S.read_manifest(m, role, lock)
    write(paths[:-1])
    with pytest.raises(ValueError, match="of 1116 test files") as exc:
        S.read_manifest(m, "test", LOCK)
    assert "Epoch" not in str(exc.value)
    for role, lock in (("test", None), ("s1", None), ("open", REHEARSAL)):
        with pytest.raises(SystemExit, match="need --lock"):
            build.lock_settings("HEAD", lock, role)
    with pytest.raises(SystemExit, match="lock of the final limit only"):
        build.lock_settings("HEAD", REHEARSAL, "test")


def test_openings_are_saved_after_a_failure_and_checked(tmp_path, monkeypatch, capsys):
    r, out, log = tmp_path / "r", tmp_path / "out", tmp_path / "r" / K.OPENINGS
    log.parent.mkdir(parents=True)
    out.mkdir()
    old = L.LOG_HEADER + "t,a,l,s\n"
    log.write_bytes(old.encode())
    for a in (["init", "-q"], ["add", "."], ["-c", "user.name=x", "-c", "user.email=x", "-c", "core.autocrlf=false", "commit", "-qm", "x"]):
        subprocess.run(["git", *a], cwd=r, check=True)
    monkeypatch.setattr(K, "OUTPUT", str(out))
    monkeypatch.setattr(K, "CONFIG", {"stage": "chain", "commit": "c", "lock_sha256": "l"})
    log.write_bytes((old + "t,SECRET,l,s\n").encode())
    K.save_openings(str(r), -1)
    assert (out / "openings_new.csv").read_text() == L.LOG_HEADER + "t,SECRET,l,s\n"
    assert pull.check(out) == 4                                     # no report: the stage failed
    assert "1 new lines" in capsys.readouterr().out
    C.write_json(out / C.REPORT, {"format": "llo-kaggle-chain/1", "lock": "x", "tars": {}, "complete": True})
    assert pull.check(out) == 4
    K.save_openings(str(r), 0)
    assert pull.check(out) == 0 and "SECRET" not in capsys.readouterr().out
    log.write_bytes(b"other\n")
    K.save_openings(str(r), 0)
    with pytest.raises(SystemExit, match="was changed"):
        pull.check(out)
    (out / "openings_new.csv").write_text("")
    with pytest.raises(SystemExit, match="differs"):
        pull.check(out)
    (out / "session.json").unlink()
    with pytest.raises(SystemExit, match="without session.json"):
        pull.check(out)
    assert K.run_stage([sys.executable, "-c", "import time; time.sleep(60)"], 1) == -1


def test_messages_do_not_reach_the_log(tmp_path, capsys):
    def stage(cfg):
        raise ValueError("NAME")
    cfg = {"lock": LOCK, "output": tmp_path}
    assert C.guarded(stage, cfg) == 1
    assert "NAME" not in capsys.readouterr().out and "NAME" in (tmp_path / C.DETAILS).read_text()
    assert C.names(cfg, ["NAME"]) == "1 files" and C.names({}, ["NAME"]) == "NAME"
    with pytest.raises(ValueError):
        C.guarded(stage, {})


# ------------------------------------------------------------------ both stages
class Sessions:
    """Builds and starts kernels from the synthetic repository, and keeps the output of each."""

    def __init__(self, repo):
        self.repo, self.base, self.n = repo, repo.base / "kernels", 0

    def program(self, *a, **kw):
        return subprocess.run([sys.executable, "-B", str(self.repo.root / "kaggle/run" / a[0]), *map(str, a[1:])], capture_output=True,
                              text=True, cwd=self.repo.root, **kw)

    def run(self, stage, *args, after=(), code=0):
        self.n += 1
        dist, root = self.base / f"dist{self.n}", self.base / f"root{self.n}"
        r = self.program("build.py", stage, "--name", f"n{self.n}", "--dist", dist, *args, *(["--after", *(a.name for a in after)] if after else []))
        assert r.returncode == 0, r.stdout + r.stderr
        shutil.copytree(dist / "data", root / "kaggle/input/data")
        for a in after:
            shutil.copytree(a, root / "kaggle/input" / a.name)
        (kernel,) = dist.glob("kernel*/kernel.py")
        r = subprocess.run([sys.executable, str(kernel)], capture_output=True, text=True, env={**os.environ, "LLO_ROOT": str(root)})
        log, out = r.stdout + r.stderr, root / "kaggle/working"
        assert r.returncode == 0, log[-4000:]
        shown = (out / C.DETAILS).read_text() if (out / C.DETAILS).is_file() else ""
        assert not any(Path(p).stem in log for p in (TEST, S1)) and "selected" not in log + shown
        out = out.rename(self.base / f"out{self.n}")
        r = self.program("pull.py", "x", "--out", out, "--no-download", "--unpack", self.base / f"got{self.n}")
        assert r.returncode == code, log[-3000:] + shown[-3000:] + r.stdout + r.stderr
        return out, log


@pytest.fixture(scope="module")
def sessions(repo):  # noqa: F811
    root, base = repo.root, repo.base
    shutil.copytree(ROOT / "kaggle/run", root / "kaggle/run", ignore=shutil.ignore_patterns("__pycache__", "dist"))
    for n in ("requirements-pool.txt", "env-lock.json"):
        shutil.copy(ROOT / n, root / n)
    repo.write("src/lastlightout/pool/fetchreduce.py", FETCH.format(job=str(base / "results/job")))
    shutil.copytree(base / "s1/m1", base / "home/m1")
    for role, p in (("open", OPEN), ("test", TEST)):
        (base / f"{role}.csv").write_text(f"relpath,bytes,md5,md5_listing_sha256\n{p},1000,{'0' * 32},{'0' * 64}\n")
    repo.commit()
    s = Sessions(repo)
    r = s.program("series.py", "reference", "--results", base / "results", "--m1", base / "home/m1", "--cut-cells", base / "cuts.csv",
                  "--scratch", base / "ref", "--manifest", base / "open.csv", Path(OPEN).stem)
    assert r.returncode == 0, r.stdout + r.stderr
    repo.commit()
    repo.code = None
    repo.lock(REHEARSAL, LOCK)
    return s


def both(s, kind, role, lock, folder, first, after=()):
    """Steps 2 to 8 and the completeness in two sessions; the two steps that ask the archive run in between, at home."""
    repo, home = s.repo, s.base / f"home_{kind}"
    steps = repo.steps("home" if role == "test" else "s1", kind, lock, home, folder)
    repo.ok(*steps["catalogue"])
    args = ("--role", role, "--lock", lock, *first)
    commands = [repo.root / f"kaggle/run/commands/{kind}_{i}.json" for i in (1, 2)]
    one, _ = s.run("chain", *args, "--commands", commands[0], "--add", f"table={home}", after=after)
    table = s.base / f"got{s.n}" / "table"
    repo.ok(*repo.steps("s1", kind, lock, table, folder)["fetch"])
    (table / "neighbours_manifest.tsv").touch()                     # written by the archive's reader, which is replaced here
    more = s.base / f"more_{kind}"
    shutil.copytree(table / "neighbours", more / "neighbours")
    shutil.copy(table / "neighbours_manifest.tsv", more)
    two, log = s.run("chain", *args, "--commands", commands[1], "--add", f"table={more}", after=[*after, one])
    got, key = s.base / f"got{s.n}", sha((repo.root / lock).read_bytes())
    for n in ("population", "noise", "neighbours", "expected", f"completeness_{kind}"):
        assert C.read_json(got / "results" / folder / f"{n}.json")["lock_sha256"] == key
    assert C.read_json(two / C.REPORT)["lock_sha256"] == key
    return one, two, got / "table"


def openings(out):
    return [x.split(",") for x in (out / "openings_new.csv").read_text().splitlines()[1:]]


def test_rehearsal_in_two_sessions(sessions):
    s = sessions
    r = s.program("build.py", "chain", "--name", "x", "--role", "s1", "--lock", REHEARSAL, "--commands", "x")
    assert r.returncode and "--series" in r.stderr
    one, two, table = both(s, "rehearsal", "s1", REHEARSAL, "experiments/S8", ("--series", s.repo.base / "s1"))
    assert openings(one) == openings(two) == []
    assert set(pd.read_parquet(table / "stars.parquet").file) == {Path(S1).stem}


def test_test_files_from_the_series_to_the_completeness(sessions):
    s, repo = sessions, sessions.repo
    base, key = repo.base, sha((repo.root / LOCK).read_bytes())
    given = ("--manifest", base / "test.csv", "--m1", base / "home/m1", "--cut-cells", base / "cuts.csv")
    r = s.program("build.py", "series", "--name", "x", "--role", "test", *given)
    assert r.returncode and "need --lock" in r.stderr
    r = s.program("build.py", "series", "--name", "x", "--role", "test", "--lock", REHEARSAL, *given)
    assert r.returncode and "lock of the final limit only" in r.stderr
    before = subprocess.run(["git", "status", "--porcelain"], cwd=repo.root, capture_output=True, text=True).stdout
    args = ("--role", "test", "--lock", LOCK, *given, "--shards", 1, "--workers", 1, "--min-free-gb", 0)
    out, _ = s.run("series", *args)
    doc = C.read_json(out / C.REPORT)
    assert doc["complete"] and list(doc["files"]) == [Path(TEST).stem] and doc["lock_sha256"] == key
    rows = openings(out)
    assert rows and {x[1] for x in rows} == {TEST} and {x[2] for x in rows} == {key}
    # taken up again: nothing left to do, and nothing opened
    again, _ = s.run("series", *args, after=[out])
    assert C.read_json(again / C.REPORT)["done_earlier"] == 1 and openings(again) == []
    # the sessions leave the repository as it was
    assert subprocess.run(["git", "status", "--porcelain"], cwd=repo.root, capture_output=True, text=True).stdout == before
    one, two, table = both(s, "test", "test", LOCK, "experiments/S9", given, after=[out])
    assert {x[1] for x in openings(one) + openings(two)} == {TEST}
    assert {Path(x[3]).name for x in openings(one)} >= {"population_table.py", "noise_widths.py"}
    assert set(pd.read_parquet(table / "stars.parquet").file) == {Path(TEST).stem}
    assert (table / "search.parquet").is_file() and not list(table.glob("survivors*"))
    # another lock: series and an earlier output of the chain are refused, and the message is not in the log
    repo.write("experiments/S7/more.json", b"{}")
    repo.commit("experiments/S7/more.json")
    repo.lock(LOCK)
    bad, log = s.run("chain", "--role", "test", "--lock", LOCK, *given, "--commands", repo.root / "kaggle/run/commands/test_1.json",
                     after=[out], code=4)
    assert "ENDED BY SystemExit" in log and "of another lock" in (bad / C.DETAILS).read_text() and openings(bad) == []


def test_files_left_out_by_the_lock_are_not_fetched(monkeypatch, tmp_path):
    paths = sorted(p for p, r in L.roles().values() if r == "test")[:3]
    (tmp_path / "experiments/S9").mkdir(parents=True)
    (tmp_path / "l.json").write_text(json.dumps({"inputs": {LR.LEFT_OUT: "x"}}))
    (tmp_path / LR.LEFT_OUT).write_text(json.dumps({paths[1]: "reason"}))
    monkeypatch.setattr(C, "ROOT", tmp_path)
    items = [{"relpath": p} for p in paths]
    assert [i["relpath"] for i in C.without_left_out(items, "l.json")] == [paths[0], paths[2]]
