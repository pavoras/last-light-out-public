"""Kernel of the long runs (stages ``series``, ``chain`` and ``orders``). Template: ``build.py`` fills in CONFIG.

Finds the attached run.bin, checks its sha256, unpacks it, clones the repository at the commit of the run from
the git bundle in it, provides the pinned package versions, then starts ``kaggle/run/<stage>.py`` of that commit.
The versions of the image are used only if they are the pinned ones; otherwise a separate environment is made.
With a lock every program that opens a test file writes a line to experiments/S1X/openings.csv of the clone. Its new
lines are saved as openings_new.csv in the output whatever the stage did (failure, or the end of its time), with
session.json: return code of the stage, number of lines and sha256. The return code is then 0, so that the output of
a failed stage is kept; pull.py refuses it. openings_new.csv is also renewed every minute while the stage runs, without
session.json: a session without that file did not end in order, and what it opened is not known (docs/TEST_FILES.md).
LLO_ROOT replaces the root folder ``/`` for a test elsewhere.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time

CONFIG = {}
END_H = 11.75                # a stage still running then is ended; the session is at most 12 hours
SAVE_S = 60                  # the openings are saved so often while the stage runs
OPENINGS = "experiments/S1X/openings.csv"
ROOT = os.environ.get("LLO_ROOT", "/")
INPUT, OUTPUT, SCRATCH = (os.path.join(ROOT, *p) for p in (("kaggle", "input"), ("kaggle", "working"), ("tmp", "llo")))


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def sh(*args, **kw):
    return subprocess.run(args, check=True, text=True, **kw)


def download(*args):
    """A command that needs the network, up to four times."""
    for wait in (20, 60, 120, None):
        try:
            return sh(*args)
        except subprocess.CalledProcessError:
            if wait is None:
                raise
            say(f"failed, again in {wait} s")
            time.sleep(wait)


def find_bin():
    for folder, _, names in os.walk(INPUT, followlinks=True):
        if "run.bin" in names:
            path = os.path.join(folder, "run.bin")
            with open(path, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == CONFIG["bin_sha256"]:
                    return path
    raise SystemExit("run.bin with the expected sha256 is not attached (wrong version of the dataset?)")


def clone(run):
    repo = os.path.join(SCRATCH, "repo")
    sh("git", "clone", "-q", "-c", "core.autocrlf=false", "-b", "run", os.path.join(run, "repo.bundle"), repo)
    head = sh("git", "rev-parse", "HEAD", cwd=repo, stdout=subprocess.PIPE).stdout.strip()
    dirty = sh("git", "status", "--porcelain", cwd=repo, stdout=subprocess.PIPE).stdout.strip()
    if head != CONFIG["commit"] or dirty:
        raise SystemExit("the repository is not at the commit of the run")
    return repo


CHECK = """import sys, importlib.metadata as m
want = dict(x.strip().split('==') for x in open(sys.argv[1]) if '==' in x)
have = {k: m.version(k) for k in want}
assert have == want and '%d.%d' % sys.version_info[:2] == sys.argv[2], have
"""


def python(repo):
    """Path of a Python with the versions of requirements-pool.txt and env-lock.json."""
    wanted = os.path.join(repo, "requirements-pool.txt")
    with open(os.path.join(repo, "env-lock.json"), encoding="utf-8") as f:
        version = json.load(f)["python"]
    check = ["-c", CHECK, wanted, version.rsplit(".", 1)[0]]
    if subprocess.run([sys.executable, *check], capture_output=True).returncode == 0:
        say("versions of the image are the pinned ones")
        return sys.executable
    uv = shutil.which("uv")
    if uv is None:
        download(sys.executable, "-m", "pip", "install", "-q", "uv")
        uv = shutil.which("uv") or os.path.join(os.path.dirname(sys.executable), "uv")
    env = os.path.join(SCRATCH, "env")
    path = os.path.join(env, "Scripts", "python.exe") if os.name == "nt" else os.path.join(env, "bin", "python")
    download(uv, "venv", "-q", "--clear", "--managed-python", "--python", version, env)
    download(uv, "pip", "install", "-q", "--only-binary", ":all:", "--python", path, "-r", wanted)
    sh(path, *check)
    say(f"environment with Python {version} and the pinned packages")
    return path


def descendants(pid):
    """A process and all that it started, directly or not."""
    r = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, check=True)
    pairs, out = [tuple(map(int, x.split())) for x in r.stdout.splitlines()], [pid]
    for p in out:
        out += [c for c, parent in pairs if parent == p]
    return out


def run_stage(args, seconds, save=None, **kw):
    """Return code of the stage; -1 if it was ended after ``seconds``. ``save`` is called every SAVE_S seconds."""
    end = time.time() + max(1.0, seconds)
    p = subprocess.Popen(args, start_new_session=os.name != "nt", **kw)
    try:
        while save and end - time.time() > SAVE_S:
            try:
                return p.wait(timeout=SAVE_S)
            except subprocess.TimeoutExpired:
                try:
                    save()
                except OSError as exc:           # a full disk; the stage goes on, the last save will fail aloud
                    say(f"openings not saved: {type(exc).__name__}")
        return p.wait(timeout=max(1.0, end - time.time()))
    except subprocess.TimeoutExpired:
        for pid in [] if os.name == "nt" else descendants(p.pid):     # the stage gives its programs groups of their own
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.kill()
        p.wait()
        say("stage ended: time")
        return -1


def save_openings(repo, code=None, ended=True):
    """The new lines of the record of openings, with its header, and at the end session.json. No name is shown."""
    r = subprocess.run(["git", "show", f"HEAD:{OPENINGS}"], cwd=repo, capture_output=True)
    path = os.path.join(repo, *OPENINGS.split("/"))
    data = b""
    if os.path.isfile(path):
        with open(path, "rb") as f:
            data = f.read()
    old = r.stdout if r.returncode == 0 else data[:data.find(b"\n") + 1]
    grown = data.startswith(old)
    new = data[len(old):] if grown else data     # changed, not only longer: all of it
    out = os.path.join(OUTPUT, "openings_new.csv")
    with open(out + ".tmp", "wb") as f:
        f.write(old[:old.find(b"\n") + 1] + new if grown else data)
    os.replace(out + ".tmp", out)
    if not ended:
        return
    with open(os.path.join(OUTPUT, "openings_new.csv"), "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    doc = {"stage": CONFIG["stage"], "commit": CONFIG["commit"], "lock_sha256": CONFIG["lock_sha256"], "code": code,
           "openings": {"lines": new.count(b"\n"), "lines_before": old.count(b"\n"), "only_new_lines": grown, "sha256": sha}}
    end = os.path.join(OUTPUT, "session.json")
    with open(end + ".tmp", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(end + ".tmp", end)
    say(f"return code {code}; {doc['openings']['lines']} new lines in the record of openings saved")


def main():
    started = time.time()
    if not CONFIG:
        raise SystemExit("template without settings: run build.py")
    run = os.path.join(SCRATCH, "run")
    os.makedirs(run)                         # a second start in the same place is refused
    os.makedirs(OUTPUT, exist_ok=True)
    with tarfile.open(find_bin()) as t:
        t.extractall(run, filter="data")
    repo = clone(run)
    py = python(repo)
    with open(os.path.join(SCRATCH, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**CONFIG, "started": started, "input": INPUT, "output": OUTPUT, "scratch": SCRATCH, "run": run}, f)
    say(f"stage {CONFIG['stage']} at commit {CONFIG['commit'][:12]}")
    # compiled code is made anew in every session: s2_batch keeps it below the folder for temporary files, the
    # other programs in NUMBA_CACHE_DIR; both are new and empty
    new = {k: os.path.join(SCRATCH, k) for k in ("numba", "temp")}
    for folder in new.values():
        os.mkdir(folder)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1", "NUMBA_CACHE_DIR": new["numba"],
           **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), new["temp"])}
    env.pop("PYTHONPATH", None)
    code = None
    try:
        code = run_stage([py, os.path.join(repo, "kaggle", "run", CONFIG["stage"] + ".py"),
                          os.path.join(SCRATCH, "config.json")], started + END_H * 3600 - time.time(), cwd=SCRATCH, env=env,
                         save=(lambda: save_openings(repo, ended=False)) if CONFIG.get("lock") else None)
    finally:
        if CONFIG.get("lock"):
            save_openings(repo, code)
    sys.exit(0 if CONFIG.get("lock") else code)


if __name__ == "__main__":
    main()
