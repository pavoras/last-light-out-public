"""Kernel of the long runs (stages ``series`` and ``chain``). Template: ``build.py`` fills in CONFIG.

Finds the attached run.bin, checks its sha256, unpacks it, clones the repository at the commit of the run from
the git bundle in it, provides the pinned package versions, then starts ``kaggle/run/<stage>.py`` of that commit.
The versions of the image are used only if they are the pinned ones; otherwise a separate environment is made.
LLO_ROOT replaces the root folder ``/`` for a test elsewhere.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

CONFIG = {}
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
    r = subprocess.run([py, os.path.join(repo, "kaggle", "run", CONFIG["stage"] + ".py"),
                        os.path.join(SCRATCH, "config.json")], cwd=SCRATCH, env=env)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
