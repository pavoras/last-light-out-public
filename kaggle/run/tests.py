"""Stage ``tests``: the test suite of the repository at the commit of the run.

Started by kernel.py. ``tests`` in the settings names files of tests/ (default: all). Each file runs in a process of
its own, ``jobs`` at a time; its output goes to tests/NAME.txt, return codes and times to report.json. ``complete``
there says whether every file ended with return code 0 (5, no test collected, counts as a failure).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

FORMAT, PACKAGES = "llo-kaggle-tests/1", ("pytest==9.2.0", "matplotlib==3.11.2", "astropy==8.0.3", "astropy-healpix==2.0.1")


def main(cfg) -> int:
    uv = shutil.which("uv")                 # an environment made by kernel.py has no pip
    subprocess.run([uv, "pip", "install", "-q", "--python", sys.executable, *PACKAGES] if uv else
                   [sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    who = {f"GIT_{a}_{b}": v for a in ("AUTHOR", "COMMITTER") for b, v in (("NAME", "tests"), ("EMAIL", "tests@localhost"))}
    who["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(["git", "-C", str(C.ROOT), "branch", "-f", "main"], check=False)      # some tests clone it and ask for main
    out = Path(cfg["output"]) / "tests"
    out.mkdir()
    names = cfg.get("tests") or sorted(p.name for p in (C.ROOT / "tests").glob("test_*.py"))

    def one(name):
        t0 = time.time()
        with open(out / f"{name}.txt", "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "--durations=5", "-p", "no:cacheprovider", f"tests/{name}"],
                               cwd=C.ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **who})
        last = (out / f"{name}.txt").read_text(encoding="utf-8").strip().splitlines()[-1:]
        C.say(f"{name}: code {r.returncode}, {time.time() - t0:.0f} s, {' '.join(last)}")
        return {"code": r.returncode, "seconds": round(time.time() - t0, 1), "last_line": " ".join(last)}
    with ThreadPoolExecutor(cfg.get("jobs", 4)) as pool:
        done = dict(zip(names, pool.map(one, names)))
    bad = {n: d["code"] for n, d in done.items() if d["code"]}
    C.write_json(Path(cfg["output"]) / C.REPORT, {"format": FORMAT, "commit": cfg["commit"], "bin_sha256": cfg["bin_sha256"],
                 "machine": C.machine(), "tests": done, "failed": bad, "crashed": [], "tars": {}, "complete": not bad})
    C.say(f"end: {len(done)} files, failed: {', '.join(bad) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(C.read_json(sys.argv[1])))
