"""Move the finished test files of the 10 % sample out of the job folders of the pool, into a
folder of their own, so that open and test files no longer lie side by side.

    py scripts/s1x_move_tests.py RESULTS TARGET --queue QUEUE.sqlite          # dry run
    py scripts/s1x_move_tests.py RESULTS TARGET --queue QUEUE.sqlite --move

To be run once, after the download has ended: it refuses while the queue holds a job that is
neither done nor failed. Files are chosen by name only (``testlock.role``). Every file is hashed
and compared with the ``result.json`` of its job before the first one is moved; if one is missing
or differs, nothing is moved. TARGET must be on the same volume (a rename, no copy; access rights
stay). TARGET/<job>/ gets the files and a ``result.json`` that lists them, so that it can be read
like a results folder; the original ``result.json`` stays as it is. An interrupted move is
continued by the same command. Prints counts, never a name with content.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lastlightout import testlock  # noqa: E402

FINISHED = {"done", "failed"}


class MoveError(RuntimeError):
    """The folders are not in the state the move needs."""


def job_states(queue) -> Counter:
    path = Path(queue)
    if not path.is_file():
        raise MoveError("queue database missing")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return Counter(dict(db.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall()))
    finally:
        db.close()


def file_sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan(results, target) -> tuple[list[dict], dict]:
    """Test files listed in the result.json of the jobs: where each is, and counts."""
    results, target = Path(results), Path(target)
    if target.resolve().is_relative_to(results.resolve()) or results.resolve().is_relative_to(target.resolve()):
        raise MoveError("the target must lie outside the results folder")
    out, seen, count = [], set(), Counter()
    for job in sorted(p for p in results.iterdir() if p.is_dir()):
        record = job / "result.json"
        names = {p.name for p in job.glob("*.parquet")}
        if not record.is_file():
            if any(testlock.role(n) == "test" for n in names):
                raise MoveError(f"{job.name}: test files without a result.json")
            continue
        files = {n: i for n, i in json.loads(record.read_text(encoding="utf-8"))["files"].items() if n.endswith(".parquet")}
        tests = {n for n in names | set(files) if testlock.role(n) == "test"}
        count["other files, stay"] += len(names - tests)
        for name in sorted(tests):
            here, there = job / name, target / job.name / name
            if name not in files:
                raise MoveError(f"{job.name}: a test file is not in result.json")
            if name in seen:
                raise MoveError("a test file lies in two jobs")
            seen.add(name)
            if here.exists() == there.exists():
                raise MoveError(f"{job.name}: a test file is {'in both folders' if here.exists() else 'missing'}")
            count["moved before" if there.exists() else "to move"] += 1
            out.append({"job": job.name, "name": name, "sha256": files[name]["sha256"], "size": files[name]["size"],
                        "from": here, "to": there, "at": there if there.exists() else here})
    count["of the sample, not finished"] = sum(r == "test" for _, r in testlock.roles().values()) - len(out)
    return out, dict(count)


def run(results, target, queue, move=False, log=print) -> dict:
    states = job_states(queue)
    if set(states) - FINISHED:
        raise MoveError(f"jobs not finished: {sum(n for s, n in states.items() if s not in FINISHED)}")
    files, count = plan(results, target)
    log(f"jobs {dict(states)}; test files: {count}")
    bad = 0
    for i, f in enumerate(files, 1):
        bad += f["at"].stat().st_size != f["size"] or file_sha256(f["at"]) != f["sha256"]
        if i % 50 == 0:
            log(f"hashed {i} of {len(files)}")
    if bad:
        raise MoveError(f"{bad} test files differ from result.json; nothing moved")
    log(f"{len(files)} test files equal their result.json")
    if not move:
        log("dry run, nothing moved (--move)")
        return count
    if set(job_states(queue)) - FINISHED:
        raise MoveError("a job was added meanwhile; nothing moved")
    for job in sorted({f["job"] for f in files}):
        mine = [f for f in files if f["job"] == job]
        folder = Path(target) / job
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"files": {f["name"]: {"sha256": f["sha256"], "size": f["size"]} for f in mine}}, sort_keys=True)
        tmp = folder / "result.json.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, folder / "result.json")
        for f in mine:
            if f["at"] == f["from"]:
                os.rename(f["from"], f["to"])        # fails on another volume and on an existing file
    log(f"moved {count.get('to move', 0)} files")
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="move finished test files into a folder of their own")
    ap.add_argument("results", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--queue", type=Path, required=True, help="database of the pool coordinator (read only)")
    ap.add_argument("--move", action="store_true", help="without it nothing is moved")
    a = ap.parse_args()
    try:
        run(a.results, a.target, a.queue, a.move)
    except (MoveError, testlock.UnknownFile) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
