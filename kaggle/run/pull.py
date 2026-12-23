"""Fetch the output of a finished kernel and check it against the sha256 in its report.

    py kaggle/run/pull.py OWNER/KERNEL --out DIR [--no-download] [--unpack DIR]

Exit code 0: every tar of the report is there and correct, and the run was complete; 3: correct, but the report
lists missing files; 4: a process crashed in the run (named in the report), or the stage failed. ``--unpack``: also unpack the tars there (series: the folder ``j2`` of a chain).

A run with a lock also leaves openings_new.csv, the lines that it added to the record of openings, with header, and
session.json. They stay beside the report; that they are there and complete is checked first, also when the stage
failed. The lines are appended to experiments/S1X/openings.csv by hand; nothing is written into the repository.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402


NO_END = ("If the session had a lock, it did not end in order: record it as an opening of all files that it was given "
          "(docs/TEST_FILES.md)")


def openings(out) -> int | None:
    """Return code of the stage of a run with a lock, after a check of its lines for the record; None for other runs."""
    if not (Path(out) / "session.json").is_file():
        return None
    s = C.read_json(Path(out) / "session.json")
    o, path = s["openings"], Path(out) / "openings_new.csv"
    if not path.is_file() or C.sha256(path) != o["sha256"]:
        raise SystemExit("openings_new.csv is missing or differs from session.json")
    print(f"{o['lines']} new lines for experiments/S1X/openings.csv in {path}")
    if not o["only_new_lines"]:
        raise SystemExit("the record of openings was changed in the session, not only continued: openings_new.csv is all of it")
    return -1 if s["code"] is None else s["code"]


def check(out, unpack=None) -> int:
    code = openings(out)
    if code:
        print(f"STAGE FAILED, code {code}: see {C.DETAILS} and the log", file=sys.stderr)
        if not (Path(out) / C.REPORT).is_file():
            return 4
    if not (Path(out) / C.REPORT).is_file():
        raise SystemExit("no report.json. " + NO_END)
    doc = C.read_json(Path(out) / C.REPORT)
    if not str(doc.get("format", "")).startswith("llo-kaggle-"):
        raise SystemExit("no report of a run")
    if doc.get("lock") and code is None:
        raise SystemExit("no session.json. " + NO_END)
    for name, info in doc["tars"].items():
        path = Path(out) / name
        if not path.is_file() or path.stat().st_size != info["bytes"] or C.sha256(path) != info["sha256"]:
            raise SystemExit(f"{name} is missing or differs from the report")
        if unpack:
            C.unpack(path, info, unpack)
    print(f"{len(doc['tars'])} tars, {sum(i['bytes'] for i in doc['tars'].values()) / 1e9:.2f} GB, all as in the report; "
          f"complete={doc['complete']}, missing {len(doc.get('missing', []))}, failed {len(doc.get('failed', {}))}, "
          f"stopped: {doc.get('stopped')}")
    if doc.get("crashed"):
        print(f"CRASHED PROCESS in the run: {C.names(doc, doc['crashed'])}", file=sys.stderr)
        return 4
    if code:
        return 4
    return 0 if doc["complete"] else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and check the output of a kernel")
    ap.add_argument("kernel")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--unpack", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.no_download:
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", a.kernel, "-p", str(a.out), "--page-size", "200"],
                       check=True)
    return check(a.out, a.unpack)


if __name__ == "__main__":
    sys.exit(main())
