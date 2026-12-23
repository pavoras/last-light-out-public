"""Fetch the output of a finished kernel and check it against the sha256 in its report.

    py kaggle/run/pull.py OWNER/KERNEL --out DIR [--no-download] [--unpack DIR]

Exit code 0: every tar of the report is there and correct, and the run was complete; 3: correct, but the report
lists missing files; 4: a process crashed in the run (named in the report). ``--unpack``: also unpack the tars there (series: the folder ``j2`` of a chain).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402


def check(out, unpack=None) -> int:
    doc = C.read_json(Path(out) / C.REPORT)
    if not str(doc.get("format", "")).startswith("llo-kaggle-"):
        raise SystemExit("no report of a run")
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
        print(f"CRASHED PROCESS in the run: {', '.join(doc['crashed'])}", file=sys.stderr)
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
