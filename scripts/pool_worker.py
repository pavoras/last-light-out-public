"""Run a LAN pool worker, or print an environment lock for this interpreter."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lastlightout.pool.protocol import read_json
from lastlightout.pool.worker import Worker, actual_versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "env-lock"), default="run")
    parser.add_argument("--config")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--output", help="UTF-8 environment lock output path")
    args = parser.parse_args()
    if args.command == "env-lock":
        lock = json.dumps(actual_versions(), sort_keys=True)
        if args.output:
            Path(args.output).write_text(lock + "\n", encoding="utf-8")
        else:
            print(lock)
        return 0
    if not args.config:
        parser.error("--config is required to run a worker")
    try:
        return Worker(read_json(args.config)).run(args.once, args.duration_s)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
