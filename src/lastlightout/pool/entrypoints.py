"""Trusted entry point runner. Job arguments never select input or output paths."""

import json
import os
import random
import sys
import time
from pathlib import Path

from .protocol import validate_args, write_json
from .inputs import Inputs


def progress(step, steps, name, percent, rate, eta_step, eta_job):
    print(json.dumps({"step": step, "steps": steps, "name": name, "percent": percent,
                      "rate": rate, "eta_step": eta_step, "eta_job": eta_job}), flush=True)


def selftest(output, *, inputs=None, seed=0, step_seconds=1):
    rng = random.Random(seed)
    values = []
    summary = {}
    for step, name in enumerate(("generate", "reduce", "write"), 1):
        started = time.monotonic()
        for item in range(5):
            elapsed = time.monotonic() - started
            progress(step, 3, name, item * 20, item / max(elapsed, 0.001),
                     step_seconds * (5 - item) / 5,
                     step_seconds * (3 - step + (5 - item) / 5))
            time.sleep(step_seconds / 5)
        if step == 1:
            values = [rng.randrange(10000) for _ in range(1000)]
        elif step == 2:
            histogram = [0] * 1000
            for value in values:
                histogram[value // 10] += 1
            summary = {"seed": seed, "count": len(values), "sum": sum(values),
                       "histogram": histogram}
        else:
            write_json(output / "summary.json", summary)
        progress(step, 3, name, 100, 5 / max(time.monotonic() - started, 0.001),
                 0, step_seconds * (3 - step))


def main():
    # The worker sends this request only after the subprocess memory limit is active.
    request = json.load(sys.stdin)
    if os.name != "nt":
        import resource
        limit = request["memory_bytes"]
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    entry, args = request["entry"], request["args"]
    validate_args(entry, args)
    if entry == "selftest":
        selftest(Path(request["output"]), inputs=Inputs(request["cache_root"], request.get("data")), **args)
    elif entry == "fetch_reduce":
        from .fetchreduce import ERROR_SUMMARY, FetchReduceError, fetch_reduce
        try:
            # Memory cap and cores come from the worker (the cap it enforces on this process
            # tree), never from the job arguments.
            fetch_reduce(request["output"], resume=request.get("resume"),
                         memory_bytes=request.get("memory_bytes"), threads=request.get("threads", 1),
                         memory_failures=request.get("memory_failures", 0), **args)
        except FetchReduceError as exc:
            # One sanitised line for the worker (file number, stage, type); the worker
            # accepts it only if it matches ERROR_SUMMARY.
            summary = str(exc)
            if ERROR_SUMMARY.fullmatch(summary):
                print(json.dumps({"error": summary}), flush=True)
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
