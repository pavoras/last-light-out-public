"""Download files of queued fetch jobs unreduced, from the end of the queue backwards.

Usage:  py scripts/fetch_raw.py QUEUE_SQLITE OUTDIR [--rate MB_PER_S] [--max-files N]

For the case that the worker cannot finish the queue. Reads the queue (read only) before
every file, so that jobs already done or running are left alone. Size and md5 are checked
against the listing; the bytes are written as they are and never opened as a table, so files
of every role may be fetched. One manifest line per file (url, bytes, Last-Modified if given,
md5, sha256, time). Resumable: files present with the right size are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lastlightout.pool import fetchreduce as FR  # noqa: E402


def open_files(queue):
    """Files of the open jobs, last job first."""
    c = sqlite3.connect(f"file:{Path(queue).as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        rows = c.execute("select id, spec from jobs where state='open' and id like 's1y-%' order by id desc").fetchall()
    finally:
        c.close()
    return [(job, f) for job, spec in rows for f in json.loads(spec)["args"]["files"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--rate", type=float, default=10.0, help="limit in MB/s")
    ap.add_argument("--max-files", type=int, default=None)
    a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)
    head = {}

    def opener(request, *args, **kw):
        r = FR.urllib.request.urlopen(request, *args, **kw)
        head["last_modified"] = r.headers.get("Last-Modified")
        return r

    n = 0
    while a.max_files is None or n < a.max_files:
        todo = [(j, f) for j, f in open_files(a.queue)
                if not ((p := a.outdir / os.path.basename(f["relpath"])).exists() and p.stat().st_size == f["bytes"])]
        if not todo:
            break
        job, f = todo[0]
        t0 = time.perf_counter()

        def on_bytes(got):
            wait = got / (a.rate * 1e6) - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(min(wait, 5))

        raw, _ = FR.download(f["relpath"], f["bytes"], f["md5"], opener=opener, on_bytes=on_bytes)
        p = a.outdir / os.path.basename(f["relpath"])
        tmp = p.with_suffix(".part")
        tmp.write_bytes(raw)
        os.replace(tmp, p)
        with open(a.outdir / "manifest.jsonl", "a", encoding="utf-8", newline="\n") as m:
            m.write(json.dumps({"url": FR.BASE_URL + f["relpath"], "relpath": f["relpath"], "bytes": f["bytes"],
                                "last_modified": head.get("last_modified"), "md5": f["md5"],
                                "sha256": hashlib.sha256(raw).hexdigest(), "job": job,
                                "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        n += 1
        print(f"{time.strftime('%H:%M:%S')} {job} {p.name} {time.perf_counter() - t0:.0f} s, {len(todo) - 1} left", flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
