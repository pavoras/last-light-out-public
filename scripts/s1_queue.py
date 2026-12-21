"""Job specs for the pool entry point ``fetch_reduce`` from a list of archive files.

Usage:
  py scripts/s1_queue.py FILES --chunk 5 --md5-listing _MD5SUM.txt --md5-sha256 HEX
      --sizes-listing _data_file_sizes.txt --sizes-sha256 HEX
      --commit SHA --env-lock env-lock.json [--prefix s1] [--out-dir DIR]

FILES must be the drawn S1 list: its sha256 must equal ``list_sha256`` of the experiment
config (default experiments/S1/config.json), so no edited or regenerated list is queued.
It holds one archive-relative path per line (``data/region=R/sector_S/<file>``; a leading
``./`` or a bare file name is accepted; blank lines and ``#`` comments are skipped). The md5
and byte count of every file come from a local copy of the archive's ``_MD5SUM.txt`` and
``_data_file_sizes.txt``; each copy must have the sha256 given on the command line (the
sha256 recorded in the download manifest), so the job arguments are bound to a known
listing. Files are cut into jobs of ``--chunk`` files in list order.

Without ``--out-dir`` the jobs are printed as JSON lines; with it each job is written to
``<out-dir>/job-<job_id>.json`` (existing files are never overwritten), ready for
``py scripts/pool_coord.py --config coordinator.json enqueue <file>``. Nothing is submitted.
Every job is checked with the pool's own ``validate_job`` before it is printed or written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from lastlightout import f3                                       # noqa: E402
from lastlightout.pool.protocol import (FETCH_MAX_FILES, canonical, validate_job,  # noqa: E402
                                        write_json)

# Resource declaration (measured 2026-12-21 on region=000/sector_001/..._001, 226 MB,
# 3.75 M rows, single Arrow thread: peak committed memory 2.0 GB including a 0.27 GB
# interpreter baseline; reduce 8.7 s wall). The largest drawn file is 242 MB and a file
# without held-out rows keeps a full copy of the table (estimate about 2.4 GB), so 3.5 GB
# leaves about 45 % margin. No local disk is used (the raw file stays in memory; the
# output goes to the staging share), so disk_gb is nominal.
RAM_GB = 3.5
DISK_GB = 0.5
THREADS = 1
TIMEOUT_PER_FILE_S = 900          # 2 MB/s worst-case download, retries with backoff, reduce
TIMEOUT_BASE_S = 300
WRITE_FACTOR = 2.0                # output is about 0.8 x input; margin for metering noise
WRITE_BASE_BYTES = 256_000_000


DEFAULT_CONFIG = os.path.join(os.path.dirname(HERE), "experiments", "S1", "config.json")


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _checked_text(path: str, sha256: str, what: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise SystemExit(f"{what}: sha256 must be 64 lower-case hex characters")
    got = _sha256(path)
    if got != sha256:
        raise SystemExit(f"{what}: sha256 {got} differs from the expected {sha256}")
    with open(path, "rb") as f:
        return f.read().decode("utf-8")


def read_file_list(text: str) -> list[str]:
    out, seen = [], set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rel = f3.canonical_relpath(line)
        if rel in seen:
            raise SystemExit(f"duplicate file in the list: {rel}")
        seen.add(rel)
        out.append(rel)
    if not out:
        raise SystemExit("empty file list")
    return out


def build_jobs(relpaths, md5_text: str, md5_sha256: str, sizes_text: str, *, chunk: int,
               commit: str, env_lock: str, prefix: str, attempts_max: int = 3) -> list[dict]:
    if not 1 <= chunk <= FETCH_MAX_FILES:
        raise SystemExit(f"--chunk must be between 1 and {FETCH_MAX_FILES}")
    md5 = f3.parse_md5_listing(md5_text)
    sizes = dict(f3.parse_size_listing(sizes_text))
    files = []
    for rel in relpaths:
        base = rel.rsplit("/", 1)[1]
        if base not in md5 or rel not in sizes:
            raise SystemExit(f"not in the archive listings: {rel}")
        files.append({"relpath": rel, "bytes": sizes[rel], "md5": md5[base]})
    jobs = []
    for k in range(0, len(files), chunk):
        part = files[k:k + chunk]
        total = sum(item["bytes"] for item in part)
        job = {
            "job_id": f"{prefix}-{k // chunk + 1:04d}",
            "entry": "fetch_reduce",
            "args": {"files": part, "md5_listing_sha256": md5_sha256},
            "commit": commit,
            "requires": {"ram_gb": RAM_GB, "disk_gb": DISK_GB, "threads": THREADS, "gpu": False,
                         "platform": "windows-x86", "env_lock": env_lock},
            "attempts_max": attempts_max,
            "timeout_s": TIMEOUT_BASE_S + TIMEOUT_PER_FILE_S * len(part),
            "expected_write_bytes": int(WRITE_FACTOR * total) + WRITE_BASE_BYTES,
        }
        validate_job(job, {commit})
        jobs.append(job)
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", help="file list, one archive-relative path per line")
    ap.add_argument("--chunk", type=int, required=True, help="files per job")
    ap.add_argument("--md5-listing", required=True, help="local copy of _MD5SUM.txt")
    ap.add_argument("--md5-sha256", required=True, help="expected sha256 of that copy")
    ap.add_argument("--sizes-listing", required=True, help="local copy of _data_file_sizes.txt")
    ap.add_argument("--sizes-sha256", required=True, help="expected sha256 of that copy")
    ap.add_argument("--commit", required=True, help="approved 40-character git SHA")
    ap.add_argument("--env-lock", required=True,
                    help="env-lock.json of the workers (its sha256 is used) or the 64-hex sha256")
    ap.add_argument("--prefix", default="s1", help="job id prefix (default s1)")
    ap.add_argument("--attempts-max", type=int, default=3)
    ap.add_argument("--out-dir", help="write job-<id>.json files here instead of printing")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="experiment config holding list_sha256 (default experiments/S1/config.json)")
    a = ap.parse_args(argv)
    env_lock = a.env_lock if re.fullmatch(r"[0-9a-f]{64}", a.env_lock) else _sha256(a.env_lock)
    with open(a.config, encoding="utf-8") as f:
        list_sha256 = json.load(f).get("list_sha256")
    relpaths = read_file_list(_checked_text(a.files, list_sha256 or "", "file list"))
    jobs = build_jobs(relpaths, _checked_text(a.md5_listing, a.md5_sha256, "md5 listing"),
                      a.md5_sha256, _checked_text(a.sizes_listing, a.sizes_sha256, "size listing"),
                      chunk=a.chunk, commit=a.commit, env_lock=env_lock, prefix=a.prefix,
                      attempts_max=a.attempts_max)
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        for job in jobs:
            write_json(os.path.join(a.out_dir, f"job-{job['job_id']}.json"), job)
    else:
        for job in jobs:
            sys.stdout.write(canonical(job).decode("utf-8") + "\n")
    total = sum(item["bytes"] for job in jobs for item in job["args"]["files"])
    print(f"{len(jobs)} jobs, {len(relpaths)} files, {total / 1e9:.2f} GB"
          + (f", written to {a.out_dir}" if a.out_dir else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
