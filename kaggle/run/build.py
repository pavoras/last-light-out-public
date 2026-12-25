"""Build the push folders of a Kaggle run: one private dataset with run.bin and one kernel per shard.

    py kaggle/run/build.py manifest --queue C:/pool/queue.sqlite --out FILE.csv [--role open]
    py kaggle/run/build.py series --name s5a --commit COMMIT --manifest FILE.csv --m1 DIR --cut-cells FILE [--shards 2]
                                  [--only STEM ...] [--after KERNEL ...] [--role test --lock FILE]
    py kaggle/run/build.py chain  --name s5b --commit COMMIT --manifest FILE.csv --m1 DIR --cut-cells FILE --commands FILE.json
                                  --after KERNEL ... [--add NAME=PATH ...] [--role test --lock FILE]
    py kaggle/run/build.py chain  --name r1 --commit COMMIT --role s1 --lock FILE --series DIR --commands FILE.json
                                  [--after KERNEL] [--add NAME=PATH ...]
    py kaggle/run/build.py orders --name o1 --commit COMMIT --after KERNEL ... [--role test --lock experiments/T029/lock.json]
    py kaggle/run/build.py tests  --name t1 --commit COMMIT [--tests test_s9.py ...] [--jobs 4]

run.bin is a tar with the repository (git bundle with the history up to COMMIT), the inputs and a list of their
sha256; its own sha256 stands in the kernel. The folders go to ``--dist`` (default kaggle/run/dist/NAME). The
commands to upload them are printed; nothing is sent from here. ``--after``: kernels whose finished output is
attached; ``series`` leaves out the files they have done, ``chain`` works on them. The file of ``--commands`` is a
list of lists (script and arguments, see chain.py); ``--add`` puts a further file or folder into run.bin as {run}/NAME; the folder NAME ``table`` goes
into {table}, beside what an attached earlier chain run left there.

``orders``: random orders of all stars (T029). ``--after`` names the chain run with the finished table and, to go on, an earlier
run of this stage; run.bin holds the repository only.

``--lock``: a lock file of the repository, needed for test files (``--role test``) and for the rehearsal (``--role s1``)
and refused for open files. It must be committed at COMMIT and fit the code and the inputs there; this is only an early
look, the programs check the lock themselves. ``--series`` (rehearsal): root of the visit series of S1, whose folders j2
and m1 go into run.bin, the whole of it with its sha256. The lists of commands for both are in the folder ``commands``.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

OWNER = "pavoras"
CUTS = Path("F:/LastLightOut/s1x/cut_cells.csv")
M1 = Path("F:/LastLightOut/runs/S5/chain/m1")


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=C.ROOT, check=True, capture_output=True, text=True).stdout.strip()


def manifest(queue, out, role="open") -> int:
    """Archive path, bytes and md5 of every file of a role, from the arguments of the download jobs."""
    import sqlite3
    from lastlightout import testlock
    want = {path for path, r in testlock.roles().values() if r == role}
    found, listing = {}, set()
    con = sqlite3.connect(f"file:{Path(queue).as_posix()}?mode=ro", uri=True)
    try:
        for (spec,) in con.execute("SELECT spec FROM jobs WHERE id LIKE 's1x-%' OR id LIKE 's1y-%'"):
            args = json.loads(spec)["args"]
            for f in args["files"]:
                if f["relpath"] in want:
                    listing.add(args["md5_listing_sha256"])
                    if found.setdefault(f["relpath"], (f["bytes"], f["md5"])) != (f["bytes"], f["md5"]):
                        raise ValueError("a file is listed with two sizes or checksums")
    finally:
        con.close()
    if set(found) != want or len(listing) != 1:
        raise ValueError(f"{len(found)} of {len(want)} files listed, {len(listing)} checksum lists")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["relpath", "bytes", "md5", "md5_listing_sha256"])
        w.writerows([p, *found[p], *listing] for p in sorted(found))
    print(f"{len(found)} files, {sum(v[0] for v in found.values()) / 1e9:.1f} GB, sha256 {C.sha256(out)}")
    return 0


def lock_settings(commit, lock, role, own=None) -> dict:
    """Path and sha256 of a lock, after a comparison of the committed files with it. {} for open files, without lock.
    ``own``: the lock of a follow-up on the test files, instead of that of the final limit."""
    if role == "open" or lock is None:
        if role != "open" or lock is not None:
            raise SystemExit("test files and the rehearsal need --lock, open files take none")
        return {}
    import hashlib
    from lastlightout import lockedrun as LR

    def blob(ref, path):
        r = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=C.ROOT, capture_output=True)
        if r.returncode:
            raise SystemExit(f"{path} is not committed at {ref[:12]}")
        return r.stdout.replace(b"\r\n", b"\n")
    if Path(lock).is_absolute() or ".." in Path(lock).parts:
        raise SystemExit("--lock: path from the root of the repository")
    lock, commit = Path(lock).as_posix(), git("rev-parse", "--verify", f"{commit}^{{commit}}")
    if own is not None:
        if lock != own:
            raise SystemExit(f"this stage takes the lock {own} only")
    elif (lock == json.loads(blob(commit, LR.LIMIT))["lock"]) != (role == "test"):
        raise SystemExit("the test files take the lock of the final limit only, the rehearsal any other")
    data = blob(commit, lock)
    doc = json.loads(data)
    if subprocess.run(["git", "merge-base", "--is-ancestor", doc["commit"], commit], cwd=C.ROOT).returncode or \
            subprocess.run(["git", "diff", "--quiet", doc["commit"], commit, "--", "src/*.py", "scripts/*.py"], cwd=C.ROOT).returncode:
        raise SystemExit("the code at this commit is not that of the lock")
    bad = [p for p, h in doc["inputs"].items() if Path(p).is_absolute() or hashlib.sha256(blob(commit, p)).hexdigest() != h]
    if bad:
        raise SystemExit(f"not as in the lock, or outside the repository: {', '.join(bad)}")
    return {"lock": lock, "lock_sha256": hashlib.sha256(data).hexdigest()}


def bundle(commit, path) -> str:
    """Git bundle with the history up to ``commit`` as branch ``run``; the full hash of the commit."""
    full = git("rev-parse", "--verify", f"{commit}^{{commit}}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for args in (["init", "-q", "--bare", tmp], ["-C", tmp, "fetch", "-q", str(C.ROOT), f"{full}:refs/heads/run"],
                     ["-C", tmp, "bundle", "create", "-q", str(Path(path).resolve()), "refs/heads/run"]):
            subprocess.run(["git", *args], cwd=C.ROOT, check=True)
    return full


def tree_sha256(folder) -> str:
    """One hash for the names and contents of a folder."""
    import hashlib
    names = sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file())
    return hashlib.sha256("".join(f"{n}\0{C.sha256(Path(folder) / n)}\n" for n in names).encode()).hexdigest()


def make_bin(path, commit, inputs) -> tuple[str, dict, str]:
    """run.bin with the bundle and ``inputs`` {name: file or folder}; (commit, {name: sha256}, sha256 of run.bin)."""
    if set(inputs) & {"repo.bundle"} or any("/" in n or "\\" in n for n in inputs):
        raise ValueError("name of an input")
    if any(p.suffix in (".nbi", ".nbc") for i in inputs.values() for p in [Path(i), *Path(i).rglob("*")]):
        raise ValueError("compiled code among the inputs")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        full = bundle(commit, Path(tmp) / "repo.bundle")
        hashes = {n: tree_sha256(p) if Path(p).is_dir() else C.sha256(p) for n, p in inputs.items()}
        with tarfile.open(path, "w") as t:
            t.add(Path(tmp) / "repo.bundle", arcname="repo.bundle")
            for name, p in sorted(inputs.items()):
                t.add(p, arcname=name)
    return full, hashes, C.sha256(path)


def folders(dist, name, inputs, commit, kernels, stage, after) -> None:
    """Dataset folder and one kernel folder for each entry {suffix: settings} of ``kernels``."""
    dist = Path(dist or HERE / "dist" / name).resolve()
    if dist.exists():
        shutil.rmtree(dist)
    data = dist / "data"
    data.mkdir(parents=True)
    slug = f"llo-run-{name}"
    full, hashes, sha = make_bin(data / "run.bin", commit, inputs)
    have = subprocess.run(["git", "cat-file", "-e", f"{full}:kaggle/run/{stage}.py"], cwd=C.ROOT).returncode == 0
    if not have:
        raise SystemExit(f"commit {full[:12]} has no kaggle/run/{stage}.py")
    C.write_json(data / "dataset-metadata.json", {"title": slug, "id": f"{OWNER}/{slug}", "licenses": [{"name": "other"}]})
    template = (HERE / "kernel.py").read_text(encoding="utf-8")
    if template.count("\nCONFIG = {}\n") != 1:
        raise SystemExit("template without one CONFIG line")
    print(f"commit {full}\nrun.bin {(data / 'run.bin').stat().st_size / 1e6:.1f} MB, sha256 {sha}")
    print(f'\npy -m kaggle datasets create -p "{data}"\n(wait: py -m kaggle datasets status {OWNER}/{slug})')
    # a kernel must not have the title of a dataset
    kernels = {suffix or "-run": settings for suffix, settings in kernels.items()}
    for suffix, settings in kernels.items():
        k = dist / f"kernel{suffix}"
        k.mkdir()
        cfg = {"stage": stage, "commit": full, "bin": hashes, "bin_sha256": sha, **settings}
        (k / "kernel.py").write_text(template.replace("\nCONFIG = {}\n", f"\nCONFIG = {cfg!r}\n"), encoding="utf-8", newline="\n")
        C.write_json(k / "kernel-metadata.json", {
            "id": f"{OWNER}/{slug}{suffix}", "title": f"{slug}{suffix}", "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{slug}"], "competition_sources": [], "kernel_sources": list(after)})
        print(f'py -m kaggle kernels push -p "{k}"')
    for suffix in kernels:
        print(f"py kaggle/run/pull.py {OWNER}/{slug}{suffix} --out F:/LastLightOut/runs/kaggle/{name}{suffix}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Push folders of a Kaggle run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--queue", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--role", choices=("open", "test"), default="open")
    s, c, t = (sub.add_parser(n) for n in ("series", "chain", "tests"))
    o = sub.add_parser("orders")
    o.add_argument("--role", choices=("open", "test"), default="open")
    o.add_argument("--lock", help="lock file, for --role test")
    o.add_argument("--after", nargs="+", required=True)
    o.add_argument("--workers", type=int, default=4)
    o.add_argument("--stop-h", type=float, default=11.0)
    t.add_argument("--tests", nargs="*", default=[], help="files of tests/; default all")
    t.add_argument("--jobs", type=int, default=4)
    s.add_argument("--shards", type=int, default=2)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--memory", type=int, default=7_000_000_000, help="bytes for downloads and reductions")
    s.add_argument("--min-free-gb", type=float, default=2.0)
    s.add_argument("--stop-h", type=float, default=10.75)
    c.add_argument("--commands", type=Path, required=True)
    c.add_argument("--add", nargs="*", default=[], metavar="NAME=PATH")
    c.add_argument("--series", type=Path, help="rehearsal: root of the visit series of S1 (j2, m1)")
    c.add_argument("--stop-h", type=float, default=11.0)
    for p in (s, c):
        p.add_argument("--manifest", type=Path, required=p is s)
        p.add_argument("--m1", type=Path, default=M1)
        p.add_argument("--lock", help="lock file, for --role test or s1")
        p.add_argument("--cut-cells", type=Path, default=CUTS)
        p.add_argument("--role", choices=("open", "test") if p is s else ("open", "test", "s1"), default="open")
        p.add_argument("--only", nargs="*", default=[])
        p.add_argument("--after", nargs="*", default=[])
    for p in (s, c, t, o):
        p.add_argument("--name", required=True)
        p.add_argument("--commit", default="HEAD")
        p.add_argument("--dist", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "manifest":
        return manifest(a.queue, a.out, a.role)
    if a.cmd == "tests":
        folders(a.dist, a.name, {}, a.commit, {"": {"tests": a.tests, "jobs": a.jobs}}, "tests", [])
        return 0
    if a.cmd == "orders":
        import orders as O
        O.check_lock(a.role, a.lock)
        lock = lock_settings(a.commit, a.lock, a.role, a.lock)
        folders(a.dist, a.name, {}, a.commit, {"": {"role": a.role, **lock, "workers": a.workers, "stop_h": a.stop_h}}, "orders", a.after)
        return 0
    import series as S
    lock = lock_settings(a.commit, a.lock, a.role)
    if a.role == "s1":
        if a.manifest or a.only or a.series is None:
            raise SystemExit("the rehearsal takes --series, and all files of S1")
        inputs = {"m1": a.series / "m1", "j2": a.series / "j2"}
    else:
        if a.manifest is None or a.cmd == "chain" and a.series:
            raise SystemExit("--manifest is needed, --series is for the rehearsal")
        S.read_manifest(a.manifest, a.role, a.lock)
        with open(a.manifest, newline="", encoding="utf-8") as f:
            listing = {r["md5_listing_sha256"] for r in csv.DictReader(f)}
        if len(listing) != 1:
            raise SystemExit("one checksum list expected")
        inputs = {"manifest.csv": a.manifest, "m1": a.m1, "cut_cells.csv": a.cut_cells}
    if a.cmd == "chain":
        import chain as H
        commands = json.loads(a.commands.read_text(encoding="utf-8"))
        H.check_commands(commands, a.role, lock.get("lock"))
        add = dict(x.split("=", 1) for x in a.add)
        if set(add) & set(inputs) or not (a.after or a.role == "s1"):
            raise SystemExit("--add takes new names, --after the kernels with the series")
        if lock:
            if set(add) - {"table"}:
                raise SystemExit("with a lock --add takes the table only")
            if add:
                H.check_table(add["table"])
        folders(a.dist, a.name, inputs | {n: Path(p) for n, p in add.items()}, a.commit,
                {"": {"role": a.role, **lock, "only": a.only, "commands": commands, "stop_h": a.stop_h}}, "chain", a.after)
        return 0
    settings = {"role": a.role, **lock, "only": a.only, "workers": a.workers, "threads": 2, "batch": a.batch,
                "memory_bytes": a.memory, "min_free_gb": a.min_free_gb, "stop_h": a.stop_h,
                "md5_listing_sha256": listing.pop()}
    kernels = {f"-{k}": {**settings, "shard": [k, a.shards]} for k in range(a.shards)}
    folders(a.dist, a.name, inputs, a.commit, kernels, "series", a.after)
    return 0


if __name__ == "__main__":
    sys.exit(main())
