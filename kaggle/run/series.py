"""Stage ``series``: download, reduce and compute the visit series of one shard of the open or of the test files.

    python series.py CONFIG.json                                    (started by kernel.py)
    python series.py reference --results DIR --m1 DIR --cut-cells FILE --scratch DIR --manifest FILE STEM STEM
                                                                    (at home: writes reference.json)

First the files of ``reference.json`` go through all steps; their values must be those computed at home, else the
run ends. Then batches of files are downloaded (two at a time) and reduced by ``pool.fetchreduce``, while
``scripts/extension_series.py`` computes those that are ready on all cores; raw and reduced files are deleted.
Every round is packed into one tar (series and stamps) in the output folder, and ``report.json`` is rewritten
with its sha256, the stamps and what is missing. Files in the reports of attached earlier runs of the same code
are not computed again. A crashed process ends the run, even if a repetition worked: the round in which it happened
is thrown away, the file is named in the log and in ``crashed`` of the report, and ``pull.py`` refuses with code 4;
the return code stays 0 so that the finished rounds are saved. After ``stop_h`` hours nothing new is started. The return code is 0 when the files that
are done are complete and listed, even if others are missing: see ``complete`` in the report.

Test files (role ``test``) need a lock, whose path is handed on to ``extension_series.py``; that program checks it and
records every opening. Downloads and reductions work without it and give counts and hashes only. If the program
refuses, the run ends. Files that the lock leaves out are not fetched. The log then shows numbers of files only;
names and messages are in report.json and details.txt of the output. The self-check always takes open files, without
the lock. The shards are joined by the stage ``chain``, which takes the outputs of all of them.
"""
from __future__ import annotations

import argparse
import csv
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

import s2_batch as B  # noqa: E402
import s2_j2 as J2  # noqa: E402
from lastlightout import testlock  # noqa: E402

FORMAT = "llo-kaggle-series/1"
REFERENCE = HERE / "reference.json"
ROLES = {"open": False, "test": True}         # role: with a lock
KILL_H = 11.6              # a step still running then is ended, so that the output is saved
MAX_FAILURES = 5           # downloads in a row that failed, batches or single files: the archive is not available


class Crash(RuntimeError):
    """A process ended by a signal or a fault, with the names of the files it may have worked on."""

    def __init__(self, names):
        super().__init__(", ".join(names))
        self.names = list(names)


def lost_units(manifest, text) -> list[str]:
    """Files whose worker process was lost in a run of ``s2_batch.run_units``, from its manifest and log."""
    if not manifest["totals"]["workers_lost"]:
        return []
    names = [u["name"] for u in manifest["units"]]
    hit = {int(n) - 1 for n in re.findall(r"^  unit (\d+): worker process lost", text, re.M)}
    hit |= {i for i, u in enumerate(manifest["units"]) if "worker process lost" in str(u.get("error"))}
    return sorted(Path(names[i]).stem for i in hit) or names


def stem_of(item) -> str:
    return Path(item["relpath"]).stem


def read_manifest(path, role, lock=None) -> list[dict]:
    """Files of the run (relpath, bytes, md5), all of the given role; the test files only with a lock, and then all
    of them but those that the lock leaves out."""
    if role not in ROLES or ROLES[role] != bool(lock):
        raise ValueError(f"role {role!r} {'with' if lock else 'without'} a lock is not accepted")
    with open(path, newline="", encoding="utf-8") as f:
        items = [{"relpath": r["relpath"], "bytes": int(r["bytes"]), "md5": r["md5"]} for r in csv.DictReader(f)]
    if len({i["relpath"] for i in items}) != len(items) or any(testlock.role(i["relpath"]) != role for i in items):
        raise ValueError("the list of files holds a file twice or one of another role")
    if lock:
        want = {p for p, r in testlock.roles().values() if r == role}
        if {i["relpath"] for i in items} != want:
            raise ValueError(f"the list holds {len(items)} of {len(want)} test files")
    return C.without_left_out(items, lock)


def shard(items, k, n) -> list[dict]:
    """Shard k of n: every n-th file in the order of size, so that the shards have the same amount; then by path."""
    order = sorted(items, key=lambda i: (-i["bytes"], i["relpath"]))
    return sorted(order[k::n], key=lambda i: i["relpath"])


# ------------------------------------------------------------------ steps
def fetch(spec, out) -> None:
    """Child process: download and reduce the files of ``spec`` into ``out``."""
    from lastlightout.pool.fetchreduce import fetch_reduce
    doc = C.read_json(spec)
    fetch_reduce(out, files=doc["files"], md5_listing_sha256=doc["md5_listing_sha256"],
                 memory_bytes=doc["memory_bytes"], threads=doc["threads"])


class Run:
    def __init__(self, cfg):
        self.cfg = cfg
        self.scratch, self.out = Path(cfg["scratch"]), Path(cfg["output"])
        self.m1, self.cuts = Path(cfg["run"]) / "m1", Path(cfg["run"]) / "cut_cells.csv"
        self.deadline = cfg["started"] + KILL_H * 3600

    def hours(self) -> float:
        return (time.time() - self.cfg["started"]) / 3600

    def child(self, args, log) -> int:
        """Run a program with its output in ``log``; killed at the end of the session."""
        with open(log, "ab") as f:
            try:
                return subprocess.run([sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT,
                                      timeout=max(1.0, self.deadline - time.time())).returncode
            except subprocess.TimeoutExpired:
                return -1

    def fetch(self, files, name) -> tuple[Path | None, str]:
        """Folder of a finished job with the record that ``s2_j1.discover`` expects, or (None, reason)."""
        out = self.scratch / "fetch" / name
        out.mkdir(parents=True)
        spec, log = self.scratch / f"{name}.json", self.scratch / f"{name}.log"
        C.write_json(spec, {"files": files, **{k: self.cfg[k] for k in ("md5_listing_sha256", "memory_bytes", "threads")}})
        code = self.child([__file__, "fetch", spec, out], log)
        if code not in (0, 1, -1):
            C.details(self.cfg, log.read_text(encoding="utf-8", errors="replace")[-3000:])
            raise Crash([stem_of(f) for f in files])
        if code:
            why = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            shutil.rmtree(out, ignore_errors=True)
            return None, f"code {code}: {''.join(why)[:200]}"
        recs = C.read_json(out / "fetch_reduce.json")["files"]
        C.write_json(out / "result.json", {"files": {r["output"]: {"size": r["output_bytes"], "sha256": r["output_sha256"]}
                                                     for r in recs}})
        return out, ""

    def series(self, jobs, chain, workers=None, check=False) -> str:
        """Visit series of the reduced files in the folders ``jobs``; the last line of the program. ``check``: open
        files, without the lock."""
        results = self.scratch / "results"
        shutil.rmtree(results, ignore_errors=True)
        results.mkdir()
        for job in jobs:
            job.replace(results / job.name)
        log = self.scratch / "series.log"
        log.unlink(missing_ok=True)
        code = self.child([C.ROOT / "scripts" / "extension_series.py", "--results", results, "--m1", self.m1, "--out", chain,
                           "--cut-cells", self.cuts, "--partial", "--workers", workers or self.cfg["workers"], "--threads", 1,
                           "--min-free-gb", self.cfg["min_free_gb"], *([] if check else C.lock_options(self.cfg))], log)
        names = sorted(p.stem for p in results.rglob("*.parquet"))
        shutil.rmtree(results)
        text, man = log.read_text(encoding="utf-8", errors="replace"), chain / "j2" / "manifest.json"
        if code == 0 or code == 1:
            names = lost_units(C.read_json(man), text) if man.is_file() and "totals" in C.read_json(man) else []
        if names and code not in (2, -1):
            C.details(self.cfg, text[-5000:])
            raise Crash(names)
        if code == 2 and self.cfg.get("lock") and not check:
            raise SystemExit(f"the series were refused: {text[-2000:]}")
        text = text.strip().splitlines() or [""]
        return f"code {code}: {text[-1][:200]}"


# ------------------------------------------------------------------ self-check
def self_check(run) -> dict:
    """The reference files through all steps: every value as at home.

    One process at a time: it also compiles all functions, before several processes read the compiled code."""
    ref = C.read_json(REFERENCE)
    files = [w["source"] for w in ref["files"].values()]
    if [stem_of(f) for f in files] != list(ref["files"]) or {testlock.role(f["relpath"]) for f in files} != {"open"}:
        raise SystemExit("self-check: the reference files are not open files, or not those of the values")
    t0 = time.time()
    job, why = run.fetch(files, "check")
    if job is None:
        raise SystemExit(f"self-check: download or reduction failed, {why}")
    chain = run.scratch / "check"
    reduced = {n: i["sha256"] for n, i in C.read_json(job / "result.json")["files"].items()}
    last = run.series([job], chain, workers=1, check=True)
    bad = []
    for stem, want in ref["files"].items():
        if not (chain / "j2" / B.stamp_name(stem, "J2")).is_file():
            raise SystemExit(f"self-check: no series, {last}")
        got = C.series_values(chain / "j2", stem)
        bad += [n for n in want["values"] if got.get(n) != want["values"][n]]
    if bad:
        raise SystemExit(f"self-check: other values than at home in {len(bad)} files: {', '.join(bad)}")
    shutil.rmtree(chain)
    same = all(reduced[f"{s}.parquet"] == w["reduced_sha256"] for s, w in ref["files"].items())
    C.say(f"self-check: values of {len(files)} files as at home (reduced files byte for byte: {same}), {time.time() - t0:.0f} s")
    return {"files": sorted(ref["files"]), "values_equal": True, "reduced_bytes_equal": same,
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ main loop
def fetcher(run, todo, ready, state) -> None:
    """Thread: batches of reduced files into ``ready``; a batch that fails is taken up again file by file."""
    size, row, n = run.cfg["batch"], 0, 0
    batches = [todo[i:i + size] for i in range(0, len(todo), size)]
    try:
        while batches and run.hours() < run.cfg["stop_h"] and row < MAX_FAILURES:
            files, n, t0 = batches.pop(0), n + 1, time.time()
            job, why = run.fetch(files, f"b{n:04d}")
            if job is not None:
                row = 0
                state["fetch_s"] += time.time() - t0
                ready.put((job, files))
                continue
            row += 1
            if len(files) > 1:
                C.say(f"batch {n} failed; its files one by one")
                C.details(run.cfg, f"batch {n}: {why}")
                batches += [[f] for f in files]
            else:
                state["failed"][stem_of(files[0])] = f"fetch, {why}"
        if row >= MAX_FAILURES:
            state["stopped"] = "archive not available"
        elif batches:
            state["stopped"] = "time"
    except Crash as exc:
        state["crashed"] += exc.names
    except Exception as exc:                 # noqa: BLE001 - reported by the main thread
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        ready.put(None)


def main(cfg) -> int:
    os.chdir(cfg["scratch"])
    machine = C.machine()
    if machine["ram_bytes"] < 24e9:          # 1.8 GB for each process, 3 GB for each reduction
        cfg = {**cfg, "workers": min(cfg["workers"], 3), "memory_bytes": min(cfg["memory_bytes"], 4_000_000_000)}
    run = Run(cfg)
    items = read_manifest(Path(cfg["run"]) / "manifest.csv", cfg["role"], cfg.get("lock"))
    git = B.git_state(B.entry_of(J2.SCRIPT))
    if git["dirty"] or git["commit"] != cfg["commit"]:
        raise SystemExit("the code is not that of the commit")
    mine = [i for i in shard(items, *cfg["shard"]) if not cfg["only"] or stem_of(i) in cfg["only"]]
    earlier = set()
    for folder, doc in C.reports(cfg["input"], "series"):
        if doc["code_sha256"] != git["code_sha256"] or doc["bin"]["m1"] != cfg["bin"]["m1"] \
                or doc.get("lock_sha256") != cfg.get("lock_sha256"):
            raise SystemExit("an attached earlier run has other code, settings or another lock")
        earlier |= set(doc["files"])
    todo = [i for i in mine if stem_of(i) not in earlier]
    report = {"format": FORMAT, "commit": git["commit"], "code_sha256": git["code_sha256"], "role": cfg["role"],
              **{k: cfg[k] for k in ("lock", "lock_sha256") if cfg.get("lock")},
              "shard": cfg["shard"], "bin": cfg["bin"], "bin_sha256": cfg["bin_sha256"], "machine": machine, "workers": cfg["workers"],
              "in_shard": len(mine), "done_earlier": len(mine) - len(todo), "files": {}, "tars": {}, "failed": {},
              "complete": False, "self_check": self_check(run)}
    C.say(f"shard {cfg['shard'][0]} of {cfg['shard'][1]}: {len(mine)} files, {len(todo)} to do, "
          f"{sum(i['bytes'] for i in todo) / 1e9:.1f} GB")
    state = {"fetch_s": 0.0, "failed": report["failed"], "stopped": None, "error": None, "crashed": []}
    ready = queue.Queue(maxsize=2)
    threading.Thread(target=fetcher, args=(run, todo, ready, state), daemon=True).start()
    chain, by_stem, t0, series_s, fetched, last = run.scratch / "chain", {stem_of(i): i for i in todo}, time.time(), 0.0, 0, False

    def save():
        report["missing"] = sorted(set(by_stem) - set(report["files"]))
        report["complete"] = not report["missing"]
        report.update(stopped=state["stopped"], crashed=sorted(state["crashed"]), seconds={"fetch": round(state["fetch_s"]), "series": round(series_s),
                                                         "wall": round(time.time() - t0)}, bytes_fetched=fetched)
        C.write_json(run.out / C.REPORT, report)

    save()
    while not last:
        jobs = [ready.get()]
        while not ready.empty():
            jobs.append(ready.get())
        last = None in jobs
        jobs = [j for j in jobs if j is not None]
        if not jobs:
            break
        t1, stems = time.time(), [stem_of(f) for _, fs in jobs for f in fs]
        recs = {Path(r["output"]).stem: r for j, _ in jobs for r in C.read_json(j / "fetch_reduce.json")["files"]}
        try:
            end = run.series([j for j, _ in jobs], chain)
        except Crash as exc:
            state["crashed"] += exc.names
        if state["crashed"]:
            break
        series_s += time.time() - t1
        pack = {}
        units = {}
        if (chain / "j2" / "manifest.json").is_file():
            units = {u["name"]: u for u in C.read_json(chain / "j2" / "manifest.json")["units"]}
        for stem in stems:
            path = chain / "j2" / B.stamp_name(stem, "J2")
            try:
                st = B.read_stamp(path)
                B.verify_files(path.parent, st["files"], stem)
                if len(st["files"]) != 8 or st["want"]["input_sha256"] != recs[stem]["output_sha256"]:
                    raise B.ChainError("stamp of another input")
            except (B.ChainError, OSError) as exc:
                report["failed"][stem] = f"series, {units.get(stem, {}).get('error') or exc}; {end}"
                continue
            pack |= {p: path.parent / p for p in [path.name, *st["files"]]}
            r = recs[stem]
            report["files"][stem] = {
                **by_stem[stem], "last_modified": r["last_modified"], "reduced_sha256": r["output_sha256"],
                "rows": r["rows"], "held_out_rows_dropped": r["held_out_rows_dropped"], "download_s": r["download_s"],
                "reduce_s": r["reduce_s"], "stamp_sha256": st["content_sha256"], "counts": st["counts"],
                **{k: units.get(stem, {}).get(k) for k in ("seconds", "peak_rss_bytes")}}
            fetched += r["bytes"]
        if pack:
            name = f"j2-{cfg['shard'][0]}of{cfg['shard'][1]}-{len(report['tars']) + 1:04d}.tar"
            report["tars"][name] = C.pack(run.out / name, pack)
        shutil.rmtree(chain / "j2", ignore_errors=True)
        save()
        done, wall = len(report["files"]), time.time() - t0
        C.say(f"{done}/{len(todo)} files, {len(report['failed'])} failed, {fetched / 1e9:.1f} GB, "
              f"left {(len(todo) - done) * wall / max(done, 1) / 3600:.1f} h, hour {run.hours():.1f}")
    if state["crashed"]:
        state["stopped"] = "crashed process"
        C.say(f"CRASHED PROCESS, run stopped: {C.names(cfg, state['crashed'])}")
    save()
    C.say(f"end: complete={report['complete']} done={len(report['files'])} missing={len(report['missing'])} "
          f"failed={len(report['failed'])} stopped={state['stopped']}")
    for stem, why in sorted(report["failed"].items())[:20]:
        C.details(cfg, f"  {stem}: {why}")
    if state["error"]:
        raise SystemExit(f"download thread: {state['error']}")
    return 0


# ------------------------------------------------------------------ reference values, at home
def reference(argv) -> int:
    ap = argparse.ArgumentParser()
    for name in ("results", "m1", "cut-cells", "scratch", "manifest"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("stems", nargs="+")
    a = ap.parse_args(argv)
    source = {stem_of(i): i for i in read_manifest(a.manifest, "open")}
    out, visits = {}, {"dev_visits": 0, "val_visits": 0}
    for stem in a.stems:
        subprocess.run([sys.executable, str(C.ROOT / "scripts" / "extension_series.py"), "--results", str(a.results), "--m1",
                        str(a.m1), "--out", str(a.scratch), "--cut-cells", str(a.cut_cells), "--only", stem], check=True)
        st = B.read_stamp(a.scratch / "j2" / B.stamp_name(stem, "J2"))
        out[stem] = {"source": source[stem], "reduced_sha256": st["want"]["input_sha256"], "values": C.series_values(a.scratch / "j2", stem)}
        visits = {k: n + st["counts"][k] for k, n in visits.items()}
    if not all(visits.values()):
        raise SystemExit("the files have no series in one of the parts: nothing would be compared")
    C.write_json(REFERENCE, {"format": "llo-kaggle-reference/1", "files": out})
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(*sys.argv[2:4])
    elif sys.argv[1] == "reference":
        sys.exit(reference(sys.argv[2:]))
    else:
        sys.exit(C.guarded(main, C.read_json(sys.argv[1])))
