"""S2P1 visit errors. Supply --strata draw.csv and --out DIR to every command.
Commit judge.json before using it as --selection for run --set confirm and confirm-judge.
Keep the lock file written beside it: it fixes the one --out of the confirmation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402

SCRIPT = "s2p1.py"
STEP = "S2P1"
FORMAT = "llo-s2p1/3"
LOCK = "s2p1-confirm.lock"
CONFIG = ROOT / "experiments" / "S2" / "config.json"
COUNT_KEYS = ("shard_rows", "held_out_rows_dropped", "dev_rows", "dev_sources", "dev_visits",
              "dev_sources_without_g")


def lists(strata, out, write=False):
    from lastlightout import s2p1
    with open(strata, newline="", encoding="utf-8") as f:
        ranked = s2p1.select_files((r["path"], r["stratum"]) for r in csv.DictReader(f))
    names = dict(zip(("measure", "confirm"), ranked))
    hashes = {}
    for key, group in names.items():
        data = "".join(f"{n}\n" for n in group).encode("ascii")
        path = Path(out) / f"{key}.txt"
        hashes[key] = hashlib.sha256(data).hexdigest()
        if hashes[key] != s2p1.LIST_SHA256[key]:
            raise B.ChainError(f"{key} list differs from the plan")
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = B.tmp_path(path)
            tmp.write_bytes(data)
            os.replace(tmp, path)
            print(key, hashes[key])
        elif not path.is_file() or path.read_bytes() != data:
            raise B.ChainError(f"{path.name} missing or differs from draw")
    return names, hashes


def find_shard(shards, name):
    from lastlightout import testlock
    testlock.require_open(name)
    found = list(Path(shards).rglob(name))
    if len(found) != 1 or found[0].name != name:
        raise B.ChainError(f"{name} missing or duplicated")
    sha = J.retry_io(lambda: J.sha256_file(found[0]))
    rec = found[0].parent / "result.json"
    if rec.is_file() and json.loads(rec.read_text(encoding="utf-8"))["files"][name]["sha256"] != sha:
        raise B.ChainError(f"{name} differs from result.json")
    return str(found[0]), sha


def compute(job):
    """One fresh worker. Free Arrow buffers before allocating the visit histograms."""
    import pyarrow as pa
    from lastlightout import f3, s2p1, testlock, vproduct as VP
    testlock.require_open(job["path"])
    w = job["want"]
    pa.set_cpu_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
    cfg = VP.load_config(CONFIG)
    if VP.config_sha256(cfg) != w["config_sha256"]:
        raise B.ChainError("config changed since the run started")
    with open(job["path"], "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != w["input_sha256"]:
            raise B.ChainError("shard changed since the run started")
        f.seek(0)
        res = f3.read_drop_holdout(f, columns=list(VP.INPUT_COLS))
    f3.check_no_holdout(res.kept)
    counts = {"shard_rows": int(res.n_rows), "held_out_rows_dropped": int(res.n_held_out)}
    table = res.kept
    del res
    # Reduce the flag lists first: their buffers and the numpy rows together exceed 3 GB.
    for name in ("phot_ccd_proc_flags", "xp_ccd_info_flags"):
        flags = pa.array(VP._or_list(table, name))
        table = table.set_column(table.column_names.index(name), name, flags)
    rows = VP.extract_rows(table)
    del table
    seed = int(hashlib.sha256(job["unit"].encode()).hexdigest()[:16], 16)
    hist, dev = s2p1.file_histograms(rows, cfg, job["cut_cells"], seed=seed)
    VP.save_npz_det(B.new_tmp(job, f"{job['unit']}.npz"), hist, w)
    return {"counts": {**counts, **dev}}


def committed_bytes(path):
    """Check HEAD as well as status (an untracked or ignored file cannot qualify)."""
    path = Path(path).absolute()
    rel = path.relative_to(ROOT).as_posix()
    data = path.read_bytes()
    try:
        blob = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT, stderr=subprocess.PIPE)
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", rel], cwd=ROOT)
    except (OSError, subprocess.SubprocessError):
        raise B.ChainError("selection must be committed") from None
    if dirty or path.is_symlink() or blob.replace(b"\r\n", b"\n") != data.replace(b"\r\n", b"\n"):
        raise B.ChainError("selection differs from HEAD")
    return blob


def confirm_lock(selection, out, create=False):
    """Confirmation happens once: the first run fixes its --out beside the selection."""
    lock = Path(selection).absolute().with_name(LOCK)
    here = os.path.normcase(str(Path(out).resolve()))
    if create:
        try:
            with open(lock, "x", encoding="utf-8") as f:
                f.write(here)
        except FileExistsError:
            pass
    if not lock.is_file() or lock.read_text(encoding="utf-8") != here:
        raise B.ChainError(f"confirmation has no {LOCK} or belongs to another --out")
    if (Path(out) / "confirm-judge.json").exists():
        raise B.ChainError("confirmation has already been judged")


def context(set_, out, strata, cut_cells, selection):
    from lastlightout import s2p1 as S
    if (set_ == "confirm") != (selection is not None):
        raise B.ChainError("--selection is required for confirmation only")
    names, hashes = lists(strata, out)
    git = B.git_state(B.entry_of(SCRIPT))
    if git["dirty"]:
        raise B.ChainError("commit the current code first")
    cuts, cut_sha = J.load_cut_cells(cut_cells)
    lineage = {"format": FORMAT, "set": "measure", "list_sha256": hashes,
               "code_sha256": git["code_sha256"], "config_sha256": B.config_sha(CONFIG),
               "cut_cells_sha256": cut_sha}
    frozen = None
    if selection is not None:
        data = committed_bytes(selection)
        doc = json.loads(data)
        if doc["lineage"] != lineage or doc["files"] != 15 or not doc["stamps_sha256"]:
            raise B.ChainError("foreign or stale selection")
        frozen = {b: doc["bands"][b]["model"] for b in S.BANDS}
        if not any(frozen.values()):
            raise B.ChainError("no selected model to confirm")
        for model in frozen.values():
            if model is None:
                continue
            if model["estimator"] not in S.ESTIMATORS or not model["ranges"]:
                raise B.ChainError("invalid selection")
            for g, fit in model["ranges"].items():
                if g not in S.G_LABELS or fit["r"] not in S.GRID or not 0 < fit["s"] < float("inf"):
                    raise B.ChainError("invalid selection fit")
        lineage.update(set=set_, selection_sha256=hashlib.sha256(data).hexdigest())
    return names[set_], git, cuts, lineage, frozen


def run(set_, shards, out, strata, cut_cells=J.DEFAULT_CUTS, selection=None, **runner):
    names, git, cuts, lineage, _ = context(set_, out, strata, cut_cells, selection)
    folder = Path(out) / set_
    units, seen = [], set()
    if set_ == "confirm":
        for stamp in folder.glob("*.s2p1.json"):
            if B.read_stamp(stamp)["want"].get("selection_sha256") != lineage["selection_sha256"]:
                raise B.ChainError("confirmation already used with another selection")
        confirm_lock(selection, out, create=True)
    for name in names:
        stem = Path(name).stem
        stamp = B.stamp_name(stem, STEP)
        path, sha = find_shard(shards, name)
        if sha in seen:
            raise B.ChainError("duplicate shard content")
        seen.add(sha)
        want = {**lineage, "shard": stem, "input_sha256": sha}
        units.append({"name": stem, "stamp": stamp, "want": want,
                      "job": {"compute": ("s2p1", "compute"), "code_entry": B.entry_of(SCRIPT),
                              "path": path, "cut_cells": cuts.get(name, [])}})
    return B.run_units(STEP, units, folder, git=git, count_keys=COUNT_KEYS, **runner)


def judge(out, strata, cut_cells=J.DEFAULT_CUTS, selection=None):
    from lastlightout import s2p1 as S, testlock
    set_ = "confirm" if selection is not None else "measure"
    names, _, _, lineage, frozen = context(set_, out, strata, cut_cells, selection)
    if selection is not None:
        confirm_lock(selection, out)
    folder = Path(out) / set_
    stems = [Path(name).stem for name in names]
    if ({p.name for p in folder.glob("*.npz")} != {f"{s}.npz" for s in stems}
            or {p.name for p in folder.glob("*.s2p1.json")} != {B.stamp_name(s, STEP) for s in stems}):
        raise B.ChainError("missing or unexpected outputs")
    stamps, seen, files = {}, set(), []
    for stem in stems:
        st = B.read_stamp(folder / B.stamp_name(stem, STEP))
        sha = st["want"]["input_sha256"]
        npz = f"{stem}.npz"
        if (st["step"] != STEP or st["unit"] != stem or st["record"]["dirty"]
                or st["want"] != {**lineage, "shard": stem, "input_sha256": sha}
                or list(st["files"]) != [npz] or sha in seen):
            raise B.ChainError("foreign, stale or duplicate stamp")
        seen.add(sha)
        stamps[stem] = st
    for stem, st in stamps.items():
        npz = f"{stem}.npz"
        testlock.require_open(npz)
        hist, meta = B.load_npz_bytes(B.read_verified(folder / npz, st["files"][npz]))
        if meta != st["want"] or {k: a.shape for k, a in hist.items()} != S.SHAPES:
            raise B.ChainError("histograms do not match stamp or format")
        files.append(hist)
    report = B.clean_json({**S.judge(files, frozen), "lineage": lineage,
                           "stamps_sha256": B.stamps_set_sha(stamps)})
    dest = "confirm-judge.json" if frozen is not None else "judge.json"
    J.write_json_atomic(Path(out) / dest, report)
    for band, d in report["bands"].items():
        print(band, d["model"]["estimator"] if d["model"] else "no model")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="S2P1 visit errors")
    ap.add_argument("cmd", choices=("select", "run", "judge", "confirm-judge"))
    ap.add_argument("--strata", "--draw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=("measure", "confirm"))
    ap.add_argument("--shards", type=Path)
    ap.add_argument("--cut-cells", type=Path, default=J.DEFAULT_CUTS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--selection", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "select":
            lists(a.strata, a.out, write=True)
        elif a.cmd == "run":
            if not a.set or not a.shards:
                ap.error("run requires --set and --shards")
            m = run(a.set, a.shards, a.out, a.strata, a.cut_cells, a.selection,
                    workers=a.workers, threads=a.threads)
            return 0 if B.ok(m) else 1
        else:
            if a.set or (a.cmd == "confirm-judge") != bool(a.selection):
                raise B.ChainError("judge takes no set or selection, confirm-judge needs --selection")
            judge(a.out, a.strata, a.cut_cells, a.selection)
    except (ValueError, KeyError, TypeError, OSError, B.ChainError, J.CutListError) as exc:
        print(f"S2P1 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
