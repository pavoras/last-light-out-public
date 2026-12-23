"""S2P2 simulated visit errors. Supply --strata draw.csv and --out DIR to every command.

  fit            --s2p1 DIR (the S2P1 --out); writes the lists and params.json
  run            --set measure|confirm --shards DIR [--selection F]
  judge          writes experiments/S2P2/selection.json; commit it before the confirmation
  confirm-judge  --selection F

The confirmation uses the --out of the measurement and only that selection file. The lock
file written beside it allows one confirmation; commit the lock too, and never delete it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2p1 as P  # noqa: E402

STEP = "S2P2"
FORMAT = "llo-s2p2/2"
SELECTION = ROOT / "experiments" / "S2P2" / "selection.json"
LOCK = "confirm.lock"
ENTRY = B.entry_of("s2p2.py", "s2p1.py")


def compute(job):
    """One fresh worker, loading as in s2p1.compute."""
    import pyarrow as pa
    from lastlightout import f3, s2p2, testlock, vproduct as VP
    testlock.require_open(job["path"])
    w = job["want"]
    pa.set_cpu_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
    cfg = VP.load_config(P.CONFIG)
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
    for name in ("phot_ccd_proc_flags", "xp_ccd_info_flags"):
        flags = pa.array(VP._or_list(table, name))
        table = table.set_column(table.column_names.index(name), name, flags)
    rows = VP.extract_rows(table)
    del table
    seed = int(hashlib.sha256(job["unit"].encode()).hexdigest()[:16], 16)
    make = s2p2.frozen_array if w["set"] == "confirm" else s2p2.param_array
    hist, dev = s2p2.file_histograms(rows, cfg, make(job["params"]), job["cut_cells"], seed=seed)
    VP.save_npz_det(B.new_tmp(job, f"{job['unit']}.npz"), hist, w)
    return {"counts": {**counts, **dev}}


def read_stamps(folder, names, step, lineage):
    """The stamps of exactly these files, checked as in s2p1.judge."""
    stems = [Path(name).stem for name in names]
    suffix = B.stamp_name("*", step)
    if ({p.name for p in folder.glob("*.npz")} != {f"{s}.npz" for s in stems}
            or {p.name for p in folder.glob(suffix)} != {B.stamp_name(s, step) for s in stems}):
        raise B.ChainError("missing or unexpected outputs")
    stamps, seen = {}, set()
    for stem in stems:
        st = B.read_stamp(folder / B.stamp_name(stem, step))
        sha = st["want"]["input_sha256"]
        if (st["step"] != step or st["unit"] != stem or st["record"]["dirty"]
                or st["want"] != {**lineage, "shard": stem, "input_sha256": sha}
                or list(st["files"]) != [f"{stem}.npz"] or sha in seen):
            raise B.ChainError("foreign, stale or duplicate stamp")
        seen.add(sha)
        stamps[stem] = st
    return stamps


def read_histograms(folder, stamps, shapes):
    from lastlightout import testlock
    for stem, st in stamps.items():
        npz = f"{stem}.npz"
        testlock.require_open(npz)
        hist, meta = B.load_npz_bytes(B.read_verified(folder / npz, st["files"][npz]))
        if meta != st["want"] or {k: a.shape for k, a in hist.items()} != shapes:
            raise B.ChainError("histograms do not match stamp or format")
        yield hist


def base_context(out, strata, cut_cells, write=False):
    names, hashes = P.lists(strata, out, write=write)
    git = B.git_state(ENTRY)
    if git["dirty"]:
        raise B.ChainError("commit the current code first")
    cuts, cut_sha = J.load_cut_cells(cut_cells)
    return names, git, cuts, {"format": FORMAT, "list_sha256": hashes,
                              "code_sha256": git["code_sha256"],
                              "config_sha256": B.config_sha(P.CONFIG), "cut_cells_sha256": cut_sha}


def fit(s2p1_out, out, strata, cut_cells=J.DEFAULT_CUTS):
    from lastlightout import s2p1 as S, s2p2
    names, _, _, old, _ = P.context("measure", s2p1_out, strata, cut_cells, None)
    lineage = base_context(out, strata, cut_cells, write=True)[3]
    folder = Path(s2p1_out) / "measure"
    stamps = read_stamps(folder, names, P.STEP, old)
    data = (Path(s2p1_out) / "judge.json").read_bytes()
    report = json.loads(data)
    if report["lineage"] != old or report["stamps_sha256"] != B.stamps_set_sha(stamps):
        raise B.ChainError("S2P1 judge.json does not belong to these files")
    # n = 1, median, r = 0; the copy frees the other histograms of the file
    single = [h["visit_z"][1:, :, 0, 2, 0].copy() for h in read_histograms(folder, stamps, S.SHAPES)]
    doc = B.clean_json({"lineage": lineage, "s2p1_code_sha256": old["code_sha256"],
                        "s2p1_stamps_sha256": report["stamps_sha256"],
                        "s2p1_judge_sha256": hashlib.sha256(data).hexdigest(),
                        "s2p1_inputs": {k: st["want"]["input_sha256"] for k, st in stamps.items()},
                        "bands": s2p2.fit(single, report)})
    J.write_json_atomic(Path(out) / "params.json", doc)
    return doc


def context(out, strata, cut_cells):
    """Names, git state, cut cells, lineage of the measurement, and params.json."""
    names, git, cuts, base = base_context(out, strata, cut_cells)
    data = (Path(out) / "params.json").read_bytes()
    doc = json.loads(data)
    if doc["lineage"] != base or set(doc["s2p1_inputs"]) != {Path(n).stem for n in names["measure"]}:
        raise B.ChainError("foreign or stale params.json")
    lineage = {**base, "set": "measure", "params_sha256": hashlib.sha256(data).hexdigest()}
    return names, git, cuts, lineage, doc


def check_input(set_, stem, sha, inputs):
    """Measurement shards are those of S2P1; confirmation shards are none of them."""
    if (inputs[stem] != sha) if set_ == "measure" else (sha in inputs.values()):
        raise B.ChainError(f"{stem} is not the {set_} shard it should be")


def load(set_, out, names, lineage, inputs):
    from lastlightout import s2p2
    folder = Path(out) / set_
    stamps = read_stamps(folder, names[set_], STEP, lineage)
    for stem, st in stamps.items():
        check_input(set_, stem, st["want"]["input_sha256"], inputs)
    shapes = s2p2.shapes(1) if set_ == "confirm" else s2p2.shapes()
    return stamps, list(read_histograms(folder, stamps, shapes))


def finish(report, lineage, stamps):
    return B.clean_json({**report, "lineage": lineage, "stamps_sha256": B.stamps_set_sha(stamps)})


def measured_selection(out, names, lineage, doc):
    from lastlightout import s2p2
    stamps, files = load("measure", out, names, lineage, doc["s2p1_inputs"])
    return finish(s2p2.select(files, doc["bands"]), lineage, stamps)


def confirm_context(selection, out, names, lineage, doc):
    """The frozen models and the lineage of the confirmation, once the committed selection is
    shown to follow from the measurement outputs."""
    from lastlightout import s2p2
    if selection is None or Path(selection).resolve() != SELECTION.resolve():
        raise B.ChainError(f"the confirmation requires --selection {SELECTION}")
    data = P.committed_bytes(SELECTION)
    chosen = json.loads(data)
    if chosen["lineage"] != lineage:
        raise B.ChainError("foreign or stale selection")
    frozen = {b: d["model"] for b, d in chosen["bands"].items()}
    s2p2.check_frozen(frozen)
    if chosen != measured_selection(out, names, lineage, doc):
        raise B.ChainError("selection does not follow from the measurement outputs")
    return frozen, {**lineage, "set": "confirm", "selection_sha256": hashlib.sha256(data).hexdigest()}


def confirm_lock(out, lineage, create=False):
    """One confirmation: the lock binds selection, confirmation list and --out."""
    lock = SELECTION.with_name(LOCK)
    want = {"selection_sha256": lineage["selection_sha256"],
            "confirm_list_sha256": lineage["list_sha256"]["confirm"],
            "out": os.path.normcase(str(Path(out).resolve()))}
    if (Path(out) / "confirm-judge.json").exists():
        raise B.ChainError("confirmation has already been judged")
    if create:
        try:
            with open(lock, "x", encoding="utf-8") as f:
                json.dump(want, f, indent=1)
        except FileExistsError:
            pass
    if not lock.is_file() or json.loads(lock.read_text(encoding="utf-8")) != want:
        raise B.ChainError("no confirmation lock, or it belongs to another selection or --out")
    try:
        P.committed_bytes(lock)        # any other checkout must see that the files are used
    except B.ChainError:
        raise B.ChainError(f"commit and push {lock.name}, then start again") from None


def has_record(path, name):
    """The download record names this shard; P.find_shard has then compared its sha256."""
    rec = Path(path).parent / "result.json"
    return rec.is_file() and name in json.loads(rec.read_text(encoding="utf-8"))["files"]


def run(set_, shards, out, strata, cut_cells=J.DEFAULT_CUTS, selection=None, **runner):
    names, git, cuts, lineage, doc = context(out, strata, cut_cells)
    params = doc["bands"]
    if set_ == "confirm":
        params, lineage = confirm_context(selection, out, names, lineage, doc)
        confirm_lock(out, lineage, create=True)
    elif selection is not None:
        raise B.ChainError("--selection is for the confirmation only")
    units, seen = [], set()
    for name in names[set_]:
        stem = Path(name).stem
        path, sha = P.find_shard(shards, name)
        check_input(set_, stem, sha, doc["s2p1_inputs"])
        if not has_record(path, name):
            raise B.ChainError(f"{name} has no entry in result.json")
        if sha in seen:
            raise B.ChainError("duplicate shard content")
        seen.add(sha)
        units.append({"name": stem, "stamp": B.stamp_name(stem, STEP),
                      "want": {**lineage, "shard": stem, "input_sha256": sha},
                      "job": {"compute": ("s2p2", "compute"), "code_entry": ENTRY, "path": path,
                              "params": params, "cut_cells": cuts.get(name, [])}})
    return B.run_units(STEP, units, Path(out) / set_, git=git, count_keys=P.COUNT_KEYS, **runner)


def judge(out, strata, cut_cells=J.DEFAULT_CUTS):
    names, _, _, lineage, doc = context(out, strata, cut_cells)
    if SELECTION.with_name(LOCK).exists():
        raise B.ChainError("the confirmation has started, the selection is fixed")
    report = measured_selection(out, names, lineage, doc)
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    J.write_json_atomic(SELECTION, report)
    return show(report)


def confirm_judge(out, strata, cut_cells=J.DEFAULT_CUTS, selection=None):
    from lastlightout import s2p2
    names, _, _, lineage, doc = context(out, strata, cut_cells)
    frozen, lineage = confirm_context(selection, out, names, lineage, doc)
    confirm_lock(out, lineage)
    stamps, files = load("confirm", out, names, lineage, doc["s2p1_inputs"])
    report = finish(s2p2.confirm(files, frozen), lineage, stamps)
    J.write_json_atomic(Path(out) / "confirm-judge.json", report)
    return show(report)


def show(report):
    for band, d in report["bands"].items():
        print(band, "model for " + ", ".join(d["model"]["ranges"]) if d["model"] else "no model")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="S2P2 simulated visit errors")
    ap.add_argument("cmd", choices=("fit", "run", "judge", "confirm-judge"))
    ap.add_argument("--strata", "--draw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--s2p1", type=Path)
    ap.add_argument("--set", choices=("measure", "confirm"))
    ap.add_argument("--shards", type=Path)
    ap.add_argument("--cut-cells", type=Path, default=J.DEFAULT_CUTS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--selection", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "fit":
            if not a.s2p1:
                ap.error("fit requires --s2p1")
            fit(a.s2p1, a.out, a.strata, a.cut_cells)
        elif a.cmd == "run":
            if not a.set or not a.shards:
                ap.error("run requires --set and --shards")
            m = run(a.set, a.shards, a.out, a.strata, a.cut_cells, a.selection,
                    workers=a.workers, threads=a.threads)
            return 0 if B.ok(m) else 1
        elif a.set or (a.cmd == "confirm-judge") != bool(a.selection):
            raise B.ChainError("judge takes no set or selection, confirm-judge needs --selection")
        elif a.cmd == "judge":
            judge(a.out, a.strata, a.cut_cells)
        else:
            confirm_judge(a.out, a.strata, a.cut_cells, a.selection)
    except (ValueError, KeyError, TypeError, OSError, B.ChainError, J.CutListError) as exc:
        print(f"S2P2 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
