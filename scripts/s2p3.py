"""S2P3 whole-visit deviations in BP and RP. Supply --strata draw.csv and --out DIR always.

  fit            --s2p2 DIR (the S2P2 --out); writes confirm.txt (third files) and params.json
  run            --set measure|confirm --shards DIR [--selection F]
  judge          writes experiments/S2P3/selection.json; commit it before the confirmation
  confirm-judge  --selection F

P and k come from the committed S2P2 selection. The confirmation works as in s2p2.py: only
that selection file, one --out, and confirm.lock beside it, committed and never deleted.
confirm-judge ends it with done.json beside the lock: commit that file too.
"""
from __future__ import annotations

import argparse
import csv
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
import s2p2 as D2  # noqa: E402

STEP = "S2P3"
FORMAT = "llo-s2p3/1"
SELECTION = ROOT / "experiments" / "S2P3" / "selection.json"
LOCK, DONE = "confirm.lock", "done.json"
ENTRY = B.entry_of("s2p3.py", "s2p2.py", "s2p1.py")


def compute(job):
    """One fresh worker, loading as in s2p2.compute."""
    import pyarrow as pa
    from lastlightout import f3, s2p3, testlock, vproduct as VP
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
    make = s2p3.frozen_array if w["set"] == "confirm" else s2p3.param_array
    hist, dev = s2p3.file_histograms(rows, cfg, make(job["params"]), job["cut_cells"], seed=seed)
    VP.save_npz_det(B.new_tmp(job, f"{job['unit']}.npz"), hist, w)
    return {"counts": {**counts, **dev}}


def lists(strata):
    """File names: measure (S2P1), used (confirmation of S2P2), confirm (third files)."""
    from lastlightout import s2p1, s2p3
    with open(strata, newline="", encoding="utf-8") as f:
        rows = [(r["path"], r["stratum"]) for r in csv.DictReader(f)]
    names = dict(zip(("measure", "used"), s2p1.select_files(rows)), confirm=s2p3.third_files(rows))
    hashes = {k: hashlib.sha256("".join(f"{n}\n" for n in v).encode("ascii")).hexdigest()
              for k, v in names.items()}
    if hashes != {"measure": s2p1.LIST_SHA256["measure"], "used": s2p1.LIST_SHA256["confirm"],
                  "confirm": s2p3.CONFIRM_SHA256}:
        raise B.ChainError("a list differs from the plan")
    return names, hashes


def base_context(strata, cut_cells):
    names, hashes = lists(strata)
    git = B.git_state(ENTRY)
    if git["dirty"]:
        raise B.ChainError("commit the current code first")
    cuts, cut_sha = J.load_cut_cells(cut_cells)
    return names, git, cuts, {"format": FORMAT, "list_sha256": hashes,
                              "code_sha256": git["code_sha256"],
                              "config_sha256": B.config_sha(P.CONFIG), "cut_cells_sha256": cut_sha}


def derive(s2p2_out, names, lineage):
    """params.json: P, k and the input hashes of S2P2, checked against its two committed results."""
    from lastlightout import s2p3
    data = P.committed_bytes(D2.SELECTION)
    chosen = json.loads(data)
    confirmed = json.loads(P.committed_bytes(D2.SELECTION.with_name("confirmation.json")))
    raw = (Path(s2p2_out) / "params.json").read_bytes()
    stamps = D2.read_stamps(Path(s2p2_out) / "confirm", names["used"], D2.STEP, confirmed["lineage"])
    sha = hashlib.sha256(data).hexdigest()
    if (confirmed["lineage"]["selection_sha256"] != sha
            or chosen["lineage"]["params_sha256"] != hashlib.sha256(raw).hexdigest()
            or confirmed["stamps_sha256"] != B.stamps_set_sha(stamps)):
        raise B.ChainError("S2P2 outputs do not belong to the committed results")
    return {"lineage": lineage, "s2p2_out": str(s2p2_out), "s2p2_selection_sha256": sha,
            "inputs": {"measure": json.loads(raw)["s2p1_inputs"],
                       "used": {k: st["want"]["input_sha256"] for k, st in stamps.items()}},
            "bands": {b: {g: {k: r["parameters"][k] for k in ("p", "k")}
                          for g, r in chosen["bands"][b]["ranges"].items() if "parameters" in r}
                      for b in s2p3.BANDS}}


def fit(s2p2_out, out, strata, cut_cells=J.DEFAULT_CUTS):
    names, _, _, lineage = base_context(strata, cut_cells)
    doc = derive(Path(s2p2_out).resolve(), names, lineage)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "confirm.txt").write_bytes("".join(f"{n}\n" for n in names["confirm"]).encode("ascii"))
    J.write_json_atomic(Path(out) / "params.json", doc)
    return doc


def context(out, strata, cut_cells):
    """Names, git state, cut cells, lineage of the measurement, and params.json, derived again."""
    names, git, cuts, base = base_context(strata, cut_cells)
    data = (Path(out) / "params.json").read_bytes()
    doc = json.loads(data)
    if doc["lineage"] != base or doc != derive(doc["s2p2_out"], names, base):
        raise B.ChainError("foreign, stale or edited params.json")
    return names, git, cuts, {**base, "set": "measure",
                              "params_sha256": hashlib.sha256(data).hexdigest()}, doc


def check_input(set_, stem, sha, doc):
    """Measurement shards are those of S2P1; confirmation shards were in no earlier step."""
    D2.check_input(set_, stem, sha, {**doc["inputs"]["used"], **doc["inputs"]["measure"]})


def load(set_, out, names, lineage, doc):
    from lastlightout import s2p3
    folder = Path(out) / set_
    stamps = D2.read_stamps(folder, names[set_], STEP, lineage)
    for stem, st in stamps.items():
        check_input(set_, stem, st["want"]["input_sha256"], doc)
    shapes = s2p3.shapes(1) if set_ == "confirm" else s2p3.shapes()
    return stamps, list(D2.read_histograms(folder, stamps, shapes))


def measured_selection(out, names, lineage, doc):
    from lastlightout import s2p3
    stamps, files = load("measure", out, names, lineage, doc)
    return D2.finish(s2p3.select(files, doc["bands"]), lineage, stamps)


def confirm_context(selection, out, names, lineage, doc):
    """The frozen models and the lineage of the confirmation, once the committed selection is
    shown to follow from the measurement outputs."""
    from lastlightout import s2p3
    if selection is None or Path(selection).resolve() != SELECTION.resolve():
        raise B.ChainError(f"the confirmation requires --selection {SELECTION}")
    data = P.committed_bytes(SELECTION)
    chosen = json.loads(data)
    if chosen["lineage"] != lineage:
        raise B.ChainError("foreign or stale selection")
    frozen = {b: d["model"] for b, d in chosen["bands"].items()}
    s2p3.check_frozen(frozen)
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


def refuse_if_done():
    if SELECTION.with_name(DONE).exists():
        raise B.ChainError("the confirmation is complete")


def run(set_, shards, out, strata, cut_cells=J.DEFAULT_CUTS, selection=None, **runner):
    refuse_if_done()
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
        check_input(set_, stem, sha, doc)
        if not D2.has_record(path, name):
            raise B.ChainError(f"{name} has no entry in result.json")
        if sha in seen:
            raise B.ChainError("duplicate shard content")
        seen.add(sha)
        units.append({"name": stem, "stamp": B.stamp_name(stem, STEP),
                      "want": {**lineage, "shard": stem, "input_sha256": sha},
                      "job": {"compute": ("s2p3", "compute"), "code_entry": ENTRY, "path": path,
                              "params": params, "cut_cells": cuts.get(name, [])}})
    return B.run_units(STEP, units, Path(out) / set_, git=git, count_keys=P.COUNT_KEYS, **runner)


def judge(out, strata, cut_cells=J.DEFAULT_CUTS):
    names, _, _, lineage, doc = context(out, strata, cut_cells)
    if SELECTION.with_name(LOCK).exists():
        raise B.ChainError("the confirmation has started, the selection is fixed")
    report = measured_selection(out, names, lineage, doc)
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    J.write_json_atomic(SELECTION, report)
    return D2.show(report)


def confirm_judge(out, strata, cut_cells=J.DEFAULT_CUTS, selection=None):
    from lastlightout import s2p3
    refuse_if_done()
    names, _, _, lineage, doc = context(out, strata, cut_cells)
    frozen, lineage = confirm_context(selection, out, names, lineage, doc)
    confirm_lock(out, lineage)
    stamps, files = load("confirm", out, names, lineage, doc)
    report = D2.finish(s2p3.confirm(files, frozen), lineage, stamps)
    result = Path(out) / "confirm-judge.json"
    J.write_json_atomic(result, report)
    J.write_json_atomic(SELECTION.with_name(DONE), {"confirm_judge_sha256": J.sha256_file(result)})
    print(f"commit and push {DONE}")
    return D2.show(report)


def main(argv=None):
    ap = argparse.ArgumentParser(description="S2P3 whole-visit deviations")
    ap.add_argument("cmd", choices=("fit", "run", "judge", "confirm-judge"))
    ap.add_argument("--strata", "--draw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--s2p2", type=Path)
    ap.add_argument("--set", choices=("measure", "confirm"))
    ap.add_argument("--shards", type=Path)
    ap.add_argument("--cut-cells", type=Path, default=J.DEFAULT_CUTS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--selection", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "fit":
            if not a.s2p2:
                ap.error("fit requires --s2p2")
            fit(a.s2p2, a.out, a.strata, a.cut_cells)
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
        print(f"S2P3 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
