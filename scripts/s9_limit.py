"""The final number: limit on the share of stars with a dim (``lastlightout.s9``).

    py scripts/s9_limit.py selected --group open --table DIR [--lock PATH]    numbers of selected stars, after run_search.py reveal
    py scripts/s9_limit.py limit --group open          rehearsal and end point 2 (experiments/S9/result_open.json)
    py scripts/s9_limit.py limit --group test          the final number (experiments/S9/result_test.json)
    py scripts/s9_limit.py ending                      number of unexplained stars that ends the project (experiments/S9/ending.json)
    py scripts/s9_limit.py coverage                    does the limit cover the true share (experiments/S9/coverage.json)

All inputs of ``limit`` are committed files with counts and completeness, named in experiments/S9/config.json; it reads no list of
stars and no light curve. ``selected`` counts the rows of DIR/survivors.parquet. A missing, uncommitted or changed file, one
of other stars, or one that lacks a file of the group is refused.
With ``test`` everything that was fixed before the opening must be an input of the committed lock ``lock``, and the results on the test
files must carry its hash. If the lock names the file ``left_out``, {"file": "reason"}, the test files in it are not expected.
The result names them.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

HERE = ROOT / "experiments" / "S9"
CONFIG = HERE / "config.json"


def files_of(cfg, role, read, shas):
    """(number of files to expect, those left out, lock) of one role; for the test files by their lock."""
    from lastlightout import testlock
    if role != "test":
        return cfg["files"][role], {}, None
    data, sha = read(ROOT / cfg["lock"], cfg["lock"])
    shas[cfg["lock"]], held, out = sha, json.loads(data)["inputs"], {}
    if cfg["left_out"] in held:
        data, shas[cfg["left_out"]] = read(ROOT / cfg["left_out"], cfg["left_out"])
        out = json.loads(data)
        if not out or not all(isinstance(v, str) and v for v in out.values()) or {testlock.role(f) for f in out} != {"test"} \
                or len({testlock.file_of(f)[0] for f in out}) != len(out):
            raise ValueError("files left out: test files, each once and with a reason")
    return cfg["files"][role] - len(out), out, {"sha256": sha, "inputs": held}


def load(cfg, role, read, files=None):
    """(group, documents, sha256 by path) of one role. ``files``: number of files, default that of the configuration."""
    import pandas as pd
    from lastlightout import s9
    paths, shas, doc = cfg["inputs"][role], {}, {}
    for name, path in paths.items():
        data, shas[path] = read(ROOT / path, path)
        doc[name] = data if name == "bootstrap" else json.loads(data)
    if doc["completeness"]["bootstrap_sha256"] != shas[paths["bootstrap"]]:
        raise ValueError(f"{role}: bootstrap values of another completeness")
    if doc["expected"]["population_sha256"] != doc["stars"]["population_sha256"]:
        raise ValueError(f"{role}: expected number of another population table")
    values = pd.read_csv(io.BytesIO(doc["bootstrap"]), comment="#")
    return s9.group(role, cfg["files"][role] if files is None else files, doc["stars"], doc["selected"], doc["completeness"], values, cfg), doc, shas


def inspected(doc, selected):
    """(smooth changes, artefacts) among the selected stars of the open files with RUWE, for which the rate is given.
    All selected stars, those without RUWE included, must have been inspected."""
    for group, n in (("survivor", selected["missing_ruwe_allowed"]), ("survivor_with_ruwe", selected["ruwe_given"])):
        p = doc["share_of_smooth_changes"][group]
        if doc["role"] != "open" or p["judged"] + p["undecidable"] != n or p["smooth"] + p["artefacts"] != p["judged"]:
            raise ValueError("not the inspection of all selected stars of the open files")
    return p["smooth"], p["artefacts"]


def selected(table, role, lock=None):
    """Counts of the list that ``run_search.py reveal`` wrote, with the hashes of its population table and search."""
    import t016_forecast as X
    from lastlightout import s9, sample, testlock
    d = sample.table(table / "survivors.parquet", total=True, columns=["source_id", "ruwe_given"], lock=lock).to_pandas()
    if d.source_id.duplicated().any() or d.ruwe_given.dtype != bool:
        raise ValueError("not a list of selected stars")
    mark = {} if lock is None else {"lock_sha256": testlock.open_lock(lock).sha256}
    return {"format": "llo-selected/1", "role": role, **mark, "population_sha256": X.sha(table / "population.parquet"),
            "search_sha256": X.sha(table / "search.parquet"),
            "selected": dict(zip(s9.SETS.values(), (int(d.ruwe_given.sum()), len(d))))}


def order_of(expected, name):
    """(value, low, high) of one set of stars, the upper end with what the sampled stars can miss; None if it was not computed."""
    e = expected["sets"].get(name)
    return None if e is None else (e["expected"], e["low"], e["high"] + e["others_high"])


def result(cfg, role, read, config_sha=None):
    from lastlightout import s9
    held = {}
    files, left_out, lock = files_of(cfg, role, read, held)
    g, doc, shas = load(cfg, role, read, files)
    first, before = g, {}
    if role == "test":
        first, _, before = load(cfg, "open", read)
    judged = 0, 0
    if first["selected"]["missing_ruwe_allowed"]:
        path = cfg["inputs"]["purity"]
        data, before[path] = read(ROOT / path, path)
        judged = inspected(json.loads(data), first["selected"])
    if lock:
        fixed = {CONFIG.relative_to(ROOT).as_posix(): config_sha, **before, **{k: v for k, v in held.items() if k != cfg["lock"]}}
        if wrong := [k for k, v in fixed.items() if lock["inputs"].get(k) != v]:
            raise ValueError(f"not an input of the lock, or changed since: {', '.join(wrong)}")
        if {doc[k].get("lock_sha256") for k in ("stars", "expected", "selected")} != {lock["sha256"]}:
            raise ValueError("results of another lock, or of none")
    rows, worst = s9.limits(g, cfg)
    orders = {"ruwe_given": order_of(doc["expected"], "all"), "missing_ruwe_allowed": order_of(doc["expected"], "missing RUWE allowed")}
    above = s9.judged_by_order(g["selected"], orders, cfg["confidence"])
    w, rate = worst["share of stars"]["headline"], None
    if above["ruwe_given"]:
        rate = s9.rate(g["selected"]["ruwe_given"], g["exposure"]["ruwe_given", w["shape"], s9.SHARE, "headline"], *judged,
                       cfg["least_purity"], cfg["confidence"])
    head = {(r["hosts_set"], r["shape"], r["convention"]): r["recovered"] for r in doc["completeness"]["headline"]}
    gauss = {k: head["ruwe_given", k, s9.SHARE] for k in s9.SYMMETRIC}
    if not all(0 <= x <= 1 for x in gauss.values()):
        raise ValueError("no recovery of the symmetric dim")
    return {"format": "llo-limit/2", "role": role, "blind": role == "test", "files": files, "files_left_out": left_out,
            "stars": g["stars"], "selected": g["selected"],
            "expected_from_order": {k: o and dict(zip(("value", "low", "high"), o)) for k, o in orders.items()}, "more_than_order": above,
            "purity_open_files": s9.purity(*judged, cfg["confidence"]), "rate": rate, "recovery_symmetric": gauss, "weakest": worst,
            "limits": rows, "sentences": s9.sentences(g, worst, orders, above, gauss, rate, role == "test", list(left_out)),
            "inputs_sha256": {**held, **before, **shas}}


def ending(cfg, read):
    """End point 2: the number of unexplained stars that ends the project, from the stars of the open files, before their list is opened."""
    from lastlightout import s9
    path = cfg["inputs"]["open"]["stars"]
    data, sha = read(ROOT / path, path)
    d = json.loads(data)
    n = d["population"]["RUWE given"]
    if not d["applied"] or d["files"] != cfg["files"]["open"] or not isinstance(n, int) or n <= 0:
        raise ValueError("not the stars of all open files after the neighbour cut")
    return {"stars": n, "per_million": cfg["end_point_per_million"], "ends_at": s9.ending_number(n, cfg["end_point_per_million"]),
            "inputs_sha256": {path: sha}}


def coverage(cfg):
    """Smallest coverage per number of stars, completeness and its error."""
    from lastlightout import s9
    s = cfg["simulation"]
    share = np.geomspace(*s["share_per_million"], s["steps"]) / s9.MILLION
    rows = []
    for n in s["stars"]:
        for c in s["completeness"]:
            for sd in s["completeness_error"]:
                a, b = s9.coverage(share, n, c, sd, cfg)
                rows.append({"stars": n, "completeness": c, "error": sd, "least_coverage": float(a.min()), "mean_coverage": float(a.mean()),
                             "at_per_million": float(s9.MILLION * share[a.argmin()]), "least_coverage_without_averaging": float(b.min())})
    return {"share_per_million": s["share_per_million"], "least_coverage": min(r["least_coverage"] for r in rows), "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Limit on the share of stars with a dim")
    ap.add_argument("cmd", choices=("selected", "limit", "ending", "coverage"))
    ap.add_argument("--group", choices=("open", "test"))
    ap.add_argument("--table", type=Path)
    ap.add_argument("--lock", type=Path, help="committed lock of the test files, for selected --group test")
    a = ap.parse_args(argv)
    if a.cmd in ("selected", "limit") and not a.group or a.cmd == "selected" and a.table is None:
        ap.error("--group needed, for selected also --table")
    import run_search as R
    import s2_j1 as J
    from s2_batch import clean_json
    try:
        data, sha = R.committed(CONFIG, "configuration of step 9")
        cfg = json.loads(data)
        if a.cmd == "selected":
            out, path = selected(a.table, a.group, a.lock), ROOT / cfg["inputs"][a.group]["selected"]
        elif a.cmd == "limit":
            out, path = result(cfg, a.group, R.committed, sha), HERE / f"result_{a.group}.json"
        elif a.cmd == "ending":
            out, path = ending(cfg, R.committed), HERE / "ending.json"
        else:
            out, path = coverage(cfg), HERE / "coverage.json"
        out["config_sha256"] = sha
        path.parent.mkdir(exist_ok=True)
        J.write_json_atomic(path, clean_json(out))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"{a.cmd} refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n".join(out["sentences"]) if a.cmd == "limit" else json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
