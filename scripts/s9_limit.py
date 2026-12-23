"""The final number: limit on the share of stars with a dim (``lastlightout.s9``).

    py scripts/s9_limit.py selected --group open --table DIR [--lock PATH]    numbers of selected stars, after run_search.py reveal
    py scripts/s9_limit.py limit --group open          rehearsal and end point 2 (experiments/S9/result_open.json)
    py scripts/s9_limit.py limit --group test          the final number (experiments/S9/result_test.json)
    py scripts/s9_limit.py coverage                    does the limit cover the true share (experiments/S9/coverage.json)

All inputs of ``limit`` are committed files with counts and completeness, named in experiments/S9/config.json; it reads no list of
stars and no light curve. ``selected`` counts the rows of DIR/survivors.parquet. A missing, uncommitted or changed file, one of other stars, or one that lacks a file of the group is refused.
With ``test`` the limit from open and test files together, not blind, is added if both were searched with the same settings.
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
SAME = ("search_settings", "completeness_settings")


def load(cfg, role, read):
    """(group, documents, sha256 by path) of one role."""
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
    return s9.group(role, doc["stars"], doc["selected"], doc["completeness"], values, cfg), doc, shas


def inspected(doc, selected):
    """(smooth changes, artefacts) among the selected stars of the open files, all of which must have been inspected."""
    p = doc["share_of_smooth_changes"]["survivor"]
    if doc["role"] != "open" or p["judged"] + p["undecidable"] != selected or p["smooth"] + p["artefacts"] != p["judged"]:
        raise ValueError("not the inspection of all selected stars of the open files")
    return p["smooth"], p["artefacts"]


def selected(table, role, lock=None):
    """Counts of the list that ``run_search.py reveal`` wrote, with the hashes of its population table and search."""
    import t016_forecast as X
    from lastlightout import s9, sample
    d = sample.table(table / "survivors.parquet", total=True, columns=["source_id", "ruwe_given"], lock=lock).to_pandas()
    if d.source_id.duplicated().any() or d.ruwe_given.dtype != bool:
        raise ValueError("not a list of selected stars")
    return {"format": "llo-selected/1", "role": role, "population_sha256": X.sha(table / "population.parquet"),
            "search_sha256": X.sha(table / "search.parquet"),
            "selected": dict(zip(s9.SETS.values(), (int(d.ruwe_given.sum()), len(d))))}


def result(cfg, role, read):
    from lastlightout import s9
    g, doc, shas = load(cfg, role, read)
    first = g
    if role == "test":
        first, other, more = load(cfg, "open", read)
        shas.update(more)
    judged = 0, 0
    if first["selected"]["missing_ruwe_allowed"]:
        path = cfg["inputs"]["purity"]
        data, shas[path] = read(ROOT / path, path)
        judged = inspected(json.loads(data), first["selected"]["missing_ruwe_allowed"])
    rows, worst = s9.limits(g, cfg)
    e = doc["expected"]["sets"]["all"]
    order = e["expected"], e["low"], e["high"] + e["others_high"]          # upper end with what the sampled stars can miss
    w = worst["share of stars"]["headline"]
    rate = s9.rate(g["selected"]["ruwe_given"], g["exposure"]["ruwe_given", w["shape"], s9.SHARE, "headline"], *judged,
                   cfg["least_purity"], cfg["confidence"])
    out = {"format": "llo-limit/1", "role": role, "blind": role == "test", "stars": g["stars"], "selected": g["selected"],
           "expected_from_order": dict(zip(("value", "low", "high"), order)),
           "more_than_order": s9.above_order(g["selected"]["ruwe_given"], order[2], cfg["confidence"]),
           "purity_open_files": s9.purity(*judged, cfg["confidence"]), "rate": rate, "weakest": worst, "limits": rows,
           "sentences": s9.sentences(g, worst, order, rate)}
    if role == "test":
        same = [doc["completeness"][k] == other["completeness"][k] for k in SAME]
        out["open_and_test_together"] = {"blind": False, "same_settings": all(same),
                                         "same_code": doc["completeness"]["code_sha256"] == other["completeness"]["code_sha256"]}
        if all(same):
            both = s9.together(first, g)
            out["open_and_test_together"].update(stars=both["stars"], selected=both["selected"], weakest=s9.limits(both, cfg)[1])
    return {**out, "inputs_sha256": shas}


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
    ap.add_argument("cmd", choices=("selected", "limit", "coverage"))
    ap.add_argument("--group", choices=("open", "test"))
    ap.add_argument("--table", type=Path)
    ap.add_argument("--lock", type=Path, help="committed lock of the test files, for selected --group test")
    a = ap.parse_args(argv)
    if a.cmd != "coverage" and not a.group or a.cmd == "selected" and a.table is None:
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
            out, path = result(cfg, a.group, R.committed), HERE / f"result_{a.group}.json"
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
