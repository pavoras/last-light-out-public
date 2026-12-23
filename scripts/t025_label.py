"""T025: the colour label with the typical error of the band (second form of T023) on a fresh draw.

    py scripts/t025_label.py draw | neighbours | extract --chain DIR | run

The code of T023 is used as it is; new are the seed, the stars left out (those of T016 and all drawn for T023) and
the folders. ``run`` plants box and fast fall and writes the shares of the second form and of the shared epochs.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import t023_labels as L  # noqa: E402
from t023_labels import B, J, Q, W, X, Y, sample  # noqa: E402

OUT23, SETTINGS23, CHOSEN23, CELLS23 = L.DEFAULT_OUT, L.load_config(), L.chosen, L.cells
OUT, RESULT = OUT23.parent / "T025", ROOT / "experiments" / "T025"
OWN = ("seed", "experiment", "description", "_notes")
WRITTEN = ("colour_typical_grey", "colour_typical_dust", "colour_typical_jump", "shared_level", "no_band_visit", "no_bound")


def ids23():
    return sample.table(OUT23 / "drawn.parquet", total=True, columns=["source_id"]).column("source_id").to_numpy()


def chosen(d, used, cfg):
    return CHOSEN23(d, np.union1d(used, ids23()), cfg)


def cells(cfg, c16):
    return [c for c in CELLS23(cfg, c16) if c[0] in W.SHAPES]


def setup():
    L.STEP, L.FORMAT, L.CONFIG = "T025", "llo-t025/1", RESULT / "config.json"
    L.ENTRY = B.entry_of("t025_label.py", *(Path(p).name for p in L.ENTRY))
    L.chosen, L.cells = chosen, cells
    cfg = L.load_config()
    if {k: v for k, v in cfg.items() if k not in OWN} != {k: v for k, v in SETTINGS23.items() if k not in OWN} \
            or cfg["seed"] == SETTINGS23["seed"]:
        raise B.ChainError("settings differ from T023, or the same seed")


def verdict(rows, cfg):
    k = L.conditions(rows, cfg)
    return {"colour_on_grey_and_dust": k["review_formula_on_grey_and_dust"], "colour_on_jumps": k["review_formula_on_jumps"],
            "colour_label_explains_a_star": k["colour_label_with_review_formula"], "shared_epochs_judged_in_t023": k["shared_epochs"]}


def run(out, result, *, allow_dirty=False, log=print):
    git, cfg = L.start(out, allow_dirty)
    c16, tcfg = X.load_config(), Q.load_config()
    A = X.load_hosts(X.DEFAULT_OUT, X.DEFAULT_RESULT, c16)
    ids = X.read_sample(X.DEFAULT_OUT)[1].column("source_id").to_numpy()
    curves = {b: a["curve"] for b, a in Y.bands_of(Y.DEFAULT_OUT, A, ids, Y.load_config(), c16)[0].items()}
    H = L.hosts(out, A)
    if H["rows"].source_id.isin(ids23()).any():
        raise B.ChainError("a star of T023")
    bands, refs = L.bands_of(out, H, curves)
    log(f"stars: {len(H['rows'])}")
    C, first = L.plant(H, bands, refs, cfg, c16, tcfg, log), H["first"]
    rows = L.table(C, first, W.resample(first.size, first.size, c16["bootstrap"], cfg["seed"]), cfg, c16)
    X.write_csv([r for r in rows if r["label"] in WRITTEN], result / "labels.csv", (
        "share of the recovered dims (at most one faint visit outside the run) that get the label; low, high: 95 % from the bootstrap over hosts",
        "colour_typical: second form of T023; _grey, _dust, _jump: kind of dim. shared_level: any shared visit"))
    J.write_json_atomic(result / "summary.json", B.clean_json({
        "code_sha256": git["code_sha256"], "config_sha256": hashlib.sha256(B.canonical(cfg)).hexdigest(),
        "neighbour_cut": sample.doc(Path(out) / "cut.json", total=True), "hosts": len(H["rows"]),
        "hosts_by_g": np.histogram(H["rows"].g, [14.5, 16, 17, 18, 19])[0].tolist(), "conditions": verdict(rows, cfg)}))
    log("complete")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("draw", "neighbours", "extract", "run"))
    ap.add_argument("--chain", type=Path, help="extract: root of run 3 of T005")
    a = ap.parse_args(argv)
    if a.cmd == "extract" and a.chain is None:
        ap.error("extract needs --chain")
    if sys.platform == "win32":                     # low priority
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)

    def log(s):
        print(s, flush=True)
    try:
        setup()
        {"draw": lambda: L.draw(L.TABLE, OUT, log=log), "neighbours": lambda: L.neighbours(OUT, log=log),
         "extract": lambda: L.extract(a.chain, OUT, log=log), "run": lambda: run(OUT, RESULT, log=log)}[a.cmd]()
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, B.ChainError, B.J.DirtyTreeError) as exc:
        print(f"T025 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
