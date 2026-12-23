"""Visit series (V files) of the open files of the extension, with the settings frozen on S1.

    py scripts/extension_series.py --m1 DIR --out ROOT [--results DIR] [--cut-cells FILE] [--only STEM] [--partial]
                                   [--workers 1] [--threads 1] [--min-free-gb 4]

The computation is step J2 (``s2_j2.compute``), unchanged; only the list of files, the list of cut cells and the
place of the stamps differ. M1 of S1 (``--m1``, checked against the configuration) is copied to ROOT/m1, the
series go to ROOT/j2: ROOT is then the ``--chain`` of ``population_table.py``. Files are taken by their role:
only open ones; test files are never listed and are refused before a byte is read. Every reduced file must have
the sha256 of its record. ``--partial``: go on although some open files are not there yet; the same command later
adds them. Files that are complete are not computed again.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2_j2 as J2  # noqa: E402
from lastlightout import testlock  # noqa: E402

CONFIG = ROOT / "experiments" / "S5" / "config.json"
FILES = ROOT / "experiments" / "S1X" / "files.txt"
CUTS = Path("F:/LastLightOut/s1x/cut_cells.csv")
ENTRY = B.entry_of(J2.SCRIPT)


def frozen(m1, out, cfg):
    """(stamp of M1, path of the settings) of the copy in ``out``."""
    if B.m1_lineage(m1)[0]["content_sha256"] != cfg["m1_sha256"]:
        raise B.ChainError("the settings are not those frozen on S1")
    if not (out / "m1").is_dir():
        tmp = B.tmp_path(out / "m1")
        shutil.copytree(m1, tmp)
        tmp.replace(out / "m1")
    st, path = B.m1_lineage(out / "m1")
    if st["content_sha256"] != cfg["m1_sha256"]:
        raise B.ChainError("the settings are not those frozen on S1")
    return st, path


def run(results, m1, out, cut_cells, *, only=None, partial=False, cfg=None, allow_dirty=False, log=print, **runner):
    # not at the top: the worker processes import this file, and must not load compiled code before their cache is set
    import population_table as Y
    cfg, out = cfg or Y.load_config(CONFIG), Path(out)
    Y.Q.outside_repo(out)
    if only is not None:
        testlock.require_open(only)
        if testlock.role(only) != "open":
            raise B.ChainError("--only names no open file of the extension")
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, "J2")
    cuts, cuts_sha = J.load_cut_cells(cut_cells)
    if cuts_sha != cfg["cut_cells_sha256"]:
        raise B.ChainError("the list of cut cells is not that of the draw")
    out.mkdir(parents=True, exist_ok=True)
    st, path = frozen(Path(m1), out, cfg)
    found, rep = J.discover(results, FILES, partial or only is not None)
    found = [s for s in found if testlock.role(s["name"]) == "open" and only in (None, Path(s["name"]).stem)]
    if not found:
        raise B.ChainError("no file")
    units = [{"name": stem, "stamp": B.stamp_name(stem, "J2"),
              "want": {"format": J2.FORMAT, "code_sha256": git["code_sha256"], "m1_sha256": st["content_sha256"],
                       "config_sha256": st["frozen_config_sha256"], "cut_cells_sha256": cuts_sha,
                       "input_sha256": s["expected_sha256"], "shard": stem},
              "job": {"compute": ("s2_j2", "compute"), "code_entry": ENTRY, "path": s["path"], "config": str(path),
                      "cut_cells": cuts.get(s["name"], [])}}
             for s in found for stem in [Path(s["name"]).stem]]
    return B.run_units("J2", units, out / "j2", git=git, log=log, count_keys=J2.COUNT_KEYS,
                       manifest_extra={"m1_sha256": st["content_sha256"], "input_set": rep}, **runner)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Visit series of the open files of the extension")
    ap.add_argument("--results", type=Path, default=J.DEFAULT_RESULTS)
    ap.add_argument("--m1", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cut-cells", type=Path, default=CUTS)
    ap.add_argument("--only")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    a = ap.parse_args(argv)
    try:
        m = run(a.results, a.m1, a.out, a.cut_cells, only=a.only, partial=a.partial, workers=a.workers,
                threads=a.threads, min_free_gb=a.min_free_gb)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"J2 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
