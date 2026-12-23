"""Range of source ids of every file of the 10 % sample, from the footer index (no data file is opened).

    py scripts/s1x_ranges.py --index F:/LastLightOut/index/index.parquet

Writes experiments/S1X/ranges.csv (path, sid_min, sid_max, role; sorted by sid_min). Stops if
the ranges of any two files of the archive overlap: only then does an id name one file.
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lastlightout import testlock  # noqa: E402

INDEX_SHA = "cbeef83c07f0217ecd34080fcc66e845ce12ce99d3695ae7685158eab6317cd5"
OUT = ROOT / "experiments" / "S1X" / "ranges.csv"


def table(index, roles) -> str:
    """CSV text; ``index``: rows (path, sid_min, sid_max) of the whole archive."""
    rows = sorted(index, key=lambda r: r[1])
    if any(a > b for _, a, b in rows) or any(x[2] >= y[1] for x, y in zip(rows, rows[1:])):
        raise SystemExit("ranges of two files overlap")
    role = dict(roles)
    out = [(p, a, b, role.pop(p)) for p, a, b in rows if p in role]
    if role:
        raise SystemExit(f"{len(role)} files of the sample are not in the index")
    return "path,sid_min,sid_max,role\n" + "".join(f"{p},{a},{b},{r}\n" for p, a, b, r in out)


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    a = ap.parse_args()
    if hashlib.sha256(a.index.read_bytes()).hexdigest() != INDEX_SHA:
        raise SystemExit("another index")
    t = pq.read_table(a.index, columns=["path", "sid_min", "sid_max", "stats_ok"])
    if not all(t["stats_ok"].to_pylist()):
        raise SystemExit("a file without id statistics")
    text = table(zip(*(t[c].to_pylist() for c in ("path", "sid_min", "sid_max"))), testlock.roles().values())
    OUT.write_bytes(text.encode("ascii"))
    print(f"{t.num_rows} files, disjoint; {text.count(chr(10)) - 1} written, sha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
