"""Write experiments/S2/cn_table.json: the small-sample correction c(n) of the S2 scatter
s = 1.4826 MAD(r) / c(n), made once by simulation (fixed seed) and then frozen."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lastlightout.s2noise import write_cn_table  # noqa: E402

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "experiments" / "S2" / "cn_table.json"
    d = write_cn_table(out)
    print(f"wrote {out} (n = {d['n'][0]}..{d['n'][-1]})")
