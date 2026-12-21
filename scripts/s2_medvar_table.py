"""Write experiments/S2/medvar_table.json: v(n) = n Var(median of n iid N(0,1)), the
finite-n variance factor of median baselines, made once by simulation (fixed seed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lastlightout.s2noise import simulate_medvar  # noqa: E402

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "experiments" / "S2" / "medvar_table.json"
    d = simulate_medvar()
    out.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} (n = {d['n'][0]}..{d['n'][-1]}); v(5) = {d['v'][4]}, v(200) = {d['v'][-1]}")
