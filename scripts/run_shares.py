"""Shares of simulated stars selected by the run statistic, per shape and noise.

Writes ``experiments/S3/run_shares.json``. Simulated series only: visit times uniform over the
mission, Gaussian noise of the predicted size, one shape per case.

    py scripts/run_shares.py [--out FILE]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lastlightout import runstat as R  # noqa: E402

SIM = {"stars": 4000, "visits": 42, "mission_d": 2000.0, "noise_mag": [0.01, 0.02], "seed": 7}
T_END = SIM["mission_d"]


def flat(t, rng):
    return 0 * t


def outliers(t, rng):
    return 0.3 * (rng.random(t.shape) < 0.02)


def box(depth, days):
    """A box that begins and ends inside the mission."""
    def shape(t, rng):
        start = rng.uniform(0, T_END - days, (len(t), 1))
        return depth * ((t >= start) & (t <= start + days))
    return shape


def step(depth, sign):
    """A permanent change between 10 and 90 % of the mission; ``sign`` +1 to the faint state."""
    def shape(t, rng):
        return depth * (sign * (t - T_END * rng.uniform(0.1, 0.9, (len(t), 1))) > 0)
    return shape


def fade(depth):
    return lambda t, rng: depth * t / T_END


def eclipses(depth, duty):
    """Periods of 1 to 30 d, log-uniform."""
    def shape(t, rng):
        period = np.exp(rng.uniform(0, math.log(30), (len(t), 1)))
        return depth * ((t / period + rng.random((len(t), 1))) % 1 < duty)
    return shape


def sinus(amplitude, period):
    return lambda t, rng: amplitude * np.sin(2 * np.pi * (t / period + rng.random((len(t), 1))))


SHAPES = {
    "flat": flat,
    "2 % outliers, 0.3 mag": outliers,
    **{f"dim {a} mag, {d} d": box(a, d) for a in (0.1, 0.2, 0.3) for d in (300, 600, 1200)},
    "step to faint, 0.3 mag": step(0.3, 1),
    "step to bright, 0.3 mag": step(0.3, -1),
    **{f"brightening 0.3 mag, {d} d": box(-0.3, d) for d in (300, 600, 1200)},
    "linear fade, 0.2 mag": fade(0.2),
    "linear fade, 0.5 mag": fade(0.5),
    "eclipses 0.3 mag, duty 10 %": eclipses(0.3, 0.1),
    **{f"sinus 0.1 mag, {d} d": sinus(0.1, d) for d in (300, 700, 1200, 2500, 5000)},
}


def shares(name, noise, rule):
    """Per k_min: share of selected stars with <= 1 and with >= 2 faint visits outside."""
    rng = np.random.default_rng([SIM["seed"], list(SHAPES).index(name), round(noise * 1e4)])
    n, nv = SIM["stars"], SIM["visits"]
    t = np.sort(rng.uniform(0, T_END, (n, nv)), axis=1)
    x = 16 + rng.normal(0, noise, (n, nv)) + SHAPES[name](t, rng)
    F, I, _, _ = R.run_statistic(np.arange(n + 1) * nv, t.ravel(), x.ravel(),
                                 np.full(n * nv, noise), rule)
    sel = np.isfinite(F[:, :, 0])
    few = I[:, :, R.I_NAMES.index("n_faint_out")] < 2
    return {f"k{k}": {"outside_le1": round(float(np.mean(sel[:, c] & few[:, c])), 5),
                      "outside_ge2": round(float(np.mean(sel[:, c] & ~few[:, c])), 5)}
            for c, k in enumerate(rule.k_min)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "S3", "run_shares.json"))
    args = ap.parse_args()
    rule = R.load_rule()
    with open(R.CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)["run"]
    table = {name: {f"{noise * 1000:.0f} mmag": shares(name, noise, rule)
                    for noise in SIM["noise_mag"]} for name in SHAPES}
    out = {"description": "Simulated series: share of stars with a run (L >= l_min), split by the "
                          "number of faint visits outside the run; shapes in "
                          "scripts/run_shares.py",
           "simulation": SIM, "rule": {k: v for k, v in cfg.items() if not k.startswith("_")},
           "shares": table}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
