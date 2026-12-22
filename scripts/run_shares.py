"""Shares of simulated stars selected by the run statistic, per shape and noise.

Writes ``experiments/S3/run_shares.json``. Simulated series only: visit times uniform over the
mission, Gaussian noise of the predicted size (unless the case says otherwise), one shape per
case. Dims are boxes that begin and end inside the mission. A dim is valid for k_min if it
holds at least k_min visits, leaves enough visits outside and has n_side of them on each side;
for dims the shares are also given among the valid ones.

    py scripts/run_shares.py [--out FILE]
"""
import argparse
import json
import math
import os
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lastlightout import runstat as R  # noqa: E402

SIM = {"stars": 4000, "visits": 42, "mission_d": 2000.0, "noise_mag": [0.01, 0.02],
       "noise_mag_steps": [0.01, 0.02, 0.03], "imprecise_factor": 5.0,
       "seed": 7}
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
    **{f"step to {side}, {a} mag": step(a, sign) for side, sign in (("faint", 1), ("bright", -1))
       for a in (0.1, 0.15, 0.2, 0.3)},
    **{f"brightening 0.3 mag, {d} d": box(-0.3, d) for d in (300, 600, 1200)},
    "linear fade, 0.2 mag": fade(0.2),
    "linear fade, 0.5 mag": fade(0.5),
    "eclipses 0.3 mag, duty 10 %": eclipses(0.3, 0.1),
    **{f"sinus 0.1 mag, {d} d": sinus(0.1, d) for d in (300, 700, 1200, 2500, 5000)},
}
# imprecise: share of visits with SIM["imprecise_factor"] times the error; normal: share of the visits inside
# the dim at the normal level; scatter: true scatter over predicted error
VARIANTS = {"": {}, ", 5 % imprecise visits": {"imprecise": 0.05},
            ", 10 % imprecise visits": {"imprecise": 0.1},
            ", 10 % of inner visits normal": {"normal": 0.1},
            ", scatter 2 x error": {"scatter": 2.0}}
DIMS = {f"dim {a} mag, {d} d{v}": (a, d, par) for v, par in VARIANTS.items()
        for a in ((0.1, 0.2, 0.3) if not par else (0.2, 0.3)) for d in (300, 600, 1200)}
CASES = [*SHAPES, *DIMS]


def noises(name):
    return SIM["noise_mag_steps" if name.startswith("step") else "noise_mag"]


def simulate(name, noise):
    """Times, magnitudes and predicted errors (stars, visits); mask of the visits inside the
    dim, None for other shapes."""
    rng = np.random.default_rng([SIM["seed"], zlib.crc32(name.encode()), round(noise * 1e4)])
    shape = (SIM["stars"], SIM["visits"])
    t = np.sort(rng.uniform(0, T_END, shape), axis=1)
    p = np.full(shape, noise)
    if name in SHAPES:
        return t, 16 + rng.normal(0, noise, shape) + SHAPES[name](t, rng), p, None
    depth, days, par = DIMS[name]
    inside = box(1.0, days)(t, rng) > 0
    p[rng.random(shape) < par.get("imprecise", 0.0)] *= SIM["imprecise_factor"]
    y = depth * (inside & (rng.random(shape) >= par.get("normal", 0.0)))
    return t, 16 + y + p * par.get("scatter", 1.0) * rng.standard_normal(shape), p, inside


def valid_dims(inside, k, rule):
    nv = inside.shape[1]
    m = inside.sum(1)
    left = inside.argmax(1)
    right = inside[:, ::-1].argmax(1)
    return ((m >= k) & (np.minimum(left, right) >= rule.n_side)
            & (nv - m >= max(rule.min_outside, rule.min_outside_frac * nv)))


def shares(name, noise, rule):
    """Per k_min: share of selected stars with <= 1 and with >= 2 faint visits outside."""
    t, x, p, inside = simulate(name, noise)
    n, nv = t.shape
    F, I, _, _ = R.run_statistic(np.arange(n + 1) * nv, t.ravel(), x.ravel(), p.ravel(), rule)
    sel = np.isfinite(F[:, :, 0])
    few = I[:, :, R.I_NAMES.index("n_faint_out")] < 2
    out = {}
    for c, k in enumerate(rule.k_min):
        parts = {"outside_le1": sel[:, c] & few[:, c], "outside_ge2": sel[:, c] & ~few[:, c]}
        row = {key: round(float(np.mean(a)), 5) for key, a in parts.items()}
        if inside is not None:
            ok = valid_dims(inside, k, rule)
            row["valid"] = round(float(np.mean(ok)), 5)
            row.update({"valid_" + key: round(float(np.mean(a[ok])), 5)
                        for key, a in parts.items()})
        out[f"k{k}"] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "S3", "run_shares.json"))
    args = ap.parse_args()
    rule = R.load_rule()
    with open(R.CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)["run"]
    table = {name: {f"{noise * 1000:.0f} mmag": shares(name, noise, rule)
                    for noise in noises(name)} for name in CASES}
    out = {"description": "Simulated series: share of stars with a run (L >= l_min), split by the "
                          "number of faint visits outside the run, for dims also among the valid "
                          "ones; definitions in "
                          "scripts/run_shares.py",
           "simulation": SIM, "rule": {k: v for k, v in cfg.items() if not k.startswith("_")},
           "shares": table}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
