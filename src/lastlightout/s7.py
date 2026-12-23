"""Step 7: rules for the labels of selected stars. Settings: ``experiments/S7/labels.json``.

Series are those of ``t016.described`` for one star: (offsets, t, x, p), with the described run.
Times in days (barycentric, since J2010.0), depths in mag, positive when fainter.
"""
from __future__ import annotations

import hashlib

import numpy as np
from numba import njit
from scipy import stats

EXPLAINED = ("active", "eclipsing", "young", "cataclysmic", "be", "long_period", "shared_epochs", "jump_in_g", "scan_angle")
NOT = "_not_explaining"                       # an explaining label that applies but does not account for the run (D016, D017)
SILENT = tuple(n + NOT for n in ("active", "shared_epochs"))        # listed, without a part in the verdict
UNDECIDABLE = ("no_colour", "angle_not_covered")


def verdict(labels):
    """"explained", "undecidable" or "unexplained"; an explained label goes first. ``labels``: names that apply."""
    labels = set(labels) - set(SILENT)
    unknown = labels - set(EXPLAINED) - set(UNDECIDABLE)
    if unknown:
        raise ValueError(f"unknown labels {sorted(unknown)}")
    if labels & set(EXPLAINED):
        return "explained"
    return "undecidable" if labels else "unexplained"


def away(t, first, last, margin):
    """Visits more than ``margin`` days before or after the run."""
    return (t < first - margin) | (t > last + margin)


# ------------------------------------------------------------------ period
@njit(cache=True, error_model="numpy")
def _box(t, r, w, group, f0, df, nf, bins, width, least):
    """(score, frequency) of the best box in phase that holds visits of ``least`` groups or more."""
    best, at = 0.0, np.nan
    W, S = np.empty(bins), np.empty(bins)
    total = w.sum()
    k = np.empty(t.size, np.int64)
    for i in range(nf):
        f = f0 + i * df
        W[:], S[:] = 0.0, 0.0
        for v in range(t.size):
            u = t[v] * f
            k[v] = min(int((u - np.floor(u)) * bins), bins - 1)
            W[k[v]] += w[v]
            S[k[v]] += w[v] * r[v]
        for b in range(bins):
            sw = ss = 0.0
            for q in range(width):
                j = (b + q) % bins
                sw += W[j]
                ss += S[j]
                if not (0.0 < sw < total and ss > 0.0):
                    continue
                z = ss / np.sqrt(sw * (1.0 - sw / total))
                if z > best:
                    n, last = 0, -1
                    for v in range(t.size):
                        if (k[v] - b) % bins <= q and group[v] != last:
                            n, last = n + 1, group[v]
                    if n >= least:
                        best, at = z, f
    return best, at


def period(t, d, e, sid, cfg):
    """Box search on visits outside the run: dict with period (d), score, share (of the orders that reach the
    score, the real one included) and found. None with too few visits. ``d``: depth, ``e``: its error."""
    if t.size < cfg["min_visits"]:
        return None
    w = 1.0 / e**2
    r = d - (w * d).sum() / w.sum()
    group = np.r_[0, np.cumsum(np.diff(t) > cfg["gap_d"])]
    lo, hi = 1 / cfg["period_d"][1], 1 / cfg["period_d"][0]
    df = cfg["step"] / (t[-1] - t[0])
    args = (lo, df, int((hi - lo) / df) + 1, cfg["bins"], cfg["max_width"], cfg["min_groups"])
    t0 = t - t[0]
    best, f = _box(t0, r, w, group, *args)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{cfg['seed']}:{sid}".encode()).digest()[:8], "big"))
    blocks, n, done = np.split(np.arange(t.size), np.flatnonzero(np.diff(group)) + 1), 1, 1
    while done <= cfg["orders"] and n <= cfg["max_share"] * (cfg["orders"] + 1):      # else the label is excluded
        done += 1
        q = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        n += _box(t0, r[q], w[q], group, *args)[0] >= best
    share = n / done
    return {"period_d": 1 / f if np.isfinite(f) else None, "score": best, "share": share,
            "found": bool(np.isfinite(f) and n <= cfg["max_share"] * (cfg["orders"] + 1))}


# ------------------------------------------------------------------ scan angle
def match_angles(t, t_angle, angle, match_d):
    """Angle of the transit nearest in time to every visit; NaN if none within ``match_d``."""
    out = np.full(t.size, np.nan)
    ok = np.isfinite(t_angle) & np.isfinite(angle)
    if ok.any():
        order = np.argsort(t_angle[ok])
        ta, a = t_angle[ok][order], angle[ok][order]
        k = np.clip(np.searchsorted(ta, t), 1, ta.size - 1) if ta.size > 1 else np.zeros(t.size, np.int64)
        if ta.size > 1:
            k = np.where(np.abs(ta[k - 1] - t) <= np.abs(ta[k] - t), k - 1, k)
        near = np.abs(ta[k] - t) <= match_d
        out[near] = a[k[near]]
    return out


def terms(angle):
    a = np.radians(angle)
    return np.stack([np.ones(a.size), np.cos(2 * a), np.sin(2 * a), np.cos(4 * a), np.sin(4 * a)], 1)


def scan_angle(d, e, inside, angle, depth, cfg):
    """dict with covered, effect, share of the depth the model predicts and p of the F test. ``d``: depth below the
    level outside the run, ``inside``: visits of the run, first to last faint visit."""
    has = np.isfinite(angle)
    o, i = has & ~inside, has & inside
    out = {"known_in_run": int(i.sum()), "visits_in_run": int(inside.sum()), "known_outside": int(o.sum()),
           "share": None, "p": None, "covered": False, "effect": False}
    if o.sum() < cfg["min_outside"] or not i.any():
        return out
    gap = np.abs((angle[i][:, None] - angle[o] + 90) % 180 - 90)
    good = (gap <= cfg["near_deg"]).sum(1) >= cfg["min_near"]
    out["covered"] = bool(good.sum() >= cfg["min_known"] * inside.sum())
    if not out["covered"]:
        return out
    A, y = terms(angle[o]) / e[o][:, None], d[o] / e[o]
    c, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < A.shape[1]:
        return {**out, "covered": False}
    one = A[:, 0]
    chi0, chi1 = ((y - one * (one @ y) / (one @ one)) ** 2).sum(), ((y - A @ c) ** 2).sum()
    free = o.sum() - A.shape[1]
    out["p"] = float(stats.f.sf((chi0 - chi1) / 4 / (chi1 / free), 4, free)) if chi1 > 0 else 0.0
    # c[0] and the level are both estimates of the normal level: the prediction is relative to the mean outside
    normal = (one @ y) / (one @ one)
    out["share"] = float(np.median(terms(angle[i][good]) @ c - normal) / depth)
    out["effect"] = bool(out["share"] >= cfg["min_share"] and out["p"] <= cfg["max_p"])
    return out


# ------------------------------------------------------------------ inspection
JUDGEMENTS = ("smooth change", "jump", "flat", "undecidable")
ARTEFACT = ("jump", "flat")


def combine(a, b):
    """Common judgement of two judges: the same if equal; "jump or flat" if both see an artefact of another kind;
    else "undecidable"."""
    if a == b:
        return a
    return "jump or flat" if a in ARTEFACT and b in ARTEFACT else "undecidable"


def purity(judgements, conf=0.95):
    """Share of smooth changes among the judged stars with its exact interval."""
    n = sum(j != "undecidable" for j in judgements)
    k = sum(j == "smooth change" for j in judgements)
    a = (1 - conf) / 2
    return {"judged": n, "undecidable": len(judgements) - n, "smooth": k, "artefacts": n - k, "purity": k / n if n else None,
            "low": float(stats.beta.ppf(a, k, n - k + 1)) if k else 0.0,
            "high": float(stats.beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0}


def end_point(p, least=5):
    """True if the condition of the plan ends the project: ``least`` judged stars or more, more than half artefacts."""
    return p["judged"] >= least and 2 * p["artefacts"] > p["judged"]
