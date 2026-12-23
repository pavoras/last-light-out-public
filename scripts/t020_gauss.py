"""T020: completeness of the run statistic for the Gaussian dim of the published search.

    py scripts/t020_gauss.py [--t016 DIR] [--result DIR]

Hosts are the population stars of T016. A dim is recovered at a level if the described run reaches
it with at most ``max_faint_out`` faint visits outside the run, at any measured depth and duration,
the new median G is in the range of the search and the star has no run at that level without the
dim. The run must overlap a box or fast fall, as in T016. A Gaussian has no end, so every run
counts; ``run_beside_width`` is the share of its recovered dims whose run lies outside the full width.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import t016 as W  # noqa: E402

CONFIG = ROOT / "experiments" / "T020" / "config.json"
ENTRY = B.entry_of("t020_gauss.py", *(Path(p).name for p in X.ENTRY))
SHAPES = {"gaussian": W.GAUSSIAN, **{s: i for i, s in enumerate(W.SHAPES)}}
CONVENTIONS = ("centre_in_span", "width_in_span")
COUNTS = ("with_rule", "without_rule", "run_beside_width")      # last axis of ``hits``


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def spans(off, t):
    """First and last visit of every host."""
    return np.array([(t[a:b].min(), t[a:b].max()) for a, b in zip(off, off[1:])])


def centres(seed, sid, span, n_widths, n):
    """(hosts, widths, n): one uniform centre in each of n equal parts of the span."""
    out = np.empty((len(sid), n_widths, n))
    for i, s in enumerate(np.asarray(sid).tolist()):
        key = hashlib.sha256(f"{seed}:centres:{s}".encode()).digest()
        u = np.random.default_rng(int.from_bytes(key[:16], "big")).random((n_widths, n))
        out[i] = span[i, 0] + (np.arange(n) + u) / n * (span[i, 1] - span[i, 0])
    return out


def quiet_sunlike(rows, off, g, cfg):
    q = cfg["quiet_sunlike"]
    scatter = np.array([1.4826 * np.median(np.abs(g[a:b] - np.median(g[a:b]))) for a, b in zip(off, off[1:])])
    return rows.bp_rp.between(*q["bp_rp"]).to_numpy() & (scatter <= q["max_scatter_mag"])


def cells(cfg):
    return [(s, w, m) for s in SHAPES for w in cfg["full_widths_d"] for m in cfg["depths_mag"]]


def count(H, cfg, c16, tcfg, log=print):
    """``trials`` (host, cell, convention), ``hits`` (.., level, COUNTS), ``before`` (host, level)."""
    off, series, rule = H["off"], [H["series"][k] for k in X.SERIES], H["rule"]
    med, sid, lev = H["rows"].g.to_numpy(), H["rows"].source_id.to_numpy(), np.array(c16["levels"])
    span, n, nh, meta = spans(off, series[0]), cfg["centres"], len(sid), cells(cfg)
    centre = centres(cfg["seed"], sid, span, len(cfg["full_widths_d"]), n)
    before = W.runs(off, *series, H["table"], tcfg, rule, c16["k_min"])[0][:, None] >= lev
    C = {"trials": np.zeros((nh, len(meta), 2)), "hits": np.zeros((nh, len(meta), 2, lev.size, len(COUNTS))), "before": before}
    host = np.repeat(np.arange(nh), n)
    for c, (shape, w, m) in enumerate(meta):
        s = centre[:, cfg["full_widths_d"].index(w)].ravel() - w / 2
        inside = np.stack([np.ones(s.size, bool), (s >= span[host, 0]) & (s + w <= span[host, 1])], 1)
        for a in range(0, s.size, W.BATCH):
            q = slice(a, a + W.BATCH)
            h, one = host[q], np.ones(host[q].size)
            r = W.described(*W.plant(off, *series, med, H["table"], W.EDGES, h, s[q], w * one, m * one, SHAPES[shape],
                                     *H["curve"], c16["outlier_widths"]), H["table"], tcfg, rule, c16["k_min"])[0]
            touch = (r["t_first"] <= s[q] + w) & (r["t_last"] >= s[q])
            seen = (r["median"] >= tcfg["g_min"]) & (r["median"] < tcfg["g_max"]) & (touch | (shape == "gaussian"))
            hit = (r["L"][:, None] >= lev) & ~before[h] & seen[:, None]
            kept = hit & (r["n_faint_out"] <= cfg["max_faint_out"])[:, None]
            hit = np.stack([kept, hit, kept & ~touch[:, None]], -1)
            np.add.at(C["trials"], (h, c), inside[q])
            np.add.at(C["hits"], (h, c), hit[:, None] & inside[q][:, :, None, None])
        if (c + 1) % len(cfg["depths_mag"]) == 0:
            log(f"{shape} {w:g} d")
    return C


def table(C, sets, weights, cfg, c16):
    rows = []
    for name, h in sets.items():
        T = np.broadcast_to(C["trials"][h][..., None, None], C["hits"][h].shape)
        val, lo, hi, _ = W.ratio(C["hits"][h], T, weights[:, h], c16["confidence"])
        for (c, (shape, w, m)), x, l in ((a, x, l) for a in enumerate(cells(cfg)) for x in range(2) for l in range(len(c16["levels"]))):
            v = val[c, x, l]
            rows.append({"shape": shape, "full_width_d": w, "depth_mag": m, "host_set": name, "hosts": int(h.sum()),
                         "convention": CONVENTIONS[x], "level": c16["levels"][l], "dims": int(C["trials"][h][:, c, x].sum()),
                         "share": v[0], "low": lo[c, x, l, 0], "high": hi[c, x, l, 0], "share_without_rule": v[1],
                         "run_beside_width": v[2] / v[0] if v[0] else 0.0})
    return rows


def limits(rows, cfg, conf):
    """Upper limits in stars per million for the cells of ``limit_width_d``; low and high from the
    interval of the completeness."""
    out, count95 = [], {k: W.upper_limit(k, [1.0], conf) for k in cfg["stars_left"]}
    for r in rows:
        if r["full_width_d"] == cfg["limit_width_d"] and r["depth_mag"] in cfg["limit_depths_mag"]:
            out.append({**{k: r[k] for k in ("shape", "depth_mag", "host_set", "convention", "level", "share", "low", "high")},
                        "limit_per_million": {f"{n:g} million stars": {
                            str(k): dict(zip(("limit", "low", "high"), (c / (n * r[q]) if r[q] else None for q in ("share", "high", "low"))))
                            for k, c in count95.items()} for n in cfg["stars_million"]}})
    return count95, out


def run(t016, result, *, allow_dirty=False, log=print):
    result, git = Path(result), B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, "T020")
    cfg, c16, tcfg = load_config(), X.load_config(), Q.load_config()
    H = X.load_hosts(t016, X.DEFAULT_RESULT, c16)
    first = H["first"]
    quiet = first & quiet_sunlike(H["rows"], H["off"], H["series"]["g"], cfg)
    if quiet.sum() != cfg["quiet_sunlike_hosts"]:
        raise B.ChainError(f"{quiet.sum()} quiet sun-like hosts, not the number of T017")
    C = count(H, cfg, c16, tcfg, log)
    weights = W.resample(H["doc"]["sources"], first.size, c16["bootstrap"], c16["seed"])
    sets = {"population": first, "quiet_sunlike": quiet}
    rows = table(C, sets, weights, cfg, c16)
    count95, lim = limits(rows, cfg, c16["confidence"])
    result.mkdir(parents=True, exist_ok=True)
    X.write_csv(rows, result / "completeness.csv", (
        X.NOTE, f"share: recovered with at most {cfg['max_faint_out']} faint visit outside the run; low, high: 95 % from the bootstrap over hosts",
        "centre_in_span: centre uniform between first and last visit of the star; width_in_span: those of them whose full width lies in between",
        "run_beside_width: share of the recovered dims whose run does not touch the full width (Gaussian only)"))
    J.write_json_atomic(result / "summary.json", B.clean_json({
        "_note": X.NOTE, "code_sha256": git["code_sha256"], "config_sha256": hashlib.sha256(B.canonical(cfg)).hexdigest(),
        "t016_config_sha256": X.config_sha(), "sample_sha256": H["doc"]["sample_sha256"],
        "hosts": {k: int(m.sum()) for k, m in sets.items()},
        "hosts_selected_without_dim": {k: dict(zip(map(str, c16["levels"]), C["before"][m].sum(0).tolist())) for k, m in sets.items()},
        "poisson_95": count95, "limits": lim}))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--t016", type=Path, default=X.DEFAULT_OUT)
    ap.add_argument("--result", type=Path, default=CONFIG.parent)
    a = ap.parse_args(argv)
    try:
        run(a.t016, a.result, log=lambda s: print(s, flush=True))
    except (ValueError, KeyError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"T020 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
