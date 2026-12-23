"""T019: price of two rules on the described run, in planted dims of T016 and in selected stars.

    py scripts/t019_rules.py [--t016 DIR] [--t015 DIR] [--result DIR]

Rule 1: at most N faint visits outside the run. Rule 2: no longer gap than max_gap_d between
consecutive faint visits of the run. Both use the labels of the run statistic (``n_faint_out``,
``max_gap``), whose run is described at l_min, whatever the level of the selection.

The planted dims are those of T016; the recovered ones without a rule must equal the counts of
T016 host by host and its completeness.csv, or nothing is written. Convention ``centre_inside``:
the dims of ``all_starts`` whose centre lies in the data window.

Dims lost by rule 1 are split by two properties: ``host``, the star has more than N faint visits
without a dim; ``dim``, a visit within the planted dim is one of the faint visits outside the run.

Faint visit of a star without a dim: fainter than its median by faint_mag or more and by l_min
or more predicted errors, widened by the scatter factor of the star (1 at least).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
from lastlightout import holdout, runstat as RS, sample, t016 as W  # noqa: E402

CONFIG = ROOT / "experiments" / "T019" / "config.json"
ENTRY = B.entry_of("t019_rules.py", *(Path(p).name for p in X.ENTRY))
CONVENTIONS = (*W.CONVENTIONS, "centre_inside")
LOSS = ("host_only", "host_and_dim", "dim_only", "neither")
SET = "ruwe_below"


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def rules(n_faint_out, max_gap, cfg):
    """{name: mask of the runs that pass}."""
    out = {f"R1_max{n}": n_faint_out <= n for n in cfg["max_faint_out"]}
    out["R2"] = max_gap <= cfg["max_gap_d"]
    main = f"R1_max{cfg['max_faint_out_main']}"
    out[f"{main}+R2"] = out[main] & out["R2"]
    return out


@njit(cache=True, error_model="numpy")
def outside_visits(o, t, x, p, level, s, first, last, start, end, l_min, normal, faint_mag):
    """(faint visits outside the described run, those of them within start..end) per series;
    the first one repeats ``n_faint_out``. 0 without a run."""
    N = np.zeros((o.size - 1, 2), np.int64)
    for i in range(o.size - 1):
        if not np.isfinite(level[i]):
            continue
        a, b = o[i], o[i + 1]
        d = x[a:b] - level[i]
        w = s[i] * p[a:b]
        run = (t[a:b] >= first[i]) & (t[a:b] <= last[i])
        depth = np.median(d[run & (d >= faint_mag) & (d / w >= normal)])
        out = ~run & (normal * w <= depth) & (d >= faint_mag) & (d / w >= l_min)
        N[i, 0] = out.sum()
        N[i, 1] = (out & (t[a:b] >= start[i]) & (t[a:b] <= end[i])).sum()
    return N


def host_visits(off, vis, table, tcfg, rule, k_min):
    """Number of faint visits of every star without a dim."""
    o, _, x, p = W.described(off, *(vis[k] for k in X.SERIES), table, tcfg, rule, k_min)[1]
    n = np.empty(o.size - 1, np.int64)
    for i, (a, b) in enumerate(zip(o, o[1:])):
        d = x[a:b] - np.median(x[a:b])
        s = max(1.0, 1.4826 * np.median(np.abs(d) / p[a:b]) / RS._cn_of(rule.cn, b - a))
        n[i] = ((d >= rule.faint_mag) & (d / (s * p[a:b]) >= rule.l_min)).sum()
    return n


def picked(cfg, c16):
    return [i for i, c in enumerate(W.cells(c16)) if c["cell"] == "headline" or
            c["depth_mag"] == cfg["depth_mag"] and c["duration_d"] in cfg["durations_d"]]


def plant(H, own, pick, cfg, c16, tcfg):
    """Sums of weights per host: ``trials`` (host, cell, convention), ``hits`` (.., level),
    ``kept`` (.., level, rule), ``lost`` (.., level, N of rule 1, LOSS)."""
    sid, rule, lev = H["rows"].source_id.to_numpy(), H["rule"], np.array(c16["levels"])
    args = (H["off"], H["series"], H["rows"].g.to_numpy(), sid, H["curve"], H["table"], c16, tcfg, rule)
    before = W.runs(H["off"], *(H["series"][k] for k in X.SERIES), H["table"], tcfg, rule, c16["k_min"])[0][:, None] >= lev
    shape, win, allowed = (len(sid), len(pick), len(CONVENTIONS)), c16["data_window_d"], np.array(cfg["max_faint_out"])
    names = list(rules(np.zeros(1), np.zeros(1), cfg))
    C = {"trials": np.zeros(shape), "hits": np.zeros((*shape, lev.size)), "kept": np.zeros((*shape, lev.size, len(names))),
         "lost": np.zeros((*shape, lev.size, allowed.size, len(LOSS)))}
    for b in W.planted(*args, pick=pick):
        h, r, s, d, c = b["host"], b["run"], b["start"], b["duration"], pick.index(b["c"])
        n = outside_visits(*b["series"], r["level"], r["s"], r["t_first"], r["t_last"], s, s + d,
                           rule.l_min, rule.normal_level, rule.faint_mag)
        has = np.isfinite(r["L"])
        if not np.array_equal(n[has, 0], r["n_faint_out"][has]):
            raise ValueError("faint visits outside the run differ from those of the run statistic")
        hit = b["found"] & ~before[h] & b["seen"][:, None]
        keep = np.stack(list(rules(r["n_faint_out"], r["max_gap"], cfg).values()), -1)
        host, dim = own[h][:, None] > allowed, np.broadcast_to(n[:, 1:] > 0, (h.size, allowed.size))
        why = np.stack([host & ~dim, host & dim, ~host & dim, ~host & ~dim], -1) & (n[:, :1] > allowed)[:, :, None]
        centre = b["use"][0] & (s + d / 2 >= win[0]) & (s + d / 2 <= win[1])
        for x, u in enumerate((*b["use"], centre)):
            i, w = (h[u], c, x), b["weight"][u]
            np.add.at(C["trials"], i, w)
            np.add.at(C["hits"], i, hit[u] * w[:, None])
            np.add.at(C["kept"], i, (hit[u][:, :, None] & keep[u][:, None]) * w[:, None, None])
            np.add.at(C["lost"], i, (hit[u][:, :, None, None] & why[u][:, None]) * w[:, None, None, None])
    return C, names


def check_t016(C, pick, first, t016, result16, c16):
    """The recovered dims without a rule are those of T016: host by host and in its csv."""
    done = json.loads((result16 / "inject.json").read_text(encoding="utf-8"))
    if done["host_counts_sha256"] != X.sha(t016 / "host_counts.npz") or done["lineage"]["t016_config_sha256"] != X.config_sha():
        raise B.ChainError("counts of T016 of another run or config")
    f, _ = sample.arrays(t016 / "host_counts.npz", total=True)
    same = np.array_equal(f["first"], first) and np.array_equal(f["trials"][:, pick], C["trials"][:, :, :2]) and \
        np.array_equal(f["hits"][..., 0][:, pick], C["hits"][:, :, :2])
    if not same:
        raise B.ChainError("the recovered dims differ from those of T016")
    d = pd.read_csv(result16 / "completeness.csv", comment="#", dtype=str)
    d = d[(d.hosts_set == SET) & (d.group == "all")]
    d = d.set_index([d.level.astype(float), d["shape"], d.cell, d.depth_mag.astype(float).fillna(0),
                     d.duration_d.astype(float).fillna(0), d.convention]).selected
    n, meta = 0, W.cells(c16)
    share = C["hits"][first].sum(0) / C["trials"][first].sum(0)[..., None]
    for (i, c), x, (l, lev) in ((a, b, q) for a in enumerate(pick) for b in range(2) for q in enumerate(c16["levels"])):
        m = meta[c]
        key = (lev, m["shape"], m["cell"], *np.nan_to_num([m["depth_mag"], m["duration_d"]]), W.CONVENTIONS[x])
        if d.loc[key] != f"{share[i, x, l]:.5g}":
            raise B.ChainError("the completeness differs from completeness.csv of T016")
        n += 1
    return n


def table(C, names, pick, first, weights, cfg, c16):
    """One row per cell, convention, level and rule. kept: share of the recovered dims."""
    T, H, K = (C[k][first] for k in ("trials", "hits", "kept"))
    base = np.broadcast_to(H[..., None], K.shape)
    kept, lo, hi, _ = W.ratio(K, base, weights[:, first], c16["confidence"])
    T, H, K, lost, meta, rows = T.sum(0), H.sum(0), K.sum(0), C["lost"][first].sum(0), W.cells(c16), []
    for i, x, l, r in np.ndindex(K.shape):
        m = meta[pick[i]]
        row = {"level": c16["levels"][l], **{k: m[k] for k in ("shape", "cell", "depth_mag", "duration_d")},
               "convention": CONVENTIONS[x], "rule": names[r], "recovered_without": H[i, x, l] / T[i, x],
               "recovered_with": K[i, x, l, r] / T[i, x], "lost_share": 1 - kept[i, x, l, r],
               "lost_low": 1 - hi[i, x, l, r], "lost_high": 1 - lo[i, x, l, r]}
        if r < len(cfg["max_faint_out"]):
            row.update({f"lost_{k}": v for k, v in zip(LOSS, lost[i, x, l, r] / H[i, x, l])})
        rows.append(row)
    return rows


def stars_left(d, cfg, c16):
    """Selected population stars of T015 per level, range and class, without and with the rules."""
    if holdout.is_held_out(d.source_id.to_numpy()).any():
        raise B.ChainError("held-out source")
    d = d[W.members(d, c16["population"])[0]]
    keep = {"no_rule": np.ones(len(d), bool), **rules(d.n_faint_out_k4, d.max_gap_k4, cfg)}
    rb = c16["right_bin"]
    right = d.depth_k4.between(*rb["depth_mag"], "left") & d.duration_k4.between(*rb["duration_d"], "left")
    out = {}
    for lev in c16["levels"]:
        for name, m in (("any depth and duration", right | True), ("measured in the headline bin", right)):
            m = m & (d.L_unshared_k4 >= lev)
            out[f"L>={lev:g}, {name}"] = {k: {"stars": int((m & q).sum()),
                                              "by_class": d.cls[m & q].value_counts().to_dict()} for k, q in keep.items()}
    return out


def run(t016, t015, result, result16=X.DEFAULT_RESULT, *, allow_dirty=False, log=print):
    t016, t015, result, result16 = map(Path, (t016, t015, result, result16))
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, "T019")
    cfg, c16, tcfg = load_config(), X.load_config(), Q.load_config()
    H = X.load_hosts(t016, result16, c16)
    first, pick = H["first"], picked(cfg, c16)
    own = host_visits(H["off"], H["series"], H["table"], tcfg, H["rule"], c16["k_min"])
    C, names = plant(H, own, pick, cfg, c16, tcfg)
    checked = check_t016(C, pick, first, t016, result16, c16)
    log(f"equal to T016: {len(first)} hosts, {checked} values of completeness.csv")
    weights = W.resample(H["doc"]["sources"], len(first), c16["bootstrap"], c16["seed"])
    rows = table(C, names, pick, first, weights, cfg, c16)
    top, hosts = cfg["host_top"], int(first.sum())
    count = np.bincount(np.minimum(own[first], top), minlength=top + 1)
    share = {}
    for i, k in enumerate(count.tolist()):
        lo, hi = W.binomial(k, hosts, c16["confidence"])
        share[f"{i}" if i < top else f">={top}"] = {"hosts": k, "share": k / hosts, "low": lo, "high": hi}
    look = t015 / "lookup.parquet"
    res = {"_note": "design only: the rules were chosen after a look at the selected development stars; vetoes not applied",
           "code_sha256": git["code_sha256"], "config_sha256": X.hashlib.sha256(B.canonical(cfg)).hexdigest(),
           "t016_config_sha256": X.config_sha(), "sample_sha256": H["doc"]["sample_sha256"], "t015_lookup_sha256": X.sha(look),
           "values_equal_to_t016": checked, "hosts": hosts, "faint_visits_of_hosts_without_dim": share,
           "selected_development_stars": stars_left(sample.table(look, total=True).to_pandas(), cfg, c16)}
    result.mkdir(exist_ok=True)
    X.write_csv(rows, result / "rules.csv", (
        "dims of T016 planted in the population stars with given RUWE; lost_share: of the dims recovered without a rule, "
        "interval from the bootstrap over hosts",
        f"R1_maxN: at most N faint visits outside the run; R2: no gap above {cfg['max_gap_d']:g} d between consecutive faint visits "
        "of the run",
        "lost_host_.. / .._dim: the star has more than N faint visits without a dim / a visit of the dim is a faint visit outside "
        "the run; shares of the dims recovered without a rule, their sum is lost_share"))
    J.write_json_atomic(result / "summary.json", B.clean_json(res))
    log(json.dumps(share, indent=1))
    return rows, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--t016", type=Path, default=X.DEFAULT_OUT)
    ap.add_argument("--t015", type=Path, default=X.DEFAULT_OUT.parent / "T015")
    ap.add_argument("--result", type=Path, default=CONFIG.parent)
    a = ap.parse_args(argv)
    try:
        run(a.t016, a.t015, a.result)
    except (ValueError, KeyError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"T019 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
