"""M1 (S2S3_impl 1.3 and job table): merge the J1 outputs with ``s2_j1.merge_j1`` and
freeze the visit cap, the weighting and the softening fluxes in a frozen S2 config.

    py scripts/s2_m1.py [--results ...] [--j1 F:/LastLightOut/s2/j1] [--out F:/LastLightOut/s2/m1]
                        [--files-list ... | --no-files-check] [--partial] [--limit K]
                        [--cut-cells ... | --no-cut-cells] [--allow-dirty]

Inputs: the shard set of the S1 results (``s2_j1.discover``, same checks and ``--limit``
as J1) and, for each shard, its J1 output. The J1 output must be complete for the current
J1 code, config, cut list and the shard's sha256 (its ``want``), and its sha256 must be the
one a J1 manifest recorded; otherwise M1 refuses (counts by reason). The worker re-hashes
every J1 output from the bytes it merges.

Outputs in ``--out``: ``s2_config.frozen.json`` (the S2 config with ``visit_tmax_d``,
``weighting``, ``softening_flux`` and ``mask`` frozen, plus copies of its c(n) and v(n)
tables), ``j1_merged.npz`` (the merged J1 key spaces) and the stamp ``m1.m1.json`` with the
frozen values, the canonical hash of the frozen config (``frozen_config_sha256``, the hash
for the ledger), the shard list with input and J1 output hashes, the checks and the items
that need a decision. Rules (spec 1.3; parameters in experiments/S2/chain.json):
- mask: not frozen here. The J1 flag counts are provisional (unit noise model) and the
  control-event check needs data that does not exist yet; the config mask is kept and the
  candidate bits from the provisional counts are counted (needs decision).
- T_max: kept if the upper bound on the fraction of split visits outside the polar bands
  (visits lasting >= T_max - gap) is below 0.1 %; else the check fails.
- gap: the 2 d gap must fall in an empty stretch of the gap histogram in every band.
- weighting: a candidate must lower the rate of |z| > 5 visits by more than rate_gain_min
  at <= 5 % wider core (pooled over G bins). A gain setting of 1 keeps the default.
  Bias check |mean| < 0.1 per G bin.
- s_b: median quoted flux error of the J1 sample (dev, 20.5 < G < 21), per band.
M1 records failed checks in the stamp. The chain stops on them unless explicitly
continued for diagnostics with --continue-on-failed-checks.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
from lastlightout import sample, testlock  # noqa: E402

FORMAT = "llo-s2-m1/1"
SCRIPT = "s2_m1.py"
DEFAULT_OUT = B.DEFAULT_ROOT / "m1"
DEFAULT_J1 = J.DEFAULT_OUT
FROZEN_NAME = "s2_config.frozen.json"
MERGED_NAME = "j1_merged.npz"
COUNT_KEYS = ("shards", "dev_sources", "dev_visits", "dev_rows", "held_out_rows_dropped",
              "checks_failed", "needs_decision")


# ------------------------------------------------------------------ inputs
def j1_outputs(found: list[dict], j1_dir, want_base: dict, lock=None) -> list[dict]:
    """Shards with their verified J1 outputs (ChainError with counts by reason)."""
    j1_dir = Path(j1_dir)
    recorded: dict[str, set] = {}
    for mp in sorted(j1_dir.glob("manifest*.json")):
        try:
            for e in json.loads(mp.read_text(encoding="utf-8")).get("shards", []):
                if e.get("status") in ("done", "skipped_complete") and e.get("output_sha256"):
                    recorded.setdefault(e["name"], set()).add(e["output_sha256"])
        except (OSError, ValueError, AttributeError):
            continue
    out, bad = [], {}
    for s in found:
        stem = Path(s["name"]).stem
        o = j1_dir / J.output_name(s["name"])
        want = {**want_base, "input_sha256": s["expected_sha256"], "shard": stem}
        if J.output_meta_if_complete(o, want, lock) is None:
            bad["J1 output missing, incomplete or of other code/config/input"] = \
                bad.get("J1 output missing, incomplete or of other code/config/input", 0) + 1
            continue
        sha = J.retry_io(lambda: J.sha256_file(o))
        if sha not in recorded.get(s["name"], set()):
            bad["J1 output not recorded in a J1 manifest"] = \
                bad.get("J1 output not recorded in a J1 manifest", 0) + 1
            continue
        out.append({"name": s["name"], "input_sha256": s["expected_sha256"],
                    "j1_output": o.name, "j1_output_sha256": sha})
    if bad:
        raise B.ChainError(f"M1: {sum(bad.values())} of {len(found)} shards not usable ("
                           + "; ".join(f"{n}x {r}" for r, n in sorted(bad.items())) + ")")
    if not out:
        raise B.ChainError("M1: no shards")
    return out


# ------------------------------------------------------------------ rules
def freeze(merged: dict, raw: dict, cfg, cc: dict) -> dict:
    """Frozen values, checks and decisions from the merged J1 key spaces
    (``merged[space] = (arrays, meta)``). ``raw``: the S2 config as read; ``cfg``: loaded."""
    import numpy as np
    from lastlightout import s2noise as S2, vproduct as VP
    m = cc["m1"]
    h = cfg["hist"]
    checks, needs = {}, []
    frozen = {"mask": dict(raw["mask"])}

    # mask (provisional counts; no control events): candidates counted, not frozen
    fa, fm = merged["flags"]
    bits = S2.mask_bits_from_counts(fa["gid"], fa["flag_counts"], meta=fm, allow_provisional=True)
    words = S2.mask_words(bits, None)
    checks["mask"] = {"frozen": False, "candidate_bits_provisional": int(np.sum(bits)),
                      "control_checked": bool(words["control_checked"])}
    needs.append("mask: bits not frozen (J1 flag counts provisional under the unit model; "
                 "control events missing); config mask kept")

    # T_max
    tm = m["tmax"]
    lo, iw = float(h["gap_log10"]["lo"]), float(h["gap_log10"]["inv_width"])
    ba, _ = merged["beta"]
    bidx = {int(g): i for i, g in enumerate(ba["gid"])}
    rows = [bidx[b] for b in tm["nonpolar_bands"] if b in bidx]
    Hd = ba["H_dur"][rows] if rows else np.zeros((0, h["gap_log10"]["nbin"]), np.int64)
    tmax, gap = float(raw["visit_tmax_d"]), float(raw["visit_gap_d"])
    edge = max(tmax - gap, 10 ** lo)
    i0 = int(np.clip(math.floor((math.log10(edge) - lo) * iw), 0, Hd.shape[1] - 1))
    n_all, n_long = int(Hd.sum()), int(Hd[:, i0:].sum())
    frac = n_long / n_all if n_all else float("nan")
    ok_t = bool(n_all and frac < tm["split_frac_max"])
    checks["tmax"] = {"pass": ok_t, "visits_nonpolar": n_all, "visits_bound": n_long,
                      "split_frac_upper_bound": frac, "limit": tm["split_frac_max"]}
    frozen["visit_tmax_d"] = tmax
    if not ok_t:
        needs.append("T_max: split-fraction bound not below the limit (a larger T_max needs "
                     "a J1 rerun)")

    # gap: empty stretch around the visit gap in every band
    g = m["gap"]
    c = math.log10(gap)
    ilo = max(0, math.floor((c - g["halfwidth_dex"] - lo) * iw))
    ihi = min(ba["H_gap"].shape[1] - 1, math.floor((c + g["halfwidth_dex"] - lo) * iw))
    per = []
    for i in range(ba["H_gap"].shape[0]):
        tot = int(ba["H_gap"][i].sum())
        n = int(ba["H_gap"][i, ilo:ihi + 1].sum())
        per.append({"band": int(ba["gid"][i]), "gaps": tot, "in_stretch": n,
                    "pass": n <= g["max_frac"] * tot})
    checks["gap"] = {"pass": all(p["pass"] for p in per), "bands": per,
                     "halfwidth_dex": g["halfwidth_dex"], "max_frac": g["max_frac"]}
    needs.append("gap: width of the empty stretch and the emptiness threshold "
                 "(chain.json m1.gap)")

    # weighting
    w = m["weighting"]
    ga, _ = merged["gbin"]
    zlo, ziw = VP._hist(cfg, "z")
    nz = h["z"]["nbin"]
    centre = zlo + np.arange(nz) / ziw
    pooled = ga["H_weighting"].sum(axis=0) if ga["H_weighting"].size else np.zeros((3, nz), np.int64)
    names = {v: k for k, v in VP.WEIGHTING.items()}
    tot = pooled.sum(axis=1)
    if not np.all(tot > 0):
        raise B.ChainError("M1: no weighting sample")
    rate = pooled[:, np.abs(centre) > w["z_out"]].sum(axis=1) / tot
    width = np.array([0.5 * (S2.hist_quantile(pooled[k], 0.84, zlo, ziw, True)
                             - S2.hist_quantile(pooled[k], 0.16, zlo, ziw, True)) for k in range(3)])
    d = VP.WEIGHTING[raw["weighting"]]
    cand = [k for k in range(3) if k != d and rate[k] < (1 - w["rate_gain_min"]) * rate[d]
            and width[k] <= (1 + w["core_wider_max"]) * width[d]]
    best = min(cand, key=lambda k: (rate[k], k)) if cand else d
    frozen["weighting"] = names[best]
    Hb = ga["H_bias"]
    bias = []
    for i in range(Hb.shape[0]):
        n = int(Hb[i].sum())
        if n >= w["bias_min_visits"]:
            mean = float((Hb[i] * centre).sum() / n)
            bias.append({"gbin": int(ga["gid"][i]), "visits": n, "mean": mean,
                         "pass": abs(mean) < w["bias_max"]})
    checks["weighting"] = {"default": names[d], "chosen": names[best],
                           "rate_z_out": {names[k]: float(rate[k]) for k in range(3)},
                           "core_width": {names[k]: float(width[k]) for k in range(3)},
                           "visits": {names[k]: int(tot[k]) for k in range(3)}}
    checks["bias"] = {"pass": all(b["pass"] for b in bias), "bins_evaluated": len(bias),
                      "bins_failed": sum(not b["pass"] for b in bias), "bins": bias,
                      "limit": w["bias_max"], "min_visits": w["bias_min_visits"]}
    needs.append("weighting: bias_min_visits (smallest G bin of the bias check)")
    if not checks["bias"]["pass"]:
        needs.append("weighting: bias check failed in some G bins (spec gives no action)")

    # s_b
    na, _ = merged["band"]
    flo = float(h["flux_error_log10"]["lo"])
    fiw = float(h["flux_error_log10"]["inv_width"])
    bidx = {int(gg): i for i, gg in enumerate(na["gid"])}
    sb, nsb = [], []
    for b in range(3):
        hh = na["H_flux_err"][bidx[b]] if b in bidx else np.zeros(1)
        if hh.sum() == 0:
            raise B.ChainError("M1: empty s_b sample in a band")
        x = 10 ** S2.hist_quantile(hh, 0.5, flo, fiw)
        sb.append(float(f"{x:.{int(m['sb']['significant_digits'])}g}"))
        nsb.append(int(hh.sum()))
    frozen["softening_flux"] = sb
    checks["sb"] = {"transits": nsb, "previous": list(raw["softening_flux"])}
    failed = sum(1 for k in ("tmax", "gap", "bias") if not checks[k]["pass"])
    return {"frozen": frozen, "checks": checks, "needs_decision": needs, "checks_failed": failed}


# ------------------------------------------------------------------ worker
def compute(job: dict) -> dict:
    import numpy as np
    from lastlightout import vproduct as VP
    w = job["want"]
    if B.config_sha(job["config"]) != w["s2_config_sha256"]:
        raise B.ChainError("S2 config changed during the run")
    if B.chain_config_sha(job["chain_config"]) != w["chain_config_sha256"]:
        raise B.ChainError("chain config changed during the run")
    cc = B.load_chain_config(job["chain_config"])
    fold = int(cc["m1"].get("fold", 64))
    acc: dict = {s: None for s in J.SPACES}
    pending: dict = {s: [] for s in J.SPACES}

    def do_fold():
        for s in J.SPACES:
            if pending[s]:
                extra = ([acc[s]] if acc[s] is not None else []) + pending[s]
                # dirty is checked once on the whole set below (a fold sees only a part)
                acc[s] = J.merge_j1([], s, allow_provisional=(s == "flags"), allow_dirty=True,
                                    allow_no_cuts=job["allow_no_cuts"], extra=extra)
                pending[s] = []
    for i, sh in enumerate(job["shards"]):
        arrays, meta = sample.arrays(Path(job["j1_dir"]) / sh["j1_output"], sh["j1_output_sha256"],
                                     lock=job.get("lock"))
        if meta.get("format") != J.FORMAT or meta.get("input_sha256") != sh["input_sha256"]:
            raise B.ChainError("J1 output of another format or input")
        for s in J.SPACES:
            sub = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.split(".", 1)[0] == s}
            prov = bool(s == "flags" and meta.get("flag_counts_provisional", True))
            pending[s].append((sub, {**meta, "space": s, "provisional": prov}))
        if (i + 1) % fold == 0:
            do_fold()
    do_fold()
    if acc["totals"][1].get("dirty") and not job["allow_dirty"]:
        raise B.ChainError("every J1 output was made from uncommitted code; pass --allow-dirty")
    raw = json.loads(Path(job["config"]).read_text(encoding="utf-8"))
    cfg = VP.load_config(job["config"])
    res = freeze(acc, raw, cfg, cc)
    # frozen config with its side tables, in a temporary folder of the output folder
    out = Path(job["out_dir"])
    tdir = B.tmp_path(out / "m1.frozen")
    tdir.mkdir(parents=True)
    job["_tmp_dir"] = str(tdir)
    src_dir = Path(job["config"]).parent
    new = dict(raw)
    new.update(res["frozen"])
    new["status"] = ("frozen by M1 (scripts/s2_m1.py): visit_tmax_d, weighting, softening_flux; "
                     "mask kept (see the M1 stamp m1.m1.json for checks and open decisions)")
    for key, default in (("cn_table", None), ("medvar_table", "medvar_table.json")):
        name = raw.get(key, default)
        p = src_dir / name
        if not p.is_file():
            raise B.ChainError(f"config side table {key} missing")
        new[key] = f"{key}.json"
        shutil.copyfile(p, tdir / new[key])
    (tdir / FROZEN_NAME).write_text(json.dumps(new, indent=1, sort_keys=True) + "\n",
                                    encoding="utf-8", newline="\n")
    frozen_sha = B.config_sha(tdir / FROZEN_NAME)
    VP.load_config(tdir / FROZEN_NAME)          # it loads (s_b > 0, tables present)
    for name in (FROZEN_NAME, new["cn_table"], new["medvar_table"]):
        job["_tmp_files"][name] = str(tdir / name)
    arrays = {}
    metas = {}
    for s in J.SPACES:
        a, mt = acc[s]
        for k, v in a.items():
            arrays[f"{s}.{k}"] = np.ascontiguousarray(v, dtype=np.int64)
        metas[s] = {k: mt.get(k) for k in ("n_inputs", "provisional", "dirty", "commits")}
    VP.save_npz_det(B.new_tmp(job, MERGED_NAME), arrays,
                    {"format": "llo-s2-m1merged/1", "spaces": metas, **w})
    ta = acc["totals"][0]
    counts = {"shards": len(job["shards"]),
              **{k: int(ta[k][0]) for k in ("dev_sources", "dev_visits", "dev_rows",
                                            "held_out_rows_dropped") if k in ta},
              "checks_failed": res["checks_failed"], "needs_decision": len(res["needs_decision"])}
    extra = {"frozen": res["frozen"], "checks": res["checks"],
             "needs_decision": res["needs_decision"], "frozen_config_file": FROZEN_NAME,
             "frozen_config_sha256": frozen_sha, "merged_file": MERGED_NAME,
             "cut_cells_sha256": w["cut_cells_sha256"], "shards": job["shards"]}
    return {"counts": counts, "extra": extra}


# ------------------------------------------------------------------ driver
def run(results=J.DEFAULT_RESULTS, j1=DEFAULT_J1, out=DEFAULT_OUT, config=J.DEFAULT_CONFIG,
        chain_config=B.DEFAULT_CHAIN_CONFIG, cut_cells=J.DEFAULT_CUTS, *, no_cut_cells=False,
        files_list=J.DEFAULT_FILES, no_files_check=False, partial=False, limit=None,
        allow_dirty=False, git_info=None, log=print, lock=None, **runner) -> dict:
    from lastlightout import vproduct as VP
    git = dict(git_info) if git_info is not None else B.git_state(B.entry_of(SCRIPT))
    B.check_dirty(git, limit is not None, allow_dirty, "M1")
    testlock.settings(lock, *VP.config_files(config), chain_config,
                      None if no_cut_cells else cut_cells, None if no_files_check else files_list)
    found, rep = J.discover(results, files_list, partial, no_files_check, lock)
    if limit is not None:
        found = found[:limit]
    _, cuts_sha = J.load_cut_cells(cut_cells, no_cut_cells)
    cfg_sha = B.config_sha(config)
    j1_code = J.code_sha256(J.ROOT, J.code_files())
    base = {"format": J.FORMAT, "spaces": list(J.SPACES), "code_sha256": j1_code,
            "config_sha256": cfg_sha, "model": "unit", "cut_cells_sha256": cuts_sha}
    shards = j1_outputs(found, j1, base, lock)
    want = {"format": FORMAT, "code_sha256": git["code_sha256"], "s2_config_sha256": cfg_sha,
            "chain_config_sha256": B.chain_config_sha(chain_config),
            "cut_cells_sha256": cuts_sha, "j1_code_sha256": j1_code,
            "j1_set_sha256": B.set_sha256(sorted((s["name"], s["j1_output_sha256"])
                                                 for s in shards))}
    unit = {"name": "m1", "stamp": B.stamp_name("m1", "M1"), "want": want,
            "job": {"compute": ("s2_m1", "compute"), "code_entry": B.entry_of(SCRIPT),
                    "shards": shards, "j1_dir": str(j1), "config": str(config),
                    "chain_config": str(chain_config), "allow_dirty": bool(allow_dirty),
                    "allow_no_cuts": bool(no_cut_cells)}}
    return B.run_units("M1", [unit], out, git=git, log=log, lock=lock, count_keys=COUNT_KEYS,
                       manifest_extra={"input_set": rep, "limit": limit}, **runner)


def main() -> int:
    ap = argparse.ArgumentParser(description="M1: merge J1, freeze T_max, weighting, s_b")
    B.common_args(ap, j_step=False)
    ap.add_argument("--j1", type=Path, default=DEFAULT_J1)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--config", type=Path, default=J.DEFAULT_CONFIG)
    ap.add_argument("--chain-config", type=Path, default=B.DEFAULT_CHAIN_CONFIG)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    try:
        fl = J.resolve_files_list(a.files_list, a.no_files_check)
        m = run(a.results, a.j1, a.out, a.config, a.chain_config, a.cut_cells,
                no_cut_cells=a.no_cut_cells, files_list=fl, no_files_check=a.no_files_check,
                partial=a.partial, limit=a.limit, allow_dirty=a.allow_dirty, **B.runner_kw(a))
    except (B.ChainError, J.DiscoveryError, J.CutListError, J.DirtyTreeError) as exc:
        print(f"M1 refused: {exc}", file=sys.stderr)
        return 2
    return 0 if B.ok(m) else 1


if __name__ == "__main__":
    sys.exit(main())
