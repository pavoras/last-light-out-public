"""S2 noise and artefact model (S2/S3 spec section 2) and the J1 transit statistics of 1.3.

Accumulators are integer arrays keyed by gid; ``merge_acc`` sums them in any order with
identical bytes. Aggregation reads development cells only: every accumulator file carries
its partition, and ``merge_acc`` refuses a mix (validation outputs are separate files).

Pipeline pieces:
- J1 ``transit_stats``: mask-bit counters (isolated / confirmed / single outliers), gap,
  visit-duration and transits-per-visit histograms per |beta| band, flux-error histograms
  for the softening flux, weighting comparison histograms (lossless rows).
- M1 ``mask_bits_from_counts``: the frozen-mask rule of 1.3.
- J2 is ``vproduct.encode_file`` (V, D, H_s, H_w, P).
- M2 ``noise_table``: kappa = median s per group and band, central-80 % s range, fraction of
  sources above 2 kappa (report). ``noise_model``: the model used downstream, after the
  merge rule, with the additive floor c_g (``floor_pass``); ``source_noise`` gives each
  source its (kappa, c_g, merged group) and refuses gids without a model.
- J3 ``residual_pass``: H_z (leave-one-out reference, all scored sources) and per-group
  time-binned H_zt from V and the noise model.
- ``exit_report``: median and width of H_z per group, band, nclass, with a bootstrap over
  files, and median shift and width per group and time bin.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import kernels as K
from . import vproduct as VP
from .detmath import det_log10
from .testlock import require_open


# ------------------------------------------------------------------ c(n)
def simulate_cn(n_min=3, n_max=200, reps=50_000, seed=20261221) -> dict:
    """c(n) = median over white-noise series of 1.4826 MAD (around the sample median),
    so that the median of s is 1 for white noise of any length."""
    rng = np.random.default_rng(seed)
    ns, cs = [], []
    for n in range(n_min, n_max + 1):
        x = rng.standard_normal((reps, n))
        med = np.median(x, axis=1, keepdims=True)
        mad = np.median(np.abs(x - med), axis=1)
        ns.append(n)
        cs.append(round(float(np.median(1.4826 * mad)), 6))
    return {"n": ns, "c": cs, "reps": reps, "seed": seed,
            "method": "numpy default_rng(seed); for n in n_min..n_max: x ~ N(0,1) (reps, n); "
                      "c(n) = median over reps of 1.4826 median|x - median x|; rounded to 1e-6; "
                      "n above the table uses c(n_max)"}


def simulate_medvar(n_max=200, reps=40_000, seed=20261222) -> dict:
    """v(n) = n Var(sample median of n iid N(0,1)) for n = 1..n_max (-> pi/2 for large n).

    Used for the variance of a median baseline: Var(median of n values with scatter
    sigma) = v(n) sigma^2 / n (D1/D2 outside baselines, leave-one-out medians of S2)."""
    rng = np.random.default_rng(seed)
    ns, vs = [], []
    for n in range(1, n_max + 1):
        x = rng.standard_normal((reps, n))
        med = np.median(x, axis=1)
        ns.append(n)
        vs.append(round(float(n * np.mean(med * med)), 5))
    return {"n": ns, "v": vs, "reps": reps, "seed": seed,
            "method": "numpy default_rng(seed); for n in 1..n_max: x ~ N(0,1) (reps, n); "
                      "v(n) = n * mean(median(x)^2) (true mean 0); rounded to 1e-5; "
                      "n above the table uses pi/2"}




# ------------------------------------------------------------------ histogram helpers
def hist_quantile(counts, q, lo, inv_w, centred=False):
    """q-quantile from a 1-D histogram (linear inside the bin). Bins i cover
    [lo + i/inv_w, lo + (i+1)/inv_w), or are centred on lo + i/inv_w when ``centred``."""
    c = np.asarray(counts, dtype=np.float64)
    tot = c.sum()
    if tot <= 0:
        return np.nan
    cum = np.cumsum(c)
    target = q * tot
    i = int(np.searchsorted(cum, target, side="left"))
    i = min(i, c.size - 1)
    prev = cum[i - 1] if i > 0 else 0.0
    frac = (target - prev) / c[i] if c[i] > 0 else 0.0
    left = lo + i / inv_w - (0.5 / inv_w if centred else 0.0)
    return left + frac / inv_w


# ------------------------------------------------------------------ merging
MERGE_SAME_META = ("format", "space", "config_sha256", "cut_cells_sha256", "code_sha256",
                   "model")
NO_CUTS_SHA = "none:no-cut-cells"          # cut-list hash of J1 outputs made without a list
MERGE_SHARD_KEYS = ("shard", "stem", "input_sha256")


class MergeError(ValueError):
    pass


def _shard_keys(meta: dict) -> list[str]:
    """``kind:value`` keys of the shards behind one input: its own ``MERGE_SHARD_KEYS``
    entries, plus the ``shard_keys`` list a merged result carries."""
    out = [f"{k}:{meta[k]}" for k in MERGE_SHARD_KEYS if meta.get(k) is not None]
    return out + [str(x) for x in (meta.get("shard_keys") or [])]


def merge_acc(paths_or_dicts, expect_part="dev", allow_provisional=False, allow_dirty=False,
              allow_no_cuts=False):
    """Sum accumulator files (or (arrays, meta) pairs) by gid. All must have partition
    ``expect_part``; the result is canonical (sorted gid), so any order gives equal bytes.

    Refused (``MergeError``): inputs whose ``MERGE_SAME_META`` entries differ (format, key
    space, config, cut-list and code hashes, model; a key present in one input and absent
    in another counts as different, so outputs made without a cut list never mix with ones
    made with it); a shard key (``shard``, ``stem`` or ``input_sha256``) that occurs twice,
    also across merges: the result carries the sorted ``shard_keys`` of all its shards, and
    merging it again with an overlapping input is refused; inputs marked ``provisional``
    (J1 flag counts of the unit noise model) unless ``allow_provisional``; a set in which
    every input is ``dirty`` (code not in any commit) unless ``allow_dirty``; a set made
    without the cut-cell list (``cut_cells_sha256 == NO_CUTS_SHA``) unless
    ``allow_no_cuts``. Commits are not compared (the code hash is): the result records
    them as the sorted list ``commits``. The returned meta carries ``provisional`` (True if
    any input was), ``dirty`` (True iff every input was), ``shard_keys``, ``commits`` and
    the common values of ``MERGE_SAME_META``."""
    tot: dict[int, dict] = {}
    keys = None
    same: dict[str, set] = {k: set() for k in MERGE_SAME_META}
    seen: set[str] = set()
    commits: set[str] = set()
    provisional = False
    n_in = n_dirty = 0
    for item in paths_or_dicts:
        if isinstance(item, (str, Path)):
            require_open(item)
            item = VP.load_npz(item)
        arrays, meta = item
        n_in += 1
        if meta.get("part") != expect_part:
            raise MergeError(f"accumulator of partition {meta.get('part')!r}, expected {expect_part!r}")
        for k in MERGE_SAME_META:
            same[k].add(json.dumps(meta.get(k), sort_keys=True))
            if len(same[k]) > 1:
                raise MergeError(f"accumulators with different {k}")
        for key in _shard_keys(meta):
            if key in seen:
                raise MergeError(f"the same shard ({key.split(':', 1)[0]}) occurs twice in "
                                 "the merge")
            seen.add(key)
        if meta.get("commit"):
            commits.add(str(meta["commit"]))
        commits.update(str(c) for c in (meta.get("commits") or []))
        if meta.get("dirty") is True:
            n_dirty += 1
        if meta.get("provisional"):
            if not allow_provisional:
                raise MergeError("provisional accumulator (unit noise model); pass "
                                 "allow_provisional=True to merge it, never as final input")
            provisional = True
        ks = sorted(k for k in arrays if k != "gid")
        keys = keys or ks
        if ks != keys:
            raise MergeError("accumulators with different contents")
        for i, g in enumerate(arrays["gid"]):
            d = tot.setdefault(int(g), {k: np.zeros(arrays[k].shape[1:], np.int64) for k in keys})
            for k in keys:
                d[k] += arrays[k][i]
    all_dirty = n_in > 0 and n_dirty == n_in
    if all_dirty and not allow_dirty:
        raise MergeError("every input was made from uncommitted code (dirty); pass "
                         "allow_dirty=True to merge them")
    common = {k: json.loads(next(iter(same[k]))) for k in MERGE_SAME_META if same[k]}
    if common.get("cut_cells_sha256") == NO_CUTS_SHA and not allow_no_cuts:
        raise MergeError("inputs made without the cut-cell list (--no-cut-cells); pass "
                         "allow_no_cuts=True to merge them")
    gids = np.asarray(sorted(tot), dtype=np.int64)
    out = {"gid": gids}
    for k in keys or []:
        out[k] = np.stack([tot[int(g)][k] for g in gids]) if gids.size else np.zeros((0,))
    meta_out = {"part": expect_part, "provisional": provisional, "n_inputs": n_in,
                "dirty": all_dirty, "commits": sorted(commits), "shard_keys": sorted(seen)}
    meta_out.update({k: v for k, v in common.items() if v is not None})
    return out, meta_out


def merge_map(gids, n_sources, cfg, min_sources=None, max_bins=None) -> dict[int, int]:
    """Spec 2 merge rule: a group with fewer than ``min_sources`` dev sources joins its
    neighbouring magnitude bin (same density, beta, primary, in-gaia-source), fainter bin
    first, repeatedly, until the merged group is large enough or no neighbour is left. A
    merged group spans at most ``max_bins`` magnitude bins (config ``max_merge_mag`` /
    ``g_step``); a run that reaches the span stays as it is, even if small (``noise_model``
    flags it). Returns gid -> representative gid (the merged group's brightest member)."""
    gc = cfg["groups"]
    min_sources = gc["min_dev_sources"] if min_sources is None else min_sources
    if max_bins is None:
        mm = gc.get("max_merge_mag")
        max_bins = 10 ** 9 if mm is None else max(1, int(round(mm / gc["g_step"])))
    gids = np.asarray(gids, dtype=np.int64)
    n = dict(zip(gids.tolist(), np.asarray(n_sources, dtype=np.int64).tolist()))
    gbin, dens, beta, prim, ings = VP.split_gid(gids)
    nog = VP.n_gbins(cfg) - 1               # "no G" bin never merges with magnitude bins
    out: dict[int, int] = {}
    rest = {}
    for g, gb, d, b, p, i in zip(gids.tolist(), gbin, dens, beta, prim, ings):
        rest.setdefault((int(d), int(b), int(p), int(i)), []).append((int(gb), g))
    for key, members in rest.items():
        members.sort()
        runs, cur, cur_n, cur_b = [], [], 0, []
        for gb, g in members:
            if gb == nog:
                out[g] = g
                continue
            if cur and gb - cur_b[0] + 1 > max_bins:      # span limit: close the run
                runs.append((cur, cur_b, cur_n))
                cur, cur_n, cur_b = [], 0, []
            cur.append(g)
            cur_b.append(gb)
            cur_n += n[g]
            if cur_n >= min_sources:
                runs.append((cur, cur_b, cur_n))
                cur, cur_n, cur_b = [], 0, []
        if cur:
            # a small faint remainder joins the previous run if the span allows
            if (runs and runs[-1][2] >= min_sources and cur_n < min_sources
                    and cur_b[-1] - runs[-1][1][0] + 1 <= max_bins):
                runs[-1][0].extend(cur)
            else:
                runs.append((cur, cur_b, cur_n))
        for r, _, _ in runs:
            for g in r:
                out[g] = r[0]
    return out


# ------------------------------------------------------------------ M2 noise table
def noise_table(acc: dict, cfg) -> dict:
    """kappa[gid, band] = median s, s range (q10, q90), fraction of sources with s > 2 kappa.
    Returned as dense (n_gid, 3) arrays (NaN where a group has no sources)."""
    lo, iw = VP._hist(cfg, "log10s")
    ng = VP.n_gid(cfg)
    kappa = np.full((ng, 3), np.nan)
    slo = np.full((ng, 3), np.nan)
    shi = np.full((ng, 3), np.nan)
    f2 = np.full((ng, 3), np.nan)
    for i, g in enumerate(acc["gid"]):
        for b in range(3):
            h = acc["H_s"][i, b]
            if h.sum() == 0:
                continue
            med = hist_quantile(h, 0.5, lo, iw)
            kappa[g, b] = 10 ** med
            slo[g, b] = 10 ** hist_quantile(h, 0.1, lo, iw)
            shi[g, b] = 10 ** hist_quantile(h, 0.9, lo, iw)
            cut = int(np.floor((med + float(det_log10(2.0)) - lo) * iw))
            f2[g, b] = h[max(cut + 1, 0):].sum() / h.sum()
    return {"kappa": kappa, "s_lo": slo, "s_hi": shi, "frac_above_2kappa": f2}


def kappa_within(acc: dict, cfg) -> dict[int, float]:
    """kappa_w per gid: half the 16-84 % width of the within-visit residual histogram H_w."""
    lo, iw = VP._hist(cfg, "z")
    out = {}
    for i, g in enumerate(acc["gid"]):
        h = acc["H_w"][i]
        if h.sum():
            out[int(g)] = 0.5 * (hist_quantile(h, 0.84, lo, iw, True) - hist_quantile(h, 0.16, lo, iw, True))
    return out


# ------------------------------------------------------------------ M2 noise model
class NoiseModelError(ValueError):
    """A source's group has no noise model (no development sources in it or its neighbours)."""


def _width(h, lo, iw):
    return 0.5 * (hist_quantile(h, 0.84, lo, iw, True) - hist_quantile(h, 0.16, lo, iw, True))


def noise_model(acc: dict, cfg, hc: dict | None, min_sources=None) -> dict:
    """Noise model per gid after the merge rule (``merge_map`` on the dev source counts):
    the accumulators of a merged group are summed and its parameters copied to every member.

    kappa_s = median s (H_s); kappa_w = within-visit width (H_w, G band only). If
    kappa_s > (1 + floor_tol) kappa_w and the floor statistic ``hc`` (``floor_pass``) is
    given (required argument; None only where no floor pass exists, e.g. tests), the G-band
    model becomes sigma^2 = (kappa_w sigma_q)^2 + c_g^2 with
    c_g^2 = max(0, median over sources of se~^2 (s^2 - kappa_w^2)); otherwise
    sigma = kappa_s sigma_q (c_g = 0). Dense arrays over all gids; NaN where the merged group
    has no sources in a band (``source_noise`` resolves or refuses those, never 1.0).
    ``group`` is the dense index of the merged group (-1: gid without dev sources), the
    grouping used by the score normalisation."""
    nc = cfg["noise"]
    lo_s, iw_s = VP._hist(cfg, "log10s")
    lo_z, iw_z = VP._hist(cfg, "z")
    lo_c, iw_c = float(nc["hc"]["lo"]), float(nc["hc"]["inv_width"])
    ng = VP.n_gid(cfg)
    gids = np.asarray(acc["gid"], np.int64)
    mm = merge_map(gids, acc["N"], cfg, min_sources)
    idx = {int(g): i for i, g in enumerate(gids)}
    hidx = {int(g): i for i, g in enumerate(hc["gid"])} if hc is not None else {}
    members: dict[int, list[int]] = {}
    for g in sorted(mm):
        members.setdefault(mm[g], []).append(g)
    out = {k: np.full((ng, 3), np.nan) for k in ("kappa", "kappa_s")}
    out["cfloor"] = np.zeros((ng, 3))
    out["kappa_w"] = np.full(ng, np.nan)
    out["floor_used"] = np.zeros(ng, bool)
    out["rep"] = np.full(ng, -1, np.int64)
    out["group"] = np.full(ng, -1, np.int64)
    out["n_sources"] = np.zeros(ng, np.int64)
    out["small"] = np.zeros(ng, bool)       # merged group still below min_dev_sources
    min_n = cfg["groups"]["min_dev_sources"] if min_sources is None else min_sources
    for gi, rep in enumerate(sorted(members)):
        mem = members[rep]
        ii = [idx[g] for g in mem]
        Hs = acc["H_s"][ii].sum(axis=0)
        Hw = acc["H_w"][ii].sum(axis=0)
        kw = _width(Hw, lo_z, iw_z) if Hw.sum() else np.nan
        ks = np.array([10 ** hist_quantile(Hs[b], 0.5, lo_s, iw_s) if Hs[b].sum() else np.nan
                       for b in range(3)])
        keff = ks.copy()
        c = np.zeros(3)
        used = False
        hi = [hidx[g] for g in mem if g in hidx]
        if hi and np.isfinite(kw) and ks[0] > (1 + nc["floor_tol"]) * kw:
            H = hc["H_c"][hi].sum(axis=0)
            if H.sum():
                x = hist_quantile(H, 0.5, lo_c, iw_c, True)
                c2 = np.sign(x) * (10 ** abs(x) - 1) * 1e-8
                if c2 > 0:
                    keff[0], c[0], used = kw, np.sqrt(c2), True
        for g in mem:
            out["kappa"][g] = keff
            out["kappa_s"][g] = ks
            out["cfloor"][g] = c
            out["kappa_w"][g] = kw
            out["floor_used"][g] = used
            out["rep"][g] = rep
            out["group"][g] = gi
            out["n_sources"][g] = int(acc["N"][ii].sum())
            out["small"][g] = out["n_sources"][g] < min_n
    out["n_groups"] = len(members)
    gc = cfg["groups"]
    out["max_fallback_bins"] = int(round(gc.get("max_fallback_mag", 1.0) / gc["g_step"]))
    return out


def norm_layout(model: dict, cfg) -> dict:
    """Group placement for the score normalisation's cell merging (``detect_norm``), in
    the id space the normalisation uses: the dense merged-group index ``model["group"]``
    (what ``source_noise`` returns). ``pos`` (n_groups, 2) = (family =
    density/beta/primary/in-gaia-source code, magnitude bin) of the group's representative
    gid, family -1 for the "no G" bin (no magnitude neighbours); ``max_bins``, the merge
    span of the noise groups (``max_merge_mag`` / ``g_step``); ``n_groups``."""
    gc = cfg["groups"]
    ng = int(model["n_groups"])
    pos = np.full((ng, 2), -1, np.int64)
    gid = np.flatnonzero(model["group"] >= 0)
    rep = model["rep"][gid]
    gbin = VP.split_gid(rep)[0]
    fam = np.where(gbin == VP.n_gbins(cfg) - 1, -1, rep % 135)
    pos[model["group"][gid], 0] = fam
    pos[model["group"][gid], 1] = gbin
    return {"pos": pos, "n_groups": ng,
            "max_bins": max(1, int(round(gc["max_merge_mag"] / gc["g_step"])))}


def unit_model(cfg) -> dict:
    """Noise model with kappa = 1 and c = 0 for every gid (tests and benchmarks only)."""
    ng = VP.n_gid(cfg)
    return {"kappa": np.ones((ng, 3)), "cfloor": np.zeros((ng, 3)),
            "group": np.zeros(ng, np.int64), "small": np.zeros(ng, bool)}


def source_noise(gids, model: dict, allow_fallback=True):
    """(kappa (n, 3), cfloor (n, 3), group (n,), flag (n,)) for sources of the given gids.
    A gid/band without a model (no dev sources in its merged group) takes the nearest
    magnitude bin, at most ``model["max_fallback_bins"]`` away, with the same density,
    beta, primary and in-gaia-source keys that has one (flag bit 0; group of that bin);
    without such a bin, or with ``allow_fallback`` False, it raises ``NoiseModelError``.
    Flag bit 1: the merged group whose model is used (its own, or the lending one) is
    below the merge size (``model["small"]``).
    The flag goes to ``detect.run_*(noise_flag=...)``, which marks the status column.
    Never a silent kappa = 1."""
    gids = np.asarray(gids, np.int64)
    kap = model["kappa"][gids].copy()
    cfl = model["cfloor"][gids].copy()
    grp = model["group"][gids].copy()
    flag = np.zeros(gids.size, np.uint8)
    if "small" in model:
        flag |= model["small"][gids].astype(np.uint8) << 1
    bad = ~np.isfinite(kap)
    if not bad.any():
        return kap, cfl, grp, flag
    if not allow_fallback:
        raise NoiseModelError(f"{int(bad.any(axis=1).sum())} sources without a noise model")
    gb, d, be, p, i = VP.split_gid(gids)
    nog = model["kappa"].shape[0] // 135 - 1     # the "no G" bin never borrows or lends
    for s in np.flatnonzero(bad.any(axis=1)):
        for b in np.flatnonzero(bad[s]):
            best = None
            maxd = min(nog, model.get("max_fallback_bins", nog) + 1)
            for dist in range(1, maxd if gb[s] < nog else 0):
                for cand in (gb[s] + dist, gb[s] - dist):
                    if 0 <= cand < nog:
                        g2 = int(VP.make_gid(cand, d[s], be[s], p[s], i[s]))
                        if np.isfinite(model["kappa"][g2, b]):
                            best = g2
                            break
                if best is not None:
                    break
            if best is None:
                raise NoiseModelError(f"gid {int(gids[s])} band {b}: no noise model within "
                                      "the fallback distance with the same keys")
            kap[s, b] = model["kappa"][best, b]
            cfl[s, b] = model["cfloor"][best, b]
            if grp[s] < 0:
                grp[s] = model["group"][best]
            flag[s] |= 1
            if "small" in model and model["small"][best]:
                flag[s] |= 2
    return kap, cfl, grp, flag


def _v_items_decoded(v_items, cfg):
    for h, v in v_items:
        voff, ref, k, q, eq, nused = VP.v_arrays(h, v)
        m, sig = VP.decode(voff, ref, k, q, eq)
        gid = h["gid"].astype(np.int64)
        ug, loc = np.unique(gid, return_inverse=True)
        yield h, v, voff, m, sig, nused, ug, loc.astype(np.int64)


def floor_pass(v_items, cfg, model: dict, part="dev") -> dict:
    """H_c[gid, bin] of the additive-floor statistic (``kernels.acc_hc``), G band, from V
    and the kappa_w of a first ``noise_model`` (without ``hc``)."""
    nc = cfg["noise"]
    lo, iw, nbin = float(nc["hc"]["lo"]), float(nc["hc"]["inv_width"]), int(nc["hc"]["nbin"])
    tot: dict[int, np.ndarray] = {}
    for h, v, voff, m, sig, nused, ug, loc in _v_items_decoded(v_items, cfg):
        s, _med, _n = VP.scatter(voff, m, sig, nused, cfg["_cn"])
        H = np.zeros((ug.size, nbin), np.int64)
        K.acc_hc(voff, loc, m, sig, nused, s, np.ascontiguousarray(model["kappa_w"][ug]),
                 int(nc["min_scored_visits"]), H, lo, iw)
        for i, g in enumerate(ug.tolist()):
            tot[g] = tot[g] + H[i] if g in tot else H[i].copy()
    gids = np.asarray(sorted(tot), dtype=np.int64)
    return {"gid": gids, "H_c": np.stack([tot[g] for g in gids]) if gids.size
            else np.zeros((0, nbin), np.int64), "part": part}


# ------------------------------------------------------------------ J3 residual pass
def residual_pass(v_items, cfg, model: dict, part="dev") -> dict:
    """H_z[gid, band, nclass, bins] (``kernels.acc_hz``: leave-one-out median reference with
    its finite-n variance, all sources with >= min_scored_visits usable visits) and the
    per-group time-resolved H_zt[gid, band, time bin, ZT_EDGES bin] (32 bins of 64 d).
    Every source's model comes from ``source_noise`` (merged groups; error without one)."""
    lo, iw = VP._hist(cfg, "z")
    nbin = cfg["hist"]["z"]["nbin"]
    pe = cfg["patch_epochs"]
    ntb = pe["n_time_bins"]
    ne = K.ZT_EDGES.size + 1
    tbin_q = int(round(pe["time_bin_d"] * 32))
    nmin = int(cfg["noise"]["min_scored_visits"])
    mv = np.ascontiguousarray(cfg["_medvar"], np.float64)
    tot: dict[int, list] = {}
    for h, v, voff, m, sig, nused, ug, loc in _v_items_decoded(v_items, cfg):
        kap, cfl, _grp, _flag = source_noise(ug, model)
        H = np.zeros((ug.size, 3, 3, nbin), np.int64)
        HT = np.zeros((ug.size, 3, ntb, ne), np.int64)
        K.acc_hz(voff, loc, v["t_q"], m, sig, nused, kap, cfl, mv, nmin, H, HT, lo, iw,
                 tbin_q, K.ZT_EDGES)
        for i, g in enumerate(ug.tolist()):
            if g in tot:
                tot[g][0] += H[i]
                tot[g][1] += HT[i]
            else:
                tot[g] = [H[i].copy(), HT[i].copy()]
    gids = np.asarray(sorted(tot), dtype=np.int64)
    if gids.size:
        Hz = np.stack([tot[g][0] for g in gids])
        Hzt = np.stack([tot[g][1] for g in gids])
    else:
        Hz = np.zeros((0, 3, 3, nbin), np.int64)
        Hzt = np.zeros((0, 3, ntb, ne), np.int64)
    return {"gid": gids, "H_z": Hz, "H_zt": Hzt}, {"part": part}


def coarse_quantile(h, q, edges=None) -> float:
    """Quantile q of a histogram over ``edges`` (bin k = number of edges <= z) by linear
    interpolation in probit space between the edges' cumulative fractions (exact for a
    Gaussian); NaN outside the outermost edges."""
    from statistics import NormalDist
    edges = K.ZT_EDGES if edges is None else edges
    n = h.sum()
    if n == 0:
        return np.nan
    F = np.cumsum(h)[:-1] / n                 # F[i] = P(z < edges[i])
    nd = NormalDist()
    pq = nd.inv_cdf(q)
    for i in range(edges.size - 1):
        if F[i] <= q <= F[i + 1] and 0 < F[i] < 1 and 0 < F[i + 1] < 1 and F[i + 1] > F[i]:
            a, b = nd.inv_cdf(F[i]), nd.inv_cdf(F[i + 1])
            return float(edges[i] + (pq - a) / (b - a) * (edges[i + 1] - edges[i]))
    return np.nan


def group_hz(hz: dict, rep) -> dict:
    """Pool J3 counts by M2 representative gid, keeping bands, nclass and time bins."""
    gids = np.asarray(hz["gid"], np.int64)
    if np.any((gids < 0) | (gids >= len(rep))) or np.any(rep[gids] < 0):
        raise NoiseModelError("dev H_z gid without an M2 group")
    groups, loc = np.unique(rep[gids], return_inverse=True)
    out = {"gid": groups}
    for key in ("H_z", "H_zt"):
        if key in hz:
            h = hz[key]
            pooled = np.zeros((groups.size, *h.shape[1:]), np.int64)
            for i, g in enumerate(loc):
                pooled[g] += h[i]
            out[key] = pooled
    return out


def exit_report(hz: dict, cfg, per_file=None, n_boot=200, seed=1, shift_sigma=4.0,
                shift_min=0.05, min_n=20, min_visits=10_000) -> list[dict]:
    """Per merged group and band, using representative gids from ``group_hz`` throughout.
    Width = (q84 - q16)/2 over all nclass. Judge overlap of width +/- 2 file bootstrap
    SE with [0.9, 1.1]. Report pass=None below min_visits or without an estimable SE.
    Also report widths per nclass and per time bin the median shift with its standard error
    (1.2533 width/sqrt(n)), the width, and ``flag`` (|shift| > ``shift_sigma`` SE and >
    ``shift_min``, width outside [0.9, 1.1] with SE < 0.03, or a quantile beyond the outer
    edges; bins with fewer than ``min_n`` values are not flagged): a calibration step in one
    group shows as flagged bins of that group. Rows with gid None pool all groups per time
    bin."""
    lo, iw = VP._hist(cfg, "z")
    out = []
    if per_file and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = {int(g): i for i, g in enumerate(hz["gid"])}
        # Draw whole files together for every group. Only the pooled width needs an SE.
        nf = len(per_file)
        stack = np.zeros((len(idx), 3, nf, hz["H_z"].shape[-1]), np.int64)
        for fi, f in enumerate(per_file):
            for j, g in enumerate(f["gid"]):
                stack[idx[int(g)], :, fi] += f["H_z"][j].sum(axis=1)
        draws = rng.integers(0, nf, size=(n_boot, nf))
    else:
        draws = ()

    def tbins(HT, gid, b):
        rows = []
        for tb in range(HT.shape[0]):
            h = HT[tb]
            n = int(h.sum())
            if n == 0:
                continue
            med = coarse_quantile(h, 0.5)
            w = 0.5 * (coarse_quantile(h, 0.84) - coarse_quantile(h, 0.16))
            se = 1.2533 * w / np.sqrt(n) if np.isfinite(w) else np.nan
            wse = 0.75 * w / np.sqrt(n) if np.isfinite(w) else np.nan
            # a median or width that cannot be read (beyond the outer edges) is flagged too
            flag = n >= min_n and bool(not np.isfinite(w) or not np.isfinite(med)
                        or (abs(med) > shift_sigma * se and abs(med) > shift_min)
                        or (wse < 0.03 and not 0.9 <= w <= 1.1))
            rows.append({"gid": gid, "band": b, "time_bin": tb, "n": n, "shift": med,
                         "shift_se": se, "width": w, "flag": flag})
        return rows

    for i, g in enumerate(hz["gid"]):
        for b in range(3):
            h = hz["H_z"][i, b]
            if h.sum() == 0:
                continue
            hs = h.sum(axis=0)
            w = _width(hs, lo, iw)
            n = int(hs.sum())
            widths = []
            for draw in draws:
                sample = stack[i, b, draw].sum(axis=0)
                # Sparse groups can be absent from an entire file resample.
                if sample.any():
                    widths.append(_width(sample, lo, iw))
            se = float(np.std(widths, ddof=1)) if len(widths) >= 2 else None
            passed = None
            # spec point rule; width_se is reported, not used to widen the band (a looser
            # rule is a threshold change and needs its own review)
            if n >= min_visits and se is not None:
                passed = bool(0.9 <= w <= 1.1)
            row = {"gid": int(g), "band": b, "n": n, "width": w,
                   "median": hist_quantile(hs, 0.5, lo, iw, True),
                   "width_se": se, "n_boot_valid": len(widths), "pass": passed,
                   "width_nclass": [_width(h[c], lo, iw) if h[c].sum() else None for c in range(3)]}
            out.append(row)
            if "H_zt" in hz:
                out.extend(tbins(hz["H_zt"][i, b], int(g), b))
    if "H_zt" in hz and hz["H_zt"].shape[0]:
        pooled = hz["H_zt"].sum(axis=0)
        for b in range(3):
            out.extend(tbins(pooled[b], None, b))
    return out


# ------------------------------------------------------------------ J1 transit statistics
def transit_stats(table, cfg, model, skip_cells=()) -> dict:
    """J1 on one open-row table (dev cells only): mask-bit counters, gap / duration /
    transits-per-visit histograms per |beta| band, flux-error histograms of sources with
    G in the s_b sample range, and weighting comparison histograms. Returns integer arrays
    keyed by gid or beta band; nothing per source.

    The transit z of the mask-bit counters is (m - median)/sqrt((kappa sigma)^2 + c^2)
    (spec 1.3, with the floor c of the kernels' error model), kappa and c of the source's
    group from the S2 noise ``model`` (``source_noise``; fallback allowed, no model ->
    ``NoiseModelError``). The mask rule therefore runs as a second pass after the noise
    model. ``unit_model`` (kappa 1, c 0) is for tests and benchmarks only."""
    rows = VP.extract_rows(table) if not isinstance(table, VP.Rows) else table
    VP.assert_open(rows.sid)
    rows = VP.sort_rows(rows)
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    sid_src = rows.sid[r0]
    cell_src = sid_src >> 43
    ucell, cinv = np.unique(cell_src, return_inverse=True)
    part = VP.cell_partition(ucell, cfg["devval_salt"])[cinv]
    keep = (part == 0) & ~np.isin(cell_src, np.asarray(sorted(set(int(c) for c in skip_cells)), np.int64))
    r0, r1, r1v, cell_src = r0[keep], r1[keep], r1v[keep], cell_src[keep]
    ucell, cinv = np.unique(cell_src, return_inverse=True)
    rows_cell = np.bincount(cinv, weights=(r1 - r0)).astype(np.int64)
    dens = VP.density_class(rows_cell, cfg)[cinv]
    beta = VP.cell_beta_band(ucell, cfg)[cinv]
    mflag = np.zeros(rows.n, np.uint8)          # J1 measures all transits unmasked
    # unweighted per-source G median of transit magnitudes -> group
    S = r0.size
    z = np.full((3, rows.n), np.nan)
    medt = np.empty((3, S))
    K.transit_z(r0, r1v, rows.f, rows.e, cfg["_zpc"], cfg["_sb"], np.ones((3, S)),
                np.zeros((3, S)), z, medt)               # medians only (group from G median)
    gb = np.floor((medt[0] - cfg["groups"]["g_min"]) / cfg["groups"]["g_step"])
    gb = np.where(np.isfinite(gb), np.clip(gb, -1, cfg["groups"]["_n_gstep"]) + 1,
                  VP.n_gbins(cfg) - 1).astype(np.int64)
    gid = VP.make_gid(gb, dens, beta)
    kap, cfl = source_noise(gid, model)[:2]
    K.transit_z(r0, r1v, rows.f, rows.e, cfg["_zpc"], cfg["_sb"], np.ascontiguousarray(kap.T),
                np.ascontiguousarray(cfl.T), z, medt)
    ug, loc = np.unique(gid, return_inverse=True)
    loc = loc.astype(np.int64)
    nv = np.zeros(S, np.int64)
    K.count_visits(r0, r1v, rows.t, float(cfg["visit_gap_d"]), float(cfg["visit_tmax_d"]), nv)
    vstart = np.empty(int(nv.sum()), np.int64)
    K.visit_starts(r0, r1v, rows.t, float(cfg["visit_gap_d"]), float(cfg["visit_tmax_d"]), nv, vstart)
    C = np.zeros((ug.size, 4, 32, 2, 4), np.int64)
    K.flag_counts(r0, r1v, vstart, nv, z, rows.flags, loc, C)
    h = cfg["hist"]
    lo, iw = float(h["gap_log10"]["lo"]), float(h["gap_log10"]["inv_width"])
    nb = h["gap_log10"]["nbin"]
    Hgap = np.zeros((5, nb), np.int64)
    Hdur = np.zeros((5, nb), np.int64)
    Hnt = np.zeros((5, h["transits_per_visit_max"] + 1), np.int64)
    K.gap_hists(r0, r1v, rows.t, vstart, nv, beta.astype(np.int64), Hgap, Hdur, Hnt, lo, iw)
    # flux-error histograms for the softening flux (sources with G median in range)
    glo, ghi = h["sb_sample_g_range"]
    sel = (medt[0] > glo) & (medt[0] < ghi)
    flo, fiw = float(h["flux_error_log10"]["lo"]), float(h["flux_error_log10"]["inv_width"])
    fnb = h["flux_error_log10"]["nbin"]
    Hfe = np.zeros((3, fnb), np.int64)
    rsel = np.repeat(sel, r1v - r0)
    ridx = np.concatenate([np.arange(a, b) for a, b in zip(r0, r1v)]) if S else np.zeros(0, np.int64)
    for b in range(3):
        e = rows.e[b, ridx[rsel]].astype(np.float64)
        e = e[np.isfinite(e) & (e > 0)]
        # det_log10, not np.log10: the bin index must not depend on the platform's libm
        idx = np.clip(np.floor((det_log10(e) - flo) * fiw), 0, fnb - 1).astype(np.int64)
        Hfe[b] = np.bincount(idx, minlength=fnb)
    # weighting comparison: visit residual (m_v - source median)/sigma_m per G bin and mode
    zlo, ziw = VP._hist(cfg, "z")
    znb = h["z"]["nbin"]
    ngb = VP.n_gbins(cfg)
    Hwt = np.zeros((3, ngb, znb), np.int64)
    mvs = []
    for mode in range(3):
        voff, vis = VP.visits_of(r0, r1v, rows, mflag, cfg, mode=mode)
        mvs.append(vis)
        vgb = np.repeat(gb, np.diff(voff))
        mv, sm = vis["mv"][0], vis["sm"][0]
        if mode == VP.WEIGHTING["median"]:
            # With one or two valid transits the median is the unweighted mean.
            # Reuse its exact error rather than the asymptotic median error.
            sm = np.where(vis["nu"][0] <= 2, mvs[VP.WEIGHTING["mean"]]["sm"][0], sm)
        ok = np.isfinite(mv)
        medv = np.full(S, np.nan)
        for_s = np.repeat(np.arange(S), np.diff(voff))
        # per-source median of visit G magnitudes (sorted by source, then value)
        o = np.lexsort((mv, for_s))
        o = o[ok[o]]
        cnt = np.bincount(for_s[o], minlength=S)
        st = np.zeros(S, np.int64)
        np.cumsum(cnt[:-1], out=st[1:])
        has = cnt > 0
        a_ = st[has] + (cnt[has] - 1) // 2
        b_ = st[has] + cnt[has] // 2
        medv[has] = 0.5 * (mv[o][a_] + mv[o][b_])
        r = (mv - medv[for_s]) / sm
        r = r[ok]
        idx = np.clip(np.rint((r - zlo) * ziw), 0, znb - 1).astype(np.int64)
        np.add.at(Hwt[mode], (vgb[ok], idx), 1)
    # bias of inverse-variance against unweighted means, in units of sigma_m
    d = (mvs[0]["mv"][0] - mvs[1]["mv"][0]) / mvs[0]["sm"][0]
    ok = np.isfinite(d)
    Hbias = np.zeros((ngb, znb), np.int64)
    idx = np.clip(np.rint((d[ok] - zlo) * ziw), 0, znb - 1).astype(np.int64)
    np.add.at(Hbias, (np.repeat(gb, np.diff(voff))[ok], idx), 1)
    return {"gid": ug, "flag_counts": C, "H_gap": Hgap, "H_dur": Hdur, "H_ntr": Hnt,
            "H_flux_err": Hfe, "H_weighting": Hwt, "H_bias": Hbias,
            "sources": int(S), "visits": int(nv.sum()), "rows": int((r1 - r0).sum())}


def mask_bits_from_counts(gids, C, min_set=10_000, iso_ratio=5.0, iso_min=0.01,
                          conf_ratio=2.0, group_share=0.8, conf_slack=3.0, *, meta,
                          allow_provisional=False) -> np.ndarray:
    """Spec 1.3: bit (col, bit) is masked iff in >= 80 % of groups with >= 10^4 set
    transits: isolated rate(set) >= 5 x rate(clear) and >= 1 %, and confirmed rate(set)
    <= 2 x rate(clear). The confirmed test is applied to counts with a Poisson allowance,
    n_conf(set) <= e + ``conf_slack`` sqrt(e + 1) with e = 2 rate(clear) n_set, so that a
    few chance coincidences (two flagged outliers in one visit) do not veto a bit when the
    clear rate is near zero. Returns a (4, 32) bool array (the control-event check of 1.3
    is ``mask_words``). ``meta`` (required): the merge_acc meta of the counts, i.e. a dict
    with ``part`` "dev" and a ``provisional`` entry (and ``space`` "flags" when present);
    provisional counts (unit noise model) are refused unless ``allow_provisional``."""
    if not isinstance(meta, dict) or "provisional" not in meta or meta.get("part") != "dev":
        raise MergeError("mask_bits_from_counts needs the merge_acc meta of the counts "
                         "(dev partition, with its provisional flag)")
    if meta.get("space", "flags") != "flags":
        raise MergeError("mask_bits_from_counts needs flag counts (space 'flags')")
    if meta["provisional"] and not allow_provisional:
        raise MergeError("provisional flag counts (unit noise model) are not final input")
    if len(gids) != np.shape(C)[0]:
        raise ValueError("gids and flag counts differ in length")
    C = np.asarray(C, dtype=np.float64)
    n_set, n_clr = C[:, :, :, 1, 0], C[:, :, :, 0, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        iso_s = C[:, :, :, 1, 1] / n_set
        iso_c = C[:, :, :, 0, 1] / n_clr
        con_s = C[:, :, :, 1, 2] / n_set
        con_c = C[:, :, :, 0, 2] / n_clr
    e = conf_ratio * np.nan_to_num(con_c) * n_set
    ok = ((iso_s >= iso_ratio * iso_c) & (iso_s >= iso_min)
          & (C[:, :, :, 1, 2] <= e + conf_slack * np.sqrt(e + 1)))
    del con_s
    eligible = n_set >= min_set
    n_el = eligible.sum(axis=0)
    n_ok = (ok & eligible).sum(axis=0)
    return (n_el > 0) & (n_ok >= group_share * n_el)


MASK_COLUMNS = ("acq", "proc", "ccd", "xp")


def mask_words(bits, control_removed=None, max_control=0.05) -> dict:
    """Config mask words (``cfg["mask"]``) from the (4, 32) result of
    ``mask_bits_from_counts``, after the control-event check of spec 1.3: a bit stays
    unmasked if it removes more than ``max_control`` of the in-event transits of the control
    events (``control_removed``, (4, 32) fractions). Without control data the words are
    returned with ``control_checked`` False and must not be frozen."""
    bits = np.asarray(bits, bool).copy()
    vetoed = np.zeros_like(bits)
    if control_removed is not None:
        vetoed = bits & (np.asarray(control_removed, float) > max_control)
        bits &= ~vetoed
    out = {c: int(sum(1 << int(b) for b in np.flatnonzero(bits[i])))
           for i, c in enumerate(MASK_COLUMNS)}
    out["control_checked"] = control_removed is not None
    out["vetoed"] = [(MASK_COLUMNS[i], int(b)) for i, b in zip(*np.nonzero(vetoed))]
    return out


def flag_epochs(d: dict, expect_fout: float, p_presence: float, gaps=()) -> list[dict]:
    """Epochs of D with (f_lo + f_hi)/255 > 5 x the expected outlier fraction or
    n_miss/n_exp > 3 (1 - p), with the distance (days) to the nearest listed gap interval."""
    out = []
    fo = (d["f_lo"].astype(np.float64) + d["f_hi"]) / 255.0
    with np.errstate(divide="ignore", invalid="ignore"):
        miss = np.where(d["n_exp"] > 0, d["n_miss"] / np.maximum(d["n_exp"], 1), 0.0)
    t = d["t_q"].astype(np.float64) / 32.0 + K.T0
    sel = (fo > 5 * expect_fout) | (miss > 3 * (1 - p_presence))
    for i in np.flatnonzero(sel):
        dist = None
        for a, b in gaps:
            x = 0.0 if a <= t[i] <= b else min(abs(t[i] - a), abs(t[i] - b))
            dist = x if dist is None else min(dist, x)
        out.append({"cell": int(d["cell"][i]), "t": float(t[i]), "f_out": float(fo[i]),
                    "miss_rate": float(miss[i]), "edge": bool(d["flags"][i] & 1),
                    "gap_distance_d": dist})
    return out


def write_cn_table(path) -> dict:
    d = simulate_cn()
    Path(path).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
    return d
