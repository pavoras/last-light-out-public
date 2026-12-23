"""Step 7: blind inspection of the survivors (settings experiments/S7/inspection.json, instructions docs/INSPECTION.md).

    py scripts/s7_inspect.py draw     --stars DIR --table DIR --chain DIR --out DIR [--role open] [--lock FILE] [--level X]
    py scripts/s7_inspect.py evaluate --out DIR --judges A.csv B.csv [--result FILE]

draw      mixes the survivors (DIR/stars.parquet of ``s7_labels.py extract``) with flat controls and recovered planted
          dims from the same files and gives every star a random name. One figure per star, all by the same
          rules, with the instructions and an empty form, all in DIR/judges, the only folder the judges get, one copy each;
          DIR/key/key.json: which star is which and how it was matched, its sha256 is printed;
          DIR/planted/stars.parquet: controls and planted dims in the form of stars.parquet, for a check of the labels.
          A second draw into the same folder is refused
evaluate  the judgements of both judges: common judgement, table by group, purity with interval, end point of the plan.
          Refused if a star has no judgement or another than those of the instructions
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import secrets
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import compiled; compiled.start(__name__)  # noqa: E402,E702
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s7_labels as L7  # noqa: E402
import t013 as Q  # noqa: E402
import t016_forecast as X  # noqa: E402
import t021_vetoes as Y21  # noqa: E402
from lastlightout import s7, sample, t016 as W, t021 as Z  # noqa: E402

CONFIG = ROOT / "experiments" / "S7" / "inspection.json"
C21 = ROOT / "experiments" / "T021" / "config.json"
INSTRUCTIONS, END = ROOT / "docs" / "INSPECTION.md", "<!-- end of the text for the judges -->"
GROUPS = ("survivor", "flat", "planted")
DECIDES = "survivor_with_ruwe"               # the stars that decide the end point
FORM = ("name", "judgement", "remark")
COLOURS = ("grey", "dust")


# ------------------------------------------------------------------ draw
def for_judges(text):
    """The part of the instructions that the judges get."""
    if text.count(END) != 1:
        raise B.ChainError("the instructions have no mark at the end of the text for the judges")
    return text.split(END)[0].rstrip() + "\n"


def candidates(table, files, max_faint, lock):
    """Population stars of the files without a run and with ``max_faint`` faint visits at most, neighbour cut applied."""
    p = sample.table(Path(table) / "population.parquet", total=True, lock=lock,
                     columns=["source_id", "file", "g", "visits", "ruwe_given", "cut_neighbour"]).to_pandas()
    p = p[p.file.isin(files) & p.ruwe_given & ~p.cut_neighbour]
    s = sample.table(Path(table) / "search.parquet", total=True, lock=lock,
                     columns=["source_id", "L", "faint_all", "faint_others"]).to_pandas()
    s = s[s.L.isna() & (s[["faint_all", "faint_others"]].max(axis=1) <= max_faint)]
    return p[p.source_id.isin(s.source_id)]


def pick(survivors, cand, cfg):
    """([flat controls], [hosts of planted dims]) matched to the survivors ``(g, visits)`` in turn, each a dict with
    source_id, file, slot, survivor (its number) and match_step. Hosts beyond the first of a slot are spares; they are chosen
    after all slots are filled, by the match step of their slot, so that they take no close match from another slot."""
    cand = cand.assign(h=W.hashes(cfg["seed"], cand.source_id)).sort_values("h")
    used, flat, hosts = set(), [], []

    def fitting(i, m):
        g, n = survivors[i % len(survivors)]
        return cand[(abs(cand.g - g) <= m["dmag"]) & (abs(cand.visits - n) <= m["visits_rel"] * n) & ~cand.source_id.isin(used)]

    def take(group, r, i, step):
        group.append({"source_id": int(r.source_id), "file": r.file, "slot": i, "survivor": i % len(survivors), "match_step": step})
        used.add(r.source_id)
    for i in range(max(cfg["min_group"], len(survivors))):
        for step, m in enumerate(cfg["match"]):
            q = fitting(i, m)
            if len(q) >= 2:
                break
        else:
            raise B.ChainError("fewer than two unused stars in the files of the survivors")
        for group, r in zip((flat, hosts), q.head(2).itertuples()):
            take(group, r, i, step)
    for h in list(hosts):
        for r in fitting(h["slot"], cfg["match"][h["match_step"]]).head(cfg["spare_hosts"]).itertuples():
            take(hosts, r, h["slot"], h["match_step"])
    return flat, hosts


def curves(S, step):
    """Change of the error of one transit with magnitude, per band, from the stars of one file."""
    out, src = {}, np.flatnonzero(S.inrange)
    for b, m, e, n in (("g", S.g, S.eg, S.ntr["g"]), ("bp", S.bp, S.ebp, S.ntr["bp"]), ("rp", S.rp, S.erp, S.ntr["rp"])):
        rows = []
        for s in src:
            a = slice(S.off[s], S.off[s + 1])
            ok = np.isfinite(m[a]) & np.isfinite(e[a]) & (n[a] > 0)
            if ok.any():
                rows.append((np.median(m[a][ok]), np.median(e[a][ok] * np.sqrt(n[a][ok]))))
        out[b] = W.error_curve(*np.array(rows).T, step)
    return out


def plant(v, curve, dim, share, c16, cn):
    """The visits of a star with a dim planted in all three bands, as in T016 (G) and T021 (BP, RP). ``dim``: start,
    duration, depth, shape. ``share``: depth in BP and RP over that in G."""
    one, h = lambda x: np.array([float(x)]), np.zeros(1, np.int64)
    n, off, new = v["n_g"].astype(np.int64), np.array([0, v["t"].size]), dict(v)
    args = one(dim["start"]), one(dim["duration"])
    number = W.SHAPES.index(dim["shape"])
    o, _, new["g"], new["eg"], _ = W.plant(off, v["t"], v["g"], v["eg"], n, one(np.median(v["g"])), X.model()[0], W.EDGES, h, *args,
                                           one(dim["depth"]), number, *curve["g"], c16["outlier_widths"])
    for (b, (m, e, k)), q in zip(Y21.BANDS.items(), share):
        i = np.flatnonzero(np.isfinite(v[m]))
        if not i.size:
            continue
        ob = np.array([0, i.size])
        scale = Z.scatter_factor(ob, v[m][i], v[e][i], cn)
        band = {"off": ob, "index": i, "t": v["t"][i], "m": v[m][i], "e": v[e][i] * scale[0], "n": v[k][i].astype(np.int64),
                "scale": scale, "med": one(np.median(v[m][i])), "curve": curve[b]}
        new[m], new[e], _ = Y21.band_visits(band, off, h, o, *args, one(dim["depth"] * q), number, c16["outlier_widths"])
    return new


def recovered(v, curve, i, sid, cfg, search, level, c16, tcfg, shares):
    """(visits, dim) of the first drawn dim that the search selects; None if there is none."""
    p, rule, win = cfg["planted"], X.model()[1], c16["data_window_d"]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{cfg['seed']}:dim:{sid}".encode()).digest()[:8], "big"))
    for _ in range(p["tries"]):
        a, b, u = rng.random(3)
        depth, dur = (lo * (hi / lo) ** x for x, (lo, hi) in ((a, p["depth_mag"]), (b, p["duration_d"])))
        dim = {"start": win[0] + u * (win[1] - win[0]) - dur / 2, "duration": dur, "depth": depth,
               "shape": W.SHAPES[i % 2], "colour": COLOURS[i // 2 % 2]}
        new = plant(v, curve, dim, shares[dim["colour"]], c16, rule.cn)
        run = {k: x[0] for k, x in L7.series(new)[0].items()}
        if run["L"] >= level and run["n_faint_out"] <= search["max_faint_out"] and tcfg["g_min"] <= run["median"] < tcfg["g_max"] \
                and run["t_first"] <= dim["start"] + dur and run["t_last"] >= dim["start"]:
            return new, dim
    return None


def figure(v, name, axes, path):
    """G with errors, BP and RP beneath, each relative to the median of all its visits; nothing else of the star."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
    for a, (m, e, title) in zip(ax, (("g", "eg", "G"), ("bp", "ebp", "BP"), ("rp", "erp", "RP"))):
        ok = np.isfinite(v[m])
        d = v[m][ok] - np.median(v[m][ok]) if ok.any() else np.empty(0)
        low, high = axes["limits_mag"]
        shown = (d >= low) & (d <= high)
        a.errorbar(v["t"][ok][shown], d[shown], v[e][ok][shown], fmt="o", ms=4, lw=1, color="black")
        a.axhline(0, color="0.7", lw=0.8, zorder=0)
        bottom = max([axes["below_mag"], *(d[shown] + axes["margin_mag"])])
        top = min([-axes["above_mag"], *(d[shown] - axes["margin_mag"])])
        a.set_ylim(bottom, top)
        for beyond, edge, mark in ((d < low, top, "^"), (d > high, bottom, "v")):
            a.plot(v["t"][ok][beyond], np.full(beyond.sum(), edge), mark, ms=7, color="black", clip_on=False, in_layout=False)
        a.set_ylabel(f"{title}: change (mag), fainter is down")
    ax[0].set_title(name)
    ax[2].set_xlabel("time (days)")
    ax[2].set_xlim(*axes["time_d"])
    fig.savefig(path, dpi=90, pil_kwargs={"compress_level": 0})     # files of equal size
    plt.close(fig)


def draw(stars, table, chain, out, role, lock=None, level=None):
    cfg = L7.load_config(CONFIG, lock)
    search, c16, tcfg = L7.load_config(L7.S5, lock)["search"], X.load_config(), Q.load_config()
    shares = L7.load_config(C21, lock)["band_over_g"]
    if level is not None and role != "s1":
        raise B.ChainError("another level is for a rehearsal on S1 only")
    level = search["level"] if level is None else level
    out = Path(out)
    if (out / "key").exists():
        raise B.ChainError("this folder holds a draw")
    B.check_dirty(B.git_state(ENTRY), False, role == "s1", "S7")
    real = L7.load(stars, role, lock)
    if not real:
        raise B.ChainError("no survivor to inspect")
    files = sorted({m["file"] for m, _ in real})
    cand = candidates(table, files, cfg["max_faint"], lock)
    cand = cand[~cand.source_id.isin([m["source_id"] for m, _ in real])]
    flat, hosts = pick([(np.median(v["g"]), v["t"].size) for _, v in real], cand, cfg)
    where = {s["source_id"]: {**s, "group": group} for group, some in (("flat", flat), ("planted", hosts)) for s in some}
    L7.require(files, list(where), role, lock)
    found = {}
    for f, S in L7.shards(chain, files, role, lock):
        mine = np.flatnonzero(np.isin(S.sid, list(where)))
        curve = curves(S, c16["error_curve_step"]) if any(where[int(S.sid[s])]["group"] == "planted" for s in mine) else None
        for s in mine:
            w, v, dim = where[int(S.sid[s])], L7.star(S, s, tcfg), None
            if w["group"] == "planted":
                v, dim = recovered(v, curve, w["slot"], w["source_id"], cfg, search, level, c16, tcfg, shares) or (None, None)
            found[w["source_id"]] = v, dim
    if len(found) != len(where):
        raise B.ChainError("a control star is missing in its file")
    added, filled = [], set()
    for w in where.values():                # in the order of ``pick``: a spare only if those before it failed
        v, dim = found[w["source_id"]]
        if v is not None and (w["group"], w["slot"]) not in filled:
            filled.add((w["group"], w["slot"]))
            added.append(({"source_id": w["source_id"], "file": w["file"], "group": w["group"], "ruwe_given": True}, v,
                          {"dim": dim, "survivor": w["survivor"], "match_step": w["match_step"]}))
    if len(added) != 2 * len(flat):
        raise B.ChainError("no planted dim is recovered on a host nor on its spares")
    everything = [(m, v, {}) for m, v in real] + added
    names = set()
    while len(names) < len(everything):
        names.add(secrets.token_hex(3))
    names = sorted(names)
    order = sorted(range(len(names)), key=lambda _: secrets.randbits(64))
    judges = out / "judges"                 # the only folder the judges get
    for d in (out / "key", judges / "figures", out / "planted"):
        d.mkdir(parents=True)
    key = {}
    for name, i in zip(names, order):
        m, v, more = everything[i]
        figure(v, name, cfg["axes"], judges / "figures" / f"{name}.png")
        key[name] = {**m, **more}
    L7.write(L7.to_table([m for m, _, _ in added], [v for _, v, _ in added]), out / "planted" / "stars.parquet")
    J.write_json_atomic(out / "key" / "key.json", {"role": role, "level": level, "config_sha256": X.sha(CONFIG), "stars": key})
    (judges / "INSTRUCTIONS.md").write_text(for_judges(L7.text(INSTRUCTIONS, lock)), encoding="utf-8", newline="\n")
    with open(judges / "form.csv", "x", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([FORM, *([x, "", ""] for x in names)])
    print(f"{len(names)} figures")
    print("sha256 of the key:", X.sha(out / "key" / "key.json"))


# ------------------------------------------------------------------ evaluation
def judgements(path, names):
    """{name: judgement} of one judge."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    got = {r["name"]: (r["judgement"] or "").strip().lower() for r in rows}
    if len(rows) != len(got) or set(got) != set(names):
        raise B.ChainError(f"{Path(path).name}: stars missing, twice or unknown")
    if bad := sorted(set(got.values()) - set(s7.JUDGEMENTS)):
        raise B.ChainError(f"{Path(path).name}: judgements missing or unknown: {bad}")
    if any(not (r["remark"] or "").strip() for r in rows):
        raise B.ChainError(f"{Path(path).name}: a judgement without a remark")
    return got


def evaluate(out, judges, result=None):
    path = Path(out) / "key" / "key.json"
    key, cfg = sample.doc(path, total=True), L7.load_config(CONFIG)
    if key["config_sha256"] != X.sha(CONFIG):
        raise B.ChainError("the figures were drawn with other settings")
    stars = key["stars"]
    a, b = (judgements(p, stars) for p in judges)
    both = {n: s7.combine(a[n], b[n]) for n in stars}

    of = {g: [n for n, s in stars.items() if s["group"] == g] for g in GROUPS}      # survivor: all of them
    of[DECIDES] = [n for n in of["survivor"] if stars[n]["ruwe_given"]]

    def count(j):
        kinds = (*s7.JUDGEMENTS, "jump or flat")
        return {g: {k: sum(j[n] == k for n in some) for k in kinds} for g, some in of.items()}
    p = {g: s7.purity([both[n] for n in some], cfg["confidence"]) for g, some in of.items()}
    doc = {"role": key["role"], "key_sha256": X.sha(path), "judges_sha256": [X.sha(j) for j in judges],
           "judge_1": count(a), "judge_2": count(b), "common": count(both), "equal_judgements": sum(a[n] == b[n] for n in stars),
           "stars": len(stars), "share_of_smooth_changes": p,
           "end_point": {"stars": DECIDES, "judged": p[DECIDES]["judged"], "applies": p[DECIDES]["judged"] >= cfg["min_judged"],
                         "more_than_half_artefacts": s7.end_point(p[DECIDES], cfg["min_judged"])}}
    if result:
        J.write_json_atomic(Path(result), doc)
    print(json.dumps(doc, indent=1))
    return doc


ENTRY = B.entry_of("s7_inspect.py", "compiled.py", *(Path(p).name for p in L7.ENTRY))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Blind inspection of the survivors")
    ap.add_argument("cmd", choices=("draw", "evaluate"))
    ap.add_argument("--out", type=Path, required=True)
    for k in ("--stars", "--table", "--chain", "--lock", "--result"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--judges", type=Path, nargs=2)
    ap.add_argument("--level", type=float)
    ap.add_argument("--role", choices=L7.ROLES, default="open")
    a = ap.parse_args(argv)
    if a.cmd == "draw" and None in (a.stars, a.table, a.chain) or a.cmd == "evaluate" and a.judges is None:
        ap.error("an input is missing")
    J.low_priority()
    try:
        Q.outside_repo(a.out)
        if a.cmd == "draw":
            draw(a.stars, a.table, a.chain, a.out, a.role, a.lock, a.level)
        else:
            evaluate(a.out, a.judges, a.result)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"{a.cmd} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
