"""T013: survey of artefacts among sources with runs of faint visits, S1 development cells.

    py scripts/t013.py run     --chain DIR --out DIR [--workers N] [--threads N]
    py scripts/t013.py summary --chain DIR --out DIR
    py scripts/t013.py ids     --chain DIR --out DIR
    py scripts/t013.py sheet   --chain DIR --out DIR [--definition t012|loose]

``--chain`` is the root of run 3 of T005 (folders m1, j2). Only the ``*.dev.*`` files named in
the verified stamps are opened; a source in a held-out or validation cell, and any file list
other than that of S1 (T004), is a refusal. One fresh worker process per file; complete files
are skipped when the run is started again. The outputs hold single sources and stay in
``--out``, which must lie outside the repository:

    <file>.rows.parquet   one row per source, definition and kind (run, control)
    <file>.lc.parquet     visits of these sources
    <file>.base.json      sources examined per G bin and visit class
    summary.json          counts only
    ids.csv               source_id, kind, definitions
    sheet_<definition>/   page_*.png; the key is in sheet_<definition>_key/key.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t012 as P  # noqa: E402

STEP, FORMAT = "T013", "llo-t013/1"
CONFIG = ROOT / "experiments" / "T013" / "config.json"
MODEL = P.MODEL
ENTRY = B.entry_of("t013.py", "t012.py")
COUNT_KEYS = ("dev_sources", "sources_counted", "loose_sources", "t012_sources", "controls",
              "controls_missing")


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def outside_repo(out):
    if Path(out).resolve().is_relative_to(ROOT):
        raise B.ChainError("--out lies in the repository; outputs with single sources stay outside")


def compute(job):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lastlightout import t012 as T, t013 as U
    pa.set_cpu_count(1)
    w = job["want"]
    if P.json_sha(CONFIG) != w["config_sha256"] or P.json_sha(MODEL) != w["model_sha256"]:
        raise B.ChainError("config or model changed since the run started")
    cfg, stem = load_config(), job["unit"]
    table = T.model_table(json.loads(MODEL.read_text(encoding="utf-8")))
    h, v = B.read_v_verified(job["j2_dir"], stem, "dev", job["j2_files"])
    P.check_dev(h["source_id"].astype(np.int64), job["devval_salt"])
    seed = int(hashlib.sha256(f"{cfg['seed']}:{stem}".encode()).hexdigest()[:16], 16)
    rows, lc, hist, counts = U.survey(h, v, table, cfg, seed)
    types = {"float64": pa.float64(), "int64": pa.int64(), "string": pa.string(), "bool": pa.bool_()}
    tab = pa.table({k: pa.array([None if r[k] is None else r[k] for r in rows], types[t])
                    for k, t in U.COLUMNS.items()})
    pq.write_table(tab, B.new_tmp(job, f"{stem}.rows.parquet"), compression="zstd")
    pq.write_table(pa.table({k: lc[k] for k in U.LC_COLUMNS}), B.new_tmp(job, f"{stem}.lc.parquet"),
                   compression="zstd")
    B.new_tmp(job, f"{stem}.base.json").write_text(
        json.dumps({"format": FORMAT, "sources": hist.tolist()}), encoding="ascii")
    return {"counts": counts}


def context(chain, git):
    """Verified J2 stamps of the 348 S1 files and the lineage of this run."""
    chain, cfg = Path(chain), load_config()
    m1, frozen = B.m1_lineage(chain / "m1")
    names = sorted(s["name"] for s in m1["shards"])
    if hashlib.sha256("".join(f"{n}\n" for n in names).encode("ascii")).hexdigest() != cfg["files_sha256"]:
        raise B.ChainError("the file list is not that of S1 (T004)")
    j2 = B.shard_stamps(chain / "j2", "J2", m1["shards"], check=B.j2_check(m1))
    lineage = {"format": FORMAT, "code_sha256": git["code_sha256"], "config_sha256": P.json_sha(CONFIG),
               "model_sha256": P.json_sha(MODEL), "j2_set_sha256": B.stamps_set_sha(j2)}
    return cfg, j2, lineage, json.loads(Path(frozen).read_text(encoding="utf-8"))["devval_salt"]


def want_of(lineage, j2, stem):
    keys = ("format", "code_sha256", "config_sha256", "model_sha256")
    return {**{k: lineage[k] for k in keys}, "j2_sha256": j2[stem]["content_sha256"], "shard": stem}


def run(chain, out, *, only=None, allow_dirty=False, **runner):
    outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    _, j2, lineage, salt = context(chain, git)
    if only is not None and only not in j2:
        raise B.ChainError("--only names no S1 file")
    P.lock(out, lineage, create=True)
    units = [{"name": s, "stamp": B.stamp_name(s, STEP), "want": want_of(lineage, j2, s),
              "job": {"compute": ("t013", "compute"), "code_entry": ENTRY, "devval_salt": salt,
                      "j2_dir": str(Path(chain) / "j2"), "j2_files": j2[s]["files"]}}
             for s in ([only] if only else sorted(j2))]
    return B.run_units(STEP, units, out, git=git, count_keys=COUNT_KEYS, **runner)


def load(chain, out, allow_dirty):
    """All rows of a complete run: (config, lineage, columns with ``file``, hist, totals, stamps)."""
    import numpy as np
    import pyarrow as pa
    from lastlightout import t013 as U, testlock
    outside_repo(out)
    git = B.git_state(ENTRY)
    B.check_dirty(git, False, allow_dirty, STEP)
    cfg, j2, lineage, salt = context(chain, git)
    P.lock(out, lineage)
    hist, totals, stamps, tabs = np.zeros(U.hist_shape(cfg), np.int64), dict.fromkeys(COUNT_KEYS, 0), {}, []
    for stem in sorted(j2):
        testlock.require_open(stem)
        st = stamps[stem] = B.read_stamp(Path(out) / B.stamp_name(stem, STEP))
        if st["step"] != STEP or st["want"] != want_of(lineage, j2, stem):
            raise B.ChainError("a stamp of another run")
        read = {k: B.read_verified(Path(out) / f"{stem}.{k}", st["files"][f"{stem}.{k}"])
                for k in ("rows.parquet", "base.json")}
        hist += np.array(json.loads(bytes(read["base.json"]))["sources"], np.int64)
        tab = B.read_parquet_bytes(read["rows.parquet"])
        tabs.append(tab.append_column("file", pa.array([stem] * tab.num_rows, pa.string())))
        for k in COUNT_KEYS:
            totals[k] += st["counts"][k]
    if hist.sum() != totals["sources_counted"]:
        raise B.ChainError("group counts and stamps disagree")
    tab = pa.concat_tables(tabs)
    R = {k: tab.column(k).to_numpy(zero_copy_only=False) for k in tab.column_names}
    P.check_dev(R["source_id"], salt)
    return cfg, lineage, R, hist, totals, stamps


def summary(chain, out, *, allow_dirty=False):
    from lastlightout import t013 as U
    cfg, lineage, R, hist, totals, stamps = load(chain, out, allow_dirty)
    for name in ("loose", "t012"):
        if ((R["definition"] == name) & (R["kind"] == "run")).sum() != totals[f"{name}_sources"]:
            raise B.ChainError("rows and stamps disagree")
    doc = B.clean_json({"format": FORMAT, "lineage": lineage, "files": len(stamps), "config": cfg,
                        "counts": totals, "stamps_sha256": B.stamps_set_sha(stamps),
                        **U.summarise(R, hist, cfg)})
    J.write_json_atomic(Path(out) / "summary.json", doc)
    return doc


def ids(chain, out, *, allow_dirty=False):
    """ids.csv for the later match with the archive tables: each source once."""
    *_, R, _, _, _ = load(chain, out, allow_dirty)
    seen = {}
    for s, k, d in zip(R["source_id"].tolist(), R["kind"], R["definition"]):
        seen.setdefault((s, k), []).append(d)
    with open(Path(out) / "ids.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(("source_id", "kind", "definitions"))
        w.writerows((s, k, "+".join(sorted(d))) for (s, k), d in sorted(seen.items()))
    return len(seen)


def sheet(chain, out, *, definition="t012", allow_dirty=False):
    """Light curves of a random sample of the surviving sources, mixed with controls."""
    import numpy as np
    import pyarrow.parquet as pq
    cfg, _, R, _, _, stamps = load(chain, out, allow_dirty)
    c = cfg["sheet"]
    seed = int(hashlib.sha256(f"{cfg['seed']}:sheet:{definition}".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    base = (R["definition"] == definition) & (R["visits"] >= c["min_visits"])
    lots = (base & (R["kind"] == "run") & R["survives"] & ~R["shared_untestable"], base & (R["kind"] == "control"))
    pick = []
    for sel, n in zip(lots, (c["sources"], c["controls"])):
        rows = np.flatnonzero(sel)
        rows = rows[np.argsort(R["source_id"][rows])]
        pick += rng.choice(rows, min(n, rows.size), replace=False).tolist()
    pick = rng.permutation(np.array(pick, np.int64))
    from lastlightout import testlock
    curves = {}
    for stem in sorted(set(R["file"][pick])):
        name = f"{stem}.lc.parquet"
        testlock.require_open(name)
        tab = B.read_parquet_bytes(B.read_verified(Path(out) / name, stamps[stem]["files"][name]))
        sid = tab.column("source_id").to_numpy()
        col = {k: tab.column(k).to_numpy() for k in ("t", "g", "bp", "rp")}
        for i in pick[R["file"][pick] == stem]:
            m = sid == R["source_id"][i]
            curves[int(i)] = {k: a[m] for k, a in col.items()}
    pages = Path(out) / f"sheet_{definition}"
    key = Path(out) / f"sheet_{definition}_key"
    for d in (pages, key):
        d.mkdir(exist_ok=True)
    for old in pages.glob("page_*.png"):
        old.unlink()
    for p in range(0, pick.size, c["per_page"]):
        draw_page([(p + k + 1, curves[int(i)]) for k, i in enumerate(pick[p:p + c["per_page"]])],
                  pages / f"page_{p // c['per_page'] + 1:02d}.png")
    with open(key / "key.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        cols = ("kind", "source_id", "file", "g", "visits", "t_start", "t_end", "depth")
        w.writerow(("number", *cols))
        w.writerows((k + 1, *(R[x][i] for x in cols)) for k, i in enumerate(pick))
    return {"panels": int(pick.size), "sources": int((R["kind"][pick] == "run").sum()),
            "sources_eligible": int(lots[0].sum())}


def draw_page(panels, path):
    """4 x 5 panels; in each G, BP and RP as offsets from their medians against time."""
    import numpy as np
    from matplotlib.figure import Figure
    fig = Figure(figsize=(20, 22), dpi=100, layout="constrained")
    cells = fig.subfigures(5, 4).ravel()
    for sub, (number, lc) in zip(cells, panels):
        sub.suptitle(f"{number:03d}", fontsize=11, x=.06, ha="left")
        ax = sub.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": (2, 1, 1)})
        for a, b, colour, mark in zip(ax, ("g", "bp", "rp"), ("#222222", "#0072B2", "#D55E00"), "osD"):
            ok = np.isfinite(lc[b])
            y = lc[b][ok] - np.median(lc[b][ok]) if ok.any() else lc[b][ok]
            a.axhline(0, color="#bbbbbb", lw=.7, zorder=0)
            a.plot(lc["t"][ok], y, mark, color=colour, ms=3.5)
            half = max(.1, 1.1 * float(np.abs(y).max())) if y.size else .1
            a.set_ylim(half, -half)                     # fainter is down
            a.set_xlim(1640, 3760)
            a.set_ylabel(b.upper(), fontsize=8)
            a.tick_params(labelsize=7)
    fig.supxlabel("time (d)", fontsize=9)
    fig.supylabel("magnitude minus median", fontsize=9)
    fig.savefig(path)


def show(doc):
    for name, d in doc["definitions"].items():
        for kind, g in d.items():
            print(f"\n{name} {kind}: group, sources, per million, survive shared epochs, without any label of doubt")
            for label, r in g.items():
                if "sources" in r and " " not in label:
                    print(f"  {label:12s} {r['sources']:7d} {str(r['per_million']):>10s} "
                          f"{r['survive_shared']:7d} {r['no_doubt_label']:7d}")
            print("  labels:", ", ".join(f"{k} {n}" for k, n in g["all"]["labels"].items()))
            print("  combinations:", ", ".join(f"{k} {n}" for k, n in list(g["doubt_combinations"].items())[:12]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="T013: artefacts among runs of faint visits")
    ap.add_argument("cmd", choices=("run", "summary", "ids", "sheet"))
    ap.add_argument("--chain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--only", help="run: one file (timing test)")
    ap.add_argument("--definition", choices=("t012", "loose"), default="t012", help="sheet")
    ap.add_argument("--allow-dirty", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            m = run(a.chain, a.out, only=a.only, allow_dirty=a.allow_dirty, workers=a.workers,
                    threads=a.threads, min_free_gb=a.min_free_gb)
            return 0 if B.ok(m) else 1
        if a.cmd == "summary":
            show(summary(a.chain, a.out, allow_dirty=a.allow_dirty))
        elif a.cmd == "ids":
            print(f"{ids(a.chain, a.out, allow_dirty=a.allow_dirty)} sources in ids.csv")
        else:
            print(sheet(a.chain, a.out, definition=a.definition, allow_dirty=a.allow_dirty))
    except (ValueError, KeyError, TypeError, OSError, B.ChainError, J.DirtyTreeError) as exc:
        print(f"T013 refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
