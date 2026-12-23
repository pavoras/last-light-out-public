"""Step 7: labels and evidence sheets of the selected stars (plan, section 5; settings experiments/S7/labels.json).

    py scripts/s7_labels.py s1-list --table DIR --level 3 --out DIR
    py scripts/s7_labels.py extract --survivors FILE --chain DIR --out DIR [--role open] [--lock FILE]
    py scripts/s7_labels.py fetch   --out DIR [--role open] [--lock FILE] [--no-ztf]
    py scripts/s7_labels.py label   --out DIR [--role open] [--lock FILE] [--result FILE]
    py scripts/s7_labels.py sheets  --out DIR [--role open] [--lock FILE] [--background FILE]

s1-list  rehearsal: stars of S1 with a run at a lower level, from the search table, as a list like that of ``run_search.py reveal``
extract  G, BP, RP and the numbers of the reference stars at the visits of the listed stars, from the visit series of CHAIN,
         to DIR/stars.parquet. The run is computed again and must be the one of the list
fetch    catalogue values, variability tables, neighbours, scan angles (EPOCH_ASTROMETRY) and ZTF light curves; every reply
         is in DIR/manifest.tsv. Existing files are kept. Nothing from outside Gaia enters a label
label    all labels of every star and the verdict, to DIR/labels.parquet; counts only to --result
sheets   one page per star, to DIR/sheets

``--role``: kind of the files of the stars, s1, open or test; test needs the committed lock. Output with single stars
stays outside the repository.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import compiled; compiled.start(__name__)  # noqa: E402,E702
import population_table as Y  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import t013 as Q  # noqa: E402
import t015_lookup as L15  # noqa: E402
import t016_forecast as X  # noqa: E402
import t021_vetoes as Y21  # noqa: E402
from lastlightout import archive, holdout, s7, sample, step5 as S5R, t013 as U, t016 as W, t021 as Z, t023 as V, testlock  # noqa: E402

CONFIG = ROOT / "experiments" / "S7" / "labels.json"
S5 = ROOT / "experiments" / "S5" / "config.json"
ROLES = ("s1", "open", "test")
VISITS = ("t", "g", "eg", "n_g", *Y21.BANDS["bp"], *Y21.BANDS["rp"], *Y21.REFS)
RUN = ("L", "t_first", "t_last", "depth", "duration", "median")
GAIA = L15.GAIA + ", ipd_frac_multi_peak, ipd_gof_harmonic_amplitude"
TABLES = {"vari_classifier_result": "classifier_name, classifier_best_class_name AS cls, classifier_best_class_prob AS prob",
          "vari_rotation_modulation": "best_rotation_period", "vari_eclipsing_binary": "frequency", "vari_yso": "colour_label",
          "vari_pms_oscillator": "num_frequencies", "vari_long_period_variable": "score_lpv",
          "vari_compact_companion": "period", "vari_planetary_transit": "transit_period", "vari_microlensing": "solution_id",
          "spurious_signal": "phot_g_scanangle_ampl24_over_error"}
MJD0 = 55197.0                              # MJD of J2010.0


def text(path, lock=None):
    """A committed settings file or list; with a lock it must be one of its inputs."""
    testlock.settings(lock, path)
    return Path(path).read_text(encoding="utf-8")


def load_config(path=CONFIG, lock=None):
    return json.loads(text(path, lock))


def published(cfg, lock=None):
    """{source_id: names of the lists of published events that hold it}."""
    import pandas as pd
    out = {}
    for path, c in cfg["published"].items():
        d = pd.read_csv(io.StringIO(text(ROOT / path, lock)))
        for i, name in zip(d[c["id"]], d[c["name"]] if c["name"] else [Path(path).stem] * len(d)):
            out.setdefault(int(i), set()).add(name)
    return {i: ", ".join(sorted(n)) for i, n in out.items()}


def require(files, ids, role, lock):
    """The files are of this role and open; the ids lie in open files and cells."""
    if role not in ROLES:
        raise B.ChainError("role: s1, open or test")
    if (role == "test") != (lock is not None):
        raise B.ChainError("the role test needs a lock, the others take none")
    if any(testlock.role(f) != role for f in files):
        raise B.ChainError(f"a file is not of the role {role}")
    for f in files:
        testlock.require_open(f, lock)
    testlock.require_open_ids(np.asarray(ids, np.int64), lock)
    if holdout.is_held_out(np.asarray(ids, np.int64)).any():
        raise B.ChainError("held-out source")


def write(table, path):
    X.write_parquet(table, path)


def frame(path, lock=None):
    return sample.table(path, total=True, lock=lock).to_pandas()


# ------------------------------------------------------------------ list and series
def s1_list(table, level, out):
    import pyarrow as pa
    d = frame(Path(table) / "search.parquet")
    d = d[(d.L >= level) & (d.n_faint_out <= load_config(S5)["search"]["max_faint_out"]) & d.ruwe_given]
    p = sample.table(Path(table) / "population.parquet", total=True, columns=["source_id", "file"]).to_pandas()
    d = d.merge(p, "left", "source_id", validate="one_to_one")
    require(sorted(set(d.file)), d.source_id, "s1", None)
    write(pa.Table.from_pandas(d[["source_id", "file", "ruwe_given", *RUN]], preserve_index=False), Path(out) / "survivors.parquet")
    print(f"{len(d)} stars")


def stamps(chain, files, role, git, cfg, lock):
    """(stamps, salt, parts) of the visit files."""
    if role == "s1":
        return *Y.visit_files(chain, files, git, {**cfg, "parts": ["dev"]}), ["dev"]
    if role == "open":
        return *Y.visit_files(chain, files, git, cfg), cfg["parts"]
    m1, frozen = B.m1_lineage(Path(chain) / "m1", lock)
    want = {"m1_sha256": cfg["m1_sha256"], "config_sha256": m1["frozen_config_sha256"], "cut_cells_sha256": cfg["cut_cells_sha256"]}

    def check(stem, st):
        if any(st["want"].get(k) != v for k, v in want.items()):
            raise B.ChainError("x: visit series of other settings")
    if m1["content_sha256"] != cfg["m1_sha256"]:
        raise B.ChainError("the settings are not those frozen on S1")
    j2 = B.shard_stamps(Path(chain) / "j2", "J2", [{"name": f"{f}.parquet"} for f in files], check, lock)
    return j2, sample.doc(frozen, total=True, lock=lock)["devval_salt"], cfg["parts"]


def star(S, s, tcfg):
    """Visits of one star with all columns of ``VISITS``."""
    u = S.visits(s)
    v = {"t": S.t[u], "g": S.g[u], "eg": S.eg[u], "n_g": S.ntr["g"][u], "bp": S.bp[u], "ebp": S.ebp[u], "n_bp": S.ntr["bp"][u],
         "rp": S.rp[u], "erp": S.erp[u], "n_rp": S.ntr["rp"][u], **dict(zip(Y21.REFS, Z.references(S, s, tcfg["shared"])))}
    return {k: np.asarray(a, float) for k, a in v.items()}


def shards(chain, files, role, lock):
    """(file, ``t013.Shard``) of every part of the files."""
    cfg = load_config(S5, lock)
    j2, salt, parts = stamps(chain, files, role, B.git_state(ENTRY), cfg, lock)
    table, tcfg = X.model()[0], Q.load_config()
    for f in files:
        for part in parts:
            h, v = B.read_v_verified(Path(chain) / "j2", f, part, j2[f]["files"], lock)
            sid = h["source_id"].astype(np.int64)
            if sid.size:
                Y.check_part(sid, salt, part)
                yield f, U.Shard(h, v, table, tcfg)


def to_table(meta, visits):
    """One row per star: the dicts ``meta`` and the lists of ``visits``."""
    import pyarrow as pa
    cols = {k: pa.array([m[k] for m in meta]) for k in meta[0]}
    return pa.table({**cols, **{f"v_{k}": pa.array([v[k] for v in visits], pa.list_(pa.float64())) for k in VISITS}})


def series(v):
    """(run, merged series) of one star from its visits, as in the search."""
    table, rule = X.model()
    n = v["n_g"].astype(np.int64)
    run, merged = W.described(np.array([0, v["t"].size]), v["t"], v["g"], v["eg"], n, table, Q.load_config(), rule, 4)
    if not np.array_equal(merged[1], v["t"]):
        raise B.ChainError("visits at equal times")
    return run, merged


def extract(survivors, chain, out, role, lock=None):
    d = frame(survivors, lock)
    files = sorted(set(d.file))
    require(files, d.source_id, role, lock)
    B.check_dirty(B.git_state(ENTRY), False, role == "s1", "S7")
    tcfg, meta, visits = Q.load_config(), [], []
    for f, S in shards(chain, files, role, lock):
        for s in np.flatnonzero(np.isin(S.sid, d.source_id)):
            v, row = star(S, s, tcfg), d[d.source_id == S.sid[s]].iloc[0]
            run = series(v)[0]
            if row.file != f or any(run[k][0] != row[k] for k in RUN):
                raise B.ChainError("the run is not the one of the list")
            meta.append({"source_id": int(S.sid[s]), "file": f, "group": "survivor", "ruwe_given": bool(row.ruwe_given)})
            visits.append(v)
    if len(meta) != len(d):
        raise B.ChainError("a star of the list is missing in its file")
    if meta:
        write(to_table(meta, visits), Path(out) / "stars.parquet")
    print(f"{len(meta)} stars")


def load(out, role, lock):
    """[(meta, visits)] of DIR/stars.parquet, checked again."""
    t = sample.table(Path(out) / "stars.parquet", total=True, lock=lock).to_pylist()
    require(sorted({r["file"] for r in t}), [r["source_id"] for r in t], role, lock)
    return [({k: x for k, x in r.items() if not k.startswith("v_")},
             {k: np.array(r[f"v_{k}"], float) for k in VISITS}) for r in t]


# ------------------------------------------------------------------ archive and other surveys
def ask(columns, table, ids, manifest, lock):
    """All rows of the ids, compared with a count. Every id was checked, with the lock, before it is sent."""
    testlock.require_open_ids(np.asarray(ids, np.int64), lock)
    where = f"FROM gaiadr4.{table} WHERE source_id IN ({','.join(map(str, ids))})"

    def get(what, names):
        r = archive.tap_sync_raw(f"SELECT {what} {where}", timeout=100, retries=4, backoff=15)
        archive.record(r, str(manifest))
        d = archive.parse_tap_csv(r.content, names)
        if not len(d):
            archive.check_empty_tap_response(r)
        return d
    names = ["source_id", *(c.split(" AS ")[-1].strip() for c in columns.split(","))]
    d = get(f"source_id, {columns}", names)
    if len(d) != int(get("COUNT(*) AS n", ["n"]).n[0]) or not set(d.source_id) <= set(ids):
        raise B.ChainError(f"{table}: a reply was cut off")
    return d


def around(ra, dec, radius, manifest):
    r = archive.tap_sync_raw(f"SELECT source_id, ra, dec, phot_g_mean_mag AS g FROM gaiadr4.gaia_source WHERE "
                             f"DISTANCE(POINT({ra:.8f},{dec:.8f}),POINT(ra,dec)) < {radius / 3600:.8f}", timeout=100, retries=4, backoff=15)
    archive.record(r, str(manifest))
    d = archive.parse_tap_csv(r.content, ["source_id", "ra", "dec", "g"])
    d["arcsec"] = 3600 * np.hypot((d.ra - ra) * np.cos(np.radians(dec)), d.dec - dec)
    if not (d.arcsec < 1).any():            # the star itself must be there
        raise B.ChainError("neighbours: a reply was cut off")
    return d.sort_values("arcsec")


def scan_angles(ids, manifest, lock, at_once=5):
    """Time and scan angle of every transit of the ids from EPOCH_ASTROMETRY. A star without a row is left without."""
    import pandas as pd
    testlock.require_open_ids(np.asarray(ids, np.int64), lock)
    parts = []
    for i in range(0, len(ids), at_once):
        some = ids[i:i + at_once]
        r = archive.request(f"{archive.DATALINK_DATA_URL}?ID={','.join(f'Gaia+DR4+{s}' for s in some)}"
                            "&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&DATA_STRUCTURE=DATAMODEL_GAIA&FORMAT=csv", retries=4)
        archive.record(r, str(manifest))
        if not r.content:                   # no epoch data for any of them
            continue
        if not r.content.startswith(b"solution_id,") or not r.content.endswith(b"\n"):
            raise B.ChainError("epoch astrometry: a reply was cut off or is no table")
        d = pd.read_csv(io.BytesIO(r.content), usecols=["source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle"])
        if not set(d.source_id) <= set(some):
            raise B.ChainError("epoch astrometry: other stars than asked for")

        def middle(col):
            a = np.array([[float(x) for x in s.strip("()").split(",")] for s in col])
            a[~np.isfinite(a).any(1)] = 0   # medians of rows without a value are taken out below
            return np.nanmedian(a, 1), a.any(1)
        t, has_t = middle(d.obs_time_tcb)
        a, has_a = middle(d.scan_pos_angle)
        t = (t + d.obs_time_bary_corr.to_numpy()) / 86400e9
        parts.append(pd.DataFrame({"source_id": d.source_id, "t": t, "angle": np.where(has_t & has_a, a, np.nan)}))
        print("scan angles", i + len(some), len(ids), flush=True)
    return pd.concat(parts) if parts else pd.DataFrame({"source_id": np.empty(0, np.int64), "t": [], "angle": []})


def ztf(ra, dec, c, manifest):
    """g and r magnitudes of ZTF at the position, without flagged points; empty south of the survey."""
    import pandas as pd
    if dec < c["ztf_min_dec"]:
        return pd.DataFrame({"mjd": [], "mag": [], "magerr": [], "band": [], "oid": []})
    r = archive.request(f"{c['ztf_url']}?POS=CIRCLE+{ra:.6f}+{dec:.6f}+{c['ztf_radius_deg']}&BANDNAME=g,r&FORMAT=CSV"
                        "&BAD_CATFLAGS_MASK=32768", timeout=120, retries=3)
    archive.record(r, str(manifest))
    if not r.content.startswith(b"oid,"):
        raise B.ChainError("ZTF: a reply is no table")
    d = pd.read_csv(io.BytesIO(r.content))
    return d.rename(columns={"filtercode": "band"})[["mjd", "mag", "magerr", "band", "oid"]]


def fetch(out, role, lock=None, with_ztf=True):
    import pandas as pd
    import pyarrow as pa
    out, cfg = Path(out), load_config(lock=lock)["outside_data"]
    ids, man = sorted({m["source_id"] for m, _ in load(out, role, lock)}), out / "manifest.tsv"

    def keep(name, make):
        if not (out / f"{name}.parquet").is_file():
            write(pa.Table.from_pandas(make(), preserve_index=False), out / f"{name}.parquet")
            print(name, flush=True)
    keep("gaia_source", lambda: ask(GAIA, "gaia_source", ids, man, lock))
    g = frame(out / "gaia_source.parquet", lock)
    if set(g.source_id) != set(ids):
        raise B.ChainError("gaia_source: a star is missing")
    for t, c in TABLES.items():
        keep(t, lambda: ask(c, t, ids, man, lock))
    keep("angles", lambda: scan_angles(ids, man, lock))

    def each(fn):
        return pd.concat([fn(r.ra, r.dec).assign(star=r.source_id) for r in g.itertuples()])
    # ``neighbour``: no column of ids to be read by, the rows around a star can lie in any file
    keep("neighbours", lambda: each(lambda a, b: around(a, b, cfg["neighbours_arcsec"], man).rename(columns={"source_id": "neighbour"})))
    if with_ztf:
        keep("ztf", lambda: each(lambda a, b: ztf(a, b, cfg, man)))


# ------------------------------------------------------------------ labels
NAMES = (*s7.EXPLAINED, *s7.SILENT, *s7.UNDECIDABLE)


def labels_of(v, sid, rows, angles, cfg, c25):
    """(names of all labels that apply, values) of one star. ``rows``: {table: its rows of the archive}.
    ``cfg``: settings of the labels, with those of the search under "search"."""
    run, merged = series(v)
    if not np.isfinite(run["L"][0]):
        raise B.ChainError("a star without a run")
    rule, one = X.model()[1], {k: float(a[0]) for k, a in run.items()}
    t, x, p = merged[1:]
    inside = (t >= one["t_first"]) & (t <= one["t_last"])
    refs = (v["testable"] > 0, v["many"] > 0, v["shift"])
    bands = tuple((v[m], v[e], v[k]) for m, e, k in Y21.BANDS.values())
    c, bound, visits = (float(a[0]) for a in V.colour(merged, run, bands, c25["min_other_visits"], rule.cn, c25["confidence"],
                                                      typical=cfg["colour"]["form"] == "typical"))
    drop, search = V.shared_visits(merged, run, refs, rule, Q.load_config()["shared"]["shift_share"]), cfg["search"]
    left, out = (float(a[0]) for a in Z.without(merged, drop, rule, search["k_min"]))
    still = left >= search["level"] and out <= search["max_faint_out"]              # NaN without a run
    d = x - one["level"]
    far = s7.away(t, one["t_first"], one["t_last"], cfg["period"]["run_margin_d"])
    per = s7.period(t[far], d[far], one["s"] * p[far], sid, cfg["period"])
    scatter = float(S5R.scatter_outside(merged[0], t, x, run["t_first"], run["t_last"])[0])
    ang = s7.scan_angle(d, one["s"] * p, inside, s7.match_angles(t, *angles, cfg["angle"]["match_d"]), one["depth"], cfg["angle"])
    names = sorted(set(rows["vari_classifier_result"].cls.dropna())) if len(rows["vari_classifier_result"]) else []
    rot = rows["vari_rotation_modulation"]

    def of_class(c):
        return bool(set(names) & set(c["names"])) or any(len(rows[t]) for t in c["tables"])
    k = {n: of_class(c) for n, c in cfg["classes"].items()}
    k["eclipsing"] |= bool(per and per["found"])
    k["active"] = one["s"] > cfg["active"]["max_scatter"] or any(len(rows[t]) for t in cfg["active"]["tables"])
    if k["active"] and scatter < Fraction(cfg["active"]["min_scatter_share"]) * one["depth"]:
        k["active"], k["active_not_explaining"] = False, True
    k["shared_epochs"], k["shared_epochs_not_explaining"] = bool(drop.any() and not still), bool(drop.any() and still)
    k["jump_in_g"], k["scan_angle"] = bound < c25["max_c"], ang["effect"]
    k["no_colour"], k["angle_not_covered"] = not np.isfinite(bound), not ang["covered"]
    values = {**{n: one[n] for n in (*RUN, "level", "s", "n_faint_in", "n_faint_out")}, "scatter_outside": scatter,
              "scatter_over_depth": scatter / one["depth"], "colour": c, "colour_bound": bound,
              "band_visits_in_run": int(visits), "shared_visits": int(drop.sum()), "L_without_shared": left, "classes": ", ".join(names),
              "rotation_period_d": float(rot.best_rotation_period.iloc[0]) if len(rot) else None,
              **{f"period_{n}": (per or {}).get(n) for n in ("period_d", "score", "share")},
              **{f"angle_{n}": ang[n] for n in ("visits_in_run", "known_in_run", "known_outside", "share", "p")}}
    return [n for n in NAMES if k.get(n)], values


def earlier(names):
    """Verdict by the rules before D016 and D017: every star that is active or has a shared visit is explained."""
    return s7.verdict({n.removesuffix(s7.NOT) for n in names})


def counts(q):
    """Numbers of a table of labelled stars."""
    return {"stars": len(q), "published events": int((q.published != "").sum()), "verdicts": q.verdict.value_counts().to_dict(),
            "unexplained at the end points": int((q.verdict != "explained").sum()),
            "unexplained at the end points, rules before D016": int((q.verdict_earlier_rule != "explained").sum()),
            "labels, all that apply": {n: int(q.labels.str.split(", ").apply(lambda s: n in s).sum()) for n in NAMES}}


def label(out, role, lock=None, result=None):
    import pandas as pd
    import pyarrow as pa
    out, cfg = Path(out), {**load_config(lock=lock), "search": load_config(S5, lock)["search"]}
    c25 = load_config(ROOT / cfg["colour"]["config"], lock)
    archive_rows = {t: frame(out / f"{t}.parquet", lock) for t in TABLES}
    ang, known, res = frame(out / "angles.parquet", lock), published(cfg, lock), []
    for m, v in load(out, role, lock):
        if m["group"] == "flat":            # controls of the inspection have no run
            continue
        sid = m["source_id"]
        a = ang[ang.source_id == sid]
        names, values = labels_of(v, sid, {t: r[r.source_id == sid] for t, r in archive_rows.items()},
                                  (a.t.to_numpy(), a.angle.to_numpy()), cfg, c25)
        res.append({**m, "verdict": s7.verdict(names), "verdict_earlier_rule": earlier(names), "labels": ", ".join(names), "published": known.get(sid, ""), **values})
        print(len(res), flush=True)
    d = pd.DataFrame(res)
    write(pa.Table.from_pandas(d, preserve_index=False), out / "labels.parquet")
    each = {g: {"with RUWE (decides)": counts(q[q.ruwe_given]), "all": counts(q)} for g, q in d.groupby("group")}
    doc = {"role": role, "config_sha256": X.sha(CONFIG), "groups": each}
    if result:
        J.write_json_atomic(Path(result), doc)
    print(json.dumps(doc, indent=1))
    return d


# ------------------------------------------------------------------ sheets
def outside_level(m, t, first, last):
    """Median of a band outside the run, of all its points if there are too few."""
    o = np.isfinite(m) & ((t < first) | (t > last))
    return np.median(m[o]) if o.sum() >= 3 else np.nanmedian(m) if np.isfinite(m).any() else np.nan


def sheet(row, v, g, near, angles, lc, rows, background, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first, last = row.t_first, row.t_last
    fig, ax = plt.subplot_mosaic([["g", "g", "cmd"], ["bp", "bp", "angle"], ["rp", "rp", "text"], ["ztf", "ztf", "text"]],
                                 figsize=(14, 12), width_ratios=[1, 1, 0.9], layout="constrained")
    for k, m, e, colour in (("g", "g", "eg", "black"), ("bp", "bp", "ebp", "tab:blue"), ("rp", "rp", "erp", "tab:red")):
        ax[k].errorbar(v["t"], v[m] - outside_level(v[m], v["t"], first, last), v[e], fmt="o", ms=4, lw=1, color=colour)
        ax[k].set_ylabel(f"{k.upper()} change (mag)")
    z = lc[lc.star == row.source_id]
    for b, colour in (("zg", "tab:green"), ("zr", "tab:red")):
        for _, q in z[z.band == b].groupby("oid"):
            t = q.mjd.to_numpy() - MJD0
            ax["ztf"].plot(t, q.mag - outside_level(q.mag.to_numpy(), t, first, last), ".", ms=3, color=colour, alpha=0.6)
    ax["ztf"].set_ylabel("ZTF g (green), r (red)\nchange (mag)")
    ax["ztf"].set_xlabel("days since J2010.0")
    if not len(z):
        ax["ztf"].text(0.5, 0.5, "no ZTF data", transform=ax["ztf"].transAxes, ha="center")
    for k in ("g", "bp", "rp", "ztf"):
        ax[k].axvspan(first, last, color="0.9", zorder=0)
        ax[k].axhline(0, color="0.6", lw=0.8)
        ax[k].set_xlim(1600, 3800 if k != "ztf" or not len(z) else max(3800, z.mjd.max() - MJD0 + 50))
        ax[k].invert_yaxis()
    if background is not None:
        ax["cmd"].plot(background.bp_rp, background.mg, ",", color="0.6")
    ax["cmd"].plot(g.bp_rp, g.g_cat + 5 * np.log10(g.parallax / 100), "o", color="tab:red", ms=8)
    ax["cmd"].invert_yaxis()
    ax["cmd"].set(xlabel="BP - RP", ylabel="absolute G (no extinction)")
    a = s7.match_angles(v["t"], *angles, cfg["angle"]["match_d"]) % 180
    run = (v["t"] >= first) & (v["t"] <= last)
    ax["angle"].plot(a[~run], v["g"][~run] - row.level, "o", ms=4, color="0.4", label="outside the run")
    ax["angle"].plot(a[run], v["g"][run] - row.level, "o", ms=4, color="tab:red", label="run")
    ax["angle"].invert_yaxis()
    ax["angle"].set(xlabel="scan angle modulo 180 (deg)", ylabel="G change (mag)")
    ax["angle"].legend(fontsize=8)
    found = [f"{t}: " + ", ".join(f"{k}={x}" for k, x in q.iloc[0].items() if k != "source_id") for t, q in rows.items() if len(q)]
    n = near[(near.star == row.source_id) & (near.arcsec > 0.05)]

    def number(x, form=".3g"):
        return "none" if x is None or not np.isfinite(x) else format(x, form)
    text = [f"Gaia DR4 {row.source_id}", f"ra {g.ra:.6f}  dec {g.dec:.6f}  b {g.b:.1f}",
            f"G {g.g_cat:.2f}  parallax/error {g.snr:.1f}  RUWE {number(g.ruwe)}  multi-peak {g.ipd_frac_multi_peak} %",
            f"image shape against scan angle (ipd_gof_harmonic_amplitude) {number(g.ipd_gof_harmonic_amplitude)}", "",
            f"L {row.L:.2f}  depth {row.depth:.3f} mag  duration {row.duration:.0f} d", f"scatter factor {row.s:.2f}, scatter over depth {row.scatter_over_depth:.2f}",
            f"colour c {number(row.colour)}, upper bound {number(row.colour_bound)}", f"shared visits {row.shared_visits}",
            f"best period {number(row.period_period_d, '.4g')} d, share of orders {number(row.period_share)}",
            f"scan-angle model: share of depth {number(row.angle_share)}, p {number(row.angle_p)}", "",
            f"labels: {row.labels or 'none'}", f"verdict: {row.verdict}", f"published event: {row.published or 'none'}", "", *found, "",
            f"other sources within {cfg['outside_data']['neighbours_arcsec']:.0f} arcsec: {len(n)}",
            *(f"  {q.arcsec:.1f} arcsec, G {q.g:.2f}" for q in n.head(6).itertuples())]
    ax["text"].axis("off")
    ax["text"].text(0, 1, "\n".join(s[:75] for s in text), va="top", fontsize=8.5, family="monospace", transform=ax["text"].transAxes)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def sheets(out, role, lock=None, background=None):
    import pandas as pd
    out, cfg = Path(out), load_config(lock=lock)
    d, near, ang = (frame(out / f"{n}.parquet", lock) for n in ("labels", "neighbours", "angles"))
    g = frame(out / "gaia_source.parquet", lock).set_index("source_id")
    lc = frame(out / "ztf.parquet", lock) if (out / "ztf.parquet").is_file() else pd.DataFrame({"star": [], "band": [], "mjd": []})
    rows = {t: frame(out / f"{t}.parquet", lock) for t in TABLES}
    if background is not None:
        background = sample.table(background, total=True, columns=["bp_rp", "mg"], lock=lock).to_pandas()
        background = background.sample(min(len(background), 30000), random_state=1)
    (out / "sheets").mkdir(exist_ok=True)
    for i, ((_, v), row) in enumerate(zip(load(out, role, lock), d.itertuples())):
        a = ang[ang.source_id == row.source_id]
        sheet(row, v, g.loc[row.source_id], near, (a.t.to_numpy(), a.angle.to_numpy()), lc,
              {t: r[r.source_id == row.source_id] for t, r in rows.items()}, background, cfg,
              out / "sheets" / f"{i + 1:02d}_{row.source_id}.png")
    print(f"{len(d)} sheets")


ENTRY = B.entry_of("s7_labels.py", "compiled.py", "t015_lookup.py", *(Path(p).name for p in (*Y.ENTRY, *Y21.ENTRY)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Labels and evidence of the selected stars")
    ap.add_argument("cmd", choices=("s1-list", "extract", "fetch", "label", "sheets"))
    ap.add_argument("--out", type=Path, required=True)
    for k in ("--survivors", "--chain", "--table", "--lock", "--result", "--background"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--level", type=float, default=3.0)
    ap.add_argument("--role", choices=ROLES, default="open")
    ap.add_argument("--no-ztf", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "extract" and None in (a.survivors, a.chain) or a.cmd == "s1-list" and a.table is None:
        ap.error("an input is missing")
    J.low_priority()
    try:
        Q.outside_repo(a.out)
        a.out.mkdir(parents=True, exist_ok=True)
        if a.cmd == "s1-list":
            s1_list(a.table, a.level, a.out)
        elif a.cmd == "extract":
            extract(a.survivors, a.chain, a.out, a.role, a.lock)
        elif a.cmd == "fetch":
            fetch(a.out, a.role, a.lock, not a.no_ztf)
        elif a.cmd == "label":
            label(a.out, a.role, a.lock, a.result)
        else:
            sheets(a.out, a.role, a.lock, a.background)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"{a.cmd} refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
