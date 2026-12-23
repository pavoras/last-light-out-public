"""T011: coverage of published dips and fades by the Gaia DR4 variability tables.

Usage: py scripts/t011.py sample | resolve | tables | summary

sample   builds the event list from the published tables named in the config
         (experiments/T011/sample.csv); events of ZTF and VVV lists are measured on the
         public light curves of those surveys by the rule in the config
resolve  drops held-out positions, matches the rest to gaia_source (resolved.csv)
tables   queries the DR4 variability tables for the matched ids and the reference sources
summary  definitions, other surveys (estimated), exact binomial intervals (summary.json)

No Gaia light curve is read. Every download gets a line in experiments/T011/manifest.csv.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
from lastlightout import archive, holdout, hpx, testlock  # noqa: E402

EXP = os.path.join(REPO, "experiments", "T011")
RAW = r"D:\LastLightOut\raw\T011"
CFG = json.load(open(os.path.join(EXP, "config.json"), encoding="utf-8"))
W0, W1 = CFG["window_mjd"]
MIND, MINDEP = CFG["min_days_in_window"], CFG["min_depth_mag"]


# ------------------------------------------------------------------ downloads
def log_manifest(url, content):
    p = os.path.join(EXP, "manifest.csv")
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["url", "bytes", "utc", "sha256"])
        w.writerow([" ".join(url.split()), len(content), archive._utc_now(),
                    hashlib.sha256(content).hexdigest()])


def get(url, name, interval=1.0):
    """Download once; the raw body is kept outside the repository."""
    os.makedirs(RAW, exist_ok=True)
    p = os.path.join(RAW, name)
    if os.path.exists(p):
        return open(p, "rb").read()
    r = archive.request(url, timeout=120, retries=4, backoff=10, min_interval=interval)
    with open(p, "wb") as f:
        f.write(r.content)
    log_manifest(url, r.content)
    return r.content


def tap(query, name, ids=None):
    """``ids``: sources of a query for columns that are derived from light curves; those of test
    files are refused before the query and before the stored reply is read."""
    if ids is not None:
        testlock.require_open_ids(ids)
    p = os.path.join(RAW, name + ".csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    df, resp, capped = archive.tap_sync(query, timeout=600, retries=8, backoff=20)
    if capped:
        raise RuntimeError(f"row cap reached: {name}")
    log_manifest(resp.url, resp.content)
    df.to_csv(p, index=False)
    return df


def member(key, name=None):
    s = CFG["sources"][key]
    b = get(s["url"], key + ".tgz")
    with tarfile.open(fileobj=io.BytesIO(b)) as t:
        for m in t.getmembers():
            if m.name.lstrip("./") == (name or s["member"]):
                return t.extractfile(m).read().decode("utf-8", "replace")
    raise KeyError(name or s["member"])


# ------------------------------------------------------------------ event rule
def longest_event(mjd, mag, rule):
    """Longest faint run inside the window: (start, end, depth, baseline) or None."""
    if len(mjd) < rule["min_nights"]:
        return None
    s = pd.Series(mag).groupby(np.floor(mjd)).median()
    t, m = s.index.to_numpy(float), s.to_numpy()
    base = float(np.median(m))
    h = rule["running_window_d"] / 2
    run = np.array([np.median(m[(t >= x - h) & (t <= x + h)]) for x in t])
    best, i = None, 0
    ok = (run - base >= rule["faint_by_mag"]) & (t >= W0) & (t <= W1)
    while i < len(t):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and ok[j + 1] and t[j + 1] - t[j] <= rule["max_gap_d"]:
            j += 1
        if j - i + 1 >= rule["min_nights"] and t[j] - t[i] >= MIND:
            if best is None or t[j] - t[i] > best[1] - best[0]:
                best = (t[i], t[j], float(np.median(m[i:j + 1]) - base), base)
        i = j + 1
    return best


def ztf_event(ra, dec):
    r = CFG["ztf_rule"]
    url = f"{r['url']}?ra={ra:.6f}&dec={dec:.6f}&radius_arcsec={r['radius_arcsec']}"
    o = json.loads(get(url, f"ztf_{ra:.5f}_{dec:.5f}.json", 0.5))
    lc = [(x["mjd"], x["mag"]) for v in o.values() if v["meta"]["filter"] == r["filter"] for x in v["lc"]]
    if not lc:
        return None
    lc = np.array(sorted(lc))
    return longest_event(lc[:, 0], lc[:, 1], r)


def nums(s):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]


def sexa(ra, dec):
    def f(s):
        d = re.findall(r"\d+", re.sub(r"\\(rm|zdot)\b", "", s))
        return int(d[0]) + int(d[1]) / 60 + float(d[2] + "." + (d[3] if len(d) > 3 else "0")) / 3600
    return f(ra) * 15, (-1 if "-" in dec else 1) * f(dec)


def tex_rows(txt, start):
    return [[c.strip() for c in ln.split("&")] for ln in txt.splitlines()
            if re.match(start, ln.strip()) and "&" in ln]


# ------------------------------------------------------------------ sample
def sample():
    ev, counts = [], {}

    def add(key, name, ra, dec, t0, t1, depth, date=None, periodic=False):
        ev.append(dict(source=key, group=CFG["sources"][key]["group"], name=name, ra=ra, dec=dec,
                       start_mjd=t0, end_mjd=t1, depth_mag=depth, throughout=date == "throughout",
                       tab_period=periodic))

    txt = member("asassn_slow")
    rows = [ln.replace("$", "").split(",") for ln in txt.splitlines()[1:] if ln.strip()]
    counts["asassn_slow"] = len(rows)
    yr = (W1 - W0) / 365.25
    for r in rows:
        m = re.search(r"J(\d{2})(\d{2})(\d{4})([+-])(\d{2})(\d{2})(\d{3})", r[1])
        try:
            slope, dg = float(r[3]), float(r[4])
        except ValueError:
            continue
        if not m or slope * yr < MINDEP or dg < 0.3 or r[5] == "Novae":
            continue
        g = m.groups()
        ra = 15 * (int(g[0]) + int(g[1]) / 60 + int(g[2]) / 360000)
        dec = (1 if g[3] == "+" else -1) * (int(g[4]) + int(g[5]) / 60 + int(g[6]) / 36000)
        add("asassn_slow", "2M" + m.group(0), ra, dec, W0, W1, slope * yr, "throughout",
            r[6].replace(".", "").isdigit())

    t = tex_rows(member("asassn_dippers"), r"J\d{6}\$")
    t = [r for r in t if len(r) == 9]
    counts["asassn_dippers"] = len(t)
    for r in t:
        d, m, y = re.search(r"(\d\d)/(\d\d)/(\d{4})", r[7]).groups()
        t0 = pd.Timestamp(f"{y}-{m}-{d}").to_julian_date() - 2400000.5
        dur, dep = nums(r[5])[0], nums(r[8])[0]
        if dur >= MIND and dep >= MINDEP and t0 >= W0 and min(t0 + dur, W1) - t0 >= MIND:
            add("asassn_dippers", r[0].replace("$", ""), float(r[1]), float(r[2]), t0,
                min(t0 + dur, W1), dep)

    def ztf_list(key, lst):
        counts[key] = len(lst)
        for n, ra, dec in lst:
            e = ztf_event(ra, dec)
            if e:
                add(key, n, ra, dec, e[0], e[1], e[2])

    ztf_list("ztf_ms_dippers", [(r[0], float(r[1]), float(r[2]))
                                for r in tex_rows(member("ztf_ms_dippers"), r"\d{16,20} *&")])
    s = CFG["sources"]["ztf_nap_yso"]
    d = pd.read_csv(io.BytesIO(get(s["url"], "ztf_nap_yso.csv")))
    ztf_list("ztf_nap_yso", list(zip(d.ID, d.RA, d.DEC)))
    names = []
    for r in tex_rows(member("ztf_vyscl"), r"[A-Z]"):
        if len(r) == 4 and "checkmark" in r[1] and r[0] not in ("Object Name",):
            names.append(r[0])
    lst = []
    for n in names:
        q = "RX J2338+431" if "2338" in n else n
        u = "https://vsx.aavso.org/index.php?view=api.object&format=json&ident=" + q.replace("+", "%2B").replace(" ", "+")
        o = json.loads(get(u, "vsx_" + re.sub(r"\W", "_", q) + ".json"))["VSXObject"]
        if not o:
            print("no VSX position:", n)
            continue
        if (float(o["RA2000"]), float(o["Declination2000"])) not in [x[1:] for x in lst]:
            lst.append((n, float(o["RA2000"]), float(o["Declination2000"])))
    ztf_list("ztf_vyscl", lst)

    b = get(CFG["sources"]["vvv_dipping"]["url"], "vvv_dipping.tgz")
    n = 0
    with tarfile.open(fileobj=io.BytesIO(b)) as tf:
        files = {os.path.basename(m.name): m for m in tf.getmembers() if "2dp" in m.name}
        for ln in member("vvv_dipping").splitlines():
            m = re.match(r'\s*(\d+)\s+"(VVV[^"]*)"\s+(?:"[^"]*"|\S+)\s+([\d.]+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s+\S+\s+"(Dipping [^"]*)"', ln)
            if not m:
                continue
            n += 1
            f = [k for k in files if re.match(rf"sf{m[1]}_LC_", k)]
            if not f:
                print("no light curve:", m[2])
                continue
            a = tf.extractfile(files[f[0]]).read().decode()
            # two layouts: Ks only, or one row per band with the band name last
            head = next(x for x in a.splitlines() if x.startswith("#") or "MJD" in x).replace("#", " ").split()
            x = [r.split() for r in a.splitlines() if r.strip() and r.split()[0][0].isdigit()]
            if "Filter" in head:
                x = [r for r in x if r[-1] == "Ks"]
            k = 1
            arr = np.array([[float(r[0]), float(r[k])] for r in x])
            arr = arr[np.isfinite(arr[:, 1]) & (arr[:, 1] > 0) & (arr[:, 1] < 30)]
            e = longest_event(arr[:, 0], arr[:, 1], CFG["vvv_rule"])
            if e:
                add("vvv_dipping", m[2], float(m[3]), float(m[4]), e[0], e[1], e[2])
    counts["vvv_dipping"] = n

    rows = tex_rows(member("ogle_cbo"), r"OGLE-CBO-\d+")
    pos = {r[0]: sexa(r[1], r[2]) for r in rows if "arcd" in "".join(r[1:3])}
    counts["ogle_cbo"] = len(pos)
    for r in rows:
        if len(r) == 7 and "arcd" not in r[2]:
            per = float(re.sub(r"\\hphantom\{0\}|[^\d.]", "", r[1]))
            wid, amp = nums(r[5])[0] / 100, nums(r[4])[0]
            if per * wid >= MIND and amp >= MINDEP:
                add("ogle_cbo", r[0], *pos[r[0]], W0, W1, amp, "throughout", True)

    txt = member("ztf_cbo")
    grab = lambda k: re.findall(r"\\multicolumn\{2\}\{c\}\{(\$[^$]*\$)\}", next(x for x in txt.splitlines() if x.startswith(k)))
    ras, decs = grab("RA$_"), grab("Dec$_")
    counts["ztf_cbo"] = len(ras)
    for r in tex_rows(txt, r"ZTF-CBO-\d"):
        if len(r) == 5 and nums(r[3])[0] >= MIND:
            i = int(r[0].split("-")[-1]) - 1
            add("ztf_cbo", r[0], *sexa(ras[i], decs[i]), W0, W1, 1.0, "throughout", True)

    s = CFG["sources"]["rcb"]
    p = pd.read_csv(io.BytesIO(get(s["url_positions"], "rcb_pos.csv")), skipinitialspace=True)
    norm = lambda x: re.sub(r"[^A-Za-z0-9]", "", x).lower()
    pos = {norm(a): (b, c) for a, b, c in zip(p["name"], p.ra, p.dec)}
    z = zipfile.ZipFile(io.BytesIO(get(s["url"], "rcb.zip")))
    fl = [x for x in z.namelist() if x.endswith("_declines.csv") and "__MACOSX" not in x]
    counts["rcb"] = len(fl)
    for x in fl:
        nm = os.path.basename(x)[:-len("_declines.csv")]
        q = pd.read_csv(z.open(x)).dropna(subset=["onset", "end"])
        a = (q.onset - 2400000.5).clip(lower=W0)
        e = (q.end - 2400000.5).clip(upper=W1)
        if len(q) and (e - a).max() >= MIND:
            if norm(nm) not in pos:
                print("no position:", nm)
                continue
            i = (e - a).idxmax()
            add("rcb", nm, *pos[norm(nm)], a[i], e[i], np.nan)

    for key in ("ztf_ulens_a", "ztf_ulens_b"):
        s, n = CFG["sources"][key], 0
        if key.endswith("a"):
            rr = [(r[0], r[2], r[3], r[4], r[6]) for f in s["members"] for r in tex_rows(member(key, f), r"ZTF")]
        else:
            rows = tex_rows(member(key), r"ZTF")
            pp = {r[0]: (r[1], r[2]) for r in rows if len(r) == 6 and re.match(r"[\d.]+$", r[1])}
            rr = [(r[0], *pp[r[0]], r[2], r[3]) for r in rows if len(r) >= 9 and r[0] in pp]
            rr = list({r[0]: r for r in rr[::-1]}.values())
        for nme, ra, dec, t0, te in rr:
            n += 1
            t0, te = nums(t0)[0] + 2450000 - 2400000.5, nums(te)[0]
            if te >= 50 and W0 <= t0 <= W1:
                add(key, nme, float(ra), float(dec.replace("--", "-")), max(t0 - te, W0), min(t0 + te, W1), np.nan)
        counts[key] = n

    d = pd.DataFrame(ev)
    c = SkyCoord(d.ra.values, d.dec.values, unit="deg")
    keep = []
    for i in range(len(d)):
        keep.append(not any(c[i].separation(c[k]).arcsec < CFG["dedupe_arcsec"] for k in np.flatnonzero(keep)))
    print("listed:", counts)
    print("duplicates removed:", int((~np.array(keep)).sum()))
    d = d[keep].round({"ra": 6, "dec": 6, "start_mjd": 1, "end_mjd": 1, "depth_mag": 3})
    d.to_csv(os.path.join(EXP, "sample.csv"), index=False)
    json.dump({"listed": counts, "events": d.source.value_counts().to_dict(),
               "duplicates_removed": int((~np.array(keep)).sum())},
              open(os.path.join(EXP, "sample_counts.json"), "w"), indent=1)
    print(d.source.value_counts().to_dict())


# ------------------------------------------------------------------ resolve
def resolve():
    d = pd.read_csv(os.path.join(EXP, "sample.csv"))
    held = np.array([holdout.cell_is_held_out(int(np.atleast_1d(hpx.cell8_of_radec(a, b))[0]))
                     for a, b in zip(d.ra, d.dec)])
    counts = {"held_out_dropped": d[held].source.value_counts().to_dict()}
    d = d[~held].reset_index(drop=True)
    rad = CFG["match"]["cone_arcsec"] / 3600
    got = []
    for k in range(0, len(d), 20):
        q = " OR ".join(f"1=CONTAINS(POINT(ra,dec),CIRCLE({a:.6f},{b:.6f},{rad:.7f}))"
                        for a, b in zip(d.ra[k:k + 20], d.dec[k:k + 20]))
        got.append(tap("SELECT source_id, ref_epoch, ra, dec, pmra, pmdec, phot_g_mean_mag "
                       f"FROM {CFG['match']['table']} WHERE {q}",
                       "cone_" + hashlib.sha256(q.encode()).hexdigest()[:12]))
    g = pd.concat([x for x in got if len(x)]).drop_duplicates("source_id")
    h = holdout.is_held_out(g.source_id.to_numpy(np.int64))
    g = g[~h].reset_index(drop=True)
    out, late = [], 0
    for r in d.itertuples():
        ep = CFG["match"]["list_epoch"][r.source]
        dt = ep - g.ref_epoch
        cd = math.cos(math.radians(r.dec))
        dx = ((g.ra - r.ra + 180) % 360 - 180) * cd * 3600 + g.pmra.fillna(0) * dt / 1000
        dy = (g.dec - r.dec) * 3600 + g.pmdec.fillna(0) * dt / 1000
        sep = np.hypot(dx, dy)
        c = g.assign(sep=sep)[sep < CFG["match"]["accept_arcsec"]].sort_values("sep")
        o = dict(source_id=0, g=np.nan, sep=np.nan, ambiguous=False)
        if len(c):
            b = c.iloc[0]
            o = dict(source_id=int(c.source_id.iloc[0]), g=b.phot_g_mean_mag, sep=round(b.sep, 3),
                     ambiguous=bool((c.phot_g_mean_mag.iloc[1:] < b.phot_g_mean_mag + 2).any()))
        out.append(o)
    d = pd.concat([d, pd.DataFrame(out)], axis=1)
    counts["unmatched"] = d[d.source_id == 0].source.value_counts().to_dict()
    counts["ambiguous"] = int(d.ambiguous.sum())
    d = pd.concat([d[d.source_id == 0], d[d.source_id > 0].drop_duplicates("source_id")]).sort_index()
    d.to_csv(os.path.join(EXP, "resolved.csv"), index=False)
    json.dump(counts, open(os.path.join(EXP, "resolve_counts.json"), "w"), indent=1)
    print(counts, len(d))


# ------------------------------------------------------------------ tables
def tables():
    d = pd.read_csv(os.path.join(EXP, "resolved.csv"))
    ids = d.source_id[d.source_id > 0].astype(np.int64).to_numpy()
    if holdout.is_held_out(ids).any():
        raise RuntimeError("held-out id in the list")
    vs = ("source_id, num_selected_g_fov, time_duration_g_fov, median_mag_g_fov, range_mag_g_fov, "
          "trimmed_range_mag_g_fov, std_dev_mag_g_fov, skewness_mag_g_fov, abbe_mag_g_fov, "
          "std_dev_over_rms_err_mag_g_fov, " + ", ".join(
              "in_vari_" + x for x in ("classifier_result", "unsupervised", "agn", "cepheid", "compact_companion",
                                       "eclipsing_binary", "flaring_star", "long_period_variable", "microlensing",
                                       "planetary_transit", "pms_oscillator", "rotation_modulation", "rrlyrae",
                                       "short_timescale", "yso")))
    want = {
        "vari_summary": ("source_id", vs),
        "vari_classifier_result": ("source_id", "source_id, classifier_best_class_name, classifier_best_class_prob, prob_rcb, prob_other"),
        "all_source_flags": ("source_id", "source_id, phot_variable_flag, phot_variable_best_class, phot_variable_score, has_epoch_photometry"),
        "all_source_photometry": ("source_id", "source_id, phot_g_mean_mag, phot_g_n_obs, phot_g_flux_standard_deviation, phot_g_flux_median, phot_g_pc05, phot_g_pc95"),
        "science_alerts": ("source_id", "source_id, name"),
        "alerts_mixedin_sourceids": ("mixed_in_source_id", "mixed_in_source_id, alert_source_id")}
    for t, (key, cols) in want.items():
        parts = []
        for k in range(0, len(ids), 150):
            s = ",".join(map(str, ids[k:k + 150]))
            parts.append(tap(f"SELECT {cols} FROM gaiadr4.{t} WHERE {key} IN ({s})",
                             f"{t}_" + hashlib.sha256((cols + s).encode()).hexdigest()[:12], ids[k:k + 150]))
        r = pd.concat([x for x in parts if len(x)] or parts[:1])
        r.to_csv(os.path.join(RAW, f"res_{t}.csv"), index=False)
        print(t, len(r), "rows for", len(ids), "ids")
    # reference sources: open cells only, drawn before any query
    c = CFG["reference"]
    rng = np.random.default_rng(c["seed"])
    n = {"low": [], "high": []}
    for cell in rng.permutation(holdout.N_CELLS_L8):
        if holdout.cell_is_held_out(int(cell)):
            continue
        ra, dec = hpx.pix2ang_nest_numpy(256, np.array([cell]))
        b = abs(SkyCoord(ra, dec, unit="deg").galactic.b.deg[0])
        k = "low" if b < c["b_split_deg"] else "high"
        if len(n[k]) < c[f"cells_{k}_b"]:
            n[k].append(int(cell))
        if all(len(n[x]) == c[f"cells_{x}_b"] for x in n):
            break
    refs = []
    for k, cells in n.items():
        for a in range(0, len(cells), 50):
            rg = " OR ".join(f"source_id BETWEEN {x * 2**43} AND {(x + 1) * 2**43 - 1}" for x in cells[a:a + 50])
            q = ("SELECT source_id, phot_g_mean_mag, phot_g_n_obs, phot_g_flux_standard_deviation, phot_g_flux_median "
                 f"FROM gaiadr4.all_source_photometry WHERE ({rg}) AND in_gaia_source = 'true' AND (phot_g_mean_mag < {c['bright_limit']} OR "
                 f"(phot_g_mean_mag < {c['faint_limit']} AND MOD(random_index_as, {c[f'faint_mod_{k}_b']}) = 0))")
            lo, hi, _, test = testlock.ranges()
            for x in cells[a:a + 50]:        # a cell that touches a test file is not asked for
                testlock.require_open_ids(lo[test & (lo < (x + 1) * 2**43) & (hi >= x * 2**43)])
            refs.append(tap(q, f"ref_{k}_{a}").assign(b=k))
    r = pd.concat(refs)
    if holdout.is_held_out(r.source_id.to_numpy(np.int64)).any():
        raise RuntimeError("held-out reference source")
    r.to_csv(os.path.join(RAW, "res_reference.csv"), index=False)
    print("reference", len(r))


# ------------------------------------------------------------------ summary
def ci(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 3), round(hi, 3)]


def truth(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "t"])


def other_surveys(r):
    """Estimated: surveys other than the discovering one that could decide the event."""
    o, out = CFG["other_surveys"], []
    depth = r.depth_mag if np.isfinite(r.depth_mag) else 1.0
    for s in ("ASAS-SN", "ZTF", "ATLAS"):
        c = o[s]
        if s in CFG["sources"][r.source]["survey"] or not c["dec"][0] <= r.dec <= c["dec"][1]:
            continue
        faint = r.g + (depth if r.group != "microlensing" else 0)
        if not c["mag"][0] <= r.g <= c["mag"][-1] or faint > c["mag"][-1] + 0.5:
            continue
        sig = np.interp(faint, c["mag"], c["sigma"])
        st = c["start_mjd_north"] if r.dec > 0 else c["start_mjd_south"]
        if r.source == "asassn_slow":
            dep = depth * max(0.0, W1 - max(st, W0)) / (W1 - W0)
            if W1 - st >= 365 and sig <= dep * o["precision_fraction_of_depth"]:
                out.append(s)
            continue
        ins = r.end_mjd - max(r.start_mjd, st)
        outs = max(0, r.start_mjd - st) + o["end_mjd"] - max(r.end_mjd, st)
        if ins >= o["min_days_inside"] and outs >= o["min_days_outside"] and sig <= depth * o["precision_fraction_of_depth"]:
            out.append(s)
    return "+".join(out)


def summary():
    d = pd.read_csv(os.path.join(EXP, "resolved.csv"))
    d = d[d.source_id > 0].copy()
    rd = lambda t: pd.read_csv(os.path.join(RAW, f"res_{t}.csv"))
    v = rd("vari_summary")
    d["A"] = ~d.source_id.isin(v.source_id)
    flags = [c for c in v.columns if c.startswith("in_vari_") and c not in CFG["specific_flags_excluded"]]
    v["specific"] = np.column_stack([truth(v[c]) for c in flags]).any(axis=1)
    v["specific_tables"] = ["+".join(f[8:] for f in flags if str(getattr(r, f)).lower() in ("true", "1")) for r in v.itertuples()]
    v["ulens"] = truth(v.in_vari_microlensing)
    d = d.merge(v.drop(columns=[c for c in v.columns if c.startswith("in_vari_")]), on="source_id", how="left")
    # several classifier rows per source are possible: one row each, RCB first, then the most probable class
    k = rd("vari_classifier_result")
    k = (k.assign(_r=~k.classifier_best_class_name.eq("RCB"), _p=-k.classifier_best_class_prob.fillna(-1))
         .sort_values(["_r", "_p"]).drop_duplicates("source_id").drop(columns=["_r", "_p"]))
    d = d.merge(k, on="source_id", how="left", validate="one_to_one")
    d = d.merge(rd("all_source_flags"), on="source_id", how="left")
    d = d.merge(rd("all_source_photometry"), on="source_id", how="left")
    al = set(rd("science_alerts").source_id) | set(rd("alerts_mixedin_sourceids").mixed_in_source_id)
    d["alert"] = d.source_id.isin(al)
    spec, ul = d.specific.eq(True), d.ulens.eq(True)
    d["B_any"] = ~(d.classifier_best_class_name.notna() | spec | d.alert)
    d["B_dip"] = ~(d.classifier_best_class_name.eq("RCB") | ul | d.alert)
    c = CFG["reference"]
    ref = rd("reference")
    ref["rel"] = ref.phot_g_flux_standard_deviation / ref.phot_g_flux_median
    ref = ref[np.isfinite(ref.rel) & (ref.rel > 0)]
    d["rel"] = d.phot_g_flux_standard_deviation / d.phot_g_flux_median
    gal = SkyCoord(d.ra.values, d.dec.values, unit="deg")
    d["b_class"] = np.where(np.abs(gal.galactic.b.deg) < c["b_split_deg"], "low", "high")
    thr = []
    for r in d.itertuples():
        x = ref[ref.b == r.b_class]
        w = c["g_bin"] / 2
        s = x[(x.phot_g_mean_mag - r.g).abs() <= w]
        while len(s) < c["min_per_bin"] and w < 3:
            w += 0.25
            s = x[(x.phot_g_mean_mag - r.g).abs() <= w]
        thr.append(s.rel.quantile(c["quantile"]))
    d["rel_p99_ref"] = thr
    d["C"] = ~(d.rel > d.rel_p99_ref)
    d["D"] = ~((d.num_selected_g_fov >= 20) & (d.skewness_mag_g_fov > 0.8) & (d.range_mag_g_fov > 0.25))
    d["g_bin"] = pd.cut(d.g, [-9] + CFG["bins"]["g_edges"] + [99], labels=CFG["bins"]["g_labels"], right=False).astype(str)
    lmc, smc = SkyCoord(80.9, -69.8, unit="deg"), SkyCoord(13.2, -72.8, unit="deg")
    d["sky"] = np.where((gal.separation(lmc).deg < 6) | (gal.separation(smc).deg < 4), "MC", "|b| " + d.b_class)
    mid = (d.start_mjd + d.end_mjd) / 2
    d["date"] = np.where(d.throughout, "throughout", np.where(mid < CFG["date_split_mjd"], "before 2018-03", "after 2018-03"))
    d["other_surveys_est"] = [other_surveys(r) for r in d.itertuples()]
    d["decidable_est"] = d.other_surveys_est != ""

    def tab(x):
        o = {"n": len(x)}
        for k in ("A", "B_any", "B_dip", "C", "D"):
            o[k] = {"absent": int(x[k].sum()), "share": round(float(x[k].mean()), 3) if len(x) else None, "ci95": ci(int(x[k].sum()), len(x))}
        q = int(x.decidable_est.sum())
        o["decidable_est"] = {"n": q, "share": round(q / len(x), 3) if len(x) else None, "ci95": ci(q, len(x))}
        return o
    main = d[d.group.isin(["main", "main_yso", "main_cv"])]
    res = {"groups": {k: tab(x) for k, x in d.groupby("group")}, "sources": {k: tab(x) for k, x in d.groupby("source")},
           "main_all": tab(main), "main_14.5_19": tab(main[(main.g >= 14.5) & (main.g < 19)]),
           "main_without_tabulated_period": tab(main[~main.tab_period])}
    for nm, x in (("main", main), ("rcb", d[d.group == "rcb"]), ("all_dimmings", d[d.group != "microlensing"])):
        for col in ("g_bin", "date", "sky"):
            res[f"{nm}_by_{col}"] = {k: tab(y) for k, y in x.groupby(col)}
    res["classes_main"] = main.classifier_best_class_name.fillna("none").value_counts().to_dict()
    res["phot_variable_flag"] = d.groupby("group").phot_variable_flag.value_counts().unstack(fill_value=0).to_dict("index")
    json.dump(res, open(os.path.join(EXP, "summary.json"), "w"), indent=1, default=int)
    keep = ["source", "group", "name", "source_id", "ra", "dec", "g", "ambiguous", "start_mjd", "end_mjd", "depth_mag", "date", "sky",
            "phot_variable_flag", "classifier_best_class_name", "classifier_best_class_prob", "specific_tables", "alert",
            "num_selected_g_fov", "range_mag_g_fov", "std_dev_mag_g_fov", "skewness_mag_g_fov", "rel", "rel_p99_ref",
            "A", "B_any", "B_dip", "C", "D", "other_surveys_est"]
    d[keep].round(5).to_csv(os.path.join(EXP, "events.csv"), index=False)
    for k in ("main_all", "main_14.5_19", "main_without_tabulated_period"):
        print(k, json.dumps(res[k]))
    for k in res:
        if "_by_" in k or k in ("groups", "sources"):
            print("##", k)
            for a, o in res[k].items():
                print(f"  {a:16s} n={o['n']:3d} " + " ".join(f"{q}={o[q]['absent']}{o[q]['ci95']}" for q in ("A", "B_any", "B_dip", "C", "D")) + f" dec={o['decidable_est']['n']}")
    print(res["classes_main"], res["phot_variable_flag"])


if __name__ == "__main__":
    {"sample": sample, "resolve": resolve, "tables": tables, "summary": summary}[sys.argv[1]]()
