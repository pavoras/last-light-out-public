"""Step 9: limit on the share of stars with a dim, from the number of selected stars and the completeness.

N stars were searched, k were selected, and a dim of the kind asked for is recovered with completeness C. If a share R of
the stars has such a dim, at least a Poisson number of mean R N C is selected. The limit is the R at which k or fewer are
selected with probability 1 - conf. N is a count and has no error. C comes from planted dims; its uncertainty is given
by bootstrap values C_b, and the probability, not the limit, is averaged::

    mean over b of P(Poisson(R N C_b) <= k) = 1 - conf

P(Poisson(m) <= k) is a convex function of m for m > k, and at the limit every m is well above k. By Jensen's inequality
the average is therefore never below the value at the mean of C, so that the limit is never lower than the one without an
uncertainty. This says nothing about how often the limit covers the true share. ``coverage`` computes that for some cases, in
which C is measured with a normal error of known relative size; an error common to all hosts is not in it.

C is an average over the stars searched. The limit therefore holds if dims are as frequent among stars in which they are hard to
find as among the others; ``harder`` gives it for all dims in the brightness class in which the least can be excluded.

Selected stars without such a dim (chance, other dims, artefacts) only raise k, and with it the limit.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from . import t016 as W

SETS = {"ruwe_given": "RUWE given", "missing_ruwe_allowed": "missing RUWE allowed"}     # completeness: counts of stars
CELLS = ("headline", "least_favourable")
SHARE, YEARS = "fully_inside", "all_starts"
SYMMETRIC = ("gaussian", "gaussian_total")      # duration = full width at half depth; duration = twice that width
MILLION = 1e6


def poisson_interval(k, conf=0.95):
    """Exact two-sided interval of the mean of a Poisson count."""
    a = (1 - conf) / 2
    return float(stats.gamma.ppf(a, k)) if k else 0.0, float(stats.gamma.ppf(1 - a, k + 1))


def upper(k, exposure, conf=0.95):
    """``exposure``: values of N C_b. A value that is no positive number is refused, not left out."""
    e = np.asarray(exposure, float)
    if k < 0 or int(k) != k or e.size == 0 or not (np.isfinite(e) & (e > 0)).all():
        raise ValueError("no number of stars, or a completeness that is not above 0")
    return W.upper_limit(int(k), e, conf)


def star_years(cell, duration, cfg):
    """Length of the range of starts that let a dim touch the data, in years; for the average the mean over the durations."""
    (a, b), (lo, hi) = cfg["data_window_d"], cfg["headline"]["duration_d"]
    return (b - a + ((hi - lo) / math.log(hi / lo) if cell == "headline" else duration)) / W.YEAR


# ------------------------------------------------------------------ inputs of one group of files
def group(role, files, stars, selected, completeness, values, cfg):
    """One group of files, checked: numbers by set, bootstrap values and exposure by (set, shape, convention, cell).

    ``files``: number of files that must have been searched.
    ``stars``: result of ``neighbour_cut.py table`` (applied, files, population, population_sha256).
    ``selected``: result of ``s9_limit.py selected`` (role, population_sha256, search_sha256, selected {"RUWE given", "missing RUWE allowed"}).
    ``completeness``: result of ``s6_completeness.py`` (role, population_sha256, search_sha256, search_settings,
    completeness_settings, code_sha256, least_favourable). ``values``: its bootstrap table, one column per
    "set shape convention cell"."""
    if not stars["applied"] or stars["files"] != files:
        raise ValueError(f"{role}: not the stars of all files after the neighbour cut")
    if {selected["role"], completeness["role"]} != {role}:
        raise ValueError(f"{role}: selected stars or completeness of other files")
    if len({d["population_sha256"] for d in (stars, selected, completeness)}) != 1 or selected["search_sha256"] != completeness["search_sha256"]:
        raise ValueError(f"{role}: the files belong to different population tables or searches")
    n, k = ({a: d[b] for a, b in SETS.items()} for d in (stars["population"], selected["selected"]))
    if not all(isinstance(x, int) and x >= 0 for x in (*n.values(), *k.values())) or not 0 < n["ruwe_given"] <= n["missing_ruwe_allowed"] \
            or not k["ruwe_given"] <= k["missing_ruwe_allowed"] or k["ruwe_given"] > n["ruwe_given"]:
        raise ValueError(f"{role}: impossible numbers of stars")
    where = {(r["hosts_set"], r["shape"], r["convention"]): (r["depth_mag"], r["duration_d"]) for r in completeness["least_favourable"]}
    c, e, least = {}, {}, {}
    for s in SETS:
        for shape in cfg["shapes"]:
            for conv in (SHARE, YEARS):
                least[s, shape, conv] = where[s, shape, conv]
                for cell in CELLS:
                    key = (s, shape, conv, cell)
                    x = np.asarray(values[" ".join(key)], float)
                    if x.size != cfg["bootstrap"] or not (np.isfinite(x) & (x > 0) & (x <= 1)).all():
                        raise ValueError(f"{role}: completeness of {' '.join(key)} missing or outside 0 to 1")
                    c[key] = x
                    e[key] = n[s] * x * (star_years(cell, least[s, shape, conv][1], cfg) if conv == YEARS else 1)
    return {"stars": n, "selected": k, "completeness": c, "exposure": e, "least": least}


# ------------------------------------------------------------------ result
def limits(g, cfg):
    """(rows, {convention: {cell: weakest limit}}), per million stars or star-years."""
    rows, worst = [], {}
    for (s, shape, conv, cell), e in g["exposure"].items():
        r = {"set": s, "shape": shape, "convention": conv, "cell": cell, "stars": g["stars"][s], "selected": g["selected"][s],
             "exposure": float(e.mean()), "limit_per_million": MILLION * upper(g["selected"][s], e, cfg["confidence"])}
        if "completeness" in g:
            r["completeness"] = float(g["completeness"][s, shape, conv, cell].mean())
        if cell == "least_favourable" and "completeness" in g:
            r["depth_mag"], r["duration_d"] = g["least"][s, shape, conv]
        rows.append(r)
        best = worst.setdefault("share of stars" if conv == SHARE else "per star-year", {})
        if cell not in best or r["limit_per_million"] > best[cell]["limit_per_million"]:
            best[cell] = r
    return rows, worst


def harder(g, recovery, table, rows, cfg):
    """Two further limits on the share of stars, each the weakest over shapes and sets, per million stars.

    ``brightness_class``: all dims are in the stars of the brightness class whose recovery has the lowest lower end. N and k stay those of all stars,
    the completeness is the lower end of the interval of that class, since bootstrap values are kept for all hosts together only.
    ``parallax_losses``: dims that lower parallax over error to the limit of the population or less count as not recovered. The
    headline limit is divided by the share of the recovered dims that remains.
    ``recovery``: rows "headline" of the completeness; ``table``: its table, one dict per row; ``rows``: result of ``limits``."""
    first = {(r["set"], r["shape"]): r["limit_per_million"] for r in rows if (r["convention"], r["cell"]) == (SHARE, "headline")}
    seen = {(r["hosts_set"], r["shape"], r["convention"]): r for r in recovery}
    dark, lost, few = [], [], {}
    for s in SETS:
        mine = [r for r in table if r["hosts_set"] == s and str(r["group"]).startswith("G")]
        have = [r for r in mine if (r["set"], r["convention"]) == ("headline", SHARE)]
        few[s] = sorted({r["group"] for r in mine} - {r["group"] for r in have})
        for shape in cfg["shapes"]:
            of = [r for r in have if r["shape"] == shape]
            if not of or not all(0 < r["low"] <= r["recovered"] <= 1 for r in of):
                raise ValueError(f"no completeness by brightness for {s} {shape}")
            r = min(of, key=lambda r: r["low"])
            dark.append({"set": s, "shape": shape, "class": r["group"], "completeness": r["recovered"], "completeness_low": r["low"],
                         "limit_per_million": MILLION * upper(g["selected"][s], [g["stars"][s] * r["low"]], cfg["confidence"])})
            a, b = (seen[s, shape, SHARE][k] for k in ("recovered", "recovered_without_parallax_below_limit"))
            if not 0 < b <= a <= 1:
                raise ValueError(f"no recovery without the losses in parallax for {s} {shape}")
            lost.append({"set": s, "shape": shape, "completeness": a, "completeness_without_losses": b, "limit_per_million": first[s, shape] * a / b})
    out = {k: max(v, key=lambda r: r["limit_per_million"]) for k, v in (("brightness_class", dark), ("parallax_losses", lost))}
    out["brightness_class"]["classes_with_too_few_hosts"] = few[out["brightness_class"]["set"]]
    return out


def up(x, digits=2):
    """Rounded upwards, so that the printed limit is never below the computed one."""
    q = 10.0 ** (math.floor(math.log10(x)) - digits + 1)
    y = round(math.ceil(x / q - 1e-9) * q, 12)
    return f"{y:g}"


def above_order(k, high, conf=0.95):
    """More selected stars than random order explains: k or more have a probability below 1 - conf at its upper end ``high``."""
    return bool(k > 0 and stats.poisson.sf(k - 1, high) < 1 - conf)


def judged_by_order(selected, orders, conf=0.95):
    """{set: more selected than random order explains, by the number of the same set}; None if a set with selected stars has no such
    number. ``orders``: (value, low, high) by set, or None."""
    return {s: False if k == 0 else None if orders[s] is None else above_order(k, orders[s][2], conf) for s, k in selected.items()}


def ending_number(stars, per_million):
    """Smallest whole number above ``per_million`` for this number of stars."""
    return stars * per_million // 1_000_000 + 1


def sentences(g, worst, further, orders, above, gauss, blind=True, left_out=()):
    """The result in words. ``further``: see ``harder``. ``orders``, ``above``: see ``judged_by_order``. ``gauss``: recovery of the
    shapes ``SYMMETRIC``."""
    (n, k), (n2, k2) = ((g["stars"][s], g["selected"][s]) for s in SETS)
    share, years = worst["share of stars"], worst["per star-year"]
    a, b = (up(share[c]["limit_per_million"]) for c in CELLS)
    dark, lost = further["brightness_class"], further["parallax_losses"]
    count = "none was" if k == 0 else "one was" if k == 1 else f"{k} were"
    chance = [f"{o[0]:.1f} ({o[1]:.1f}-{o[2]:.1f})" if o else "not computed" for o in (orders[s] for s in SETS)]
    c = {x: g["completeness"]["ruwe_given", x, SHARE, "headline"].mean() for x in ("box", "fast_fall")}
    out = [] if blind else ["This result is not blind: it comes from the open files, which decide whether the test files are opened."]
    out += [f"Of {n / MILLION:.2f} million main-sequence stars (median G 14.5-19, parallax over error above 10 and RUWE below 1.4 in the "
            f"catalogue, at least 32 visits, no disturbing neighbour) {count} selected; expected from random order of the measurements alone: "
            f"{chance[0]}. With the stars that have no RUWE in the catalogue it is {k2} of {n2 / MILLION:.2f} million; expected from random "
            f"order: {chance[1]}.",
            f"With 95 % confidence fewer than {a} in a million stars with these values in the catalogue had a single dim of 0.2-0.5 mag lasting "
            "300-1,200 d that began and ended within the 5.5 years of data (July 2014 to January 2020), if depths and durations are "
            f"spread evenly in their logarithms, and fewer than {b} in a million if all dims had the least favourable depth and duration tested. "
            "This holds if such dims are as frequent among the stars in which they are harder to find, the faint, the more variable and those with few visits, "
            "as among the others.",
            f"If all of them were in stars of G {dark['class'][1:]}, the brightness class with the lowest assured recovery "
            f"({100 * dark['completeness']:.0f} %, at least {100 * dark['completeness_low']:.0f} %), the limit is {up(dark['limit_per_million'])} "
            "in a million of all stars" + (f"; too few stars with planted dims for a value: G {', '.join(c[1:] for c in dark['classes_with_too_few_hosts'])}"
                                           if dark["classes_with_too_few_hosts"] else "") + ". "
            f"If the dims that lower parallax over error to 10 or less count as not found, it is {up(lost['limit_per_million'])} in a million.",
            "The limits hold for dims of two shapes: the star falls to its full depth at once, stays there and returns at once; or it falls "
            "during the first tenth of the duration and returns during the rest, both evenly in magnitude. The depth is the loss in G magnitude "
            "at the faintest moment, the duration the time from the first to the last moment below the normal level. The weaker limit of the "
            "two shapes, and of the counts with and without stars that have no RUWE, is given. The confidence covers chance in the number "
            "of selected stars and in the measured completeness, not errors in the way dims are planted.",
            f"A symmetric dim (Gaussian in flux) is recovered in {100 * gauss['gaussian']:.0f} % of cases if its width at half depth is "
            f"300-1,200 d, and in {100 * gauss['gaussian_total']:.0f} % if its total length is, taken as twice that width; the two shapes above "
            f"in {100 * c['box']:.0f} and {100 * c['fast_fall']:.0f} %. The limits are not computed for it.",
            f"Per time covered the limit is {up(years['headline']['limit_per_million'])} dims per million star-years "
            f"({up(years['least_favourable']['limit_per_million'])} in the least favourable case)."]
    if k2 == 0:
        out.append("No such star was found; this excludes a larger share, not the existence of such stars.")
    elif any(above.values()):
        which = " and ".join({"ruwe_given": "with a RUWE", "missing_ruwe_allowed": "with a missing RUWE allowed"}[s] for s in SETS if above[s])
        out.append(f"The number of stars {which} is larger than random order allows. The limit is then set by the selected stars and holds "
                   "whatever they are; what they are is said by their labels and the inspection, not by this number.")
    elif None in above.values():
        out.append("The number expected from random order is missing for " + " and for ".join(f"the count \"{SETS[s]}\"" for s in SETS if above[s] is None)
                   + "; whether more stars were selected there than random order allows is not known. None of them is claimed as a dim; all are listed.")
    else:
        out.append("The number is no larger than random order allows. None of the selected stars is claimed as a dim; all are listed.")
    if left_out:
        out.append(f"{len(left_out)} of the files could not be read and are left out of all numbers: {', '.join(left_out)}.")
    return out


# ------------------------------------------------------------------ coverage
def coverage(share, n, c, sd, cfg, seed=0):
    """Probability that the limit lies at or above the true share, for each value of ``share``: (averaged limit, limit without the
    uncertainty). ``c``: true completeness; it is measured with the normal error ``sd``, and the bootstrap values
    scatter around the measured value by the same relative amount: the size of the error is known, its mean is zero. The selected stars are those with a dim only, the least favourable case.
    Computed from the binomial distribution for each measured value; nothing but these values is drawn."""
    rng, s = np.random.default_rng(seed), cfg["simulation"]
    seen = c + sd * rng.standard_normal(s["measured"])
    z = 1 + sd / c * rng.standard_normal(cfg["bootstrap"])
    if min(seen.min(), z.min()) <= 0:
        raise ValueError("completeness too uncertain for this check")
    k = np.arange(s["k_max"] + 1)
    out = []
    for one in ([upper(i, z, cfg["confidence"]) for i in k], [upper(i, [1.0], cfg["confidence"]) for i in k]):
        need = np.asarray(share)[:, None] * n * seen          # the limit is one[k] / (n seen)
        first = np.searchsorted(one, need)                    # smallest k whose limit is high enough
        if first.max() > s["k_max"]:
            raise ValueError("k_max too small")
        out.append(stats.binom.sf(first - 1, n, np.asarray(share)[:, None] * c).mean(1))
    return out
