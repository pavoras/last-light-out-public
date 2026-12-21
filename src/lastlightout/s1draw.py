"""S1 subset: deterministic file draw from the S0 index (PLAN.md S1; D008).

Everything here is a pure function of the index rows and the parameters in
experiments/S1/config.json, so a rerun gives the same draw.

- Sky position of a file: centre of its median level-8 cell, (cell_min + cell_max) // 2,
  from hpx.pix2ang_nest_numpy at nside 256, rotated from ICRS to the J2000 mean
  ecliptic (obliquity 23.4392911 deg; agrees with astropy's BarycentricMeanEcliptic
  to well below 0.01 deg). |beta| in degrees.
- Density: num_rows / n_cells (rows per level-8 cell spanned).
- Strata: |beta| bands x density terciles. Tercile edges are row-weighted quantiles of
  density over all files of the index (held-out files included).
- Draw per stratum: Efraimidis-Spirakis weighted sampling without replacement, weight
  num_rows, key = ln(u) / w with u from sha256(f"{salt}:{path}") (largest key first;
  ln(u)/w orders like u**(1/w)). Files are taken in key order while each next file
  brings the stratum's rows nearer its row target (next file taken iff
  rows so far + rows of next / 2 <= target), and at least min_files_per_stratum. Row targets: row_fraction of all index rows, split over
  strata in proportion to their eligible rows. Files whose cells are all held out are
  not eligible.
- Cut cells (D008): the first and last cell of a drawn file are "cut" when another file
  of the same region and sector spans that cell. Neighbours are not added; cut cells
  are excluded from analysis.
- Development / validation: by level-8 cell, sha256(f"{devval_salt}:{cell}") % 3,
  residue 0 or 1 -> dev, 2 -> val. Only counts leave this module; held-out cells are
  only counted, never listed.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from . import hpx
from .holdout import cell_is_held_out

OBLIQUITY_J2000_DEG = 23.4392911


# ---------------------------------------------------------------- sky position
def icrs_to_ecliptic(ra_deg, dec_deg):
    """(lambda, beta) in degrees, J2000 mean ecliptic; arrays or scalars."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    eps = math.radians(OBLIQUITY_J2000_DEG)
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)
    ye = y * math.cos(eps) + z * math.sin(eps)
    ze = -y * math.sin(eps) + z * math.cos(eps)
    lam = np.degrees(np.arctan2(ye, x)) % 360.0
    beta = np.degrees(np.arcsin(np.clip(ze, -1.0, 1.0)))
    return lam, beta


def median_cell(cell_min, cell_max):
    return (np.asarray(cell_min, dtype=np.int64) + np.asarray(cell_max, dtype=np.int64)) // 2


def abs_beta_of_cells(cells) -> np.ndarray:
    ra, dec = hpx.pix2ang_nest_numpy(hpx.NSIDE_L8, cells)
    return np.abs(icrs_to_ecliptic(ra, dec)[1])


# ---------------------------------------------------------------- hashing
def hash_int(salt: str, key) -> int:
    return int(hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest(), 16)


def hash_unit(salt: str, key) -> float:
    """u in (0, 1) from the first 52 bits of sha256(salt:key)."""
    top = hash_int(salt, key) >> (256 - 52)
    return (top + 0.5) / 2.0**52


def es_key(salt: str, path: str, weight: float) -> float:
    """Efraimidis-Spirakis key ln(u)/w (order-equivalent to u**(1/w))."""
    if weight <= 0:
        return -math.inf
    return math.log(hash_unit(salt, path)) / float(weight)


def devval_of_cell(salt: str, cell: int) -> str:
    return "val" if hash_int(salt, int(cell)) % 3 == 2 else "dev"


# ---------------------------------------------------------------- strata
def weighted_terciles(values, weights) -> tuple[float, float]:
    """Edges e1 <= e2 such that rows with value < e1 hold about 1/3 of the weight
    and rows with value < e2 about 2/3 (lower weighted quantiles)."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.lexsort((np.arange(v.size), v))
    cw = np.cumsum(w[order])
    tot = cw[-1]
    e = []
    for q in (1 / 3, 2 / 3):
        i = int(np.searchsorted(cw, q * tot, side="left"))
        e.append(float(v[order][min(i, v.size - 1)]))
    return e[0], e[1]


def beta_band(abs_beta, edges) -> np.ndarray:
    """Band index 0..len(edges)-2 for edges like [0, 10, 25, 45, 65, 90]."""
    inner = np.asarray(edges[1:-1], dtype=float)
    return np.searchsorted(inner, np.asarray(abs_beta, dtype=float), side="right")


def density_class(density, e1: float, e2: float) -> np.ndarray:
    return np.searchsorted(np.array([e1, e2]), np.asarray(density, dtype=float), side="right")


def stratum_label(band: int, dcls: int) -> str:
    return f"B{band + 1}D{dcls + 1}"


# ---------------------------------------------------------------- cut cells
def cut_edges(files: list[dict]) -> dict[str, tuple[bool, bool]]:
    """path -> (first cell cut, last cell cut) for every file: an edge cell is cut when
    another file of the same (region, sector) spans that cell."""
    by_sector: dict[tuple, list[dict]] = {}
    for f in files:
        by_sector.setdefault((f["region"], int(f["sector"])), []).append(f)
    out = {}
    for group in by_sector.values():
        g = sorted(group, key=lambda f: (int(f["cell_min"]), int(f["cell_max"]), f["path"]))
        for f in g:
            lo, hi = int(f["cell_min"]), int(f["cell_max"])
            first = last = False
            for o in g:
                if o is f:
                    continue
                olo, ohi = int(o["cell_min"]), int(o["cell_max"])
                if olo > hi:
                    break
                if olo <= lo <= ohi:
                    first = True
                if olo <= hi <= ohi:
                    last = True
            out[f["path"]] = (first, last)
    return out


# ---------------------------------------------------------------- draw
@dataclass
class Params:
    salt: str
    devval_salt: str
    beta_edges: list
    row_fraction: float
    min_files_per_stratum: int

    @classmethod
    def from_config(cls, cfg: dict) -> "Params":
        d = cfg["draw"]
        return cls(salt=d["salt"], devval_salt=cfg["devval"]["salt"],
                   beta_edges=list(d["beta_band_edges_deg"]),
                   row_fraction=float(d["row_fraction"]),
                   min_files_per_stratum=int(d["min_files_per_stratum"]))


def annotate(files: list[dict], p: Params) -> tuple[list[dict], dict]:
    """Add abs_beta, density, stratum and eligibility to copies of the index rows."""
    rows = np.array([int(f["num_rows"]) for f in files], dtype=np.int64)
    ncell = np.array([int(f["n_cells"]) for f in files], dtype=np.int64)
    if (ncell <= 0).any():
        raise ValueError("n_cells must be positive")
    dens = rows / ncell
    beta = abs_beta_of_cells(median_cell([f["cell_min"] for f in files],
                                         [f["cell_max"] for f in files]))
    e1, e2 = weighted_terciles(dens, rows)
    band = beta_band(beta, p.beta_edges)
    dcls = density_class(dens, e1, e2)
    out = []
    for i, f in enumerate(files):
        g = dict(f)
        g["abs_beta"] = float(beta[i])
        g["density"] = float(dens[i])
        g["stratum"] = stratum_label(int(band[i]), int(dcls[i]))
        g["eligible"] = int(f["n_heldout_cells"]) < int(f["n_cells"])
        out.append(g)
    return out, {"density_tercile_edges": [e1, e2]}


def all_strata(p: Params) -> list[str]:
    return [stratum_label(b, d) for b in range(len(p.beta_edges) - 1) for d in range(3)]


def draw(files: list[dict], p: Params) -> tuple[list[dict], list[dict], dict]:
    """Returns (drawn files sorted by path, per-stratum table, info)."""
    ann, info = annotate(files, p)
    total_rows = sum(int(f["num_rows"]) for f in ann)
    target_total = p.row_fraction * total_rows
    elig = [f for f in ann if f["eligible"]]
    elig_rows = sum(int(f["num_rows"]) for f in elig)
    by_s: dict[str, list[dict]] = {s: [] for s in all_strata(p)}
    for f in ann:
        by_s[f["stratum"]]  # KeyError guards against labels outside the grid
    for f in elig:
        by_s[f["stratum"]].append(f)
    drawn, table = [], []
    for s in all_strata(p):
        pop = by_s[s]
        pop_all = [f for f in ann if f["stratum"] == s]
        s_rows = sum(int(f["num_rows"]) for f in pop)
        target = target_total * s_rows / elig_rows if elig_rows else 0.0
        keyed = sorted(pop, key=lambda f: (-es_key(p.salt, f["path"], int(f["num_rows"])), f["path"]))
        take, cum = [], 0
        for f in keyed:
            # stop once the next file would leave the rows further from the target
            # than they are now (nearest-to-target), but not below the minimum count
            if len(take) >= p.min_files_per_stratum and cum + int(f["num_rows"]) / 2 > target:
                break
            take.append(f)
            cum += int(f["num_rows"])
        drawn.extend(take)
        table.append({
            "stratum": s,
            "files_index": len(pop_all),
            "rows_index": sum(int(f["num_rows"]) for f in pop_all),
            "files_eligible": len(pop),
            "rows_eligible": s_rows,
            "row_target": round(target),
            "files_drawn": len(take),
            "rows_drawn": cum,
            "bytes_drawn": sum(int(f["bytes"]) for f in take),
        })
    drawn.sort(key=lambda f: f["path"])
    info.update(total_rows=total_rows, target_rows=target_total,
                excluded_fully_held_out=sum(1 for f in ann if not f["eligible"]))
    return drawn, table, info


def mark_cuts(drawn: list[dict], index_files: list[dict]) -> list[dict]:
    """Add cut_first / cut_last to drawn files (neighbours looked up in the full index)."""
    cuts = cut_edges(index_files)
    for f in drawn:
        f["cut_first"], f["cut_last"] = cuts[f["path"]]
    return drawn


def cut_cells(drawn: list[dict]) -> list[tuple[str, str, int]]:
    """(path, edge, cell) for each cut edge; a one-cell file cut on both sides once."""
    out = []
    for f in drawn:
        if f.get("cut_first"):
            out.append((f["path"], "first", int(f["cell_min"])))
        if f.get("cut_last") and not (f.get("cut_first") and int(f["cell_max"]) == int(f["cell_min"])):
            out.append((f["path"], "last", int(f["cell_max"])))
    return out


def cell_counts(f: dict, devval_salt: str, held=cell_is_held_out) -> dict:
    """Per-file cell counts: held-out, cut (open), and dev/val among open uncut cells."""
    lo, hi = int(f["cell_min"]), int(f["cell_max"])
    cut = set()
    if f.get("cut_first"):
        cut.add(lo)
    if f.get("cut_last"):
        cut.add(hi)
    n = {"cells_heldout": 0, "cells_cut_open": 0, "cells_cut_heldout": 0, "cells_dev": 0, "cells_val": 0}
    for c in range(lo, hi + 1):
        h = held(c)
        if c in cut:
            n["cells_cut_heldout" if h else "cells_cut_open"] += 1
        if h:
            n["cells_heldout"] += 1
            continue
        if c in cut:
            continue
        n["cells_" + devval_of_cell(devval_salt, c)] += 1
    return n


def files_txt(drawn: list[dict]) -> bytes:
    return "".join(f["path"] + "\n" for f in sorted(drawn, key=lambda f: f["path"])).encode("ascii")
