"""F1 source selection (PLAN.md v0.2, F1; ledger T001): grid, queries, picking.

Each position is one HEALPix level-8 (nested) cell that is not held out. The archive is
asked only for source_ids inside that cell (source_id BETWEEN cell*2**43 AND
(cell+1)*2**43 - 1), so held-out sources are never requested.

Network calls are not made here; the caller passes a query function.
Hold-out membership is decided only by ``lastlightout.holdout``.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .holdout import CELL_SHIFT, N_CELLS_L8, cell_is_held_out, is_held_out
from .hpx import CELL_AREA_DEG2_L8, cell8_of_radec

# pandas (and astropy for the coordinate transform) are imported inside the functions
# that need them, so the numpy-only helpers work without them.

MAG_BIN_LABELS = ["G<=15", "15<G<=17", "17<G<=19", "19<G<=20.5"]
CELL_AREA_DEG2 = CELL_AREA_DEG2_L8
MAX_REDRAWS = 1000


# ------------------------------------------------------------------------- grid
def beta_band_edges(n_bands: int, scheme: str = "equal_area") -> np.ndarray:
    """|ecliptic latitude| band edges in degrees.

    equal_area: edges at asin(k/n), so each band covers the same sky area.
    equal_width: edges at k*90/n.
    """
    k = np.arange(n_bands + 1) / n_bands
    if scheme == "equal_area":
        return np.degrees(np.arcsin(k))
    if scheme == "equal_width":
        return 90.0 * k
    raise ValueError(scheme)


def make_grid(n_bands: int = 5, n_lon_bins: int = 6, n_per_cell: int = 5, seed: int = 0,
              band_scheme: str = "equal_area"):
    """Random positions, uniform on the sphere within each (|beta| band, lambda bin) grid
    cell, each tied to the HEALPix level-8 cell that contains it.

    Hemispheres are balanced: per grid cell ceil(n/2) north if (band + lon_bin) is even,
    else floor(n/2) north; the assignment order is shuffled.
    A centre whose level-8 cell is held out, or already used by an earlier position, is
    drawn again from the same generator (same band, longitude bin and hemisphere), so
    the grid is deterministic for a given seed. ``n_redraws`` counts the redraws.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    edges = beta_band_edges(n_bands, band_scheme)
    rows, used = [], set()
    pid = 0
    for b in range(n_bands):
        s_lo, s_hi = math.sin(math.radians(edges[b])), math.sin(math.radians(edges[b + 1]))
        for l in range(n_lon_bins):
            n_north = math.ceil(n_per_cell / 2) if (b + l) % 2 == 0 else n_per_cell // 2
            signs = np.array([1] * n_north + [-1] * (n_per_cell - n_north))
            rng.shuffle(signs)
            for j in range(n_per_cell):
                for redraw in range(MAX_REDRAWS):
                    u = rng.uniform(s_lo, s_hi)
                    beta = signs[j] * math.degrees(math.asin(u))
                    lam = rng.uniform(l * 360.0 / n_lon_bins, (l + 1) * 360.0 / n_lon_bins)
                    ra, dec = ecliptic_to_icrs([lam], [beta])
                    ra, dec = float(ra[0]), float(dec[0])
                    cell = cell8_of_radec(ra, dec)
                    if cell not in used and not cell_is_held_out(cell):
                        break
                else:
                    raise RuntimeError("no usable level-8 cell found")
                used.add(cell)
                rows.append(dict(pos_id=pid, beta_band=b, lon_bin=l,
                                 hemisphere="N" if signs[j] > 0 else "S",
                                 ecl_lon=lam, ecl_lat=beta, ra=ra, dec=dec,
                                 cell=int(cell), n_redraws=redraw))
                pid += 1
    return pd.DataFrame(rows)


def ecliptic_to_icrs(lon_deg, lat_deg):
    from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
    import astropy.units as u
    c = SkyCoord(lon=np.asarray(lon_deg) * u.deg, lat=np.asarray(lat_deg) * u.deg,
                 frame=BarycentricMeanEcliptic(equinox="J2000")).icrs
    return c.ra.deg, c.dec.deg


# ---------------------------------------------------------------------- queries
SELECT_COLS = ["source_id", "phot_g_mean_mag", "random_index"]
COUNT_COLS = ["n"]


def cell_id_range(cell: int) -> tuple[int, int]:
    """Inclusive source_id range of a level-8 cell."""
    cell = int(cell)
    if not 0 <= cell < N_CELLS_L8:
        raise ValueError(f"cell {cell} out of range")
    return cell * CELL_SHIFT, (cell + 1) * CELL_SHIFT - 1


def _cell_where(cell: int, g_max: float) -> str:
    """WHERE clause for one level-8 cell. Held-out cells are refused: never queried."""
    if cell_is_held_out(cell):
        raise ValueError(f"cell {cell} is held out; it must not be queried")
    lo, hi = cell_id_range(cell)
    return f"source_id BETWEEN {lo} AND {hi} AND phot_g_mean_mag <= {g_max:g}"


def cell_query(cell: int, g_max: float) -> str:
    return (f"SELECT {', '.join(SELECT_COLS)} FROM gaiadr4.gaia_source "
            f"WHERE {_cell_where(cell, g_max)} ORDER BY random_index")


def cell_count_query(cell: int, g_max: float) -> str:
    return f"SELECT COUNT(*) AS n FROM gaiadr4.gaia_source WHERE {_cell_where(cell, g_max)}"


def check_cell_response(df, cell: int) -> None:
    """Raise unless every returned source lies in ``cell`` and none is held out.
    Applied to every TAP response before anything from it is written."""
    sid = df["source_id"].to_numpy()
    if len(sid) and sid.dtype.kind not in "iu":
        raise AssertionError(f"source_id column is not integer ({sid.dtype})")
    sid = sid.astype(np.int64)
    if len(sid) and is_held_out(sid).any():
        raise AssertionError("TAP response contains held-out sources")
    lo, hi = cell_id_range(cell)
    if len(sid) and ((sid < lo) | (sid > hi)).any():
        raise AssertionError(f"TAP response contains sources outside cell {cell}")


# ---------------------------------------------------------------------- picking
def mag_bin(g, edges) -> np.ndarray:
    """Right-closed bins: edges [15,17,19,20.5] -> G<=15, 15<G<=17, 17<G<=19, 19<G<=20.5.
    Values above the last edge get -1."""
    g = np.asarray(g, dtype=float)
    b = np.searchsorted(np.asarray(edges, dtype=float), g, side="left")
    b[(b >= len(edges)) | ~np.isfinite(g)] = -1
    return b


def allocate(available, total: int) -> np.ndarray:
    """Spread ``total`` slots over bins: equal quota first, then the remainder
    round-robin (bin order) over bins that still have sources."""
    available = np.asarray(available, dtype=int)
    n = len(available)
    take = np.minimum(available, total // n)
    left = total - take.sum()
    while left > 0 and (take < available).any():
        for i in range(n):
            if left > 0 and take[i] < available[i]:
                take[i] += 1
                left -= 1
    return take


def pick_position(cell_df, mag_edges, n_per_pos: int, rng):
    """From one cell result (DataFrame: source_id, phot_g_mean_mag) pick up to n_per_pos
    sources spread over magnitude bins. Returns (picked, counts).
    Held-out sources cannot be present (only non-held-out cells are queried); if any
    are, this raises."""
    import pandas as pd
    sid = cell_df["source_id"].to_numpy(dtype=np.int64)
    if len(sid) and is_held_out(sid).any():
        raise AssertionError("held-out sources in a cell result")
    ok = cell_df.copy()
    ok["mag_bin"] = mag_bin(ok["phot_g_mean_mag"].to_numpy(), mag_edges)
    ok = ok[ok["mag_bin"] >= 0]
    avail = np.array([(ok["mag_bin"] == i).sum() for i in range(len(mag_edges))])
    take = allocate(avail, n_per_pos)
    parts = []
    for i, k in enumerate(take):
        if k:
            sub = ok[ok["mag_bin"] == i]
            idx = rng.choice(len(sub), size=k, replace=False)
            parts.append(sub.iloc[np.sort(idx)])
    picked = pd.concat(parts) if parts else ok.iloc[0:0]
    counts = dict(n_returned=len(cell_df), n_eligible=len(ok), n_picked=len(picked))
    return picked, counts


def source_list_sha256(source_ids) -> str:
    """sha256 of the sorted, de-duplicated decimal source_id list, one per line, '\\n' terminated."""
    ids = sorted({int(s) for s in source_ids})
    return hashlib.sha256(("".join(f"{s}\n" for s in ids)).encode("ascii")).hexdigest()
