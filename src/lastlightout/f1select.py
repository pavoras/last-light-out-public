"""F1 source selection (PLAN.md v0.2, F1; ledger T001): grid, queries, picking.

Network calls are not made here; the caller passes a query function.
Hold-out membership is decided only by ``lastlightout.holdout.is_held_out``.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .holdout import is_held_out

# pandas (and astropy for the coordinate transform) are imported inside the functions
# that need them, so the numpy-only helpers work without them.

MAG_BIN_LABELS = ["G<=15", "15<G<=17", "17<G<=19", "19<G<=20.5"]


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
    """Random positions, uniform on the sphere within each (|beta| band, lambda bin) cell.

    Hemispheres are balanced: per cell ceil(n/2) north if (band + lon_bin) is even,
    else floor(n/2) north; the assignment order is shuffled.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    edges = beta_band_edges(n_bands, band_scheme)
    rows = []
    pid = 0
    for b in range(n_bands):
        s_lo, s_hi = math.sin(math.radians(edges[b])), math.sin(math.radians(edges[b + 1]))
        for l in range(n_lon_bins):
            n_north = math.ceil(n_per_cell / 2) if (b + l) % 2 == 0 else n_per_cell // 2
            signs = np.array([1] * n_north + [-1] * (n_per_cell - n_north))
            rng.shuffle(signs)
            for j in range(n_per_cell):
                u = rng.uniform(s_lo, s_hi)
                beta = signs[j] * math.degrees(math.asin(u))
                lam = rng.uniform(l * 360.0 / n_lon_bins, (l + 1) * 360.0 / n_lon_bins)
                rows.append(dict(pos_id=pid, beta_band=b, lon_bin=l,
                                 hemisphere="N" if signs[j] > 0 else "S",
                                 ecl_lon=lam, ecl_lat=beta))
                pid += 1
    df = pd.DataFrame(rows)
    ra, dec = ecliptic_to_icrs(df.ecl_lon.to_numpy(), df.ecl_lat.to_numpy())
    df["ra"], df["dec"] = ra, dec
    return df


def ecliptic_to_icrs(lon_deg, lat_deg):
    from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
    import astropy.units as u
    c = SkyCoord(lon=np.asarray(lon_deg) * u.deg, lat=np.asarray(lat_deg) * u.deg,
                 frame=BarycentricMeanEcliptic(equinox="J2000")).icrs
    return c.ra.deg, c.dec.deg


def cap_area_deg2(radius_deg: float) -> float:
    return 2 * math.pi * (1 - math.cos(math.radians(radius_deg))) * (180 / math.pi) ** 2


# ---------------------------------------------------------------------- queries
def _where(ra: float, dec: float, radius: float, g_max: float) -> str:
    return (f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius:g})) "
            f"AND phot_g_mean_mag <= {g_max:g}")


def cone_query(ra: float, dec: float, radius: float, g_max: float) -> str:
    return ("SELECT source_id, phot_g_mean_mag, random_index FROM gaiadr4.gaia_source "
            f"WHERE {_where(ra, dec, radius, g_max)} ORDER BY random_index")


def count_query(ra: float, dec: float, radius: float, g_max: float) -> str:
    return f"SELECT COUNT(*) AS n FROM gaiadr4.gaia_source WHERE {_where(ra, dec, radius, g_max)}"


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


def pick_position(cone, mag_edges, n_per_pos: int, rng):
    """From one cone result (DataFrame: source_id, phot_g_mean_mag), drop held-out sources
    and pick up to n_per_pos spread over magnitude bins. Returns (picked, counts)."""
    import pandas as pd
    if "source_id" not in cone.columns:          # empty response without header
        cone = pd.DataFrame({"source_id": pd.Series([], dtype="int64"),
                             "phot_g_mean_mag": pd.Series([], dtype=float)})
    sid = cone["source_id"].to_numpy(dtype=np.int64)
    held = is_held_out(sid) if len(sid) else np.zeros(0, bool)
    ok = cone.loc[~held].copy()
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
    counts = dict(n_cone=len(cone), n_held_out=int(held.sum()), n_eligible=len(ok),
                  n_picked=len(picked))
    return picked, counts


def source_list_sha256(source_ids) -> str:
    """sha256 of the sorted, de-duplicated decimal source_id list, one per line, '\\n' terminated."""
    ids = sorted({int(s) for s in source_ids})
    return hashlib.sha256(("".join(f"{s}\n" for s in ids)).encode("ascii")).hexdigest()
