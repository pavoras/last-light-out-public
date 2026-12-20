"""HEALPix nested pixel index of a sky position (ICRS), for the F1 grid.

Gaia's source_id // 2**43 is the nested HEALPix level-8 (nside 256) index of the
source position, with theta = 90 deg - dec and phi = ra (ICRS). ``cell8_of_radec``
gives the same index for a position, so a grid centre can be checked against the
hold-out before anything is queried.

Uses ``astropy_healpix`` when installed; otherwise a numpy port of the nested
``loc2pix`` of the HEALPix C++ library (healpix_base.cc). Both give integers; the
tests compare the numpy port with known values, with an independent pix2ang
round trip over all level-8 pixels, and with astropy_healpix when present.
"""
from __future__ import annotations

import numpy as np

NSIDE_L8 = 256
N_PIX_L8 = 12 * NSIDE_L8 ** 2                       # 786,432
SKY_DEG2 = 4 * np.pi * (180 / np.pi) ** 2           # 41,252.96 deg2
CELL_AREA_DEG2_L8 = SKY_DEG2 / N_PIX_L8             # 0.052456 deg2

try:                                                # optional backend
    import astropy_healpix as _ahp                  # type: ignore
except Exception:                                   # pragma: no cover - depends on install
    _ahp = None


def backend() -> str:
    return "astropy_healpix" if _ahp is not None else "numpy"


def _spread_bits(v: np.ndarray) -> np.ndarray:
    """Move bit i of v to bit 2i (v < 2**16)."""
    v = v.astype(np.int64)
    out = np.zeros_like(v)
    for i in range(16):
        out |= ((v >> i) & 1) << (2 * i)
    return out


def ang2pix_nest_numpy(nside: int, ra_deg, dec_deg) -> np.ndarray:
    """Nested HEALPix index for (ra, dec) in degrees; nside a power of 2 <= 2**15."""
    if nside < 1 or nside & (nside - 1) or nside > 2**15:
        raise ValueError("nside must be a power of 2 <= 32768")
    ra = np.atleast_1d(np.asarray(ra_deg, dtype=float))
    dec = np.atleast_1d(np.asarray(dec_deg, dtype=float))
    ra, dec = np.broadcast_arrays(ra, dec)
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()) or np.abs(dec).max(initial=0) > 90:
        raise ValueError("ra/dec must be finite with |dec| <= 90")
    z = np.sin(np.radians(dec))
    za = np.abs(z)
    tt = np.mod(np.radians(ra) / (np.pi / 2), 4.0)
    tt = np.where(tt >= 4.0, 0.0, tt)                 # guard against round-up to 4
    face = np.zeros(ra.shape, np.int64)
    ix = np.zeros(ra.shape, np.int64)
    iy = np.zeros(ra.shape, np.int64)

    eq = za <= 2.0 / 3.0
    if eq.any():
        t1 = nside * (0.5 + tt[eq])
        t2 = nside * (z[eq] * 0.75)
        jp = np.floor(t1 - t2).astype(np.int64)       # ascending edge line
        jm = np.floor(t1 + t2).astype(np.int64)       # descending edge line
        ifp, ifm = jp // nside, jm // nside
        face[eq] = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
        ix[eq] = jm & (nside - 1)
        iy[eq] = nside - (jp & (nside - 1)) - 1

    po = ~eq
    if po.any():
        ntt = np.minimum(np.floor(tt[po]).astype(np.int64), 3)
        tp = tt[po] - ntt
        # nside*sqrt(3(1-|z|)) written with the colatitude from the nearer pole, so it
        # stays accurate next to the poles: 1-|z| = 2 sin^2(colat/2)
        colat = np.radians(90.0 - np.abs(dec[po]))
        tmp = nside * np.sqrt(6.0) * np.sin(colat / 2)
        jp = np.minimum(np.floor(tp * tmp).astype(np.int64), nside - 1)
        jm = np.minimum(np.floor((1.0 - tp) * tmp).astype(np.int64), nside - 1)
        north = z[po] >= 0
        face[po] = np.where(north, ntt, ntt + 8)
        ix[po] = np.where(north, nside - jm - 1, jp)
        iy[po] = np.where(north, nside - jp - 1, jm)

    return face * nside * nside + _spread_bits(ix) + (_spread_bits(iy) << 1)


_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])


def _compress_bits(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.int64)
    out = np.zeros_like(v)
    for i in range(16):
        out |= ((v >> (2 * i)) & 1) << i
    return out


def pix2ang_nest_numpy(nside: int, pix) -> tuple[np.ndarray, np.ndarray]:
    """Centre (ra, dec in degrees) of nested pixels (ring-coordinate formulas of the
    HEALPix library; used to test ang2pix by round trip)."""
    pix = np.atleast_1d(np.asarray(pix, dtype=np.int64))
    npface = nside * nside
    face = pix // npface
    ipf = pix % npface
    ix, iy = _compress_bits(ipf), _compress_bits(ipf >> 1)
    jr = _JRLL[face] * nside - ix - iy - 1
    nr = np.where(jr < nside, jr, np.where(jr > 3 * nside, 4 * nside - jr, nside))
    z = np.where(jr < nside, 1 - nr**2 / (3.0 * npface),
                 np.where(jr > 3 * nside, -(1 - nr**2 / (3.0 * npface)),
                          (2 * nside - jr) * 2.0 / (3.0 * nside)))
    tmp = _JPLL[face] * nr + ix - iy
    tmp = np.where(tmp < 0, tmp + 8 * nr, tmp)
    phi = (np.pi / 4) * tmp / nr
    return np.degrees(phi) % 360.0, np.degrees(np.arcsin(np.clip(z, -1, 1)))


def cell8_of_radec(ra_deg, dec_deg):
    """Nested level-8 (nside 256) index; scalar in -> int, array in -> int64 array."""
    scalar = np.ndim(ra_deg) == 0 and np.ndim(dec_deg) == 0
    if _ahp is not None:
        import astropy.units as u
        lon = np.atleast_1d(np.asarray(ra_deg, dtype=float)) * u.deg
        lat = np.atleast_1d(np.asarray(dec_deg, dtype=float)) * u.deg
        pix = np.asarray(_ahp.lonlat_to_healpix(lon, lat, NSIDE_L8, order="nested"), dtype=np.int64)
    else:
        pix = ang2pix_nest_numpy(NSIDE_L8, ra_deg, dec_deg)
    return int(pix[0]) if scalar else pix
