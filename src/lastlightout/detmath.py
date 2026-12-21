"""Deterministic elementary functions (S2/S3 spec, "Determinism").

``log``, ``asinh`` and ``exp`` from the platform libm can differ in the last bit between
Windows and Linux, which would change quantised outputs. The functions here use only
frexp/ldexp (exact), + - * / and sqrt (correctly rounded in IEEE 754), in a fixed
order, so they give the same bits on every platform. Each has a numba scalar version
(``*_nb``, ``fastmath=False``) and a numpy array version with the same operation order;
the tests assert that both agree bit for bit and that they are within a few ulp of libm.

Accuracy: about 1 ulp for ``det_log`` (series for 2*atanh(s), |s| <= 0.1716, 12 terms);
``det_log2`` is exact at powers of two.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

LN2_HI = 6.93147180369123816490e-01          # fdlibm split of ln 2 (exact products e*LN2_HI)
LN2_LO = 1.90821492927058770002e-10
INV_LN2 = float.fromhex("0x1.71547652b82fep+0")
INV_LN10 = float.fromhex("0x1.bcb7b1526e50dp-2")
A_MAG = float.fromhex("0x1.15f2ced384f28p+0")  # 2.5 / ln 10
SQRT_HALF = float.fromhex("0x1.6a09e667f3bcdp-1")
# 1/(2k+1), k = 0..11 (Python float division is correctly rounded on every platform)
_C = np.array([1.0 / (2 * k + 1) for k in range(12)], dtype=np.float64)
C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11 = (float(c) for c in _C)
# 2**(j/12), j = 0..11, as exact literals (no pow at import time)
EXP2_TWELFTHS = np.array([float.fromhex(h) for h in (
    "0x1.0000000000000p+0", "0x1.0f38f92d97963p+0", "0x1.1f59ac3c7d6c0p+0",
    "0x1.306fe0a31b715p+0", "0x1.428a2f98d728bp+0", "0x1.55b8108f0ec5ep+0",
    "0x1.6a09e667f3bcdp+0", "0x1.7f910d768cfb0p+0", "0x1.965fea53d6e3cp+0",
    "0x1.ae89f995ad3adp+0", "0x1.c823e074ec129p+0", "0x1.e3437e7101344p+0")],
    dtype=np.float64)
_BIG = 268435456.0          # 2**28
_SMALL = 1.0 / 268435456.0  # 2**-28

_NB = dict(nogil=True, cache=True, fastmath=False)


# ------------------------------------------------------------------ numba scalars
@njit(**_NB)
def _poly_nb(z):
    p = C11
    p = p * z + C10
    p = p * z + C9
    p = p * z + C8
    p = p * z + C7
    p = p * z + C6
    p = p * z + C5
    p = p * z + C4
    p = p * z + C3
    p = p * z + C2
    p = p * z + C1
    p = p * z + C0
    return p


@njit(**_NB)
def _split_nb(x):
    """(e, r) with x = 2**e * m, m in [sqrt(1/2), sqrt(2)), r = ln m. x > 0 finite."""
    m, e = math.frexp(x)
    if m < SQRT_HALF:
        m = m * 2.0
        e = e - 1
    s = (m - 1.0) / (m + 1.0)
    r = 2.0 * s * _poly_nb(s * s)
    return e, r


@njit(**_NB)
def det_log_nb(x):
    if not (x > 0.0):
        if x == 0.0:
            return -np.inf
        return np.nan
    if x == np.inf:
        return np.inf
    e, r = _split_nb(x)
    fe = float(e)
    return fe * LN2_HI + (fe * LN2_LO + r)


@njit(**_NB)
def det_log2_nb(x):
    if not (x > 0.0):
        if x == 0.0:
            return -np.inf
        return np.nan
    if x == np.inf:
        return np.inf
    e, r = _split_nb(x)
    return float(e) + r * INV_LN2


@njit(**_NB)
def det_log10_nb(x):
    return det_log_nb(x) * INV_LN10


@njit(**_NB)
def det_asinh_nb(x):
    if x != x:
        return x
    ax = abs(x)
    if ax < _SMALL:
        return x
    if ax > _BIG:
        if ax == np.inf:
            r = np.inf
        else:
            r = det_log_nb(ax) + (LN2_HI + LN2_LO)
    else:
        r = det_log_nb(ax + math.sqrt(ax * ax + 1.0))
    return r if x > 0.0 else -r


@njit(**_NB)
def exp2_twelfths_nb(q):
    """2**(q/12) for integer q, exact table times a power of two."""
    j = q % 12
    return math.ldexp(EXP2_TWELFTHS[j], (q - j) // 12)


# ------------------------------------------------------------------ numpy arrays
def _poly_np(z):
    p = np.full_like(z, C11)
    for c in (C10, C9, C8, C7, C6, C5, C4, C3, C2, C1, C0):
        p = p * z + c
    return p


def _split_np(x):
    m, e = np.frexp(x)
    lo = m < SQRT_HALF
    m = np.where(lo, m * 2.0, m)
    e = np.where(lo, e - 1, e)
    s = (m - 1.0) / (m + 1.0)
    return e.astype(np.float64), 2.0 * s * _poly_np(s * s)


def det_log(x):
    x = np.asarray(x, dtype=np.float64)
    ok = (x > 0.0) & (x < np.inf)
    xs = np.where(ok, x, 1.0)
    fe, r = _split_np(xs)
    out = fe * LN2_HI + (fe * LN2_LO + r)
    out = np.where(ok, out, np.where(x == 0.0, -np.inf, np.where(x == np.inf, np.inf, np.nan)))
    return out


def det_log2(x):
    x = np.asarray(x, dtype=np.float64)
    ok = (x > 0.0) & (x < np.inf)
    fe, r = _split_np(np.where(ok, x, 1.0))
    out = fe + r * INV_LN2
    return np.where(ok, out, np.where(x == 0.0, -np.inf, np.where(x == np.inf, np.inf, np.nan)))


def det_log10(x):
    return det_log(x) * INV_LN10


def det_asinh(x):
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    mid = (ax >= _SMALL) & (ax <= _BIG)
    big = (ax > _BIG) & (ax < np.inf)
    a_mid = np.where(mid, ax, 1.0)
    r = det_log(a_mid + np.sqrt(a_mid * a_mid + 1.0))
    r_big = det_log(np.where(big, ax, 1.0)) + (LN2_HI + LN2_LO)
    out = np.where(mid, r, np.where(big, r_big, np.where(ax == np.inf, np.inf, ax)))
    out = np.where(x > 0.0, out, -out)
    out = np.where(ax < _SMALL, x, out)
    return np.where(np.isnan(x), x, out)


def exp2_twelfths(q):
    q = np.asarray(q, dtype=np.int64)
    j = q % 12
    return np.ldexp(EXP2_TWELFTHS[j], ((q - j) // 12).astype(np.int32))


def det_table(n: int = 4096, seed: int = 20261221) -> np.ndarray:
    """Fixed probe values and det_log of them, for the cross-machine bit comparison
    (spec test 10): returns an (n, 2) float64 array whose bytes are compared."""
    rng = np.random.default_rng(seed)
    x = np.ldexp(rng.random(n) + 0.5, rng.integers(-60, 60, n).astype(np.int32))
    return np.stack([x, det_log(x)], axis=1)
