"""Deterministic log / asinh (S2/S3 spec test 10) and numba-vs-numpy bit equality."""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lastlightout import detmath as D  # noqa: E402

# sha256 of det_table() bytes on the reference machine (Windows x86-64, numpy 2.5.4);
# a different value on another machine means log/asinh are not bit-identical there.
DET_TABLE_SHA256 = "35c0e53750b6678ccf94b42f3acf24f82fea1fc50fe2a1781a435f3c42877ef0"


@njit
def _nb_all(x, q):
    out = np.empty((5, x.size))
    for i in range(x.size):
        out[0, i] = D.det_log_nb(x[i])
        out[1, i] = D.det_log2_nb(x[i])
        out[2, i] = D.det_log10_nb(x[i])
        out[3, i] = D.det_asinh_nb(x[i] - 0.5 * x[i] * (i % 2) * 3.0)
        out[4, i] = D.exp2_twelfths_nb(q[i])
    return out


def test_det_table_hash():
    t = D.det_table()
    assert t.shape == (4096, 2)
    assert hashlib.sha256(t.tobytes()).hexdigest() == DET_TABLE_SHA256


def test_numba_equals_numpy_bitwise():
    rng = np.random.default_rng(3)
    x = np.ldexp(rng.random(20000) + 0.5, rng.integers(-40, 40, 20000).astype(np.int32))
    q = rng.integers(-300, 300, 20000)
    nb = _nb_all(x, q)
    idx = np.arange(x.size)
    y = x - 0.5 * x * (idx % 2) * 3.0
    np_ = np.stack([D.det_log(x), D.det_log2(x), D.det_log10(x), D.det_asinh(y), D.exp2_twelfths(q)])
    assert nb.tobytes() == np_.tobytes()


def test_accuracy_and_exact_points():
    rng = np.random.default_rng(4)
    x = np.ldexp(rng.random(5000) + 0.5, rng.integers(-50, 50, 5000).astype(np.int32))
    assert np.max(np.abs(D.det_log(x) - np.log(x)) / np.spacing(np.abs(np.log(x)) + 1e-300)) <= 4
    assert D.det_log2(np.array([8.0, 0.25, 1.0, 2.0 ** 40])).tolist() == [3.0, -2.0, 0.0, 40.0]
    assert D.det_log(np.array([1.0]))[0] == 0.0
    y = rng.normal(0, 100, 5000)
    assert np.max(np.abs(D.det_asinh(y) - np.arcsinh(y))) < 1e-13
    assert np.all(D.det_asinh(-y) == -D.det_asinh(y))
    q = np.arange(-36, 37)
    assert np.allclose(D.exp2_twelfths(q), 2.0 ** (q / 12), rtol=1e-15, atol=0)
    assert D.exp2_twelfths(np.array([0, 12, -12]))[:].tolist() == [1.0, 2.0, 0.5]
    assert abs(D.A_MAG - 2.5 / math.log(10)) < 1e-16
