"""An added brightening of long visits in one epoch shows in that cell and nowhere else."""
import numpy as np
import pytest

import s2p1_epoch as E
from test_s2p1 import CFG, DEV, HELD, make_rows


def test_long_visit_offset_is_located():
    rows = E.VP.sort_rows(make_rows(1, 200))
    t0 = float(rows.t.min()) - 1
    base, _ = E.histograms(rows, CFG, t0=t0)
    split = float(np.median(rows.t))
    # visits are recognised by their gaps, per source
    new = np.ones(rows.t.size, bool)
    new[1:] = (np.diff(rows.t) > CFG["visit_gap_d"]) | (np.diff(rows.sid) != 0)
    visit = np.cumsum(new) - 1
    long = np.bincount(visit)[visit] >= 3
    late = rows.t > split + E.EPOCH_D
    rows.f[0, long & late] *= 10 ** (.4 * .3)          # 300 mmag brighter
    H, counts = E.histograms(rows, CFG, t0=t0)
    assert counts["visits_outside_epochs"] == 0
    assert H.sum() == base.sum() > 0
    cut = int((split - t0) // E.EPOCH_D) + 2
    med = lambda h: E.quantile(h.sum(axis=(0, 1, 2, 3)), .5)  # noqa: E731
    assert med(H[0][:, :, cut:, 2:]) > 200
    assert abs(med(H[0][:, :, :cut - 2, 2:])) < 60
    assert abs(med(H[0][:, :, :cut - 2, :1])) < 60
    assert np.array_equal(H[1:], base[1:])


def test_no_histogram_without_development_cells():
    H, counts = E.histograms(make_rows(1, 20), CFG, skip_cells=[DEV], t0=1660.)
    assert H.sum() == 0 and counts["dev_sources"] == 0


def test_held_out_source_is_refused():
    rows = make_rows(1, 5)
    cell = HELD
    rows.sid[:] = (cell << 43) + 1
    with pytest.raises(Exception):
        E.histograms(rows, CFG, t0=1660.)
