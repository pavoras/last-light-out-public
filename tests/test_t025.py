"""Tests of T025 (scripts/t025_label.py) on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from test_t016 import TCFG, W, small
from test_t021 import hosts

import t023_labels as L  # noqa: E402
import t025_label as M  # noqa: E402


@pytest.fixture
def t025(monkeypatch):
    for k in ("STEP", "FORMAT", "CONFIG", "ENTRY", "chosen", "cells"):
        monkeypatch.setattr(L, k, getattr(L, k))
    M.setup()
    return L.load_config()


def test_draw_leaves_out_both_sets(t025, monkeypatch):
    monkeypatch.setattr(M, "ids23", lambda: np.arange(30, 50))
    d = pd.DataFrame({"source_id": np.arange(100), "ruwe": 1., "ruwe_given": True})
    a = L.chosen(d, np.arange(30), {**t025, "n_draw": 50})
    assert a.source_id.tolist() == list(range(50, 100))


def test_same_counts_as_t023_and_verdict(t025, monkeypatch):
    cfg, c16 = {**t025, "depths_mag": [.3], "durations_d": [600.0], "centres": 4}, small()
    H, bands = hosts()
    n = H["off"][-1]
    refs = np.ones(n, bool), np.arange(n) < 160, np.zeros(n), np.full(n, 30)
    C = L.plant(H, bands, refs, cfg, c16, TCFG, log=lambda s: None)
    w = W.resample(6, 6, 50, "b")
    with_bands = np.arange(6) > 0                           # host 0 has no visits in the bands
    v = M.verdict(L.table(C, H["first"] & with_bands, w, cfg, c16), cfg)
    assert v["colour_label_explains_a_star"] == "yes" and v["colour_on_grey_and_dust"]["cells"] == 4 and v["colour_on_jumps"]["cells"] == 2
    monkeypatch.setattr(L, "cells", M.CELLS23)
    D = L.plant(H, bands, refs, cfg, c16, TCFG, log=lambda s: None)
    assert all(np.array_equal(C[k], D[k][:, :2]) for k in C)
