"""Hold-out membership (PLAN.md v0.2, fixed 2026-12-20, content-blind).

This module is the only place in the package that decides hold-out membership.

Definition (PLAN.md):
  - unit: HEALPix level-8 cell (nested), cell = source_id // 2**43
  - a cell is held out if int(sha256(f"{SALT}:{cell}").hexdigest(), 16) % 5 == 0
  - SALT = a3f4d71c83d99db44562e86752711e9e; expected share 20 %.

Invalid input (negative ids, ids beyond the last level-8 cell) raises ValueError;
this rejects malformed ids and does not change the definition for valid ones.
"""
from __future__ import annotations

import hashlib

import numpy as np

SALT = "a3f4d71c83d99db44562e86752711e9e"
CELL_SHIFT = 2**43              # source_id // 2**43 = nested HEALPix level-8 index
N_CELLS_L8 = 12 * 4**8          # 786,432 level-8 cells


def _check_cell(cell: int) -> None:
    if cell < 0 or cell >= N_CELLS_L8:
        raise ValueError(f"source_id outside the valid range (level-8 cell {cell})")


def cell8(source_id):
    """HEALPix level-8 (nested) cell of a Gaia source_id; scalar or array."""
    if np.ndim(source_id) == 0:
        sid = int(source_id)
        if sid < 0:
            raise ValueError("negative source_id")
        c = sid // CELL_SHIFT
        _check_cell(c)
        return c
    arr = np.asarray(source_id)
    if arr.dtype.kind not in "iu":
        raise TypeError(f"source_id array must be integer, got {arr.dtype}")
    arr = arr.astype(np.int64, copy=False) if arr.dtype.kind == "i" else arr
    if arr.size and arr.min() < 0:
        raise ValueError("negative source_id")
    cells = (arr // CELL_SHIFT).astype(np.int64)
    if cells.size and cells.max() >= N_CELLS_L8:
        raise ValueError("source_id outside the valid range")
    return cells


def cell_is_held_out(cell: int) -> bool:
    """Hold-out decision for one level-8 cell."""
    cell = int(cell)
    _check_cell(cell)
    h = hashlib.sha256(f"{SALT}:{cell}".encode("ascii")).hexdigest()
    return int(h, 16) % 5 == 0


def is_held_out(source_id):
    """True if the source lies in a held-out cell. Scalar -> bool; array -> bool array."""
    if np.ndim(source_id) == 0:
        return cell_is_held_out(cell8(source_id))
    cells = cell8(source_id)
    if cells.size == 0:
        return np.zeros(cells.shape, dtype=bool)
    uniq, inv = np.unique(cells.ravel(), return_inverse=True)
    flags = np.fromiter((cell_is_held_out(c) for c in uniq), dtype=bool, count=uniq.size)
    return flags[inv].reshape(cells.shape)
