"""Product V: reduced visit-level light curves (S2/S3 spec section 1) and the J2 pass that
also fills the row-level S2 accumulators (H_s, H_w, presence P, patch-epoch table D).

Entry point: ``encode_file(table, cfg, ...)`` takes one open-row table (the schema of the
archive epoch files: scalar float band columns, int32 transit flags, list<int32> CCD
flags), checks that no held-out source is present, and returns per partition (dev/val)
the V arrays, the D records and the accumulators; ``write_outputs`` writes them.
``encode_paths`` does both for a list of Parquet shards, one file at a time.

Processing is streaming: sources are sorted by source_id, so level-8 cells are contiguous;
cells listed in ``skip_cells`` (cut edge cells, D009) are dropped before any computation;
the rest is processed in blocks of whole cells (``block_rows``). Nothing here prints or
raises with source ids or values.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import kernels as K
from .detmath import A_MAG, det_log
from .holdout import is_held_out
from . import sample

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "experiments" / "S2" / "config.json"
WEIGHTING = {"ivar_capped": 0, "mean": 1, "median": 2}
BANDS = ("g", "bp", "rp")
PARTS = ("dev", "val")
HEADER_COLS = ("source_id", "gid", "n_visits", "n_rows", "n_rows_invalid",
               "ref_g", "ref_bp", "ref_rp", "k_g", "k_bp", "k_rp")
VISIT_COLS = ("t_q", "g_q", "bp_q", "rp_q", "eg_q", "ebp_q", "erp_q", "dg_q", "n_g", "n_xp")
D_COLS = ("cell", "t_q", "n_src", "cover", "med_z", "f_hi", "f_lo", "n_exp", "n_miss",
          "med_z_bp", "med_z_rp", "n_bright", "flags")
INPUT_COLS = ("source_id", "transit_id", "g_obs_time", "bp_obs_time", "rp_obs_time",
              "g_flux", "bp_flux", "rp_flux", "g_flux_error", "bp_flux_error", "rp_flux_error",
              "transit_acq_flags", "transit_proc_flags", "phot_ccd_proc_flags", "xp_ccd_info_flags")
HEADER_BYTES = 32            # spec 1.2; gid (u2) sits in two of the three pad bytes
VISIT_BYTES = 14
D_BYTES = 24
HEADER_DTYPE = np.dtype([("source_id", "<i8"), ("n_visits", "<u2"), ("n_rows", "<u2"),
                         ("n_rows_invalid", "<u2"), ("ref_g", "<i4"), ("ref_bp", "<i4"),
                         ("ref_rp", "<i4"), ("k_g", "u1"), ("k_bp", "u1"), ("k_rp", "u1"),
                         ("gid", "<u2"), ("pad", "u1")])
VISIT_DTYPE = np.dtype([("t_q", "<u2"), ("g_q", "<i2"), ("bp_q", "<i2"), ("rp_q", "<i2"),
                        ("eg_q", "u1"), ("ebp_q", "u1"), ("erp_q", "u1"), ("dg_q", "i1"),
                        ("n_g", "u1"), ("n_xp", "u1")])
D_DTYPE = np.dtype([("cell", "<u4"), ("t_q", "<u2"), ("n_src", "<u2"), ("cover", "<u2"),
                    ("med_z", "i1"), ("f_hi", "u1"), ("f_lo", "u1"), ("med_z_bp", "i1"),
                    ("med_z_rp", "i1"), ("flags", "u1"), ("n_exp", "<u2"), ("n_miss", "<u2"),
                    ("n_bright", "<u2"), ("pad", "u1", (2,))])
assert HEADER_DTYPE.itemsize == HEADER_BYTES and VISIT_DTYPE.itemsize == VISIT_BYTES
assert D_DTYPE.itemsize == D_BYTES


def pack(cols: dict, dtype) -> bytes:
    """Fixed-size little-endian records of the spec layout (used for the raw size and the
    literal byte tests; the shards themselves store the same columns compressed)."""
    n = len(next(iter(cols.values())))
    rec = np.zeros(n, dtype=dtype)
    for name in dtype.names:
        if name != "pad":
            rec[name] = cols[name]
    return rec.tobytes()


class HoldoutViolation(RuntimeError):
    """A held-out source reached the V/S2 code."""


class SchemaError(ValueError):
    """An input table that does not have the archive epoch-file schema."""


# ------------------------------------------------------------------ configuration
def load_config(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    sb = np.asarray(cfg["softening_flux"], dtype=np.float64)
    zp = np.asarray(cfg["zero_points"], dtype=np.float64)
    if sb.shape != (3,) or zp.shape != (3,) or np.any(sb <= 0):
        raise ValueError("config needs three zero points and three positive softening fluxes")
    cfg["_sb"] = sb
    cfg["_zpc"] = zp - A_MAG * det_log(sb)
    cfg["_mode"] = WEIGHTING[cfg["weighting"]]
    g = cfg["groups"]
    g["_n_gstep"] = int(round((g["g_max"] - g["g_min"]) / g["g_step"]))
    cn_path = path.parent / cfg["cn_table"]
    cfg["_cn"] = load_cn(cn_path) if cn_path.exists() else None
    mv_path = path.parent / cfg.get("medvar_table", "medvar_table.json")
    cfg["_medvar"] = load_medvar(mv_path) if mv_path.exists() else None
    return cfg


def load_medvar(path) -> np.ndarray:
    """v(n) = n Var(median of n) / sigma^2 indexed by n (v[0] = NaN)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = np.full(int(max(d["n"])) + 1, np.nan)
    out[np.asarray(d["n"], np.int64)] = np.asarray(d["v"], np.float64)
    return out


def load_cn(path) -> np.ndarray:
    """c(n) as an array indexed by n (NaN below the first tabulated n)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    n = np.asarray(d["n"], dtype=np.int64)
    c = np.asarray(d["c"], dtype=np.float64)
    out = np.full(int(n.max()) + 1, np.nan)
    out[n] = c
    return out


# ------------------------------------------------------------------ groups
def n_gbins(cfg) -> int:
    return cfg["groups"]["_n_gstep"] + 3


def n_gid(cfg) -> int:
    return n_gbins(cfg) * 3 * 5 * 3 * 3


def gbin_of(ref_g: np.ndarray, kg: np.ndarray, cfg) -> np.ndarray:
    """G bin from ref_G (2^-16 mag units); last bin = no G."""
    g = cfg["groups"]
    n = g["_n_gstep"]
    mag = ref_g.astype(np.float64) / 65536.0
    b = np.floor((mag - g["g_min"]) / g["g_step"])
    b = np.clip(b, -1, n).astype(np.int64) + 1
    b[kg == K.KABSENT] = n + 2
    return b


def make_gid(gbin, dens, beta, prim=2, ings=2):
    return ((((np.asarray(gbin) * 3 + dens) * 5 + beta) * 3 + prim) * 3 + ings).astype(np.int64)


def split_gid(gid):
    gid = np.asarray(gid, dtype=np.int64)
    ings = gid % 3
    prim = gid // 3 % 3
    beta = gid // 9 % 5
    dens = gid // 45 % 3
    gbin = gid // 135
    return gbin, dens, beta, prim, ings


def cell_partition(cells, salt: str) -> np.ndarray:
    """0 = dev, 1 = val for each level-8 cell (S1 rule: sha256 mod 3 == 2 -> val)."""
    from .s1draw import devval_of_cell
    return np.array([1 if devval_of_cell(salt, int(c)) == "val" else 0 for c in cells], dtype=np.int8)


def cell_beta_band(cells, cfg) -> np.ndarray:
    from .s1draw import abs_beta_of_cells, beta_band
    if len(cells) == 0:
        return np.zeros(0, dtype=np.int64)
    return beta_band(abs_beta_of_cells(np.asarray(cells, dtype=np.int64)),
                     cfg["groups"]["beta_edges_deg"]).astype(np.int64)


def density_class(rows_per_cell, cfg) -> np.ndarray:
    e = np.asarray(cfg["groups"]["density_edges_rows_per_cell"], dtype=np.float64)
    return np.searchsorted(e, np.asarray(rows_per_cell, dtype=np.float64), side="right").astype(np.int64)


# ------------------------------------------------------------------ accumulators
class S2Acc:
    """Integer accumulators of one partition, keyed by gid (rows in first-seen order;
    ``arrays()`` returns them sorted by gid, so saved bytes do not depend on order)."""

    def __init__(self, cfg, part: str):
        self.part = part
        self.lut = np.full(n_gid(cfg), -1, dtype=np.int64)
        self.gids: list[int] = []
        h = cfg["hist"]
        self.shapes = {
            "N": (),                                     # sources (with a header) per gid
            "H_s": (3, h["log10s"]["nbin"]),
            "H_w": (h["z"]["nbin"],),
            "P": (len(cfg["crowding_edges_sources_per_subpixel"]) + 1,
                  cfg["patch_epochs"]["n_time_bins"], 2),
        }
        self.a = {k: np.zeros((0, *s), dtype=np.int64) for k, s in self.shapes.items()}

    def rows(self, gids: np.ndarray) -> np.ndarray:
        new = np.unique(gids[self.lut[gids] < 0])
        if new.size:
            start = len(self.gids)
            self.lut[new] = np.arange(start, start + new.size)
            self.gids.extend(int(x) for x in new)
            for k, s in self.shapes.items():
                self.a[k] = np.concatenate([self.a[k], np.zeros((new.size, *s), np.int64)])
        return self.lut[gids]

    def arrays(self) -> dict:
        order = np.argsort(np.asarray(self.gids, dtype=np.int64), kind="stable")
        out = {"gid": np.asarray(self.gids, dtype=np.int64)[order]}
        for k in self.shapes:
            out[k] = self.a[k][order]
        return out


def save_npz_det(path, arrays: dict, meta: dict | None = None) -> None:
    """npz with fixed member order and timestamps (byte-identical for equal input)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        items = dict(arrays)
        if meta is not None:
            items["_meta"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)
        for name in sorted(items):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(items[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, buf.getvalue())
    os.replace(tmp, path)


def load_npz(path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(bytes(d.pop("_meta")).decode()) if "_meta" in d else {}
    return d, meta


# ------------------------------------------------------------------ input
@dataclass
class Rows:
    sid: np.ndarray
    tid: np.ndarray
    t: np.ndarray            # row time (f8)
    tb: np.ndarray           # (3, R) band times (f8)
    f: np.ndarray            # (3, R) flux (f4)
    e: np.ndarray            # (3, R) flux error (f4)
    flags: np.ndarray        # (4, R) int32: acq, proc, OR(ccd), OR(xp)

    @property
    def n(self) -> int:
        return int(self.sid.size)

    def take(self, idx) -> "Rows":
        return Rows(self.sid[idx], self.tid[idx], self.t[idx], self.tb[:, idx], self.f[:, idx],
                    self.e[:, idx], self.flags[:, idx])


def _num(table, name, dtype, fill):
    import pyarrow as pa
    import pyarrow.compute as pc
    if name not in table.column_names:
        raise SchemaError(f"missing column {name}")
    col = table.column(name)
    if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
        raise SchemaError(f"column {name} is a list; expected one value per transit")
    arr = pc.fill_null(col, fill) if col.null_count else col
    return np.ascontiguousarray(arr.to_numpy(), dtype=dtype)


def _or_list(table, name):
    import pyarrow as pa
    import pyarrow.compute as pc
    n = table.num_rows
    if name not in table.column_names:
        raise SchemaError(f"missing column {name}")
    col = table.column(name)
    if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
        return _num(table, name, np.int32, 0)
    arr = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    lens = pc.fill_null(pc.list_value_length(arr), 0).to_numpy().astype(np.int64)
    vals = pc.list_flatten(arr)
    vals = np.ascontiguousarray(pc.fill_null(vals, 0).to_numpy(), dtype=np.int32)
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    out = np.zeros(n, dtype=np.int32)
    K.or_lists(off, vals, out)
    return out


def extract_rows(table) -> Rows:
    """Numpy columns of an archive epoch table (nulls: NaN for floats, 0 for flags)."""
    sid = _num(table, "source_id", np.int64, -1)
    tid = _num(table, "transit_id", np.int64, -1)
    tb = np.stack([_num(table, f"{b}_obs_time", np.float64, np.nan) for b in BANDS])
    f = np.stack([_num(table, f"{b}_flux", np.float32, np.nan) for b in BANDS])
    e = np.stack([_num(table, f"{b}_flux_error", np.float32, np.nan) for b in BANDS])
    flags = np.stack([_num(table, "transit_acq_flags", np.int32, 0),
                      _num(table, "transit_proc_flags", np.int32, 0),
                      _or_list(table, "phot_ccd_proc_flags"),
                      _or_list(table, "xp_ccd_info_flags")])
    t = tb[0].copy()
    for b in (1, 2):
        bad = ~np.isfinite(t)
        t[bad] = tb[b][bad]
    return Rows(sid, tid, t, tb, f, e, flags)


def read_rows(path, lock=None) -> Rows:
    """``read_table_rows`` of a shard of the sample; a test file is refused (``testlock``)."""
    return sample.rows(path, lock)


def read_table_rows(path) -> Rows:
    """Rows of one Parquet shard, read row group by row group into preallocated arrays
    (peak memory: the rows plus one decoded row group)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    R = pf.metadata.num_rows
    out = Rows(np.empty(R, np.int64), np.empty(R, np.int64), np.empty(R), np.empty((3, R)),
               np.empty((3, R), np.float32), np.empty((3, R), np.float32), np.empty((4, R), np.int32))
    a = 0
    for i in range(pf.num_row_groups):
        part = extract_rows(pf.read_row_group(i, columns=list(INPUT_COLS)))
        b = a + part.n
        out.sid[a:b], out.tid[a:b], out.t[a:b] = part.sid, part.tid, part.t
        out.tb[:, a:b], out.f[:, a:b], out.e[:, a:b], out.flags[:, a:b] = part.tb, part.f, part.e, part.flags
        a = b
        del part
    if a != R:
        raise SchemaError("row count differs from the Parquet metadata")
    return out


def assert_open(sid: np.ndarray) -> None:
    """Fail loudly if any held-out source (or an invalid id) is present; no ids in the error."""
    if sid.size == 0:
        return
    try:
        held = is_held_out(np.unique(sid))
    except (ValueError, TypeError):
        raise HoldoutViolation("input has source ids outside the valid range") from None
    if bool(np.any(held)):
        raise HoldoutViolation("input contains a held-out source; V/S2 code reads open rows only")


def sort_rows(rows: Rows) -> Rows:
    if K.rows_sorted(rows.sid, rows.t, rows.tid):
        return rows
    tkey = np.where(np.isfinite(rows.t), rows.t, np.inf)
    return rows.take(np.lexsort((rows.tid, tkey, rows.sid)))


def mask_flags(rows: Rows, cfg) -> np.ndarray:
    m = cfg["mask"]
    common = (rows.flags[0] & np.int32(m["acq"])) | (rows.flags[1] & np.int32(m["proc"]))
    mg = (common | (rows.flags[2] & np.int32(m["ccd"]))) != 0
    mx = (common | (rows.flags[3] & np.int32(m["xp"]))) != 0
    return (mg.astype(np.uint8) | (mx.astype(np.uint8) << 1)).astype(np.uint8)


# ------------------------------------------------------------------ per block
def visits_of(r0, r1v, rows: Rows, mflag, cfg, mode=None):
    """Visit means (spec 1.1 steps 3-5) of the sources r0/r1v. Returns (voff, dict)."""
    S = r0.size
    nv = np.zeros(S, dtype=np.int64)
    K.count_visits(r0, r1v, rows.t, cfg["visit_gap_d"], cfg["visit_tmax_d"], nv)
    voff = np.zeros(S + 1, dtype=np.int64)
    np.cumsum(nv, out=voff[1:])
    V = int(voff[-1])
    o = {"tv": np.empty(V), "mv": np.empty((3, V)), "sm": np.empty((3, V)), "mall": np.empty(V),
         "nu": np.empty((3, V), np.int32), "nmk": np.empty(V, np.int32),
         "wres": np.full(rows.n, np.nan)}
    K.build_visits(r0, r1v, voff, rows.t, rows.tb, rows.f, rows.e, mflag,
                   float(cfg["visit_gap_d"]), float(cfg["visit_tmax_d"]),
                   cfg["_mode"] if mode is None else mode, float(cfg["weight_cap"]),
                   cfg["_zpc"], cfg["_sb"], o["tv"], o["mv"], o["sm"], o["mall"], o["nu"],
                   o["nmk"], o["wres"])
    return voff, o


def encode(voff, vis):
    S = voff.size - 1
    V = int(voff[-1])
    enc = {"t_q": np.empty(V, np.uint16), "q": np.empty((3, V), np.int16),
           "eq": np.empty((3, V), np.uint8), "dg_q": np.empty(V, np.int8),
           "n_g": np.empty(V, np.uint8), "n_xp": np.empty(V, np.uint8),
           "ref": np.empty((3, S), np.int32), "k": np.empty((3, S), np.uint8)}
    K.encode_sources(voff, vis["tv"], vis["mv"], vis["sm"], vis["mall"], vis["nu"], vis["nmk"],
                     enc["t_q"], enc["q"], enc["eq"], enc["dg_q"], enc["n_g"], enc["n_xp"],
                     enc["ref"], enc["k"])
    return enc


def decode(voff, ref, k, q, eq):
    V = q.shape[1]
    m = np.empty((3, V))
    sig = np.empty((3, V))
    K.decode_visits(voff, ref, k, q, eq, m, sig)
    return m, sig


def nused_of(n_g, n_xp) -> np.ndarray:
    return np.stack([n_g & 15, n_xp & 15, n_xp >> 4]).astype(np.int32)


def scatter(voff, m, sig, nused, cn):
    S = voff.size - 1
    s = np.empty((3, S))
    med = np.empty((3, S))
    n = np.empty((3, S), np.int64)
    K.source_scatter(voff, m, sig, nused, cn, s, med, n)
    return s, med, n


def _hist(cfg, name):
    h = cfg["hist"][name]
    return float(h["lo"]), float(h["inv_width"])


@dataclass
class FileResult:
    header: dict = field(default_factory=lambda: {p: [] for p in PARTS})
    visits: dict = field(default_factory=lambda: {p: [] for p in PARTS})
    d: dict = field(default_factory=lambda: {p: [] for p in PARTS})
    acc: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


def _block_slices(cell_of_src, rows_of_src, block_rows):
    """Source index ranges covering whole cells with about block_rows rows each."""
    n = cell_of_src.size
    if n == 0:
        return []
    starts = np.flatnonzero(np.r_[True, cell_of_src[1:] != cell_of_src[:-1]])
    ends = np.r_[starts[1:], n]
    out, a, acc = [], int(starts[0]), 0
    for s0, s1 in zip(starts, ends):
        r = int(rows_of_src[s0:s1].sum())
        if acc and acc + r > block_rows:
            out.append((a, int(s0)))
            a, acc = int(s0), 0
        acc += r
    out.append((a, n))
    return out


def encode_file(table, cfg, skip_cells=(), kappa=None, timers=None) -> FileResult:
    """J2 for one open-row table: V, D, H_s, H_w, P per partition (dev/val).

    ``skip_cells``: level-8 cells to drop before any computation (cut edge cells).
    ``kappa``: optional (n_gid, 3) array of noise scales for the transit z of D (default 1).
    ``timers``: optional dict; seconds per stage are added to it (``v`` = V construction,
    ``s2`` = S2 accumulation and D, ``prep`` = extraction, sorting, CSR)."""
    tm = timers if timers is not None else {}
    t_0 = time.perf_counter()
    if cfg.get("_cn") is None:
        raise ValueError("c(n) table missing; run scripts/s2_cn_table.py")
    rows = extract_rows(table) if not isinstance(table, Rows) else table
    assert_open(rows.sid)
    rows = sort_rows(rows)
    mflag = mask_flags(rows, cfg)
    r0, r1, r1v = K.csr_sources(rows.sid, rows.t)
    sid_src = rows.sid[r0]
    cell_src = sid_src >> 43
    keep = ~np.isin(cell_src, np.asarray(sorted(set(int(c) for c in skip_cells)), dtype=np.int64))
    n_rows_src = r1 - r0
    res = FileResult()
    res.stats = {"rows": rows.n, "rows_skipped_cells": int(n_rows_src[~keep].sum()),
                 "sources_skipped_cells": int((~keep).sum())}
    r0, r1, r1v, sid_src, cell_src = r0[keep], r1[keep], r1v[keep], sid_src[keep], cell_src[keep]
    n_rows_src = r1 - r0
    ucell, cstart = np.unique(cell_src, return_index=True)
    rows_cell = np.add.reduceat(n_rows_src, cstart) if ucell.size else np.zeros(0, np.int64)
    part_cell = cell_partition(ucell, cfg["devval_salt"])
    dens_cell = density_class(rows_cell, cfg)
    beta_cell = cell_beta_band(ucell, cfg)
    cidx_src = np.searchsorted(ucell, cell_src)
    sp_src = ((sid_src >> 39) & 15).astype(np.int64)
    accs = {p: S2Acc(cfg, p) for p in PARTS}
    pe = cfg["patch_epochs"]
    crowd_edges = np.asarray(cfg["crowding_edges_sources_per_subpixel"], dtype=np.float64)
    lo_s, iw_s = _hist(cfg, "log10s")
    lo_z, iw_z = _hist(cfg, "z")
    n_vis_tot = 0
    tm["prep"] = tm.get("prep", 0.0) + time.perf_counter() - t_0
    for a, b in _block_slices(cell_src, n_rows_src, int(cfg["block_rows"])):
        t_1 = time.perf_counter()
        br0, br1, br1v = r0[a:b], r1[a:b], r1v[a:b]
        voff, vis = visits_of(br0, br1v, rows, mflag, cfg)
        enc = encode(voff, vis)
        t_2 = time.perf_counter()
        tm["v"] = tm.get("v", 0.0) + t_2 - t_1
        S = b - a
        nvis = np.diff(voff)
        n_vis_tot += int(voff[-1])
        ci = cidx_src[a:b]
        gid = make_gid(gbin_of(enc["ref"][0], enc["k"][0], cfg), dens_cell[ci], beta_cell[ci])
        m, sig = decode(voff, enc["ref"], enc["k"], enc["q"], enc["eq"])
        nused = nused_of(enc["n_g"], enc["n_xp"])
        s, med, ns = scatter(voff, m, sig, nused, cfg["_cn"])
        kap = np.ones((3, S)) if kappa is None else np.ascontiguousarray(np.asarray(kappa, np.float64)[gid].T)
        # transit z over the block's rows only (rows are contiguous per block)
        ra_blk, rb_blk = int(br0[0]), int(br1[-1])
        sub = slice(ra_blk, rb_blk)
        z = np.full((3, rb_blk - ra_blk), np.nan)
        medt = np.empty((3, S))
        K.transit_z(br0 - ra_blk, br1v - ra_blk, rows.f[:, sub], rows.e[:, sub], cfg["_zpc"],
                    cfg["_sb"], kap, np.zeros_like(kap), z, medt)
        # subpixel crowding: all kept sources of the subpixel in this file
        key = ci * 16 + sp_src[a:b]
        uk, kinv, kcnt = np.unique(key, return_inverse=True, return_counts=True)
        crowd = np.searchsorted(crowd_edges, kcnt[kinv], side="right").astype(np.int64)
        bright = (enc["k"][0] != K.KABSENT) & (enc["ref"][0].astype(np.float64) / 65536.0 < pe["bright_g"])
        elig = nvis >= pe["min_visits_expected"]
        part_src = part_cell[ci]
        t_3 = time.perf_counter()
        tm["s2"] = tm.get("s2", 0.0) + t_3 - t_2
        for pi, p in enumerate(PARTS):
            sel = np.flatnonzero(part_src == pi)
            if sel.size == 0:
                continue
            acc = accs[p]
            loc_all = np.full(S, -1, np.int64)
            loc_all[sel] = acc.rows(gid[sel])
            np.add.at(acc.a["N"], loc_all[sel], 1)
            K.acc_hs(loc_all[sel], np.ascontiguousarray(s[:, sel]), acc.a["H_s"], lo_s, iw_s)
            K.acc_hw(br0[sel], br1v[sel], loc_all[sel], vis["wres"], acc.a["H_w"], lo_z, iw_z)
            # D and P per cell of this partition (sources of a cell are contiguous)
            srcs = sel
            ci_sel = ci[sel]
            cb = np.flatnonzero(np.r_[True, ci_sel[1:] != ci_sel[:-1]])
            cells_p = ci_sel[cb]
            csoff = np.r_[cb, sel.size].astype(np.int64)
            nrow_p = int((br1v[srcs] - br0[srcs]).sum())
            cap = max(nrow_p, 1)
            dd = {"cell": np.empty(cap, np.uint32), "t_q": np.empty(cap, np.uint16),
                  "n_src": np.empty(cap, np.uint16), "cover": np.empty(cap, np.uint16),
                  "med_z": np.empty(cap, np.int8), "f_hi": np.empty(cap, np.uint8),
                  "f_lo": np.empty(cap, np.uint8), "n_exp": np.empty(cap, np.uint16),
                  "n_miss": np.empty(cap, np.uint16), "med_z_bp": np.empty(cap, np.int8),
                  "med_z_rp": np.empty(cap, np.int8), "n_bright": np.empty(cap, np.uint16),
                  "flags": np.empty(cap, np.uint8)}
            nd = K.cell_epochs(csoff, ucell[cells_p].astype(np.int64), br0[srcs] - ra_blk,
                               br1v[srcs] - ra_blk, rows.t[sub], z, bright[srcs], elig[srcs],
                               sp_src[a:b][srcs], loc_all[srcs], crowd[srcs], acc.a["P"],
                               float(pe["epoch_gap_d"]), int(pe["n_src_min"]),
                               float(pe["time_bin_d"]),
                               dd["cell"], dd["t_q"], dd["n_src"], dd["cover"], dd["med_z"],
                               dd["f_hi"], dd["f_lo"], dd["n_exp"], dd["n_miss"], dd["med_z_bp"],
                               dd["med_z_rp"], dd["n_bright"], dd["flags"])
            res.d[p].append({k: v[:nd].copy() for k, v in dd.items()})
            # V arrays of this partition
            vsel = np.flatnonzero(np.repeat(part_src, nvis) == pi)
            res.header[p].append({
                "source_id": sid_src[a:b][sel], "gid": gid[sel].astype(np.uint16),
                "n_visits": np.minimum(nvis[sel], 65535).astype(np.uint16),
                "n_rows": np.minimum(br1[sel] - br0[sel], 65535).astype(np.uint16),
                "n_rows_invalid": np.minimum(br1[sel] - br1v[sel], 65535).astype(np.uint16),
                "ref_g": enc["ref"][0][sel], "ref_bp": enc["ref"][1][sel], "ref_rp": enc["ref"][2][sel],
                "k_g": enc["k"][0][sel], "k_bp": enc["k"][1][sel], "k_rp": enc["k"][2][sel]})
            res.visits[p].append({
                "t_q": enc["t_q"][vsel], "g_q": enc["q"][0][vsel], "bp_q": enc["q"][1][vsel],
                "rp_q": enc["q"][2][vsel], "eg_q": enc["eq"][0][vsel], "ebp_q": enc["eq"][1][vsel],
                "erp_q": enc["eq"][2][vsel], "dg_q": enc["dg_q"][vsel], "n_g": enc["n_g"][vsel],
                "n_xp": enc["n_xp"][vsel]})
        t_4 = time.perf_counter()
        tm["s2"] = tm.get("s2", 0.0) + t_4 - t_3
    for p in PARTS:
        res.header[p] = _concat(res.header[p], HEADER_COLS)
        res.visits[p] = _concat(res.visits[p], VISIT_COLS)
        res.d[p] = _concat(res.d[p], D_COLS)
        res.acc[p] = accs[p]
    res.stats.update({"sources": int(sid_src.size), "visits": n_vis_tot})
    return res


_EMPTY_DT = {"source_id": np.int64, "gid": np.uint16, "n_visits": np.uint16, "n_rows": np.uint16,
             "n_rows_invalid": np.uint16, "ref_g": np.int32, "ref_bp": np.int32, "ref_rp": np.int32,
             "k_g": np.uint8, "k_bp": np.uint8, "k_rp": np.uint8, "t_q": np.uint16,
             "g_q": np.int16, "bp_q": np.int16, "rp_q": np.int16, "eg_q": np.uint8,
             "ebp_q": np.uint8, "erp_q": np.uint8, "dg_q": np.int8, "n_g": np.uint8,
             "n_xp": np.uint8, "cell": np.uint32, "n_src": np.uint16, "cover": np.uint16,
             "med_z": np.int8, "f_hi": np.uint8, "f_lo": np.uint8, "n_exp": np.uint16,
             "n_miss": np.uint16, "med_z_bp": np.int8, "med_z_rp": np.int8,
             "n_bright": np.uint16, "flags": np.uint8}


def _concat(parts, cols):
    if not parts:
        return {c: np.zeros(0, dtype=_EMPTY_DT[c]) for c in cols}
    return {c: np.concatenate([x[c] for x in parts]) for c in cols}


# ------------------------------------------------------------------ output
def _write_parquet(path, cols: dict) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    tbl = pa.table({k: pa.array(v) for k, v in cols.items()})
    tmp = str(path) + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd", use_dictionary=False, write_statistics=False)
    os.replace(tmp, path)
    return os.path.getsize(path)


def write_outputs(res: FileResult, out_dir, stem: str, cfg) -> dict:
    """V header + visits, D and the accumulators per partition. Returns sizes and counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"stem": stem, **res.stats}
    meta = {"config_sha256": config_sha256(cfg), "stem": stem}
    for p in PARTS:
        h, v, d = res.header[p], res.visits[p], res.d[p]
        nb_h = _write_parquet(out_dir / f"{stem}.{p}.src.parquet", h)
        nb_v = _write_parquet(out_dir / f"{stem}.{p}.v.parquet", v)
        nb_d = _write_parquet(out_dir / f"{stem}.{p}.d.parquet", d)
        save_npz_det(out_dir / f"{stem}.{p}.s2acc.npz", res.acc[p].arrays(), {**meta, "part": p})
        info[p] = {"sources": int(h["source_id"].size), "visits": int(v["t_q"].size),
                   "d_records": int(d["cell"].size), "bytes_src": nb_h, "bytes_v": nb_v,
                   "bytes_d": nb_d}
    return info


def read_v(out_dir, stem: str, part: str, lock=None):
    h = sample.table(Path(out_dir) / f"{stem}.{part}.src.parquet", lock=lock).to_pydict()
    h = {k: np.asarray(v, dtype=_EMPTY_DT[k]) for k, v in h.items()}
    v = sample.table(Path(out_dir) / f"{stem}.{part}.v.parquet", lock=lock)
    v = {k: v.column(k).to_numpy().astype(_EMPTY_DT[k]) for k in VISIT_COLS}
    return h, v


def v_arrays(h: dict, v: dict):
    """(voff, ref[3,S], k[3,S], q[3,V], eq[3,V], nused[3,V]) from header and visit columns."""
    voff = np.zeros(h["source_id"].size + 1, np.int64)
    np.cumsum(h["n_visits"].astype(np.int64), out=voff[1:])
    ref = np.stack([h["ref_g"], h["ref_bp"], h["ref_rp"]]).astype(np.int32)
    k = np.stack([h["k_g"], h["k_bp"], h["k_rp"]]).astype(np.uint8)
    q = np.stack([v["g_q"], v["bp_q"], v["rp_q"]]).astype(np.int16)
    eq = np.stack([v["eg_q"], v["ebp_q"], v["erp_q"]]).astype(np.uint8)
    return voff, ref, k, q, eq, nused_of(v["n_g"], v["n_xp"])


def _canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def config_files(path) -> list[Path]:
    """A config file and the side tables it names."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    names = (raw.get("cn_table"), raw.get("medvar_table", "medvar_table.json"))
    return [Path(path), *(Path(path).parent / n for n in names if n)]


def config_sha256(cfg) -> str:
    """sha256 of the parsed configuration, independent of the checkout (line endings,
    indentation, key order): canonical JSON of the config file's content plus the side
    tables it loads (``cn_table``, ``medvar_table``; ``null`` when absent), all re-read from
    disk and parsed. Keys starting with ``_`` (derived at load time) are not part of it."""
    import hashlib
    path = Path(cfg["_path"])
    raw = json.loads(path.read_text(encoding="utf-8"))
    side = {}
    for key, default in (("cn_table", None), ("medvar_table", "medvar_table.json")):
        name = raw.get(key, default)
        p = path.parent / name if name else None
        side[key] = json.loads(p.read_text(encoding="utf-8")) if p is not None and p.exists() else None
    doc = {"config": {k: v for k, v in raw.items() if not k.startswith("_")}, "tables": side}
    return hashlib.sha256(b"llo-config/1\n" + _canonical_json(doc)).hexdigest()


def config_sha256_raw(cfg) -> str:
    """Legacy hash (raw bytes of the config file as checked out; depends on CRLF/LF). Kept
    only to verify records written before the canonical ``config_sha256``; S1 records hash
    their own config (scripts/s1_draw.py) and do not use either function."""
    import hashlib
    return hashlib.sha256(Path(cfg["_path"]).read_bytes()).hexdigest()


def encode_paths(paths, cfg, out_dir, skip_cells=(), kappa=None, lock=None) -> list[dict]:
    """Read each open-row Parquet shard, encode it, write the outputs. One file at a time."""
    out = []
    for path in paths:
        rows = read_rows(path, lock)
        res = encode_file(rows, cfg, skip_cells=skip_cells, kappa=kappa)
        out.append(write_outputs(res, out_dir, Path(path).stem, cfg))
    return out
