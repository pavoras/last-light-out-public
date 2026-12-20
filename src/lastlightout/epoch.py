"""Reduce DataLink EPOCH_PHOTOMETRY VOTables to times and flags, in memory.

Kept per transit: source_id, transit_id, g_obs_time, the per-transit flag columns
(names ending in ``_flags``/``_flag``) and ``g_valid`` (True where g_flux is present
and finite). Every flux, magnitude and error column is dropped here, before any
caller writes to disk; ``assert_no_photometry`` guards the output.

The row layout of the DR4 DataLink VOTable is not verified offline. Three layouts are
handled, decided by the shape of ``transit_id``:
  - scalar: one row per transit, scalar values (expected for DATAMODEL_GAIA);
  - array_in_transit: one row per transit, band values are arrays (as the bulk Parquet
    footer suggests): g_obs_time = mean of finite elements, g_valid = any finite g_flux,
    array-valued flag columns are kept as lists;
  - array_per_source: one row per source, transit_id is an array: rows are exploded.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

ID_COLS = ("source_id", "transit_id", "g_obs_time")
FORBIDDEN_TOKENS = ("flux", "mag", "error")
VALID_COL = "g_valid"


def is_flag_col(name: str) -> bool:
    n = name.lower()
    return (n.endswith("_flags") or n.endswith("_flag")) and not any(t in n for t in FORBIDDEN_TOKENS)


def assert_no_photometry(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c != VALID_COL and any(t in c.lower() for t in FORBIDDEN_TOKENS)]
    allowed = set(ID_COLS) | {VALID_COL}
    bad += [c for c in df.columns if c not in allowed and not is_flag_col(c)]
    if bad:
        raise AssertionError(f"photometry or unexpected columns would reach disk: {bad}")


def empty_frame(flag_cols=()) -> pd.DataFrame:
    d = {"source_id": pd.Series([], dtype="int64"), "transit_id": pd.Series([], dtype="Int64"),
         "g_obs_time": pd.Series([], dtype="float64")}
    for c in flag_cols:
        d[c] = pd.Series([], dtype="Int64")
    d[VALID_COL] = pd.Series([], dtype="boolean")
    return pd.DataFrame(d)


# ------------------------------------------------------------------ conversion
def _is_array_col(col) -> bool:
    return col.dtype == object or getattr(col, "ndim", 1) > 1


def _scalar_series(col) -> pd.Series:
    data = np.asarray(col)
    mask = np.ma.getmaskarray(col) if np.ma.isMaskedArray(col) or hasattr(col, "mask") else np.zeros(len(data), bool)
    mask = np.asarray(mask, dtype=bool).reshape(len(data))
    k = data.dtype.kind
    if k == "f":
        out = data.astype(float).copy()
        out[mask] = np.nan
        return pd.Series(out)
    if k in "iu":
        dt = "Int64" if k == "i" or data.dtype.itemsize < 8 else "UInt64"
        return pd.Series(pd.array(np.where(mask, 0, data), dtype=dt)).mask(mask)
    if k == "b":
        return pd.Series(pd.array(data.astype(bool), dtype="boolean")).mask(mask)
    return pd.Series([None if m else v for v, m in zip(data.tolist(), mask)], dtype=object)


def _cell_values(v) -> np.ndarray:
    """Array cell -> float/int ndarray with masked elements as NaN (float) or kept (int)."""
    if np.ma.isMaskedArray(v):
        if v.dtype.kind == "f":
            return np.ma.filled(v.astype(float), np.nan)
        return np.ma.filled(v, 0)
    return np.asarray(v)


def _valid_from_flux(cell) -> bool:
    if cell is None:
        return False
    if np.ma.isMaskedArray(cell) and np.ma.getmaskarray(cell).all():
        return False
    a = _cell_values(cell).astype(float).ravel()
    return bool(np.isfinite(a).any())


def _flag_list(cell):
    if cell is None:
        return None
    if np.ma.isMaskedArray(cell):
        m = np.ma.getmaskarray(cell).ravel()
        return [None if mm else int(x) for x, mm in zip(np.asarray(cell.data).ravel(), m)]
    return [int(x) for x in np.asarray(cell).ravel()]


def reduce_table(t) -> tuple[pd.DataFrame, str]:
    """astropy Table -> (reduced DataFrame, layout). Flux/mag/error never copied out
    except as the boolean g_valid."""
    names = list(t.colnames)
    if "source_id" not in names or "g_obs_time" not in names:
        raise ValueError(f"unexpected epoch table columns: {names}")
    flags = [c for c in names if is_flag_col(c)]
    has_tid = "transit_id" in names
    has_flux = "g_flux" in names
    tid_array = has_tid and _is_array_col(t["transit_id"])
    time_array = _is_array_col(t["g_obs_time"])

    if not tid_array and not time_array:
        layout = "scalar"
        out = {"source_id": _scalar_series(t["source_id"]).astype("int64")}
        out["transit_id"] = _scalar_series(t["transit_id"]) if has_tid else pd.Series(pd.array([None] * len(t), dtype="Int64"))
        out["g_obs_time"] = _scalar_series(t["g_obs_time"]).astype(float)
        for c in flags:
            out[c] = _list_or_scalar(t[c])
        if has_flux:
            fl = t["g_flux"]
            if _is_array_col(fl):
                out[VALID_COL] = pd.Series([_valid_from_flux(v) for v in fl], dtype="boolean")
            else:
                out[VALID_COL] = pd.Series(np.isfinite(_scalar_series(fl).to_numpy(dtype=float)), dtype="boolean")
        df = pd.DataFrame(out)
    elif not tid_array:
        layout = "array_in_transit"
        rows = []
        for i in range(len(t)):
            r = t[i]
            tt = _cell_values(r["g_obs_time"]).astype(float).ravel()
            rec = {"source_id": int(r["source_id"]),
                   "transit_id": None if (not has_tid or np.ma.is_masked(r["transit_id"])) else int(r["transit_id"]),
                   "g_obs_time": float(np.nanmean(tt)) if np.isfinite(tt).any() else np.nan}
            for c in flags:
                rec[c] = _flag_list(r[c]) if _is_array_col(t[c]) else (None if np.ma.is_masked(r[c]) else int(r[c]))
            if has_flux:
                rec[VALID_COL] = _valid_from_flux(r["g_flux"])
            rows.append(rec)
        df = pd.DataFrame(rows, columns=["source_id", "transit_id", "g_obs_time", *flags]
                          + ([VALID_COL] if has_flux else []))
    else:
        layout = "array_per_source"
        rows = []
        for i in range(len(t)):
            r = t[i]
            tid = _cell_values(r["transit_id"]).ravel()
            tt = _cell_values(r["g_obs_time"]).astype(float).ravel()
            n = len(tid)
            fv = _cell_values(r["g_flux"]).astype(float).ravel() if has_flux else None
            fc = {c: (_cell_values(r[c]).ravel() if _is_array_col(t[c]) else np.repeat(r[c], n)) for c in flags}
            for j in range(n):
                rec = {"source_id": int(r["source_id"]), "transit_id": int(tid[j]),
                       "g_obs_time": float(tt[j]) if j < len(tt) else np.nan}
                for c in flags:
                    rec[c] = int(fc[c][j]) if j < len(fc[c]) else None
                if has_flux:
                    rec[VALID_COL] = bool(j < len(fv) and np.isfinite(fv[j]))
                rows.append(rec)
        df = pd.DataFrame(rows, columns=["source_id", "transit_id", "g_obs_time", *flags]
                          + ([VALID_COL] if has_flux else []))
    if len(df):
        df["source_id"] = df["source_id"].astype("int64")
        df["transit_id"] = df["transit_id"].astype("Int64")
        if VALID_COL in df:
            df[VALID_COL] = df[VALID_COL].astype("boolean")
    assert_no_photometry(df)
    return df, layout


def _list_or_scalar(col) -> pd.Series:
    if _is_array_col(col):
        return pd.Series([_flag_list(v) for v in col], dtype=object)
    return _scalar_series(col)


def field_metadata(vot) -> dict:
    """Column names and the FIELD attributes of time-like columns (no data values)."""
    meta = {"tables": []}
    for tab in vot.iter_tables():
        entry = {"columns": [f.name for f in tab.fields], "time_fields": {}}
        for f in tab.fields:
            if "time" in f.name.lower():
                entry["time_fields"][f.name] = {
                    "unit": None if f.unit is None else str(f.unit), "ucd": f.ucd,
                    "datatype": f.datatype, "arraysize": f.arraysize, "ref": f.ref,
                    "description": None if f.description is None else str(f.description)}
        meta["tables"].append(entry)
    try:
        meta["timesys"] = [dict(ID=ts.ID, timeorigin=str(ts.timeorigin), timescale=ts.timescale,
                                refposition=ts.refposition) for ts in vot.iter_timesys()]
    except Exception:          # older astropy or no TIMESYS element
        meta["timesys"] = []
    infos = []
    try:
        for info in vot.iter_info():
            infos.append({"name": info.name, "value": str(info.value)[:200]})
    except Exception:
        pass
    meta["infos"] = infos
    return meta


def reduce_votable(content: bytes) -> tuple[pd.DataFrame, dict]:
    """VOTable bytes -> (reduced DataFrame, metadata dict incl. layout). Empty input -> empty frame."""
    if not content or not content.strip():
        return empty_frame(), {"tables": [], "layout": "empty"}
    from astropy.io.votable import parse
    vot = parse(io.BytesIO(content), verify="ignore")
    meta = field_metadata(vot)
    for info in meta.get("infos", []):
        if str(info.get("name", "")).upper() == "QUERY_STATUS" and str(info.get("value", "")).upper() == "ERROR":
            raise ValueError("DataLink returned QUERY_STATUS=ERROR")
    frames, layouts = [], []
    for tab in vot.iter_tables():
        t = tab.to_table(use_names_over_ids=True)
        if len(t) == 0:
            continue
        df, lay = reduce_table(t)
        frames.append(df)
        layouts.append(lay)
    meta["layout"] = ",".join(sorted(set(layouts))) or "empty"
    if not frames:
        return empty_frame(), meta
    df = pd.concat(frames, ignore_index=True)
    assert_no_photometry(df)
    return df, meta


def dumps_meta(meta: dict) -> str:
    return json.dumps(meta, indent=2, default=str)
