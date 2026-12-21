import io
import struct

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lastlightout import s0index as S
from lastlightout.holdout import CELL_SHIFT, cell_is_held_out


def _parquet_bytes(sids, row_group_size):
    t = pa.table({"source_id": pa.array(sids, pa.int64()),
                  "g_mag": pa.array([1.0] * len(sids), pa.float64())})
    buf = io.BytesIO()
    pq.write_table(t, buf, row_group_size=row_group_size)
    return buf.getvalue()


def _split(data):
    flen = S.footer_length(data[-8:])
    return data[-8 - flen:-8]


def test_footer_wrap_matches_full_read():
    sids = [5, 7, 7, 9, 12, 12, 40]
    data = _parquet_bytes(sids, 3)
    meta = S.metadata_from_footer(_split(data))
    full = pq.read_metadata(pa.BufferReader(data))
    assert meta.num_rows == full.num_rows == 7
    assert meta.num_row_groups == full.num_row_groups == 3
    rec = S.summarise_metadata(meta)
    assert rec["stats_ok"]
    assert rec["rg_num_rows"] == [3, 3, 1]
    assert rec["rg_sid_min"] == [5, 9, 40] and rec["rg_sid_max"] == [7, 12, 40]
    assert (rec["sid_min"], rec["sid_max"]) == (5, 40)


def test_footer_length_rejects_non_parquet():
    with pytest.raises(ValueError):
        S.footer_length(b"\x00" * 8)


def test_text_lists_and_paths():
    sizes = S.parse_sizes("./data/region=A0121/sector_002/EpochPhotometry_A0121_002_007.parquet\t123\n")
    md5 = S.parse_md5("0123456789abcdef0123456789abcdef  ./data/region=A0121/sector_002/"
                      "EpochPhotometry_A0121_002_007.parquet\n")
    (p,) = sizes
    assert sizes[p] == 123 and p in md5
    assert S.parse_path(p) == ("A0121", 2, 7)
    with pytest.raises(ValueError):
        S.parse_path("data/region=A0121/sector_002/EpochPhotometry_B000_002_007.parquet")


def test_region_ranges():
    assert S.region_pixel("000") == (2, 0)
    assert S.region_pixel("B333") == (3, 11 * 64 + 63)
    lo, hi = S.region_sid_range("000")
    assert lo == 0 and hi == 4**10 * 2**35
    # the last region of the sky ends at the last level-12 pixel
    assert S.region_sid_range("B333")[1] == 12 * 4**12 * 2**35
    # children tile their parent
    kids = [S.region_sid_range("A01" + d) for d in "0123"]
    assert kids[0][0] == S.region_sid_range("A01")[0]
    assert kids[-1][1] == S.region_sid_range("A01")[1]
    assert all(kids[i][1] == kids[i + 1][0] for i in range(3))


def test_heldout_counter_counts_only():
    c = S.HeldOutCounter()
    expect = sum(cell_is_held_out(x) for x in range(100, 200))
    assert c.count(100, 199) == expect
    assert c.count(5, 4) == 0
    rec = S.add_cells({"sid_min": 100 * CELL_SHIFT, "sid_max": 199 * CELL_SHIFT + 1}, c)
    assert rec["n_cells"] == 100 and rec["n_heldout_cells"] == expect


def _rec(region, sector, num, rgs, rows=None):
    mins = [a for a, _ in rgs]
    maxs = [b for _, b in rgs]
    n = rows or [10] * len(rgs)
    return {"path": f"{region}/{sector}/{num}", "region": region, "sector": sector,
            "file_num": num, "bytes": 1, "md5": "", "http_total_bytes": 1,
            "footer_bytes": 100, "num_rows": sum(n), "rg_num_rows": n,
            "rg_sid_min": mins, "rg_sid_max": maxs, "stats_ok": True,
            "sid_min": min(mins), "sid_max": max(maxs),
            "cell_min": min(mins) // CELL_SHIFT, "cell_max": max(maxs) // CELL_SHIFT}


def test_boundary_checks_counts():
    C = CELL_SHIFT
    recs = [
        _rec("000", 1, 1, [(0, 5), (5, 10)]),               # rg share a source
        _rec("000", 1, 2, [(10, 20)]),                      # shares edge source 10
        _rec("000", 1, 3, [(C + 1, C + 2), (C + 3, 2 * C)]),  # disjoint; cell 0 -> 1
        _rec("000", 2, 1, [(2 * C - 5, 2 * C + 1)]),        # overlaps previous
    ]
    out = S.boundary_checks(recs)
    assert out["files_rg_sorted_shared_source"] == 1
    assert out["files_rg_sorted_disjoint"] == 3
    assert out["consecutive_pairs"] == 3
    assert out["consecutive_shared_edge_source"] == 1
    assert out["consecutive_overlap"] == 1
    assert out["consecutive_disjoint"] == 1
    assert out["consecutive_cell_continues"] == 2         # 0->0 and the overlap
    assert out["sector_change_pairs"] == 1
    assert out["files_outside_region_range"] == 0
    assert out["distinct_cells_in_spans"] == 3


def test_records_to_table_roundtrip():
    c = S.HeldOutCounter()
    r = S.add_cells(_rec("000", 1, 1, [(0, 5)]), c)
    r.update(last_modified="", etag="", footer_sha256="x", num_row_groups=1,
             num_columns=2, created_by="t")
    t = S.records_to_table([r])
    assert t.num_rows == 1 and t.column("rg_sid_max").to_pylist() == [[5]]
