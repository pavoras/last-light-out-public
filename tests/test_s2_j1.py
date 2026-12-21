"""Tests of the J1 driver scripts/s2_j1.py on synthetic shards (no archive data)."""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))      # spawned workers inherit sys.path

import s2_j1 as J  # noqa: E402
from lastlightout import s2noise as S2  # noqa: E402
from lastlightout import synth  # noqa: E402
from lastlightout.holdout import cell_is_held_out, is_held_out  # noqa: E402


def _held_cell(start=20_000):
    c = start
    while not cell_is_held_out(c):
        c += 1
    return c


def _write_shard(path, seed, plant_held=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = synth.make_rows(n_sources=300, seed=seed, n_cells=3, rows_per_source=20.0)
    if plant_held:
        # one extra transit of a source in a held-out cell (copy of row 0's values)
        sid = np.int64(_held_cell()) << np.int64(43) | np.int64(12345)
        assert is_held_out(sid)
        for k, v in list(d.items()):
            if k in ("_ccd_len", "_xp_len"):
                d[k] = np.r_[v, v[:1]]
            elif k == "_ccd_val":
                d[k] = np.r_[v, v[:9]]
            elif k == "_xp_val":
                d[k] = np.r_[v, v[:2]]
            elif k == "source_id":
                d[k] = np.r_[v, sid]
            else:
                d[k] = np.r_[v, v[:1]]
    pq.write_table(synth.to_table(d), path, compression="zstd")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RUNNING = "EpochPhotometry_9_9_000.parquet"
GIT = {"commit": "c" * 40, "dirty": False, "code_sha256": "d" * 64}


def _files_list(root, names):
    p = root / "files.txt"
    p.write_text("".join(f"Gaia/gdr3/x/EpochPhotometry/{n}\n" for n in sorted(names)),
                 encoding="ascii")
    return p


def _results(root, n=3, plant_in=None):
    """results/<job>/ layout: two jobs with result.json, one without (unfinished, not
    read), and results/files.txt listing the finished shards."""
    names = []
    for j, job in enumerate(("job_a", "job_b")):
        d = root / job
        d.mkdir(parents=True)
        files = {}
        for k in range(n if j == 0 else 1):
            name = f"EpochPhotometry_{j}_{k}_000.parquet"
            _write_shard(d / name, seed=100 + 10 * j + k, plant_held=(plant_in == name))
            files[name] = {"size": (d / name).stat().st_size, "sha256": _sha(d / name)}
            names.append(name)
        (d / "result.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    junk = root / "job_running"
    junk.mkdir()
    _write_shard(junk / RUNNING, seed=999)
    _files_list(root, names)
    return names


def _run(results, out, workers=1, threads=1, **kw):
    lines = []
    kw = {"cut_cells": None, "no_cut_cells": True, "files_list": Path(results) / "files.txt",
          "git_info": GIT, "min_free_gb": 0.0, "retry_s": 0.0, **kw}
    m = J.run(results, out, workers=workers, threads=threads, log=lines.append, **kw)
    return m, lines


def _no_ids(lines):
    # source ids are ~1e17-1e18; nothing printed may contain a number of 13+ digits
    for ln in lines:
        assert not re.search(r"\d{13,}", ln), ln


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("j1")
    names = _results(root / "results")
    return root, names


def test_discovery_ignores_jobs_without_result_json(tree):
    root, names = tree
    found, rep = J.discover(root / "results", root / "results" / "files.txt")
    assert [f["name"] for f in found] == names
    assert rep["jobs_finished"] == 2 and rep["jobs_unfinished"] == 1
    assert rep["missing_from_files_list"] == rep["not_in_files_list"] == 0
    assert all("job_running" not in f["path"] for f in found)


def _copy_results(src, dst):
    import shutil
    shutil.copytree(src, dst)
    return dst


def test_input_set_must_match_files_list_and_result_json(tree, tmp_path):
    root, names = tree
    # (a) the files list also names the unfinished job's shard: missing -> error / --partial
    r = _copy_results(root / "results", tmp_path / "a")
    fl = _files_list(tmp_path, names + [RUNNING])
    with pytest.raises(J.DiscoveryError, match="not among the finished jobs"):
        J.discover(r, fl)
    found, rep = J.discover(r, fl, partial=True)
    assert len(found) == 4 and rep["missing_from_files_list"] == 1
    # (b) a finished shard that the files list does not name: error, even with --partial
    fl2 = _files_list(tmp_path, names[1:])
    with pytest.raises(J.DiscoveryError, match="not in the files list"):
        J.discover(r, fl2, partial=True)
    # (c) a parquet in a finished job that its result.json does not list: always an error
    r3 = _copy_results(root / "results", tmp_path / "c")
    (r3 / "job_a" / names[0]).rename(r3 / "job_a" / "EpochPhotometry_7_7_000.parquet")
    with pytest.raises(J.DiscoveryError, match="not in their result.json"):
        J.discover(r3, r3 / "files.txt", partial=True)
    # (d) a listed shard missing from its job directory: error unless --partial
    r4 = _copy_results(root / "results", tmp_path / "d")
    (r4 / "job_a" / names[0]).unlink()
    with pytest.raises(J.DiscoveryError, match="missing"):
        J.discover(r4, r4 / "files.txt")
    found, rep = J.discover(r4, r4 / "files.txt", partial=True)
    assert len(found) == 3 and rep["job_listed_missing"] == 1
    # (e) no files list at all: only with --partial
    with pytest.raises(J.DiscoveryError, match="files list"):
        J.discover(r, None)
    # (f) the driver refuses before writing anything
    with pytest.raises(J.DiscoveryError):
        _run(r, tmp_path / "o", files_list=fl)
    assert not (tmp_path / "o").exists()


def test_resume_skips_done_and_n1_equals_n3_default_threads(tree):
    root, names = tree
    # default threads: (cpu - 2) // workers, so N=1 and N=3 run different thread counts
    m1, l1 = _run(root / "results", root / "o1", workers=1, threads=None)
    assert m1["totals"] == {**m1["totals"], "done": 4, "failed": 0, "skipped": 0}
    _no_ids(l1)
    m3, l3 = _run(root / "results", root / "o3", workers=3, threads=None)
    assert m3["totals"]["done"] == 4
    if (os.cpu_count() or 2) >= 6:
        assert m1["threads_per_worker"] != m3["threads_per_worker"]
    for n in names:
        o = J.output_name(n)
        assert (root / "o1" / o).read_bytes() == (root / "o3" / o).read_bytes()
    # manifest content
    man = json.loads((root / "o1" / "manifest.json").read_text(encoding="utf-8"))
    assert man["config_sha256"] and man["model"] == "unit" and man["flag_counts_provisional"]
    assert man["git"] == GIT and man["cut_cells_sha256"] == J.NO_CUTS_SHA
    for e in man["shards"]:
        assert e["status"] == "done" and e["input_sha256"] == _sha(e["path"])
        assert e["output_sha256"] == _sha(root / "o1" / e["output"])
        assert e["shard_rows"] > 0 and e["peak_rss_bytes"] > 0 and e["seconds"] > 0
        assert e["dev_rows"] <= e["shard_open_rows"] <= e["shard_rows"]
    assert man["counts"]["shard_rows"] == sum(e["shard_rows"] for e in man["shards"])
    # dev_rows = rows of dev cells only (val rows are in shard_open_rows, not in dev_rows)
    from lastlightout import f3
    from lastlightout import vproduct as VP
    cfg = VP.load_config()
    dev = 0
    for e in man["shards"]:
        kept = f3.read_drop_holdout(e["path"], columns=["source_id"]).kept
        cell = kept.column("source_id").to_numpy() >> 43
        u, inv = np.unique(cell, return_inverse=True)
        dev += int((VP.cell_partition(u, cfg["devval_salt"])[inv] == 0).sum())
    assert man["counts"]["dev_rows"] == dev > 0
    # npz meta: commit, model, provisional flag, config and cut-list hashes
    from lastlightout import vproduct as VP
    _, meta = VP.load_npz(root / "o1" / J.output_name(names[0]))
    assert meta["commit"] == GIT["commit"] and meta["code_sha256"] == GIT["code_sha256"]
    assert meta["dirty"] is False and meta["model"] == "unit"
    assert meta["flag_counts_provisional"] is True
    assert meta["config_sha256"] == man["config_sha256"] and meta["cut_cells_sha256"] == J.NO_CUTS_SHA
    # resume: everything skipped, bytes unchanged; counts come from the npz meta even
    # without the old manifest (killed before it was written)
    before = {n: _sha(root / "o1" / J.output_name(n)) for n in names}
    (root / "o1" / "manifest.json").unlink()
    m1b, l1b = _run(root / "results", root / "o1", workers=2)
    assert m1b["totals"]["skipped"] == 4 and m1b["totals"]["done"] == 0
    assert all(e["status"] == "skipped_complete" for e in m1b["shards"])
    for a, b in zip(m1b["shards"], man["shards"]):
        assert all(a[k] == b[k] for k in J.COUNT_KEYS)
    assert m1b["counts"] == man["counts"]
    assert {n: _sha(root / "o1" / J.output_name(n)) for n in names} == before
    # one output removed -> only that one is redone, to the same bytes
    (root / "o1" / J.output_name(names[1])).unlink()
    m1c, _ = _run(root / "results", root / "o1", workers=2)
    assert m1c["totals"]["done"] == 1 and m1c["totals"]["skipped"] == 3
    assert _sha(root / "o1" / J.output_name(names[1])) == before[names[1]]
    # a --limit run into the same folder keeps the counts of the shards it skips
    m1d, _ = _run(root / "results", root / "o1", workers=1, limit=2)
    assert m1d["totals"]["skipped"] == 2
    assert all(e["shard_rows"] > 0 for e in m1d["shards"])


def test_resume_key_includes_code_version(tree):
    root, names = tree
    out = root / "git"
    _run(root / "results", out, limit=1)
    m, _ = _run(root / "results", out, limit=1)
    assert m["totals"]["skipped"] == 1
    m, _ = _run(root / "results", out, limit=1, git_info={**GIT, "commit": "e" * 40})
    assert m["totals"]["done"] == 1                       # new commit: redone
    m, _ = _run(root / "results", out, limit=1, git_info={**GIT, "commit": "e" * 40,
                                                         "code_sha256": "f" * 64, "dirty": True})
    assert m["totals"]["done"] == 1                       # dirty tree, other code: redone
    # a full run on a dirty tree is refused unless allowed
    with pytest.raises(J.DirtyTreeError):
        _run(root / "results", root / "dirty", git_info={**GIT, "dirty": True})
    assert not (root / "dirty").exists()
    m, _ = _run(root / "results", root / "dirty", git_info={**GIT, "dirty": True},
                allow_dirty=True, limit=1)
    assert m["git"]["dirty"] is True


def test_git_state_and_code_hash_ignore_line_endings(tmp_path):
    g = J.git_state()
    assert set(g) == {"commit", "dirty", "code_sha256"} and len(g["code_sha256"]) == 64
    for p in J.CODE_FILES:
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes((ROOT / p).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert J.code_sha256(tmp_path) == J.code_sha256(ROOT)
    (tmp_path / J.CODE_FILES[1]).write_bytes(b"# changed\n")
    assert J.code_sha256(tmp_path) != J.code_sha256(ROOT)


def test_partial_output_after_kill_is_not_complete(tree):
    root, names = tree
    out = root / "ok"
    _run(root / "results", out, workers=1)
    good = {n: (out / J.output_name(n)).read_bytes() for n in names}
    # (a) killed during the write: only the .tmp exists
    p0 = out / J.output_name(names[0])
    p0.rename(p0.with_name(p0.name + ".tmp"))
    # (b) truncated output under the final name
    p1 = out / J.output_name(names[1])
    p1.write_bytes(good[names[1]][: len(good[names[1]]) // 2])
    # (c) corrupted byte inside a member (zip CRC fails)
    p2 = out / J.output_name(names[2])
    b = bytearray(good[names[2]])
    b[len(b) // 3] ^= 0xFF
    p2.write_bytes(bytes(b))
    m, _ = _run(root / "results", out, workers=2)
    assert m["totals"]["done"] == 3 and m["totals"]["skipped"] == 1
    for n in names:
        assert (out / J.output_name(n)).read_bytes() == good[n]


def test_output_from_other_config_or_input_is_redone(tree):
    root, names = tree
    out = root / "cfg"
    _run(root / "results", out, workers=1)
    p = out / J.output_name(names[0])
    from lastlightout import vproduct as VP
    arrays, meta = VP.load_npz(p)
    VP.save_npz_det(p, arrays, {**meta, "input_sha256": "0" * 64})
    m, _ = _run(root / "results", out, workers=1)
    assert m["totals"]["done"] == 1


def test_planted_held_out_row_is_dropped(tmp_path):
    clean, planted = tmp_path / "clean", tmp_path / "planted"
    _results(clean, n=1)
    _results(planted, n=1, plant_in="EpochPhotometry_0_0_000.parquet")
    mc, _ = _run(clean, tmp_path / "oc")
    mp, lines = _run(planted, tmp_path / "op")
    _no_ids(lines)
    ec, ep = mc["shards"][0], mp["shards"][0]
    assert ep["status"] == "done" and ep["held_out_rows_dropped"] == 1 and ec["held_out_rows_dropped"] == 0
    assert ep["shard_rows"] == ec["shard_rows"] + 1 and ep["shard_open_rows"] == ec["shard_open_rows"]
    a = J.load_j1(tmp_path / "oc" / ep["output"])
    b = J.load_j1(tmp_path / "op" / ep["output"])
    for s in J.SPACES:
        for k in a[s][0]:
            if s == "totals" and k in ("shard_rows", "held_out_rows_dropped"):
                continue
            assert np.array_equal(a[s][0][k], b[s][0][k]), (s, k)
    assert "held_out_dropped=1 " in " ".join(lines)


def test_transit_stats_refuses_held_out_rows_directly():
    # the second lock layer behind the reader
    from lastlightout import vproduct as VP
    import dataclasses
    rows = VP.extract_rows(synth.make_table(n_sources=50, seed=5, n_cells=1))
    sid = rows.sid.copy()
    sid[0] = (np.int64(_held_cell()) << np.int64(43)) | np.int64(7)
    with pytest.raises(VP.HoldoutViolation):
        S2.transit_stats(dataclasses.replace(rows, sid=sid), VP.load_config(), S2.unit_model(VP.load_config()))


def test_outputs_merge_with_merge_acc_in_any_order(tree):
    root, names = tree
    out = root / "m"
    _run(root / "results", out, workers=1)
    paths = [out / J.output_name(n) for n in names]
    for s in J.SPACES:
        a, ma = J.merge_j1(paths, s, allow_provisional=True)
        b, _ = J.merge_j1(list(reversed(paths)), s, allow_provisional=True)
        assert sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)
        assert ma["part"] == "dev" and ma["provisional"] is (s == "flags")
        assert ma["commit"] == GIT["commit"] and ma["cut_cells_sha256"] == J.NO_CUTS_SHA
    tot, _ = J.merge_j1(paths, "totals")
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert int(tot["shard_rows"][0]) == sum(e["shard_rows"] for e in man["shards"])
    fl, _ = J.merge_j1(paths, "flags", allow_provisional=True)
    beta, _ = J.merge_j1(paths, "beta")
    assert fl["flag_counts"].shape[1:] == (4, 32, 2, 4)
    assert int(beta["H_ntr"].sum()) == int(tot["dev_visits"][0])


def test_merge_refuses_provisional_duplicates_and_mixed_hashes(tree, tmp_path):
    root, names = tree
    out = tmp_path / "m"
    _run(root / "results", out, workers=1)
    paths = [out / J.output_name(n) for n in names]
    # unit-model flag counts are not final input without the opt-in
    with pytest.raises(S2.MergeError, match="provisional"):
        J.merge_j1(paths, "flags")
    with pytest.raises(S2.MergeError, match="provisional"):
        S2.merge_acc([J.load_j1(p)["flags"] for p in paths])
    fl, meta = J.merge_j1(paths, "flags", allow_provisional=True)
    assert meta["provisional"] is True
    with pytest.raises(S2.MergeError, match="provisional"):
        S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"], meta=meta)
    S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"], meta=meta, allow_provisional=True)
    # the same shard twice (e.g. done on two machines)
    with pytest.raises(S2.MergeError, match="twice"):
        J.merge_j1(paths + paths[:1], "beta")
    dup = tmp_path / "dup.j1.npz"
    dup.write_bytes(paths[0].read_bytes())
    with pytest.raises(S2.MergeError, match="twice"):
        J.merge_j1(paths + [dup], "beta")
    # mixed commit, mixed cut list (with / without cut cells), mixed config, mixed spaces
    from lastlightout import vproduct as VP
    for key, val in (("commit", "e" * 40), ("cut_cells_sha256", "a" * 64),
                     ("config_sha256", "b" * 64), ("code_sha256", "c" * 64)):
        arrays, meta0 = VP.load_npz(paths[0])
        other = tmp_path / f"{key}.j1.npz"
        VP.save_npz_det(other, arrays, {**meta0, key: val})
        with pytest.raises(S2.MergeError, match=key):
            J.merge_j1(paths[1:] + [other], "beta")
    a = J.load_j1(paths[0])
    with pytest.raises(S2.MergeError, match="space"):
        S2.merge_acc([a["beta"], J.load_j1(paths[1])["band"]])


def _cut_list(path, rows):
    path.write_text("path,edge,cell\n" + "".join(
        f"data/region=x/sector_y/{n},first,{int(c)}\n" for n, c in rows), encoding="utf-8")
    return path


def test_cut_cells_are_skipped(tmp_path):
    res = tmp_path / "r"
    _results(res, n=1)
    found, _ = J.discover(res, res / "files.txt")
    from lastlightout import f3
    kept = f3.read_drop_holdout(found[0]["path"], columns=["source_id"]).kept
    cells = np.unique(kept.column("source_id").to_numpy() >> 43)
    cut = _cut_list(tmp_path / "cut.csv", [(found[0]["name"], c) for c in cells])
    m, lines = _run(res, tmp_path / "o", cut_cells=cut, no_cut_cells=False)
    e = m["shards"][0]
    assert e["status"] == "done" and e["cut_cells_listed"] == cells.size and e["dev_sources"] == 0
    assert e["cut_cells_matched"] == cells.size and e["dev_rows"] == 0
    assert m["cut_cells_sha256"] == _sha(cut) and not m["warnings"]
    # the cut output never merges with an output made without cut cells
    m2, _ = _run(res, tmp_path / "o2")
    with pytest.raises(S2.MergeError, match="cut_cells_sha256"):
        J.merge_j1([tmp_path / "o" / e["output"], tmp_path / "o2" / m2["shards"][1]["output"]],
                   "beta")


def test_missing_or_unmatched_cut_list(tmp_path):
    res = tmp_path / "r"
    _results(res, n=1)
    with pytest.raises(J.CutListError):
        _run(res, tmp_path / "o", cut_cells=tmp_path / "absent.csv", no_cut_cells=False)
    with pytest.raises(J.CutListError):
        _run(res, tmp_path / "o", cut_cells=None, no_cut_cells=False)
    # a cut list from another draw: cells that occur in no input, and a shard not among them
    found, _ = J.discover(res, res / "files.txt")
    cut = _cut_list(tmp_path / "cut.csv", [(found[0]["name"], 1), (found[0]["name"], 2),
                                           ("EpochPhotometry_5_5_000.parquet", 3)])
    m, lines = _run(res, tmp_path / "o", cut_cells=cut, no_cut_cells=False)
    assert m["totals"]["done"] == 2
    assert m["counts"]["cut_cells_listed"] == 2 and m["counts"]["cut_cells_matched"] == 0
    assert any("1 of 2 listed shards are not among the inputs" in w for w in m["warnings"])
    assert any("2 of 2 listed cells match no cell" in w for w in m["warnings"])
    assert sum(ln.startswith("WARNING") for ln in lines) == 2
    _no_ids(lines)


def test_sha_mismatch_fails_without_output(tmp_path):
    res = tmp_path / "r"
    names = _results(res, n=1)
    rj = res / "job_a" / "result.json"
    d = json.loads(rj.read_text(encoding="utf-8"))
    d["files"][names[0]]["sha256"] = "0" * 64
    rj.write_text(json.dumps(d), encoding="utf-8")
    m, lines = _run(res, tmp_path / "o")
    e = {x["name"]: x for x in m["shards"]}
    assert e[names[0]]["status"] == "failed"
    assert e[names[0]]["error"] == "input sha256 differs from result.json"
    assert e[names[0]]["input_sha256"] == _sha(res / "job_a" / names[0])
    assert e[names[1]]["status"] == "done" and m["totals"]["failed"] == 1
    assert not (tmp_path / "o" / J.output_name(names[0])).exists()


def test_read_retries_os_errors_and_resumes_at_offset(tmp_path, monkeypatch):
    p = tmp_path / "f.bin"
    data = bytes(range(256)) * 40
    p.write_bytes(data)
    real_open = open
    calls = {"n": 0}

    class Flaky:
        def __init__(self, f):
            self.f, self.reads = f, 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

        def fileno(self):
            return self.f.fileno()

        def seek(self, n):
            return self.f.seek(n)

        def read(self, n):
            self.reads += 1
            if calls["n"] <= 3 and self.reads == 2:
                raise OSError("network name no longer available")
            return self.f.read(n)

    def flaky_open(path, mode="r", *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("share gone")
        return Flaky(real_open(path, mode, *a, **k))

    monkeypatch.setattr(J, "open", flaky_open, raising=False)
    monkeypatch.setattr(J, "CHUNK", 1000)
    sleeps = []
    assert bytes(J.read_bytes_retry(p, retries=5, backoff_s=1.0, sleep=sleeps.append)) == data
    assert sleeps == [1.0, 2.0, 4.0]
    calls["n"] = 0
    with pytest.raises(OSError):
        J.read_bytes_retry(p, retries=1, backoff_s=0.0, sleep=sleeps.append)


# module-level, so that spawned workers can import them
def _kill_first(job):
    marker = Path(job["out"] + ".killed")
    if job["name"] == "EpochPhotometry_0_1_000.parquet" and not marker.exists():
        marker.write_text("x", encoding="utf-8")
        os._exit(3)
    return J.process_shard(job)


def _kill_always(job):
    if job["name"] == "EpochPhotometry_0_1_000.parquet":
        os._exit(3)
    return J.process_shard(job)


def _hang(job):
    if job["name"] == "EpochPhotometry_0_1_000.parquet":
        time.sleep(300)
    return J.process_shard(job)


def test_killed_worker_is_retried_and_the_run_continues(tree, tmp_path):
    root, names = tree
    ref = tmp_path / "ref"
    _run(root / "results", ref, workers=1)
    m, lines = _run(root / "results", tmp_path / "k1", workers=2, worker_fn=_kill_first)
    assert m["totals"]["done"] == 4 and m["totals"]["failed"] == 0
    assert m["totals"]["pool_restarts"] >= 1 and m["totals"]["retried"] >= 1
    for n in names:
        o = J.output_name(n)
        assert (tmp_path / "k1" / o).read_bytes() == (ref / o).read_bytes()
    # a shard that always kills its worker fails after the retry cap; the others finish
    m, lines = _run(root / "results", tmp_path / "k2", workers=1, worker_fn=_kill_always,
                    max_retries=2)
    e = {x["name"]: x for x in m["shards"]}
    bad = e["EpochPhotometry_0_1_000.parquet"]
    assert bad["status"] == "failed" and bad["error"] == "worker process lost (retry limit)"
    assert bad["retries"] == 3
    assert m["totals"]["done"] == 3 and m["totals"]["failed"] == 1
    _no_ids(lines)


def test_stalled_shard_times_out(tree, tmp_path):
    root, names = tree
    t0 = time.monotonic()
    m, lines = _run(root / "results", tmp_path / "h", workers=2, worker_fn=_hang,
                    shard_timeout_s=30.0, max_retries=0)
    assert time.monotonic() - t0 < 250
    e = {x["name"]: x for x in m["shards"]}
    bad = e["EpochPhotometry_0_1_000.parquet"]
    assert bad["status"] == "failed" and bad["error"] == "timeout (retry limit)"
    assert m["totals"]["done"] == 3 and m["totals"]["failed"] == 1


def test_low_memory_defers_then_fails_without_output(tmp_path):
    res = tmp_path / "r"
    _results(res, n=1)
    m, lines = _run(res, tmp_path / "o", min_free_gb=1e6, max_deferrals=1)
    assert m["totals"]["failed"] == 2 and m["totals"]["done"] == 0
    assert all("deferral limit" in e["error"] for e in m["shards"])
    assert not list((tmp_path / "o").glob("*.npz"))
    assert sum("deferred" in ln for ln in lines) == 2
