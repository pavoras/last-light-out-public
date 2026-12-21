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
# the real code hash: workers check the code on disk against it
GIT = {"commit": "c" * 40, "dirty": False, "code_sha256": J.code_sha256()}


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
    # (e) no files list at all: an error also with --partial; only --no-files-check runs
    with pytest.raises(J.DiscoveryError, match="files list"):
        J.discover(r, None)
    with pytest.raises(J.DiscoveryError, match="no-files-check"):
        J.discover(r, None, partial=True)
    with pytest.raises(J.DiscoveryError, match="files list missing"):
        J.discover(r, tmp_path / "absent.txt", partial=True)
    found, rep = J.discover(r, None, partial=True, no_files_check=True)
    assert len(found) == 4 and rep["files_check"] is False
    # --partial with a list still checks it (b above); the driver records the check
    m, _ = _run(r, tmp_path / "nf", files_list=None, no_files_check=True, limit=1)
    assert m["input_set"]["files_check"] is False
    with pytest.raises(J.DiscoveryError, match="contradict"):
        _run(r, tmp_path / "nf", files_list=fl, no_files_check=True)
    # (f) the driver refuses before writing anything
    with pytest.raises(J.DiscoveryError):
        _run(r, tmp_path / "o", files_list=fl)
    assert not (tmp_path / "o").exists()


def test_files_list_resolution(tmp_path):
    fl = _files_list(tmp_path, ["a.parquet"])
    absent = tmp_path / "absent.txt"
    assert J.resolve_files_list(fl) == fl
    assert J.resolve_files_list(None, default=fl) == fl        # default found: checked
    with pytest.raises(J.DiscoveryError, match="no-files-check"):
        J.resolve_files_list(absent)
    with pytest.raises(J.DiscoveryError, match="no-files-check"):
        J.resolve_files_list(None, default=absent)               # default missing: error
    assert J.resolve_files_list(None, no_files_check=True, default=absent) is None
    with pytest.raises(J.DiscoveryError, match="contradict"):
        J.resolve_files_list(fl, no_files_check=True)


def test_resume_skips_done_and_n1_equals_n3_default_threads(tree):
    root, names = tree
    # default threads: (cpu - 2) // workers, so N=1 and N=3 run different thread counts
    m1, l1 = _run(root / "results", root / "o1", workers=1, threads=None)
    assert m1["totals"] == {**m1["totals"], "done": 4, "failed": 0, "skipped": 0}
    _no_ids(l1)
    # the workers' numba cache is the code-keyed directory (kernels cached there)
    assert list(Path(J.numba_cache_dir(GIT["code_sha256"])).rglob("*.nbi"))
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


def test_resume_key_is_the_code_hash_not_the_commit(tree):
    root, names = tree
    out = root / "git"
    _run(root / "results", out, limit=1)
    p = out / J.output_name(names[0])
    first = p.read_bytes()
    m, _ = _run(root / "results", out, limit=1)
    assert m["totals"]["skipped"] == 1
    # a commit (or a dirty flag) that leaves the code hash unchanged: no redo
    m, _ = _run(root / "results", out, limit=1, git_info={**GIT, "commit": "e" * 40})
    assert m["totals"]["skipped"] == 1 and m["shards"][0]["output_commit"] == GIT["commit"]
    m, _ = _run(root / "results", out, limit=1, git_info={**GIT, "commit": None, "dirty": True})
    assert m["totals"]["skipped"] == 1 and p.read_bytes() == first
    # an output made by other code is redone
    from lastlightout import vproduct as VP
    arrays, meta = VP.load_npz(p)
    VP.save_npz_det(p, arrays, {**meta, "code_sha256": "f" * 64})
    m, _ = _run(root / "results", out, limit=1)
    assert m["totals"]["done"] == 1 and p.read_bytes() == first
    # a full run on a dirty tree is refused unless allowed
    with pytest.raises(J.DirtyTreeError):
        _run(root / "results", root / "dirty", git_info={**GIT, "dirty": True})
    assert not (root / "dirty").exists()
    m, _ = _run(root / "results", root / "dirty", git_info={**GIT, "dirty": True},
                allow_dirty=True, limit=1)
    assert m["git"]["dirty"] is True


def test_worker_refuses_code_other_than_the_stamp(tree, tmp_path):
    # the stamp taken at start differs from the code on disk (edited or pulled mid-run):
    # every shard fails, nothing is written under the old stamp
    root, names = tree
    m, lines = _run(root / "results", tmp_path / "o", workers=2,
                    git_info={**GIT, "code_sha256": "0" * 64})
    assert m["totals"]["failed"] == 4 and m["totals"]["done"] == 0
    assert all(e["error"] == J.CODE_CHANGED for e in m["shards"])
    assert not list((tmp_path / "o").glob("*.npz*"))


def _job(shard, out, cfg_path=J.DEFAULT_CONFIG):
    from lastlightout import vproduct as VP
    want = {"format": J.FORMAT, "spaces": list(J.SPACES), "code_sha256": GIT["code_sha256"],
            "config_sha256": VP.config_sha256(VP.load_config(cfg_path)), "model": "unit",
            "input_sha256": shard["expected_sha256"], "cut_cells_sha256": J.NO_CUTS_SHA,
            "shard": Path(shard["name"]).stem}
    return {"idx": 0, "name": shard["name"], "path": shard["path"],
            "expected_sha256": shard["expected_sha256"], "config": str(cfg_path),
            "cut_cells": [], "want": want, "record": {"commit": None, "dirty": True},
            "out": str(out), "min_free_bytes": 0, "write_backoff_s": 0.0}


def test_code_change_during_a_shard_fails_it_and_drops_the_numba_cache(tree, tmp_path, monkeypatch):
    # in-process: the second hash (before the write) differs from the stamp
    root, names = tree
    found, _ = J.discover(root / "results", root / "results" / "files.txt")
    out = tmp_path / "x.j1.npz"
    cache = tmp_path / "nc"
    (cache / "sub").mkdir(parents=True)
    (cache / "sub" / "k.nbi").write_bytes(b"x")
    job = {**_job(found[0], out), "numba_cache_dir": str(cache)}
    real, calls = J.code_sha256, []

    def changing(root=J.ROOT, files=None):
        calls.append(1)
        return real(root, files) if len(calls) == 1 else "1" * 64
    monkeypatch.setattr(J, "code_sha256", changing)
    monkeypatch.setattr(J, "numba_cache_paths",
                        lambda: [os.path.normcase(os.path.abspath(cache / "sub"))])
    r = J.process_shard(job)
    assert r == {"status": "failed", "error": J.CODE_CHANGED} and len(calls) == 2
    assert not out.exists() and not cache.exists()
    # unchanged code: the same job succeeds
    monkeypatch.setattr(J, "code_sha256", real)
    r = J.process_shard({**job, "numba_cache_dir": None})
    assert r["status"] == "done" and out.is_file()


def test_code_hash_covers_the_import_graph(tmp_path):
    files = J.code_files()
    for f in ("scripts/s2_j1.py", "src/lastlightout/__init__.py", "src/lastlightout/hpx.py",
              "src/lastlightout/s1draw.py", "src/lastlightout/s2noise.py",
              "src/lastlightout/vproduct.py", "src/lastlightout/kernels.py",
              "src/lastlightout/detmath.py", "src/lastlightout/f3.py",
              "src/lastlightout/holdout.py"):
        assert f in files, f
    assert "src/lastlightout/synth.py" not in files
    assert not any("/pool/" in f for f in files)
    # every module the J1 computation imported in this process is covered; one that is not
    # (synth, imported by the tests) is reported
    from lastlightout import vproduct as VP
    VP.cell_beta_band([1, 2], VP.load_config())              # lazy import of s1draw -> hpx
    out = J.modules_outside(files)
    assert "lastlightout.synth" in out
    assert not {"lastlightout.hpx", "lastlightout.s1draw", "lastlightout.s2noise"} & set(out)
    assert J.modules_outside(files, before=frozenset(sys.modules)) == []
    # derived from the graph, not a hand list: a new import inside a function counts
    for p in [*files, "src/lastlightout/synth.py"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes((ROOT / p).read_bytes())
    hpx = tmp_path / "src/lastlightout/hpx.py"
    hpx.write_bytes(hpx.read_bytes() + b"\n\ndef _x():\n    from .synth import make_rows\n")
    assert "src/lastlightout/synth.py" in J.code_files(tmp_path)
    assert J.code_sha256(tmp_path) != J.code_sha256(ROOT)


def test_git_state_and_code_hash_ignore_line_endings(tmp_path):
    g = J.git_state()
    assert set(g) == {"commit", "dirty", "code_sha256", "code_files"}
    assert g["code_sha256"] == J.code_sha256() and g["code_files"] == list(J.code_files())
    files = J.code_files()
    for p in files:
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes((ROOT / p).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert J.code_sha256(tmp_path) == J.code_sha256(ROOT)
    (tmp_path / "src/lastlightout/hpx.py").write_bytes(b"# changed\n")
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
    kw = {"allow_no_cuts": True}          # the test outputs are made with --no-cut-cells
    for s in J.SPACES:
        a, ma = J.merge_j1(paths, s, allow_provisional=True, **kw)
        b, mb = J.merge_j1(list(reversed(paths)), s, allow_provisional=True, **kw)
        assert sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)
        assert ma == mb and ma["part"] == "dev" and ma["provisional"] is (s == "flags")
        assert ma["commits"] == [GIT["commit"]] and ma["cut_cells_sha256"] == J.NO_CUTS_SHA
        assert ma["code_sha256"] == GIT["code_sha256"] and ma["dirty"] is False
        assert ma["shard_keys"] == sorted(ma["shard_keys"]) and len(ma["shard_keys"]) == 8
    tot, _ = J.merge_j1(paths, "totals", **kw)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert int(tot["shard_rows"][0]) == sum(e["shard_rows"] for e in man["shards"])
    fl, _ = J.merge_j1(paths, "flags", allow_provisional=True, **kw)
    beta, _ = J.merge_j1(paths, "beta", **kw)
    assert fl["flag_counts"].shape[1:] == (4, 32, 2, 4)
    assert int(beta["H_ntr"].sum()) == int(tot["dev_visits"][0])


def test_merge_refuses_provisional_duplicates_and_mixed_hashes(tree, tmp_path):
    root, names = tree
    out = tmp_path / "m"
    _run(root / "results", out, workers=1)
    paths = [out / J.output_name(n) for n in names]
    kw = {"allow_no_cuts": True}
    assert S2.NO_CUTS_SHA == J.NO_CUTS_SHA
    # unit-model flag counts are not final input without the opt-in
    with pytest.raises(S2.MergeError, match="provisional"):
        J.merge_j1(paths, "flags", **kw)
    with pytest.raises(S2.MergeError, match="provisional"):
        S2.merge_acc([J.load_j1(p)["flags"] for p in paths], **kw)
    fl, meta = J.merge_j1(paths, "flags", allow_provisional=True, **kw)
    assert meta["provisional"] is True
    with pytest.raises(S2.MergeError, match="provisional"):
        S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"], meta=meta)
    S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"], meta=meta, allow_provisional=True)
    # meta is required: no silent None
    with pytest.raises(TypeError):
        S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"])
    with pytest.raises(S2.MergeError, match="merge_acc meta"):
        S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"], meta=None)
    _, mbeta = J.merge_j1(paths, "beta", **kw)
    with pytest.raises(S2.MergeError, match="flags"):
        S2.mask_bits_from_counts(fl["gid"], fl["flag_counts"], meta=mbeta)
    # a set made without cut list needs the opt-in
    with pytest.raises(S2.MergeError, match="cut-cell list"):
        J.merge_j1(paths, "beta")
    # the same shard twice (e.g. done on two machines)
    with pytest.raises(S2.MergeError, match="twice"):
        J.merge_j1(paths + paths[:1], "beta", **kw)
    dup = tmp_path / "dup.j1.npz"
    dup.write_bytes(paths[0].read_bytes())
    with pytest.raises(S2.MergeError, match="twice"):
        J.merge_j1(paths + [dup], "beta", **kw)
    # mixed cut list (with / without cut cells), mixed config, mixed code: refused
    from lastlightout import vproduct as VP
    for key, val in (("cut_cells_sha256", "a" * 64), ("config_sha256", "b" * 64),
                     ("code_sha256", "c" * 64), ("model", "m2")):
        arrays, meta0 = VP.load_npz(paths[0])
        other = tmp_path / f"{key}.j1.npz"
        VP.save_npz_det(other, arrays, {**meta0, key: val})
        with pytest.raises(S2.MergeError, match=key):
            J.merge_j1(paths[1:] + [other], "beta", **kw)
    a = J.load_j1(paths[0])
    with pytest.raises(S2.MergeError, match="space"):
        S2.merge_acc([a["beta"], J.load_j1(paths[1])["band"]], **kw)
    # another commit with the same code hash merges; the commits are recorded
    arrays, meta0 = VP.load_npz(paths[0])
    other = tmp_path / "commit.j1.npz"
    VP.save_npz_det(other, arrays, {**meta0, "commit": "e" * 40, "dirty": True})
    full, mfull = J.merge_j1(paths, "beta", **kw)
    m2, mm2 = J.merge_j1(paths[1:] + [other], "beta", **kw)
    assert all(np.array_equal(full[k], m2[k]) for k in full)
    assert mm2["commits"] == sorted(["e" * 40, GIT["commit"]]) and mm2["dirty"] is False
    # all inputs dirty: only with the opt-in
    dirty = []
    for k, p in enumerate(paths):
        arrays, meta0 = VP.load_npz(p)
        dirty.append(tmp_path / f"dirty{k}.j1.npz")
        VP.save_npz_det(dirty[-1], arrays, {**meta0, "dirty": True})
    with pytest.raises(S2.MergeError, match="dirty"):
        J.merge_j1(dirty, "beta", **kw)
    _, md = J.merge_j1(dirty, "beta", allow_dirty=True, **kw)
    assert md["dirty"] is True
    # merged results carry their shard keys: a second merge refuses an overlap
    A, mA = J.merge_j1(paths[:2], "beta", **kw)
    B, mB = J.merge_j1(paths[2:], "beta", **kw)
    AB, mAB = S2.merge_acc([(A, mA), (B, mB)], **kw)
    assert all(np.array_equal(AB[k], full[k]) for k in full)
    assert mAB["shard_keys"] == mfull["shard_keys"]
    with pytest.raises(S2.MergeError, match="twice"):
        S2.merge_acc([(A, mA), (AB, mAB)], **kw)
    with pytest.raises(S2.MergeError, match="twice"):
        J.merge_j1(paths[1:2], "beta", extra=[(A, mA)], **kw)
    J.merge_j1(paths[2:], "beta", extra=[(A, mA)], **kw)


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
    assert m["totals"]["workers_lost"] == 1 and m["totals"]["retried"] == 1
    e = {x["name"]: x for x in m["shards"]}
    # it died while another shard ran: not charged, rerun alone; nobody else is charged
    assert all(x["retries"] == 0 for x in e.values())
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
    # only the stalled shard's process was killed: the others were never lost or charged
    assert m["totals"]["timeouts"] == 1 and m["totals"]["workers_lost"] == 0
    assert m["totals"]["retried"] == 0
    assert all(x["retries"] == 0 for n, x in e.items() if n != bad["name"])


def test_suspend_gap_is_not_counted(tree, tmp_path):
    # unit: a gap longer than SUSPEND_GAP_S between two ticks counts as zero
    t = iter([0.0, 1.0, 2.0, 3602.0, 3603.0])
    c = J.AwakeClock(lambda: next(t), max_gap_s=30.0)
    assert [c.tick() for _ in range(4)] == [1.0, 1.0, 0.0, 1.0]
    assert c.jumps == 1 and c.suspended_s == 3600.0
    # driver: the clock jumps by 10^4 s while shards run (a suspend); nothing times out
    root, names = tree
    calls = {"n": 0}

    def jumping():
        calls["n"] += 1
        return time.monotonic() + (1e4 if calls["n"] >= 4 else 0.0)
    m, _ = _run(root / "results", tmp_path / "s", workers=2, shard_timeout_s=600.0,
                clock=jumping)
    assert m["totals"]["done"] == 4 and m["totals"]["timeouts"] == 0
    assert m["totals"]["suspend_gaps"] == 1 and m["totals"]["suspended_s"] >= 1e4


def test_slices_split_the_shards_into_one_folder(tree, tmp_path):
    root, names = tree
    n = next(k for k in range(2, 9) if len({J.slice_of(x, k) for x in names}) > 1)
    assert J.parse_slice("1/3") == (1, 3)
    for bad in ("3/3", "x", "1/0", "-1/2"):
        with pytest.raises(ValueError):
            J.parse_slice(bad)
    out = tmp_path / "shared"
    done = []
    for k in range(n):
        m, _ = _run(root / "results", out, workers=2, slice_=(k, n))
        mine = [e["name"] for e in m["shards"]]
        assert all(J.slice_of(x, n) == k for x in mine) and m["slice"] == [k, n]
        assert m["totals"]["done"] == len(mine)
        done += mine
        assert (out / J.manifest_name((k, n))).is_file()
    assert sorted(done) == sorted(names)                        # disjoint and complete
    assert not (out / "manifest.json").exists()
    assert not list(out.glob("*.tmp"))
    ref = tmp_path / "ref"
    _run(root / "results", ref, workers=2)
    for x in names:
        assert (out / J.output_name(x)).read_bytes() == (ref / J.output_name(x)).read_bytes()
    # a second pass of any slice finds its shards done
    m, _ = _run(root / "results", out, workers=1, slice_=(0, n))
    assert m["totals"]["skipped"] == len(m["shards"]) and m["totals"]["done"] == 0


def test_writes_retry_with_unique_temp_names(tmp_path, monkeypatch):
    seen, sleeps = [], []
    real = os.replace

    def flaky(src, dst):
        seen.append(Path(src).name)
        if len(seen) <= 2:
            raise PermissionError("held open by another process")
        return real(src, dst)
    monkeypatch.setattr(J.os, "replace", flaky)
    J.write_json_atomic(tmp_path / "m.json", {"a": 1}, retries=3, backoff_s=1.0,
                        sleep=sleeps.append)
    assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8")) == {"a": 1}
    assert sleeps == [1.0, 2.0] and seen[0] == f"m.json.{J.tmp_tag()}.tmp"
    assert str(os.getpid()) in J.tmp_tag() and not list(tmp_path.glob("*.tmp"))
    seen.clear()
    monkeypatch.setattr(J.os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("gone")))
    with pytest.raises(OSError):
        J.write_json_atomic(tmp_path / "n.json", {}, retries=2, backoff_s=0.0, sleep=sleeps.append)
    assert not list(tmp_path.glob("*.tmp"))


def _bad_out(job):
    if job["name"] == "EpochPhotometry_0_1_000.parquet":
        job = {**job, "out": str(Path(job["out"]).parent / "absent" / Path(job["out"]).name)}
    return J.process_shard(job)


def test_write_failure_fails_only_that_shard(tree, tmp_path):
    root, names = tree
    m, _ = _run(root / "results", tmp_path / "w", workers=2, worker_fn=_bad_out,
                write_retries=2, write_backoff_s=0.0)
    e = {x["name"]: x for x in m["shards"]}
    bad = e["EpochPhotometry_0_1_000.parquet"]
    assert bad["status"] == "failed" and bad["error"] == "FileNotFoundError in write"
    assert m["totals"]["done"] == 3 and m["totals"]["failed"] == 1
    assert not list((tmp_path / "w").rglob("*.tmp"))


def test_manifest_write_failure_does_not_stop_the_run(tree, tmp_path):
    root, names = tree
    out = tmp_path / "mf"
    (out / "manifest.json").mkdir(parents=True)        # cannot be replaced by a file
    m, lines = _run(root / "results", out, workers=1, limit=1, write_retries=1,
                    write_backoff_s=0.0)
    assert m["totals"]["done"] == 1 and m["manifest_saved"] is False
    assert m["manifest_write_failures"] >= 2
    assert any("manifest write failed" in ln for ln in lines)
    assert (out / J.output_name(names[0])).is_file() and not list(out.glob("*.tmp"))


def test_low_memory_defers_then_fails_without_output(tmp_path):
    res = tmp_path / "r"
    _results(res, n=1)
    m, lines = _run(res, tmp_path / "o", min_free_gb=1e6, max_deferrals=1)
    assert m["totals"]["failed"] == 2 and m["totals"]["done"] == 0
    assert all("deferral limit" in e["error"] for e in m["shards"])
    assert not list((tmp_path / "o").glob("*.npz"))
    assert sum("deferred" in ln for ln in lines) == 2
