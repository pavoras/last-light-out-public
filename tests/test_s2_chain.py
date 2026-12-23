"""Tests of the S2/S3 chain after J1 (scripts/s2_m1.py ... s2_j4.py, s2_chain.py) on
synthetic shards: determinism (1 worker vs 3), resume, crash and restart, hold-out rows,
and refusal when an input of the hash chain changed."""
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))      # spawned workers inherit sys.path

from samplenames import shard  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_chain as C  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2_j2 as J2  # noqa: E402
import s2_j3 as J3  # noqa: E402
import s2_m1 as M1  # noqa: E402
import s2_m2 as M2  # noqa: E402
import s2_m3 as M3  # noqa: E402
from lastlightout import synth, vproduct as VP  # noqa: E402
from lastlightout.holdout import cell_is_held_out, is_held_out  # noqa: E402

PLANTED = shard(0, 1)


def _held_cell(start=20_000):
    c = start
    while not cell_is_held_out(c):
        c += 1
    return c


def _write_shard(path, seed, plant_held=False):
    import pyarrow.parquet as pq
    d = synth.make_rows(n_sources=240, seed=seed, n_cells=6, rows_per_source=40.0)
    if plant_held:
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


def _results(root):
    names = []
    for j, job in enumerate(("job_a", "job_b")):
        d = root / job
        d.mkdir(parents=True)
        files = {}
        for k in range(3 if j == 0 else 1):
            name = shard(j, k)
            _write_shard(d / name, seed=300 + 10 * j + k, plant_held=(name == PLANTED))
            files[name] = {"size": (d / name).stat().st_size, "sha256": _sha(d / name)}
            names.append(name)
        (d / "result.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    (root / "files.txt").write_text("".join(f"x/{n}\n" for n in sorted(names)), encoding="ascii")
    return names


def _local_state(entry=J.CODE_ENTRY):
    """Hash the actual code without consulting a repository in synthetic runs."""
    files = J.code_files(ROOT, entry)
    return {"commit": None, "dirty": True, "code_files": list(files),
            "code_sha256": J.code_sha256(ROOT, files)}


def _chain(results, root, workers=1, threads=1, **kw):
    lines = []
    kw = {"cut_cells": None, "no_cut_cells": True, "files_list": Path(results) / "files.txt",
          "allow_dirty": True, "min_free_gb": 0.0, "retry_s": 0.0,
          "continue_on_failed_checks": True, **kw}
    def log(s):
        lines.append(s)
        print(s, flush=True)
    with patch.object(J, "git_state", _local_state), patch.object(B, "git_state", _local_state):
        code, man = C.run_chain(root, results, workers=workers, threads=threads, log=log, **kw)
    return code, man, lines


def _no_ids(lines):
    for ln in lines:
        assert not re.search(r"\d{13,}", ln), ln


def _hashes(root):
    return {p.relative_to(root).as_posix(): _sha(p) for p in sorted(Path(root).rglob("*"))
            if p.is_file() and not p.name.startswith(("manifest", "chain_manifest"))}


def _steps(man):
    return {e["step"]: e for e in man["steps"]}


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    base = tmp_path_factory.mktemp("chain")
    results = base / "results"
    names = _results(results)
    code, man, lines = _chain(results, base / "n1")
    assert code == 0, [e for e in man["steps"] if e["status"] != "ok"]
    return base, results, names, man, lines


def _copy(tree, tmp_path, name="c"):
    base = tree[0]
    dst = tmp_path / name
    shutil.copytree(base / "n1", dst)
    return dst


# ------------------------------------------------------------------ chain
@pytest.mark.parametrize("skipped", [0, 1])
def test_failed_m1_checks_stop_chain_unless_diagnostic(tmp_path, monkeypatch, skipped):
    manifest = {"totals": {"failed": 0, "done": 1 - skipped, "skipped": skipped},
                "manifest_saved": True, "counts": {"checks_failed": 1},
                "units": [{"status": "skipped_complete" if skipped else "done"}]}
    monkeypatch.setattr(M1, "run", lambda *a, **kw: manifest)
    monkeypatch.setattr(J2, "run", lambda *a, **kw: dict(manifest, counts={}))
    code, man = C.run_chain(tmp_path, steps=("M1", "J2"))
    assert code == 1 and list(_steps(man)) == ["M1"]
    assert man["steps"][0]["status"] == "failed"
    assert json.loads((tmp_path / "chain_manifest.json").read_text())["exit_code"] == 1
    monkeypatch.setattr(sys, "argv", ["s2_chain.py", "--root", str(tmp_path), "--no-files-check",
                                      "--from", "M1", "--to", "J2", "--continue-on-failed-checks"])
    assert C.main() == 0
    assert list(_steps(json.loads((tmp_path / "chain_manifest.json").read_text()))) == ["M1", "J2"]


def test_downstream_restart_respects_m1_checks(tmp_path, monkeypatch):
    stamp = {"counts": {"checks_failed": 1}}
    monkeypatch.setattr(B, "m1_lineage", lambda folder, lock=None: (stamp, None))
    with patch.object(J2, "run", return_value={"totals": {"failed": 0, "done": 1, "skipped": 0},
                                             "manifest_saved": True}) as j2:
        code, _ = C.run_chain(tmp_path, steps=("J2",))
        assert code != 0 and not j2.called
        code, _ = C.run_chain(tmp_path, steps=("J2",), continue_on_failed_checks=True)
        assert code == 0 and j2.call_count == 1
        stamp["counts"]["checks_failed"] = 0
        code, _ = C.run_chain(tmp_path, steps=("J2",))
        assert code == 0 and j2.call_count == 2


def test_m3_pools_by_verified_representative_before_chunking(tmp_path):
    # Gids 1 and 3 share a model. Each file has 5000 visits in that group,
    # split differently across gids but identically in aggregate.
    model_path = tmp_path / M2.MODEL_NAME
    VP.save_npz_det(model_path, {"model.rep": np.array([-1, 1, 2, 1]),
                                "model.n_groups": np.array([2]),
                                "model.max_fallback_bins": np.array([2])}, {})
    cc = B.load_chain_config()
    cc["m3"].update(max_stack_bytes=1, n_boot=20, min_visits=10_000)
    config = tmp_path / "chain.json"
    config.write_text(json.dumps(cc))
    job = {"want": {"config_sha256": B.config_sha(J.DEFAULT_CONFIG), "m2_sha256": "m2",
                    "chain_config_sha256": B.chain_config_sha(config), "j3_set_sha256": "j3"},
           "model_path": str(model_path), "model_sha256": _sha(model_path),
           "config": J.DEFAULT_CONFIG, "chain_config": config, "out_dir": tmp_path,
           "allow_dirty": False, "allow_no_cuts": False, "j3_dir": tmp_path,
           "stems": [shard(k).removesuffix(".parquet") for k in (0, 1)], "j3_files": {}}
    for stem, left in zip(job["stems"], [1000, 2500]):
        h = np.zeros((3, 3, 3, 801), np.int64)
        ht = np.zeros((3, 3, 32, 22), np.int64)
        h[0, 0, 0, 380] = left
        h[2, 0, 0, 380] = 2500 - left
        h[2, 0, 1, 420] = 2500
        h[1, 0, 0, 400] = 9998 if stem == job["stems"][0] else 0
        ht[:, 0, 0, 10] = h[:, 0].sum(axis=(1, 2))
        name = J3.hz_name(stem, "dev")
        VP.save_npz_det(tmp_path / name, {"gid": np.arange(1, 4), "H_z": h, "H_zt": ht},
                        {"format": J3.ACC_FORMAT, "model": "m2", "part": "dev", "shard": stem})
        job["j3_files"][stem] = {name: _sha(tmp_path / name)}
    counts = M3.compute(job)["counts"]
    report = json.loads(Path(job["_tmp_files"][M3.REPORT_NAME]).read_text())
    main = [r for r in report["rows"] if "time_bin" not in r]
    assert [(r["gid"], r["n"], r["pass"]) for r in main] == [(1, 10000, True), (2, 9998, None)]
    assert main[0]["width"] == pytest.approx(1.009)
    assert main[0]["width_nclass"] == pytest.approx([0.017, 0.017, None])
    assert main[0]["width_se"] == pytest.approx(0)
    assert [(r["gid"], r["n"]) for r in report["rows"] if "time_bin" in r] == [
        (1, 10000), (2, 9998), (None, 19998)]
    assert counts["group_bands"] == 2 and counts["group_bands_unjudged"] == 1
    assert counts["group_bands_pass"] == counts["exit_pass"] == 1
    assert counts["group_bands_fail"] == 0
    cc["m3"]["min_visits"] = 10001
    config.write_text(json.dumps(cc))
    job["want"]["chain_config_sha256"] = B.chain_config_sha(config)
    counts = M3.compute(job)["counts"]
    assert counts["group_bands_unjudged"] == 2 and counts["exit_pass"] == 0
    # Seed 1 draws (a,b), (b,b). The second group now qualifies but has only one
    # usable draw. A pass in the first group cannot certify the whole run.
    cc["m3"].update(min_visits=9998, n_boot=2, seed=1)
    config.write_text(json.dumps(cc))
    job["want"]["chain_config_sha256"] = B.chain_config_sha(config)
    counts = M3.compute(job)["counts"]
    assert counts["group_bands_unjudged"] == 1 and counts["exit_pass"] == 0
    model_path.write_bytes(b"edited")
    with pytest.raises(B.ChainError):
        M3.compute(job)


def test_chain_runs_all_steps_and_n1_equals_n3(tree):
    base, results, names, man, lines = tree
    st = _steps(man)
    assert list(st) == list(C.STEPS)
    assert all(e["status"] == "ok" for e in st.values())
    for s in ("J1", "J2", "J3", "J4"):
        assert st[s]["done"] == len(names)
    for s in ("M1", "M2", "M3"):
        assert st[s]["done"] == 1
    assert st["J2"]["counts"]["held_out_rows_dropped"] == 1      # the planted row
    assert st["J2"]["counts"]["dev_sources"] > 0 and st["J2"]["counts"]["val_sources"] > 0
    assert st["J4"]["counts"]["dev_sources_scored"] > 0
    m1 = B.read_stamp(base / "n1" / "m1" / "m1.m1.json")
    assert set(m1["frozen"]) == {"mask", "visit_tmax_d", "weighting", "softening_flux"}
    assert m1["needs_decision"]
    assert B.config_sha(base / "n1" / "m1" / M1.FROZEN_NAME) == m1["frozen_config_sha256"]
    rep = json.loads((base / "n1" / "m3" / "exit_report.json").read_text(encoding="utf-8"))
    assert rep["summary"]["group_bands"] > 0
    _no_ids(lines)
    code, man3, lines3 = _chain(results, base / "n3", workers=3, threads=None)
    assert code == 0
    _no_ids(lines3)
    h1, h3 = _hashes(base / "n1"), _hashes(base / "n3")
    assert h1 == h3
    assert [e["output_sha256"] for e in man["steps"]] == [e["output_sha256"] for e in man3["steps"]]


def test_rerun_skips_everything_and_redoes_only_a_lost_output(tree, tmp_path):
    base, results, names, man, _ = tree
    root = _copy(tree, tmp_path)
    before = _hashes(root)
    code, man2, _ = _chain(results, root)
    assert code == 0
    assert all(e["done"] == 0 for e in man2["steps"])
    assert [e["output_sha256"] for e in man2["steps"]] == [e["output_sha256"] for e in man["steps"]]
    stem = Path(names[0]).stem
    (root / "j3" / J3.hz_name(stem, "dev")).unlink()
    code, man3, _ = _chain(results, root)
    st = _steps(man3)
    assert code == 0 and st["J3"]["done"] == 1 and st["J3"]["skipped"] == len(names) - 1
    assert st["M3"]["done"] == 0 and st["J4"]["done"] == 0       # same J3 bytes: nothing else
    assert _hashes(root) == before


def _kill_j3(job):
    if job.get("step") == "J3":
        os._exit(3)
    return B.process_unit(job)


def test_crash_stops_the_chain_and_a_restart_resumes_at_that_step(tree, tmp_path):
    base, results, names, man, _ = tree
    root = _copy(tree, tmp_path)
    before = _hashes(root)
    stem = Path(names[1]).stem
    (root / "j3" / B.stamp_name(stem, "J3")).unlink()
    code, man2, lines = _chain(results, root, worker_fns={"J3": _kill_j3}, max_retries=0)
    st = _steps(man2)
    assert code == 1 and st["J3"]["status"] == "failed" and "M3" not in st
    _no_ids(lines)
    code, man3, _ = _chain(results, root)
    st = _steps(man3)
    assert code == 0 and st["J3"]["done"] == 1 and st["M3"]["done"] == 0
    assert _hashes(root) == before


# ------------------------------------------------------------------ hold-out
def test_planted_held_out_row_is_dropped_by_j2(tree, tmp_path):
    base = tree[0]
    m1 = B.read_stamp(base / "n1" / "m1" / "m1.m1.json")
    cfg = base / "n1" / "m1" / M1.FROZEN_NAME
    out = {}
    for plant in (False, True):
        d = tmp_path / str(plant)
        d.mkdir()
        shard_ = d / shard(0)
        _write_shard(shard_, seed=4242, plant_held=plant)
        job = {"want": {"input_sha256": _sha(shard_), "config_sha256": m1["frozen_config_sha256"],
                        "code_sha256": "x", "cut_cells_sha256": "y", "m1_sha256": "z"},
               "path": str(shard_), "config": str(cfg), "cut_cells": [], "unit": shard_.stem,
               "out_dir": str(d), "record": {}}
        res = J2.compute(job)
        out[plant] = ({n: _sha(t) for n, t in job["_tmp_files"].items() if n.endswith(".parquet")},
                      res["counts"])
    assert out[False][0] == out[True][0]          # V, header and D bytes identical
    assert out[False][1]["held_out_rows_dropped"] == 0
    assert out[True][1]["held_out_rows_dropped"] == 1


def test_v_file_with_a_held_out_source_is_refused(tree, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    base, _, names, _, _ = tree
    stem = Path(names[0]).stem
    src = base / "n1" / "j2"
    for n in (f"{stem}.dev.src.parquet", f"{stem}.dev.v.parquet"):
        shutil.copyfile(src / n, tmp_path / n)
    t = pq.read_table(tmp_path / f"{stem}.dev.src.parquet")
    sid = t.column("source_id").to_numpy().copy()
    sid[0] = np.int64(_held_cell()) << np.int64(43) | np.int64(7)
    t = t.set_column(t.schema.get_field_index("source_id"), "source_id", pa.array(sid))
    pq.write_table(t, tmp_path / f"{stem}.dev.src.parquet")
    files = {n: _sha(tmp_path / n) for n in (f"{stem}.dev.src.parquet", f"{stem}.dev.v.parquet")}
    with pytest.raises(RuntimeError) as e:
        B.read_v_verified(tmp_path, stem, "dev", files)
    assert type(e.value).__name__ == "HoldoutViolation"


# ------------------------------------------------------------------ hash chain
def test_changed_j1_output_makes_m1_refuse(tree, tmp_path):
    base, results, names, _, _ = tree
    root = _copy(tree, tmp_path)
    p = root / "j1" / J.output_name(names[0])
    arrays, meta = VP.load_npz(p)
    arrays["totals.dev_rows"] = arrays["totals.dev_rows"] + 1
    VP.save_npz_det(p, arrays, meta)              # complete, same want, other bytes
    code, man, lines = _chain(results, root, steps=("M1",))
    assert code == 2 and "not recorded in a J1 manifest" in man["steps"][0]["error"]
    _no_ids(lines)


def test_edited_m1_stamp_makes_j2_refuse(tree, tmp_path):
    base, results, _, _, _ = tree
    root = _copy(tree, tmp_path)
    p = root / "m1" / "m1.m1.json"
    st = json.loads(p.read_text(encoding="utf-8"))
    st["frozen"]["softening_flux"][0] *= 2
    p.write_text(json.dumps(st), encoding="utf-8")
    code, man, _ = _chain(results, root, steps=("J2",))
    assert code == 2 and "content hash" in man["steps"][0]["error"]


def test_changed_frozen_config_makes_j2_refuse(tree, tmp_path):
    base, results, _, _, _ = tree
    root = _copy(tree, tmp_path)
    p = root / "m1" / M1.FROZEN_NAME
    p.write_text(p.read_text(encoding="utf-8").replace('"weight_cap": 4.0', '"weight_cap": 3.0'),
                 encoding="utf-8")
    code, man, _ = _chain(results, root, steps=("J2",))
    assert code == 2


def test_changed_v_file_fails_the_readers(tree, tmp_path):
    base, results, names, _, _ = tree
    root = _copy(tree, tmp_path)
    stem = Path(names[2]).stem
    p = root / "j2" / f"{stem}.dev.v.parquet"
    p.write_bytes(p.read_bytes() + b"\0")
    (root / "j3" / B.stamp_name(stem, "J3")).unlink()
    code, man, lines = _chain(results, root, steps=("J3",))
    assert code == 1 and _steps(man)["J3"]["failed"] == 1
    (root / "m2" / B.stamp_name("m2", "M2")).unlink()
    code, man, _ = _chain(results, root, steps=("M2",))
    assert code == 1 and _steps(man)["M2"]["failed"] == 1
    _no_ids(lines)


def test_restamped_j2_output_makes_j3_and_j4_refuse(tree, tmp_path):
    base, results, names, _, _ = tree
    root = _copy(tree, tmp_path)
    p = root / "j2" / B.stamp_name(Path(names[0]).stem, "J2")
    st = json.loads(p.read_text(encoding="utf-8"))
    st["counts"]["open_rows"] += 1
    st["content_sha256"] = B.content_sha256(st)   # a valid stamp, but not the one M2 used
    p.write_text(json.dumps(st), encoding="utf-8")
    for step in ("J3", "J4"):
        code, man, _ = _chain(results, root, steps=(step,))
        assert code == 2 and "changed since M2" in man["steps"][0]["error"]


def test_changed_noise_model_makes_j3_refuse(tree, tmp_path):
    base, results, _, _, _ = tree
    root = _copy(tree, tmp_path)
    p = root / "m2" / M2.MODEL_NAME
    p.write_bytes(p.read_bytes() + b"\0")
    code, man, _ = _chain(results, root, steps=("J3",))
    assert code == 2 and "differs from its stamp" in man["steps"][0]["error"]


# ------------------------------------------------------------------ M1 rules
def _merged(weighting, width_mean=1.0):
    cfg = VP.load_config(J.DEFAULT_CONFIG)
    nz = cfg["hist"]["z"]["nbin"]
    centre = -20.0 + np.arange(nz) / 20.0
    core = np.round(1e6 * np.exp(-0.5 * centre ** 2)).astype(np.int64)
    wide = np.round(1e6 * np.exp(-0.5 * (centre / width_mean) ** 2)).astype(np.int64)
    tail = ((np.abs(centre) > 6) & (np.abs(centre) < 8)).astype(np.int64)
    Hw = np.zeros((2, 3, nz), np.int64)
    Hw[:, 0] = core + 500 * tail                   # ivar_capped: many |z| > 5 visits
    Hw[:, 1] = wide + weighting * tail             # mean
    Hw[:, 2] = core + 500 * tail                   # median
    Hb = np.zeros((2, nz), np.int64)
    Hb[:, 400] = 5000                              # bias 0
    Hgap = np.zeros((5, 400), np.int64)
    Hgap[:, int((np.log10(0.07) + 2) * 100)] = 1000
    Hgap[:, int((np.log10(30.0) + 2) * 100)] = 100
    Hdur = np.zeros((5, 400), np.int64)
    Hdur[:, int((np.log10(0.3) + 2) * 100)] = 10000
    Hfe = np.zeros((3, 5000), np.int64)
    Hfe[:, int((np.log10(15.0) + 1) * 1000)] = 100
    fm = {"part": "dev", "provisional": True, "space": "flags"}
    return cfg, {"flags": ({"gid": np.array([0]), "flag_counts": np.zeros((1, 4, 32, 2, 4))}, fm),
                 "beta": ({"gid": np.arange(5), "H_gap": Hgap, "H_dur": Hdur,
                           "H_ntr": np.zeros((5, 64))}, {}),
                 "band": ({"gid": np.arange(3), "H_flux_err": Hfe}, {}),
                 "gbin": ({"gid": np.arange(2), "H_weighting": Hw, "H_bias": Hb}, {})}


def test_m1_rules():
    raw = json.loads(Path(J.DEFAULT_CONFIG).read_text(encoding="utf-8"))
    cc = B.load_chain_config()
    cfg, merged = _merged(weighting=10)
    # Run 2 forced the default. Exercise that override and the spec's 20% rule separately.
    cc["m1"]["weighting"]["rate_gain_min"] = 1.0
    assert M1.freeze(merged, raw, cfg, cc)["frozen"]["weighting"] == "ivar_capped"
    cc["m1"]["weighting"]["rate_gain_min"] = 0.2
    r = M1.freeze(merged, raw, cfg, cc)
    assert r["frozen"]["weighting"] == "mean"      # far fewer |z| > 5 visits, same core
    assert r["checks"]["tmax"]["pass"] and r["checks"]["gap"]["pass"]
    assert r["checks"]["bias"]["pass"]
    assert abs(r["frozen"]["softening_flux"][0] / 15.0 - 1) < 0.01
    assert r["frozen"]["visit_tmax_d"] == raw["visit_tmax_d"]
    assert r["frozen"]["mask"] == raw["mask"] and not r["checks"]["mask"]["frozen"]
    cfg, merged = _merged(weighting=10, width_mean=1.2)
    assert M1.freeze(merged, raw, cfg, cc)["frozen"]["weighting"] == "ivar_capped"  # core 20 % wider
    cfg, merged = _merged(weighting=450)
    assert M1.freeze(merged, raw, cfg, cc)["frozen"]["weighting"] == "ivar_capped"  # gain < 20 %
    cfg, merged = _merged(weighting=10)
    merged["beta"][0]["H_dur"][0, int((np.log10(3.0) + 2) * 100)] = 100   # 1 % near the cap
    merged["beta"][0]["H_gap"][1, int((np.log10(2.0) + 2) * 100)] = 1     # a gap at 2 d
    r = M1.freeze(merged, raw, cfg, cc)
    assert not r["checks"]["tmax"]["pass"] and not r["checks"]["gap"]["pass"]
    assert r["checks_failed"] == 2
