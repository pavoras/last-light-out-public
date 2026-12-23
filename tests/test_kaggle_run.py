import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle" / "run"))

import build  # noqa: E402
import common as C  # noqa: E402
import pull  # noqa: E402
import series as S  # noqa: E402
from lastlightout import testlock as L  # noqa: E402

ROLES = {r: sorted(p for p, x in L.roles().values() if x == r) for r in ("open", "test", "s1")}


def items(paths):
    return [{"relpath": p, "bytes": 1000 + 7 * i, "md5": "0" * 32} for i, p in enumerate(paths)]


def write_manifest(path, paths):
    path.write_text("relpath,bytes,md5\n" + "".join(f"{i['relpath']},{i['bytes']},{i['md5']}\n" for i in items(paths)))
    return path


def test_only_open_files_are_accepted(tmp_path):
    good = write_manifest(tmp_path / "m.csv", ROLES["open"][:5])
    assert len(S.read_manifest(good, "open")) == 5
    for extra in (ROLES["test"][0], ROLES["s1"][0], ROLES["open"][0]):
        with pytest.raises(ValueError):
            S.read_manifest(write_manifest(tmp_path / "x.csv", [*ROLES["open"][:5], extra]), "open")
    with pytest.raises(ValueError):
        S.read_manifest(good, "test")


def test_shards_are_disjoint_complete_and_equal():
    every = items(ROLES["open"])
    parts = [S.shard(every, k, 2) for k in range(2)]
    names = [i["relpath"] for p in parts for i in p]
    assert sorted(names) == ROLES["open"] and len(set(names)) == len(names)
    size = [sum(i["bytes"] for i in p) for p in parts]
    assert abs(size[0] - size[1]) < 1e-3 * size[0]


def test_reference_holds_values_of_open_files():
    ref = C.read_json(S.REFERENCE)["files"]
    assert len(ref) == 2 and all(L.role(s) == "open" and len(v["values"]) == 8 for s, v in ref.items())
    hashes = [h for v in ref.values() for h in v["values"].values()]
    assert len(set(hashes)) == len(hashes)              # empty series would be equal


def test_values_hash_sees_one_bit_and_not_the_file(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    lo, _, paths, test = L.ranges()
    k = int(np.flatnonzero(~test)[0])
    p = tmp_path / f"{Path(paths[k]).stem}.dev.v.parquet"

    def value(x, **kw):
        pq.write_table(pa.table({"source_id": [int(lo[k])] * 2, "x": np.asarray(x)}), p, **kw)
        return C.values_sha256(p)
    a = value([1.0, 2.0])
    assert a == value([1.0, 2.0], compression="zstd", use_dictionary=False)
    assert a != value([1.0, np.nextafter(2.0, 3)]) and a != value(np.array([1, 2], np.float32))


def test_tar_round_trip_and_checks(tmp_path):
    (tmp_path / "a").write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    info = C.pack(out / "t.tar", {"a": tmp_path / "a"})
    report = {"format": S.FORMAT, "tars": {"t.tar": info}, "complete": True, "missing": []}
    C.write_json(out / C.REPORT, report)
    assert pull.check(out, tmp_path / "back") == 0 and (tmp_path / "back" / "a").read_bytes() == b"x"
    C.write_json(out / C.REPORT, {**report, "complete": False, "missing": ["b"]})
    assert pull.check(out) == 3
    data = bytearray((out / "t.tar").read_bytes())
    data[513] ^= 1
    (out / "t.tar").write_bytes(data)
    with pytest.raises(SystemExit):
        pull.check(out)


def test_bundle_gives_the_commit(tmp_path):
    full = build.bundle("HEAD", tmp_path / "repo.bundle")
    subprocess.run(["git", "clone", "-q", "-n", "-b", "run", str(tmp_path / "repo.bundle"), str(tmp_path / "r")], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path / "r", capture_output=True, text=True).stdout.strip()
    assert head == full == build.git("rev-parse", "HEAD")


def fake_run(tmp_path, bad=(), down=False):
    class Fake:
        cfg = {"batch": 4, "stop_h": 10}
        calls = []

        def hours(self):
            return 1.0

        def fetch(self, files, name):
            self.calls.append(len(files))
            if down or any(S.stem_of(f) in bad for f in files):
                return None, "code 1"
            return tmp_path / name, ""
    return Fake()


def drain(run, todo):
    import queue
    ready, state = queue.Queue(), {"fetch_s": 0.0, "failed": {}, "stopped": None, "error": None}
    S.fetcher(run, todo, ready, state)
    got = []
    while (x := ready.get()) is not None:
        got += [S.stem_of(f) for f in x[1]]
    assert state["error"] is None
    return got, state


def test_failed_batch_is_repeated_file_by_file(tmp_path):
    todo = items(ROLES["open"][:10])
    bad = S.stem_of(todo[1])
    got, state = drain(fake_run(tmp_path, bad={bad}), todo)
    assert sorted(got) == sorted(S.stem_of(i) for i in todo if S.stem_of(i) != bad)
    assert list(state["failed"]) == [bad] and state["stopped"] is None


def test_archive_down_stops_early(tmp_path):
    run = fake_run(tmp_path, down=True)
    run.calls = []
    got, state = drain(run, items(ROLES["open"][:100]))
    assert not got and len(run.calls) == S.MAX_FAILURES and state["stopped"] == "archive not available"


def test_kernel_template_is_filled(tmp_path):
    m = write_manifest(tmp_path / "m.csv", ROLES["open"][:4])
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.json").write_text("{}")
    (tmp_path / "dist").mkdir()
    try:
        build.folders(tmp_path / "dist" / "t", "t", {"manifest.csv": m, "m1": tmp_path / "in"}, "HEAD",
                      {"-0": {"shard": [0, 1]}}, "series", ["o/k"])
    except SystemExit as exc:
        pytest.skip(str(exc))                           # before the first commit of these programs
    k = tmp_path / "dist" / "t" / "kernel-0"
    text = (k / "kernel.py").read_text()
    compile(text, "kernel.py", "exec")
    assert C.sha256(tmp_path / "dist" / "t" / "data" / "run.bin") in text and build.git("rev-parse", "HEAD") in text
    meta = json.loads((k / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["kernel_sources"] == ["o/k"]


def test_chain_commands_are_programs_of_the_repository_and_open_nothing(tmp_path):
    import chain as H
    got = H.fill(["scripts/noise_widths.py", "--table", "{table}/x"], {"table": tmp_path})
    assert got == ["scripts/noise_widths.py", "--table", f"{tmp_path}/x"]
    for bad in (["scripts/run_search.py", "reveal", "--table", "{table}"], ["../x.py"], ["scripts/none.py"], ["-c", "1"]):
        with pytest.raises(ValueError):
            H.fill(bad, {})
    assert H.run_command(["-c", "import time; time.sleep(30)"], 1) == -1
    assert H.run_command(["-c", "raise SystemExit(3)"], 30) == 3


def test_chain_refuses_missing_series(tmp_path):
    import chain as H
    (tmp_path / "in").mkdir()
    write_manifest(tmp_path / "manifest.csv", ROLES["open"][:2])
    cfg = {"run": tmp_path, "role": "open", "only": [], "input": tmp_path / "in", "bin": {"m1": "a", "cut_cells.csv": "b"}}
    with pytest.raises(SystemExit, match="2 files without series"):
        H.take_series(cfg, tmp_path / "chain")


def test_lost_worker_is_named_even_after_a_good_repetition():
    man = {"totals": {"workers_lost": 1}, "units": [{"name": "a"}, {"name": "b.parquet", "status": "done"}]}
    assert S.lost_units(man, "x\n  unit 2: worker process lost; retry 1/2\n") == ["b"]
    assert S.lost_units(man, "") == ["a", "b.parquet"]           # unknown which: all of them
    assert S.lost_units({**man, "totals": {"workers_lost": 0}}, "") == []


def test_crash_of_a_download_process_ends_the_run(tmp_path):
    run = fake_run(tmp_path)

    def fetch(files, name):
        raise S.Crash([S.stem_of(f) for f in files])
    run.fetch = fetch
    import queue
    ready, state = queue.Queue(), {"fetch_s": 0.0, "failed": {}, "stopped": None, "error": None, "crashed": []}
    S.fetcher(run, items(ROLES["open"][:9]), ready, state)
    assert ready.get() is None and len(state["crashed"]) == 4


def test_real_crash_of_a_child_is_seen(tmp_path, monkeypatch):
    run = S.Run({"scratch": tmp_path, "output": tmp_path, "run": tmp_path, "started": __import__("time").time(),
                 "md5_listing_sha256": "", "memory_bytes": 1, "threads": 1, "workers": 1, "min_free_gb": 1})
    bad = tmp_path / "bad.py"
    bad.write_text("import faulthandler; faulthandler._sigsegv()")
    monkeypatch.setattr(S, "__file__", str(bad))
    with pytest.raises(S.Crash, match=S.stem_of(items(ROLES["open"][:1])[0])):
        run.fetch(items(ROLES["open"][:1]), "b1")


def test_several_processes_only_after_one_has_compiled():
    import chain as H
    one = ["scripts/population_table.py", "stars", "--out", "{warm}"]
    many = ["scripts/population_table.py", "stars", "--out", "{table}", "--workers", "4"]
    H.check_commands([one, many])
    for bad in ([many], [many, one], [[one[0], "table", "--out", "{warm}"], many]):
        with pytest.raises(ValueError):
            H.check_commands(bad)


def test_no_compiled_code_in_the_snapshot(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "f.nbi").write_bytes(b"")
    with pytest.raises(ValueError, match="compiled"):
        build.make_bin(tmp_path / "run.bin", "HEAD", {"in": tmp_path / "in"})


def test_table_of_the_input_is_added_and_replaces_nothing(tmp_path):
    import chain as H
    given, table = tmp_path / "given", tmp_path / "table"
    (given / "catalogue").mkdir(parents=True)
    table.mkdir()
    assert H.take_table(tmp_path / "none", table) == 0
    (given / "catalogue/a.parquet").write_bytes(b"a")
    assert H.take_table(given, table) == 1 and (table / "catalogue/a.parquet").read_bytes() == b"a"
    (given / "catalogue/b.parquet").write_bytes(b"b")
    with pytest.raises(SystemExit):
        H.take_table(given, table)
    assert not (table / "catalogue/b.parquet").exists()
