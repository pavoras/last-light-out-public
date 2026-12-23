"""Moving the test files into a folder of their own, on a synthetic results folder."""
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

import s1x_move_tests as M
from lastlightout import testlock as L

NAMES = {r: [Path(p).name for p, x in sorted(L.roles().values()) if x == r][:3] for r in ("test", "open")}


@pytest.fixture
def pool(tmp_path):
    results = tmp_path / "results"
    for k in range(2):
        job = results / f"s1y-{k}"
        job.mkdir(parents=True)
        files = {}
        for name in (NAMES["test"][k], NAMES["open"][k]):
            data = name.encode() * 10
            (job / name).write_bytes(data)
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        (job / "result.json").write_text(json.dumps({"files": files}))
    db = sqlite3.connect(tmp_path / "queue.sqlite")
    db.execute("CREATE TABLE jobs (id TEXT, state TEXT)")
    db.executemany("INSERT INTO jobs VALUES (?,?)", [("a", "done"), ("b", "done"), ("c", "failed")])
    db.commit()
    yield results, tmp_path / "closed", tmp_path / "queue.sqlite", db
    db.close()


def tree(p):
    return {f.relative_to(p).as_posix(): f.read_bytes() for f in Path(p).rglob("*") if f.is_file()}


def test_dry_run_then_move_then_again(pool):
    results, target, queue, _ = pool
    before = tree(results)
    assert M.run(results, target, queue)["to move"] == 2
    assert tree(results) == before and not target.exists()
    M.run(results, target, queue, move=True)
    after, closed = tree(results), tree(target)
    moved = {f"s1y-{k}/{NAMES['test'][k]}" for k in range(2)}
    assert set(before) - set(after) == moved == {n for n in closed if n.endswith(".parquet")}
    assert all(closed[n] == before[n] for n in moved) and all(after[n] == before[n] for n in after)
    assert M.run(results, target, queue, move=True)["moved before"] == 2
    assert tree(target) == closed
    import s2_j1 as J
    found, rep = J.discover(results, no_files_check=True)       # the open files stay readable
    assert len(found) == 2 and rep["test_files_skipped"] == 2


def test_an_interrupted_move_is_continued(pool, monkeypatch):
    results, target, queue, _ = pool
    before, real, calls = tree(results), M.os.rename, []

    def stop(a, b):
        if calls:
            raise OSError("stopped")
        calls.append(real(a, b))
    monkeypatch.setattr(M.os, "rename", stop)
    with pytest.raises(OSError):
        M.run(results, target, queue, move=True)
    monkeypatch.setattr(M.os, "rename", real)
    count = M.run(results, target, queue, move=True)
    assert count["to move"] == count["moved before"] == 1
    assert {n: d for n, d in {**tree(target), **tree(results)}.items() if n.endswith("parquet")} == {
        n: d for n, d in before.items() if n.endswith("parquet")}


@pytest.mark.parametrize("state", ["open", "running", "anything"])
def test_refuses_while_jobs_are_open(pool, state):
    results, target, queue, db = pool
    db.execute("INSERT INTO jobs VALUES ('d', ?)", (state,))
    db.commit()
    with pytest.raises(M.MoveError, match="not finished: 1"):
        M.run(results, target, queue, move=True)
    assert not target.exists()


@pytest.mark.parametrize("change,match", [
    (lambda r, n: (r / "s1y-1" / n).write_bytes(b"x"), "differ"), (lambda r, n: (r / "s1y-1" / n).unlink(), "missing"),
    (lambda r, n: (r / "s1y-1" / "result.json").unlink(), "without a result.json"),
    (lambda r, n: (r / "s1y-0" / n).write_bytes(b"x"), "not in result.json")])
def test_nothing_moves_if_a_file_does_not_fit(pool, change, match):
    results, target, queue, _ = pool
    change(results, NAMES["test"][1])
    with pytest.raises(M.MoveError, match=match):
        M.run(results, target, queue, move=True)
    assert not target.exists()


def test_refuses_without_queue_or_with_a_target_inside(pool):
    results, target, queue, _ = pool
    with pytest.raises(M.MoveError, match="queue"):
        M.run(results, target, target / "none.sqlite", move=True)
    with pytest.raises(M.MoveError, match="outside"):
        M.run(results, results / "closed", queue, move=True)
