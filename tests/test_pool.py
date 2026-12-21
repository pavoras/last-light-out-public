import concurrent.futures
import copy
import threading
import os
import shutil

import pytest

from lastlightout.pool.coordinator import Coordinator
from lastlightout.pool.protocol import PoolError, digest, inventory, write_json


COMMIT = "a" * 40
LOCK = "b" * 64
CAP = {"ram_gb": 4, "disk_gb": 20, "threads": 4, "gpu": False,
       "platform": "windows-x86", "env_lock": LOCK}


def job(job_id="job1", **changes):
    spec = {"job_id": job_id, "entry": "selftest", "args": {"seed": 2},
            "commit": COMMIT, "requires": dict(CAP, ram_gb=1), "attempts_max": 3,
            "timeout_s": 200, "expected_write_bytes": 100000}
    spec.update(changes)
    return spec


class Clock:
    now = 1000

    def __call__(self):
        return self.now


def open_coord(path, clock):
    return Coordinator(path / "state.sqlite", path / "share", [COMMIT],
                       {"one": "token1", "two": "token2", "kaggle": "token3"}, "admin",
                       clock=clock, wall_clock=clock, worker_platforms={"kaggle": "kaggle-linux"})


def advance(coord, clock, seconds):
    """Model a continuously running coordinator, rather than a sleep gap."""
    while seconds:
        step = min(100, seconds)
        clock.now += step
        seconds -= step
        coord.tick()


@pytest.fixture
def pool(tmp_path):
    clock = Clock()
    coord = open_coord(tmp_path, clock)
    coord.register("one", CAP)
    coord.register("two", CAP)
    try:
        yield coord, clock
    finally:
        coord.close()


def staged(coord, worker, claim):
    attempt = claim["attempt_id"]
    directory = coord.storage / "staging" / worker / attempt
    directory.mkdir(parents=True)
    write_json(directory / "summary.json", {"synthetic": 42})
    manifest = {"attempt_id": attempt, "job_digest": digest(claim["job"]),
                "files": inventory(directory), "versions": {"python": "test"},
                "cpu_flags": ["test"],
                "writes": {"bytes": 100, "amplification": 1.0, "host_daily_bytes": 123}}
    return directory, manifest


def test_two_workers_race_one_claim(pool):
    coord, _ = pool
    coord.enqueue(job())
    barrier = threading.Barrier(2)

    def race(worker):
        barrier.wait()
        return coord.claim(worker)

    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        claims = list(executor.map(race, ["one", "two"]))
    assert sum(c["job"] is not None for c in claims) == 1
    assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 1


def test_late_submit_after_lease_expiry(pool):
    coord, clock = pool
    coord.enqueue(job())
    first = coord.claim("one")
    _, late = staged(coord, "one", first)
    advance(coord, clock, 601)
    second = coord.claim("two")
    assert second["attempt_id"] != first["attempt_id"]
    with pytest.raises(PoolError, match="no longer current"):
        coord.submit("one", late)
    _, good = staged(coord, "two", second)
    assert coord.submit("two", good)["ok"]
    assert coord.status()["counts"]["done"] == 1
    assert coord.submit("two", good)["already_done"]
    assert coord.db.execute("SELECT state FROM attempts WHERE id=?",
                            (first["attempt_id"],)).fetchone()[0] == "lost"


def test_poison_stops_at_attempts_max(pool):
    coord, clock = pool
    coord.enqueue(job(attempts_max=2))
    for _ in range(2):
        assert coord.claim("one")["job"]
        advance(coord, clock, 601)
    assert coord.claim("two")["job"] is None
    assert coord.status()["counts"]["failed"] == 1
    assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 2


def test_explicit_failure_consumes_attempt(pool):
    coord, _ = pool
    coord.enqueue(job(attempts_max=1))
    claim = coord.claim("one")
    coord.fail("one", claim["attempt_id"], "timeout")
    assert coord.claim("two")["job"] is None
    assert coord.status()["counts"]["failed"] == 1


@pytest.mark.parametrize("damage", ["missing", "extra", "partial", "sha256", "digest",
                                   "attempt", "manifest_missing", "manifest_extra"])
def test_bad_result_rejected(pool, damage):
    coord, _ = pool
    coord.enqueue(job())
    claim = coord.claim("one")
    directory, manifest = staged(coord, "one", claim)
    if damage == "missing":
        (directory / "summary.json").unlink()
    elif damage == "extra":
        (directory / "other.json").write_text("extra")
    elif damage == "partial":
        (directory / "summary.json").write_bytes(b"{")
    elif damage == "sha256":
        manifest["files"]["summary.json"]["sha256"] = "0" * 64
    elif damage == "digest":
        manifest["job_digest"] = "0" * 64
    elif damage == "attempt":
        manifest["attempt_id"] = "0" * 32
    elif damage == "manifest_missing":
        manifest["files"] = {}
    else:
        manifest["files"]["extra.json"] = copy.deepcopy(manifest["files"]["summary.json"])
    with pytest.raises(PoolError):
        coord.submit("one", manifest)
    assert not (coord.results / "job1").exists()
    assert coord.status()["counts"]["running"] == 1


def test_restart_detects_corrupt_done_result(tmp_path):
    clock = Clock()
    coord = open_coord(tmp_path, clock)
    try:
        coord.register("one", CAP)
        coord.enqueue(job())
        _, manifest = staged(coord, "one", coord.claim("one"))
        coord.submit("one", manifest)
        assert coord.status()["counts"]["done"] == 1
        (coord.results / "job1" / "summary.json").write_text("corrupt", encoding="utf-8")
    finally:
        coord.close()
    coord = open_coord(tmp_path, clock)
    try:
        assert coord.status()["counts"]["failed"] == 1
        assert "reconciliation" in coord.status()["failures"][0]["error"]
    finally:
        coord.close()


def test_restart_finishes_rename_before_db_commit(tmp_path, monkeypatch):
    clock = Clock()
    coord = open_coord(tmp_path, clock)
    try:
        coord.register("one", CAP)
        coord.enqueue(job())
        _, manifest = staged(coord, "one", coord.claim("one"))

        def interrupted(*args, **kwargs):
            raise RuntimeError("interrupted after rename")

        monkeypatch.setattr(coord, "_finish", interrupted)
        with pytest.raises(RuntimeError):
            coord.submit("one", manifest)
        assert (coord.results / "job1" / "result.json").exists()
    finally:
        coord.close()
    clock.now += 700
    coord = open_coord(tmp_path, clock)
    try:
        assert coord.status()["counts"]["done"] == 1
    finally:
        coord.close()


@pytest.mark.parametrize("change", [{"args": {"seed": "../heldout"}},
                                     {"args": {"path": "C:/heldout"}},
                                     {"args": {"seed": True}},
                                     {"entry": "other"}, {"commit": "f" * 40}])
def test_reject_unsafe_job(pool, change):
    coord, _ = pool
    with pytest.raises(PoolError):
        coord.enqueue(job(**change))


def test_kaggle_isolation_and_token_auth(pool):
    coord, _ = pool
    kaggle = dict(CAP, platform="kaggle-linux")
    coord.enqueue(job(requires=kaggle))
    assert not coord.authenticate("one", "token2")
    assert coord.authenticate("one", "token1")
    assert not coord.authenticate("one", "token1", admin=True)
    with pytest.raises(PoolError):
        coord.register("one", kaggle)
    assert coord.claim("one")["job"] is None
    coord.register("kaggle", kaggle)
    assert coord.claim("kaggle")["job"]["job_id"] == "job1"


def test_oldest_matching_job_and_free_resources(pool):
    coord, _ = pool
    coord.enqueue(job("too-large", requires=dict(CAP, ram_gb=4)))
    coord.enqueue(job("first-fit", requires=dict(CAP, ram_gb=1)))
    coord.enqueue(job("second-fit", requires=dict(CAP, ram_gb=1)))
    claim = coord.claim("one", dict(CAP, ram_gb=2))
    assert claim["job"]["job_id"] == "first-fit"


def test_heartbeat_memory_batch_and_renewal(pool):
    coord, clock = pool
    coord.enqueue(job())
    claim = coord.claim("one")
    attempt = claim["attempt_id"]
    changes = coord.db.total_changes
    progress = {"step": 1, "steps": 3, "name": "generate", "percent": 20,
                "rate": 2, "eta_step": 3, "eta_job": 22}
    for _ in range(5):
        clock.now += 10
        coord.heartbeat("one", attempt, progress)
        coord.tick()
    assert coord.db.total_changes == changes
    assert coord.status()["workers"][0]["worker"] == "one"
    assert coord.status()["workers"][0]["progress"] == progress
    clock.now += 10
    coord.tick()
    assert coord.db.total_changes > changes
    changes = coord.db.total_changes
    clock.now += 1
    coord.heartbeat("one", attempt, progress)
    coord.tick()
    assert coord.db.total_changes == changes
    advance(coord, clock, 540)  # initial lease expired; renewed lease remains current
    assert coord.claim("two")["job"] is None


def test_release_refunds_claim_and_other_worker_can_finish(pool):
    coord, _ = pool
    coord.enqueue(job(attempts_max=1))
    for _ in range(4):
        claim = coord.claim("one")
        coord.release("one", claim["attempt_id"], "dirty clone")
        assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 0
    claim = coord.claim("two")
    _, manifest = staged(coord, "two", claim)
    assert coord.submit("two", manifest)["ok"]


def test_restart_grace_is_durable_and_sleep_cannot_extend_it_again(tmp_path):
    clock = Clock()
    coord = open_coord(tmp_path, clock)
    coord.register("one", CAP)
    coord.enqueue(job())
    claim = coord.claim("one")
    attempt = claim["attempt_id"]
    coord.close()
    clock.now += 1800
    coord = open_coord(tmp_path, clock)
    try:
        assert coord.status()["counts"]["running"] == 1
        assert coord.heartbeat("one", attempt)["ok"]
        clock.now += 300
        # A second restart keeps the remaining deadline instead of granting
        # a new full lease.
        coord.close()
        coord = open_coord(tmp_path, clock)
        clock.now += 301
        coord.tick()
        assert coord.status()["counts"]["open"] == 1
    finally:
        coord.close()


def test_repeated_gaps_cannot_keep_dead_worker_alive(pool):
    coord, clock = pool
    coord.enqueue(job())
    attempt = coord.claim("one")["attempt_id"]
    clock.now += 301
    coord.tick()
    assert coord.status()["counts"]["running"] == 1
    for _ in range(10):
        clock.now += 301
        coord.tick()
    assert coord.status()["counts"]["open"] == 1
    assert tuple(coord.db.execute("SELECT state,grace_used FROM attempts WHERE id=?", (attempt,)).fetchone()) == ("lost", 1)


def test_repeated_restarts_with_stalled_wall_clock_expire_attempt(tmp_path):
    clock, wall = Clock(), Clock()

    def reopen():
        return Coordinator(tmp_path / "state.sqlite", tmp_path / "share", [COMMIT],
                           {"one": "token1"}, "admin", clock=clock, wall_clock=wall)

    coord = reopen()
    coord.register("one", CAP)
    coord.enqueue(job())
    attempt = coord.claim("one")["attempt_id"]
    for _ in range(10):
        coord.close()
        clock.now += 301
        coord = reopen()
    try:
        assert coord.status()["counts"]["open"] == 1
        assert coord.db.execute("SELECT state FROM attempts WHERE id=?", (attempt,)).fetchone()[0] == "lost"
    finally:
        coord.close()


def test_repeated_releases_move_job_to_back_of_queue(pool):
    coord, _ = pool
    coord.enqueue(job("first"))
    coord.enqueue(job("second"))
    for _ in range(coord.release_backlog_max):
        claim = coord.claim("one")
        assert claim["job"]["job_id"] == "first"
        coord.release("one", claim["attempt_id"], "maximum thermal pause exceeded")
    assert coord.claim("two")["job"]["job_id"] == "second"
    assert coord.db.execute("SELECT attempts FROM jobs WHERE id='first'").fetchone()[0] == 0


def test_no_data_version_registration_without_ingest_record(pool):
    coord, _ = pool
    shard = {"sha256": "a" * 64, "size": 1}
    data = {"version": "v1", "max_bytes": 100, "shards": [shard]}
    with pytest.raises(PoolError, match="held_out_rows"):
        coord.enqueue(job(data=data))
    directory = coord.storage / "data" / "v1"
    directory.mkdir(parents=True)
    write_json(directory / "manifest.json", data)
    data["shards"][0]["held_out_rows"] = 0
    with pytest.raises(PoolError, match="held_out_rows"):
        coord.enqueue(job(data=data))
    assert coord.db.execute("SELECT count(*) FROM data_versions").fetchone()[0] == 0


def test_wall_clock_step_does_not_expire_attempt(tmp_path):
    clock, wall = Clock(), Clock()
    coord = Coordinator(tmp_path / "state.sqlite", tmp_path / "share", [COMMIT],
                        {"one": "token1"}, "admin", clock=clock, wall_clock=wall)
    try:
        coord.register("one", CAP)
        coord.enqueue(job())
        attempt = coord.claim("one")["attempt_id"]
        wall.now += 10000
        clock.now += 1
        coord.tick()
        assert coord.heartbeat("one", attempt)["ok"]
    finally:
        coord.close()


def test_missing_accepted_rename_reopens_even_at_attempt_limit(tmp_path):
    clock = Clock()
    coord = open_coord(tmp_path, clock)
    coord.register("one", CAP)
    coord.enqueue(job(attempts_max=1))
    _, manifest = staged(coord, "one", coord.claim("one"))
    coord.submit("one", manifest)
    shutil.rmtree(coord.results / "job1")
    coord.close()
    coord = open_coord(tmp_path, clock)
    try:
        assert coord.status()["counts"]["open"] == 1
        assert coord.claim("one")["job"]
    finally:
        coord.close()


def test_lease_expiry_and_duplicate_submit_during_copy(pool, monkeypatch):
    coord, clock = pool
    coord.enqueue(job())
    _, manifest = staged(coord, "one", coord.claim("one"))
    entered, finish = threading.Event(), threading.Event()
    from lastlightout.pool import coordinator
    move = coordinator.move_file

    def blocked(*args, **kwargs):
        entered.set()
        assert finish.wait(10)
        return move(*args, **kwargs)

    monkeypatch.setattr(coordinator, "move_file", blocked)
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        future = executor.submit(coord.submit, "one", manifest)
        try:
            assert entered.wait(5)
            with pytest.raises(PoolError, match="already in progress"):
                coord.submit("one", manifest)
            advance(coord, clock, 601)
            assert coord.claim("two")["job"]
        finally:
            finish.set()
        with pytest.raises(PoolError, match="no longer current"):
            future.result()
    assert not (coord.results / "job1").exists()
    assert (coord.storage / "staging" / "one" / manifest["attempt_id"] / "summary.json").exists()


def test_cleanup_staging_only_old_inactive_attempts(pool):
    coord, _ = pool
    coord.enqueue(job())
    current, _ = staged(coord, "one", coord.claim("one"))
    old = current.parent / ("1" * 32)
    recent = current.parent / ("2" * 32)
    old.mkdir()
    recent.mkdir()
    # Fake coordinator wall clock starts at 1000, so make cleanup use real wall time.
    import time
    coord.wall_clock = time.time
    past = time.time() - 90000
    os.utime(old, (past, past))
    os.utime(current, (past, past))
    coord.cleanup_staging()
    assert current.exists() and recent.exists() and not old.exists()
