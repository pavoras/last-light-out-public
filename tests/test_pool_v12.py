"""Regression coverage for worker release, accounting and heartbeat recovery."""

import http.client
import os
import time
from types import SimpleNamespace

import pytest

from lastlightout.pool import resources, worker as worker_module
from lastlightout.pool.coordinator import Coordinator
from lastlightout.pool.inputs import InputDataError
from lastlightout.pool.protocol import PoolError, hash_file, write_json
from lastlightout.pool.resources import AMPLIFICATION_FLOOR, HostWrites, disk_write_bytes, write_amplification
from lastlightout.pool.thermal import Power, Temperatures, ThermalMonitor, ThermalPolicy
from lastlightout.pool.worker import Heartbeats, Worker, actual_versions
from test_pool_thermal import DirectClient


@pytest.fixture
def worker_pool(tmp_path, monkeypatch):
    commit = "a" * 40
    lock = tmp_path / "lock.json"
    write_json(lock, actual_versions())
    platform = "windows-x86" if os.name == "nt" else "kaggle-linux"
    storage = tmp_path / "storage"
    coord = Coordinator(tmp_path / "queue.sqlite", storage, [commit], {"demo": "token"},
                        "admin", worker_platforms={"demo": platform})
    client = DirectClient(coord)
    config = {"worker": "demo", "token": "token", "url": "http://127.0.0.1:1",
              "storage": str(storage), "clone": str(tmp_path / "clone"),
              "cache": str(tmp_path / "cache"), "state_dir": str(tmp_path / "state"),
              "env_lock": str(lock), "capabilities": {"ram_gb": 1, "disk_gb": 1,
                      "threads": 1, "gpu": False, "platform": platform},
              "prelaunch_failures_max": 2, "prelaunch_backoff_s": 0.1}
    monitor = ThermalMonitor(ThermalPolicy(1), lambda: Temperatures(50), lambda: Power(True))
    worker = Worker(config, thermal=monitor)
    worker.client = client
    worker.thermal.start()
    worker.current_capabilities()
    coord.register("demo", worker.capabilities)
    monkeypatch.setattr(worker_module, "checkout", lambda *args: None)
    spec = {"job_id": "job1", "entry": "selftest", "args": {}, "commit": commit,
            "requires": dict(worker.capabilities, ram_gb=0.1, disk_gb=0.01),
            "attempts_max": 1, "timeout_s": 30, "expected_write_bytes": 1_000_000_000}
    coord.enqueue(spec)
    try:
        yield worker, coord, client
    finally:
        worker.thermal.close()
        worker.console.close()
        coord.close()


def test_prelaunch_failures_backoff_pause_and_refund(worker_pool, monkeypatch):
    worker, coord, _ = worker_pool

    def broken(*args):
        raise PoolError("dirty clone")

    monkeypatch.setattr(worker_module, "checkout", broken)
    for _ in range(2):
        claim = coord.claim("demo")
        before = time.monotonic()
        assert not worker.run_attempt(claim, coord.lease_s)
        assert worker.retry_at > before
        assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 0
    assert worker.paused
    coord.heartbeat("demo", **worker.telemetry())
    status = coord.status()["workers"][0]
    assert status["paused"] and "consecutive pre-launch failures" in status["pause_reason"]
    assert coord.claim("demo") == {"job": None}


def test_bad_data_fails_attempt_cleanly(worker_pool, monkeypatch):
    worker, coord, _ = worker_pool

    def broken(*args):
        raise InputDataError("invalid input shard")

    monkeypatch.setattr(worker_module, "prepare_cache", broken)
    assert not worker.run_attempt(coord.claim("demo"), coord.lease_s)
    assert coord.status()["counts"]["failed"] == 1
    assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 1
    assert not worker.paused


@pytest.mark.parametrize("extra,paused", [(0, False), (1, True)])
def test_amplification_at_real_cap(worker_pool, monkeypatch, extra, paused):
    worker, coord, _ = worker_pool
    measured = 3 * AMPLIFICATION_FLOOR + extra

    def execute(spec, output, heartbeat):
        worker.attempt_launched = True
        write_json(output / "summary.json", {"synthetic": 1})
        return measured

    monkeypatch.setattr(worker, "_execute", execute)
    assert worker.run_attempt(coord.claim("demo"), coord.lease_s)
    assert worker.paused == paused
    assert write_amplification(measured, 1) == measured / AMPLIFICATION_FLOOR
    assert disk_write_bytes(4100, 4000, includes_pipes=True) == 100
    assert disk_write_bytes(4100, 4000, includes_pipes=False) == 4100


def test_host_writes_only_checkpoints_changed_state_after_ten_minutes(tmp_path, monkeypatch):
    class Counter:
        now = 0
        written = 100

    clock = Counter()
    monkeypatch.setattr(resources.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(resources, "psutil",
                        SimpleNamespace(disk_io_counters=lambda: SimpleNamespace(write_bytes=clock.written)))
    calls = []
    actual_write = resources.write_json

    def counted(path, value):
        calls.append(dict(value))
        actual_write(path, value)

    monkeypatch.setattr(resources, "write_json", counted)
    host = HostWrites(tmp_path / "host-writes.json")
    assert host.sample() == 0
    clock.now = 599
    clock.written = 200
    assert host.sample() == 100
    assert len(calls) == 1
    clock.now = 600
    host.sample()
    assert len(calls) == 2
    clock.now = 1200
    host.sample()
    assert len(calls) == 2


def test_heartbeat_survives_http_and_json_errors():
    class FlakyClient:
        calls = 0

        def request(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise http.client.HTTPException("closed HTTP stream")
            if self.calls == 2:
                raise ValueError("invalid JSON")
            return {"ok": True}

    client = FlakyClient()
    with Heartbeats(client, "attempt", 0.3, lambda: {}) as heartbeats:
        deadline = time.monotonic() + 3
        while client.calls < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert client.calls >= 3
        heartbeats.check()
