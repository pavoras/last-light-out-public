"""Narrow regressions from the second independent pool review."""

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lastlightout.pool import resources, thermal, worker as worker_module
from lastlightout.pool.protocol import read_json
from lastlightout.pool.resources import WindowsJob, launch_job_process
from lastlightout.pool.thermal import Power, Sensors, Temperatures, ThermalMonitor, ThermalPolicy
from lastlightout.pool.worker import Heartbeats, PauseExpired, JobControl
from test_pool_v12 import worker_pool


def test_thermal_release_counts_toward_backoff(worker_pool, monkeypatch):
    worker, coord, _ = worker_pool

    def paused(*args):
        worker.attempt_launched = True
        raise PauseExpired("maximum thermal pause exceeded")

    monkeypatch.setattr(worker, "_execute", paused)
    for _ in range(2):
        before = time.monotonic()
        assert not worker.run_attempt(coord.claim("demo"), coord.lease_s)
        assert worker.retry_at > before
        assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 0
    assert worker.paused


def test_thermal_close_waits_for_inflight_read_and_never_queries_again(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    calls = []

    def read():
        calls.append(True)
        if len(calls) > 1:
            entered.set()
            assert finish.wait(5)
        return Temperatures(50)

    monitor = ThermalMonitor(ThermalPolicy(2), read, lambda: Power(True), interval=0.01)
    monitor.start()
    join = monitor.thread.join
    joins = []

    def joined(timeout=None):
        joins.append(timeout)
        join(timeout)

    monkeypatch.setattr(monitor.thread, "join", joined)
    closer = threading.Thread(target=monitor.close)
    try:
        assert entered.wait(2)
        closer.start()
        time.sleep(0.05)
        assert closer.is_alive()
    finally:
        finish.set()
        if closer.ident is not None:
            closer.join(timeout=3)
        else:
            monitor.close()
    assert joins == [None]
    assert not closer.is_alive() and not monitor.thread.is_alive()
    count = len(calls)
    monitor.sample()
    time.sleep(0.05)
    assert len(calls) == count


def test_constant_linux_acpitz_is_not_a_cpu_sensor(monkeypatch):
    class Clock:
        now = 0
        def __call__(self):
            return self.now

    clock = Clock()
    value = SimpleNamespace(label="zone", current=45)
    monkeypatch.setattr(thermal, "psutil",
                        SimpleNamespace(sensors_temperatures=lambda: {"acpitz": [value]}))
    sensors = Sensors(providers=[], clock=clock)
    sensors.providers = [("linux", thermal.linux_temperatures),
                         ("acpi", lambda: thermal.linux_temperatures(acpi=True))]
    for _ in range(3):
        assert sensors().cpu is None
        clock.now += 10
    clock.now += 600
    value.current = 46
    assert sensors().cpu == 46


@pytest.mark.skipif(os.name != "nt", reason="Windows atomic job membership")
def test_suspended_child_is_already_in_kill_on_close_job(tmp_path):
    job = WindowsJob(None, 300_000_000)
    process = None
    marker = tmp_path / "ran"
    try:
        process = launch_job_process([sys.executable, "-c",
                                      f"from pathlib import Path; Path({str(marker)!r}).touch()"],
                                     tmp_path, dict(os.environ), job)
        assert process.pid in job._pids()
        assert process.poll() is None
        assert not marker.exists()
        job.close()  # Simulates loss of the worker's last job handle before resume.
        process.wait(timeout=5)
        assert process.poll() is not None
        assert not marker.exists()
    finally:
        job.close()
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
            process.stderr.close()
            process.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows suspended launch failure")
def test_launch_failure_terminates_suspended_process(worker_pool, monkeypatch):
    worker, coord, _ = worker_pool
    worker.config["bootstrap_selftest"] = True
    worker.clone.mkdir()
    captured = []
    launch = worker_module.launch_job_process

    def record(*args):
        process = launch(*args)
        captured.append(process)
        assert process.pid in args[-1]._pids()
        return process

    def fail(*args):
        raise OSError("injected affinity failure before resume")

    monkeypatch.setattr(worker_module, "launch_job_process", record)
    monkeypatch.setattr(JobControl, "set_limit", fail)
    assert not worker.run_attempt(coord.claim("demo"), coord.lease_s)
    assert len(captured) == 1 and captured[0].poll() is not None
    assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 0


def test_ctrl_c_stops_running_process_releases_and_exits_130(worker_pool, monkeypatch):
    worker, coord, _ = worker_pool
    worker.config["bootstrap_selftest"] = True
    worker.clone.mkdir()
    captured = []
    launch = worker_module.launch_job_process
    check = Heartbeats.check

    def record(*args):
        process = launch(*args)
        captured.append(process)
        return process

    def interrupt(heartbeats):
        if worker.attempt_launched:
            raise KeyboardInterrupt()
        check(heartbeats)

    monkeypatch.setattr(worker_module, "launch_job_process", record)
    monkeypatch.setattr(Heartbeats, "check", interrupt)
    assert worker.run(once=True) == 130
    assert len(captured) == 1 and captured[0].poll() is not None
    assert coord.status()["counts"]["open"] == 1
    assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 0


def test_environment_lock_agrees_with_install_list():
    root = Path(__file__).resolve().parents[1]
    lock = read_json(root / "env-lock.json")
    assert lock == {"python": "3.14.7", "numpy": "2.5.4", "pyarrow": "26.0.1", "numba": "0.68.1"}
    requirements = {}
    for line in (root / "requirements-pool.txt").read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            package, version = line.split("==", 1)
            assert package not in requirements and version
            requirements[package.casefold()] = version
    for package in ("numpy", "pyarrow", "numba"):
        assert requirements.get(package) == lock[package]


def test_host_counter_fsync_only_for_changed_checkpoints(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0, writes=100)
    monkeypatch.setattr(resources.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(resources, "psutil",
                        SimpleNamespace(disk_io_counters=lambda: SimpleNamespace(write_bytes=clock.writes)))
    calls = []
    monkeypatch.setattr(resources.os, "fsync", lambda fd: calls.append(fd))
    host = resources.HostWrites(tmp_path / "host-writes.json")
    host.sample()
    assert len(calls) == 1
    clock.now = 599
    clock.writes = 200
    host.sample()
    assert len(calls) == 1
    clock.now = 600
    host.sample()
    assert len(calls) == 2
    clock.now = 1200
    host.sample()
    assert len(calls) == 2
