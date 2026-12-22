"""Thermal policy/provider tests and real suspension using synthetic readings."""

import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lastlightout.pool import thermal
from lastlightout.pool.coordinator import Coordinator
from lastlightout.pool.entrypoints import selftest
from lastlightout.pool.protocol import APIError, PoolError, hash_file, read_json, write_json
from lastlightout.pool.resources import CREATE_SUSPENDED, JobControl, WindowsJob, available_cores, kill_process
from lastlightout.pool.thermal import Power, Sensors, Temperatures, ThermalMonitor, ThermalPolicy
from lastlightout.pool.worker import Worker, actual_versions


class Clock:
    now = 0

    def __call__(self):
        return self.now


AC = Power(True, 90)


def samples(policy, cpu, gpu=None, count=3, power=AC):
    for _ in range(count):
        state = policy.update(Temperatures(cpu, gpu), power)
    return state


def test_soft_limits_and_five_minute_stepwise_recovery():
    clock = Clock()
    policy = ThermalPolicy(4, True, clock=clock)
    assert samples(policy, 60, 55).processes == 4
    # One isolated reading is suppressed by the median.
    assert samples(policy, 86, 55, 1).processes == 4
    assert samples(policy, 86, 55, 1).processes == 3
    assert samples(policy, 86, 55, 1).processes == 2
    assert samples(policy, 86, 55, 2).processes == 1
    assert not policy.state.paused
    assert samples(policy, 60, 55).processes == 1
    clock.now += 299
    assert samples(policy, 60, 55).processes == 1
    clock.now += 1
    assert samples(policy, 60, 55).processes == 2
    clock.now += 300
    assert samples(policy, 60, 55).processes == 3
    clock.now += 300
    assert samples(policy, 60, 55).throttle == "normal"


@pytest.mark.parametrize("device,hard,resume", [("cpu", 92, 75), ("gpu", 87, 75)])
def test_hard_limit_hysteresis_and_missing_sensor_latch(device, hard, resume):
    policy = ThermalPolicy(4, True)

    def values(value):
        return (value, 50) if device == "cpu" else (50, value)

    samples(policy, 60, 50)
    assert not samples(policy, *values(hard), count=1).paused
    assert samples(policy, *values(hard), count=2).throttle == "thermal_pause"
    assert samples(policy, *values(None)).paused
    assert samples(policy, *values(resume)).paused  # strictly below the resume threshold
    assert not samples(policy, *values(resume - 1)).paused
    assert policy.state.processes < 4


def test_gpu_soft_and_custom_thresholds():
    policy = ThermalPolicy(6, True, {"gpu_soft_c": 75, "gpu_hard_c": 85,
                                     "gpu_resume_c": 65})
    samples(policy, 60, 55)
    assert samples(policy, 60, 76).processes == 4
    assert samples(policy, 60, 85).paused
    assert not samples(policy, 60, 64).paused
    with pytest.raises(PoolError):
        ThermalPolicy(4, config={"cpu_soft_c": 95, "cpu_hard_c": 92})


def test_no_sensor_fallback_once_and_median_provider_order():
    warnings = []
    policy = ThermalPolicy(7)
    monitor = ThermalMonitor(policy, lambda: Temperatures(), lambda: AC, warn=warnings.append)
    for _ in range(5):
        state = monitor.sample()
        assert state.processes == 3
        assert state.throttle == "no_sensor"
        assert not state.paused
    assert len(warnings) == 1
    calls = []

    def provider(name, readings):
        calls.append(name)
        return readings

    sensors = Sensors(providers=[lambda: provider("libre", Temperatures(gpu=61)),
                                 lambda: provider("acpi", Temperatures(cpu=53, gpu=90)),
                                 lambda: provider("linux", Temperatures(90, 90))])
    assert sensors() == Temperatures(53, 61)
    assert calls == ["libre", "acpi"]


def test_missing_provider_retry_and_constant_acpi():
    clock = Clock()
    calls = []

    def missing():
        calls.append(clock.now)
        return Temperatures()

    sensors = Sensors(providers=[missing], clock=clock)
    assert sensors() == Temperatures()
    clock.now += 599
    sensors()
    assert calls == [0]
    clock.now += 1
    sensors()
    assert calls == [0, 600]
    sensors.providers = [("acpi", lambda: Temperatures(45))]
    assert sensors().cpu is None
    clock.now += 10
    assert sensors().cpu is None
    clock.now += 10
    assert sensors().cpu is None
    assert ThermalPolicy(1).update(Temperatures(89), AC).throttle == "throttled"


def test_cim_queries_reuse_one_reader(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "wmi", None)
    monkeypatch.setitem(sys.modules, "pythoncom", None)
    reader = thermal.CimReader()
    starts = []

    def start():
        starts.append(True)
        reader.responses = queue.Queue()
        reader.process = SimpleNamespace(
            poll=lambda: None,
            stdin=SimpleNamespace(write=lambda line: reader.responses.put("[]"), flush=lambda: None))

    monkeypatch.setattr(reader, "_start", start)
    assert reader.read("root\\LibreHardwareMonitor", "Sensor", ("Value",)) == []
    assert reader.read("root\\WMI", "MSAcpi_ThermalZoneTemperature", ("CurrentTemperature",)) == []
    assert len(starts) == 1


def test_stale_thermal_state_reduces_load():
    clock = Clock()
    warnings = []
    monitor = ThermalMonitor(ThermalPolicy(8, clock=clock), lambda: Temperatures(50),
                             lambda: AC, warn=warnings.append)
    assert monitor.sample().processes == 8
    clock.now = 61
    assert monitor.state.age_s == 61
    assert monitor.state.processes == 4
    assert monitor.state.cpu_c is None
    assert monitor.state.throttle == "no_sensor"
    assert monitor.sample().processes == 4
    assert len(warnings) == 1


def test_battery_minimum_lets_work_go_on_down_to_the_limit():
    policy = ThermalPolicy(4)
    seen = [samples(policy, 50, count=1, power=Power(ac, p)).throttle == "battery_pause"
            for ac, p in ((False, 90), (False, 50), (False, 49), (False, 52), (False, 55),
                          (False, 49), (True, 49), (False, None), (None, 90), (True, 20))]
    assert seen == [False, False, True, True, False, True, False, True, True, True]
    for bad in (10, 100, "50", True):
        with pytest.raises(Exception):
            ThermalPolicy(4, config={"battery_min_percent": bad})


def test_battery_and_low_charge_pause_immediately():
    policy = ThermalPolicy(4, config={"battery_min_percent": None})
    assert not samples(policy, 50, power=AC).paused
    assert samples(policy, 50, count=1, power=Power(False, 100)).throttle == "battery_pause"
    assert samples(policy, 50, count=1, power=Power(True, 29)).paused
    assert samples(policy, 50, count=1, power=Power(None)).paused
    assert not samples(policy, 50, count=1, power=Power(True, 30)).paused
    samples(policy, 95, power=Power(False, 80))
    assert policy.state.throttle == "thermal_battery_pause"
    assert samples(policy, 95, power=AC).throttle == "thermal_pause"


def test_sensor_payload_parsers(monkeypatch):
    def fake_cim(namespace, class_name, properties):
        if class_name == "Sensor":
            assert namespace == r"root\LibreHardwareMonitor"
            return [
                {"SensorType": "Temperature", "Identifier": "/intelcpu/0/temperature/0", "Value": 68},
                {"SensorType": "Temperature", "Identifier": "/intelcpu/0/temperature/1", "Value": 72},
                {"SensorType": "Temperature", "Identifier": "/gpu-nvidia/0/temperature/0", "Value": 66},
                {"SensorType": "Load", "Identifier": "/intelcpu/0/load/0", "Value": 99},
            ]
        assert class_name == "MSAcpi_ThermalZoneTemperature"
        return [{"CurrentTemperature": 3332}]

    assert thermal.libre_wmi(fake_cim) == Temperatures(72, 66)
    assert thermal.acpi_wmi(fake_cim).cpu == pytest.approx(60.05)
    tree = {"Children": [
        {"Text": "Intel Core i7", "ImageURL": "images_icon/cpu.png", "Children": [
            {"Text": "Temperatures", "Children": [
                {"Text": "Core #1", "Value": "52,5 °C"}, {"Text": "Core #2", "Value": "60 °C"}]},
            {"Text": "Load", "Value": "99 %"}]},
        {"Text": "GeForce", "ImageURL": "images_icon/nvidia.png", "Children": [
            {"Text": "GPU Core", "Value": "158 °F"}]},
    ]}
    assert thermal.libre_json(tree) == Temperatures(60, 70)


def test_linux_psutil_sensor_provider(monkeypatch):
    sensors = {
        "coretemp": [SimpleNamespace(label="Core 0", current=58),
                     SimpleNamespace(label="Package id 0", current=66)],
        "amdgpu": [SimpleNamespace(label="edge", current=62),
                   SimpleNamespace(label="junction", current=74)],
        "nvme": [SimpleNamespace(label="Composite", current=81)],
    }
    monkeypatch.setattr(thermal, "psutil", SimpleNamespace(sensors_temperatures=lambda: sensors))
    assert thermal.linux_temperatures() == Temperatures(66, 74)


def test_thermal_heartbeat_migrates_and_batches(tmp_path, capsys):
    database = tmp_path / "queue.sqlite"
    # A worker table from v1, before the thermal column existed.
    with sqlite3.connect(database) as db:
        db.execute("""CREATE TABLE workers (
            id TEXT PRIMARY KEY, capabilities TEXT NOT NULL, seen REAL NOT NULL,
            progress TEXT, paused INTEGER NOT NULL DEFAULT 0)""")
    db.close()
    clock = Clock()
    caps = {"ram_gb": 1, "disk_gb": 1, "threads": 4, "gpu": False,
            "platform": "windows-x86", "env_lock": "a" * 64}
    coord = Coordinator(database, tmp_path / "share", ["a" * 40], {"demo": "token"},
                        "admin", clock=clock)
    try:
        coord.register("demo", caps)
        old_changes = coord.db.total_changes
        policy = ThermalPolicy(4)
        state = samples(policy, 93)
        coord.heartbeat("demo", paused=True, thermal=state.payload())
        assert coord.status()["workers"][0]["thermal"] == state.payload()
        from pool_coord import print_status
        print_status(coord.status())
        table = capsys.readouterr().out
        assert "CPU C" in table and "93" in table and "thermal_pause" in table and "AC" in table
        assert coord.db.total_changes == old_changes
        assert coord.claim("demo") == {"job": None}
        clock.now = 60
        coord.tick()
        assert coord.db.total_changes > old_changes
    finally:
        coord.close()
    coord = Coordinator(database, tmp_path / "share", ["a" * 40], {"demo": "token"},
                        "admin", clock=clock)
    try:
        assert coord.status()["workers"][0]["thermal"] == state.payload()
    finally:
        coord.close()


class DirectClient:
    """Exercise the real coordinator without using a network in the unit test."""

    def __init__(self, coord):
        self.coord = coord
        self.heartbeats = []

    def request(self, endpoint, body=None, timeout=30):
        try:
            if endpoint == "heartbeat":
                self.heartbeats.append(body)
                return self.coord.heartbeat("demo", **body)
            if endpoint in ("register", "submit"):
                return getattr(self.coord, endpoint)("demo", body)
            return getattr(self.coord, endpoint)("demo", **body)
        except PoolError as error:
            raise APIError(str(error)) from error


@pytest.mark.parametrize("cause", ["temperature", "battery", "max_pause"])
def test_paused_job_is_accepted_with_byte_identical_output(tmp_path, monkeypatch, cause):
    root = Path(__file__).resolve().parents[1]
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "--no-hardlinks", "--quiet", str(root), str(clone)],
                   check=True, capture_output=True, timeout=60)
    commit = subprocess.check_output(["git", "-C", str(clone), "rev-parse", "origin/main"],
                                     text=True).strip()
    lock = tmp_path / "env-lock.json"
    write_json(lock, actual_versions())
    platform = "windows-x86" if os.name == "nt" else "kaggle-linux"
    storage = tmp_path / "storage"
    coord = Coordinator(tmp_path / "state.sqlite", storage, [commit], {"demo": "token"},
                        "admin", lease_s=0.9, worker_platforms={"demo": platform})
    client = DirectClient(coord)
    execution_started = None

    def danger():
        if execution_started is None:
            return False
        elapsed = time.monotonic() - execution_started
        return 0.3 <= elapsed < 2.4

    def sensor():
        return Temperatures(95 if cause in ("temperature", "max_pause") and danger() else 55)

    def power():
        return Power(False, 40) if cause == "battery" and danger() else AC

    monitor = ThermalMonitor(ThermalPolicy(1), sensor, power, interval=0.1)
    config = {"worker": "demo", "token": "token", "url": "http://127.0.0.1:1",
              "storage": str(storage), "clone": str(clone), "cache": str(tmp_path / "cache"),
              "state_dir": str(tmp_path / "worker-state"), "env_lock": str(lock),
              "capabilities": {"ram_gb": 1, "disk_gb": 1, "threads": 1, "gpu": False,
                               "platform": platform}, "bootstrap_selftest": True,
              "ram_reserve_gb": 0.1}
    if cause == "max_pause":
        config["max_pause_s"] = 0.6
    worker = Worker(config, thermal=monitor)
    worker.client = client
    original_execute = worker._execute
    original_suspend = JobControl.suspend
    original_resume = JobControl.resume
    transitions = []

    def execute(*args):
        nonlocal execution_started
        execution_started = time.monotonic()
        return original_execute(*args)

    def suspend(control):
        was_suspended = control.suspended
        original_suspend(control)
        if not was_suspended:
            transitions.append(("pause", time.monotonic()))

    def resume(control):
        original_resume(control)
        transitions.append(("resume", time.monotonic()))

    monkeypatch.setattr(worker, "_execute", execute)
    monkeypatch.setattr(JobControl, "suspend", suspend)
    monkeypatch.setattr(JobControl, "resume", resume)
    args = {"seed": 42, "step_seconds": 0.65}
    spec = {"job_id": "paused", "entry": "selftest", "args": args,
            "commit": commit, "requires": {"ram_gb": 0.3, "disk_gb": 0.01, "threads": 1,
                                          "gpu": False, "platform": platform,
                                          "env_lock": hash_file(lock)},
            "attempts_max": 1, "timeout_s": 2.9, "expected_write_bytes": 1000000}
    try:
        coord.enqueue(spec)
        if cause == "max_pause":
            assert worker.run(once=True) == 1
            assert coord.status()["counts"]["open"] == 1
            assert coord.db.execute("SELECT attempts FROM jobs").fetchone()[0] == 0
            assert coord.status()["workers"][0]["paused"]
            return
        assert worker.run(once=True) == 0
        assert [event for event, _ in transitions] == ["pause", "resume"]
        assert transitions[1][1] - transitions[0][1] > coord.lease_s
        assert time.monotonic() - execution_started > spec["timeout_s"]
        assert sum(bool(h.get("attempt") and h["paused"]) for h in client.heartbeats) >= 2
        assert coord.status()["counts"] == {"open": 0, "running": 0, "done": 1, "failed": 0}
        expected = tmp_path / "expected"
        expected.mkdir()
        selftest(expected, **dict(args, step_seconds=0))
        actual = storage / "results" / "paused" / "summary.json"
        assert actual.read_bytes() == (expected / "summary.json").read_bytes()
        assert read_json(actual.parent / "result.json")["files"]["summary.json"]["sha256"] == hash_file(actual)
    finally:
        coord.close()


def test_job_tree_suspend_and_dynamic_cpu_slots():
    """Verify both the parent and its child are stopped, and affinity is reversible."""
    root = Path(__file__).resolve().parents[1]
    cores = available_cores()
    initial = min(2, len(cores))
    child_code = (
        "import time\n"
        "from lastlightout.pool.resources import available_cores\n"
        "while True:\n"
        " print('child', len(available_cores()), flush=True)\n"
        " time.sleep(0.06)\n"
    )
    parent_code = (
        "import subprocess, sys, time\n"
        "from lastlightout.pool.resources import available_cores\n"
        "sys.stdin.readline()\n"
        f"subprocess.Popen([sys.executable, '-B', '-u', '-c', {child_code!r}])\n"
        "while True:\n"
        " print('parent', len(available_cores()), flush=True)\n"
        " time.sleep(0.06)\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(root / "src"),
                                                                   os.environ.get("PYTHONPATH")))))
    process = subprocess.Popen([sys.executable, "-B", "-u", "-c", parent_code], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               start_new_session=os.name != "nt")
    job = None
    late = None
    late_reader = None
    reader = None
    messages = queue.Queue()

    def read_lines():
        for line in process.stdout:
            messages.put(line.strip())

    def wait_both(limit):
        seen = set()
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and seen != {"parent", "child"}:
            line = messages.get(timeout=2)
            if line.endswith(f" {limit}"):
                seen.add(line.split()[0])
        assert seen == {"parent", "child"}

    try:
        if os.name == "nt":
            job = WindowsJob(process, 300_000_000)
        control = JobControl(process, job, cores)
        control.set_limit(initial)
        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        process.stdin.write("start\n")
        process.stdin.flush()
        wait_both(initial)
        control.suspend()
        time.sleep(0.2)
        while not messages.empty():
            messages.get_nowait()
        with pytest.raises(queue.Empty):
            messages.get(timeout=0.25)
        if os.name == "nt":
            # A new member enters the Windows job after the earlier suspend pass.
            late = subprocess.Popen([sys.executable, "-B", "-u", "-c", child_code],
                                    env=env, stdout=subprocess.PIPE, text=True,
                                    creationflags=CREATE_SUSPENDED)
            assert job.kernel.AssignProcessToJobObject(job.handle, int(late._handle))
            job.start(late.pid)
            control.suspend()
            late_messages = queue.Queue()

            def read_late():
                for line in late.stdout:
                    late_messages.put(line)

            late_reader = threading.Thread(target=read_late, daemon=True)
            late_reader.start()
            time.sleep(0.2)
            while not late_messages.empty():
                late_messages.get_nowait()
            with pytest.raises(queue.Empty):
                late_messages.get(timeout=0.25)
        control.set_limit(1)
        control.resume()
        wait_both(1)
        if late is not None:
            assert late_messages.get(timeout=5).startswith("child")
        control.set_limit(initial)
        wait_both(initial)
    finally:
        kill_process(process, job)
        if late is not None:
            if late.poll() is None:
                late.kill()
            late.wait(timeout=5)
            if late_reader is not None:
                late_reader.join(timeout=3)
            late.stdout.close()
        if reader is not None:
            reader.join(timeout=3)
        process.stdin.close()
        process.stdout.close()
