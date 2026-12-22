"""Temperature and power providers, plus the worker's thermal state machine."""

import ctypes
import base64
import json
import math
import os
import re
import queue
import statistics
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

from .protocol import THERMAL_PAUSES, require
from .resources import psutil


@dataclass(frozen=True)
class Temperatures:
    cpu: float | None = None
    gpu: float | None = None


@dataclass(frozen=True)
class Power:
    ac: bool | None
    percent: float | None = None


def temperature(value):
    """Return a plausible Celsius reading, or None for absent/invalid sensors."""
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and -20 < value <= 200 and value != 0 else None


def maximum(values):
    return max((value for value in values if value is not None), default=None)


def category(text):
    text = text.lower()
    if any(word in text for word in ("gpu", "nvidia", "geforce", "radeon", "nouveau",
                                     "graphics", "arc a", "arc b")):
        return "gpu"
    if any(word in text for word in ("cpu", "processor", "coretemp", "k10temp", "zenpower",
                                     "acpitz", "soc_thermal", "x86_pkg_temp", "ryzen")):
        return "cpu"
    return None


class CimReader:
    """One bounded, reusable CIM reader process when Python WMI is unavailable."""

    SCRIPT = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
while (($line = [Console]::ReadLine()) -ne $null) {
    try {
        $request = ConvertFrom-Json $line
        $rows = @(Get-CimInstance -Namespace $request.namespace -ClassName $request.class_name -ErrorAction Stop |
                  Select-Object -Property ([string[]]$request.properties))
        [Console]::WriteLine((ConvertTo-Json -InputObject $rows -Compress))
    } catch { [Console]::WriteLine('[]') }
}
"""

    def __init__(self):
        self.process = None
        self.reader = None
        self.responses = None
        self.retry_at = 0
        self.closed = False

    def _start(self):
        encoded = base64.b64encode(self.SCRIPT.encode("utf-16-le")).decode("ascii")
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
        process = self.process
        responses = self.responses = queue.Queue()

        def drain():
            for line in process.stdout:
                responses.put(line)
            responses.put(None)

        self.reader = threading.Thread(target=drain, daemon=True)
        self.reader.start()

    def read(self, namespace, class_name, properties):
        if self.closed or time.monotonic() < self.retry_at:
            return []
        try:
            import pythoncom
            import wmi
        except ImportError:
            pass
        else:
            try:
                pythoncom.CoInitialize()
                try:
                    connection = wmi.WMI(namespace=namespace)
                    return [{key: getattr(row, key, None) for key in properties}
                            for row in getattr(connection, class_name)()]
                finally:
                    pythoncom.CoUninitialize()
            except Exception:
                return []
        try:
            if self.process is None or self.process.poll() is not None:
                self._stop_process()
                self._start()
            self.process.stdin.write(json.dumps(dict(namespace=namespace, class_name=class_name,
                                                     properties=properties)) + "\n")
            self.process.stdin.flush()
            line = self.responses.get(timeout=4)
            if line is None:
                raise OSError("CIM reader exited")
            rows = json.loads(line.lstrip("\ufeff"))
            return [rows] if isinstance(rows, dict) else rows or []
        except (OSError, ValueError, queue.Empty, subprocess.SubprocessError):
            self._stop_process()
            self.retry_at = time.monotonic() + 600
            return []

    def close(self):
        self.closed = True
        self._stop_process()

    def _stop_process(self):
        process = self.process
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if self.reader is not None:
                self.reader.join()
            process.stdin.close()
            process.stdout.close()
            self.process = None


def libre_wmi(query):
    values = {"cpu": [], "gpu": []}
    for row in query(r"root\LibreHardwareMonitor", "Sensor",
                        ("SensorType", "Identifier", "Parent", "Name", "Value")):
        if str(row.get("SensorType")).lower() != "temperature":
            continue
        kind = category(" ".join(str(row.get(key) or "") for key in ("Identifier", "Parent", "Name")))
        if kind:
            values[kind].append(temperature(row.get("Value")))
    return Temperatures(maximum(values["cpu"]), maximum(values["gpu"]))


def libre_json(document):
    """Parse the nested LibreHardwareMonitor web sensor tree."""
    values = {"cpu": [], "gpu": []}

    def visit(node, inherited=None):
        if not isinstance(node, dict):
            return
        kind = category(" ".join(str(node.get(key) or "") for key in
                                 ("HardwareType", "Identifier", "SensorId", "ImageURL", "Text", "Name")))
        kind = kind or inherited
        raw = node.get("Value")
        if kind and isinstance(raw, str):
            match = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)?)\s*°?\s*([CF])\s*", raw, re.I)
            if match:
                reading = float(match[1].replace(",", "."))
                if match[2].upper() == "F":
                    reading = (reading - 32) * 5 / 9
                values[kind].append(temperature(reading))
        elif kind and str(node.get("SensorType")).lower() == "temperature":
            values[kind].append(temperature(raw))
        for child in node.get("Children") or []:
            visit(child, kind)

    if isinstance(document, list):
        for node in document:
            visit(node)
    else:
        visit(document)
    return Temperatures(maximum(values["cpu"]), maximum(values["gpu"]))


def libre_web(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=3) as response:
            return libre_json(json.loads(response.read(4 * 1024 * 1024)))
    except (OSError, ValueError, TypeError):
        return Temperatures()


def acpi_wmi(query):
    values = []
    for row in query(r"root\WMI", "MSAcpi_ThermalZoneTemperature", ("CurrentTemperature",)):
        try:
            values.append(temperature(float(row["CurrentTemperature"]) / 10 - 273.15))
        except (KeyError, TypeError, ValueError):
            continue
    return Temperatures(cpu=maximum(values))


def linux_temperatures(*, acpi=False):
    values = {"cpu": [], "gpu": []}
    if psutil is not None and hasattr(psutil, "sensors_temperatures"):
        try:
            readings = psutil.sensors_temperatures()
        except (OSError, psutil.Error):
            readings = {}
        for name, sensors in readings.items():
            if (name.lower() == "acpitz") != acpi:
                continue
            for sensor in sensors:
                kind = category(name + " " + str(sensor.label or ""))
                if kind:
                    values[kind].append(temperature(sensor.current))
    return Temperatures(maximum(values["cpu"]), maximum(values["gpu"]))


class Sensors:
    """Ordered providers, filling missing CPU/GPU readings independently."""

    def __init__(self, web_url=None, providers=None, *, clock=time.monotonic):
        self.clock = clock
        self.cim = None
        self.acpi_last = None
        self.acpi_same = 0
        self.acpi_varied = False
        self.retry_after = {}
        self.closed = False
        if providers is not None:
            self.providers = [(str(i), provider) for i, provider in enumerate(providers)]
        elif os.name == "nt":
            self.cim = CimReader()
            self.providers = [("web", lambda: libre_web(web_url or "http://127.0.0.1:8085/data.json")),
                              ("libre", lambda: libre_wmi(self.cim.read)),
                              ("acpi", lambda: acpi_wmi(self.cim.read))]
        else:
            self.providers = [("web", lambda: libre_web(web_url))] if web_url else []
            self.providers.append(("linux", linux_temperatures))
            self.providers.append(("acpi", lambda: linux_temperatures(acpi=True)))

    def __call__(self):
        if self.closed:
            return Temperatures()
        cpu = gpu = None
        for name, provider in self.providers:
            if self.clock() < self.retry_after.get(name, 0):
                continue
            if name == "acpi" and cpu is not None:
                continue  # ACPI can only supply the missing CPU reading.
            try:
                reading = provider()
                next_cpu, next_gpu = temperature(reading.cpu), temperature(reading.gpu)
            except Exception:
                next_cpu = next_gpu = None
            if name == "acpi" and next_cpu is not None:
                if self.acpi_last is not None and next_cpu != self.acpi_last:
                    self.acpi_varied = True
                self.acpi_same = self.acpi_same + 1 if next_cpu == self.acpi_last else 1
                self.acpi_last = next_cpu
                if self.acpi_same >= 3:
                    self.acpi_varied = False
                    next_cpu = None
                elif not self.acpi_varied:
                    # A zone cannot establish a plausible temperature until it changes.
                    continue
            if next_cpu is None and next_gpu is None:
                self.retry_after[name] = self.clock() + 600
                continue
            if cpu is None:
                cpu = next_cpu
            if gpu is None:
                gpu = next_gpu
            if cpu is not None and gpu is not None:
                break
        return Temperatures(cpu, gpu)

    def close(self):
        self.closed = True
        if self.cim is not None:
            self.cim.close()


def power_status():
    if os.name == "nt":
        class SystemPowerStatus(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("battery_flag", ctypes.c_ubyte),
                        ("percent", ctypes.c_ubyte), ("system_status", ctypes.c_ubyte),
                        ("life_time", ctypes.c_ulong), ("full_life_time", ctypes.c_ulong)]

        status = SystemPowerStatus()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return Power(None)
        return Power(bool(status.ac) if status.ac in (0, 1) else None,
                     status.percent if status.percent <= 100 and not status.battery_flag & 128 else None)
    if psutil is not None and hasattr(psutil, "sensors_battery"):
        try:
            battery = psutil.sensors_battery()
            if battery is not None:
                return Power(battery.power_plugged, battery.percent)
        except (OSError, psutil.Error):
            pass
    # Linux without psutil (and server/desktop systems without a battery).
    batteries, supplies = [], []
    for supply in Path("/sys/class/power_supply").glob("*"):
        kind = None
        try:
            kind = (supply / "type").read_text().strip()
            if kind == "Battery":
                batteries.append(float((supply / "capacity").read_text()))
            elif (supply / "online").exists():
                supplies.append((supply / "online").read_text().strip() == "1")
        except (OSError, ValueError):
            if kind == "Battery":
                batteries.append(None)
    percent = min((value for value in batteries if value is not None), default=None)
    return Power(any(supplies) if supplies else (None if batteries else True), percent)


@dataclass(frozen=True)
class ThermalState:
    cpu_c: float | None
    gpu_c: float | None
    processes: int
    throttle: str
    ac_power: bool | None
    battery_percent: float | None
    age_s: float = 0

    @property
    def paused(self):
        return self.throttle in THERMAL_PAUSES

    def payload(self):
        return dict(cpu_c=self.cpu_c, gpu_c=self.gpu_c, processes=self.processes,
                    throttle=self.throttle, ac_power=self.ac_power, battery_percent=self.battery_percent,
                    age_s=self.age_s)


class ThermalPolicy:
    """Median-filtered temperatures, hard latches and a reversible process budget."""

    def __init__(self, processes, gpu=False, config=None, *, clock=time.monotonic):
        config = config or {}
        require(type(processes) is int and processes >= 1, "invalid process budget")
        self.maximum = processes
        self.gpu_expected = gpu
        self.gpu_seen = False
        self.clock = clock
        self.thresholds = {}
        for device, default_soft, default_hard in (("cpu", 85, 92), ("gpu", 80, 87)):
            soft = config.get(f"{device}_soft_c", default_soft)
            hard = config.get(f"{device}_hard_c", default_hard)
            require(all(type(value) in (int, float) and math.isfinite(value)
                        for value in (soft, hard)), "invalid thermal thresholds")
            resume = config.get(f"{device}_resume_c", min(75, soft - 5))
            require(type(resume) in (int, float) and math.isfinite(resume)
                    and 0 < resume < soft < hard <= 200 and soft > 10,
                    "invalid thermal thresholds")
            self.thresholds[device] = (soft, hard, resume)
        # Lowest charge at which work goes on without mains power; null: pause at once.
        self.battery_min = config.get("battery_min_percent", 50)
        require(self.battery_min is None or (type(self.battery_min) in (int, float)
                                             and 30 <= self.battery_min <= 95),
                "invalid battery_min_percent")
        self.on_battery_ok = True
        self.history = {device: deque(maxlen=3) for device in self.thresholds}
        self.hard_latched = set()
        self.cool_since = None
        self.state = ThermalState(None, None, max(1, processes // 2), "battery_pause", None, None)
        self.sampled = False

    def update(self, readings, power):
        now = self.clock()
        filtered = {}
        for device, history in self.history.items():
            reading = temperature(getattr(readings, device))
            if reading is None:
                filtered[device] = None
            else:
                history.append(reading)
                filtered[device] = statistics.median(history)
        self.gpu_seen |= filtered["gpu"] is not None
        missing = (filtered["cpu"] is None or
                   ((self.gpu_expected or self.gpu_seen) and filtered["gpu"] is None))
        hot = False
        cool = not missing
        for device, value in filtered.items():
            soft, hard, resume = self.thresholds[device]
            if value is None:
                continue
            if value >= hard:
                self.hard_latched.add(device)
            elif value < resume:
                self.hard_latched.discard(device)
            hot |= value >= soft
            cool &= value < soft - 10
        # A lost sensor cannot clear a hard-temperature latch.
        percent = power.percent
        if type(percent) not in (int, float) or not math.isfinite(percent) or not 0 <= percent <= 100:
            percent = None
        ac = power.ac if type(power.ac) is bool else None
        battery_pause = ac is not True or (percent is not None and percent < 30)
        if ac is not False or percent is None:
            self.on_battery_ok = True
        elif self.battery_min is not None:
            # After a pause the charge must rise 5 points before work resumes on battery.
            self.on_battery_ok = percent >= self.battery_min + (0 if self.on_battery_ok else 5)
            battery_pause = not self.on_battery_ok
        limit = self.state.processes if self.sampled else self.maximum
        if missing:
            limit = min(limit, max(1, self.maximum // 2))
        if hot:
            limit = max(1, limit - 1)
        if cool and not self.hard_latched and not battery_pause and limit < self.maximum:
            if self.cool_since is None:
                self.cool_since = now
            elif now - self.cool_since >= 300:
                limit += 1
                self.cool_since = now
        else:
            self.cool_since = None
        if self.hard_latched and battery_pause:
            throttle = "thermal_battery_pause"
        elif self.hard_latched:
            throttle = "thermal_pause"
        elif battery_pause:
            throttle = "battery_pause"
        elif missing:
            throttle = "no_sensor"
        elif hot or limit < self.maximum:
            throttle = "throttled"
        else:
            throttle = "normal"
        self.sampled = True
        self.state = ThermalState(filtered["cpu"], filtered["gpu"], limit, throttle,
                                  ac, percent)
        return self.state


class ThermalMonitor:
    """Read sensors on a separate thread so WMI cannot delay job heartbeats."""

    def __init__(self, policy, sensors, power=power_status, *, interval=10, warn=None):
        self.policy = policy
        self.sensors = sensors
        self.power = power
        self.interval = interval
        self.warn = warn or (lambda message: None)
        self.warned = False
        self.stop = threading.Event()
        self.thread = None
        self.sample_time = None

    @property
    def state(self):
        state = self.policy.state
        age = max(0, self.policy.clock() - self.sample_time) if self.sample_time is not None else 0
        if age > 60:
            if not self.warned:
                self.warned = True
                self.warn("WARNING temperature data stale; reduced process budget")
            return replace(state, cpu_c=None, gpu_c=None, age_s=age,
                           processes=min(state.processes, max(1, self.policy.maximum // 2)),
                           throttle=state.throttle if state.paused else "no_sensor")
        return replace(state, age_s=age)

    def sample(self):
        if self.stop.is_set():
            return self.state
        try:
            readings = self.sensors()
        except Exception:
            readings = Temperatures()
        if not isinstance(readings, Temperatures):
            readings = Temperatures()
        try:
            power = self.power()
        except Exception:
            power = Power(None)
        if not isinstance(power, Power):
            power = Power(None)
        if self.state.age_s > 60:
            self.policy.state = self.state
            self.policy.cool_since = None
        state = self.policy.update(readings, power)
        self.sample_time = self.policy.clock()
        missing = (state.cpu_c is None or
                   ((self.policy.gpu_expected or self.policy.gpu_seen) and state.gpu_c is None))
        if missing and not self.warned:
            self.warn("WARNING temperature sensor unavailable; reduced process budget")
            self.warned = True
        return state

    def _poll(self):
        deadline = time.monotonic() + self.interval
        while not self.stop.wait(max(0, deadline - time.monotonic())):
            self.sample()
            deadline = max(deadline + self.interval, time.monotonic())

    def start(self):
        require(not self.stop.is_set(), "thermal monitor already closed")
        if self.thread is not None:
            return
        self.sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        if hasattr(self.sensors, "close"):
            self.sensors.close()
