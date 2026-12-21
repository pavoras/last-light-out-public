"""Pull worker, progress console, checkout and execution of approved jobs."""

import importlib.metadata
import json
import logging
import logging.handlers
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .cache import prepare_cache
from .inputs import InputDataError
from .protocol import (ERROR_SUMMARY, APIError, Client, PoolError, canonical, digest, hash_file, identifier,
                       inventory, read_json, require, validate_job, validate_manifest,
                       validate_progress, validate_resources, plain_path)
from .resources import (HostWrites, JobControl, ProcessMeter, WindowsJob,
                        available_cores, available_ram, disk_write_bytes, kill_process, psutil,
                        total_ram,
                        launch_job_process, write_amplification)
from .thermal import Sensors, ThermalMonitor, ThermalPolicy

# Entries that can take over finished per-file outputs of an earlier failed attempt of the
# same job on this worker (the worker passes the old staging directory as "resume").
RESUMABLE_ENTRIES = {"fetch_reduce"}
RESUMABLE_MAX = 16
# Entries whose requires.ram_gb/threads are a minimum: the worker grants such a job the RAM
# and cores it can currently offer (never less than declared). The job sizes its concurrency
# from the grant, passed as memory_bytes/threads; the job object enforces the granted memory
# and the affinity mask the granted cores (both still lowered by thermal throttling).
ELASTIC_ENTRIES = {"fetch_reduce"}
# Host reserve for an elastic grant (the grant is fixed at job start and may be held for the
# whole job, also through a thermal pause): at least ELASTIC_RESERVE_GB, at least
# ELASTIC_RESERVE_FRACTION of physical RAM; ram_reserve_gb still applies when larger.
ELASTIC_RESERVE_GB = 2.0
ELASTIC_RESERVE_FRACTION = 0.2
# A failed attempt of an elastic entry counts as a memory failure when its reason names a
# memory error or the worker's memory cap, or when the child died without its one-line
# summary (an allocation failure inside Arrow can abort the process). The next attempt on
# this worker then gets the count and halves its parallel reductions per failure.
MEMORY_FAILURE = re.compile(r"MemoryError|memory cap exceeded|^entry point failed$")

GB = 1_000_000_000
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMBA_NUM_THREADS")

class PauseExpired(PoolError):
    pass


def actual_versions():
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pyarrow", "numba"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def verify_environment(lock_path, expected=None):
    lock_hash = hash_file(lock_path)
    if expected is not None:
        require(lock_hash == expected, "environment lock hash differs")
    versions = actual_versions()
    require(read_json(lock_path) == versions, "installed versions do not match environment lock")
    return lock_hash, {key: value or "not-installed" for key, value in versions.items()}


def cpu_flags():
    if os.name == "nt":
        import ctypes
        features = {3: "mmx", 6: "sse", 10: "sse2", 13: "sse3", 36: "ssse3",
                    37: "sse4_1", 38: "sse4_2", 39: "avx", 40: "avx2", 41: "avx512f"}
        return [name for index, name in features.items()
                if ctypes.windll.kernel32.IsProcessorFeaturePresent(index)]
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                return sorted(line.split(":", 1)[1].split())
    except OSError:
        pass
    return [platform.machine()]


def checkout(clone, commit):
    def git(*args):
        return subprocess.run(["git", "-C", str(clone), *args], check=True,
                              capture_output=True, text=True, timeout=60).stdout.strip()

    require(Path(git("rev-parse", "--show-toplevel")).resolve() == clone.resolve(),
            "clone must be a git worktree root")
    require(not git("status", "--porcelain", "--untracked-files=all"), "worker clone is dirty")
    git("fetch", "--prune", "origin", "+refs/heads/main:refs/remotes/origin/main")
    git("merge-base", "--is-ancestor", commit, "origin/main")
    git("checkout", "--detach", "--quiet", commit)
    require(git("rev-parse", "HEAD") == commit, "checkout differs from job commit")


class Console:
    def __init__(self, worker, log_path, max_bytes, backups):
        self.worker = worker
        self.length = 0
        self.lock = threading.RLock()
        self.log = logging.getLogger("pool." + worker)
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self.handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self.handler)

    def clear(self):
        with self.lock:
            if self.length:
                print("\r" + " " * self.length + "\r", end="", flush=True)
                self.length = 0

    def line(self, message):
        with self.lock:
            self.clear()
            print(message, flush=True)
            self.log.info(message)

    def status(self, job, progress=None, thermal=None):
        message = f"{self.worker} | {job}"
        if progress:
            p = progress
            message += (f" | step {p['step']}/{p['steps']} {p['name']} {p['percent']:.0f}%"
                        f" | {p['rate']:.1f}/s | ETA step {p['eta_step']:.0f}s"
                        f" / job {p['eta_job']:.0f}s")
        if thermal is not None:
            cpu = f"{thermal.cpu_c:.1f}C" if thermal.cpu_c is not None else "?"
            gpu = f"{thermal.gpu_c:.1f}C" if thermal.gpu_c is not None else "?"
            power = "AC" if thermal.ac_power is True else "battery" if thermal.ac_power is False else "?"
            if thermal.battery_percent is not None:
                power += f" {thermal.battery_percent:.0f}%"
            message += (f" | CPU {cpu} GPU {gpu} | {thermal.throttle} "
                        f"procs={thermal.processes} | {power} | sensor age {thermal.age_s:.0f}s")
        with self.lock:
            print("\r" + message.ljust(self.length), end="", flush=True)
            self.length = len(message)

    def close(self):
        self.clear()
        self.log.removeHandler(self.handler)
        self.handler.close()


class Heartbeats:
    def __init__(self, client, attempt, lease_s, telemetry):
        self.client = client
        self.attempt = attempt
        self.interval = min(30, lease_s / 3)
        self.progress = None
        self.telemetry = telemetry
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.lost = threading.Event()
        self.thread = threading.Thread(target=self._send, daemon=True)

    def _send(self):
        while not self.stop.is_set():
            try:
                self.client.request("heartbeat", {"attempt": self.attempt,
                                                  "progress": self.progress, **self.telemetry()},
                                    timeout=min(10, self.interval))
            except APIError:
                self.lost.set()
                return
            except Exception:
                # The server decides expiry. A transient failure is retried.
                pass
            self.wake.wait(self.interval)
            self.wake.clear()

    def notify(self):
        self.wake.set()

    def check(self):
        require(not self.lost.is_set() and self.thread.is_alive(), "lease lost or heartbeat stopped")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.wake.set()
        self.thread.join()


class Worker:
    def __init__(self, config, *, thermal=None):
        self.config = config
        self.name = identifier(config["worker"])
        self.client = Client(config["url"], config["token"], self.name)
        self.clone = Path(config["clone"]).resolve()
        self.storage = Path(config["storage"]).resolve()
        self.cache = Path(config["cache"]).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.state = Path(config["state_dir"]).resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        require(config.get("log_max_bytes", 1_000_000) > 0
                and config.get("log_backups", 2) >= 1, "log rotation must be bounded")
        self.console = Console(self.name, self.state / "worker.log",
                               config.get("log_max_bytes", 1_000_000),
                               config.get("log_backups", 2))
        self.host = HostWrites(self.state / "host-writes.json")
        self.daily_cap = config.get("daily_write_cap_bytes", 50 * GB)
        self.amplification_cap = config.get("write_amplification_cap", 3)
        require(self.daily_cap > 0 and self.amplification_cap > 0, "write caps must be positive")
        require(config.get("ram_reserve_gb", 0.5) > 0, "free RAM reserve must be positive")
        self.paused = False
        self.pause_reason = None
        self.prelaunch_failures = 0
        self.prelaunch_failures_max = config.get("prelaunch_failures_max", 3)
        self.prelaunch_backoff_s = config.get("prelaunch_backoff_s", 5)
        self.max_pause_s = config.get("max_pause_s", 7200)
        require(type(self.prelaunch_failures_max) is int and self.prelaunch_failures_max >= 1
                and self.prelaunch_backoff_s > 0 and self.max_pause_s > 0, "invalid worker retry policy")
        self.retry_at = 0
        self.pending_release = None
        self.memory_failures = {}  # job_id -> memory failures of its attempts on this worker
        self.resumable = {}       # job_id -> staging directory of its last failed attempt
        self.resume_dir = None
        self.attempt_launched = False
        self.last_job_writes = None
        self.warned_host = psutil is None
        self.lock_hash, self.versions = verify_environment(config["env_lock"])
        self.capabilities = dict(config["capabilities"], env_lock=self.lock_hash)
        validate_resources(self.capabilities)
        require(self.capabilities["platform"] == ("windows-x86" if os.name == "nt" else "kaggle-linux"),
                "configured platform does not match host")
        if psutil is None:
            self.console.line("WARNING psutil unavailable; disk write accounting skipped")
        self.cores = available_cores()
        thermal_config = config.get("thermal", {})
        self.thermal = thermal or ThermalMonitor(
            ThermalPolicy(min(len(self.cores), self.capabilities["threads"]),
                          self.capabilities["gpu"], thermal_config),
            Sensors(thermal_config.get("libre_web_url")), warn=self.console.line)

    def telemetry(self, state=None):
        state = state or self.thermal.state
        return {"paused": self.paused or state.paused, "thermal": state.payload(),
                "pause_reason": self.pause_reason if self.paused else state.throttle if state.paused else None}

    def current_capabilities(self):
        cap = dict(self.capabilities)
        cap["ram_gb"] = min(cap["ram_gb"], max(0, available_ram() / GB -
                                              self.config.get("ram_reserve_gb", 0.5)))
        stage = self.storage / "staging" / self.name
        stage.mkdir(parents=True, exist_ok=True)
        cap["disk_gb"] = min(cap["disk_gb"], shutil.disk_usage(self.cache).free / GB,
                             shutil.disk_usage(stage).free / GB)
        cap["threads"] = min(cap["threads"], self.thermal.state.processes, len(self.cores))
        return cap

    def grant(self, spec):
        """(memory cap in bytes, CPU threads) for a job about to start: what it declares, or
        for an elastic entry what this worker can offer now (free RAM minus the elastic host
        reserve, within capabilities.ram_gb; configured threads within the available cores).
        An elastic grant below the declared minimum refuses the start."""
        memory = int(spec["requires"]["ram_gb"] * GB)
        offer = self.current_capabilities()
        require(memory <= offer["ram_gb"] * GB, "insufficient free RAM")
        threads = spec["requires"]["threads"]
        if spec["entry"] in ELASTIC_ENTRIES:
            reserve = max(ELASTIC_RESERVE_GB * GB, ELASTIC_RESERVE_FRACTION * total_ram(),
                          self.config.get("ram_reserve_gb", 0.5) * GB)
            elastic = int(min(self.capabilities["ram_gb"] * GB, available_ram() - reserve))
            # Below the declared minimum the job is not started (released before launch,
            # no attempt consumed).
            require(elastic >= memory, "insufficient free RAM for an elastic grant")
            memory = elastic
            threads = max(threads, min(self.capabilities["threads"], len(self.cores)))
        return memory, threads

    def pause(self, reason):
        if not self.paused:
            self.console.line(f"ALARM worker paused: {reason}")
        self.paused = True
        self.pause_reason = reason

    def check_daily(self):
        total = self.host.sample()
        if total is None and not self.warned_host:
            self.console.line("WARNING host disk write counters unavailable")
            self.warned_host = True
        if total is not None and total > self.daily_cap:
            self.pause("daily host write cap exceeded")
        return total

    def report_end(self, attempt, reason, release):
        body = {"attempt": attempt, "error": reason[:500]}
        for retry in range(3):
            try:
                self.client.request("release" if release else "fail", body, timeout=10)
                return
            except APIError:
                return
            except Exception:
                if retry < 2:
                    time.sleep(1)
                elif release:
                    self.pending_release = body

    def wait_for_thermal(self, spec, heartbeat):
        """Hold claimed work before launch without ending its lease."""
        if not self.thermal.state.paused:
            return
        self.console.line(f"{self.name} {spec['job_id']} thermal step: paused "
                          f"({self.thermal.state.throttle})")
        heartbeat.notify()
        started = time.monotonic()
        while self.thermal.state.paused:
            heartbeat.check()
            if time.monotonic() - started >= self.max_pause_s:
                raise PauseExpired("maximum thermal pause exceeded")
            require(not self.paused, "write cap exceeded")
            self.check_daily()
            time.sleep(1)
        self.console.line(f"{self.name} {spec['job_id']} thermal step: resumed")
        heartbeat.notify()

    def _execute(self, spec, output, heartbeat):
        self.wait_for_thermal(spec, heartbeat)
        memory, threads = self.grant(spec)
        if spec["entry"] in ELASTIC_ENTRIES:
            self.console.line(f"{self.name} {spec['job_id']} grant: {memory / GB:.1f} GB, "
                              f"{threads} threads")
        root = self.clone / "src"
        # Before the first pool commit, the synthetic demo can use the installed
        # runner. All other jobs must execute the runner in the checked-out commit.
        if self.config.get("bootstrap_selftest") and spec["entry"] == "selftest":
            root = Path(__file__).resolve().parents[2]
        runner = root / "lastlightout" / "pool" / "entrypoints.py"
        require(runner.is_file(), "approved commit has no pool entry point runner")
        self.versions["runner_sha256"] = hash_file(runner)
        pythonpath = os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH"))))
        env = dict(os.environ, PYTHONPATH=pythonpath, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
        env.update(dict.fromkeys(THREAD_ENV, "1"))
        request = {"entry": spec["entry"], "args": spec["args"], "output": str(output),
                   "cache_root": str(self.cache), "data": spec.get("data"), "memory_bytes": memory,
                   "threads": threads}
        if spec["entry"] in RESUMABLE_ENTRIES and self.resume_dir is not None:
            request["resume"] = str(self.resume_dir)
        if spec["entry"] in ELASTIC_ENTRIES:
            request["memory_failures"] = self.memory_failures.get(spec["job_id"], 0)
        child_error = []
        process = None
        job = None
        meter = None
        writes = None
        pipe_bytes = [0, 0]
        readers = []
        stop_readers = threading.Event()

        def measured_writes():
            raw, rss = meter.sample()
            if job is not None and psutil is not None:
                raw = job.written()
            return disk_write_bytes(raw, sum(pipe_bytes)), rss

        try:
            if os.name == "nt":
                job = WindowsJob(None, memory)
            process = launch_job_process([sys.executable, "-B", "-P", "-u", "-m",
                                          "lastlightout.pool.entrypoints"], self.clone, env, job)
            control = JobControl(process, job, self.cores)
            control.set_limit(min(threads, self.thermal.state.processes))
            meter = ProcessMeter(process.pid)
            events = queue.Queue(maxsize=256)

            def read_progress():
                for line in process.stdout:
                    pipe_bytes[0] += len(line)
                    try:
                        event = json.loads(line)
                        if (isinstance(event, dict) and event.keys() == {"error"}
                                and isinstance(event["error"], str)
                                and ERROR_SUMMARY.fullmatch(event["error"])):
                            child_error[:] = [event["error"]]
                            continue
                        validate_progress(event)
                    except (ValueError, TypeError, KeyError):
                        continue
                    # Preserve finished steps; bound the queue even for noisy jobs.
                    while not stop_readers.is_set():
                        try:
                            events.put(event, timeout=0.25)
                            break
                        except queue.Full:
                            continue

            def read_stderr():
                while chunk := os.read(process.stderr.fileno(), 8192):
                    pipe_bytes[1] += len(chunk)

            reader = threading.Thread(target=read_progress, daemon=True)
            error_reader = threading.Thread(target=read_stderr, daemon=True)
            readers = [reader, error_reader]
            for thread in readers:
                thread.start()
            if job is not None:
                job.start(process.pid)
            process.stdin.write(canonical(request))
            process.stdin.close()
            self.attempt_launched = True
            start = time.monotonic()
            refresh = start
            pause_started = None
            paused_seconds = 0.0
            last_thermal = None
            finished_steps = set()
            while control.active() or any(thread.is_alive() for thread in readers) or not events.empty():
                now = time.monotonic()
                heartbeat.check()
                state = self.thermal.state
                if control.active():
                    if state.paused and not control.suspended:
                        pause_started = time.monotonic()
                        self.console.line(f"{self.name} {spec['job_id']} thermal step: paused "
                                          f"({state.throttle})")
                    if state.paused:
                        control.suspend()  # Also stop members created during the suspension.
                        if time.monotonic() - pause_started >= self.max_pause_s:
                            raise PauseExpired("maximum thermal pause exceeded")
                    control.set_limit(min(threads, state.processes))
                    if not state.paused and control.suspended:
                        control.resume()
                        paused_seconds += time.monotonic() - pause_started
                        pause_started = None
                        self.console.line(f"{self.name} {spec['job_id']} thermal step: resumed")
                thermal_key = (state.throttle, state.processes)
                if thermal_key != last_thermal:
                    heartbeat.notify()
                    last_thermal = thermal_key
                active = (pause_started if pause_started is not None else time.monotonic()) - start - paused_seconds
                require(active <= spec["timeout_s"], "job timeout")
                try:
                    event = events.get(timeout=0.25)
                    heartbeat.progress = event
                    if event["percent"] == 100 and event["step"] not in finished_steps:
                        finished_steps.add(event["step"])
                        self.console.line(f"{self.name} {spec['job_id']} step "
                                          f"{event['step']}/{event['steps']} {event['name']} finished")
                except queue.Empty:
                    pass
                if now >= refresh:
                    writes, rss = measured_writes()
                    if rss is not None:
                        require(rss <= memory, "process tree memory cap exceeded")
                    self.check_daily()
                    if writes is not None and writes > spec["expected_write_bytes"]:
                        self.pause("job write budget exceeded")
                    require(not self.paused, "write cap exceeded")
                    refresh = now + 3
            code = process.wait()
            for thread in readers:
                thread.join(timeout=3)
            require(code == 0, "entry point failed" + (f": {child_error[0]}" if child_error else ""))
            measured, _ = measured_writes()
            return measured
        finally:
            raw = None
            try:
                if meter is not None:
                    raw, _ = meter.sample()
                    if job is not None and psutil is not None:
                        raw = job.written()
            except Exception:
                pass
            finally:
                stop_readers.set()
                if process is not None:
                    kill_process(process, job)
                elif job is not None:
                    job.close()
                for thread in readers:
                    thread.join(timeout=3)
                self.last_job_writes = disk_write_bytes(raw, sum(pipe_bytes))
                if process is not None:
                    process.stdin.close()
                    process.stdout.close()
                    process.stderr.close()

    def run_attempt(self, claim, lease_s):
        spec, attempt = claim["job"], claim["attempt_id"]
        self.last_job_writes = None
        self.attempt_launched = False
        identifier(attempt)
        output = self.storage / "staging" / self.name / attempt
        self.resume_dir = self.resumable.pop(spec.get("job_id"), None)
        with Heartbeats(self.client, attempt, lease_s, self.telemetry) as heartbeat:
            done = threading.Event()

            def refresh():
                while not done.is_set():
                    progress = heartbeat.progress
                    self.console.status(spec["job_id"] if progress else spec["job_id"] + " preparing",
                                        progress, self.thermal.state)
                    done.wait(3)

            display = threading.Thread(target=refresh, daemon=True)
            display.start()
            try:
                validate_job(spec, {spec["commit"]})
                require(digest(spec) == claim["job_digest"], "job digest mismatch")
                self.wait_for_thermal(spec, heartbeat)
                checkout(self.clone, spec["commit"])
                verify_environment(self.config["env_lock"], spec["requires"]["env_lock"])
                self.wait_for_thermal(spec, heartbeat)
                prepare_cache(self.storage, self.cache, spec.get("data"))
                self.check_daily()
                heartbeat.check()
                require(not self.paused, "worker paused")
                plain_path(output.parent)
                output.mkdir()
                writes = self._execute(spec, output, heartbeat)
                files = inventory(output)
                for name in files:
                    with open(output / name, "r+b") as stream:
                        stream.flush()
                        os.fsync(stream.fileno())
                output_bytes = sum(item["size"] for item in files.values())
                amplification = write_amplification(writes, output_bytes)
                total = self.check_daily()
                if amplification is not None and amplification > self.amplification_cap:
                    self.pause("write amplification exceeded")
                if writes is not None and writes > spec["expected_write_bytes"]:
                    self.pause("job write budget exceeded")
                manifest = {"attempt_id": attempt, "job_digest": digest(spec), "files": files,
                            "versions": self.versions, "cpu_flags": cpu_flags(),
                            "writes": {"bytes": writes, "amplification": amplification,
                                       "host_daily_bytes": total}}
                validate_manifest(spec, attempt, manifest)
                self.client.request("submit", manifest,
                                    timeout=self.config.get("submit_timeout_s", 3600))
                self.prelaunch_failures = 0
                done.set()
                display.join()
                self.console.line(f"{self.name} {spec['job_id']} done "
                                  f"writes={writes} amplification={amplification} host_daily_bytes={total}")
                try:
                    require(output.resolve().parent == output.parent.resolve(),
                            "staging cleanup outside worker directory")
                    plain_path(output)
                    shutil.rmtree(output)
                except (OSError, PoolError):
                    self.console.line("WARNING accepted staging cleanup failed")
                return True
            except Exception as error:
                reason = str(error) if isinstance(error, PoolError) and not isinstance(error, APIError) else type(error).__name__
                try:
                    total = self.check_daily()
                except Exception:
                    total = None
                data_types = (InputDataError,)
                loader = sys.modules.get("lastlightout.f3")
                if loader is not None:
                    data_types += (getattr(loader, "DataError", InputDataError),
                                   getattr(loader, "HoldoutViolation", InputDataError))
                data_failure = isinstance(error, data_types)
                release = isinstance(error, PauseExpired) or (not self.attempt_launched and not data_failure)
                if release:
                    self.prelaunch_failures += 1
                    self.retry_at = time.monotonic() + min(60, self.prelaunch_backoff_s *
                                                           2 ** min(6, self.prelaunch_failures - 1))
                    if self.prelaunch_failures >= self.prelaunch_failures_max:
                        self.pause(f"{self.prelaunch_failures} consecutive released attempts: {reason}"[:500])
                outcome = "released" if release else "failed"
                self.console.line(f"{self.name} {spec['job_id']} {outcome}: {reason} "
                                  f"writes={self.last_job_writes} host_daily_bytes={total}")
                self.report_end(attempt, reason, release)
                if (self.attempt_launched and spec.get("entry") in ELASTIC_ENTRIES
                        and MEMORY_FAILURE.search(reason)):
                    job_id = spec["job_id"]
                    self.memory_failures[job_id] = self.memory_failures.pop(job_id, 0) + 1
                    while len(self.memory_failures) > RESUMABLE_MAX:
                        self.memory_failures.pop(next(iter(self.memory_failures)))
                if (self.attempt_launched and spec.get("entry") in RESUMABLE_ENTRIES
                        and output.is_dir()):
                    self.resumable[spec["job_id"]] = output
                    while len(self.resumable) > RESUMABLE_MAX:
                        self.resumable.pop(next(iter(self.resumable)))
                return False
            finally:
                done.set()
                display.join()
                old, self.resume_dir = self.resume_dir, None
                if old is not None and old != output:
                    if self.attempt_launched:
                        self._remove_staging(old)   # its finished files were taken over
                    else:
                        self.resumable.setdefault(spec["job_id"], old)

    def _remove_staging(self, directory):
        """Remove an earlier attempt's staging directory of this worker (best effort)."""
        try:
            require(directory.parent.resolve() == (self.storage / "staging" / self.name).resolve(),
                    "staging cleanup outside worker directory")
            plain_path(directory)
            shutil.rmtree(directory)
        except (OSError, PoolError):
            pass

    def run(self, once=False, duration_s=None):
        started = time.monotonic()
        lease_s = None
        last_heartbeat = 0
        last_thermal_key = None
        idle_thermal_pause = False
        active_attempt = None
        try:
            self.thermal.start()
            while duration_s is None or time.monotonic() - started < duration_s:
                try:
                    if lease_s is None:
                        lease_s = self.client.request("register", self.capabilities)["lease_s"]
                        last_thermal_key = None
                    if self.pending_release is not None:
                        try:
                            self.client.request("release", self.pending_release)
                        except APIError:
                            pass  # The attempt is no longer current.
                        self.pending_release = None
                    self.check_daily()
                    state = self.thermal.state
                    telemetry = self.telemetry(state)
                    thermal_key = (telemetry["paused"], telemetry["pause_reason"], state.throttle, state.processes)
                    if time.monotonic() - last_heartbeat >= 30 or last_thermal_key != thermal_key:
                        self.client.request("heartbeat", telemetry)
                        last_heartbeat = time.monotonic()
                        last_thermal_key = thermal_key
                    if state.paused != idle_thermal_pause:
                        transition = f"paused ({state.throttle})" if state.paused else "resumed"
                        self.console.line(f"{self.name} thermal step: {transition}")
                        idle_thermal_pause = state.paused
                    if self.paused:
                        self.console.status("paused", thermal=state)
                        if once:
                            return 1
                    elif state.paused:
                        self.console.status("paused", thermal=state)
                    elif time.monotonic() < self.retry_at:
                        self.console.status("retry backoff", thermal=state)
                    else:
                        claim = self.client.request("claim", {"capabilities": self.current_capabilities()})
                        if claim["job"] is not None:
                            active_attempt = claim["attempt_id"]
                            success = self.run_attempt(claim, lease_s)
                            active_attempt = None
                            last_thermal_key = None
                            if once:
                                return 0 if success and not self.paused else 1
                            continue
                        self.console.status("idle", thermal=state)
                        if once:
                            return 0
                except Exception:
                    self.console.status("coordinator unavailable", thermal=self.thermal.state)
                    if once:
                        return 1
                    lease_s = None
                time.sleep(3)
            return 0
        except KeyboardInterrupt:
            if active_attempt is not None:
                # The execution finally has already terminated the job tree.
                self.report_end(active_attempt, "worker interrupted", True)
            return 130
        finally:
            try:
                try:
                    self.check_daily()
                except Exception:
                    pass
                if lease_s is not None:
                    try:
                        self.client.request("heartbeat", self.telemetry(), timeout=3)
                    except Exception:
                        pass
            finally:
                self.thermal.close()
                self.console.close()
