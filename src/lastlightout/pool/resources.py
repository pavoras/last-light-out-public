"""Memory containment and optional process-tree and host disk accounting."""

import ctypes
import datetime
import os
import signal
import subprocess
import time
import uuid
from pathlib import Path

from .protocol import read_json, write_json

try:
    import psutil
except ImportError:
    psutil = None

CREATE_SUSPENDED = 0x00000004
AMPLIFICATION_FLOOR = 64_000_000


def disk_write_bytes(raw, pipe_bytes=0, *, includes_pipes=None):
    if raw is None:
        return None
    if includes_pipes is None:
        includes_pipes = os.name == "nt"
    return max(0, raw - pipe_bytes) if includes_pipes else raw


def write_amplification(writes, output_bytes):
    return None if writes is None else writes / max(AMPLIFICATION_FLOOR, output_bytes)


def available_ram():
    return _ram(total=False)


def total_ram():
    """Physical RAM of the host in bytes."""
    return _ram(total=True)


def _ram(total):
    if psutil is not None:
        memory = psutil.virtual_memory()
        return memory.total if total else memory.available
    if os.name == "nt":
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total_phys", "avail_phys", "total_page", "avail_page",
                 "total_virtual", "avail_virtual", "avail_extended_virtual")]

        info = MemoryStatus()
        info.length = ctypes.sizeof(info)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            raise OSError("cannot measure available RAM")
        return info.total_phys if total else info.avail_phys
    return os.sysconf("SC_PHYS_PAGES" if total else "SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def available_cores():
    """CPU IDs available to this worker, respecting its existing affinity."""
    if os.name == "nt":
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(process_mask),
                                             ctypes.byref(system_mask)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [cpu for cpu in range(process_mask.value.bit_length()) if process_mask.value & (1 << cpu)]
    return sorted(os.sched_getaffinity(0))


class WindowsJob:
    """Kernel-enforced aggregate committed memory limit and process-tree cleanup."""

    def __init__(self, process, memory_bytes):
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [("per_process_time", ctypes.c_longlong),
                        ("per_job_time", ctypes.c_longlong), ("flags", wintypes.DWORD),
                        ("min_working_set", ctypes.c_size_t), ("max_working_set", ctypes.c_size_t),
                        ("active_process_limit", wintypes.DWORD), ("affinity", ctypes.c_size_t),
                        ("priority_class", wintypes.DWORD), ("scheduling_class", wintypes.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("basic", BasicLimits), ("io", IoCounters),
                        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

        class BasicAccounting(ctypes.Structure):
            _fields_ = [(name, ctypes.c_longlong) for name in
                        ("total_user", "total_kernel", "period_user", "period_kernel")] + [
                        (name, wintypes.DWORD) for name in
                        ("page_faults", "total_processes", "active_processes", "terminated")]

        class Accounting(ctypes.Structure):
            _fields_ = [("basic", BasicAccounting), ("io", IoCounters)]

        self.accounting = Accounting
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.limits = ExtendedLimits()
        self.limits.basic.flags = 0x200 | 0x2000  # JOB_MEMORY | KILL_ON_JOB_CLOSE
        self.limits.job_memory = memory_bytes
        self.suspended = set()
        try:
            self._set_limits()
            if process is not None and not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def _set_limits(self):
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(self.limits),
                                                   ctypes.sizeof(self.limits)):
            raise ctypes.WinError(ctypes.get_last_error())

    def set_cores(self, cores):
        # Job-level affinity applies to existing members and newly created children.
        self.limits.basic.flags |= 0x10  # JOB_OBJECT_LIMIT_AFFINITY
        self.limits.basic.affinity = sum(1 << cpu for cpu in cores)
        self._set_limits()

    def _pids(self):
        capacity = 16
        while True:
            data = ctypes.create_string_buffer(8 + capacity * ctypes.sizeof(ctypes.c_size_t))
            if self.kernel.QueryInformationJobObject(self.handle, 3, data, len(data), None):
                count = ctypes.c_uint32.from_buffer(data, 4).value
                return set((ctypes.c_size_t * count).from_buffer(data, 8))
            if ctypes.get_last_error() not in (122, 234):  # insufficient buffer / more data
                raise ctypes.WinError(ctypes.get_last_error())
            capacity *= 2

    def _suspend_or_resume(self, pid, suspend):
        from ctypes import wintypes
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                               ctypes.POINTER(wintypes.BOOL)]
        self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        # SUSPEND_RESUME | QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        handle = self.kernel.OpenProcess(0x0800 | 0x1000 | 0x100000, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if pid in self._pids():
                raise ctypes.WinError(error)
            return
        try:
            member = wintypes.BOOL()
            if not self.kernel.IsProcessInJob(handle, self.handle, ctypes.byref(member)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not member.value or self.kernel.WaitForSingleObject(handle, 0) == 0:
                return
            # The same native suspension primitive used by psutil on Windows.
            ntdll = ctypes.WinDLL("ntdll")
            operation = ntdll.NtSuspendProcess if suspend else ntdll.NtResumeProcess
            operation.argtypes = [wintypes.HANDLE]
            operation.restype = ctypes.c_long
            status = operation(handle)
            if status < 0 and self.kernel.WaitForSingleObject(handle, 0) != 0:
                raise OSError(f"process suspension operation failed (NTSTATUS {status & 0xffffffff:#x})")
        finally:
            self.kernel.CloseHandle(handle)

    def suspend(self):
        # Recheck membership after each batch, since a child may have been
        # created while another member was being suspended.
        self.suspended.intersection_update(self._pids())
        while pending := self._pids() - self.suspended:
            for pid in pending:
                self._suspend_or_resume(pid, True)
                self.suspended.add(pid)

    def start(self, pid):
        """Release the primary thread only after containment and affinity are set."""
        self._suspend_or_resume(pid, False)

    def resume(self):
        for pid in self.suspended & self._pids():
            self._suspend_or_resume(pid, False)
        self.suspended.clear()

    def written(self):
        info = self.accounting()
        if not self.kernel.QueryInformationJobObject(self.handle, 8, ctypes.byref(info),
                                                     ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return info.io.write_bytes

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def launch_job_process(args, cwd, env, job):
    if job is not None:
        from .windows_process import create_suspended
        return create_suspended(args, cwd, env, job.handle)
    return subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True)


class JobControl:
    """Limit simultaneous CPU work and suspend/resume a contained job tree."""

    def __init__(self, process, windows_job, cores):
        self.process = process
        self.windows_job = windows_job
        self.cores = cores
        self.limit = None
        self.suspended = False

    def active(self):
        if self.process.poll() is None:
            return True
        if self.windows_job is not None:
            return bool(self.windows_job._pids())
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    def set_limit(self, processes):
        if processes == self.limit:
            return
        cores = self.cores[:processes]
        if self.windows_job is not None:
            self.windows_job.set_cores(cores)
        else:
            # The subprocess starts a dedicated process group. Children inherit
            # affinity, and existing group members receive the changed mask.
            for path in Path("/proc").iterdir():
                if path.name.isdigit():
                    pid = int(path.name)
                    try:
                        if os.getpgid(pid) == self.process.pid:
                            os.sched_setaffinity(pid, cores)
                    except ProcessLookupError:
                        continue
        self.limit = processes

    def suspend(self):
        if self.windows_job is not None:
            self.windows_job.suspend()
        else:
            try:
                os.killpg(self.process.pid, signal.SIGSTOP)
            except ProcessLookupError:
                pass
        self.suspended = True

    def resume(self):
        if not self.suspended:
            return
        if self.windows_job is not None:
            self.windows_job.resume()
        else:
            try:
                os.killpg(self.process.pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        self.suspended = False


class ProcessMeter:
    def __init__(self, pid):
        self.root = None
        if psutil is not None:
            try:
                self.root = psutil.Process(pid)
            except psutil.Error:
                pass
        self.writes = {}

    def sample(self):
        if self.root is None:
            return None, None
        memory = 0
        try:
            processes = [self.root, *self.root.children(recursive=True)]
        except psutil.Error:
            processes = []
        for process in processes:
            try:
                key = (process.pid, process.create_time())
                memory += process.memory_info().rss
                self.writes[key] = process.io_counters().write_bytes
            except psutil.Error:
                continue
        return sum(self.writes.values()), memory


class HostWrites:
    """Daily host disk write delta, checkpointed only on change every ten minutes."""

    def __init__(self, state_path):
        self.path = Path(state_path)
        self.state = read_json(self.path) if self.path.exists() else None
        self.persisted = dict(self.state) if self.state is not None else None
        self.saved = time.monotonic()

    def sample(self):
        try:
            counters = psutil.disk_io_counters() if psutil is not None else None
        except Exception:
            counters = None
        if counters is None:
            return None
        now = counters.write_bytes
        day = datetime.date.today().isoformat()
        if self.state is None or self.state["date"] != day:
            self.state = {"date": day, "last": now, "total": 0}
        else:
            self.state["total"] += now - self.state["last"] if now >= self.state["last"] else now
            self.state["last"] = now
        if self.state != self.persisted and (self.persisted is None or time.monotonic() - self.saved >= 600):
            temporary = self.path.with_name(".writes-" + uuid.uuid4().hex)
            try:
                write_json(temporary, self.state)
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)
            self.saved = time.monotonic()
            self.persisted = dict(self.state)
        return self.state["total"]


def kill_process(process, job):
    if job is not None:
        job.close()
    elif os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()
    process.wait()
    if hasattr(process, "close"):
        process.close()
