"""Windows suspended process creation with atomic Job Object membership.

The job-list creation attribute closes the gap between creating a suspended
process and associating it with a kill-on-close job. Only the three child pipe
handles are inherited.
"""

import ctypes
import os
import subprocess


class WindowsProcess:
    def __init__(self, handle, pid, args, stdin, stdout, stderr):
        self._handle = handle
        self.pid = pid
        self.args = args
        self.stdin, self.stdout, self.stderr = stdin, stdout, stderr
        self.returncode = None

    def poll(self):
        import _winapi
        if self.returncode is None and _winapi.WaitForSingleObject(self._handle, 0) == 0:
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
        return self.returncode

    def wait(self, timeout=None):
        import _winapi
        if self.returncode is None:
            milliseconds = _winapi.INFINITE if timeout is None else int(timeout * 1000)
            if _winapi.WaitForSingleObject(self._handle, milliseconds) != 0:
                raise subprocess.TimeoutExpired(self.args, timeout)
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
        return self.returncode

    def kill(self):
        import _winapi
        if self.poll() is None:
            _winapi.TerminateProcess(self._handle, 1)

    def close(self):
        import _winapi
        if self._handle is not None:
            _winapi.CloseHandle(self._handle)
            self._handle = None


def create_suspended(args, cwd, env, job_handle):
    """Create the process inside the existing job, or leave no process behind."""
    import _winapi
    import msvcrt
    from ctypes import wintypes

    class StartupInfo(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD),
                    ("reserved", wintypes.LPWSTR), ("desktop", wintypes.LPWSTR),
                    ("title", wintypes.LPWSTR)] + [
                    (name, wintypes.DWORD) for name in
                    ("x", "y", "xsize", "ysize", "xchars", "ychars", "fill", "flags")] + [
                    ("show", wintypes.WORD), ("reserved2_size", wintypes.WORD),
                    ("reserved2", ctypes.c_void_p), ("stdin", wintypes.HANDLE),
                    ("stdout", wintypes.HANDLE), ("stderr", wintypes.HANDLE)]

    class StartupInfoEx(ctypes.Structure):
        _fields_ = [("startup", StartupInfo), ("attributes", ctypes.c_void_p)]

    class ProcessInfo(ctypes.Structure):
        _fields_ = [("process", wintypes.HANDLE), ("thread", wintypes.HANDLE),
                    ("pid", wintypes.DWORD), ("tid", wintypes.DWORD)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)]
    kernel.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    kernel.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    kernel.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
        wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(StartupInfoEx),
        ctypes.POINTER(ProcessInfo)]

    def checked(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    size = ctypes.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attributes = ctypes.create_string_buffer(size.value)
    checked(kernel.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)))
    info = ProcessInfo()
    fds = set()
    streams = []
    completed = False
    try:
        child_fds, parent_fds = [], []
        for stdin in (True, False, False):
            read_fd, write_fd = os.pipe()
            fds.update((read_fd, write_fd))
            child, parent = (read_fd, write_fd) if stdin else (write_fd, read_fd)
            child_fds.append(child)
            parent_fds.append(parent)
        handles = (wintypes.HANDLE * 3)(*(msvcrt.get_osfhandle(fd) for fd in child_fds))
        for handle in handles:
            os.set_handle_inheritable(handle, True)
        jobs = (wintypes.HANDLE * 1)(job_handle)
        # PROC_THREAD_ATTRIBUTE_HANDLE_LIST and PROC_THREAD_ATTRIBUTE_JOB_LIST.
        for attribute, value in ((0x00020002, handles), (0x0002000D, jobs)):
            checked(kernel.UpdateProcThreadAttribute(attributes, 0, attribute, value,
                                                     ctypes.sizeof(value), None, None))
        startup = StartupInfoEx()
        startup.startup.cb = ctypes.sizeof(startup)
        startup.startup.flags = 0x100  # STARTF_USESTDHANDLES
        startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = handles
        startup.attributes = ctypes.addressof(attributes)
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
        environment = ctypes.create_unicode_buffer(
            "\0".join(f"{key}={value}" for key, value in sorted(env.items(), key=lambda item: item[0].upper()))
            + "\0\0")
        flags = 0x4 | 0x80000 | 0x400 | 0x08000000  # suspended, extended startup, Unicode, no window
        checked(kernel.CreateProcessW(args[0], command, None, None, True, flags,
                                      environment, str(cwd), ctypes.byref(startup), ctypes.byref(info)))
        for fd, mode in zip(parent_fds, ("wb", "rb", "rb")):
            streams.append(os.fdopen(fd, mode))
            fds.remove(fd)
        process = WindowsProcess(info.process, info.pid, args, *streams)
        completed = True
        return process
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)
        for fd in fds:
            os.close(fd)
        if info.thread:
            _winapi.CloseHandle(info.thread)
        if not completed:
            for stream in streams:
                stream.close()
            if info.process:
                try:
                    _winapi.TerminateProcess(info.process, 1)
                    _winapi.WaitForSingleObject(info.process, _winapi.INFINITE)
                finally:
                    _winapi.CloseHandle(info.process)
