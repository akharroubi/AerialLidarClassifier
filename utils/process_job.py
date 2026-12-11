"""Processes that end with QGIS (Windows).

A tool runs in a process of its own, which may start processes of its own.
If QGIS ends abruptly (a crash, or the Task Manager), nothing would stop
them: they would keep the GPU, the memory and the output files. On Windows
each tool process is put in a job object whose only handle is held by QGIS
and which ends every process in it when that handle is closed. The system
closes it when QGIS ends, however it ends. Processes started by the tool
belong to the job too.

No Qt here, so the module can be tested in plain Python.
"""
import logging
import sys

_LOG = logging.getLogger(__name__)

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001


class ProcessJob:
    """The job of one tool process; ``close()`` ends what is left in it."""

    def __init__(self, handle=None):
        self._handle = handle

    @property
    def active(self) -> bool:
        return self._handle is not None

    def close(self) -> None:
        if self._handle is None:
            return
        handle, self._handle = self._handle, None
        try:
            import ctypes
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    def __del__(self):
        self.close()


def end_with_this_process(pid: int) -> ProcessJob:
    """Put process ``pid`` in a job that ends with this process. Returns an
    inactive job where that is not possible (not Windows, no rights): the
    tool then runs as before."""
    if sys.platform != "win32" or not pid:
        return ProcessJob()
    try:
        import ctypes
        from ctypes import wintypes

        class _Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _Io(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", _Io),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                                     ctypes.c_void_p, wintypes.DWORD)
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObject")
        info = _Extended()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                                ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            raise OSError(error, "SetInformationJobObject")
        process = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(pid))
        if not process:
            error = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            raise OSError(error, "OpenProcess")
        try:
            if not kernel32.AssignProcessToJobObject(job, process):
                error = ctypes.get_last_error()
                kernel32.CloseHandle(job)
                raise OSError(error, "AssignProcessToJobObject")
        finally:
            kernel32.CloseHandle(process)
        return ProcessJob(job)
    except Exception:
        _LOG.debug("The tool process could not be tied to QGIS", exc_info=True)
        return ProcessJob()
