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
import os
import sys

_LOG = logging.getLogger(__name__)

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001

# The gate. A process is tied to the job only after it has started, and
# what it starts in between is not in the job. So a Python tool is not
# started directly: an interpreter first runs this code, which says its
# process id (GATE_MARK) and waits for one line "go" on its standard input.
# The caller puts that process in the job, then sends "go". Only then is the
# tool started, as a child of the gate: it and everything it starts are in
# the job from their first instruction. Any other line, or the end of the
# input (the caller is gone), ends the gate with GATE_CLOSED and nothing
# starts.
#
# The gate runs in the base interpreter of a virtual environment, not in the
# environment's python.exe. On Windows that python.exe is a launcher: it
# starts the real interpreter as a process of its own and puts it in a job
# of its own at once. When the launcher does that before QGIS has tied the
# launcher, Windows refuses to move the interpreter into QGIS's job
# (access denied), and a crash of QGIS would leave the tool running. The
# base interpreter is the process QGIS starts, so the gate is the first
# process and nothing can start before it is tied. Where no base interpreter
# is found the gate runs behind the launcher as before, and an interpreter
# that cannot join the job gets an empty job of its own (ProcessJob.add).
GATE_MARK = "ALC-GATE "
GATE_CLOSED = 86
GATE_CODE = (
    "import os,subprocess,sys;"
    f"print('{GATE_MARK}%d'%os.getpid(),flush=True);"
    "go=sys.stdin.readline().strip()=='go';"
    f"go or sys.exit({GATE_CLOSED});"
    "sys.exit(subprocess.Popen(sys.argv[1:],stdin=subprocess.DEVNULL,"
    "creationflags=0x08000000).wait())")


def _is_python_exe(path) -> bool:
    name = os.path.basename(str(path)).lower()
    return name.startswith("python") and name.endswith(".exe")


def base_interpreter(python) -> str:
    """The interpreter behind a virtual environment's ``python`` (Windows),
    read from the environment's pyvenv.cfg: its ``executable`` entry, else
    python.exe in its ``home`` folder. None when ``python`` is not in a
    virtual environment or that interpreter is not on disk."""
    exe = os.path.abspath(str(python))
    scripts = os.path.dirname(exe)
    config = None
    for candidate in (os.path.join(os.path.dirname(scripts), "pyvenv.cfg"),
                      os.path.join(scripts, "pyvenv.cfg")):
        if os.path.isfile(candidate):
            config = candidate
            break
    if config is None:
        return None
    values = {}
    try:
        with open(config, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                key, sep, value = line.partition("=")
                if sep:
                    values[key.strip().lower()] = value.strip()
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return None
    candidates = []
    if values.get("executable"):
        candidates.append(values["executable"])
    if values.get("home"):
        candidates.append(os.path.join(values["home"], "python.exe"))
    for candidate in candidates:
        if (_is_python_exe(candidate) and os.path.isfile(candidate)
                and os.path.normcase(os.path.abspath(candidate)) != os.path.normcase(exe)):
            return candidate
    return None


def gated(cmd) -> list:
    """``cmd`` started through the gate (Windows, a Python interpreter), or
    None when it is not (other systems: the Forest and wood and leaf workers
    watch their parent; a program that is not Python is tied as it starts).
    The gate runs in the base interpreter of ``cmd[0]``'s virtual environment
    when there is one, else in ``cmd[0]`` itself."""
    if sys.platform != "win32" or not cmd or not _is_python_exe(cmd[0]):
        return None
    gate_python = base_interpreter(cmd[0]) or str(cmd[0])
    return [gate_python, "-I", "-B", "-c", GATE_CODE] + [str(part) for part in cmd]


def _kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                                 ctypes.c_void_p, wintypes.DWORD)
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    return kernel32


def _assign(kernel32, job, pid: int) -> None:
    """Put process ``pid`` in ``job``; raises OSError when it cannot."""
    import ctypes
    process = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(pid))
    if not process:
        raise OSError(ctypes.get_last_error(), "OpenProcess")
    try:
        if not kernel32.AssignProcessToJobObject(job, process):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject")
    finally:
        kernel32.CloseHandle(process)


def _job_for(pid: int):
    """A new job that ends its processes when its last handle closes, with
    process ``pid`` in it. Returns the handle; raises OSError when the job
    cannot be made or the process cannot be put in it."""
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

    kernel32 = _kernel32()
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
    try:
        _assign(kernel32, job, pid)
    except OSError:
        kernel32.CloseHandle(job)
        raise
    return job


class ProcessJob:
    """The job of one tool process; ``close()`` ends what is left in it.

    It may hold more than one job object: a process that cannot join the
    first one gets one of its own (``add``). All end together."""

    def __init__(self, handle=None):
        self._handles = [handle] if handle is not None else []

    @property
    def active(self) -> bool:
        return bool(self._handles)

    def add(self, pid: int) -> bool:
        """Put one more process in the job (the gate behind a launcher).
        False when the job is not active or the process cannot be tied.

        A process that is already in a job of its own (the job a virtual
        environment's launcher puts its interpreter in) can join another job
        only when that job is empty or above its own. When it cannot join
        the first job it gets an empty job of its own, held and closed with
        this one, so it ends with QGIS all the same."""
        if not self._handles or not pid:
            return False
        try:
            _assign(_kernel32(), self._handles[0], pid)
            return True
        except Exception:
            _LOG.debug("Process %s did not join the tool's job; giving it a job of its own",
                       pid, exc_info=True)
        try:
            self._handles.append(_job_for(pid))
            return True
        except Exception:
            _LOG.warning("A tool process could not be tied to QGIS", exc_info=True)
            return False

    def close(self) -> None:
        handles, self._handles = self._handles, []
        if not handles:
            return
        try:
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            for handle in handles:
                kernel32.CloseHandle(handle)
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
        return ProcessJob(_job_for(pid))
    except Exception:
        _LOG.warning("The tool process could not be tied to QGIS", exc_info=True)
        return ProcessJob()
