"""Run a tool engine in the plugin's Python environment and follow it live.

The tools (class from polygons, building footprints) run outside QGIS's
own Python, in the plugin's environment: their packages (shapely,
geopandas, numba...) must never be imported into QGIS, where other
versions of the same libraries may already be loaded. ``run_tool`` starts
the program with Qt's QProcess (no shell), passes every line it prints to
a callback while it runs, and stops it, with the processes it started,
as soon as the caller asks.
"""
import logging
import os
import signal
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence

from qgis.PyQt.QtCore import QProcess

from . import proc
from .compat import scoped_enum

_LOG = logging.getLogger(__name__)
_MERGED = scoped_enum(QProcess, "ProcessChannelMode", "MergedChannels")
_PGREP_CANDIDATES = ("/usr/bin/pgrep", "/bin/pgrep")


class ToolCancelled(Exception):
    """The caller asked to stop; the program and its children were ended."""


def tool_environment(python_path: Optional[str] = None) -> Dict[str, str]:
    """Environment of a tool process: QGIS's Python variables removed (they
    point another interpreter at QGIS's packages) and unbuffered output, so
    progress lines arrive while the program runs. ``python_path`` (a folder
    of the plugin holding a package to run with ``-m``) becomes the only
    entry of PYTHONPATH."""
    from .venv_manager import _get_clean_env_for_venv
    env = _get_clean_env_for_venv(proxy=False)          # a tool downloads nothing
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    if python_path:
        env["PYTHONPATH"] = str(python_path)
    return env


def _children_from_proc(pid: int) -> List[int]:
    """Direct children of ``pid`` read from /proc (Linux), for systems
    without pgrep (a sandboxed QGIS, for example)."""
    children = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return children
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="ascii", errors="replace") as handle:
                text = handle.read()
        except OSError:
            continue
        # "pid (name) state ppid ...": the name may hold spaces and brackets.
        fields = text[text.rfind(")") + 1:].split()
        if len(fields) >= 2 and fields[1].isdigit() and int(fields[1]) == int(pid):
            children.append(int(entry))
    return children


def _child_pids(pid: int) -> List[int]:
    """Direct children of ``pid`` on Linux / macOS (empty when unknown)."""
    pgrep = next((path for path in _PGREP_CANDIDATES if os.path.isfile(path)), None)
    if pgrep is None:
        return _children_from_proc(pid)
    try:
        result = proc.run([pgrep, "-P", str(int(pid))], timeout=10)
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return []
    children = []
    for token in result.stdout.split():
        if token.isdigit():
            children.append(int(token))
    return children


def _descendants(pid: int, depth: int = 0) -> List[int]:
    """Every process started below ``pid``, deepest first."""
    if depth > 8:
        return []
    found = []
    for child in _child_pids(pid):
        found.extend(_descendants(child, depth + 1))
        found.append(child)
    return found


def kill_tree(process: QProcess) -> None:
    """End ``process`` and the processes it started.

    The footprint engine runs worker processes; ending only the parent
    would leave them computing, with gigabytes of memory, after Cancel.
    """
    if not proc._running(process):
        return
    pid = int(process.processId())
    if sys.platform == "win32":
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                                "System32", "taskkill.exe")
        if pid and os.path.isfile(taskkill):
            try:
                proc.run([taskkill, "/PID", str(pid), "/T", "/F"], timeout=30)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
    elif pid:
        # The list is made while the parent lives (its children are handed
        # to another process when it dies), and the parent is ended first,
        # so that it cannot start new workers while the old ones are ended.
        children = _descendants(pid)
        for target in [pid] + children:
            try:
                os.kill(target, signal.SIGKILL)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
    proc._stop(process)


NOT_TIED = (
    "The tool's process could not be tied to QGIS: if QGIS closes abruptly while the tool "
    "runs, its processes can keep running. End them in the Task Manager in that case.")
GATE_WAIT_S = 120.0


def run_tool(
    cmd: Sequence[str],
    on_line: Callable[[str], None],
    cancelled: Optional[Callable[[], bool]] = None,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    poll_ms: int = 200,
    warn: Optional[Callable[[str], None]] = None,
) -> int:
    """Run ``cmd`` to its end and return its exit code.

    Each line of its output (standard output and error together, decoded
    as UTF-8) goes to ``on_line`` as soon as it is printed. ``cancelled``
    is checked every ``poll_ms``: when it returns True the program and its
    children are ended and ``ToolCancelled`` is raised. Raises
    FileNotFoundError when the program cannot be started. Safe to call
    from a worker thread (Processing): the QProcess lives in this call.

    On Windows the program and every process it starts end with QGIS, even
    when QGIS crashes (utils/process_job.py). A Python program starts only
    once its process is in the job (the gate); when it cannot be put there,
    ``warn`` (else ``on_line``) gets NOT_TIED and the program runs as before.
    """
    from .process_job import GATE_MARK, end_with_this_process, gated

    cancelled = cancelled or (lambda: False)
    warn = warn or on_line
    through_gate = gated(cmd)
    started = through_gate or list(cmd)
    process = proc._prepare(started, env if env is not None else tool_environment(), cwd)
    process.setProcessChannelMode(_MERGED)
    proc._start(process, cmd)
    first = int(process.processId())
    job = end_with_this_process(first)
    pending = b""

    def drain():
        nonlocal pending
        pending += bytes(process.readAllStandardOutput())
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            on_line(line.decode("utf-8", errors="replace").rstrip("\r"))

    def open_gate():
        """Wait for the gate to say its process id, put that process in the
        job too, then let the program start."""
        nonlocal pending
        deadline = time.monotonic() + GATE_WAIT_S
        gate = None
        while gate is None:
            if cancelled():
                kill_tree(process)
                raise ToolCancelled()
            process.waitForReadyRead(poll_ms)
            pending += bytes(process.readAllStandardOutput())
            while gate is None and b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                text = line.decode("utf-8", errors="replace").rstrip("\r")
                if text.startswith(GATE_MARK) and text[len(GATE_MARK):].strip().isdigit():
                    gate = int(text[len(GATE_MARK):].strip())
                else:
                    on_line(text)
            if gate is None and not proc._running(process):
                return              # the interpreter stopped: its exit code says why
            if gate is None and time.monotonic() > deadline:
                kill_tree(process)
                raise FileNotFoundError(
                    f"{cmd[0]} started but did not answer within {GATE_WAIT_S:.0f} s")
        tied = job.active and (gate == first or job.add(gate))
        if not tied:
            warn(NOT_TIED)
        process.write(b"go\n")
        process.waitForBytesWritten(5000)
        process.closeWriteChannel()

    try:
        if through_gate:
            open_gate()
        elif sys.platform == "win32" and not job.active:
            warn(NOT_TIED)
        while True:
            if cancelled():
                kill_tree(process)
                raise ToolCancelled()
            process.waitForReadyRead(poll_ms)
            drain()
            if not proc._running(process):
                process.waitForFinished(1000)
                drain()
                break
    except BaseException:
        kill_tree(process)
        raise
    finally:
        # The tool has ended: anything it left running ends with the job.
        job.close()
    if pending.strip():
        on_line(pending.decode("utf-8", errors="replace").strip())
    return proc._returncode(process)
