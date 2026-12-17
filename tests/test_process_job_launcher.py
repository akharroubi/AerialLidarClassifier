"""Tool processes behind a virtual environment's launcher end with QGIS
(utils/process_job.py).

On Windows a virtual environment's python.exe is a launcher: it starts the
real interpreter as a process of its own and puts it in a job of its own.
When the launcher did that before QGIS had tied it, Windows refused to move
the interpreter into QGIS's job (access denied, "A tool process could not be
tied to QGIS" in the release runs), and a crash of QGIS left the tool and
what it started running. Each test below makes the launcher win that race
on purpose (it waits before tying), then ends QGIS's side and checks that
nothing of the tool is left. Windows only, as the job objects.
"""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from _load import load_plugin_module  # noqa: E402

job_module = load_plugin_module("utils.process_job")
BASE = getattr(sys, "_base_executable", None) or sys.executable
RACE_S = 0.5          # the launcher has started its interpreter well before this

# A tool that starts a child at once, says both pids and waits.
TOOL = ("import os, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print('TOOL', os.getpid(), child.pid, flush=True)\n"
        "time.sleep(120)\n")


@pytest.fixture(scope="module")
def venv_python(tmp_path_factory):
    """python.exe of a fresh virtual environment: a launcher, as in the
    plugin's own environments."""
    folder = tmp_path_factory.mktemp("venv") / "env"
    subprocess.run([BASE, "-m", "venv", "--without-pip", str(folder)], check=True,
                   capture_output=True, timeout=300)
    python = folder / "Scripts" / "python.exe"
    assert python.is_file()
    return str(python)


def _descendants(root: int) -> set:
    """Every process below ``root`` (Toolhelp snapshot)."""
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))
    kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    snapshot = kernel32.CreateToolhelp32Snapshot(2, 0)
    entry = Entry()
    entry.dwSize = ctypes.sizeof(Entry)
    parents = {}
    more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
    while more:
        parents[entry.th32ProcessID] = entry.th32ParentProcessID
        more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    kernel32.CloseHandle(snapshot)
    found, todo = set(), [root]
    while todo:
        pid = todo.pop()
        for child, parent in parents.items():
            if parent == pid and child != pid and child not in found:
                found.add(child)
                todo.append(child)
    return found


def _alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                         text=True).stdout
    return str(pid) in out


def _left(pids, seconds=20.0) -> list:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        left = [pid for pid in pids if _alive(pid)]
        if not left:
            return []
        time.sleep(0.3)
    return left


def _kill(pids):
    for pid in pids:
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)


def _write_cfg(folder: Path, text: str) -> str:
    scripts = folder / "Scripts"
    scripts.mkdir(parents=True)
    python = scripts / "python.exe"
    python.write_bytes(b"")
    (folder / "pyvenv.cfg").write_text(text, encoding="utf-8")
    return str(python)


def test_the_base_interpreter_is_read_from_pyvenv_cfg(tmp_path, venv_python):
    base = job_module.base_interpreter(venv_python)
    assert base and os.path.isfile(base)
    assert os.path.normcase(base) != os.path.normcase(venv_python)
    # The real interpreter, not another launcher: it runs and is not in a venv.
    out = subprocess.run([base, "-I", "-c", "import sys; print(sys.prefix == sys.base_prefix)"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    assert out == "True"

    real = tmp_path / "base"
    real.mkdir()
    (real / "python.exe").write_bytes(b"")
    # executable named and present
    python = _write_cfg(tmp_path / "a", f"home = {tmp_path}\nexecutable = {real / 'python.exe'}\n")
    assert job_module.base_interpreter(python) == str(real / "python.exe")
    # executable missing on disk: python.exe in home
    python = _write_cfg(tmp_path / "b", f"home = {real}\nexecutable = {tmp_path / 'gone.exe'}\n")
    assert job_module.base_interpreter(python) == os.path.join(str(real), "python.exe")
    # nothing usable: the launcher itself is used
    python = _write_cfg(tmp_path / "c", f"home = {tmp_path / 'nowhere'}\n")
    assert job_module.base_interpreter(python) is None
    assert job_module.gated([python, "x.py"])[0] == python
    # not a virtual environment
    assert job_module.base_interpreter(str(real / "python.exe")) is None


def test_the_gate_runs_in_the_base_interpreter_and_is_the_first_process(venv_python):
    cmd = job_module.gated([venv_python, "-c", TOOL])
    assert cmd[0] == job_module.base_interpreter(venv_python)
    assert cmd[5:] == [venv_python, "-c", TOOL]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    pids = {process.pid}
    job = None
    try:
        time.sleep(RACE_S)
        job = job_module.end_with_this_process(process.pid)
        assert job.active
        line = process.stdout.readline().strip()
        gate = int(line[len(job_module.GATE_MARK):])
        assert gate == process.pid, "the gate must be the process QGIS started"
        process.stdin.write("go\n")
        process.stdin.flush()
        words = process.stdout.readline().split()
        assert words[0] == "TOOL"
        pids |= {int(words[1]), int(words[2])} | _descendants(process.pid)
        assert len(pids) >= 4          # gate, launcher, interpreter, child (and its interpreter)
    finally:
        if job is not None:
            job.close()                    # QGIS ends
    left = _left(pids)
    _kill(left)
    assert not left, f"processes of the tool outlived the job: {left}"


def test_an_interpreter_already_in_the_launchers_job_gets_a_job_of_its_own(venv_python):
    # The gate behind the launcher, as where no base interpreter is found.
    cmd = [venv_python, "-I", "-B", "-c", job_module.GATE_CODE, venv_python, "-c", TOOL]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    pids = {process.pid}
    job = None
    try:
        time.sleep(RACE_S)
        job = job_module.end_with_this_process(process.pid)
        assert job.active
        line = process.stdout.readline().strip()
        gate = int(line[len(job_module.GATE_MARK):])
        assert gate != process.pid
        assert job.add(gate)
        assert len(job._handles) == 2, "the interpreter should have needed a job of its own"
        process.stdin.write("go\n")
        process.stdin.flush()
        words = process.stdout.readline().split()
        pids |= {gate, int(words[1]), int(words[2])} | _descendants(process.pid)
    finally:
        if job is not None:
            job.close()
    left = _left(pids)
    _kill(left)
    assert not left, f"processes of the tool outlived the job: {left}"


# A stand-in for QGIS: starts the tool through the plugin's gate, lets the
# launcher win the race, ties, says every pid, then waits to be killed.
QGIS = """
import subprocess, sys, time
sys.path.insert(0, sys.argv[1])
from _load import load_plugin_module
job_module = load_plugin_module("utils.process_job")
mode, venv_python, tool, race = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
cmd = job_module.gated([venv_python, "-c", tool])
if mode == "launcher":
    cmd = [venv_python] + cmd[1:]
process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
time.sleep(race)
job = job_module.end_with_this_process(process.pid)
gate = int(process.stdout.readline().strip().split()[-1])
tied = job.active and (gate == process.pid or job.add(gate))
process.stdin.write("go\\n")
process.stdin.flush()
words = process.stdout.readline().split()
print(tied, process.pid, gate, words[1], words[2], flush=True)
time.sleep(120)
"""


@pytest.mark.parametrize("mode", ["base", "launcher"])
def test_killing_qgis_ends_every_process_of_the_tool(venv_python, mode):
    qgis = subprocess.Popen([BASE, "-B", "-c", QGIS, str(TESTS), mode, venv_python, TOOL,
                             str(RACE_S)], stdout=subprocess.PIPE, text=True)
    pids = set()
    try:
        words = qgis.stdout.readline().split()
        assert words and words[0] == "True", f"not tied: {words}"
        pids = {int(word) for word in words[1:]} | _descendants(qgis.pid)
        assert all(_alive(pid) for pid in pids)
    finally:
        qgis.kill()                    # like a crash: no cleanup runs
        qgis.wait(timeout=30)
    left = _left(pids)
    _kill(left)
    assert not left, f"processes of the tool outlived QGIS: {left}"
