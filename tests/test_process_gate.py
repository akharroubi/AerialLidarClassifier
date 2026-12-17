"""The gate of the tool processes (utils/process_job.py): a Python tool starts
only once its process is in the job, so a process it starts at once is in the
job too.

The review of c06a801 showed the opening this closes: the program was put in
the job after it had started, and a child it made before that moment outlived
the run. Windows only, as the job objects.
"""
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
# The Python that runs the tests; through a launcher (a virtual environment)
# as the plugin's own environment does on Windows.
PYTHON = sys.executable

# A tool that starts a child at its first instruction, says its pid and
# waits: the child is what escaped the job before the gate.
TOOL = ("import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print('CHILD', child.pid, flush=True)\n"
        "time.sleep(120)\n")


def _alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                         text=True).stdout
    return str(pid) in out


def _wait_gone(pids, seconds=20.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not any(_alive(pid) for pid in pids):
            return True
        time.sleep(0.3)
    return False


def _start_gated(cmd):
    gated = job_module.gated(cmd)
    assert gated is not None and gated[1] == "-I"
    assert gated[0] in (cmd[0], job_module.base_interpreter(cmd[0]))
    process = subprocess.Popen(gated, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    job = job_module.end_with_this_process(process.pid)
    assert job.active
    line = process.stdout.readline().strip()
    assert line.startswith(job_module.GATE_MARK), line
    gate = int(line[len(job_module.GATE_MARK):])
    if gate != process.pid:
        assert job.add(gate)                 # the interpreter behind a launcher
    return process, job, gate


def test_the_tool_waits_for_the_gate_and_its_children_end_with_the_job():
    process, job, gate = _start_gated([PYTHON, "-c", TOOL])
    try:
        time.sleep(1.0)
        # Nothing of the tool has run yet: no child line, the gate still waits.
        assert process.poll() is None
        process.stdin.write("go\n")
        process.stdin.flush()
        line = process.stdout.readline().split()
        assert line[0] == "CHILD"
        child = int(line[1])
        assert _alive(child)
    finally:
        job.close()                          # QGIS ends: the job ends what is in it
    assert _wait_gone([process.pid, gate, child]), "a process of the tool outlived the job"


def test_without_go_the_tool_never_starts(tmp_path):
    marker = tmp_path / "ran.txt"
    tool = f"open({str(marker)!r}, 'w').write('ran')"
    process, job, _gate = _start_gated([PYTHON, "-c", tool])
    try:
        process.stdin.close()                # the caller is gone before "go"
        assert process.wait(timeout=30) == job_module.GATE_CLOSED
        assert not marker.exists()
    finally:
        job.close()


def test_the_exit_code_and_output_of_the_tool_pass_through():
    process, job, _gate = _start_gated(
        [PYTHON, "-c", "print('hello from the tool', flush=True); raise SystemExit(7)"])
    try:
        out, _err = process.communicate("go\n", timeout=60)
        assert "hello from the tool" in out
        assert process.returncode == 7
    finally:
        job.close()


def test_only_python_on_windows_goes_through_the_gate():
    assert job_module.gated([r"C:\tools\roofer.exe", "--version"]) is None
    assert job_module.gated([]) is None
    assert job_module.gated([r"C:\env\Scripts\python.exe", "x.py"])[:5] == [
        r"C:\env\Scripts\python.exe", "-I", "-B", "-c", job_module.GATE_CODE]
