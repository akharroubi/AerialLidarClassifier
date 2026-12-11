"""Tool processes end with QGIS, even when QGIS is killed (utils/process_job.py).

A stand-in for QGIS starts a tool process that starts a child of its own,
ties the tool process to itself, and is then killed hard. The tool process
and its child must end too. Windows only: elsewhere the Forest worker
watches its parent itself.
"""
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")

TESTS = Path(__file__).resolve().parent
PYTHON = getattr(sys, "_base_executable", None) or sys.executable

TOOL = """
import subprocess, sys, time
child = subprocess.Popen([sys.argv[1], "-c", "import time; time.sleep(120)"])
print(child.pid, flush=True)
time.sleep(120)
"""

QGIS = """
import subprocess, sys, time
sys.path.insert(0, sys.argv[1])
from _load import load_plugin_module
job = load_plugin_module("utils.process_job")
tool = subprocess.Popen([sys.argv[2], "-c", sys.argv[3], sys.argv[2]], stdout=subprocess.PIPE, text=True)
bound = job.end_with_this_process(tool.pid)
grandchild = tool.stdout.readline().strip()
print(tool.pid, grandchild, bound.active, flush=True)
time.sleep(120)
"""


def _alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def _wait_gone(pids, seconds=15.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.3)
    return False


def test_killing_qgis_ends_the_tool_and_its_children():
    qgis = subprocess.Popen([PYTHON, "-B", "-c", QGIS, str(TESTS), PYTHON, TOOL],
                            stdout=subprocess.PIPE, text=True)
    try:
        tool, grandchild, active = qgis.stdout.readline().split()
        tool, grandchild = int(tool), int(grandchild)
        assert active == "True"
        assert _alive(tool) and _alive(grandchild)
    finally:
        qgis.kill()                                  # like a crash: no cleanup runs
        qgis.wait(timeout=30)
    assert _wait_gone([tool, grandchild]), "the tool or its child outlived QGIS"


def test_closing_the_job_after_a_run_ends_what_is_left():
    sys.path.insert(0, str(TESTS))
    from _load import load_plugin_module
    job_module = load_plugin_module("utils.process_job")
    tool = subprocess.Popen([PYTHON, "-c", "import time; time.sleep(120)"])
    try:
        job = job_module.end_with_this_process(tool.pid)
        assert job.active
        job.close()
        assert tool.wait(timeout=15) is not None
        assert not job.active
        job.close()                                  # twice is harmless
    finally:
        if tool.poll() is None:
            tool.kill()


def test_without_a_process_nothing_is_tied():
    sys.path.insert(0, str(TESTS))
    from _load import load_plugin_module
    job_module = load_plugin_module("utils.process_job")
    assert not job_module.end_with_this_process(0).active
    assert not job_module.end_with_this_process(2 ** 31 - 7).active
