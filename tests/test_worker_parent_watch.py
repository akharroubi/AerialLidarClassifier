"""The workers of the two new tools end when QGIS is gone (Linux, macOS).

On Windows QGIS ties its tool processes to a job object (utils/process_job.py).
On Linux and macOS each worker watches its parent process instead: started as
a script by QGIS, it starts the watcher before any work. The watcher itself is
not run here (no process is ended): only that it is started, and when.
"""
import importlib.util
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"alc_{name}_watch_test",
                                                  ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def started(monkeypatch):
    """Names of the threads the code under test starts (none is really started)."""
    names = []

    class Recorder:
        def __init__(self, target=None, name=None, daemon=None, **_):
            self.name = name

        def start(self):
            names.append(self.name)

    monkeypatch.setattr(threading, "Thread", Recorder)
    return names


@pytest.mark.parametrize("worker", ["woodleaf_worker", "forest_worker"])
@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_started_as_a_script_the_worker_watches_qgis_before_any_work(
        worker, platform, started, monkeypatch, capsys):
    module = _load(worker)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "argv", [f"{worker}.py"])   # no job: stops at the usage line
    assert module.main() == 1
    assert started == ["end-with-qgis"]
    assert "Usage" in capsys.readouterr().out


@pytest.mark.parametrize("worker", ["woodleaf_worker", "forest_worker"])
def test_on_windows_the_job_object_does_it_and_no_watcher_starts(
        worker, started, monkeypatch, capsys):
    module = _load(worker)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", [f"{worker}.py"])
    assert module.main() == 1
    assert started == []


@pytest.mark.parametrize("worker", ["woodleaf_worker", "forest_worker"])
def test_called_from_python_with_its_arguments_it_starts_no_watcher(
        worker, started, monkeypatch, capsys):
    module = _load(worker)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "argv", ["pytest"])
    assert module.main(["unknown"]) == 1
    assert started == []
