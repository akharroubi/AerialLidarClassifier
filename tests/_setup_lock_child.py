"""A second QGIS for tests/qgis_setup_env_checks.py: runs the real Setup
worker (workers.deps_install_worker.DepsInstallWorker.run) in this process,
on the plugin folder of the environment variable
AERIAL_LIDAR_CLASSIFIER_CACHE_DIR (a temporary folder of the test).

    python _setup_lock_child.py <plugin parent> <plugin package> <mode> <outcome> <cuda>

Only the long step is a stand-in, so that the parent decides when it ends:

- mode "build": the step that builds the environment
  (venv_manager._create_venv_and_install) makes a small environment of
  empty files (an interpreter, torch and torchvision folders) and a file
  of its own in it;
- mode "complete": the step that adds spconv to an existing environment
  (venv_manager._install_spconv) puts a file of its own in it.

The step then says BUILDING and waits for "go" on the input. It ends by
checking that its file is still there (LOST when another process removed
the environment meanwhile); with outcome "ready" a build writes the
install marker of a ready environment, with "fail" it fails. "cancel" on
the input cancels the worker at any moment, as the Cancel button does.

Lines written: PROGRESS <percent> <text>, BUILDING <pid>, DONE <ok> <text>.
Nothing is downloaded: uv is said to be there, the model weights are not
fetched.
"""
import json
import os
import queue
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import QgsApplication  # noqa: E402

app = QgsApplication([], False)
app.initQgis()

parent, package, mode, outcome, cuda = sys.argv[1:6]
sys.path.insert(0, parent)

import importlib  # noqa: E402

venv = importlib.import_module(package + ".utils.venv_manager")
uv = importlib.import_module(package + ".utils.uv_manager")
worker_module = importlib.import_module(package + ".workers.deps_install_worker")

commands = queue.Queue()
worker = worker_module.DepsInstallWorker(cuda_enabled=cuda == "cuda")


def say(*words):
    print(" ".join(str(word) for word in words).replace("\n", " "), flush=True)


def read_input():
    for line in sys.stdin:
        line = line.strip()
        if line == "cancel":
            worker.cancel()
        commands.put(line)
    commands.put("eof")


threading.Thread(target=read_input, daemon=True).start()
OWN = Path(venv.VENV_DIR) / f"made_by_{os.getpid()}.txt"


def wait_for_go():
    """BUILDING, then wait for "go" (False when cancelled meanwhile)."""
    OWN.write_text(str(os.getpid()), encoding="utf-8")
    say("BUILDING", os.getpid())
    while True:
        command = commands.get()
        if command in ("go", "eof"):
            return True
        if command == "cancel":
            return False


def build(progress_callback=None, cancel_check=None, cuda_enabled=False):
    folder = Path(venv.VENV_DIR)
    python = Path(venv.get_venv_python_path(str(folder)))
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (folder / "pyvenv.cfg").write_text("home = .\n", encoding="utf-8")
    site = Path(venv.get_venv_site_packages(str(folder)))
    for name in ("torch", "torchvision"):
        (site / name).mkdir(parents=True, exist_ok=True)
    if not wait_for_go():
        return False, "Installation cancelled"
    if not OWN.is_file():
        return False, "LOST: the environment was removed while this process built it"
    if outcome != "ready":
        return False, "failed by the test"
    venv._write_install_marker(str(folder), extra={
        "cuda_mode": "cuda" if cuda_enabled else "cpu", "packages": ["torch", "torchvision"]})
    return True, "Virtual environment ready"


def add_spconv(*_args, **_kwargs):
    if not wait_for_go():
        return False, "Installation cancelled"
    if not OWN.is_file():
        return False, "LOST: the environment was removed while this process completed it"
    return False, "spconv stopped by the test"


venv._create_venv_and_install = build
venv._install_spconv = add_spconv
uv.uv_exists = lambda: True
uv.get_uv_path = lambda: "uv"
worker_module.DepsInstallWorker._download_weights = lambda self, message: message
worker.progress.connect(lambda percent, text: say("PROGRESS", percent, text))
worker.completed.connect(lambda ok, text: say("DONE", ok, text))
say("STARTED", os.getpid(), json.dumps({"venv": venv.VENV_DIR, "mode": mode}))
worker.run()
sys.stdout.flush()
os._exit(0)
