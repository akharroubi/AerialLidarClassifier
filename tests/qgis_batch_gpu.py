"""A Processing batch on the GPU, in a QGIS that has loaded no GPU library yet.

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4) on a machine with an NVIDIA GPU and the plugin's environment. Uses the
reference sample and the released weights of the Mobile mapping model, as
qgis_mls_gpu.py does.

QGIS runs the files of a batch one after the other in one thread. The first
file loads PyTorch and spconv, and spconv remembers the Python state of the
thread it was loaded in (core/native_libraries.py). Until 1.7.0 that was the
thread of the batch: its state was gone when the second file came, spconv
waited for a lock that its own thread held, and QGIS stopped answering.

The batch runs in a process of its own (this file with --child), because a
process that waits like that cannot say so. Checked here: both files end, in
the same thread, which loaded none of the libraries; both have the labels of a
direct inference, to the point, and the known agreement with the reference.
"""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
# (Before any module that loads ssl: QGIS 4 brings libraries of its own for it.)
from qgis.core import (QgsApplication, QgsProcessingAlgRunnerTask, QgsProcessingContext, QgsProcessingFeedback,  # noqa: E402
                       QgsProject)

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODES = {1: 2, 2: 3, 3: 5, 4: 6, 5: 200, 6: 201, 7: 202, 8: 14, 9: 1}
FIRST_LIMIT, NEXT_LIMIT = 300, 90       # seconds for the first file (it loads everything), and for the next


def child(work: Path) -> None:
    """The batch, as the batch window of Processing runs it: one task per
    file, the next one added when the one before is over."""
    import importlib
    import threading

    app = QgsApplication([], True)
    app.initQgis()
    sys.path[:] = [entry for entry in sys.path if entry not in ("", ".") and Path(entry).resolve() != ROOT]
    sys.path.insert(0, str(ROOT.parent))
    from unittest.mock import patch
    provider = importlib.import_module(ROOT.name + ".processing.provider").AerialLidarProvider()
    QgsApplication.processingRegistry().addProvider(provider)
    algorithms = importlib.import_module(ROOT.name + ".processing.classify_algorithm")
    manager = importlib.import_module(ROOT.name + ".utils.model_manager").ModelManager

    threads, loaders = [], {}

    class Watch:
        """Notes the thread that loads a library; finds nothing itself."""

        def find_spec(self, name, path=None, target=None):
            if name in ("torch", "spconv", "spconv.core_cc", "cumm.core_cc"):
                loaders.setdefault(name, threading.get_ident())
            return None

    sys.meta_path.insert(0, Watch())
    kind = type(QgsApplication.processingRegistry().algorithmById("aeriallidar:classify_point_cloud"))
    owner = next(cls for cls in kind.__mro__ if "processAlgorithm" in cls.__dict__)
    assert owner.__module__ == algorithms.__name__
    real = owner.processAlgorithm

    def process(self, parameters, context, feedback):
        threads.append(threading.get_ident())
        return real(self, parameters, context, feedback)

    owner.processAlgorithm = process

    class Feedback(QgsProcessingFeedback):
        def reportError(self, text, fatal=False):  # noqa: N802
            print("ERROR", text, flush=True)

    assert not {"torch", "spconv"} & set(sys.modules), "this session has loaded the libraries already"
    ended = []
    with patch.object(manager, "models_root", staticmethod(lambda: work / "models")):
        for name in ("one", "two"):
            context, feedback = QgsProcessingContext(), Feedback()
            context.setProject(QgsProject.instance())
            algorithm = QgsApplication.processingRegistry().createAlgorithmById("aeriallidar:classify_point_cloud")
            task = QgsProcessingAlgRunnerTask(algorithm, {
                "INPUT": str(work / f"{name}.las"), "OUTPUT_FOLDER": str(work / f"out_{name}"), "CLASSIFIER": 1, "DEVICE": 1,
                "SUFFIX": "_done", "OUTPUT_CODES_JSON": json.dumps({str(k): v for k, v in CODES.items()}),
                "LOAD_AS_LAYER": False}, context, feedback)
            over = []
            task.executed.connect(lambda ok, results, over=over: over.append(bool(ok)))
            QgsApplication.taskManager().addTask(task)
            while not over:
                QgsApplication.processEvents()
                time.sleep(0.02)
            ended.append(over[0])
            print("ENDED", name, over[0], flush=True)
    (work / "batch.json").write_text(json.dumps({
        "ended": ended, "threads": threads, "loaders": loaders, "main": threading.get_ident()}), encoding="utf-8")
    QgsApplication.processingRegistry().removeProvider(provider)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import qgis_exit
    qgis_exit.leave(0)


if len(sys.argv) > 2 and sys.argv[1] == "--child":
    child(Path(sys.argv[2]))

import atexit  # noqa: E402
import importlib  # noqa: E402
import queue  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402 # nosec B404
import threading  # noqa: E402
from unittest.mock import patch  # noqa: E402

app = QgsApplication([], False)
app.initQgis()
ARTIFACTS = ROOT.parent / "validation"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path.home() / ".qgis_aerial_lidar_classifier/venv_py3.12/Lib/site-packages"))
import laspy  # noqa: E402
import numpy as np  # noqa: E402

import gpu_compare  # noqa: E402

registry = importlib.import_module(ROOT.name + ".core.registry")
manager_module = importlib.import_module(ROOT.name + ".utils.model_manager")
MLS = registry.LITEPT_L_MLS
for required in ("mls_reference_input.npy", "mls_reference_predictions.npy"):
    if not (ARTIFACTS / required).is_file():
        raise SystemExit(f"Missing validation data: {ARTIFACTS / required}")
weights = Path(os.environ.get("ALC_MLS_WEIGHTS", ROOT.parent / "model_release" / MLS.weights_filename))

work = Path(tempfile.mkdtemp(prefix="alc_batch_gpu_"))
atexit.register(shutil.rmtree, str(work), True)
xyz = np.load(ARTIFACTS / "mls_reference_input.npy")
reference = np.load(ARTIFACTS / "mls_reference_predictions.npy")
header = laspy.LasHeader(point_format=3, version="1.2")
header.scales, header.offsets = [.00001] * 3, np.floor(xyz.min(axis=0))
cloud = laspy.LasData(header)
cloud.x, cloud.y, cloud.z = xyz.T
for name in ("one", "two"):
    cloud.write(work / f"{name}.las")

with patch.object(manager_module.ModelManager, "models_root", staticmethod(lambda: work / "models")):
    manager = manager_module.ModelManager(MLS)
    ok, message = manager.import_file(weights)
    if not ok:
        raise SystemExit(f"Could not import the released weights: {message}")
    model_path = manager.get_model_path()

    # The batch, in a process that can be ended when it stops answering.
    lines, start = queue.Queue(), time.monotonic()
    process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--child", str(work)],  # nosec B603
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")

    def read():
        for line in process.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    seen, times = [], []
    limit = time.monotonic() + FIRST_LIMIT
    try:
        while True:
            try:
                line = lines.get(timeout=max(limit - time.monotonic(), 0.1))
            except queue.Empty:
                raise SystemExit(f"FAILED: the batch stopped answering after {len(times)} of 2 files "
                                 f"({time.monotonic() - start:.0f} s)") from None
            if line is None:
                break
            seen.append(line)
            if line.startswith("ENDED"):
                print("   ", line, f"{time.monotonic() - start:.1f} s", flush=True)
                times.append(time.monotonic() - start)
                limit = time.monotonic() + NEXT_LIMIT
    finally:
        if process.poll() is None:
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
    record = work / "batch.json"
    if not record.is_file() or process.returncode != 0:
        raise SystemExit(f"FAILED: the batch ended with {process.returncode}: " + " | ".join(seen[-6:]))
    found = json.loads(record.read_text(encoding="utf-8"))
    if found["ended"] != [True, True]:
        raise SystemExit("FAILED: " + " | ".join(line for line in seen if "ERROR" in line)[-600:])
    if len(found["threads"]) != 2 or len(set(found["threads"])) != 1 or found["main"] in found["threads"]:
        raise SystemExit(f"FAILED: QGIS did not run both files in one task thread, so this check says nothing: {found}")
    if set(found["loaders"]) < {"torch", "spconv", "spconv.core_cc", "cumm.core_cc"} or (
            set(found["loaders"].values()) & {found["threads"][0]}):
        raise SystemExit(f"FAILED: a library was loaded in the thread of the batch: {found}")

    labels = {name: np.asarray(laspy.read(next((work / f"out_{name}").glob("*_done.las"))).classification)
              for name in ("one", "two")}
    np.testing.assert_array_equal(labels["one"], labels["two"])
    lookup = np.zeros(10, dtype=np.uint8)
    for key, value in CODES.items():
        lookup[key] = value
    importlib.import_module(ROOT.name + ".utils.venv_manager").ensure_venv_packages_available()
    litept = importlib.import_module(ROOT.name + ".core.backends.litept")
    backend = litept.LitePTBackend(MLS.config_path, model_path, log=print)
    readback = laspy.read(work / "two.las")
    backend.load("cuda")
    try:
        direct = lookup[backend.predict(np.column_stack((readback.x, readback.y, readback.z)))]
    finally:
        backend.unload()
gpu_compare.exact_match("second file of the batch and direct inference on the same LAS coordinates", labels["two"], direct)
agreement = gpu_compare.reference_agreement("second file of the batch and the reference predictions", labels["two"],
                                            lookup[reference], 0.99)
print(f"PASS real QGIS/CUDA batch: two files in one thread, {times[0]:.0f} s and {times[1] - times[0]:.0f} s, 0 of "
      f"{len(direct)} points differ from direct inference, {agreement:.4%} agreement with the reference predictions", flush=True)
import qgis_exit  # noqa: E402
qgis_exit.leave(0)
