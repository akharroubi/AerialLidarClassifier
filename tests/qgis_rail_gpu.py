"""Real QGIS/CUDA end-to-end check of the Railway classifier.

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4) on a machine with an NVIDIA GPU and the plugin's environment.

Uses the 267,004-point railway reference sample of the maintainer's
validation folder (not redistributed) and the released weights. The
Railway model is a members' model: neither is in the repository. The
check runs when they are found, and says "SKIPPED" otherwise (a failure
when ALC_REQUIRE_REFERENCES=1, as in a release run):

    ALC_RAIL_VALIDATION  folder with rail_reference_input.npy and
                         rail_reference_predictions.npy
    ALC_RAIL_WEIGHTS     the released weights file of the model

It works with a stand-in licence service on this computer
(licence_stand_in.py), a licence file and a models folder of its own, so
that no QGIS profile and no real licence is touched: the classifier is
locked, a key that covers it unlocks it, and the weights arrive by
themselves through the licence service, in parts, and are verified.

Checks, for in-memory and streaming modes with custom output codes:
same point count and order, every source attribute unchanged, the input
file unchanged, LAS 1.4 upgrade for codes above 31, the mapping VLR, a
COPC viewing copy that QGIS opens with the same point count, identical
labels between both modes and direct backend inference on the same LAS
coordinates (zero differing points), and agreement with the reference
predictions (a percentage with its own minimum).

The sample was itself read from a LAS file with 10 micrometre scale, so
writing it back loses nothing; the reference agreement bound is 99.9 % and
the exact comparison is the direct inference on the LAS coordinates.
The comparisons and their result lines are in gpu_compare.py.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from qgis.core import QgsApplication, QgsPointCloudLayer
app = QgsApplication([], False)
app.initQgis()

import hashlib
import importlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path.home() / ".qgis_aerial_lidar_classifier/venv_py3.12/Lib/site-packages"))
import gpu_compare  # noqa: E402

# Least agreement with the reference predictions (see the note above).
REFERENCE_MINIMUM = 0.999
ARTIFACTS = Path(os.environ.get("ALC_RAIL_VALIDATION", ROOT.parent / "validation"))
WEIGHTS = Path(os.environ.get("ALC_RAIL_WEIGHTS", ROOT.parent / "model_release" / "litept_l_rail_5cm_fp16.pth"))
missing = [path.name for path in (ARTIFACTS / "rail_reference_input.npy",
                                  ARTIFACTS / "rail_reference_predictions.npy", WEIGHTS)
           if not path.is_file()]
if missing:
    gpu_compare.skip_or_fail(
        "set ALC_RAIL_VALIDATION and ALC_RAIL_WEIGHTS to run the Railway check "
        f"(a members' model: neither is in the repository); not found: {missing}")

import laspy
import numpy as np
from unittest.mock import patch
from licence_stand_in import StandInRelay

import atexit  # noqa: E402
import shutil  # noqa: E402

work = Path(tempfile.mkdtemp(prefix="alc_rail_gpu_"))
# The folder holds a copy of the weights (a members' model for Railway and Power lines)
# and every output: it is removed when the check ends, passed or failed.
atexit.register(shutil.rmtree, str(work), True)
relay = StandInRelay()
relay.add_key("RAIL-KEY", limit=1, entitlements=["railway"])
os.environ["ALC_LICENCE_RELAY"] = relay.start()
os.environ["ALC_LICENCE_STATE"] = str(work / "licence.json")

tasks = importlib.import_module(ROOT.name + ".workers.classifier_task")
registry = importlib.import_module(ROOT.name + ".core.registry")
manager_module = importlib.import_module(ROOT.name + ".utils.model_manager")
licence = importlib.import_module(ROOT.name + ".utils.licence")
RAIL = registry.LITEPT_L_RAIL
torch = tasks._get_torch()
if not torch.cuda.is_available():
    raise SystemExit("This release check requires a real NVIDIA GPU")
content = WEIGHTS.read_bytes()
if hashlib.sha256(content).hexdigest() != RAIL.weights_sha256:
    raise SystemExit("ALC_RAIL_WEIGHTS is not the released Railway weights file")
relay.add_model(RAIL.id, content, entitlement="railway")
if RAIL.weights_urls:
    raise SystemExit("the Railway model must have no public address")
models = work / "models"
models_patch = patch.object(manager_module.ModelManager, "models_root", staticmethod(lambda: models))
models_patch.start()
if not registry.RAILWAY.locked:
    raise SystemExit("the Railway classifier must be locked without a licence")
manager = manager_module.ModelManager(RAIL)
ok, message = manager.ensure_available()
if ok or manager.is_model_available():
    raise SystemExit("the Railway weights arrived without a licence")
licence.activate("RAIL-KEY")
if registry.RAILWAY.locked:
    raise SystemExit("a key that covers Railway did not unlock it")
if not registry.POWER_LINES.locked:
    raise SystemExit("a Railway key must not unlock Power lines")

xyz = np.load(ARTIFACTS / "rail_reference_input.npy")
reference_predictions = np.load(ARTIFACTS / "rail_reference_predictions.npy")
if xyz.ndim != 2 or xyz.shape[1] != 3 or reference_predictions.shape != (len(xyz),):
    raise SystemExit(f"the reference sample does not hold one label per point: points "
                     f"{xyz.shape}, predictions {reference_predictions.shape}")
source_path = work / "rail_input.las"
header = laspy.LasHeader(point_format=3, version="1.2")
header.scales = [.00001, .00001, .00001]
header.offsets = np.floor(xyz.min(axis=0))
header.add_extra_dim(laspy.ExtraBytesParams(name="source_index", type="uint32"))
cloud = laspy.LasData(header)
cloud.x, cloud.y, cloud.z = xyz.T
n = len(xyz)
cloud.intensity = np.arange(n, dtype=np.uint16)
cloud.red = np.full(n, 1234, dtype=np.uint16)
cloud.green = np.full(n, 2345, dtype=np.uint16)
cloud.blue = np.full(n, 3456, dtype=np.uint16)
cloud.gps_time = np.arange(n) + 50000.5
cloud.classification = np.full(n, 9, dtype=np.uint8)
cloud.source_index = np.arange(n, dtype=np.uint32)
cloud.write(source_path)
source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
original = laspy.read(source_path)
codes = {1: 2, 2: 10, 3: 15, 4: 14, 5: 5, 6: 200, 7: 1}
lookup = np.zeros(8, dtype=np.uint8)
for key, value in codes.items():
    lookup[key] = value
results = {}
outputs = {}

for mode in ("memory", "streaming"):
    start = time.monotonic()
    task = tasks.ClassificationTask(
        [source_path], work, "_" + mode, RAIL.id,
        "cuda", "classification",
        tile_enabled=mode == "streaming", tile_auto=False,
        tile_size_m=5000, tile_buffer_m=0, tile_streaming=mode == "streaming",
        units_override="metre", output_codes=codes,
        prepare_qgis_view=True,
    )
    if not task.run():
        raise SystemExit(f"{mode} run failed: {task.error_message}")
    if len(task.output_files) != 1:
        raise SystemExit(f"{mode}: expected one output, got {task.output_files}")
    view = task.view_files[task.output_files[0]]
    if view == task.output_files[0] or not view.name.endswith(".qgis-view.copc.laz"):
        raise SystemExit(f"{mode}: no COPC viewing copy for an output with extra bytes")
    view_layer = QgsPointCloudLayer(str(view), view.stem, "copc")
    if not view_layer.isValid() or view_layer.dataProvider().pointCount() != n:
        raise SystemExit(f"{mode}: QGIS cannot open the viewing copy with {n} points")
    result = laspy.read(task.output_files[0])
    if len(result.points) != n:
        raise SystemExit(f"{mode}: {len(result.points)} points written for {n}")
    for name in ("X", "Y", "Z", "intensity", "red", "green", "blue", "gps_time", "source_index"):
        np.testing.assert_array_equal(result[name], original[name])
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_hash:
        raise SystemExit("the input file was modified")
    records = [json.loads(bytes(v.record_data)) for v in result.header.vlrs
               if v.user_id == "AerialLiDAR"]
    if not records or records[-1]["model"] != RAIL.public_id or records[-1]["classes"]["6"]["asprs"] != 200:
        raise SystemExit(f"{mode}: mapping VLR missing or wrong: {records}")
    if result.point_format.id != 7 or str(result.header.version) != "1.4":
        raise SystemExit(f"{mode}: expected a LAS 1.4 point format 7 upgrade")
    extra = {d.name for d in result.point_format.extra_dimensions}
    if extra != {"source_index"}:
        raise SystemExit(f"{mode}: extra dimensions changed: {extra}")
    outputs[mode] = np.asarray(result.classification).copy()
    if not set(np.unique(outputs[mode])) <= set(codes.values()):
        raise SystemExit(f"{mode}: codes outside the mapping: {np.unique(outputs[mode])}")
    results[mode] = {"points": n, "seconds": round(time.monotonic() - start, 2),
                     "point_format": result.point_format.id,
                     "classes": np.unique(outputs[mode]).tolist()}
    print("PASS", mode, results[mode], flush=True)
    if mode == "memory":
        # The first run fetched the weights through the licence service, in parts.
        parts = [wanted for wanted in relay.ranges if wanted]
        if not manager.is_model_available() or len(parts) < 2:
            raise SystemExit(f"the weights did not arrive in parts through the service: {relay.ranges}")
        if relay.downloads[-1].get("sha256") != RAIL.weights_sha256:
            raise SystemExit("the download did not name the version this plugin carries")
        results["weights"] = {"parts": len(parts), "megabytes": round(len(content) / 1e6, 1)}

np.testing.assert_array_equal(outputs["memory"], outputs["streaming"])
litept = importlib.import_module(ROOT.name + ".core.backends.litept")
readback = laspy.read(source_path)
backend = litept.LitePTBackend(RAIL.config_path, manager.get_model_path(), log=print)
backend.load("cuda")
try:
    direct = lookup[backend.predict(np.column_stack((readback.x, readback.y, readback.z)))]
finally:
    backend.unload()
# The file holds the points of the reference sample, in its order: the
# reference predictions are compared by position.
gpu_compare.same_points("LAS file written from the reference sample",
                        np.column_stack((readback.x, readback.y, readback.z)), xyz, 1e-5)
results["gpu"] = torch.cuda.get_device_name(0)
results["torch"] = torch.__version__
results["qgis"] = __import__("qgis.core", fromlist=["Qgis"]).Qgis.version()
try:
    # Exact: the same model on the same coordinates in this process.
    results["direct_differing_points"] = gpu_compare.exact_match(
        "task output and direct inference on the same LAS coordinates",
        outputs["memory"], direct)
    # A percentage: predictions made elsewhere, in another process.
    agreement = gpu_compare.reference_agreement(
        "task output and the reference predictions", outputs["memory"],
        lookup[reference_predictions], REFERENCE_MINIMUM)
    results["reference_agreement"] = agreement
finally:
    print(json.dumps(results, indent=1), flush=True)
licence.deactivate()
if not registry.RAILWAY.locked:
    raise SystemExit("removing the key did not lock the classifier again")
relay.stop()
print(f"PASS real QGIS/CUDA Railway classification: licence, weights through the service, "
      f"memory == streaming, source preserved, "
      f"0 of {n} points differ from direct inference, "
      f"{agreement:.4%} agreement with the reference predictions "
      f"(at least {REFERENCE_MINIMUM:.2%} required)", flush=True)
# QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
import qgis_exit  # noqa: E402
qgis_exit.leave(0)
