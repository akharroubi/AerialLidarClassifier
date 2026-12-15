"""Real QGIS/CUDA end-to-end check of the Power lines classifier, licence included.

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4) on a machine with an NVIDIA GPU and the plugin's environment.

The model is a members' model: it is not in the repository and its test
data is not redistributed. The check runs when these are set, and says
"SKIPPED" otherwise:

    ALC_POWER_WEIGHTS    the released weights file of the model
    ALC_POWER_CLOUD      an airborne or drone LAS / LAZ file in metres
    ALC_POWER_REFERENCE  (optional) the same cloud with the reference labels
                         of the model in an extra dimension ``litept_class``

A variable that names a file that does not exist is a failure, never a
skip. With ALC_REQUIRE_REFERENCES=1 (a release run) the three are
required: a missing one fails the check.

What it does, with a stand-in licence service on this computer
(licence_stand_in.py) and a models folder of its own, so that no QGIS
profile and no real licence is touched:

- the classifier is locked; a key that covers it unlocks it;
- the weights arrive by themselves through the licence service, in parts,
  and are verified;
- the file is classified three ways: in memory, in memory in tiles, and in
  streaming mode in tiles. Same point count and order, source attributes
  unchanged, input file unchanged;
- the file is also classified through Processing, in tiles and streamed:
  the whole-file ground is computed there too, and the labels equal those
  of the panel's tiled and streamed runs;
- the results are identical (the tiles of a file share one ground),
  identical to a direct inference on the same coordinates (zero differing
  points), and agree with the reference labels when they are given (a
  percentage with its own minimum; the reference cloud must hold the same
  points in the same order). The comparisons are in gpu_compare.py.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from qgis.core import QgsApplication
app = QgsApplication([], False)
app.initQgis()

import hashlib
import importlib
import json
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path.home() / ".qgis_aerial_lidar_classifier/venv_py3.12/Lib/site-packages"))

import gpu_compare  # noqa: E402

# Least agreement with the reference labels (made in another process).
REFERENCE_MINIMUM = 0.999
WEIGHTS = gpu_compare.given_file(os.environ.get("ALC_POWER_WEIGHTS", ""), "ALC_POWER_WEIGHTS")
CLOUD = gpu_compare.given_file(os.environ.get("ALC_POWER_CLOUD", ""), "ALC_POWER_CLOUD")
REFERENCE = gpu_compare.given_file(os.environ.get("ALC_POWER_REFERENCE", ""),
                                   "ALC_POWER_REFERENCE")
if WEIGHTS is None or CLOUD is None:
    gpu_compare.skip_or_fail(
        "set ALC_POWER_WEIGHTS and ALC_POWER_CLOUD to run the Power lines check "
        "(a members' model: neither is in the repository)")
if REFERENCE is None and gpu_compare.references_required():
    raise SystemExit("REQUIRED DATA MISSING (ALC_REQUIRE_REFERENCES is set): set "
                     "ALC_POWER_REFERENCE to the cloud with the reference labels")

import laspy
import numpy as np
from licence_stand_in import StandInRelay

import atexit  # noqa: E402
import shutil  # noqa: E402

work = Path(tempfile.mkdtemp(prefix="alc_power_gpu_"))
# The folder holds a copy of the weights (a members' model for Railway and Power lines)
# and every output: it is removed when the check ends, passed or failed.
atexit.register(shutil.rmtree, str(work), True)
relay = StandInRelay()
relay.add_key("POWER-KEY", limit=1, entitlements=["power_lines"])
os.environ["ALC_LICENCE_RELAY"] = relay.start()
os.environ["ALC_LICENCE_STATE"] = str(work / "licence.json")

tasks = importlib.import_module(ROOT.name + ".workers.classifier_task")
registry = importlib.import_module(ROOT.name + ".core.registry")
manager_module = importlib.import_module(ROOT.name + ".utils.model_manager")
licence = importlib.import_module(ROOT.name + ".utils.licence")
POWER = registry.LITEPT_L_POWER
torch = tasks._get_torch()
if not torch.cuda.is_available():
    raise SystemExit("This release check requires a real NVIDIA GPU")

content = Path(WEIGHTS).read_bytes()
if hashlib.sha256(content).hexdigest() != POWER.weights_sha256:
    raise SystemExit("ALC_POWER_WEIGHTS is not the released Power lines weights file")
relay.add_model(POWER.id, content, entitlement="power_lines")
results = {}
models = work / "models"
try:
    with patch.object(manager_module.ModelManager, "models_root", staticmethod(lambda: models)):
        if not registry.POWER_LINES.locked:
            raise SystemExit("the Power lines classifier must be locked without a licence")
        licence.activate("POWER-KEY")
        if registry.POWER_LINES.locked:
            raise SystemExit("a key that covers Power lines did not unlock it")
        manager = manager_module.ModelManager(POWER)
        if manager.is_model_available():
            raise SystemExit("the test models folder already holds the weights")

        source_path = Path(CLOUD)
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        original = laspy.read(source_path)
        n = len(original.points)
        codes = {i: c.asprs_code for i, c in POWER.class_mapping.items()}
        lookup = np.zeros(len(codes) + 1, dtype=np.uint8)
        for key, value in codes.items():
            lookup[key] = value
        outputs = {}
        modes = (("memory", dict(tile_enabled=False, tile_streaming=False)),
                 ("tiled", dict(tile_enabled=True, tile_streaming=False)),
                 ("streaming", dict(tile_enabled=True, tile_streaming=True)))
        for mode, options in modes:
            start = time.monotonic()
            task = tasks.ClassificationTask(
                [source_path], work, "_" + mode, POWER.id, "cuda", "classification",
                tile_auto=False, tile_size_m=100, tile_buffer_m=None,
                units_override="metre", prepare_qgis_view=False, **options)
            if not task.run():
                raise SystemExit(f"{mode} run failed: {task.error_message}")
            if len(task.output_files) != 1:
                raise SystemExit(f"{mode}: expected one output, got {task.output_files}")
            result = laspy.read(task.output_files[0])
            if len(result.points) != n:
                raise SystemExit(f"{mode}: {len(result.points)} points written for {n}")
            for name in ("X", "Y", "Z", "intensity"):
                np.testing.assert_array_equal(result[name], original[name])
            if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_hash:
                raise SystemExit("the input file was modified")
            outputs[mode] = np.asarray(result.classification).copy()
            if not set(np.unique(outputs[mode])) <= set(codes.values()):
                raise SystemExit(f"{mode}: codes outside the mapping: {np.unique(outputs[mode])}")
            results[mode] = {"points": n, "seconds": round(time.monotonic() - start, 2),
                             "classes": np.unique(outputs[mode]).tolist()}
            print("PASS", mode, results[mode], flush=True)
            if mode == "memory":
                # The first run fetched the weights through the licence service, in parts.
                parts = [wanted for wanted in relay.ranges if wanted]
                if not manager.is_model_available() or len(parts) < 2:
                    raise SystemExit(f"the weights did not arrive in parts through the service: {relay.ranges}")
                if relay.downloads[-1].get("sha256") != POWER.weights_sha256:
                    raise SystemExit("the download did not name the version this plugin carries")
                results["weights"] = {"parts": len(parts), "megabytes": round(len(content) / 1e6, 1)}

        # Processing (toolbox, models, qgis_process), tiled and streamed: the same
        # whole-file ground as the panel, so the same labels as the panel's runs.
        from qgis.core import QgsProcessingContext, QgsProcessingFeedback
        processing = importlib.import_module(ROOT.name + ".processing.classify_algorithm")
        litept = importlib.import_module(ROOT.name + ".core.backends.litept")
        ground_calls = []
        real_prepare, real_set = litept.LitePTBackend.prepare_ground, litept.LitePTBackend.set_ground

        def counted_prepare(self, xyz_m):
            ground_calls.append("prepare")
            return real_prepare(self, xyz_m)

        def counted_set(self, model, origin):
            ground_calls.append("set")
            return real_set(self, model, origin)

        for mode, streamed in (("processing_tiled", False), ("processing_streaming", True)):
            start = time.monotonic()
            del ground_calls[:]
            algorithm = processing.ClassifyPointCloudAlgorithm()
            algorithm.initAlgorithm()
            parameters = {
                algorithm.INPUT: str(source_path), algorithm.CLASSIFIER: 3,
                algorithm.OUTPUT_FOLDER: str(work), algorithm.SUFFIX: "_" + mode,
                algorithm.DEVICE: 1, algorithm.FIELD_NAME: "classification",
                algorithm.LOAD_AS_LAYER: False, algorithm.TILE_ENABLED: True,
                algorithm.TILE_STREAMING: streamed, algorithm.TILE_SIZE_M: 100.0,
                algorithm.TILE_BUFFER_M: 0.0, algorithm.UNITS: 1,
            }
            with patch.object(litept.LitePTBackend, "prepare_ground", counted_prepare), \
                    patch.object(litept.LitePTBackend, "set_ground", counted_set):
                answer = algorithm.processAlgorithm(parameters, QgsProcessingContext(),
                                                    QgsProcessingFeedback())
            expected_calls = ["set"] if streamed else ["prepare", "set"]
            if ground_calls != expected_calls:
                raise SystemExit(f"{mode}: the whole-file ground was not computed "
                                 f"(calls {ground_calls}, expected {expected_calls})")
            result = laspy.read(answer[algorithm.OUTPUT_FILE])
            if len(result.points) != n:
                raise SystemExit(f"{mode}: {len(result.points)} points written for {n}")
            for name in ("X", "Y", "Z", "intensity"):
                np.testing.assert_array_equal(result[name], original[name])
            outputs[mode] = np.asarray(result.classification).copy()
            panel = "streaming" if streamed else "tiled"
            different = int((outputs[panel] != outputs[mode]).sum())
            results[f"{mode}_differs_from_panel_{panel}"] = different
            if different:
                raise SystemExit(f"{mode}: {different} of {n} labels differ from the panel's "
                                 f"{panel} run")
            results[mode] = {"points": n, "seconds": round(time.monotonic() - start, 2),
                             "ground_calls": list(ground_calls)}
            print("PASS", mode, results[mode], flush=True)
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_hash:
            raise SystemExit("the input file was modified")

        for mode in ("tiled", "streaming", "processing_tiled", "processing_streaming"):
            different = int((outputs["memory"] != outputs[mode]).sum())
            results[f"{mode}_differs_from_memory"] = different
            if different:
                raise SystemExit(f"{mode}: {different} of {n} labels differ from the untiled run")

        litept = importlib.import_module(ROOT.name + ".core.backends.litept")
        backend = litept.LitePTBackend(POWER.config_path, manager.get_model_path(), log=print)
        backend.load("cuda")
        try:
            direct = lookup[backend.predict(np.column_stack((original.x, original.y, original.z)))]
        finally:
            backend.unload()
        # Exact: the same model on the same coordinates in this process.
        results["direct_differing_points"] = gpu_compare.exact_match(
            "untiled output and direct inference on the same coordinates",
            outputs["memory"], direct)
        reference_note = "no reference labels given"
        if REFERENCE is not None:
            reference = laspy.read(REFERENCE)
            if "litept_class" not in set(reference.point_format.dimension_names):
                raise SystemExit("ALC_POWER_REFERENCE has no litept_class dimension")
            # Labels are compared by position: same points, same order.
            step = float(max(*original.header.scales, *reference.header.scales))
            gpu_compare.same_points(
                "reference cloud and classified cloud",
                np.column_stack((reference.x, reference.y, reference.z)),
                np.column_stack((original.x, original.y, original.z)), step)
            expected = lookup[np.asarray(reference["litept_class"]).astype(np.int64) + 1]
            # A percentage: labels made elsewhere, in another process.
            agreement = gpu_compare.reference_agreement(
                "untiled output and the reference labels", outputs["memory"], expected,
                REFERENCE_MINIMUM)
            results["reference_agreement"] = agreement
            reference_note = (f"{agreement:.4%} agreement with the reference labels "
                              f"(at least {REFERENCE_MINIMUM:.2%} required)")
        licence.deactivate()
        if not registry.POWER_LINES.locked:
            raise SystemExit("removing the key did not lock the classifier again")
    results["gpu"] = torch.cuda.get_device_name(0)
    results["torch"] = torch.__version__
    results["qgis"] = __import__("qgis.core", fromlist=["Qgis"]).Qgis.version()
    print(json.dumps(results, indent=1), flush=True)
    print("PASS real QGIS/CUDA Power lines classification: licence, weights through the service, "
          f"memory == tiled == streaming, source preserved, 0 of {n} points differ from "
          f"direct inference, {reference_note}", flush=True)
finally:
    relay.stop()
# QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
import qgis_exit  # noqa: E402
qgis_exit.leave(0)
