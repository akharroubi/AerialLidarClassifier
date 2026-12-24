"""Power line clearance on a cloud without classes, with the real Power lines model.

Run with QGIS's Python on a machine with an NVIDIA GPU and the plugin's
environment. The model is a members' model and its test data is not
redistributed; the check runs when these are set, and says "SKIPPED"
otherwise:

    ALC_POWER_WEIGHTS     the released weights file of the model
    ALC_POWERLINE_CLOUD   an airborne or drone LAS / LAZ file of a line,
                          without a wire class
    ALC_POWERLINE_EXPECT  (optional) "spans,conductors": the least numbers of
                          spans between two supports and of conductors in them

With a stand-in licence service on this computer (licence_stand_in.py) and
folders of its own, so that no QGIS profile and no real licence is touched:
the tool is refused while the classifier is locked; once a key unlocks it,
the tool classifies the file first and measures the result.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from qgis.core import QgsApplication, QgsProcessingException, QgsProcessingFeedback
app = QgsApplication([], True)
app.initQgis()

import atexit
import hashlib
import importlib
import json
import shutil
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [entry for entry in sys.path if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, str(ROOT.parent))
sys.path.insert(2, str(Path(__file__).resolve().parent))
sys.path.append(str(Path.home() / ".qgis_aerial_lidar_classifier/venv_py3.12/Lib/site-packages"))

import gpu_compare  # noqa: E402

WEIGHTS = gpu_compare.given_file(os.environ.get("ALC_POWER_WEIGHTS", ""), "ALC_POWER_WEIGHTS")
CLOUD = gpu_compare.given_file(os.environ.get("ALC_POWERLINE_CLOUD", ""), "ALC_POWERLINE_CLOUD")
if WEIGHTS is None or CLOUD is None:
    gpu_compare.skip_or_fail("set ALC_POWER_WEIGHTS and ALC_POWERLINE_CLOUD to run this check")

from licence_stand_in import StandInRelay  # noqa: E402

work = Path(tempfile.mkdtemp(prefix="alc_powerline_gpu_"))
atexit.register(shutil.rmtree, str(work), True)
relay = StandInRelay()
relay.add_key("POWER-KEY", limit=1, entitlements=["power_lines"])
os.environ["ALC_LICENCE_RELAY"] = relay.start()
os.environ["ALC_LICENCE_STATE"] = str(work / "licence.json")

import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()
PROVIDER = importlib.import_module(ROOT.name + ".processing.provider").AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
registry = importlib.import_module(ROOT.name + ".core.registry")
manager_module = importlib.import_module(ROOT.name + ".utils.model_manager")
licence = importlib.import_module(ROOT.name + ".utils.licence")
POWER = registry.LITEPT_L_POWER
content = Path(WEIGHTS).read_bytes()
if hashlib.sha256(content).hexdigest() != POWER.weights_sha256:
    raise SystemExit("ALC_POWER_WEIGHTS is not the released Power lines weights file")
relay.add_model(POWER.id, content, entitlement="power_lines")


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.warnings = []

    def pushInfo(self, text):  # noqa: N802
        print("   ", text, flush=True)

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(text)
        print("    WARNING", text, flush=True)


def need(condition, text):
    if not condition:
        raise SystemExit("FAILED: " + text)


code = 1
try:
    with patch.object(manager_module.ModelManager, "models_root", staticmethod(lambda: work / "models")):
        parameters = {"INPUT": str(CLOUD), "OUTPUT": str(work / "result"), "LOAD_RESULTS": False}
        before = hashlib.sha256(Path(CLOUD).read_bytes()).hexdigest()
        try:
            processing.run("aeriallidar:powerlineclearance", parameters, feedback=Feedback())
        except QgsProcessingException as exc:
            need("locked on this computer" in str(exc), f"unexpected refusal: {exc}")
            print("PASS refused while locked:", str(exc).splitlines()[0][:160], flush=True)
        else:
            need(False, "the tool ran although the classifier is locked")
        licence.activate("POWER-KEY")
        feedback = Feedback()
        start = time.monotonic()
        result = processing.run("aeriallidar:powerlineclearance", parameters, feedback=feedback)
        need(any("classified first" in w for w in feedback.warnings), "the user was not told of the classification")
        need(list((work / "result" / "classified").iterdir()), "the classified file is not in the result folder")
        need(hashlib.sha256(Path(CLOUD).read_bytes()).hexdigest() == before, "the input file changed")
        state = json.loads((work / "result" / "powerline_state.json").read_text(encoding="utf-8"))
        closed = [s for s in state["spans"] if min(s["supports"]) >= 0]
        for span in state["spans"]:
            print(f"    {span['name']:16s} {span['length']:6.1f} m  {span['conductors']} conductors  lowest "
                  f"{span['lowest']}  vegetation {span['closest_vegetation']}  {span['status']}", flush=True)
        expected = [int(v) for v in os.environ.get("ALC_POWERLINE_EXPECT", "1,1").split(",")]
        inside = sum(s["conductors"] for s in closed)
        need(len(closed) >= expected[0] and inside >= expected[1],
             f"{len(closed)} spans between supports with {inside} conductors; expected at least {expected}")
        print(f"PASS classified with the Power lines model and measured: {result['SPANS']} spans, "
              f"{result['CONDUCTORS']} conductors, {time.monotonic() - start:.0f} s", flush=True)
        code = 0
finally:
    relay.stop()
    QgsApplication.processingRegistry().removeProvider(PROVIDER)
import qgis_exit  # noqa: E402
qgis_exit.leave(code)
