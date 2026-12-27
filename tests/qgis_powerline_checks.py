"""Checks of the Power line clearance tool in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_powerline_checks.py [WORKDIR]

The survey is written by tests/powerline_scene.py: two spans with three
cables each, whose curves, trees and distances are known. The tools
environment is the plugin's own; its first use adds SciPy, which needs
internet access once.

ALC_POWERLINE_TESTS (optional) runs only the checks whose names start with
one of its comma-separated prefixes; a selection that matches none is an
error (exit code 2).
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback, QgsProject,
    QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import csv  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [entry for entry in sys.path
               if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, str(ROOT.parent))
import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()

import numpy as np  # noqa: E402
from osgeo import ogr  # noqa: E402
from qgis.gui import QgsMapCanvas, QgsMessageBar  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, QEvent, QPointF, Qt  # noqa: E402
from qgis.PyQt.QtGui import QMouseEvent  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


PROVIDER = module("processing.provider").AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
algorithm_module = module("processing.powerline_algorithm")
tools_env = module("utils.tools_env")
proc = module("utils.proc")
tool_process = module("utils.tool_process")
panel_module = module("gui.tool_panel")
review_module = module("gui.line_review")
registry = module("core.registry")
icons = module("gui.icons")
plugin_module = module("plugin")

import qgis_layers  # noqa: E402

ALGORITHM = "aeriallidar:powerlineclearance"
_WORK = sys.argv[1] if len(sys.argv) > 1 else ""
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_powerline_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
SCENE_TOOL = Path(__file__).resolve().parent / "powerline_scene.py"
UTM = [[1024, 1], [1025, 1], [3072, 32631], [3076, 9001]]
NEW_YORK = [[1024, 1], [1025, 1], [3072, 2263]]        # US survey feet, known by its code
FOOT = 1200.0 / 3937.0
CLOUD, FEET, NO_CRS, UNCLASSIFIED, FEET_NO_CRS, GAP, TAKEN, ALL_TAKEN, DATED = (WORK / f"{name}_0.las" for name in (
    "line", "feet", "nocrs", "plain", "feetnocrs", "gap", "taken", "alltaken", "2026.03.07_line"))
TILES = [WORK / f"tile_{i}.las" for i in range(3)]


def make(**job):
    path = WORK / f"job_{time.monotonic_ns()}.json"
    path.write_text(json.dumps(dict(job, folder=str(WORK))), encoding="utf-8")
    done = proc.run([tools_env.tools_python(), "-B", str(SCENE_TOOL), str(path)], timeout=600,
                    env=tool_process.tool_environment())
    path.unlink()
    if done.returncode != 0:
        raise AssertionError(f"powerline_scene.py failed: {(done.stderr or done.stdout)[-800:]}")


def write_surveys():
    tools_env.ensure(tuple(tools_env.BASE_PACKAGES) + tuple(algorithm_module.PACKAGES),
                     "the packages of the power line tool", print, lambda: False)
    if DATED.is_file():
        return
    make(name="line", keys=UTM)
    make(name="feet", keys=NEW_YORK, unit=FOOT, origin=[1000000.0, 200000.0])
    make(name="tile", keys=UTM, tiles=3)
    make(name="nocrs")
    make(name="plain", keys=UTM, classes=1)
    make(name="feetnocrs", unit=FOOT, origin=[1000000.0, 200000.0])
    make(name="gap", keys=UTM, gap=[60, 125])
    make(name="taken", keys=UTM, taken="outer")
    make(name="alltaken", keys=NEW_YORK, unit=FOOT, origin=[1000000.0, 200000.0], taken="all")
    make(name="2026.03.07_line", keys=UTM)


class Feedback(QgsProcessingFeedback):
    def __init__(self, cancel_on=None):
        super().__init__()
        self.infos, self.warnings, self.cancel_on = [], [], cancel_on

    def pushInfo(self, text):  # noqa: N802
        self.infos.append(str(text))
        if self.cancel_on and self.cancel_on in str(text):
            self.cancel()

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(str(text))


def run(parameters, feedback=None):
    feedback = feedback or Feedback()
    context = QgsProcessingContext()
    context.setProject(QgsProject.instance())
    return processing.run(ALGORITHM, parameters, context=context, feedback=feedback), feedback


def rows(geopackage, layer):
    source = ogr.Open(str(geopackage))
    found = source.GetLayerByName(layer)
    out = [] if found is None else [(f.items(), f.GetGeometryRef().Clone()) for f in found]
    srs = found.GetSpatialRef() if found is not None else None
    code = srs.GetAuthorityCode(None) if srs is not None else None
    source = None
    return out, code


def wait_for(condition, seconds) -> bool:
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


class Interface:
    """The parts of the QGIS window the panels use."""

    def __init__(self):
        self.window = QMainWindow()
        self.canvas = QgsMapCanvas()
        self.bar = QgsMessageBar()
        self.window.setCentralWidget(self.canvas)
        self.window.resize(1400, 900)

    def mapCanvas(self):  # noqa: N802
        return self.canvas

    def messageBar(self):  # noqa: N802
        return self.bar

    def mainWindow(self):  # noqa: N802
        return self.window

    def browserModel(self):  # noqa: N802
        return None


class Clearance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        write_surveys()
        cls.out = WORK / f"run_{int(time.time())}"
        cls.out.mkdir()
        cls.before = CLOUD.read_bytes()

    def setUp(self):
        qgis_layers.clear_project()

    def tearDown(self):
        self.assertEqual(CLOUD.read_bytes(), self.before, "the input file changed")
        for folder in self.out.iterdir():
            if folder.is_dir():
                self.assertEqual([p.name for p in folder.iterdir() if p.name.startswith(".")], [])

    def base(self, name, **more):
        return dict({"INPUT": str(CLOUD), "OUTPUT": str(self.out / name), "LOAD_RESULTS": False}, **more)

    def test_01_the_tool_is_there(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        self.assertIsNotNone(algorithm)
        self.assertEqual(algorithm.groupId(), "tools")
        _key, title, icon, algorithm_id, _tip = next(t for t in plugin_module.TOOLS if t[0] == "powerlines")
        self.assertEqual((title, algorithm_id), ("Power line clearance", ALGORITHM))
        self.assertTrue(Path(icons.icon_path(icon)).is_file())
        self.assertFalse(icons.tool_icon(icon).isNull())
        for old in ("classify_point_cloud", "classify_lidar", "classfrompolygons", "buildingfootprints",
                    "buildings3d", "forestinventory", "woodleafseparation", "profiles", "treesegmentation"):
            self.assertIsNotNone(QgsApplication.processingRegistry().algorithmById("aeriallidar:" + old), old)
        self.assertEqual([t[0] for t in plugin_module.TOOLS],
                         ["footprints", "polygon_class", "buildings3d", "forest", "woodleaf", "profiles", "treeseg",
                          "powerlines"])

    def test_02_what_users_read(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        texts = [algorithm.shortHelpString(), algorithm.shortDescription()]
        texts += [p.description() for p in algorithm.parameterDefinitions()]
        texts += [t[4] for t in plugin_module.TOOLS if t[0] == "powerlines"]
        texts += [algorithm_module.NOT_A_RULE, algorithm_module.AS_SURVEYED]
        for text in texts:
            for word in ("\u2014", "compliant", "violation", "LitePT", "RANSAC", "is safe"):
                self.assertNotIn(word, text)
        help_text = algorithm.shortHelpString()
        for part in ("not a rule of anyone", "Not assessed", "says nothing about the health",
                     "powerlines.gpkg", "Check conductors", algorithm_module.AS_SURVEYED):
            self.assertIn(part, help_text)

    def test_10_results_are_those_of_the_scene(self):
        result, feedback = run(self.base("plain", WRITE_POINTS=True, WRITE_DXF=True))
        self.assertEqual((result["SPANS"], result["CONDUCTORS"], result["TO_CHECK"]), (2, 6, 0))
        folder = Path(result["OUTPUT"])
        self.assertEqual({p.name for p in folder.iterdir()}, set(algorithm_module.DELIVERY))
        spans, code = rows(result["GEOPACKAGE"], "spans")
        self.assertEqual(code, "32631")
        self.assertEqual({r["status"] for r, _g in spans}, {"measured"})
        self.assertEqual([r["span"] for r, _g in spans], ["L1 S1-S2", "L1 S2-S3"])
        places, _ = rows(result["GEOPACKAGE"], "close_places")
        found = {r["position"]: r for r, _g in places}
        self.assertAlmostEqual(found["under the conductor"]["distance"], 2.0, delta=0.06)
        self.assertEqual(found["under the conductor"]["level"], 1)
        self.assertAlmostEqual(found["beside the conductor"]["distance"], 4.0, delta=0.07)
        self.assertEqual(found["beside the conductor"]["distance_set"], "closer than 5 m")
        conductors, _ = rows(result["GEOPACKAGE"], "conductors")
        self.assertEqual(len(conductors), 6)
        for r, geometry in conductors:
            self.assertEqual(geometry.GetCoordinateDimension(), 3)
            self.assertGreater(r["seen_percent"], 95)
            self.assertTrue(500000 - 1 < geometry.GetX(0) < 500351 and 109 < geometry.GetZ(0) < 117)
        links, _ = rows(result["GEOPACKAGE"], "distance_lines")
        for r, geometry in links:
            a, b = (np.array([geometry.GetX(i), geometry.GetY(i), geometry.GetZ(i)]) for i in (0, 1))
            self.assertAlmostEqual(float(np.linalg.norm(a - b)), r["distance"], delta=0.02)
        self.assertEqual({r["status"] for r, _g in conductors}, {"fitted"})
        trees, _ = rows(result["GEOPACKAGE"], "treetops")
        self.assertTrue(any(abs(g.GetX() - 500090) < 3 and abs(g.GetY() - 3999983) < 3 for _r, g in trees))
        self.assertFalse(any(abs(g.GetX() - 500060) < 3 and abs(g.GetY() - 3999983) < 3 for _r, g in trees))
        with open(folder / "spans.csv", encoding="utf-8-sig", newline="") as handle:
            self.assertEqual([r["span"] for r in csv.DictReader(handle)], ["L1 S1-S2", "L1 S2-S3"])
        # The starting distances are not presented as a rule.
        self.assertTrue(any("not a rule" in w for w in feedback.warnings), feedback.warnings)
        self.assertTrue(any("as they hung when the point cloud was recorded" in t for t in feedback.infos))

    def test_11_own_distances_give_no_reminder(self):
        result, feedback = run(self.base("own", NEAR=1.5, FAR=2.5))
        self.assertEqual((result["PLACES"], result["PLACES_NEARER"]), (1, 0))
        self.assertEqual(feedback.warnings, [])

    def test_12_a_file_in_feet_with_distances_in_feet(self):
        metres, _ = run(self.base("in_metres"))
        feet, _ = run(self.base("in_feet", INPUT=str(FEET), DISTANCE_UNIT=1, NEAR=3 / 0.3048, FAR=5 / 0.3048))
        a, _ = rows(metres["GEOPACKAGE"], "close_places")
        b, code = rows(feet["GEOPACKAGE"], "close_places")
        self.assertEqual(code, "2263")
        self.assertEqual(len(a), len(b))
        for (p, _g), (q, _h) in zip(a, b):
            self.assertEqual(q["unit"], "ft")
            self.assertAlmostEqual(p["distance"], q["distance"] * 0.3048, delta=0.02)
        geometry = rows(feet["GEOPACKAGE"], "conductors")[0][0][1]
        self.assertTrue(1000000 - 5 < geometry.GetX(0) < 1000000 + 351 / FOOT)
        page = (Path(feet["OUTPUT"]) / "report.html").read_text(encoding="utf-8")
        said = re.search(r"Units of the point cloud</td><td class=\"text\">([^<]*)</td>", page).group(1)
        self.assertRegex(said, r"^XY in US survey foot, Z in US survey foot \(.*\)$")       # (nothing about a model)

    def test_13_tiles_are_one_survey(self):
        whole, _ = run(self.base("whole"))
        tiles, _ = run(self.base("tiles", INPUT=None, TILES=[str(p) for p in TILES]))
        for layer in ("spans", "close_places"):
            a, b = (rows(r["GEOPACKAGE"], layer)[0] for r in (whole, tiles))
            self.assertEqual(len(a), len(b))
            for (p, _g), (q, _h) in zip(a, b):
                for field in ("lowest_height", "closest_vegetation", "distance"):
                    if p.get(field) is not None:
                        self.assertAlmostEqual(p[field], q[field], delta=0.02)

    def test_14_without_crs(self):
        result, feedback = run(self.base("nocrs", INPUT=str(NO_CRS)))
        _rows, code = rows(result["GEOPACKAGE"], "spans")
        self.assertIsNone(code)
        text = " ".join(feedback.warnings)
        self.assertIn("has no CRS", text)
        self.assertIn("does not state its units", text)
        page = (Path(result["OUTPUT"]) / "report.html").read_text(encoding="utf-8")
        self.assertIn("not stated by the file: metres are assumed, and every distance is wrong when they are not", page)
        result, feedback = run(self.base("given", INPUT=str(NO_CRS), CRS="EPSG:32631"))
        self.assertEqual(rows(result["GEOPACKAGE"], "spans")[1], "32631")

    def test_15_no_wire_class(self):
        """Classified first with the Power lines classifier when it is unlocked,
        refused with the way out when it is not."""
        algorithm = algorithm_module.PowerLineClearanceAlgorithm
        kept = algorithm._power_lines
        try:
            algorithm._power_lines = staticmethod(lambda: (3, False))
            with self.assertRaises(QgsProcessingException) as caught:
                run(self.base("plain_locked", INPUT=str(UNCLASSIFIED)))
            for part in ("0 points of the wire class", "locked on this computer", "Nothing was written",
                         "The free Airborne and Mobile mapping classifiers of this plugin have a wire class; the",
                         "above all those of high lines, for buildings", "is made for power lines",
                         "a members' model with a licence"):
                self.assertIn(part, str(caught.exception))
            self.assertFalse((self.out / "plain_locked").exists())
            # Asked for by name: the tool is free, that classifier is not.
            with self.assertRaises(QgsProcessingException) as caught:
                run(self.base("asked_locked", INPUT=str(UNCLASSIFIED), CLASSIFICATION=2))
            for part in ("This tool is free, but the Power lines classifier is a members' model",
                         "such as the free Airborne and Mobile mapping classifiers", "Nothing was written"):
                self.assertIn(part, str(caught.exception))
            algorithm._power_lines = staticmethod(lambda: (3, True))
            asked = []

            def classify(_self, sources, output_folder, context, feedback, units=0):
                asked.append([p.name for p in sources])
                return [CLOUD]

            real = algorithm._classify_first
            algorithm._classify_first = classify
            try:
                result, feedback = run(self.base("plain_open", INPUT=str(UNCLASSIFIED)))
                self.assertEqual((asked, result["CONDUCTORS"]), ([[UNCLASSIFIED.name]], 6))
                self.assertTrue(any("classified first" in w for w in feedback.warnings))
                with self.assertRaises(QgsProcessingException) as caught:
                    run(self.base("plain_never", INPUT=str(UNCLASSIFIED), CLASSIFICATION=1))
                self.assertIn("'Wire classes'", str(caught.exception))
                self.assertEqual(len(asked), 1)
            finally:
                algorithm._classify_first = real
        finally:
            algorithm._power_lines = kept
        index, _open = algorithm._power_lines()
        self.assertIs(registry.CLASSIFIERS[index], registry.POWER_LINES)

    def test_16_refused_values(self):
        for changes, part in (({"FAR": 2.0}, "smaller than the closest distance"),
                              ({"VEGETATION_CLASSES": "5, 14"}, "given twice"),
                              ({"WIRE_CLASSES": "wire"}, "Wire classes"),
                              ({"REVIEW": str(self.out)}, "not a result folder")):
            algorithm = QgsApplication.processingRegistry().createAlgorithmById(ALGORITHM)
            ok, message = algorithm.checkParameterValues(self.base("no", **changes), QgsProcessingContext())
            self.assertFalse(ok, changes)
            self.assertIn(part, message)

    def test_17_cancel_leaves_the_earlier_result(self):
        result, _ = run(self.base("kept", NEAR=1.5, FAR=2.5))
        before = {p.name: p.read_bytes() for p in Path(result["OUTPUT"]).iterdir()}
        with self.assertRaises(QgsProcessingException):
            run(self.base("kept"), Feedback(cancel_on="wire points and"))
        self.assertEqual({p.name: p.read_bytes() for p in Path(result["OUTPUT"]).iterdir()}, before)
        with self.assertRaises(QgsProcessingException):
            run(self.base("never"), Feedback(cancel_on="wire points and"))
        self.assertFalse((self.out / "never").exists())

    def test_18_ground_limit_assumed_positions_and_other_files(self):
        folder = self.out / "limits"
        folder.mkdir()
        (folder / "notes.txt").write_text("mine", encoding="utf-8")
        plain, _ = run(self.base("limits_plain", NEAR=1.5, FAR=2.5))
        result, feedback = run(self.base("limits", NEAR=1.5, FAR=2.5, GROUND_LIMIT=9.5, EXTRA_SAG=1.0, SWING=10.0))
        self.assertEqual((folder / "notes.txt").read_text(encoding="utf-8"), "mine")
        places, _ = rows(result["GEOPACKAGE"], "close_places")
        self.assertIn("ground", {r["object"] for r, _g in places})
        self.assertEqual({r["distance_set"] for r, _g in places if r["object"] == "ground"}, {"ground closer than 9.5 m"})
        self.assertEqual(result["LOW_GROUND"], sum(r["object"] == "ground" for r, _g in places))
        self.assertTrue(any("closer than 9.5 m to a conductor" in w for w in feedback.warnings), feedback.warnings)
        said = [t for t in feedback.infos if "all the positions you assumed" in t]
        self.assertEqual(len(said), 1)
        self.assertFalse(any(algorithm_module.AS_SURVEYED in t for t in feedback.infos))
        self.assertEqual({r["conductor_position"] for r, _g in places},
                         {"as surveyed, and assumed with up to 1.00 m more sag and a swing of 10 degrees"})
        spans, _ = rows(result["GEOPACKAGE"], "spans")
        heights = [(a["lowest_height"], b["lowest_height"]) for (a, _g), (b, _h) in zip(
            rows(plain["GEOPACKAGE"], "spans")[0], spans)]
        for before_, after_ in heights:
            self.assertAlmostEqual(before_ - after_, 1.0, delta=0.15)
        self.assertGreater(sum(r["low_ground"] for r, _g in spans), 0)
        self.assertEqual(result["PLACES_NEARER"], sum(r["level"] == 1 for r, _g in places))
        under = min(r["distance"] for r, _g in places if r["object"] == "vegetation")
        before = min(r["distance"] for r, _g in rows(plain["GEOPACKAGE"], "close_places")[0])
        self.assertAlmostEqual(before - under, 1.0, delta=0.1)
        self.assertTrue(any("Assumed positions are included" in w for w in feedback.warnings))
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["settings"]["assumed_extra_sag"], 1.0)

    def test_21_checked_conductors_are_never_lost(self):
        """A new run into a folder with conductors checked by hand keeps them
        apart and says where; measuring with that folder uses them."""
        first, _ = run(self.base("checked", NEAR=1.5, FAR=2.5))
        folder = Path(first["OUTPUT"])
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        state["conductors"][0]["status"] = "rejected"
        (folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        second, feedback = run(self.base("checked", NEAR=1.5, FAR=2.5))
        self.assertEqual(second["CONDUCTORS"], 6)
        kept = [p for p in folder.iterdir() if p.is_dir()]
        self.assertEqual(len(kept), 1)
        self.assertTrue(any(str(kept[0]) in w for w in feedback.warnings), feedback.warnings)
        # A third run finds nothing checked by hand: no second copy.
        run(self.base("checked", NEAR=1.5, FAR=2.5))
        self.assertEqual(len([p for p in folder.iterdir() if p.is_dir()]), 1)
        again, _ = run(self.base("from_kept", NEAR=1.5, FAR=2.5, REVIEW=str(kept[0])))
        self.assertEqual(again["CONDUCTORS"], 5)

    def test_24_measuring_from_checked_conductors_keeps_newer_ones(self):
        """REVIEW is a kept folder and OUTPUT the result, corrected since."""
        first, _ = run(self.base("newer", NEAR=1.5, FAR=2.5))
        folder = Path(first["OUTPUT"])
        kept = folder / "checked_before"
        kept.mkdir()
        for name in ("powerline_state.json", "powerline_points.npz", "run.json"):
            shutil.copy2(folder / name, kept / name)
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        for record in state["conductors"][:4]:
            record["status"] = "rejected"
        (folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        _, feedback = run(self.base("newer", NEAR=1.5, FAR=2.5, REVIEW=str(kept)))
        copies = [p for p in folder.iterdir() if p.is_dir() and p != kept]
        self.assertEqual(len(copies), 1)
        self.assertTrue(any(str(copies[0]) in w for w in feedback.warnings))
        saved = json.loads((copies[0] / "powerline_state.json").read_text(encoding="utf-8"))
        self.assertEqual([c["status"] for c in saved["conductors"]].count("rejected"), 4)

    def test_60_its_own_files_and_those_of_others(self):
        """The point cloud is never one of the files a run replaces, and
        files it did not make are left alone."""
        first, _ = run(self.base("own_input", WRITE_POINTS=True))
        folder = Path(first["OUTPUT"])
        near = folder / "near_points.laz"
        size = near.stat().st_size
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("own_input", INPUT=str(near)))
        self.assertIn("near_points.laz of the output folder", str(caught.exception))
        self.assertEqual(near.stat().st_size, size)
        other = self.out / "other"
        other.mkdir()
        (other / "report.html").write_text("mine", encoding="utf-8")
        (other / "run.json").write_text('{"tool": "Profiles and cross-sections"}', encoding="utf-8")
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("other", WRITE_REPORT=False))
        self.assertIn("report.html, run.json", str(caught.exception))
        self.assertEqual((other / "report.html").read_text(encoding="utf-8"), "mine")
        self.assertEqual({p.name for p in other.iterdir()}, {"report.html", "run.json"})
        # A record that was cut, or holds no object, is its own when its state lies beside it.
        for text in ('{"tool": "Power li', "[]"):
            (folder / "run.json").write_text(text, encoding="utf-8")
            again, _ = run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False))
            self.assertEqual(json.loads((folder / "run.json").read_text(encoding="utf-8"))["tool"], algorithm_module.TOOL)
        # That of another tool is not, and the message says how to go on.
        (folder / "run.json").write_text('{"tool": "Profiles and cross-sections"}', encoding="utf-8")
        with self.assertRaises(QgsProcessingException) as caught:
            run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False))
        self.assertIn("are used all the same when you choose that folder in 'Measure again", str(caught.exception))

    def test_93_a_conductor_in_no_span_is_in_the_report(self):
        """An approved piece beside the line: its close places are named."""
        first, _ = run(self.base("piece"))
        folder = Path(first["OUTPUT"])
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        k = min(state["places"], key=lambda p: p["distance"])["conductor"]
        state["conductors"][k].update({"span": -1, "status": "approved", "name": "loose 1"})
        (folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        again, _ = run(self.base("piece_two", REVIEW=str(folder), WRITE_REPORT=True))
        text = (Path(again["OUTPUT"]) / "report.html").read_text(encoding="utf-8")
        self.assertIn("Conductors in no span", text)
        self.assertIn("loose 1", text)
        self.assertIn("vegetation 2.0", text.split("Conductors in no span")[1])

    def test_96_a_review_keeps_the_wire_classes_of_its_result(self):
        """Its conductors were made from them: others are not used, and the
        log says so. The unit of the tables survives a damaged record."""
        first, _ = run(self.base("kept_classes", INPUT=str(FEET), NEAR=10.0, FAR=16.0, DISTANCE_UNIT=1))
        folder = Path(first["OUTPUT"])
        (folder / "run.json").write_text("{", encoding="utf-8")
        self.assertEqual(algorithm_module.result_unit(folder), "ft")
        values = dict(algorithm_module.update_parameters(folder, {"WIRE_CLASSES": "13, 14", "VEGETATION_CLASSES": "4, 5"}),
                      LOAD_RESULTS=False)
        self.assertEqual((values["WIRE_CLASSES"], values["VEGETATION_CLASSES"]), ("14", "4, 5"))
        self.assertEqual((values["NEAR"], values["FAR"], values["DISTANCE_UNIT"]), (10.0, 16.0, 1))
        again, feedback = run(dict(values, WIRE_CLASSES="13, 14"))
        self.assertTrue(any("wire classes stay those of the checked result (14)" in w for w in feedback.warnings))
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["settings"]["classes"]["wire"], [14])
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual((record["unit"], record["parameters"]["WIRE_CLASSES"]), ("feet", "14"))

    def test_94_unsaved_corrections_and_an_update_in_place(self):
        """The saved ones are used, the others are kept: one warning, and it
        does not say that the saved ones were left out."""
        first, _ = run(self.base("in_place"))
        folder = Path(first["OUTPUT"])
        review = module("utils.powerline_review").Review(folder)
        review.set_status(0, "rejected")
        review.save()
        review.set_status(1, "rejected")
        review.put_aside()
        _, feedback = run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False))
        said = [w for w in feedback.warnings if "not saved when QGIS closed" in w or "by hand" in w]
        self.assertEqual(len(said), 1, said)
        kept = [p for p in folder.iterdir() if p.is_dir()]
        self.assertEqual(len(kept), 1)
        self.assertTrue(any(str(kept[0]) in text for text in feedback.infos))
        self.assertTrue(any("rejected in the review and not measured: 1" in text for text in feedback.infos))
        again = module("utils.powerline_review").Review(kept[0])
        again.take_aside()
        self.assertEqual([again.conductors[k]["status"] for k in (0, 1)], ["rejected"] * 2)

    def test_61_a_folder_that_cannot_be_written(self):
        common = module("processing.tool_common")
        with self.assertRaises(QgsProcessingException) as caught:
            common.refuse_unwritable(self.out / "not" / "there")
        self.assertIn("cannot be written", str(caught.exception))
        common.refuse_unwritable(self.out)
        real, algorithm = common.refuse_unwritable, algorithm_module
        folder = self.out / "closed"
        folder.mkdir()
        try:
            algorithm.refuse_unwritable = lambda _folder: real(self.out / "not" / "there")
            with self.assertRaises(QgsProcessingException) as caught:
                run(self.base("closed"))
        finally:
            algorithm.refuse_unwritable = real
        self.assertIn("cannot be written", str(caught.exception))
        self.assertEqual(list(folder.iterdir()), [])

    def test_62_units_from_the_crs_that_was_typed(self):
        """A cloud in feet without a CRS: the CRS given for it says so."""
        plain, _ = run(self.base("crs_metres"))
        result, feedback = run(self.base("crs_feet", INPUT=str(FEET_NO_CRS), CRS="EPSG:2263"))
        a, b = ([r["closest_vegetation"] for r, _g in rows(x["GEOPACKAGE"], "spans")[0]] for x in (plain, result))
        self.assertTrue(np.allclose(a, b, atol=0.03), (a, b))
        self.assertTrue(any("(from the CRS parameter; the file" in t and "f" in t for t in feedback.infos), feedback.infos)
        self.assertFalse(any("metres are assumed" in w for w in feedback.warnings))
        record = json.loads((Path(result["OUTPUT"]) / "run.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(record["units_of_the_point_cloud"]["xy_to_m"], FOOT, places=9)

    def test_63_tables_without_a_row_have_their_header(self):
        result, _ = run(self.base("nothing", NEAR=0.3, FAR=0.4, TREES=False))
        self.assertEqual(result["PLACES"], 0)
        folder = Path(result["OUTPUT"])
        full, _ = run(self.base("something"))
        for name in ("spans.csv", "close_places.csv"):
            a, b = ((Path(x["OUTPUT"]) / name).read_text(encoding="utf-8-sig").splitlines()[0] for x in (result, full))
            self.assertEqual(a, b)
        for layer in ("close_places", "distance_lines", "treetops"):
            source = ogr.Open(str(folder / "powerlines.gpkg"))
            other = ogr.Open(full["GEOPACKAGE"])
            a, b = ([f.GetName() for f in s.GetLayerByName(layer).schema] for s in (source, other))
            self.assertEqual(a, b)
            self.assertEqual(source.GetLayerByName(layer).GetFeatureCount(), 0)
            source = other = None

    def test_64_names_with_dots_and_heights_in_another_unit(self):
        result, _ = run(self.base("dated", INPUT=str(DATED), WRITE_DXF=True))
        folder = Path(result["OUTPUT"])
        self.assertIn("2026.03.07_line_0: power line clearance", (folder / "report.html").read_text(encoding="utf-8"))
        # Plan in metres, heights in feet: the drawing has one unit.
        outputs = module("utils.powerline_outputs")
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        state["z_to_m"], state["origin"][2] = 0.3048, state["origin"][2] / 0.3048
        outputs.write_drawing(folder / "mixed.dxf", state, 6)
        lines = {}
        for name in ("powerlines_3d.dxf", "mixed.dxf"):
            source = ogr.Open(str(folder / name))
            found = [f.GetGeometryRef().Clone() for f in source.GetLayer(0) if str(f.GetField("Layer")).startswith("DIST")]
            lines[name] = [[(g.GetX(i), g.GetY(i), g.GetZ(i)) for i in (0, 1)] for g in found]
            source = None
        self.assertTrue(len(lines["mixed.dxf"]) and np.allclose(lines["mixed.dxf"], lines["powerlines_3d.dxf"], atol=1e-3))

    def test_65_settings_of_a_result(self):
        """From run.json, else from the state; and what a run does differently."""
        first, _ = run(self.base("settings", NEAR=1.5, FAR=8.0, GROUND_LIMIT=9.5, VEGETATION_CLASSES="5"))
        folder = Path(first["OUTPUT"])
        before = algorithm_module.settings_of(folder)
        (folder / "run.json").write_text('{"tool": "Profiles and cross-sections", "parameters": {"NEAR": 99}}',
                                         encoding="utf-8")
        after = algorithm_module.settings_of(folder)
        self.assertEqual(algorithm_module.differences(before, after), [])
        self.assertEqual((after["FAR"], after["VEGETATION_CLASSES"], after["DISTANCE_UNIT"]), (8.0, "5", 0))
        (folder / "run.json").unlink()
        again, feedback = run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False))
        self.assertEqual((again["PLACES"], again["LOW_GROUND"]), (first["PLACES"], first["LOW_GROUND"]))
        self.assertFalse([w for w in feedback.warnings if "other settings" in w])
        _, feedback = run({"REVIEW": str(folder), "OUTPUT": str(self.out / "settings_two"), "LOAD_RESULTS": False})
        said = [w for w in feedback.warnings if "other settings" in w]
        self.assertEqual(len(said), 1)
        self.assertIn("closest distance 3 m (it was 1.5 m)", said[0])
        # In feet, the same distances are no difference.
        same = dict(before, NEAR=1.5 / 0.3048, FAR=8.0 / 0.3048, GROUND_LIMIT=9.5 / 0.3048, DISTANCE_UNIT=1)
        self.assertEqual(algorithm_module.differences(same, before), [])
        (folder / "powerline_state.json").write_text("[]", encoding="utf-8")
        with self.assertRaises(QgsProcessingException) as caught:
            run({"REVIEW": str(folder), "OUTPUT": str(folder), "LOAD_RESULTS": False})
        self.assertIn("damaged", str(caught.exception))

    def test_66_classified_first_and_then_refused(self):
        """What the classification made is named, not denied."""
        import processing as processing_module
        algorithm = algorithm_module.PowerLineClearanceAlgorithm
        kept, real = algorithm._power_lines, processing_module.run

        def classify(name, parameters, **more):
            if name != "aeriallidar:classify_point_cloud":
                return real(name, parameters, **more)
            made = Path(parameters["OUTPUT_FOLDER"]) / "plain_0_powerlines.las"
            made.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(UNCLASSIFIED, made)
            return {"OUTPUT_FILE": str(made)}

        try:
            algorithm._power_lines = staticmethod(lambda: (3, True))
            processing_module.run = classify
            with self.assertRaises(QgsProcessingException) as caught:
                real(ALGORITHM, self.base("refused", INPUT=str(UNCLASSIFIED)), feedback=Feedback())
        finally:
            algorithm._power_lines, processing_module.run = kept, real
        said = str(caught.exception)
        self.assertIn("found no wire in it. The classified point cloud is kept", said)
        self.assertNotIn("without classifying again", said)
        self.assertIn("plain_0_powerlines.las", said)

    def test_67_the_legend_follows_the_distances(self):
        """Loaded with 8 and 12 m, run again with 3 and 5 without loading:
        the layers that come back say 3 and 5."""
        project = QgsProject.instance()
        qgis_layers.clear_project()
        first, _ = run(self.base("legend", NEAR=8.0, FAR=12.0))
        layer = QgsVectorLayer(f"{first['GEOPACKAGE']}|layername=close_places", "mine", "ogr")
        style = algorithm_module._Style("places", "8 m", "12 m")
        style.postProcessLayer(layer, None, None)
        project.addMapLayer(layer)
        layer = None
        run(self.base("legend", NEAR=3.0, FAR=5.0))
        found = [lay for lay in project.mapLayers().values() if lay.name() == "mine"]
        self.assertEqual(len(found), 1)
        labels = [c.label() for c in found[0].renderer().categories()]
        self.assertEqual(labels[:2], ["Closer than 3 m", "Closer than 5 m"])
        found = None
        qgis_layers.clear_project()

    def test_25_corrected_while_it_was_measured(self):
        """Corrections saved during the run are never written over."""
        first, _ = run(self.base("during", NEAR=1.5, FAR=2.5))
        folder = Path(first["OUTPUT"])
        path = folder / "powerline_state.json"

        class Meanwhile(Feedback):
            def pushInfo(self, text):  # noqa: N802
                super().pushInfo(text)
                if "Conductors taken from the review" in str(text):
                    state = json.loads(path.read_text(encoding="utf-8"))
                    state["conductors"][0]["status"] = "rejected"
                    path.write_text(json.dumps(state), encoding="utf-8")

        with self.assertRaises(QgsProcessingException) as caught:
            run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False), Meanwhile())
        self.assertIn("corrected while it was measured", str(caught.exception))
        state = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(state["conductors"][0]["status"], "rejected")

    def test_26_units_and_crs_stay_with_a_review(self):
        """Typed once: every later measure of the result uses them, also
        when it was started from the toolbox without them."""
        first, _ = run(self.base("typed", INPUT=str(NO_CRS), UNITS=1, CRS="EPSG:32631"))
        folder = first["OUTPUT"]
        for _turn in range(2):
            run({"REVIEW": folder, "OUTPUT": folder, "LOAD_RESULTS": False})
            again, _ = run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False))
            self.assertEqual(rows(again["GEOPACKAGE"], "spans")[1], "32631")
        record = json.loads((Path(folder) / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["parameters"]["UNITS"], 1)

    def test_68_what_was_typed_in_the_form(self):
        """Compared with what the form held at its last run, and with the
        result; classes count as well."""
        first, _ = run(self.base("typed_in", NEAR=4.5, FAR=7.0))
        folder, tool = first["OUTPUT"], algorithm_module
        base = {"NEAR": 3.0, "FAR": 5.0, "DISTANCE_UNIT": 0, "VEGETATION_CLASSES": "3, 4, 5"}
        self.assertEqual(tool.typed_in_form(base, folder), [])              # an untouched form
        held = dict(base, NEAR=4.5, FAR=7.0)
        self.assertEqual(tool.typed_in_form(held, folder, (held, folder)), [])
        both = ["closest distance", "second distance"]
        said = tool.typed_in_form(base, folder, (held, folder))             # typed back to 3 and 5
        self.assertEqual([what for what, _now, _then in said], both)
        said = tool.typed_in_form(dict(held, VEGETATION_CLASSES="1, 3,4,5"), folder, (held, folder))
        self.assertEqual(said, [("vegetation classes", "1, 3, 4, 5", "3, 4, 5")])
        # The last run was of another result: what it held says nothing about this one.
        other = dict(base, NEAR=6.0, FAR=8.0)
        for form in (other, base):
            said = tool.typed_in_form(form, folder, (other, str(self.out / "elsewhere")))
            self.assertEqual([what for what, _now, _then in said], both, form)
        self.assertEqual(tool.typed_in_form(held, folder, (other, str(self.out / "elsewhere"))), [])
        self.assertEqual(tool.typed_in_form(base, folder, (base, str(self.out / "elsewhere"))), [])
        again, _ = run(dict(tool.update_parameters(folder, dict(held, VEGETATION_CLASSES="1, 3, 4, 5")), LOAD_RESULTS=False))
        state = json.loads((Path(again["OUTPUT"]) / "powerline_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["settings"]["classes"]["vegetation"], [1, 3, 4, 5])

    def test_90_what_a_run_keeps_and_what_it_leaves(self):
        """Files it did not make in a folder that holds a result; the same
        corrections used twice; and unsaved ones when a run fails."""
        first, _ = run(self.base("a_result", WRITE_REPORT=False))
        folder = Path(first["OUTPUT"])
        (folder / "report.html").write_text("mine", encoding="utf-8")
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("a_result", WRITE_REPORT=False))
        self.assertIn("did not make: report.html", str(caught.exception))
        (folder / "report.html").unlink()
        review = module("utils.powerline_review").Review(folder)
        review.set_status(0, "rejected")
        review.save()
        for _turn in range(2):
            second, feedback = run(self.base("b_result", REVIEW=str(folder)))
            self.assertFalse([w for w in feedback.warnings if "made by hand" in w], feedback.warnings)
        self.assertEqual([p for p in Path(second["OUTPUT"]).iterdir() if p.is_dir()], [])
        review = module("utils.powerline_review").Review(folder)
        review.set_status(1, "rejected")
        review.put_aside()
        real = algorithm_module.PowerLineClearanceAlgorithm._publish
        try:
            def refuse(*_a):
                raise QgsProcessingException("in use")
            algorithm_module.PowerLineClearanceAlgorithm._publish = staticmethod(refuse)
            with self.assertRaises(QgsProcessingException):
                run(self.base("a_result"))
        finally:
            algorithm_module.PowerLineClearanceAlgorithm._publish = staticmethod(real)
        self.assertTrue((folder / "powerline_corrections.unsaved.npz").is_file())

    def test_91_the_report_names_what_was_not_measured(self):
        """Trees whose class is in no list: the first table says so, and so do
        the note of each span that has one and the warning of the run. A piece
        of wire in no span is named too."""
        result, feedback = run(self.base("not_listed", VEGETATION_CLASSES="3"))
        folder = Path(result["OUTPUT"])
        page = (folder / "report.html").read_text(encoding="utf-8")
        self.assertIn("Close to a conductor and not measured, for their class", page)
        self.assertRegex(page, r"class 5: [\d,]+ points, the closest at 2(\.\d+)? m")
        spans, _ = rows(result["GEOPACKAGE"], "spans")
        told = [r for r, _g in spans if r["note"]]
        self.assertTrue(told)
        for row in told:
            self.assertEqual(row["status"], "partly measured")
            self.assertRegex(row["note"], r"^\d+ points of class 5 lie closer than 5 m to a conductor away from its "
                                          r"supports, the closest at [234]\.\d\d m, \d+ m from S\d( \(beside a support they come to "
                                          r"[0-4]\.\d\d m, where insulators and arms look the same\))?, and were not "
                                          r"measured: their class is in none of the lists$")
            self.assertIn(row["note"], page.split("<h2>Remarks</h2>")[1])
        with open(folder / "spans.csv", encoding="utf-8-sig", newline="") as handle:
            self.assertEqual([r["span"] for r in csv.DictReader(handle) if "were not measured" in r["note"]],
                             [r["span"] for r in told])
        warning = next(w for w in feedback.warnings if "in none of the lists were not measured" in w)
        self.assertIn(". Enough of them for an object lie on " + ", ".join(r["span"] for r in told) + ". If they are",
                      warning)
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["counts"]["spans_unlisted"], [r["span"] for r in told])
        self.assertEqual(record["counts"]["spans_posts"], [])
        # What the first table says of the units, and where trees were looked for.
        self.assertRegex(page, r"Units of the point cloud</td><td class=\"text\">[^<]*metre")
        self.assertRegex(page, r"by falling</td><td class=\"text\">\d+, looked for in class 3</td>")
        self.assertNotIn("Short pieces of wire", page)
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        state["conductors"][0].update({"span": -1, "kind": "short", "status": "to check", "name": "loose 1"})
        (folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        self.assertTrue(all(isinstance(r["treetops"], int) for r, _g in spans))
        again, _ = run(self.base("with_a_piece", REVIEW=str(folder), TREES=False))
        # Trees that were not looked for: no 0, which would say that there is none.
        self.assertEqual({r["treetops"] for r, _g in rows(again["GEOPACKAGE"], "spans")[0]}, {None})
        page = (Path(again["OUTPUT"]) / "report.html").read_text(encoding="utf-8")
        self.assertIn("Treetops that could reach a conductor by falling</td><td class=\"text\">not looked for in this run",
                      page)
        self.assertNotIn("<th>Treetops that reach</th>", page)
        self.assertNotIn(">None<", page)
        self.assertIn("Short pieces of wire in no span, not measured</td><td class=\"text\">1: what is close to them is "
                      "not in the result", page)

    def test_92_cables_with_the_building_class(self):
        """A classifier took an outer cable for a building: the log, the report
        and the spans beside it say so. With every cable taken there is no
        wire, and the refusal names the reason and not the way that led there."""
        result, feedback = run(self.base("taken", INPUT=str(TAKEN)))
        folder = Path(result["OUTPUT"])
        said, = [w for w in feedback.warnings if "hang in the air in long rows" in w]
        for part in ("350 m in all", "Conductors that a classifier took for a building look like that",
                     "a line, or some of its cables, can be missing", "look at the building class there in a 3D view",
                     "'Class to give' 14 and 'Classes that may change' 6.", "with nothing for 4 m or more below them",
                     "Spans beside such rows: L1 S1-S2, L1 S2-S3."):
            self.assertIn(part, said)
        self.assertRegex(said, r"The longest row, 35\d m, is around x 5001\d\d, y 400000[234]:")
        spans, _ = rows(result["GEOPACKAGE"], "spans")
        for row, _g in spans:
            self.assertIn(row["status"], ("partly measured", "to check"))
            self.assertRegex(row["note"], r"points of the building class hang in the air beside the conductors along 1\d\d m "
                                          r"of the span: conductors that a classifier took for a building look like that")
        page = (folder / "report.html").read_text(encoding="utf-8")
        self.assertRegex(page, r"Rows of building points in the air, without a conductor</td><td class=\"text\">35\d m in all, "
                               r"the longest \(35\d m\) around x 5001\d\d, y 400000[234]:")
        counts = json.loads((folder / "run.json").read_text(encoding="utf-8"))["counts"]
        self.assertEqual((counts["air"]["rows"], counts["spans_air"]), (1, [r["span"] for r, _g in spans]))
        algorithm = algorithm_module.PowerLineClearanceAlgorithm
        kept = algorithm._power_lines
        try:
            algorithm._power_lines = staticmethod(lambda: (3, False))
            with self.assertRaises(QgsProcessingException) as caught:
                run(self.base("all_taken", INPUT=str(ALL_TAKEN), DISTANCE_UNIT=1))
            for part in ("0 points of the wire class", "hang in the air in long rows, 11", " ft in all",
                         "The free tool 'Class from polygons' can give these points the wire class: a polygon around the",
                         "'Class to give' 14 and 'Classes that may change' 6. Or classify the point cloud",
                         "locked on this computer", "Nothing was written"):
                self.assertIn(part, str(caught.exception))
            self.assertNotIn("free Airborne", str(caught.exception))
        finally:
            algorithm._power_lines = kept

    def test_98_the_log_gives_distances_as_they_were_typed(self):
        result, feedback = run(self.base("typed", NEAR=2.25, FAR=4.75, GROUND_LIMIT=8.76, VEGETATION_CLASSES=""))
        said = "\n".join(feedback.infos + feedback.warnings)
        self.assertRegex(said, r"\d+ places closer than 4\.75 m, \d+ of them closer than 2\.25 m\. Treetops that could reach "
                               r"a conductor were not looked for\.")
        self.assertRegex(said, r"(The ground is|No ground point is) closer than 8\.76 m to a conductor")
        self.assertNotRegex(said, r"4\.8 m|2\.2 m|2\.3 m|8\.8 m|in class \.")
        page = (Path(result["OUTPUT"]) / "report.html").read_text(encoding="utf-8")
        self.assertIn("by falling</td><td class=\"text\">not looked for in this run</td>", page)
        self.assertEqual({r["treetops"] for r, _g in rows(result["GEOPACKAGE"], "spans")[0]}, {None})

    def test_58_the_units_without_a_model(self):
        """Every way LinearUnits says it, with and without a sentence about the model behind it."""
        said = algorithm_module.units_text
        for text in ("metres (WKT CRS: metre; no vertical CRS, Z assumed in the same unit)",
                     "XY in US survey foot, Z in US survey foot (WKT CRS: US survey foot; no vertical CRS, Z assumed in the same unit)",
                     "XY in foot, Z in foot on a vertical axis pointing down (user override: foot; the file says metres)"):
            for tail in ("", "; converting to metres for the model",
                         "; the model is given heights in metres (-Z), the output keeps the file's Z values"):
                self.assertEqual(said(text + tail), text)
        units = module("utils.las_units").LinearUnits(FOOT, FOOT, "WKT CRS: US survey foot; no vertical CRS, Z assumed in "
                                                                 "the same unit")
        self.assertIn("for the model", units.describe())
        self.assertTrue(said(units.describe()).endswith("Z assumed in the same unit)"), units.describe())

    def test_99_what_the_log_says_of_classes_in_no_list(self):
        def found(points, held):
            return {"points": points, "at_support": held, "closest": 1.25 if points else None, "held": 0.5 if held else None}
        feedback = Feedback()
        algorithm_module.PowerLineClearanceAlgorithm._say_unlisted(
            feedback, dict({str(c): found(50, 0) for c in (1, 8, 9, 10, 11, 12, 17, 19)}, **{"7": found(5, 80), "18": found(0, 60)}),
            ["L1 S1-S2"], "4.75 m", lambda metres, digits=1: f"{metres:.{digits}f} m")
        (warning,), said = feedback.warnings, "\n".join(feedback.infos)
        self.assertIn("Points closer than 4.75 m to a conductor whose class is in none of the lists", warning)
        self.assertIn("class 12 (50, the closest at 1.25 m) and 2 more classes. Enough of them for an object lie on L1 S1-S2.",
                      warning)
        self.assertIn("145 points close to a conductor are in the noise classes (7, 18)", said)

    def test_92_heights_in_the_unit_of_a_compound_crs(self):
        """Plan in metres, heights in US feet, said by the CRS that is given."""
        from qgis.core import QgsCoordinateReferenceSystem
        crs = QgsCoordinateReferenceSystem("EPSG:32631")
        wkt = crs.toWkt(QgsCoordinateReferenceSystem.WKT1_GDAL) if hasattr(QgsCoordinateReferenceSystem, "WKT1_GDAL") else ""
        if not wkt:
            self.skipTest("no WKT 1 in this QGIS")
        whole = QgsCoordinateReferenceSystem.fromWkt(
            'COMPD_CS["both",' + wkt + ',VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",'
            '2005],UNIT["US survey foot",0.304800609601219],AXIS["Gravity-related height",UP]]]')
        if not whole.isValid():
            self.skipTest("this QGIS makes no compound CRS from that text")
        job = {}
        tool = algorithm_module.PowerLineClearanceAlgorithm()
        found = module("utils.las_units").units_from_wkt(tool._wkt(whole))
        job["crs_units"] = [found.xy_to_m, found.z_to_m]
        self.assertAlmostEqual(job["crs_units"][0], 1.0, places=9)
        self.assertAlmostEqual(job["crs_units"][1], FOOT, places=8)
        make(name="heights_feet")
        _, feedback = run(self.base("compound", INPUT=str(WORK / "heights_feet_0.las"), CRS=whole))
        self.assertTrue(any("from the CRS parameter" in t for t in feedback.infos), feedback.infos)
        state = json.loads((self.out / "compound" / "powerline_state.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(state["z_to_m"], FOOT, places=8)

    def test_69_unsaved_corrections_and_a_new_run(self):
        """They are kept apart, the message says how to use them, and a run
        with that folder says that they are not in it."""
        first, _ = run(self.base("unsaved"))
        folder = Path(first["OUTPUT"])
        review = module("utils.powerline_review").Review(folder)
        review.set_status(0, "rejected")
        review.put_aside()
        _, feedback = run(self.base("unsaved"))
        said = [w for w in feedback.warnings if "not saved when QGIS closed" in w]
        self.assertEqual(len(said), 1)
        self.assertIn("Open result...", said[0])
        kept = next(p for p in folder.iterdir() if p.is_dir())
        self.assertFalse((folder / "powerline_corrections.unsaved.npz").exists())
        _, feedback = run(self.base("unsaved_two", REVIEW=str(kept)))
        self.assertTrue(any("they are not used" in w for w in feedback.warnings), feedback.warnings)
        again = module("utils.powerline_review").Review(kept)
        again.take_aside()
        self.assertEqual(again.conductors[0]["status"], "rejected")

    def test_27_feet_left_at_three_and_five(self):
        _, feedback = run(self.base("starting_feet", INPUT=str(FEET), DISTANCE_UNIT=1))
        said = [w for w in feedback.warnings if "starting values" in w]
        self.assertEqual(len(said), 1)
        self.assertIn("3 and 5 ft (0.91 and 1.52 m)", said[0])
        _, feedback = run(self.base("one_kept", FAR=8.0))
        said = [w for w in feedback.warnings if "is the starting value" in w]
        self.assertEqual(len(said), 1)
        self.assertIn("The closest distance used, 3 m, is the starting value", said[0])
        _, feedback = run(self.base("own_feet", INPUT=str(FEET), DISTANCE_UNIT=1, NEAR=10, FAR=15))
        self.assertFalse([w for w in feedback.warnings if "starting values" in w])

    def test_28_every_conductor_rejected(self):
        """With the points near the lines asked for: a result, and it says so."""
        first, _ = run(self.base("rejected", WRITE_POINTS=True))
        folder = Path(first["OUTPUT"])
        state = json.loads((folder / "powerline_state.json").read_text(encoding="utf-8"))
        for record in state["conductors"]:
            record["status"] = "rejected"
        (folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        result, feedback = run(dict(algorithm_module.update_parameters(folder), LOAD_RESULTS=False))
        self.assertEqual((result["CONDUCTORS"], result["PLACES"]), (0, 0))
        self.assertTrue(any("every one was rejected" in w for w in feedback.warnings))
        self.assertTrue((folder / "near_points.laz").is_file())
        self.assertEqual({r["status"] for r, _g in rows(result["GEOPACKAGE"], "spans")[0]}, {"not assessed"})

    def test_22_the_point_cloud_was_moved(self):
        copy = self.out / "moved.las"
        shutil.copyfile(CLOUD, copy)
        first, _ = run(self.base("moved_result", INPUT=str(copy)))
        copy.unlink()
        with self.assertRaises(QgsProcessingException) as caught:
            run({"REVIEW": first["OUTPUT"], "OUTPUT": first["OUTPUT"], "LOAD_RESULTS": False})
        self.assertIn("your corrections are kept", str(caught.exception))
        self.assertTrue((Path(first["OUTPUT"]) / "powerline_state.json").is_file())

    def test_29_paths_relative_to_the_start_folder(self):
        """As qgis_process and scripts give them: the program of the tool
        runs in another folder, and the result keeps the path of its input."""
        start = self.out / "start"
        start.mkdir()
        shutil.copyfile(CLOUD, start / "line.las")
        shutil.copyfile(CLOUD, start / "part.las")
        before = os.getcwd()
        os.chdir(start)
        try:
            first, _ = run({"INPUT": "line.las", "OUTPUT": "result", "LOAD_RESULTS": False})
            again, _ = run({"REVIEW": "result", "OUTPUT": "result", "LOAD_RESULTS": False})
            run({"TILES": ["part.las"], "OUTPUT": "tiles", "LOAD_RESULTS": False})
        finally:
            os.chdir(before)
        for folder, name in (("result", "line.las"), ("tiles", "part.las")):
            state = json.loads((start / folder / "powerline_state.json").read_text(encoding="utf-8"))
            self.assertEqual([os.path.normcase(path) for path in state["inputs"]], [os.path.normcase(str(start / name))])
        self.assertEqual(first["SPANS"], again["SPANS"])
        self.assertTrue(Path(first["GEOPACKAGE"]).is_absolute() and Path(first["GEOPACKAGE"]).is_file())
        self.assertEqual(sorted(path.name for path in start.iterdir()), ["line.las", "part.las", "result", "tiles"])

    def test_23_tiles_of_one_name(self):
        """Two tiles called the same, in two folders, are classified into two files."""
        import processing as processing_module
        algorithm = algorithm_module.PowerLineClearanceAlgorithm
        kept, real = algorithm._power_lines, processing_module.run
        asked = []

        def classify(_name, parameters, **_more):
            asked.append(parameters["SUFFIX"])
            self.assertEqual(parameters["UNITS"], 0)            # as the file says
            made = self.out / f"made_{len(asked)}.las"
            shutil.copyfile(CLOUD, made)
            return {"OUTPUT_FILE": str(made)}

        try:
            algorithm._power_lines = staticmethod(lambda: (3, True))
            processing_module.run = classify
            tool = algorithm()
            out = tool._classify_first([Path("A/cloud.las"), Path("B/cloud.las"), Path("B/other.las")], self.out,
                                       QgsProcessingContext(), Feedback())
        finally:
            algorithm._power_lines, processing_module.run = kept, real
            # The units set in this tool are those of the classification too.
            context, setting = QgsProcessingContext(), algorithm.UNITS
            made = QgsApplication.processingRegistry().createAlgorithmById(ALGORITHM)
            for number in range(4):
                self.assertEqual(made._input_units({setting: number}, context, Feedback(), [CLOUD]), number)
            for cloud, number in ((CLOUD, 0), (NO_CRS, 3)):             # a CRS counts for a file without one
                self.assertEqual(made._input_units({"CRS": "EPSG:2263"}, context, Feedback(), [cloud]), number)
        self.assertEqual(asked, ["_powerlines", "_powerlines_2", "_powerlines"])
        self.assertEqual(len(set(out)), 3)
        for path in out:
            path.unlink()

    def test_19_layers_are_loaded_and_replaced(self):
        parameters = self.base("loaded", LOAD_RESULTS=True)
        for _turn in range(2):
            context = QgsProcessingContext()
            context.setProject(QgsProject.instance())
            algorithm = QgsApplication.processingRegistry().createAlgorithmById(ALGORITHM)
            _results, ok = algorithm.run(parameters, context, Feedback())
            self.assertTrue(ok)
            loading = context.layersToLoadOnCompletion()
            self.assertEqual(len(loading), 6)
            for source, details in loading.items():
                layer = QgsVectorLayer(source, details.name, "ogr")
                self.assertTrue(layer.isValid(), source)
                details.postProcessor().postProcessLayer(layer, context, Feedback())
                if layer.name().endswith(("spans", "conductors", "supports", "close to a conductor")):
                    self.assertEqual(layer.renderer().type(), "categorizedSymbol")
                QgsProject.instance().addMapLayer(layer)
        self.assertEqual({p.name for p in (self.out / "loaded").iterdir()},
                         set(algorithm_module.DELIVERY) - {"near_points.laz", "powerlines_3d.dxf"})

    def test_20_the_report(self):
        result, _ = run(self.base("report", SURVEY_NOTE="12 May, 18 degrees <calm>"))
        page = (Path(result["OUTPUT"]) / "report.html").read_text(encoding="utf-8")
        for part in (algorithm_module.AS_SURVEYED, "12 May, 18 degrees &lt;calm&gt;", "L1 S1-S2", "<svg", "2 measured",
                     "not a rule", "under the conductor"):
            self.assertIn(part, page)
        self.assertEqual(page.count("<svg"), 2)
        self.assertIn("Conductors as surveyed. Lengths and distances in metres.", page)
        self.assertNotIn("{", page.split("</style>")[1])
        # Heights are elevations: the ground of the scene is at 100 m.
        self.assertIn(">100<", page.replace(".0<", "<"))
        for word in ("http", "<script", "\u2014", "nan"):
            self.assertNotIn(word, page)
        result, _ = run(self.base("no_report", WRITE_REPORT=False))
        self.assertFalse((Path(result["OUTPUT"]) / "report.html").exists())


class Panels(unittest.TestCase):
    """The tool's panel and Check conductors, driven as a user does."""

    @classmethod
    def setUpClass(cls):
        write_surveys()
        cls.out = WORK / f"panel_{int(time.time())}"
        cls.out.mkdir()
        cls.result = cls.out / "result"
        run({"INPUT": str(CLOUD), "OUTPUT": str(cls.result), "LOAD_RESULTS": False})

    def setUp(self):
        qgis_layers.clear_project()
        self.iface = Interface()
        self.iface.window.show()
        self.folder = self.out / f"copy_{self._testMethodName}"
        shutil.copytree(self.result, self.folder)
        self.dock = review_module.LineReviewDock(self.iface, self.iface.window)
        self.dock.setFloating(True)
        self.dock.resize(1400, 560)
        self.dock.show()
        self.assertTrue(self.dock.open_folder(str(self.folder)))
        QCoreApplication.processEvents()

    def tearDown(self):
        if self.dock.review is not None:
            self.dock.review.changed = False
        self.dock.shutdown()
        self.dock.close()
        self.dock.deleteLater()
        self.iface.window.close()
        QCoreApplication.processEvents()

    # -- the mouse --------------------------------------------------------
    @staticmethod
    def at(view, x, y):
        px, py = view.to_pixel(x, y)
        return QPointF(round(px), round(py))

    @staticmethod
    def mouse(view, kind, place):
        """A mouse event as Qt sends it (without a screen, QTest moves the
        pointer but the widget hears nothing of it)."""
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        kinds = {"press": (QEvent.Type.MouseButtonPress, left, left), "move": (QEvent.Type.MouseMove, none, left),
                 "release": (QEvent.Type.MouseButtonRelease, left, none)}
        event, button, buttons = kinds[kind]
        QCoreApplication.sendEvent(view, QMouseEvent(event, place, QPointF(view.mapToGlobal(place.toPoint())),
                                                     button, buttons, Qt.KeyboardModifier.NoModifier))
        QCoreApplication.processEvents()

    def click(self, view, x, y):
        self.mouse(view, "press", self.at(view, x, y))
        self.mouse(view, "release", self.at(view, x, y))

    def drag(self, view, x0, y0, x1, y1):
        self.mouse(view, "press", self.at(view, x0, y0))
        for share in (0.3, 0.7, 1.0):
            self.mouse(view, "move", self.at(view, x0 + share * (x1 - x0), y0 + share * (y1 - y0)))
        self.mouse(view, "release", self.at(view, x1, y1))

    def height(self, k, u):
        path, _seen = self.dock.review.path(k, self.dock.frame)
        order = np.argsort(path[:, 0])
        return tuple(float(np.interp(u, path[order, 0], path[order, i])) for i in (1, 2))

    # -- looking ----------------------------------------------------------
    def test_30_it_opens_on_a_span(self):
        dock = self.dock
        self.assertEqual(dock.tree.topLevelItemCount(), 2)
        self.assertEqual(len(dock.profile.curves), 3)
        self.assertEqual(len(dock.section.curves), 3)
        self.assertGreater(len(dock.profile.points), 1000)
        self.assertEqual(dock.places.rowCount(), 2)
        self.assertFalse(dock.save_button.isEnabled())
        self.assertFalse(dock.grab().isNull())
        self.assertGreater(len(dock._bands), 3)
        # The cross-section shows the cables where the curves are.
        for curve in dock.section.curves:
            v, z = self.height(curve.key, dock.station)
            self.assertAlmostEqual(curve.xy[0][0], v, delta=0.01)
            self.assertAlmostEqual(curve.xy[0][1], z, delta=0.01)

    def test_31_the_section_moves_with_every_control(self):
        dock = self.dock
        dock.slider.setValue(250)
        self.assertAlmostEqual(dock.station, 0.25 * dock.frame.length, delta=0.2)
        dock.station_spin.setValue(33.0)
        self.assertAlmostEqual(dock.station, 33.0, delta=1e-6)
        x0, x1, y0, y1 = dock.profile.range
        self.click(dock.profile, 60.0, y1 - 0.02 * (y1 - y0))          # above the cables: a free place
        self.assertAlmostEqual(dock.station, 60.0, delta=0.6)
        self.drag(dock.profile, dock.station, y1 - 0.03 * (y1 - y0), 90.0, y1 - 0.03 * (y1 - y0))
        self.assertAlmostEqual(dock.station, 90.0, delta=0.6)

    def test_32_a_close_place_is_shown(self):
        dock = self.dock
        dock.places.selectRow(0)
        QCoreApplication.processEvents()
        self.assertIn("vegetation 2.0", dock.message.text())
        self.assertEqual(len(dock.section.links), 1)
        self.assertAlmostEqual(dock.station, 90.0, delta=3.0)

    def test_96_a_marked_place_is_not_its_conductor(self):
        """Whoever finds a close place false must not reject the cable behind
        it with the same button or key."""
        dock, review = self.dock, self.dock.review
        status = [c["status"] for c in review.conductors]
        own = (dock.approve_button, dock.reject_button, dock.leave_button, dock.only_button, dock.divide_button,
               dock.join_button)
        for row in (0, 1):
            dock.places.selectRow(row)
            QCoreApplication.processEvents()
            dock.places.cellClicked.emit(row, 0)            # (a click sends both)
            self.assertTrue(dock.on_place)
            self.assertIn("click its curve first", dock.message.text())
            self.assertFalse(any(button.isEnabled() for button in own))
            self.assertEqual(dock.profile.handles, [])
            dock._approve()
            dock._reject()
            self.assertEqual(([c["status"] for c in review.conductors], review.undo_stack), (status, []))
        # A click on the curve of the cable: from there on the buttons act on it.
        k = dock.selected
        curve = next(c for c in dock.section.curves if c.key == k)
        self.click(dock.section, *curve.xy[0])
        self.assertEqual((dock.selected, dock.on_place), (k, False))
        self.assertTrue(dock.reject_button.isEnabled() and dock.profile.handles)
        dock.reject_button.click()
        self.assertEqual(review.conductors[k]["status"], "rejected")
        # So does a click on its row, or on the row of a span; and undo goes to the conductor.
        dock.places.selectRow(0)
        QCoreApplication.processEvents()
        dock.places.cellClicked.emit(0, 0)
        self.assertTrue(dock.on_place)
        dock._undo()
        self.assertFalse(dock.on_place)
        self.assertEqual(review.conductors[k]["status"], status[k])
        dock.places.cellClicked.emit(0, 0)
        dock._on_tree(dock._item_of(k))
        self.assertTrue(not dock.on_place and dock.reject_button.isEnabled())

    def test_33_a_span_that_may_lack_a_conductor(self):
        dock = self.dock
        # One cable of the second span is no conductor: the first one has more.
        dock.select(dock.review.members(1)[0])
        dock.reject_button.click()
        self.assertEqual((dock.span, dock.on_span), (1, True))
        self.assertIn("2 conductor(s), but 3 in the span next to it", dock.message.text())
        self.assertIn("add the conductor with 'Add conductor', or click Approve", dock.message.text())
        # The question is about the span: no button acts on one of its conductors.
        for button in (dock.reject_button, dock.leave_button, dock.only_button, dock.divide_button, dock.join_button):
            self.assertFalse(button.isEnabled())
        status = [c["status"] for c in dock.review.conductors]
        dock._reject()
        dock.approve_button.click()
        self.assertEqual([c["status"] for c in dock.review.conductors], status)
        self.assertEqual(dock.review.spans[1]["accepted"], [{"kind": "missing", "have": 2, "want": 3}])
        self.assertFalse(dock.next_button.isEnabled())
        self.assertEqual(dock.review.span_status(1), "measured")
        # One more is gone: that was not accepted.
        dock.select(dock.review.members(1)[1])
        self.assertTrue(dock.reject_button.isEnabled())
        dock.reject_button.click()
        self.assertEqual(dock.review.span_status(1), "to check")

    def test_70_the_section_is_seen_along_the_line(self):
        """What is on the right of somebody walking from S1 to S2 is drawn on
        the right, and labelled growing to the right."""
        dock = self.dock
        view = dock.section
        self.assertIn("looking from S1 to S2", view.title)
        left, right = view.to_pixel(3.0, 0.0)[0], view.to_pixel(-3.0, 0.0)[0]
        self.assertLess(left, right)
        for x, y in ((3.0, 12.0), (-2.0, 9.0)):
            back = view.to_value(*view.to_pixel(x, y))
            self.assertAlmostEqual(back[0], x, delta=1e-9)
            self.assertAlmostEqual(back[1], y, delta=1e-9)
        self.assertEqual(view.sides, ("left", "right"))
        # Dragging moves the drawing with the mouse.
        x0 = view.range[0]
        a = self.at(view, *view.to_value(view.width() * 0.5, view.height() * 0.3))
        self.mouse(view, "press", a)
        self.mouse(view, "move", QPointF(a.x() + 40, a.y()))
        self.mouse(view, "release", QPointF(a.x() + 40, a.y()))
        self.assertGreater(view.range[0], x0)

    def test_71_undo_shows_what_it_undid(self):
        dock = self.dock
        k = dock.review.members(1)[2]
        dock.select(k)
        dock.reject_button.click()
        dock.show_span(0)
        dock.undo_button.click()
        self.assertEqual((dock.span, dock.selected, dock.on_span), (1, k, False))
        self.assertIn(dock.review.conductors[k]["name"], dock.message.text())
        self.assertEqual(dock.tree.currentItem().data(0, review_module._ROLE), ("conductor", k))
        dock.redo_button.click()
        self.assertEqual(dock.review.conductors[k]["status"], "rejected")
        self.assertEqual(dock.selected, k)

    def test_72_the_marked_row_is_what_the_buttons_act_on(self):
        """In any order of clicks (300 of them, always the same)."""
        import random
        dock, chance = self.dock, random.Random(11)
        role = review_module._ROLE

        def row():
            found = []
            for i in range(dock.tree.topLevelItemCount()):
                top = dock.tree.topLevelItem(i)
                found += [top] + [top.child(j) for j in range(top.childCount())]
            dock.tree.setCurrentItem(chance.choice(found))

        actions = [row, row, dock.approve_button.click, dock.reject_button.click, dock.next_button.click,
                   dock.undo_button.click, dock.redo_button.click, dock.divide_button.click,
                   lambda: dock.set_station(chance.uniform(20, 150)), lambda: dock.places.selectRow(chance.randrange(2))]
        for _ in range(300):
            before = [(c["status"], c["drawn"]) for c in dock.review.conductors]
            marked = dock.tree.currentItem().data(0, role) if dock.tree.currentItem() is not None else None
            action = chance.choice(actions)
            action()
            if action in (dock.approve_button.click, dock.reject_button.click) and marked is not None:
                after = [(c["status"], c["drawn"]) for c in dock.review.conductors]
                changed = [i for i, (a, b) in enumerate(zip(before, after)) if a[0] != b[0]]
                if marked[0] == "span":
                    self.assertEqual(changed, [])
                else:
                    self.assertLessEqual(len([i for i in changed if i != marked[1]
                                              and after[i][0] in ("approved", "rejected")]), 0, (marked, changed))
            item = dock.tree.currentItem()
            if item is not None and dock.selected is not None:
                wanted = ("span", dock.span) if dock.on_span else ("conductor", dock.selected)
                self.assertEqual(item.data(0, role), wanted)

    def test_81_a_span_row_stays_the_target(self):
        """The question of a span, then Add conductor given up or refused:
        Approve is still the answer to the question, and no key acts on a
        conductor. The heading of the loose wires stands for none."""
        dock = self.dock
        dock.select(dock.review.members(1)[0])
        dock.reject_button.click()
        self.assertTrue(dock.on_span)
        before = [c["status"] for c in dock.review.conductors]
        dock.add_button.click()
        dock._stop_modes()
        dock._reject()
        self.assertEqual([c["status"] for c in dock.review.conductors], before)
        dock.add_button.click()
        for u, z in ((12.0, 20.0), (85.0, 26.0), (165.0, 20.0)):
            dock.set_station(u)
            dock._on_section_click(5.0, z)
        self.assertIn("No cable passes", dock.message.text())
        self.assertTrue(dock.on_span)
        dock.approve_button.click()
        self.assertEqual([c["status"] for c in dock.review.conductors], before)
        self.assertEqual(len(dock.review.spans[1]["accepted"]), 1)
        # A piece of wire in no span.
        dock.review._remember("test")
        dock.review._edit(0).update({"span": -1, "kind": "short", "status": "to check"})
        dock.review._forget()
        dock._fill()
        heading = dock.tree.topLevelItem(dock.tree.topLevelItemCount() - 1)
        self.assertEqual(heading.text(0), "Loose wires")
        dock.tree.setCurrentItem(heading)
        for button in (dock.approve_button, dock.reject_button, dock.leave_button):
            self.assertFalse(button.isEnabled())
        self.assertTrue(dock.next_button.isEnabled())
        # Its points are on no conductor of the span now: the span is asked about first.
        dock.next_button.click()
        self.assertEqual((dock.span, dock.on_span), (0, True))
        self.assertIn("on no conductor", dock.message.text())
        dock.approve_button.click()
        dock.next_button.click()
        self.assertEqual(dock.selected, 0)
        self.assertIn("Approve has it measured", dock.message.text())

    def test_82_another_result_that_cannot_be_opened(self):
        """The one that is open stays as it is, with its corrections."""
        dock = self.dock
        dock.reject_button.click()
        broken = self.out / "broken"
        broken.mkdir(exist_ok=True)
        (broken / "powerline_state.json").write_text("{", encoding="utf-8")
        (broken / "powerline_points.npz").write_bytes(b"")
        asked = []
        real = review_module.QMessageBox.question
        try:
            review_module.QMessageBox.question = staticmethod(lambda *a: asked.append(a[2]))
            self.assertFalse(dock.open_folder(str(broken)))
        finally:
            review_module.QMessageBox.question = real
        self.assertEqual(asked, [])
        self.assertTrue(dock.review.changed and dock.save_button.isEnabled())
        self.assertIn("could not be opened", dock.message.text())

    def test_95_the_points_are_damaged_and_saved_again(self):
        """Save writes both files: the result opens, and nothing says that it
        cannot be read. A folder that is gone leaves no rows behind."""
        dock = self.dock
        k = dock.selected
        dock.reject_button.click()
        (self.folder / "powerline_points.npz").write_bytes(b"nothing")
        self.answer("Save")
        self.assertEqual(dock.review.conductors[k]["status"], "rejected")
        self.assertNotIn("could not be opened", dock.message.text())
        dock.approve_button.click()
        real = review_module.QMessageBox.question
        try:
            review_module.QMessageBox.question = staticmethod(lambda *a: review_module.QMessageBox.StandardButton.Discard)
            dock.close()
        finally:
            review_module.QMessageBox.question = real
        shutil.rmtree(self.folder)
        dock.show()
        QCoreApplication.processEvents()
        self.assertTrue(wait_for(lambda: "could not be opened" in dock.message.text(), 5), dock.message.text())
        self.assertEqual((dock.review, dock.tree.topLevelItemCount()), (None, 0))
        self.assertFalse(dock.approve_button.isEnabled() or dock.save_button.isEnabled() or dock.update_button.isEnabled())

    def test_86_the_open_result_is_damaged_on_disk(self):
        """The message names the folder of the saved corrections; discarded
        ones do not stay on the screen."""
        dock = self.dock
        buttons = review_module.QMessageBox.StandardButton
        real = review_module.QMessageBox.question
        for answer in (buttons.Save, buttons.Discard):
            shutil.rmtree(self.folder)
            shutil.copytree(self.result, self.folder)
            self.assertTrue(dock.open_folder(str(self.folder)))
            dock.reject_button.click()
            (self.folder / "powerline_state.json").write_text("{", encoding="utf-8")
            try:
                review_module.QMessageBox.question = staticmethod(lambda *a, answer=answer: answer)
                self.assertFalse(dock.open_folder(str(self.folder)))
            finally:
                review_module.QMessageBox.question = real
            self.assertIn("could not be opened", dock.message.text())
            if answer == buttons.Save:
                kept = next(p for p in self.folder.iterdir() if p.is_dir())
                self.assertIn(str(kept), dock.message.text())
                continue
            self.assertEqual((dock.review, dock.tree.topLevelItemCount(), dock.places.rowCount()), (None, 0, 0))
            self.assertFalse(dock.save_button.isEnabled() or dock.reject_button.isEnabled() or dock._bands)
            self.assertFalse(dock.grab().isNull())
        self.assertTrue(dock.open_folder(str(self.result)))
        self.assertEqual(dock.tree.topLevelItemCount(), 2)

    def test_87_a_span_where_no_line_hangs(self):
        """Every cable of a span rejected: the row asks, Reject puts it away."""
        dock = self.dock
        for k in dock.review.members(1):
            dock.select(k)
            dock.reject_button.click()
        dock.show_span(1)
        dock._ask_about(1)
        self.assertIn("Reject: no line hangs between these supports", dock.message.text())
        self.assertTrue(dock.reject_button.isEnabled())
        dock.reject_button.click()
        self.assertEqual(dock.review.spans[1]["accepted"], [{"kind": "empty", "gone": True}])
        self.assertFalse(dock.review.is_empty(1))
        self.assertEqual(dock.review.span_status(1), "not assessed")
        self.assertIn("goes at the next update", dock.review.reasons(1)[0])
        dock.undo_button.click()
        self.assertTrue(dock.review.is_empty(1))
        # Approve keeps the row.
        dock.show_span(1)
        dock._ask_about(1)
        dock.approve_button.click()
        self.assertEqual(dock.review.spans[1]["accepted"], [{"kind": "empty"}])
        self.assertIn("(accepted in the review)", dock.review.reasons(1)[0])
        self.assertIn("stays in the result as not assessed", dock.message.text())

    def join_over_a_gap(self, choose):
        """Two halves of a cable, 65 m apart: each is in an open span."""
        folder = self.out / "gap"
        if not folder.exists():
            run({"INPUT": str(GAP), "OUTPUT": str(folder), "LOAD_RESULTS": False})
        copy = self.out / f"gap_{self._testMethodName}"
        shutil.copytree(folder, copy)
        dock = self.dock
        self.assertTrue(dock.open_folder(str(copy)))
        review = dock.review
        opened = [i for i, s in enumerate(review.spans) if min(s["supports"]) < 0]
        self.assertEqual(len(opened), 2, [s["name"] for s in review.spans])
        k = review.members(opened[0])[1]
        dock.select(k)
        length = dock.frame.length
        dock.join_button.click()
        self.assertEqual(len(dock._parts), 1)               # of three cables beyond the gap, the one that fits
        other = dock._parts[0]
        self.assertEqual(review.conductors[other]["span"], opened[1])
        self.assertIn(review.conductors[other]["name"], dock.message.text())
        self.assertIn(other, [curve.key for curve in dock.profile.curves])
        choose(other)
        self.assertTrue(wait_for(lambda: dock.message.text() == "Joined.", 5), dock.message.text())
        joined = dock.selected
        self.assertGreater(review.conductors[joined]["drawn"][1] - review.conductors[joined]["drawn"][0], 170.0)
        # The view goes with it: to the span between the two supports.
        self.assertEqual(dock.span, review.conductors[joined]["span"])
        self.assertGreaterEqual(min(review.spans[dock.span]["supports"]), 0)
        self.assertGreater(dock.frame.length, length + 60)
        self.assertFalse(dock._parts or dock._second is not None or dock.join_button.isChecked())
        self.assertFalse(review.conductors[joined].get("goes_on"))
        dock.undo_button.click()
        self.assertEqual(len([i for i, s in enumerate(dock.review.spans) if min(s["supports"]) < 0]), 2)
        self.assertLess(dock.frame.length, length + 5)

    def test_88_joined_over_a_gap_with_a_click(self):
        def click(other):
            path, _seen = self.dock.review.path(other, self.dock.frame)
            u, z = path[len(path) // 2][[0, 2]]
            self.click(self.dock.profile, float(u), float(z))
        self.join_over_a_gap(click)

    def test_89_joined_over_a_gap_with_a_row(self):
        def row(other):
            self.dock.tree.setCurrentItem(self.dock._item_of(other))
        self.join_over_a_gap(row)

    def test_97_another_line_crosses_a_span_without_conductors(self):
        """Only its cables pass the cross-section there: the result opens,
        and the row can be chosen. The heading of the loose wires leaves
        nothing to drag."""
        dock, review = self.dock, self.dock.review
        dock.select(review.members(1)[0])
        state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
        # The conductors of the first span belong to another line that lies there; the span has none.
        spans = state["spans"]
        spans.append(dict(spans[0], name="L9 S1-S2", line="L9"))
        for record in state["conductors"]:
            if record["span"] == 0:
                record["span"] = len(spans) - 1
        (self.folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        self.assertTrue(dock.open_folder(str(self.folder)))
        dock.show_span(0)
        dock._ask_about(0)
        self.assertGreater(len(dock.section.curves), 0)
        self.assertIn("no wire point lies", dock.message.text())
        self.assertFalse(dock.grab().isNull())
        dock._on_handle(0, 5.0, 12.0)
        self.assertFalse(dock.review.changed)

    def test_83_saved_apart_with_new_numbers(self):
        """After a join, a save in another place: every row still stands for
        its own conductor."""
        dock = self.dock
        dock.set_station(80.0)
        dock.divide_button.click()
        k = dock.selected
        other = next(c for c in dock.review.members(0) if c != k and dock.review.conductors[c]["fit"] == "divided")
        self.assertTrue(dock._change(lambda: dock.review.join(max(k, other), min(k, other)), "Joined."))
        state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
        state["seconds"] = 1
        (self.folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        self.assertTrue(dock.save())
        self.assertIn("saved with the result they belong to", dock.message.text())
        names = [c["name"] for c in dock.review.conductors]
        self.assertEqual(len(names), 6)
        for i in range(dock.tree.topLevelItemCount()):
            top = dock.tree.topLevelItem(i)
            for j in range(top.childCount()):
                kind, number = top.child(j).data(0, review_module._ROLE)
                self.assertEqual((kind, names[number]), ("conductor", f"{top.text(0)} / {top.child(j).text(0)}"))
        # Another result is opened without that message.
        self.assertTrue(dock.open_folder(str(self.result)))
        self.assertNotIn("was replaced", dock.message.text())

    def test_84_the_lock_holds_for_the_folder(self):
        dock = self.dock
        dock.set_measuring(True)
        self.assertTrue(dock.open_folder(str(self.folder)))         # "Check conductors" of the tool, during the run
        self.assertFalse(dock.reject_button.isEnabled() or dock.update_button.isEnabled())
        self.assertIn("being measured again", dock.message.text())
        self.assertTrue(dock.open_folder(str(self.result)))
        self.assertTrue(dock.reject_button.isEnabled())
        dock.set_measuring(False)
        self.assertTrue(dock.open_folder(str(self.folder)))
        self.assertTrue(dock.reject_button.isEnabled())

    def test_85_the_legend_has_the_colours_of_the_points(self):
        from qgis.PyQt.QtGui import QColor
        theme = module("gui.theme")
        real = theme.surface
        try:
            for ink, paper in (("#0e0e0e", "#727272"), ("#dddddd", "#222222"), ("#000000", "#f0f0f0")):
                theme.surface = lambda ink=ink, paper=paper: (QColor(ink), QColor(paper))
                self.dock._show_legend()
                drawn = module("gui.section_view").shown_colours(
                    [review_module.KIND_COLOURS["vegetation"]], self.dock.section._colours_of_theme()[1])[0]
                self.assertIn(QColor(*(int(v) for v in drawn)).name(), self.dock.legend.text())
        finally:
            theme.surface = real

    def test_73_a_box_takes_what_is_drawn_in_it(self):
        """Near a support the cable slants: its points are drawn moved to the
        station, and a box around the drawing takes all of them."""
        dock = self.dock
        dock.thickness_spin.setValue(10.0)
        dock.set_station(12.0)
        k = dock.selected
        index, moved = dock._cut
        own = dock.review.owner[index] == k
        v, z = moved[own][:, 1], moved[own][:, 2]
        self.assertLess(float(np.ptp(z)), 0.4)
        before = len(dock.review.points_of(k))
        dock.leave_button.click()
        dock._on_box("section", v.min() - 0.1, z.min() - 0.1, v.max() + 0.1, z.max() + 0.1)
        self.assertEqual(before - len(dock.review.points_of(k)), int(own.sum()))

    def test_74_a_box_in_the_profile_takes_one_cable(self):
        """Cables side by side lie on each other in the profile: the free
        points of the other one stay where they are."""
        dock = self.dock
        k, other = dock.review.members(0)[:2]
        dock.review._remember("test")
        dock.review._give(dock.review.points_of(other), -1)
        dock.review._edit(other).update({"deleted": True, "status": "rejected"})
        dock.review._forget()
        dock.select(k)
        before = len(dock.review.points_of(k))
        across = self.height(k, 90.0)[0]
        dock.only_button.click()
        dock._on_box("profile", -5.0, 0.0, 200.0, 60.0)
        self.assertAlmostEqual(len(dock.review.points_of(k)), before, delta=60)
        self.assertAlmostEqual(self.height(k, 90.0)[0], across, delta=0.05)

    def test_75_a_click_far_from_points_is_a_guess(self):
        dock = self.dock
        dock.add_button.click()
        for u in (12.0, 85.0, 165.0):
            dock._on_profile_click(u, 40.0 + (u - 85.0) ** 2 / 2000.0)
            if len(dock.picking):
                self.assertIn("a guess", dock.message.text())
        self.assertIn("three places only: no wire point lies on it", dock.message.text())
        self.assertIn("across the line is a guess", dock.message.text())
        # Near a point, the place is that of the point.
        dock.add_button.click()
        _index, wire, _owner = dock._wire()
        i = int(np.argmin(np.abs(wire[:, 0] - 60.0)))
        dock._on_profile_click(float(wire[i, 0]), float(wire[i, 2]) + 0.05)
        self.assertLess(float(np.min(np.linalg.norm(wire - dock.picking[0], axis=1))), 1e-9)

    def test_76_reasons_can_be_read(self):
        dock = self.dock
        dock.review._remember("test")
        dock.review._edit(0).update({"reasons": ["40 m without points", "drawn 12 m beyond its points"], "status": "to check"})
        dock.review._forget()
        dock._fill()
        dock.select(1)
        dock.next_button.click()
        self.assertIn("40 m without points; drawn 12 m beyond its points", dock.message.text())
        self.assertIn("40 m without points", dock.tree.currentItem().toolTip(2))
        dock.unit = "ft"
        dock._fill()
        dock._tell_conductor(0)
        self.assertIn("131 ft without points", dock.message.text().replace("131 Ft", "131 ft"))
        # An instruction goes when its mode ends.
        dock.join_button.click()
        self.assertIn("click the curve of the other part", dock.message.text())
        dock._stop_modes()
        self.assertEqual(dock.message.text(), "")

    def test_77_the_map_without_the_layers(self):
        """The CRS comes from the result: the marks are where the line is."""
        from qgis.core import QgsCoordinateReferenceSystem
        canvas = self.iface.canvas
        canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
        self.dock.show_span(1)
        x = self.dock._bands[0].getPoint(0, 0).x()
        self.assertTrue(334000 - 1000 < x < 334000 + 1000, x)
        # A result without a CRS is drawn as its layers are: in its own coordinates.
        record = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        record.update(crs=None, crs_wkt="")
        (self.folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
        self.dock._crs_of = None
        self.dock.show_span(1)
        self.assertGreater(self.dock._bands[0].getPoint(0, 0).x(), 499000)

    def test_78_every_theme_has_an_opaque_paper(self):
        """Themes with a style sheet leave the palette transparent: nothing of
        an earlier drawing may stay, and curves must be seen."""
        from qgis.PyQt.QtGui import QColor, QImage, QPainter
        theme = module("gui.theme")
        view, real = self.dock.section, theme.surface
        try:
            for ink, paper in (("#dddddd", "#1e1e2e"), ("#0e0e0e", "#6a6a6a"), ("#000000", "#f0f0f0")):
                theme.surface = lambda ink=ink, paper=paper: (QColor(ink), QColor(paper))
                view._image = None
                first = view.grab().toImage()
                again = QImage(first)
                painter = QPainter(again)
                view.render(painter)
                painter.end()
                self.assertEqual(first, again)
                got_ink, got_paper, frame = view._colours_of_theme()
                self.assertEqual({c.alpha() for c in (got_ink, got_paper, frame)}, {255})
                self.assertGreaterEqual(theme.contrast(got_ink, got_paper), 3.0)
        finally:
            theme.surface = real
            view._image = None

    def test_79_after_discard_the_result_is_read_again(self):
        dock = self.dock
        dock.reject_button.click()
        k = next(i for i, c in enumerate(dock.review.conductors) if c["status"] == "rejected")
        real = review_module.QMessageBox.question
        try:
            review_module.QMessageBox.question = staticmethod(
                lambda *a: review_module.QMessageBox.StandardButton.Discard)
            dock.close()
        finally:
            review_module.QMessageBox.question = real
        self.assertIsNone(dock.review)
        dock.show()
        self.assertTrue(wait_for(lambda: dock.review is not None, 10))
        self.assertEqual(dock.review.conductors[k]["status"], "ok")
        self.assertFalse(dock.save_button.isEnabled())

    def test_80_the_opening_sentence_is_true(self):
        """Without ground, or with approved remarks, it does not say that all is well."""
        dock = self.dock
        self.assertIn("without a remark", dock.message.text())
        state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
        for span in state["spans"]:
            span["ground_seen"], span["ground_gap"] = 0.0, 100.0
        state["conductors"][0].update(status="approved", reasons=["40 m without points"])
        (self.folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        self.assertTrue(dock.open_folder(str(self.folder)))
        said = dock.message.text()
        self.assertNotIn("without a remark.", said)
        self.assertIn("2 partly measured", said)
        self.assertIn("Approved with a remark: 1", said)
        self.assertIn("does not mean that nothing is close", said)
        self.assertIn("Nothing is left to answer.", said)
        # Not while a piece of wire waits for an answer.
        review = dock.review
        review._remember("test")
        review._edit(0).update({"span": -1, "kind": "short", "status": "to check"})
        review._forget()
        for span in review.spans_to_check():
            review.approve_span(span)
        self.assertEqual((review.left_to_check(), review.spans_to_check(), review.loose_to_check()), ([], [], [0]))
        said = dock._opening()
        self.assertIn("Short pieces of wire in no span, not measured: 1. They are at the end of the list: approve one to "
                      "have it measured, or reject it.", said)
        self.assertNotIn("Nothing is left", said)
        dock._refresh_buttons()
        self.assertTrue(dock.next_button.isEnabled())
        dock.review.changed = False

    # -- correcting -------------------------------------------------------
    def test_34_the_axis_shows_elevations(self):
        self.assertAlmostEqual(self.dock.profile.base, self.dock.review.state["origin"][2], delta=1e-6)

    def test_35_unsaved_corrections_survive_the_end_of_qgis(self):
        dock = self.dock
        k = dock.selected
        dock.reject_button.click()
        dock.shutdown()                                   # as when the plugin is unloaded
        asked = []
        real = review_module.QMessageBox.question
        try:
            review_module.QMessageBox.question = staticmethod(
                lambda *a: asked.append(a[2]) or review_module.QMessageBox.StandardButton.Yes)
            self.assertTrue(dock.open_folder(str(self.folder)))
        finally:
            review_module.QMessageBox.question = real
        self.assertEqual(len(asked), 1)
        self.assertEqual(dock.review.conductors[k]["status"], "rejected")
        self.assertTrue(dock.save_button.isEnabled())
        self.assertIn("unsaved corrections are back", dock.message.text())

    def answer(self, button):
        """Open the result again, answering its question; returns the question."""
        buttons, asked = review_module.QMessageBox.StandardButton, []
        real = review_module.QMessageBox.question
        try:
            review_module.QMessageBox.question = staticmethod(
                lambda *a: asked.append(a[2]) or getattr(buttons, button))
            self.assertTrue(self.dock.open_folder(str(self.folder)))
        finally:
            review_module.QMessageBox.question = real
        return asked

    def test_36_unsaved_corrections_can_wait(self):
        """Esc in the question deletes nothing; what does not fit any more is
        said last and kept; No deletes."""
        dock = self.dock
        aside = self.folder / "powerline_corrections.unsaved.npz"
        dock.reject_button.click()
        dock.shutdown()
        self.assertEqual(len(self.answer("Cancel")), 1)
        self.assertTrue(aside.is_file() and not dock.review.changed)
        self.assertIn("offered again", dock.message.text())
        # Something else is saved: they go into a folder of their own, and can be taken back there.
        dock.select(3)
        dock.reject_button.click()
        self.assertTrue(dock.save())
        kept = next(p for p in self.folder.iterdir() if p.is_dir())
        self.assertIn(str(kept), dock.message.text())
        self.assertFalse(aside.is_file())
        os.replace(kept / aside.name, aside)
        os.replace(kept / "powerline_state.json", self.folder / "powerline_state.json")
        os.replace(kept / "powerline_points.npz", self.folder / "powerline_points.npz")
        # Take them back, then discard: they are not offered a third time.
        self.answer("Yes")
        self.assertTrue(dock.review.changed)
        self.assertEqual(len(self.answer("Discard")), 1)
        self.assertFalse(aside.is_file())
        dock.reject_button.click()
        dock.shutdown()
        state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
        state["seconds"] = 1
        (self.folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        self.answer("Yes")
        self.assertIn("belong to an earlier result", dock.message.text())
        self.assertTrue(aside.is_file() and not dock.review.changed)
        self.answer("No")
        self.assertFalse(aside.is_file())

    def test_37_nothing_is_corrected_while_it_is_measured(self):
        dock = self.dock
        dock.set_measuring(True)
        for button in (dock.approve_button, dock.reject_button, dock.add_button, dock.save_button, dock.update_button,
                       dock.undo_button, dock.divide_button):
            self.assertFalse(button.isEnabled())
        before = json.dumps(dock.review.conductors, default=str)
        dock._reject()
        dock._on_handle(0, 1.0, 30.0)
        asked = []
        dock.update_requested.connect(asked.append)
        dock._update_distances()
        self.assertEqual(json.dumps(dock.review.conductors, default=str), before)
        self.assertEqual(asked, [])
        dock.set_measuring(False, "It failed.")
        self.assertTrue(dock.reject_button.isEnabled() and dock.message.text() == "It failed.")

    def test_38_a_result_replaced_while_it_was_open(self):
        """The tool ran into the folder that is open with unsaved corrections:
        they are saved apart, and the new result stays as it is."""
        dock = self.dock
        k = dock.selected
        dock.reject_button.click()
        run({"INPUT": str(CLOUD), "OUTPUT": str(self.folder), "LOAD_RESULTS": False, "NEAR": 1.0, "FAR": 2.5})
        new = (self.folder / "powerline_state.json").read_bytes()
        self.assertEqual(len(self.answer("Save")), 1)
        self.assertEqual((self.folder / "powerline_state.json").read_bytes(), new)
        kept = [p for p in self.folder.iterdir() if p.is_dir()]
        self.assertEqual(len(kept), 1)
        self.assertIn(str(kept[0]), dock.message.text())
        state = json.loads((kept[0] / "powerline_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["conductors"][k]["status"], "rejected")
        self.assertEqual(dock.review.conductors[k]["status"], "ok")
        # With the settings of the result they belong to, not of the new one.
        self.assertEqual(algorithm_module.settings_of(kept[0])["NEAR"], 3.0)
        self.assertEqual(algorithm_module.settings_of(self.folder)["NEAR"], 1.0)

    def test_40_approve_reject_undo(self):
        dock = self.dock
        k = dock.selected
        dock.reject_button.click()
        self.assertEqual(dock.review.conductors[k]["status"], "rejected")
        self.assertTrue(dock.save_button.isEnabled() and dock.undo_button.isEnabled())
        dock.undo_button.click()
        self.assertEqual(dock.review.conductors[k]["status"], "ok")
        dock.select(k)
        dock.approve_button.click()
        self.assertEqual(dock.review.conductors[k]["status"], "approved")

    def test_39_a_key_that_is_held_answers_once(self):
        """Approve and Reject go on to the next conductor: a key that repeats
        would answer for conductors nobody looked at."""
        from qgis.PyQt.QtGui import QKeySequence
        try:
            from qgis.PyQt.QtGui import QShortcut
        except ImportError:
            from qgis.PyQt.QtWidgets import QShortcut
        keys = {shortcut.key().toString(): shortcut.autoRepeat() for shortcut in self.dock.findChildren(QShortcut)}
        self.assertTrue({"A", "R", "N"} <= set(keys), keys)
        self.assertEqual({key for key, repeats in keys.items() if repeats}, set())
        self.assertFalse(QKeySequence("A").isEmpty())

    def test_98_names_out_of_a_result_are_shown_as_text(self):
        """A result folder somebody else made: a name in it is never read as HTML."""
        picture = '<img src="file://203.0.113.9/a">'
        state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
        state["conductors"][0].update(name=f"L1 S1-S2 / {picture}", status="to check", reasons=[picture])
        state["spans"][0]["name"] = f"L1 {picture}"
        (self.folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
        dock = self.dock
        self.assertTrue(dock.open_folder(str(self.folder)))
        dock.select(0)
        dock._tell_conductor(0)
        self.assertIn(picture, dock.message.text())
        self.assertEqual(dock.message.textFormat(), Qt.TextFormat.PlainText)
        item = dock._item_of(0)
        self.assertIn("&lt;img", item.toolTip(0))
        self.assertNotIn("<img", item.toolTip(0) + item.parent().toolTip(0))

    def test_41_points_are_left_out_with_a_box(self):
        dock = self.dock
        k = dock.selected
        count = int((dock.review.owner == k).sum())
        _v, z = self.height(k, 40.0)
        dock.leave_button.click()
        self.assertEqual(dock.profile.mode, "box")
        self.drag(dock.profile, 35.0, z - 0.6, 45.0, z + 0.6)
        self.assertEqual(dock.profile.mode, "look")
        self.assertLess(int((dock.review.owner == k).sum()), count)
        self.assertIn("Fitted again without", dock.message.text())
        self.assertAlmostEqual(self.height(k, 40.0)[1], z, delta=0.02)
        # A box without a point of this cable says so and changes nothing.
        steps = len(dock.review.undo_stack)
        dock.leave_button.click()
        self.drag(dock.profile, 35.0, z - 4.0, 45.0, z - 3.0)
        self.assertIn("No point of this conductor", dock.message.text())
        self.assertEqual(len(dock.review.undo_stack), steps)

    def test_42_an_attachment_is_moved(self):
        dock = self.dock
        k = dock.selected
        handle = next(h for h in dock.profile.handles if h[0] == 0)
        self.drag(dock.profile, handle[1], handle[2], handle[1], handle[2] + 0.9)
        path, _seen = dock.review.path(k, dock.frame, 3)
        self.assertAlmostEqual(path[0][2], handle[2] + 0.9, delta=0.15)
        self.assertEqual(dock.review.conductors[k]["fit"], "attachment moved")

    def test_43_a_missing_conductor_is_drawn(self):
        dock = self.dock
        k = dock.selected
        v0, z0 = self.height(k, 10.0)
        places = [(u, self.height(k, u)[1]) for u in (12.0, 85.0, 165.0)]
        dock.review._remember("test")
        dock.review._give(dock.review.points_of(k), -1)
        dock.review._edit(k).update({"deleted": True, "status": "rejected"})
        dock.review._forget()
        dock._after_change()
        self.assertEqual(len(dock.profile.curves), 2)
        dock.add_button.click()
        for u, z in places:
            self.click(dock.profile, u, z)
        self.assertEqual(len(dock.profile.curves), 3)
        new = dock.selected
        self.assertGreaterEqual(new, 6)
        self.assertIn("Conductor added", dock.message.text())
        v, z = self.height(new, 10.0)
        self.assertAlmostEqual(z, z0, delta=0.15)

    def test_44_places_are_exact_in_the_cross_section(self):
        dock = self.dock
        dock.add_button.click()
        for u in (20.0, 90.0, 160.0):
            dock.set_station(u)
            dock.section.show_range(-8.0, 8.0, 118.0 - 100.0, 132.0 - 100.0)
            self.click(dock.section, 5.0, 24.0 + (u - 90.0) ** 2 / 1000.0)
        new = dock.selected
        v, z = self.height(new, 90.0)
        self.assertAlmostEqual(v, 5.0, delta=0.1)
        self.assertAlmostEqual(z, 24.0, delta=0.1)
        self.assertEqual(dock.review.conductors[new]["fit"], "drawn")

    def test_45_divide_and_join(self):
        dock = self.dock
        dock.set_station(80.0)
        dock.divide_button.click()
        self.assertEqual(len(dock.profile.curves), 4)
        first = dock.selected
        dock.join_button.click()
        other = next(c for c in dock.review.members(dock.span) if c not in (first,) and
                     dock.review.conductors[c]["fit"] == "divided")
        path, _seen = dock.review.path(other, dock.frame)
        middle = path[len(path) // 2]
        self.click(dock.profile, float(middle[0]), float(middle[2]))
        self.assertEqual(len(dock.profile.curves), 3, dock.message.text())
        self.assertEqual(dock.message.text(), "Joined.")
        # After saving, the buttons still act on the conductor that is shown.
        name = dock.review.conductors[dock.selected]["name"]
        self.assertTrue(dock.save())
        self.assertEqual(dock.review.conductors[dock.selected]["name"], name)
        self.assertEqual(dock.review.conductors[dock.selected]["span"], dock.span)

    def test_46_unsaved_corrections_are_asked_about(self):
        dock = self.dock
        dock.reject_button.click()
        asked = []
        real = review_module.QMessageBox.question
        try:
            review_module.QMessageBox.question = staticmethod(
                lambda *a: asked.append(a[2]) or review_module.QMessageBox.StandardButton.Cancel)
            self.assertFalse(dock.open_folder(str(self.result)))
            self.assertTrue(asked and dock.review.changed)
            review_module.QMessageBox.question = staticmethod(
                lambda *a: review_module.QMessageBox.StandardButton.Save)
            self.assertTrue(dock.open_folder(str(self.result)))
        finally:
            review_module.QMessageBox.question = real
        state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
        self.assertEqual([c["status"] for c in state["conductors"]].count("rejected"), 1)
        self.assertTrue(state["review_pending"])

    def test_47_the_status_follows_the_corrections(self):
        """A cable divided and one half rejected is not a measured span."""
        dock = self.dock
        dock.set_station(80.0)
        dock.divide_button.click()
        self.assertEqual(dock.review.span_status(dock.span), "measured")
        dock.reject_button.click()
        self.assertEqual(dock.review.span_status(0), "to check")
        self.assertIn("before the support", dock.message.text())
        dock.approve_button.click()
        self.assertEqual(dock.review.span_status(0), "partly measured")
        self.assertEqual(dock.tree.topLevelItem(0).text(1), "partly measured")
        self.assertIn("is not drawn over", dock.tree.topLevelItem(0).text(2))

    # -- the panel of the tool ------------------------------------------------
    def test_51_update_through_the_plugin(self):
        """The button of the review, the run and the new result, connected as
        in the plugin; and a run that fails gives the review back."""
        import types
        plugin = plugin_module.AerialLidarClassifierPlugin
        _key, title, icon, algorithm_id, summary = next(t for t in plugin_module.TOOLS if t[0] == "powerlines")
        panel = panel_module.ToolDock(self.iface, algorithm_id, title, summary, icons.tool_icon(icon),
                                      self.iface.window)
        dock = self.dock

        class Held:                                        # what these methods use of the plugin
            tool_docks, line_review, iface = {"powerlines": panel}, dock, self.iface

        held = Held()
        held.open_line_review = types.MethodType(plugin.open_line_review, held)
        dock.update_requested.connect(types.MethodType(plugin._update_power_lines, held))
        panel.completed.connect(types.MethodType(plugin._on_power_lines_measured, held))
        ended = []
        panel.completed.connect(lambda ok, _folder: ended.append(ok))
        try:
            dock.select(0)
            dock.reject_button.click()
            dock.update_button.click()
            self.assertTrue(dock._measuring and not dock.reject_button.isEnabled())
            self.assertIn("Measuring again", dock.message.text())
            # Another result meanwhile: it is not measured, and this one stays locked.
            self.assertTrue(dock.open_folder(str(self.result)))
            dock.update_button.click()
            self.assertIn("were not measured again", dock.message.text())
            self.assertTrue(dock.open_folder(str(self.folder)))
            self.assertTrue(dock._measuring and not dock.reject_button.isEnabled())
            self.assertTrue(wait_for(lambda: bool(ended), 240), "the run did not end")
            self.assertEqual(ended, [True], panel.log.toPlainText())
            self.assertFalse(dock._measuring)
            # Distances typed in the form since: the user says which ones count.
            panel.set_value("NEAR", 4.5)
            asked, real = [], plugin_module.QMessageBox.question
            buttons = plugin_module.QMessageBox.StandardButton
            try:
                for answer, near, typed in ((buttons.Cancel, None, 4.5), (buttons.Yes, 4.5, 4.5), (buttons.No, 4.5, 3.0),
                                            ("not asked", 4.5, 3.0)):
                    panel.set_value("NEAR", typed)
                    plugin_module.QMessageBox.question = staticmethod(lambda *a, answer=answer: asked.append(a[2]) or answer)
                    count = len(ended)
                    span, station = 1, 44.0
                    dock.show_span(span)
                    dock.set_station(station)
                    dock.update_button.click()
                    if near is None:
                        self.assertFalse(dock._measuring)
                        continue
                    self.assertTrue(wait_for(lambda count=count: len(ended) > count, 240))
                    self.assertEqual(dock.review.state["settings"]["near"], near)
                    # The panel is where the user was.
                    self.assertEqual((dock.span, round(dock.station, 3)), (span, station))
            finally:
                plugin_module.QMessageBox.question = real
            self.assertEqual(len(asked), 3)
            self.assertIn("closest distance: 4.5 m in the form, 3 m in the result", asked[0])
            self.assertIn("closest distance: 3 m in the form, 4.5 m in the result", asked[2])
            # Wire classes typed since: the conductors were made from those of the result.
            panel.set_value("WIRE_CLASSES", "13, 14")
            count, before = len(ended), len(asked)
            plugin_module.QMessageBox.question = staticmethod(lambda *a: asked.append(a[2]) or buttons.Cancel)
            try:
                dock.update_button.click()
            finally:
                plugin_module.QMessageBox.question = real
            self.assertEqual((len(asked), len(ended), dock._measuring), (before + 1, count, None))
            self.assertIn("wire classes of the result (14; the form has 13, 14)", asked[-1])
            panel.set_value("WIRE_CLASSES", "14")
            # A run of the form that was refused tells nothing about this result.
            form_then = panel.form_at_last_run          # (not 'held': the signals keep no reference to it)
            panel.set_value("INPUT", str(self.folder / "gone.las"))
            panel.set_value("NEAR", 6.0)
            panel._run()
            wait_for(lambda: panel._task is None, 60)
            self.assertIs(panel.form_at_last_run, form_then)
            panel.set_value("NEAR", 3.0)
            ended[:] = [True]
            self.assertFalse(dock.review.state.get("review_pending"))
            self.assertEqual(dock.review.conductors[0]["status"], "rejected")
            # A run that fails: the corrections are saved and can go on.
            state = json.loads((self.folder / "powerline_state.json").read_text(encoding="utf-8"))
            state["inputs"] = [str(self.folder / "gone.las")]
            (self.folder / "powerline_state.json").write_text(json.dumps(state), encoding="utf-8")
            self.assertTrue(dock.open_folder(str(self.folder)))
            dock.select(1)
            dock.reject_button.click()
            dock.update_button.click()
            self.assertTrue(wait_for(lambda: len(ended) == 2, 60), (ended, panel.status.text(), dock.message.text()))
            self.assertEqual(ended[1], False)
            self.assertFalse(dock._measuring)
            self.assertIn("were not measured again", dock.message.text())
            self.assertEqual(dock.review.conductors[1]["status"], "rejected")
        finally:
            panel.shutdown()
            panel.deleteLater()

    def test_50_update_distances_from_the_review(self):
        """Reject the cable above the tree, save, measure again from the panel."""
        _key, title, icon, algorithm_id, summary = next(t for t in plugin_module.TOOLS if t[0] == "powerlines")
        panel = panel_module.ToolDock(self.iface, algorithm_id, title, summary, icons.tool_icon(icon),
                                      self.iface.window)
        try:
            dock = self.dock
            place = min(dock.review.state["places"], key=lambda p: p["distance"])
            dock.select(place["conductor"])
            dock.reject_button.click()
            asked, opened, ended = [], [], []
            dock.update_requested.connect(asked.append)
            panel.completed.connect(lambda ok, folder: ended.append((ok, folder)))
            panel.result_requested.connect(opened.append)
            dock.update_button.click()
            self.assertEqual(asked, [str(self.folder)])
            values = algorithm_module.update_parameters(asked[0])
            self.assertEqual((values["NEAR"], values["FAR"], values["REVIEW"]), (3.0, 5.0, str(self.folder)))
            self.assertTrue(panel.run_with(values))
            self.assertTrue(wait_for(lambda: bool(ended), 240), "the run did not end")
            self.assertEqual(ended[0][0], True, panel.log.toPlainText())
            self.assertTrue(dock.open_folder(str(self.folder)))
            after = dock.review.state
            self.assertNotIn("review_pending", after)
            self.assertGreater(min(p["distance"] for p in after["places"]), place["distance"] + 0.5)
            conductors, _ = rows(self.folder / "powerlines.gpkg", "conductors")
            self.assertEqual([r["measured"] for r, _g in conductors].count("no"), 1)
            # The form of the panel is as it was, and its button opens the result.
            self.assertFalse(panel.parameter_values()["REVIEW"])
            panel.result_button.click()
            self.assertEqual([os.path.normcase(p) for p in opened], [os.path.normcase(str(self.folder))])
        finally:
            panel.shutdown()
            panel.deleteLater()


def _selected(suite, prefixes):
    picked = unittest.TestSuite()
    for test in suite:
        if any(test.id().split(".")[-1].startswith(prefix) for prefix in prefixes):
            picked.addTest(test)
    return picked


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Clearance)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Panels))
    wanted = [part.strip() for part in os.environ.get("ALC_POWERLINE_TESTS", "").split(",") if part.strip()]
    if wanted:
        suite = _selected(suite, wanted)
        if suite.countTestCases() == 0:
            print(f"ALC_POWERLINE_TESTS={wanted} matches no check", file=sys.stderr)
            import qgis_exit
            qgis_exit.leave(2)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    QgsApplication.processingRegistry().removeProvider(PROVIDER)
    import qgis_exit
    qgis_exit.leave(0 if outcome.wasSuccessful() and outcome.testsRun > 0 else 1)
