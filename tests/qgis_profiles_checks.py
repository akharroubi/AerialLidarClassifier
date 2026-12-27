"""Checks of the Profiles and cross-sections tool in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_profiles_checks.py [WORKDIR]

The checks write a scene with known heights (tests/profile_scene.py: a
plane, a building without ground under it, vegetation) into WORKDIR, a new
temporary folder when none is given, in metres and in US survey feet, as
one file and as tiles. The tools environment is the plugin's own; its
first use adds SciPy, which needs internet access once.

ALC_PROFILES_TESTS (optional) runs only the checks whose names start with
one of its comma-separated prefixes; a selection that matches none is an
error (exit code 2).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsFeature, QgsField,
    QgsGeometry, QgsPointXY, QgsProcessingContext, QgsProcessingException,
    QgsProcessingFeatureSourceDefinition, QgsProcessingFeedback, QgsProject, QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import csv  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The plugin has a sub-package named "processing": started from the plugin
# folder, Python would import it instead of QGIS's Processing plugin.
sys.path[:] = [entry for entry in sys.path
               if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, str(ROOT.parent))
import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()

from osgeo import ogr  # noqa: E402
from qgis.gui import QgsMapCanvas, QgsMessageBar  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, Qt, QVariant  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


provider_module = module("processing.provider")
PROVIDER = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
algorithm_module = module("processing.profiles_algorithm")
tools_env = module("utils.tools_env")
proc = module("utils.proc")
tool_process = module("utils.tool_process")
panel_module = module("gui.tool_panel")
draw_module = module("gui.line_draw_tool")
icons = module("gui.icons")
plugin_module = module("plugin")
profile_plan = module("utils.profile_plan")

import qgis_layers  # noqa: E402

ALGORITHM = "aeriallidar:profiles"
_WORK = sys.argv[1] if len(sys.argv) > 1 else ""
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_profiles_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
SCENE_TOOL = Path(__file__).resolve().parent / "profile_scene.py"

X0, Y0 = 500000.0, 5600000.0                 # origin of the scene, EPSG:32631
FOOT = 1200.0 / 3937.0                       # US survey foot
FX0, FY0 = 1000000.0, 200000.0               # origin of the scene in EPSG:2263
UTM = [[1024, 1], [1025, 1], [3072, 32631], [3076, 9001]]
# A CRS named by its code alone: its units are those QGIS knows for it.
NEW_YORK = [[1024, 1], [1025, 1], [3072, 2263]]
BUILDING = (58.0, 5.0, 73.0, 20.0)
METRES, FEET = WORK / "scene.las", WORK / "scene_feet.las"
WEST, EAST, FAR = WORK / "tile_west.las", WORK / "tile_east.las", WORK / "tile_far.las"
UNCLASSIFIED, NO_CRS = WORK / "unclassified.las", WORK / "no_crs.las"


def surface(x, y):
    return 50.0 + 0.02 * x + 0.05 * y


def make_scene(files, **job):
    job["files"] = [{"path": str(path), "west": west, "east": east}
                    for path, west, east in files]
    job_path = WORK / f"scene_{time.monotonic_ns()}.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    done = proc.run([tools_env.tools_python(), "-B", str(SCENE_TOOL), str(job_path)],
                    timeout=600, env=tool_process.tool_environment())
    job_path.unlink()
    if done.returncode != 0:
        raise AssertionError(f"profile_scene.py failed: {(done.stderr or done.stdout)[-800:]}")


def write_scenes():
    tools_env.ensure(tuple(tools_env.BASE_PACKAGES) + tuple(algorithm_module.PACKAGES),
                     "the packages of the profile tool", print, lambda: False)
    if METRES.is_file() and FEET.is_file() and FAR.is_file() and NO_CRS.is_file():
        return
    make_scene([(METRES, -1.0, 1000.0)], origin=[X0, Y0], keys=UTM)
    make_scene([(FEET, -1.0, 1000.0)], origin=[FX0, FY0], keys=NEW_YORK, unit=FOOT)
    make_scene([(WEST, -1.0, 61.3), (EAST, 61.3, 1000.0)], origin=[X0, Y0], keys=UTM)
    make_scene([(FAR, -1.0, 1000.0)], origin=[X0, Y0], keys=UTM, shift=[5000.0, 0.0])
    make_scene([(UNCLASSIFIED, -1.0, 1000.0)], origin=[X0, Y0], keys=UTM, classes=1)
    make_scene([(NO_CRS, -1.0, 1000.0)], origin=[X0, Y0], keys=None)


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.infos, self.warnings, self.errors, self.console = [], [], [], []

    def pushInfo(self, text):  # noqa: N802
        self.infos.append(str(text))

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(str(text))

    def reportError(self, text, fatalError=False):  # noqa: N802,N803
        self.errors.append(str(text))

    def pushConsoleInfo(self, text):  # noqa: N802
        self.console.append(str(text))

    def text(self):
        return "\n".join(self.infos + self.warnings + self.errors + self.console)


class CancelOn(Feedback):
    """Cancels when a message that contains ``mark`` arrives."""

    def __init__(self, mark):
        super().__init__()
        self.mark = mark

    def pushInfo(self, text):  # noqa: N802
        super().pushInfo(text)
        if self.mark in str(text):
            self.cancel()


def line_layer(lines, crs="EPSG:32631", names=None, name="lines"):
    """A memory layer with one line feature per list of (x, y)."""
    layer = QgsVectorLayer(f"LineString?crs={crs}", name, "memory")
    provider = layer.dataProvider()
    provider.addAttributes([QgsField("name", QVariant.String)])
    layer.updateFields()
    features = []
    for index, points in enumerate(lines):
        feature = QgsFeature(layer.fields())
        if isinstance(points, QgsGeometry):
            feature.setGeometry(points)
        else:
            feature.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(x, y) for x, y in points]))
        feature.setAttributes([names[index] if names else None])
        features.append(feature)
    provider.addFeatures(features)
    layer.updateExtents()
    QgsProject.instance().addMapLayer(layer)
    return layer


def axis_layer(origin=(X0, Y0), unit=1.0, crs="EPSG:32631", reverse=False):
    points = [(origin[0] + 5.0 / unit, origin[1]), (origin[0] + 115.0 / unit, origin[1])]
    return line_layer([points[::-1] if reverse else points], crs)


def run(parameters, feedback=None, context=None):
    feedback = feedback or Feedback()
    if context is None:
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
    return processing.run(ALGORITHM, parameters, context=context, feedback=feedback), feedback


def layer_rows(geopackage, layer):
    """[(fields, geometry as OGR)] of a layer of a GeoPackage, read with GDAL."""
    source = ogr.Open(str(geopackage))
    found = source.GetLayerByName(layer)
    if found is None:
        return None
    rows = []
    for feature in found:
        rows.append((feature.items(), feature.GetGeometryRef().Clone()))
    source = None
    return rows


def csv_rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dxf_entities(path):
    """[(layer, kind, text or None, geometry)] of a DXF, read with GDAL."""
    source = ogr.Open(str(path))
    entities = []
    for feature in source.GetLayer(0):
        geometry = feature.GetGeometryRef().Clone()
        entities.append((feature.GetField("Layer"), geometry.GetGeometryName(),
                         feature.GetField("Text"), geometry))
    source = None
    return entities


def wait_for(condition, seconds) -> bool:
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


def tree_state(folder):
    return {path.name: path.read_bytes() for path in sorted(Path(folder).iterdir())
            if path.is_file()}


class ProfileChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        write_scenes()
        cls.out = WORK / f"run_{int(time.time())}"
        cls.out.mkdir()
        cls.before = METRES.read_bytes()

    def setUp(self):
        qgis_layers.clear_project()

    def tearDown(self):
        self.assertEqual(METRES.read_bytes(), self.before, "the input file changed")
        leftovers = [path.name for folder in self.out.iterdir() if folder.is_dir()
                     for path in folder.iterdir() if path.name.startswith(".")]
        self.assertEqual(leftovers, [], "a work folder was left in an output folder")

    def base(self, name, **more):
        parameters = {"INPUT": str(METRES), "LINES": axis_layer(), "INTERVAL": 10.0,
                      "LEFT": 10.0, "RIGHT": 12.0, "OUTPUT": str(self.out / name),
                      "LOAD_RESULTS": False}
        parameters.update(more)
        return parameters

    # ---- the tool is there ------------------------------------------------
    def test_01_the_tool_is_registered_with_its_panel_and_icon(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        self.assertIsNotNone(algorithm)
        self.assertEqual(algorithm.groupId(), "tools")
        names = [p.name() for p in algorithm.parameterDefinitions()]
        for name in ("INPUT", "TILES", "LINES", "MODE", "INTERVAL", "LEFT", "RIGHT",
                     "GROUND_CLASSES", "TOLERANCE", "WRITE_CSV", "WRITE_DXF", "WRITE_DXF_3D",
                     "PLAN_ONLY", "OUTPUT", "LOAD_RESULTS", "UNITS", "CRS"):
            self.assertIn(name, names)
        key, title, icon, algorithm_id, _summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "profiles")
        self.assertEqual((title, algorithm_id), ("Profiles and cross-sections", ALGORITHM))
        self.assertTrue(Path(icons.icon_path(icon)).is_file())
        self.assertFalse(icons.tool_icon(icon).isNull())
        # The tools of the earlier releases are all still there, with their ids.
        registry = QgsApplication.processingRegistry()
        for old in ("classify_point_cloud", "classify_lidar", "classfrompolygons",
                    "buildingfootprints", "buildings3d", "forestinventory",
                    "woodleafseparation"):
            self.assertIsNotNone(registry.algorithmById("aeriallidar:" + old), old)
        self.assertEqual([tool[0] for tool in plugin_module.TOOLS][:5],
                         ["footprints", "polygon_class", "buildings3d", "forest", "woodleaf"])

    def test_02_what_users_read_is_plain(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        texts = [algorithm.shortHelpString(), algorithm.shortDescription(),
                 algorithm.displayName()]
        texts += [p.description() for p in algorithm.parameterDefinitions()]
        texts += [tool[4] for tool in plugin_module.TOOLS if tool[0] == "profiles"]
        for text in texts:
            self.assertNotIn("—", text)
            self.assertNotIn("Delaunay", text)
        help_text = algorithm.shortHelpString()
        for part in ("left side has negative offsets", "units of the point cloud",
                     "never bridged", "profiles.gpkg", "profile_points.csv", "profiles.dxf",
                     "Elevation Profile", "does not classify"):
            self.assertIn(part, help_text)

    # ---- the plan: stations, sides, curves --------------------------------
    def test_10_straight_axis_stations_sides_and_names(self):
        """Eastbound (0, 0) to (25, 0), station 1,000 at the start, every 10,
        left 3, right 5: at 10 the ends are (10, 3) and (10, -5)."""
        axis = QgsGeometry.fromPolylineXY([QgsPointXY(0, 0), QgsPointXY(25, 0)])
        profiles = algorithm_module.plan_axis(axis, "RD01", 10.0, 3.0, 5.0, 1000.0, False,
                                              True, True)
        long, crosses = profiles[0], profiles[1:]
        self.assertEqual(long["id"], "RD01 long profile")
        self.assertEqual(long["path"], [[0.0, 0.0], [25.0, 0.0]])
        self.assertEqual([mark[0] for mark in long["marks"]], [0.0, 10.0, 20.0, 25.0])
        self.assertEqual(long["base"], 1000.0)
        self.assertEqual([c["label"] for c in crosses], ["1+000", "1+010", "1+020", "1+025"])
        self.assertEqual([c["id"] for c in crosses][1], "RD01 1+010")
        self.assertEqual([c["station"] for c in crosses], [1000.0, 1010.0, 1020.0, 1025.0])
        at_10 = crosses[1]
        for found, expected in zip(at_10["path"], ([10.0, 3.0], [10.0, -5.0])):
            self.assertAlmostEqual(found[0], expected[0], 9)
            self.assertAlmostEqual(found[1], expected[1], 9)
        self.assertEqual(at_10["origin"], 3.0)
        self.assertEqual(at_10["marks"], [[3.0, "axis"]])
        # The axis reversed: stations start at the other end, the sides swap.
        back = QgsGeometry.fromPolylineXY([QgsPointXY(25, 0), QgsPointXY(0, 0)])
        crosses = algorithm_module.plan_axis(back, "RD01", 10.0, 3.0, 5.0, 0.0, False, False,
                                             True)
        self.assertEqual([c["label"] for c in crosses], ["0+000", "0+010", "0+020", "0+025"])
        for found, expected in zip(crosses[1]["path"], ([15.0, -3.0], [15.0, 5.0])):
            self.assertAlmostEqual(found[0], expected[0], 9)
            self.assertAlmostEqual(found[1], expected[1], 9)
        feet = algorithm_module.plan_axis(axis, "A", 10.0, 3.0, 5.0, 1040.0, True, False, True)
        self.assertEqual([c["label"] for c in feet], ["10+40", "10+50", "10+60", "10+65"])

    def test_11_curved_axis_is_followed_exactly(self):
        """Quarter circle of radius 20 from (20, 0) to (0, 20), left 4, right
        6: at half its length the centre is (10 sqrt 2, 10 sqrt 2), the left
        end at radius 16 and the right end at radius 26."""
        half = 10.0 * math.sqrt(2.0)
        arc = QgsGeometry.fromWkt(f"CircularString(20 0, {half!r} {half!r}, 0 20)")
        self.assertAlmostEqual(arc.length(), 10.0 * math.pi, 9)
        profiles = algorithm_module.plan_axis(arc, "C", 5.0 * math.pi, 4.0, 6.0, 0.0, False,
                                              True, True)
        long, crosses = profiles[0], profiles[1:]
        self.assertEqual(len(crosses), 3)
        left, right = crosses[1]["path"]
        self.assertAlmostEqual(math.hypot(*left), 16.0, 9)
        self.assertAlmostEqual(math.hypot(*right), 26.0, 9)
        # Both ends on the line from the centre of the circle through the axis point.
        self.assertAlmostEqual(left[0], 16.0 / math.sqrt(2.0), 9)
        self.assertAlmostEqual(right[1], 26.0 / math.sqrt(2.0), 9)
        # The long profile follows the arc within 4 billionths of its radius.
        radii = [math.hypot(x, y) for x, y in long["path"]]
        self.assertGreater(len(long["path"]), 1000)
        self.assertLess(max(abs(radius - 20.0) for radius in radii), 1e-9)
        travelled = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                        for a, b in zip(long["path"][:-1], long["path"][1:]))
        self.assertAlmostEqual(travelled, 10.0 * math.pi, 6)

    def test_12_corner_sharp_turn_and_crossing_sections(self):
        corner = QgsGeometry.fromPolylineXY(
            [QgsPointXY(0, 0), QgsPointXY(10, 0), QgsPointXY(10, 10)])
        crosses = algorithm_module.plan_axis(corner, "K", 10.0, 2.0, 2.0, 0.0, False, False,
                                             True)
        # At the corner the section follows the bisector: from north-west to south-east.
        left, right = crosses[1]["path"]
        self.assertAlmostEqual(left[0], 10.0 - math.sqrt(2.0), 9)
        self.assertAlmostEqual(left[1], math.sqrt(2.0), 9)
        self.assertAlmostEqual(right[0], 10.0 + math.sqrt(2.0), 9)
        self.assertAlmostEqual(right[1], -math.sqrt(2.0), 9)
        self.assertEqual([c["notes"] for c in crosses], [[], [], []])
        # Wide sections on the inside of the corner cross each other.
        wide = algorithm_module.plan_axis(corner, "K", 5.0, 30.0, 1.0, 0.0, False, False, True)
        self.assertTrue(any("crosses" in note for c in wide for note in c["notes"]))
        hairpin = QgsGeometry.fromPolylineXY(
            [QgsPointXY(0, 0), QgsPointXY(10, 0), QgsPointXY(0, 0.5)])
        turned = algorithm_module.plan_axis(hairpin, "H", 10.0, 2.0, 2.0, 0.0, False, False,
                                            True)
        self.assertTrue(any("sharp turn" in note for note in turned[1]["notes"]))

    # ---- a whole run ----------------------------------------------------
    def test_20_axis_run_delivers_every_profile_with_exact_heights(self):
        folder = self.out / "axis"
        results, feedback = run(self.base("axis", TABLE_STEP=1.0, WRITE_DXF_3D=True,
                                          START_STATION=1000.0))
        self.assertEqual((results["PROFILES"], results["COMPLETE"], results["PARTIAL"],
                          results["EMPTY"]), (13, 12, 1, 0), feedback.text())
        self.assertEqual(sorted(path.name for path in folder.iterdir()),
                         ["profile_points.csv", "profile_table.csv", "profiles.dxf",
                          "profiles.gpkg", "profiles_3d.dxf", "run.json"])
        # One warning, about the ground missing under the building.
        self.assertEqual(len(feedback.warnings), 1, feedback.warnings)
        self.assertIn("Ground is missing on 1 of 13", feedback.warnings[0])
        sections = layer_rows(folder / "profiles.gpkg", "section_lines")
        self.assertEqual(len(sections), 13)
        by_name = {fields["profile"]: (fields, geometry) for fields, geometry in sections}
        self.assertEqual(sorted(by_name)[:3],
                         ["A1 1+000", "A1 1+010", "A1 1+020"])
        self.assertIn("A1 long profile", by_name)
        fields, geometry = by_name["A1 1+060"]
        self.assertEqual((fields["type"], fields["status"], fields["station"],
                          fields["label"]), ("cross-section", "partial", 1060.0, "1+060"))
        self.assertAlmostEqual(fields["coverage"], 100.0 * 17.0 / 22.0, delta=2.5)
        self.assertAlmostEqual(fields["longest_gap"], 5.0, delta=0.6)
        # From the left end (north of the eastbound axis) to the right end.
        self.assertAlmostEqual(geometry.GetPoint(0)[0], X0 + 65.0, 6)
        self.assertAlmostEqual(geometry.GetPoint(0)[1], Y0 + 10.0, 6)
        self.assertAlmostEqual(geometry.GetPoint(1)[1], Y0 - 12.0, 6)
        complete = by_name["A1 1+020"][0]
        self.assertEqual((complete["status"], complete["coverage"], complete["longest_gap"]),
                         ("complete", 100.0, 0.0))
        self.assertEqual(complete["points"], 3)             # a plane: the ends and the axis
        # Terrain lines: 3D, on the plane, never across the building.
        terrain = layer_rows(folder / "profiles.gpkg", "terrain_lines")
        # One per profile: the section at 1+060 starts in the gap, so it has one part too.
        self.assertEqual(len(terrain), 13)
        worst = 0.0
        for fields, geometry in terrain:
            self.assertTrue(geometry.Is3D())
            for index in range(geometry.GetPointCount()):
                x, y, z = geometry.GetPoint(index)
                worst = max(worst, abs(z - surface(x - X0, y - Y0)))
                inside = (BUILDING[0] + 0.5 < x - X0 < BUILDING[2] - 0.5
                          and BUILDING[1] + 0.5 < y - Y0 < BUILDING[3] - 0.5)
                self.assertFalse(inside, (fields["profile"], x - X0, y - Y0))
        self.assertLess(worst, 0.002)
        print("AXIS worst height difference to the plane (m)", worst, flush=True)
        gaps = layer_rows(folder / "profiles.gpkg", "gaps")
        self.assertEqual(len(gaps), 1)
        gap = gaps[0][0]
        self.assertEqual(gap["profile"], "A1 1+060")
        self.assertAlmostEqual(gap["gap_from"], -10.0, delta=0.6)   # offsets: left is negative
        self.assertAlmostEqual(gap["gap_to"], -5.0, delta=0.6)
        self.assertAlmostEqual(gap["length"], gap["gap_to"] - gap["gap_from"], 2)
        # The table of points: the same profiles, heights on the plane.
        rows = csv_rows(folder / "profile_points.csv")
        self.assertEqual({row["profile"] for row in rows}, set(by_name))
        for row in rows:
            self.assertAlmostEqual(float(row["z"]),
                                   surface(float(row["x"]) - X0, float(row["y"]) - Y0), 2)
        at_20 = [row for row in rows if row["profile"] == "A1 1+020"]
        self.assertEqual([float(row["offset"]) for row in at_20], [-10.0, 0.0, 12.0])
        self.assertEqual([row["role"] for row in at_20], ["left_end", "axis", "right_end"])
        self.assertEqual({row["station"] for row in at_20}, {"1020.000"})
        # The long profile and a cross-section give one height where they meet.
        long_at = {round(float(row["station"]), 3): float(row["z"]) for row in rows
                   if row["profile"] == "A1 long profile"}
        for row in rows:
            if row["role"] == "axis":
                self.assertAlmostEqual(long_at[round(float(row["station"]), 3)],
                                       float(row["z"]), 3)
        # The regular table: every metre from the axis, empty where there is no ground.
        table = [row for row in csv_rows(folder / "profile_table.csv")
                 if row["profile"] == "A1 1+060"]
        self.assertEqual([float(row["offset"]) for row in table],
                         [float(value) for value in range(-10, 13)])
        empty = [float(row["offset"]) for row in table if row["z"] == ""]
        # Under the building, up to its edge (5 m left of the axis, where the
        # last ground points lie a few centimetres either side).
        self.assertEqual(empty[:5], [-10.0, -9.0, -8.0, -7.0, -6.0])
        self.assertIn(empty[5:], ([], [-5.0]))
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["counts"]["profiles"], 13)
        self.assertEqual(record["units"]["xy"], "metres")
        self.assertEqual(record["settings"]["longest_triangle_side"], 2.0)
        self.assertEqual(record["settings"]["largest_circle_radius_of_a_triangle"], 4.0)
        self.assertEqual(len(record["drawing"]["profiles"]), 13)
        self.assertNotIn(str(WORK), json.dumps(record))      # names, not paths

    def test_21_drawings_open_and_keep_their_scales(self):
        folder = self.out / "axis"
        if not (folder / "profiles.dxf").is_file():
            run(self.base("axis", TABLE_STEP=1.0, WRITE_DXF_3D=True, START_STATION=1000.0))
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        entities = dxf_entities(folder / "profiles.dxf")
        layers = {layer for layer, _kind, _text, _geometry in entities}
        self.assertTrue({"TERRAIN", "AXIS", "FRAME", "LABELS", "TITLES", "NO_GROUND",
                         "DROP_LINES"} <= layers, layers)
        terrain = [g for layer, _k, _t, g in entities if layer == "TERRAIN"]
        self.assertEqual(len(terrain), 13)
        texts = [text for _l, _k, text, _g in entities if text]
        for expected in ("A1 1+000", "A1 1+110", "A1 long profile", "Height", "Offset",
                         "Station"):
            self.assertTrue(any(expected in text for text in texts), expected)
        self.assertTrue(any("ground missing" in text for text in texts))
        header = (folder / "profiles.dxf").read_bytes()[:20000].decode("ascii", "replace")
        self.assertRegex(header, r"\$INSUNITS\s+70\s+6\s")
        # A cross-section at 1:100 and 1:100: its terrain line has the length
        # and the rise of the ground. The long profile at 1:1000 and 1:100:
        # heights ten times larger.
        placed = {entry["id"]: entry for entry in record["drawing"]["profiles"]}
        cross = placed["A1 1+020"]
        start = (cross["x0"], cross["y0"] + surface(25.0, 10.0) - cross["reference_level"])
        line = min(terrain, key=lambda g: math.hypot(g.GetPoint(0)[0] - start[0],
                                                     g.GetPoint(0)[1] - start[1]))
        first, last = line.GetPoint(0), line.GetPoint(line.GetPointCount() - 1)
        self.assertLess(math.hypot(first[0] - start[0], first[1] - start[1]), 0.002)
        self.assertAlmostEqual(last[0] - first[0], 22.0, 3)
        self.assertAlmostEqual(last[1] - first[1], surface(25.0, -12.0) - surface(25.0, 10.0),
                               delta=0.003)
        long = placed["A1 long profile"]
        self.assertEqual((long["scale_lengths"], long["scale_heights"]), (1000.0, 100.0))
        long_line = max(terrain, key=lambda g: g.GetPoint(g.GetPointCount() - 1)[0]
                        - g.GetPoint(0)[0])
        first, last = long_line.GetPoint(0), long_line.GetPoint(long_line.GetPointCount() - 1)
        self.assertAlmostEqual(last[0] - first[0], 110.0, 3)
        self.assertAlmostEqual(last[1] - first[1], 10.0 * 0.02 * 110.0, delta=0.03)
        # The same run with other scales: the ground is not read differently.
        other, _feedback = run(self.base("axis_scales", SCALE_CROSS=250.0,
                                         SCALE_CROSS_HEIGHTS=25.0, START_STATION=1000.0))
        self.assertEqual(csv_rows(self.out / "axis_scales" / "profile_points.csv"),
                         csv_rows(folder / "profile_points.csv"))
        scaled = [g for layer, _k, _t, g in dxf_entities(self.out / "axis_scales" / "profiles.dxf")
                  if layer == "TERRAIN"]
        rises = sorted(abs(g.GetPoint(g.GetPointCount() - 1)[1] - g.GetPoint(0)[1])
                       for g in scaled if abs(g.GetPoint(g.GetPointCount() - 1)[0]
                                              - g.GetPoint(0)[0] - 22.0) < 1e-3)
        self.assertAlmostEqual(rises[0], 10.0 * 0.05 * 22.0, delta=0.03)   # 1.1 m, ten times
        # The 3D drawing: survey coordinates, one 3D polyline per part.
        world = dxf_entities(folder / "profiles_3d.dxf")
        lines = [g for layer, _k, _t, g in world if layer == "TERRAIN_3D"]
        self.assertEqual(len(lines), 13)
        for geometry in lines:
            self.assertTrue(geometry.Is3D())
            x, y, z = geometry.GetPoint(0)
            self.assertAlmostEqual(z, surface(x - X0, y - Y0), 2)
        self.assertEqual(len([1 for layer, *_rest in world if layer == "SECTION_LINES"]), 13)

    def test_22_lines_as_drawn_keep_their_names_and_bends(self):
        lines = [[(X0 + 10, Y0 - 10), (X0 + 30, Y0 - 10), (X0 + 30, Y0 + 10)],
                 [(X0 + 90, Y0 + 15), (X0 + 100, Y0 - 15)],
                 [(X0 + 40, Y0 + 12), (X0 + 100, Y0 + 12)]]
        layer = line_layer(lines, names=["S07", None, "wall"])
        results, feedback = run(self.base("drawn", LINES=layer, MODE=3, ID_FIELD="name"))
        self.assertEqual(results["PROFILES"], 3)
        sections = {fields["profile"]: fields for fields, _g in
                    layer_rows(self.out / "drawn" / "profiles.gpkg", "section_lines")}
        self.assertEqual(sorted(sections), ["S07", "S1", "wall"])
        self.assertEqual({fields["type"] for fields in sections.values()}, {"line"})
        self.assertIsNone(sections["S07"]["station"])
        self.assertEqual(sections["wall"]["status"], "partial")     # through the building
        rows = [row for row in csv_rows(self.out / "drawn" / "profile_points.csv")
                if row["profile"] == "S07"]
        self.assertEqual(float(rows[-1]["distance"]), 40.0)         # 20 + 20 round the bend
        self.assertEqual({row["station"] for row in rows} | {row["offset"] for row in rows},
                         {""})
        for row in rows:
            self.assertAlmostEqual(float(row["z"]),
                                   surface(float(row["x"]) - X0, float(row["y"]) - Y0), 2)
        terrain = [g for fields, g in layer_rows(self.out / "drawn" / "profiles.gpkg",
                                                 "terrain_lines") if fields["profile"] == "S07"]
        corner = [terrain[0].GetPoint(i)[:2] for i in range(terrain[0].GetPointCount())]
        self.assertTrue(any(abs(x - X0 - 30) < 1e-6 and abs(y - Y0 + 10) < 1e-6
                            for x, y in corner), "the line in space turns at the bend")
        # Two lines with one name are refused before anything is read.
        twice = line_layer(lines[:2], names=["S07", "S07"])
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("drawn_twice", LINES=twice, MODE=3, ID_FIELD="name"))
        self.assertIn("Several lines have the name 'S07'", str(caught.exception))
        self.assertFalse((self.out / "drawn_twice").exists())

    def test_23_lines_in_another_crs_and_selected_features(self):
        to_wgs = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:32631"),
                                        QgsCoordinateReferenceSystem("EPSG:4326"),
                                        QgsProject.instance())
        ends = [to_wgs.transform(QgsPointXY(X0 + 5, Y0)),
                to_wgs.transform(QgsPointXY(X0 + 115, Y0))]
        other = [(X0 + 5, Y0 + 300), (X0 + 115, Y0 + 300)]
        far = to_wgs.transform(QgsPointXY(*other[0])), to_wgs.transform(QgsPointXY(*other[1]))
        layer = line_layer([[(p.x(), p.y()) for p in ends], [(p.x(), p.y()) for p in far]],
                           crs="EPSG:4326")
        layer.selectByIds([layer.getFeatures().__next__().id()])
        source = QgsProcessingFeatureSourceDefinition(layer.id(), True)
        results, feedback = run(self.base("wgs", LINES=source))
        self.assertEqual(results["PROFILES"], 13, feedback.text())
        self.assertTrue(any("reprojected" in text for text in feedback.infos))
        rows = [row for row in csv_rows(self.out / "wgs" / "profile_points.csv")
                if row["role"] == "axis"]
        self.assertEqual(len(rows), 12)
        for row in rows:
            # On the axis within a millimetre of the line drawn in UTM.
            self.assertAlmostEqual(float(row["y"]), Y0, delta=0.002)
            self.assertAlmostEqual(float(row["z"]),
                                   surface(float(row["x"]) - X0, float(row["y"]) - Y0), 2)

    def test_24_tiles_give_the_lines_of_the_single_file(self):
        single, _feedback = run(self.base("one"))
        tiles, feedback = run(self.base("tiles", INPUT=str(WEST),
                                        TILES=[str(EAST), str(FAR), str(WEST)]))
        self.assertTrue(any("given twice" in text for text in feedback.infos))
        self.assertTrue(any("tile_far.las" in text and "Not read" in text
                            for text in feedback.infos), feedback.text())
        self.assertEqual(csv_rows(self.out / "tiles" / "profile_points.csv"),
                         csv_rows(self.out / "one" / "profile_points.csv"))
        self.assertEqual(tiles["PARTIAL"], single["PARTIAL"])
        alone, _feedback = run(self.base("tiles_only", INPUT=None, TILES=[str(EAST), str(WEST)]))
        self.assertEqual(alone["PROFILES"], 13)

    # ---- units ------------------------------------------------------------
    def test_30_point_cloud_in_feet_gives_the_ground_of_its_metric_twin(self):
        """The same scene in US survey feet (EPSG:2263, named by its code
        alone), with the distances typed in feet."""
        layer = axis_layer((FX0, FY0), FOOT, "EPSG:2263")
        metric, _feedback = run(self.base("twin_m", TOLERANCE=0.03))
        imperial, feedback = run(self.base(
            "twin_ft", INPUT=str(FEET), LINES=layer, INTERVAL=10.0 / FOOT, LEFT=10.0 / FOOT,
            RIGHT=12.0 / FOOT, TOLERANCE=0.03 / FOOT, WRITE_DXF_3D=True))
        self.assertEqual([imperial[key] for key in ("PROFILES", "COMPLETE", "PARTIAL", "EMPTY")],
                         [metric[key] for key in ("PROFILES", "COMPLETE", "PARTIAL", "EMPTY")],
                         feedback.text())
        self.assertTrue(any("US survey feet" in text for text in feedback.infos), feedback.text())
        record = json.loads((self.out / "twin_ft" / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["units"]["xy"], "US survey feet")
        self.assertAlmostEqual(record["units"]["xy_to_m"], FOOT, 12)
        self.assertAlmostEqual(record["settings"]["longest_triangle_side"], 2.0 / FOOT, 6)
        self.assertAlmostEqual(record["settings"]["largest_circle_radius_of_a_triangle"],
                               4.0 / FOOT, 6)
        feet_rows = csv_rows(self.out / "twin_ft" / "profile_points.csv")
        metre_rows = csv_rows(self.out / "twin_m" / "profile_points.csv")
        self.assertEqual(len(feet_rows), len(metre_rows))
        worst = 0.0
        for foot, metre in zip(feet_rows, metre_rows):
            self.assertEqual(foot["role"], metre["role"])
            self.assertAlmostEqual((float(foot["x"]) - FX0) * FOOT, float(metre["x"]) - X0,
                                   delta=0.002)
            self.assertAlmostEqual((float(foot["y"]) - FY0) * FOOT, float(metre["y"]) - Y0,
                                   delta=0.002)
            worst = max(worst, abs(float(foot["z"]) * FOOT - float(metre["z"])))
        self.assertLess(worst, 0.002)
        print("TWIN largest height difference feet against metres (m)", worst, flush=True)
        # Stations are written the way of feet: hundreds, then two digits.
        labels = {fields["label"] for fields, _g in
                  layer_rows(self.out / "twin_ft" / "profiles.gpkg", "section_lines")
                  if fields["type"] == "cross-section"}
        self.assertIn("0+32.808", labels)                    # 10 m is 32.808 ft
        self.assertIn("3+60.892", labels)                    # the end, 110 m
        header = (self.out / "twin_ft" / "profiles.dxf").read_bytes()[:20000].decode(
            "ascii", "replace")
        self.assertRegex(header, r"\$INSUNITS\s+70\s+2\s")

    def test_31_degrees_and_unknown_units(self):
        # A file without CRS, declared in degrees: refused, nothing written.
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("degrees", INPUT=str(NO_CRS),
                          CRS=QgsCoordinateReferenceSystem("EPSG:4326")))
        self.assertIn("degrees", str(caught.exception))
        self.assertFalse((self.out / "degrees").exists())
        # Without any CRS: the run says that metres are assumed.
        layer = line_layer([[(X0 + 5, Y0), (X0 + 115, Y0)]], crs="")
        _results, feedback = run(self.base("no_crs", INPUT=str(NO_CRS), LINES=layer))
        self.assertTrue(any("metres are assumed" in text for text in feedback.warnings),
                        feedback.warnings)
        # The units forced to feet: the automatic triangle side is 2 m in feet.
        _results, feedback = run(self.base("forced", INPUT=str(NO_CRS), LINES=layer, UNITS=2))
        record = json.loads((self.out / "forced" / "run.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(record["settings"]["longest_triangle_side"], 2.0 / 0.3048, 6)
        self.assertAlmostEqual(record["settings"]["largest_circle_radius_of_a_triangle"],
                               4.0 / 0.3048, 6)
        self.assertFalse(any("metres are assumed" in text for text in feedback.warnings))

    def test_32_the_units_of_the_crs_that_was_given_are_used(self):
        """A point cloud in feet whose file says nothing, with its CRS given in the form: the
        same ground as the file that states that CRS. The heights can have a unit of their own."""
        bare = WORK / "scene_ft_bare.las"
        make_scene([(bare, -1.0, 1000.0)], origin=[FX0, FY0], keys=None, unit=FOOT)
        layer = axis_layer((FX0, FY0), FOOT, "EPSG:2263")
        sizes = dict(LINES=layer, INTERVAL=10.0 / FOOT, LEFT=10.0 / FOOT, RIGHT=12.0 / FOOT,
                     TOLERANCE=0.03 / FOOT, WRITE_DXF=True)
        stated, _feedback = run(self.base("said_ft", INPUT=str(FEET), **sizes))
        given, feedback = run(self.base("given_ft", INPUT=str(bare),
                                        CRS=QgsCoordinateReferenceSystem("EPSG:2263"), **sizes))
        self.assertEqual([given[key] for key in ("PROFILES", "COMPLETE", "PARTIAL", "EMPTY")],
                         [stated[key] for key in ("PROFILES", "COMPLETE", "PARTIAL", "EMPTY")],
                         feedback.text())
        for table in ("profile_points.csv", "profiles.dxf"):
            # (The drawing names its point cloud.)
            self.assertEqual((self.out / "given_ft" / table).read_bytes().replace(b"scene_ft_bare", b"scene_feet"),
                             (self.out / "said_ft" / table).read_bytes(), table)
        record = json.loads((self.out / "given_ft" / "run.json").read_text(encoding="utf-8"))
        self.assertEqual((record["units"]["xy"], record["units"]["z"]),
                         ("US survey feet", "US survey feet"))
        self.assertAlmostEqual(record["settings"]["longest_triangle_side"], 2.0 / FOOT, 6)
        self.assertFalse(any("metres are assumed" in text for text in feedback.warnings),
                         feedback.warnings)
        self.assertTrue(any("lengths in US survey feet" in text and "CRS parameter" in text
                            for text in feedback.infos), feedback.infos)
        # What was chosen in 'Units of the point cloud' comes before the CRS.
        _results, feedback = run(self.base("forced_ft", INPUT=str(bare), UNITS=1,
                                           CRS=QgsCoordinateReferenceSystem("EPSG:2263"), **sizes))
        record = json.loads((self.out / "forced_ft" / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["settings"]["longest_triangle_side"], 2.0)
        units = module("processing.tool_common").units_of_crs
        for code, xy, z in (("EPSG:32631", 1.0, 1.0), ("EPSG:2263", FOOT, FOOT),
                            ("EPSG:8357", 1.0, 1.0)):
            crs = QgsCoordinateReferenceSystem(code)
            if crs.isValid() and not crs.isGeographic():
                found = units(crs)
                self.assertAlmostEqual(found.xy_to_m, xy, 12, code)
                self.assertAlmostEqual(found.z_to_m, z, 12, code)
        self.assertIsNone(units(QgsCoordinateReferenceSystem("EPSG:4326")))

    def test_34_files_this_tool_did_not_make_are_not_replaced(self):
        kind = algorithm_module.ProfilesAlgorithm
        folder = WORK / f"names_of_others_{int(time.time())}"
        folder.mkdir()
        drawing, record = folder / "profiles.dxf", folder / "run.json"
        kind()._refuse_other_files(folder, algorithm_module.DELIVERY)
        drawing.write_text("a drawing of the user", encoding="utf-8")
        for text, refused in ((None, ["profiles.dxf"]),
                              ({"tool": "Power line clearance", "files": ["profiles.dxf", "run.json"]},
                               ["profiles.dxf", "run.json"]),
                              ({"tool": algorithm_module.TOOL, "files": ["profiles.gpkg", "run.json"]}, ["profiles.dxf"]),
                              ({"tool": algorithm_module.TOOL, "files": ["profiles.dxf", "run.json"]}, [])):
            if text is not None:
                record.write_text(json.dumps(text), encoding="utf-8")
            if not refused:
                kind()._refuse_other_files(folder, algorithm_module.DELIVERY)
                self.assertIn("profiles.dxf", kind._own_files(folder))
                continue
            with self.assertRaises(QgsProcessingException) as caught:
                kind()._refuse_other_files(folder, algorithm_module.DELIVERY)
            for name in refused:
                self.assertIn(name, str(caught.exception))
        self.assertEqual(drawing.read_text(encoding="utf-8"), "a drawing of the user")

    def test_33_a_line_drawn_over_a_point_cloud_without_crs(self):
        """The map shows a point cloud without a CRS at the coordinates of its file: a line
        drawn on it with the button of the panel has those coordinates, whatever the CRS of the
        project. Without a CRS anywhere, and with the CRS given in the form."""
        from qgis.core import QgsPointCloudLayer
        plain, _feedback = run(self.base("drawn_utm"))
        expected = (self.out / "drawn_utm" / "profile_points.csv").read_bytes()
        project = QgsProject.instance()

        def drawn():
            return draw_module.store_drawn_line(
                project, QgsGeometry.fromPolylineXY([QgsPointXY(X0 + 5, Y0), QgsPointXY(X0 + 115, Y0)]),
                QgsCoordinateReferenceSystem("EPSG:4326"), "Profile line (drawn)")

        # Not a layer of the project: the coordinates are used, with a warning.
        results, feedback = run(self.base("drawn_1", INPUT=str(NO_CRS), LINES=drawn()))
        self.assertEqual(results["PROFILES"], plain["PROFILES"])
        self.assertEqual((self.out / "drawn_1" / "profile_points.csv").read_bytes(), expected)
        self.assertTrue(any("the line was drawn on the map" in text for text in feedback.warnings),
                        feedback.warnings)
        # Shown by the project without a CRS; then its CRS is given in the form.
        shown = QgsPointCloudLayer(str(NO_CRS), "no_crs", "pdal")
        shown.setCrs(QgsCoordinateReferenceSystem())
        project.addMapLayer(shown)
        for name, more in (("drawn_2", {}),
                           ("drawn_3", {"CRS": QgsCoordinateReferenceSystem("EPSG:32631")})):
            _results, feedback = run(self.base(name, INPUT=str(NO_CRS), LINES=drawn(), **more))
            self.assertEqual((self.out / name / "profile_points.csv").read_bytes(), expected, name)
            self.assertTrue(any("shows this point cloud without a CRS" in text
                                for text in feedback.infos), feedback.text())
        # The layer was given a CRS in QGIS: it is that of the coordinates, and it is said.
        shown.setCrs(QgsCoordinateReferenceSystem("EPSG:32631"))
        _results, feedback = run(self.base("drawn_4", INPUT=str(NO_CRS)))
        self.assertEqual((self.out / "drawn_4" / "profile_points.csv").read_bytes(), expected)
        self.assertTrue(any("the one of its layer in the project is used" in text
                            for text in feedback.warnings), feedback.warnings)
        qgis_layers.settle()
        project.removeMapLayer(shown.id())
        # A line of another layer still needs a CRS on both sides.
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("drawn_5", INPUT=str(NO_CRS)))
        self.assertIn("no coordinate reference system", str(caught.exception))

    # ---- refusals, cancel, earlier results ---------------------------------
    def test_40_refusals_say_why_and_write_nothing(self):
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("no_ground", INPUT=str(UNCLASSIFIED)))
        text = str(caught.exception)
        self.assertIn("No point of class 2 lies along the profiles", text)
        self.assertIn("Classes found there: 1 (", text)
        self.assertFalse((self.out / "no_ground").exists())
        away = line_layer([[(X0 + 5, Y0 + 900), (X0 + 115, Y0 + 900)]])
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("away", LINES=away))
        self.assertIn("None of the profiles lies over the point cloud", str(caught.exception))
        self.assertFalse((self.out / "away").exists())
        for wrong, part in (({"GROUND_CLASSES": "ground"}, "Ground classes"),
                            ({"LEFT": 0.0, "RIGHT": 0.0}, "widths"),
                            ({"INPUT": None}, "Choose a point cloud")):
            with self.assertRaises(QgsProcessingException) as caught:
                run(self.base("wrong", **wrong))
            self.assertIn(part, str(caught.exception))
            self.assertFalse((self.out / "wrong").exists())
        empty = line_layer([])
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("no_line", LINES=empty))
        self.assertIn("holds no line", str(caught.exception))

    def test_41_cancel_leaves_no_output_and_keeps_the_earlier_results(self):
        fresh = self.out / "cancel_fresh"
        feedback = CancelOn("Reading the ground points")
        with self.assertRaises(QgsProcessingException):
            run(self.base("cancel_fresh"), feedback)
        self.assertFalse(fresh.exists(), "a folder made by a cancelled run was left")
        run(self.base("cancel_kept"))
        before = tree_state(self.out / "cancel_kept")
        with self.assertRaises(QgsProcessingException):
            run(self.base("cancel_kept", INTERVAL=5.0), CancelOn("Reading the ground points"))
        self.assertEqual(tree_state(self.out / "cancel_kept"), before)

    def test_42_rerun_replaces_the_results_and_removes_what_it_no_longer_makes(self):
        folder = self.out / "rerun"
        run(self.base("rerun", WRITE_DXF_3D=True, TABLE_STEP=1.0))
        (folder / "notes.txt").write_text("mine", encoding="utf-8")
        results, feedback = run(self.base("rerun", INTERVAL=20.0, WRITE_DXF=False))
        self.assertEqual(results["PROFILES"], 8)
        self.assertEqual(sorted(path.name for path in folder.iterdir()),
                         ["notes.txt", "profile_points.csv", "profiles.gpkg", "run.json"])
        self.assertTrue(any("Removed from the output folder" in text for text in feedback.infos))
        self.assertEqual((folder / "notes.txt").read_text(encoding="utf-8"), "mine")
        self.assertEqual(len(layer_rows(folder / "profiles.gpkg", "section_lines")), 8)

    def test_43_result_open_in_a_program_is_refused_before_the_run(self):
        folder = self.out / "in_use"
        run(self.base("in_use"))
        before = tree_state(folder)
        with open(folder / "profile_points.csv", "rb"):
            if os.name != "nt":
                self.skipTest("an open file can be replaced on this system")
            with self.assertRaises(QgsProcessingException) as caught:
                run(self.base("in_use", INTERVAL=5.0))
            self.assertIn("open in a program", str(caught.exception))
            self.assertIn("profile_points.csv", str(caught.exception))
        self.assertEqual(tree_state(folder), before)

    def test_44_plan_only_writes_the_section_lines_and_touches_nothing_else(self):
        folder = self.out / "plan"
        run(self.base("plan"))
        before = tree_state(folder)
        results, feedback = run(self.base("plan", PLAN_ONLY=True, INTERVAL=5.0))
        self.assertEqual((results["PROFILES"], results["COMPLETE"]), (24, 0))
        after = tree_state(folder)
        self.assertEqual({name: data for name, data in after.items()
                          if name != "profiles_preview.gpkg"}, before)
        rows = layer_rows(folder / "profiles_preview.gpkg", "section_lines")
        self.assertEqual(len(rows), 24)
        self.assertEqual({fields["status"] for fields, _g in rows}, {"planned"})
        self.assertIsNone(layer_rows(folder / "profiles_preview.gpkg", "terrain_lines"))
        # The planned lines, edited or not, can be cut as they are drawn.
        preview = QgsVectorLayer(f"{folder / 'profiles_preview.gpkg'}|layername=section_lines",
                                 "preview", "ogr")
        QgsProject.instance().addMapLayer(preview)
        results, feedback = run(self.base("plan", LINES=preview, MODE=3))
        self.assertEqual(results["PROFILES"], 24, feedback.text())
        names = {fields["profile"] for fields, _g in
                 layer_rows(folder / "profiles.gpkg", "section_lines")}
        self.assertIn("A1 0+055", names)
        # Lines taken from the file the run replaces are refused.
        own = QgsVectorLayer(f"{folder / 'profiles.gpkg'}|layername=section_lines", "own", "ogr")
        QgsProject.instance().addMapLayer(own)
        with self.assertRaises(QgsProcessingException) as caught:
            run(self.base("plan", LINES=own, MODE=3))
        self.assertIn("which this run would replace", str(caught.exception))

    def test_45_point_limit_is_marked_never_enforced(self):
        results, feedback = run(self.base("limit", MAX_POINTS=2, MODE=1))
        self.assertTrue(any("need more than 2 points" in text for text in feedback.warnings),
                        feedback.warnings)
        notes = [fields["note"] for fields, _g in
                 layer_rows(self.out / "limit" / "profiles.gpkg", "section_lines")]
        self.assertTrue(all(note and "limit 2" in note for note in notes), notes)
        self.assertEqual(results["PROFILES"], 12)

    def test_46_the_circle_of_a_triangle_is_a_setting_that_is_said_and_recorded(self):
        """The second limit of a triangle next to its longest side: an
        advanced parameter, said in the log and written in the record. One
        too small for the longest side is run and warned about."""
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        definition = algorithm.parameterDefinition("MAX_CIRCLE")
        self.assertIsNotNone(definition)
        self.assertTrue(definition.flags() & algorithm_module._FLAG_ADVANCED)
        self.assertEqual(definition.defaultValue(), 0.0)
        self.assertTrue(definition.description().startswith("Thin triangles at the edge of a gap"))
        _results, feedback = run(self.base("circle_default"))
        self.assertTrue(any("Longest triangle side: 2.000. Largest circle of a triangle: "
                            "radius 4.000." in text for text in feedback.infos), feedback.text())
        self.assertFalse(any("circle" in text for text in feedback.warnings), feedback.warnings)
        default_rows = csv_rows(self.out / "circle_default" / "profile_points.csv")
        _results, feedback = run(self.base("circle_wide", MAX_CIRCLE=7.5))
        record = json.loads((self.out / "circle_wide" / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["settings"]["largest_circle_radius_of_a_triangle"], 7.5)
        self.assertTrue(any("radius 7.500" in text for text in feedback.infos), feedback.text())
        # On this ground a wider circle adds nothing inside the lines: the
        # same points but at the edge of the ground.
        wide_rows = csv_rows(self.out / "circle_wide" / "profile_points.csv")
        self.assertGreaterEqual(len(wide_rows), len(default_rows))
        _results, feedback = run(self.base("circle_small", MAX_CIRCLE=0.9))
        self.assertTrue(any("largest circle" in text and "more gaps" in text
                            for text in feedback.warnings), feedback.warnings)
        record = json.loads((self.out / "circle_small" / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["settings"]["largest_circle_radius_of_a_triangle"], 0.9)

    def test_47_paths_relative_to_the_start_folder(self):
        """As qgis_process and scripts give them: the program of the tool
        runs in another folder."""
        start = self.out / "start"
        start.mkdir()
        shutil.copyfile(METRES, start / "scene.las")
        before = os.getcwd()
        os.chdir(start)
        try:
            results, _ = run(self.base("unused", INPUT="scene.las", OUTPUT="result"))
        finally:
            os.chdir(before)
        self.assertGreater(results["PROFILES"], 0)
        self.assertEqual(sorted(path.name for path in start.iterdir()), ["result", "scene.las"])
        self.assertTrue((start / "result" / "profiles.gpkg").is_file())

    # ---- layers loaded ------------------------------------------------------
    def test_50_results_are_loaded_as_three_named_layers_in_one_group(self):
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        run(self.base("loaded", LOAD_RESULTS=True), context=context)
        details = context.layersToLoadOnCompletion()
        names = sorted(detail.name for detail in details.values())
        self.assertEqual(names, ["scene: gaps (no ground)", "scene: section lines",
                                 "scene: terrain lines"])
        if hasattr(next(iter(details.values())), "groupName"):
            self.assertEqual({detail.groupName for detail in details.values()},
                             {"scene: profiles"})
        for source, detail in details.items():
            layer = QgsVectorLayer(source, detail.name, "ogr")
            self.assertTrue(layer.isValid(), source)
            self.assertEqual(layer.crs().authid(), "EPSG:32631")
            detail.postProcessor().postProcessLayer(layer, context, Feedback())
            if "section lines" in detail.name:
                self.assertEqual(layer.renderer().type(), "categorizedSymbol")
                self.assertTrue(layer.labelsEnabled())
        # A run without gaps loads two layers.
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        short = line_layer([[(X0 + 5, Y0), (X0 + 45, Y0)]])
        run(self.base("loaded_short", LINES=short, LOAD_RESULTS=True), context=context)
        self.assertEqual(len(context.layersToLoadOnCompletion()), 2)


class Interface:
    def __init__(self):
        self.window = QMainWindow()
        self.canvas = QgsMapCanvas()
        self.bar = QgsMessageBar()

    def mainWindow(self):  # noqa: N802
        return self.window

    def mapCanvas(self):  # noqa: N802
        return self.canvas

    def messageBar(self):  # noqa: N802
        return self.bar

    def browserModel(self):  # noqa: N802
        return None


class ProfilePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        write_scenes()
        cls.out = WORK / f"panel_{int(time.time())}"
        cls.out.mkdir()

    def setUp(self):
        qgis_layers.clear_project()
        QgsProject.instance().setCrs(QgsCoordinateReferenceSystem("EPSG:32631"))
        self.iface = Interface()
        self.iface.canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:32631"))
        _key, title, icon, algorithm_id, summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "profiles")
        self.dock = panel_module.ToolDock(self.iface, algorithm_id, title, summary,
                                          icons.tool_icon(icon))
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)

    def tearDown(self):
        self.dock.shutdown()
        self.iface.window.close()
        qgis_layers.clear_project()

    def test_60_the_panel_has_the_form_and_proposes_the_output_folder(self):
        self.assertEqual(self.dock.windowTitle(), "Profiles and cross-sections")
        names = [d.name() for d in self.dock.algorithm.parameterDefinitions()]
        self.assertEqual(sorted(self.dock.parameter_names()), sorted(names))
        self.assertEqual(list(self.dock.inputs), ["INPUT"])
        self.assertEqual(list(self.dock.tile_lists), ["TILES"])
        self.dock.set_value("INPUT", str(METRES))
        values = self.dock.parameter_values()
        self.dock._propose_outputs(values)
        self.assertEqual(Path(str(values["OUTPUT"])), WORK / "scene_profiles")
        # The other tools have no drawing button: the panel is theirs unchanged.
        for other in ("aeriallidar:classfrompolygons", "aeriallidar:buildingfootprints"):
            dock = panel_module.ToolDock(self.iface, other, "Title", "Summary",
                                         icons.tool_icon("footprints"), self.iface.window)
            self.assertEqual(dock._draw_buttons, {})
            dock.shutdown()
            dock.deleteLater()

    def test_61_a_line_drawn_on_the_map_becomes_the_lines_of_the_run(self):
        self.assertEqual(list(self.dock._draw_buttons), ["LINES"])
        button, hint = self.dock._draw_buttons["LINES"]
        self.assertFalse(button.isChecked())
        button.setChecked(True)
        tool = self.dock._draw_tool
        self.assertIsInstance(tool, draw_module.LineDrawTool)
        self.assertIs(self.iface.canvas.mapTool(), tool)
        self.assertFalse(tool.finish(), "a line needs two points")
        tool.add_point(QgsPointXY(X0 + 5, Y0))
        tool.add_point(QgsPointXY(X0 + 60, Y0))
        tool.add_point(QgsPointXY(X0 + 60, Y0))            # the second click of a double click
        tool.add_point(QgsPointXY(X0 + 115, Y0 + 3))
        tool.remove_last()
        tool.add_point(QgsPointXY(X0 + 115, Y0))
        self.assertTrue(tool.finish())
        self.assertFalse(button.isChecked())
        self.assertIsNone(self.dock._draw_tool)
        drawn = [layer for layer in QgsProject.instance().mapLayers().values()
                 if layer.customProperty(draw_module.DRAWN_PROPERTY)]
        self.assertEqual(len(drawn), 1)
        layer = drawn[0]
        self.assertEqual((layer.name(), layer.featureCount(), layer.crs().authid()),
                         ("Profile line (drawn)", 1, "EPSG:32631"))
        feature = next(layer.getFeatures())
        self.assertAlmostEqual(feature.geometry().length(), 110.0, 6)
        value = self.dock.parameter_values()["LINES"]
        self.assertIn(layer.id(), str(getattr(value, "source", value).staticValue()
                                      if hasattr(getattr(value, "source", value), "staticValue")
                                      else value))
        self.assertIn("Line drawn", self.dock.status.text())
        # A second line replaces the first: one layer, one feature.
        button.setChecked(True)
        tool = self.dock._draw_tool
        tool.add_point(QgsPointXY(X0 + 5, Y0 + 1))
        tool.add_point(QgsPointXY(X0 + 45, Y0 + 1))
        self.assertTrue(tool.finish())
        drawn = [found for found in QgsProject.instance().mapLayers().values()
                 if found.customProperty(draw_module.DRAWN_PROPERTY)]
        self.assertEqual(len(drawn), 1)
        self.assertEqual(drawn[0].featureCount(), 1)
        self.assertAlmostEqual(next(drawn[0].getFeatures()).geometry().length(), 40.0, 6)
        # Giving up leaves the line and the form as they are.
        button.setChecked(True)
        self.dock._draw_tool.add_point(QgsPointXY(X0, Y0))
        button.setChecked(False)
        self.assertIsNone(self.dock._draw_tool)
        self.assertEqual(drawn[0].featureCount(), 1)

    def test_62_a_run_from_the_panel_loads_the_results_and_shows_the_warning(self):
        output = self.out / "panel"
        button, _hint = self.dock._draw_buttons["LINES"]
        button.setChecked(True)
        self.dock._draw_tool.add_point(QgsPointXY(X0 + 5, Y0))
        self.dock._draw_tool.add_point(QgsPointXY(X0 + 115, Y0))
        self.dock._draw_tool.finish()
        self.dock.set_value("INPUT", str(METRES))
        self.dock.set_value("LEFT", 10.0)
        self.dock.set_value("RIGHT", 12.0)
        self.dock.set_value("OUTPUT", str(output))
        self.dock._run()
        self.assertIsNotNone(self.dock._task, self.dock.status.text())
        self.assertTrue(wait_for(lambda: self.dock._task is None, 300), "the run did not end")
        status = self.dock.status.text()
        log = self.dock.log.toPlainText()
        self.assertIn("Finished in", status, log[-1500:])
        self.assertIn("1 warning", status)
        self.assertIn("Profiles: 13", status)
        self.assertIn("Ground is missing on 1 of 13", log)
        names = sorted(layer.name() for layer in QgsProject.instance().mapLayers().values())
        self.assertEqual(names, ["Profile line (drawn)", "scene: gaps (no ground)",
                                 "scene: section lines", "scene: terrain lines"])
        panel_rows = csv_rows(output / "profile_points.csv")
        # The same run from Processing gives the same table.
        drawn = next(layer for layer in QgsProject.instance().mapLayers().values()
                     if layer.customProperty(draw_module.DRAWN_PROPERTY))
        processing.run(ALGORITHM, {
            "INPUT": str(METRES), "LINES": drawn, "LEFT": 10.0, "RIGHT": 12.0,
            "OUTPUT": str(self.out / "toolbox"), "LOAD_RESULTS": False},
            feedback=Feedback())
        self.assertEqual(csv_rows(self.out / "toolbox" / "profile_points.csv"), panel_rows)
        # A second run from the panel replaces the files its layers show.
        self.dock.set_value("INTERVAL", 20.0)
        self.dock._run()
        self.assertTrue(wait_for(lambda: self.dock._task is None, 300), "the rerun did not end")
        self.assertIn("Finished in", self.dock.status.text(),
                      self.dock.log.toPlainText()[-1500:])
        self.assertIn("Profiles: 8", self.dock.status.text())
        names = sorted(layer.name() for layer in QgsProject.instance().mapLayers().values())
        self.assertEqual(names, ["Profile line (drawn)", "scene: gaps (no ground)",
                                 "scene: section lines", "scene: terrain lines"])
        sections = next(layer for layer in QgsProject.instance().mapLayers().values()
                        if layer.name() == "scene: section lines")
        self.assertEqual(sections.featureCount(), 8)

    def test_63_cancel_from_the_panel_leaves_nothing(self):
        output = self.out / "panel_cancel"
        layer = axis_layer()
        self.dock.set_value("INPUT", str(METRES))
        self.dock.set_value("LINES", layer.id())
        self.dock.set_value("OUTPUT", str(output))
        self.dock._run()
        self.assertIsNotNone(self.dock._task)
        self.dock._cancel()
        self.assertTrue(wait_for(lambda: self.dock._task is None, 120), "the run did not end")
        self.assertRegex(self.dock.status.text(), "^Cancelled")     # (then what the tool says of its files)
        self.assertFalse(output.exists())

    def test_64_a_panel_that_was_shut_down_no_longer_follows_the_project(self):
        """When the plugin unloads, QGIS deletes the panel a little later and
        the Processing provider at once. A layer removed in between must not
        make the field that depends on the lines read its parameter."""
        first, second = axis_layer(), axis_layer()
        wrapper = self.dock.wrappers["LINES"]
        seen = []
        wrapper.widgetValueHasChanged.connect(lambda *_args: seen.append(1))
        self.dock.set_value("LINES", first.id())
        self.dock.set_value("LINES", second.id())
        QCoreApplication.processEvents()
        self.assertTrue(seen, "the form follows the chosen layer while the panel lives")
        self.dock.shutdown()
        del seen[:]
        # One layer is left: the list of layers moves to it and says so.
        QgsProject.instance().removeMapLayer(second.id())
        QCoreApplication.processEvents()
        self.assertEqual(seen, [])
        self.assertEqual(QgsProject.instance().mapLayers().get(first.id()), first)
        self.assertTrue(all(w.signalsBlocked() for w in self.dock.wrappers.values()))


def _selected(suite, prefixes):
    picked = unittest.TestSuite()
    for test in suite:
        if any(test.id().split(".")[-1].startswith(prefix) for prefix in prefixes):
            picked.addTest(test)
    return picked


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ProfileChecks)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ProfilePanel))
    wanted = [part.strip() for part in os.environ.get("ALC_PROFILES_TESTS", "").split(",")
              if part.strip()]
    if wanted:
        suite = _selected(suite, wanted)
        if suite.countTestCases() == 0:
            print(f"ALC_PROFILES_TESTS={wanted} matches no check", file=sys.stderr)
            import qgis_exit
            qgis_exit.leave(2)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    QgsApplication.processingRegistry().removeProvider(PROVIDER)
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if outcome.wasSuccessful() and outcome.testsRun > 0 else 1)
