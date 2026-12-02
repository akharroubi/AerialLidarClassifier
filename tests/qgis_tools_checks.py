"""Checks of the 1.3.5 tools in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_tools_checks.py [WORKDIR]

The checks write a small classified scene (t.las: a 24 x 8 m roof at 6 m
on 40 x 40 m of ground, ASPRS class codes, EPSG:32631) into WORKDIR, a new
temporary folder when none is given (ALC_TOOLS_WORK names one too). The
tools environment is the plugin's own: its first use creates it and adds
the packages of the two tools, which needs internet access once.

ALC_TOOLS_TESTS (optional) runs only the checks whose names start with one
of its comma-separated prefixes, for example "test_41,test_43".

The 3D buildings checks run roofer in its Windows work folder (under
%LOCALAPPDATA%, else ProgramData); a run that sets LOCALAPPDATA, ProgramData
and ALLUSERSPROFILE to other folders moves those work folders there. One
check (test_59) runs the tool inside the QGIS GUI executable (qgis-bin.exe,
or qgis-ltr-bin.exe on QGIS 3), which is not long path aware, with a
profile in WORKDIR: a QGIS window opens for a minute or two.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsFeature,
    QgsField, QgsGeometry, QgsProcessingContext, QgsProcessingException,
    QgsProcessingFeedback, QgsProcessingFeatureSourceDefinition, QgsProject, QgsRectangle,
    QgsVectorFileWriter, QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

from qgis.PyQt.QtCore import QVariant  # noqa: E402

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


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


provider_module = module("processing.provider")
PROVIDER = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
tools_env = module("utils.tools_env")
config = module("core.footprints_config")

_WORK = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ALC_TOOLS_WORK", "")
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_tools_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
SOURCE = WORK / "t.las"
X0, Y0 = 500000.0, 5600000.0

_SCENE = """
import sys
import numpy as np
from footprints.io_las import PointCloud, write_las

x0, y0 = 500000.0, 5600000.0
roof = (x0 + 8, y0 + 16, x0 + 32, y0 + 24)


def grid(a, b, c, d, step, z):
    X, Y = np.meshgrid(np.arange(a + step / 2, c, step), np.arange(b + step / 2, d, step))
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))])


g = grid(x0, y0, x0 + 40, y0 + 40, 0.5, 0.0)
g = g[~((g[:, 0] > roof[0]) & (g[:, 0] < roof[2]) & (g[:, 1] > roof[1]) & (g[:, 1] < roof[3]))]
r = grid(*roof, 0.25, 6.0)
xyz = np.vstack([g, r])
cls = np.r_[np.full(len(g), 2, np.uint8), np.full(len(r), 6, np.uint8)]
n = len(xyz)
write_las(PointCloud(xyz[:, 0], xyz[:, 1], xyz[:, 2], cls, np.ones(n, np.uint8),
                     np.ones(n, np.uint8)), sys.argv[1], epsg=32631)
"""


def write_scene(path):
    """The test scene, written in the tools environment (its first use
    installs the packages of both tools)."""
    proc = module("utils.proc")
    tool_process = module("utils.tool_process")
    tools_env.ensure(tuple(tools_env.BASE_PACKAGES) + tuple(config.PACKAGES),
                     "the packages of the tools", print, lambda: False)
    done = proc.run([tools_env.tools_python(), "-c", _SCENE, str(path)], timeout=600,
                    env=tool_process.tool_environment(ROOT / "tools"))
    if done.returncode != 0 or not Path(path).is_file():
        raise RuntimeError(f"the test scene could not be written: {done.stderr or done.stdout}")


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


def read_classes(path):
    """Classification of every point, read in the tools environment (QGIS's
    own Python has no laspy)."""
    proc = module("utils.proc")
    code = ("import laspy, json, sys, numpy as np\n"
            "las = laspy.read(sys.argv[1])\n"
            "c = np.asarray(las.classification)\n"
            "print(json.dumps({'n': int(c.size), 'x': np.asarray(las.x).round(3).tolist(),"
            " 'y': np.asarray(las.y).round(3).tolist(), 'c': c.tolist()}))\n")
    result = proc.run([tools_env.tools_python(), "-c", code, str(path)], timeout=300,
                      env=module("utils.tool_process").tool_environment())
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


def polygon_layer(path, rings, crs="EPSG:32631", classes=None, name="polygons"):
    """A GeoPackage polygon layer; ``classes`` fills an integer field 'code'."""
    layer = QgsVectorLayer(f"Polygon?crs={crs}", name, "memory")
    data = layer.dataProvider()
    data.addAttributes([QgsField("code", QVariant.Int)])
    layer.updateFields()
    features = []
    for position, wkt in enumerate(rings):
        feature = QgsFeature(layer.fields())
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        value = classes[position] if classes else None
        feature.setAttributes([value])
        features.append(feature)
    data.addFeatures(features)
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GPKG"
    options.layerName = name
    error = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, str(path), QgsProject.instance().transformContext(), options)
    if error[0] != QgsVectorFileWriter.WriterError.NoError:
        raise RuntimeError(str(error))
    loaded = QgsVectorLayer(f"{path}|layername={name}", name, "ogr")
    if not loaded.isValid():
        raise RuntimeError(f"layer not written: {path}")
    return loaded


def box_wkt(x0, y0, x1, y1):
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


class CancelOn(Feedback):
    """Presses Cancel when a message holds ``marker`` (or, with a number, when
    the progress reaches it): the stop lands inside that step."""

    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    def _look(self, text):
        if isinstance(self.marker, str) and self.marker in str(text):
            self.cancel()

    def pushInfo(self, text):  # noqa: N802
        super().pushInfo(text)
        self._look(text)

    def pushConsoleInfo(self, text):  # noqa: N802
        super().pushConsoleInfo(text)
        self._look(text)

    def setProgress(self, value):  # noqa: N802
        super().setProgress(value)
        if not isinstance(self.marker, str) and value >= self.marker:
            self.cancel()


DELIVERY = ["t_buildings.city.json", "t_buildings.gpkg", "t_buildings_run.json"]


def work_folders():
    """Work folders of roofer present now, in every place the tool may use."""
    algorithm = module("processing.buildings3d_algorithm")
    found = set()
    for root in getattr(algorithm, "work_roots", list)():
        if root.is_dir():
            found |= {str(entry) for entry in root.iterdir()}
    return found


def subprocess_run(cmd):
    """Run a Windows command of a check; its failure fails the check."""
    import subprocess
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0:
        said = (done.stdout + done.stderr).decode("utf-8", errors="replace")
        raise RuntimeError(f"{cmd}: {said}")
    return done


def gui_executable():
    """The QGIS GUI program next to this Python (qgis-ltr-bin.exe for QGIS 3
    LTR, qgis-bin.exe otherwise), or None."""
    folder = Path(sys.executable).resolve().parent
    from qgis.core import Qgis
    names = ["qgis-ltr-bin.exe", "qgis-bin.exe"]
    if Qgis.QGIS_VERSION_INT >= 40000:
        names.reverse()
    for name in names:
        if (folder / name).is_file():
            return folder / name
    return None


def strip_crs(source, target):
    """A copy of ``source`` with no CRS at all (its projection records removed)."""
    proc = module("utils.proc")
    code = ("import laspy, sys\n"
            "las = laspy.read(sys.argv[1])\n"
            "las.header.vlrs.clear()\n"
            "las.write(sys.argv[2])\n"
            "assert laspy.read(sys.argv[2]).header.parse_crs() is None\n")
    done = proc.run([tools_env.tools_python(), "-c", code, str(source), str(target)],
                    timeout=300, env=module("utils.tool_process").tool_environment())
    if done.returncode != 0:
        raise RuntimeError(done.stderr or done.stdout)


def run(algorithm, parameters, feedback=None, context=None):
    feedback = feedback or Feedback()
    if context is None:
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
    return processing.run(algorithm, parameters, context=context, feedback=feedback), feedback


class ToolChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SOURCE.is_file():
            write_scene(SOURCE)
        cls.out = WORK / f"run_{int(time.time())}"
        cls.out.mkdir()
        cls.before = SOURCE.read_bytes()
        cls.roof = (X0 + 8, Y0 + 16, X0 + 32, Y0 + 24)

    def tearDown(self):
        self.assertEqual(SOURCE.read_bytes(), self.before, "the input file changed")

    # ---- provider -----------------------------------------------------
    def test_01_provider_lists_the_algorithms(self):
        names = {algorithm.name() for algorithm in PROVIDER.algorithms()}
        self.assertTrue({"classify_point_cloud", "classify_lidar", "classfrompolygons",
                         "buildingfootprints", "buildings3d"} <= names, names)
        # ids of the earlier releases are unchanged (saved models, scripts)
        registry = QgsApplication.processingRegistry()
        for old in ("aeriallidar:classify_point_cloud", "aeriallidar:classify_lidar"):
            self.assertIsNotNone(registry.algorithmById(old), old)

    # ---- class from polygons -------------------------------------------
    def test_10_points_inside_take_the_class(self):
        lake = polygon_layer(self.out / "lake.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        output = self.out / "water.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        data = read_classes(output)
        original = read_classes(SOURCE)
        self.assertEqual(data["n"], original["n"])
        self.assertEqual(data["x"], original["x"])
        inside = [X0 + 2 <= x <= X0 + 12 and Y0 + 2 <= y <= Y0 + 9
                  for x, y in zip(data["x"], data["y"])]
        self.assertGreater(sum(inside), 0)
        for flag, new, old in zip(inside, data["c"], original["c"]):
            self.assertEqual(new, 9 if flag else old)
        self.assertEqual(result["CHANGED"], sum(inside))
        self.assertEqual(result["POINTS"], original["n"])
        self.assertTrue(any("EPSG:32631" in line for line in feedback.infos), feedback.text())
        self.assertEqual(feedback.warnings, [])
        type(self).reference = data["c"]

    def test_11_polygons_in_another_crs_are_reprojected(self):
        transform = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:32631"),
                                           QgsCoordinateReferenceSystem("EPSG:4326"),
                                           QgsProject.instance())
        geometry = QgsGeometry.fromWkt(box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9))
        geometry.transform(transform)
        lake = polygon_layer(self.out / "lake_wgs84.gpkg", [geometry.asWkt(12)], crs="EPSG:4326")
        output = self.out / "water_wgs84.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        self.assertTrue(any("reprojected" in line for line in feedback.infos), feedback.text())
        data = read_classes(output)
        # A box edge reprojected twice may move by a fraction of a millimetre:
        # allow the points lying on an edge to differ, nothing else.
        different = sum(1 for a, b in zip(data["c"], self.reference) if a != b)
        self.assertLessEqual(different, 80, different)
        self.assertGreater(result["CHANGED"], 0)

    def test_12_class_field_null_and_overlap(self):
        layer = polygon_layer(
            self.out / "cover.gpkg",
            [box_wkt(X0, Y0, X0 + 6, Y0 + 6), box_wkt(X0 + 4, Y0 + 4, X0 + 10, Y0 + 10),
             box_wkt(X0 + 30, Y0, X0 + 40, Y0 + 6)],
            classes=[9, 5, None])
        output = self.out / "cover.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": layer, "CLASS_FIELD": "code",
            "OUTPUT": str(output), "LOAD_AS_LAYER": False})
        data = read_classes(output)
        original = read_classes(SOURCE)
        for x, y, new, old in zip(data["x"], data["y"], data["c"], original["c"]):
            in_first = X0 <= x <= X0 + 6 and Y0 <= y <= Y0 + 6
            in_second = X0 + 4 <= x <= X0 + 10 and Y0 + 4 <= y <= Y0 + 10
            self.assertEqual(new, 9 if in_first else 5 if in_second else old)
        text = " ".join(feedback.warnings)
        self.assertIn("empty value", text)
        self.assertIn("overlap", text)

    def test_13_selected_features_and_source_classes(self):
        layer = polygon_layer(self.out / "two.gpkg", [box_wkt(X0, Y0, X0 + 40, Y0 + 40),
                                                      box_wkt(X0, Y0, X0 + 5, Y0 + 5)])
        QgsProject.instance().addMapLayer(layer)
        try:
            layer.selectByIds([feature.id() for feature in layer.getFeatures()][:1])
            output = self.out / "ground_only.laz"
            result, _ = run("aeriallidar:classfrompolygons", {
                "INPUT": str(SOURCE),
                "POLYGONS": QgsProcessingFeatureSourceDefinition(layer.id(), True),
                "TARGET_CLASS": 9, "SOURCE_CLASSES": "2", "OUTPUT": str(output),
                "LOAD_AS_LAYER": False})
            data = read_classes(output)
            original = read_classes(SOURCE)
            self.assertTrue(all(new == (9 if old == 2 else old)
                                for new, old in zip(data["c"], original["c"])))
            self.assertEqual(result["CHANGED"], original["c"].count(2))
        finally:
            QgsProject.instance().removeMapLayer(layer.id())

    def test_14_refusals_write_nothing(self):
        lake = polygon_layer(self.out / "lake2.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        copy = self.out / "copy.las"
        shutil.copyfile(SOURCE, copy)
        content = copy.read_bytes()
        cases = [
            ({"INPUT": str(copy), "OUTPUT": str(copy)}, "never overwritten"),
            ({"INPUT": str(SOURCE), "OUTPUT": str(self.out / "r1.laz"), "CRS": "EPSG:32633"},
             "CRS parameter says"),
            ({"INPUT": str(SOURCE), "OUTPUT": str(self.out / "r2.laz"), "SOURCE_CLASSES": "2,x"},
             "not a class"),
            ({"INPUT": str(SOURCE), "OUTPUT": str(self.out / "r3.laz"), "MODE": 1,
              "CLASS_FIELD": "code"}, "cannot be used"),
        ]
        for extra, message in cases:
            parameters = {"POLYGONS": lake, "TARGET_CLASS": 9, "LOAD_AS_LAYER": False}
            parameters.update(extra)
            with self.assertRaises(QgsProcessingException) as caught:
                run("aeriallidar:classfrompolygons", parameters)
            self.assertIn(message, str(caught.exception))
            if extra["OUTPUT"] != str(copy):
                self.assertFalse(Path(extra["OUTPUT"]).exists(), message)
        self.assertEqual(copy.read_bytes(), content)

    def test_15_layer_input_and_no_overlap_warning(self):
        far = polygon_layer(self.out / "far.gpkg", [box_wkt(X0 + 900, Y0, X0 + 950, Y0 + 50)])
        output = self.out / "far.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": far, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        self.assertEqual(result["CHANGED"], 0)
        text = " ".join(feedback.warnings)
        self.assertIn("No polygon overlaps", text)
        self.assertIn("No point changed class", text)
        self.assertEqual(read_classes(output)["c"], read_classes(SOURCE)["c"])

    def test_16_las14_file_with_extra_fields_is_accepted(self):
        """QGIS cannot open some LAS 1.4 files with extra fields as layers;
        the tools take the file itself, so they must still run on it."""
        proc = module("utils.proc")
        extra = self.out / "extra.laz"
        code = ("import laspy, sys, numpy as np\n"
                "las = laspy.read(sys.argv[1])\n"
                "las = laspy.convert(las, point_format_id=8, file_version='1.4')\n"
                "las.add_extra_dim(laspy.ExtraBytesParams(name='confidence', type=np.float32))\n"
                "las.confidence = np.linspace(0, 1, len(las.points)).astype(np.float32)\n"
                "las.write(sys.argv[2])\n")
        done = proc.run([tools_env.tools_python(), "-c", code, str(SOURCE), str(extra)],
                        timeout=300, env=module("utils.tool_process").tool_environment())
        self.assertEqual(done.returncode, 0, done.stderr)
        lake = polygon_layer(self.out / "lake3.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        output = self.out / "extra_water.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(extra), "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        self.assertGreater(result["CHANGED"], 0, feedback.text())
        self.assertEqual(read_classes(output)["c"], self.reference)

    def test_16b_crs_stored_only_after_the_points_is_kept(self):
        """LAS 1.4 can store its CRS only as an extended record (EVLR) after the
        points; 1.3.5 dropped those records and the output had no CRS."""
        proc = module("utils.proc")
        tool_env = module("utils.tool_process").tool_environment()
        evlr_source = self.out / "crs_in_evlr.las"
        make = ("import laspy, sys, numpy as np\n"
                "from laspy.vlrs.known import WktCoordinateSystemVlr\n"
                "from laspy.vlrs.vlrlist import VLRList\n"
                "las = laspy.read(sys.argv[1])\n"
                "wkt = las.header.parse_crs().to_wkt()\n"
                "las = laspy.convert(las, point_format_id=6, file_version='1.4')\n"
                "kept = [v for v in las.header.vlrs if v.user_id.strip(chr(0)) != 'LASF_Projection']\n"
                "las.header.vlrs.clear(); las.header.vlrs.extend(kept)\n"
                "las.header.global_encoding.wkt = True\n"
                "las.header.evlrs = VLRList([WktCoordinateSystemVlr(wkt), laspy.VLR(\n"
                "    user_id='mine', record_id=42, description='big', record_data=bytes(range(256)) * 344)])\n"
                "las.write(sys.argv[2])\n"
                "check = laspy.read(sys.argv[2]).header\n"
                "assert not [v for v in check.vlrs if v.user_id.strip(chr(0)) == 'LASF_Projection']\n"
                "assert check.parse_crs().to_epsg() == 32631\n")
        done = proc.run([tools_env.tools_python(), "-c", make, str(SOURCE), str(evlr_source)],
                        timeout=300, env=tool_env)
        self.assertEqual(done.returncode, 0, done.stderr)
        describe = ("import laspy, sys, json, hashlib\n"
                    "h = laspy.read(sys.argv[1]).header\n"
                    "crs = h.parse_crs()\n"
                    "print(json.dumps({'evlrs': [[v.user_id.strip(chr(0)), v.record_id,\n"
                    "    hashlib.sha256(v.record_data_bytes()).hexdigest()] for v in h.evlrs or []],\n"
                    "    'epsg': crs.to_epsg() if crs else None, 'points': h.point_count}))\n")

        def records(path):
            out = proc.run([tools_env.tools_python(), "-c", describe, str(path)], timeout=300,
                           env=tool_env)
            self.assertEqual(out.returncode, 0, out.stderr)
            return json.loads(out.stdout.strip().splitlines()[-1])
        before = records(evlr_source)
        self.assertEqual(before["epsg"], 32631)
        self.assertEqual([record[:2] for record in before["evlrs"]],
                         [["LASF_Projection", 2112], ["mine", 42]])
        lake = polygon_layer(self.out / "lake_evlr.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        for suffix in (".las", ".laz"):
            output = self.out / f"evlr_water{suffix}"
            result, feedback = run("aeriallidar:classfrompolygons", {
                "INPUT": str(evlr_source), "POLYGONS": lake, "TARGET_CLASS": 9,
                "OUTPUT": str(output), "LOAD_AS_LAYER": False})
            self.assertGreater(result["CHANGED"], 0, feedback.text())
            after = records(output)
            self.assertEqual(after, before, suffix)
            self.assertEqual(read_classes(output)["c"], self.reference, suffix)
        from qgis.core import QgsPointCloudLayer
        layer = QgsPointCloudLayer(str(self.out / "evlr_water.las"), "evlr", "pdal")
        self.assertTrue(layer.isValid())
        self.assertEqual(layer.crs().authid(), "EPSG:32631")

    def test_17_result_is_registered_for_loading_without_warning(self):
        """The loading step must not need laspy inside QGIS's own Python."""
        lake = polygon_layer(self.out / "lake4.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        for source in (SOURCE, self.out / "extra.laz"):
            if not Path(source).is_file():
                continue
            context = QgsProcessingContext()
            context.setProject(QgsProject.instance())
            output = self.out / f"load_{Path(source).stem}.laz"
            _result, feedback = run("aeriallidar:classfrompolygons", {
                "INPUT": str(source), "POLYGONS": lake, "TARGET_CLASS": 9,
                "OUTPUT": str(output), "LOAD_AS_LAYER": True}, context=context)
            self.assertEqual(feedback.warnings, [], feedback.text())
            self.assertNotIn("laspy", feedback.text())
            registered = [str(key) for key in context.layersToLoadOnCompletion()]
            self.assertEqual(len(registered), 1, registered)
            self.assertIn(output.stem, registered[0])

    def test_18_curved_polygons_are_used(self):
        layer = QgsVectorLayer("CurvePolygon?crs=EPSG:32631", "curved", "memory")
        feature = QgsFeature(layer.fields())
        feature.setGeometry(QgsGeometry.fromWkt(
            f"CURVEPOLYGON(CIRCULARSTRING({X0 + 2} {Y0 + 6}, {X0 + 7} {Y0 + 11}, "
            f"{X0 + 12} {Y0 + 6}, {X0 + 7} {Y0 + 1}, {X0 + 2} {Y0 + 6}))"))
        layer.dataProvider().addFeatures([feature])
        output = self.out / "curved.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": layer, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        data = read_classes(output)
        inside = sum(1 for x, y in zip(data["x"], data["y"])
                     if (x - X0 - 7) ** 2 + (y - Y0 - 6) ** 2 <= 25.0)
        self.assertGreater(result["CHANGED"], 0, feedback.text())
        self.assertLessEqual(abs(result["CHANGED"] - inside), 6)

    def test_19_core_extent_is_brought_into_the_cloud_crs(self):
        """A core extent given in another CRS (the project's) selects the
        same buildings as the same extent in the CRS of the point cloud."""
        folder = self.out / "footprints_core"
        native = QgsRectangle(X0 - 5, Y0 - 5, X0 + 45, Y0 + 45)
        transform = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:32631"),
                                           QgsCoordinateReferenceSystem("EPSG:3857"),
                                           QgsProject.instance())
        web = transform.transformBoundingBox(native)
        extent = (f"{web.xMinimum()},{web.xMaximum()},{web.yMinimum()},{web.yMaximum()} "
                  "[EPSG:3857]")
        result, feedback = run("aeriallidar:buildingfootprints", {
            "INPUT": str(SOURCE), "CLASSIFICATION": 1, "OUTPUT": str(folder),
            "CORE": extent, "AUDIT": False, "LOAD_AS_LAYER": False})
        self.assertEqual(result["BUILDINGS"], 1, feedback.text())
        command = " ".join(feedback.console + feedback.infos)
        record = json.loads((folder / "t_run.json").read_text(encoding="utf-8"))
        core = record.get("core")
        self.assertIsNotNone(core, command[:300])
        self.assertLess(abs(core[0] - native.xMinimum()), 60.0, core)
        self.assertLess(abs(core[1] - native.yMinimum()), 60.0, core)
        # Only the delivery and the verified files of the extraction stay in the folder.
        names = sorted(p.name for p in folder.iterdir())
        self.assertNotIn("t_audited.gpkg", names)
        self.assertNotIn("t_scored.gpkg", names)
        self.assertFalse(any(name.endswith("_shp") for name in names), names)
        self.assertIn("t_delivery.gpkg", names)

    # ---- building footprints -------------------------------------------
    def test_20_footprints_of_a_classified_file(self):
        folder = self.out / "footprints"
        result, feedback = run("aeriallidar:buildingfootprints", {
            "INPUT": str(SOURCE), "CLASSIFICATION": 0, "OUTPUT": str(folder),
            "LOAD_AS_LAYER": False})
        self.assertEqual(result["BUILDINGS"], 1, feedback.text())
        delivery = Path(result["GEOPACKAGE"])
        self.assertTrue(delivery.is_file())
        wall = QgsVectorLayer(result["WALL"], "wall", "ogr")
        roof = QgsVectorLayer(result["ROOF"], "roof", "ogr")
        self.assertTrue(wall.isValid() and roof.isValid())
        self.assertEqual(wall.crs().authid(), "EPSG:32631")
        self.assertEqual(wall.featureCount(), 1)
        footprint = next(wall.getFeatures()).geometry()
        truth = QgsGeometry.fromRect(QgsRectangle(*self.roof))
        iou = footprint.intersection(truth).area() / footprint.combine(truth).area()
        self.assertGreater(iou, 0.85, iou)
        layers = {entry.split("!!::!!")[1] for entry in wall.dataProvider().subLayers()} or set()
        probe = QgsVectorLayer(str(delivery), "probe", "ogr")
        layers = {entry.split("!!::!!")[1] for entry in probe.dataProvider().subLayers()}
        self.assertTrue({"wall_footprint", "roof_outline", "review_queue"} <= layers, layers)
        for field in ("review", "review_why", "review_hint", "qa_flags"):
            self.assertGreaterEqual(wall.fields().lookupField(field), 0, field)
        text = feedback.text()
        self.assertIn("classes present", text)
        self.assertIn("verified", text)
        self.assertIn("not verified", text)
        record = json.loads((folder / "t_run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(record["provenance"]["code_sha256"]), 64)
        self.assertIn("footprints_version", record["provenance"])
        self.assertTrue(json.loads((folder / "t_verification.json").read_text())["ok"])

    def test_22_contradicting_crs_is_refused_and_writes_nothing(self):
        folder = self.out / "footprints_refused"
        with self.assertRaises(QgsProcessingException) as caught:
            run("aeriallidar:buildingfootprints", {
                "INPUT": str(SOURCE), "CLASSIFICATION": 1, "OUTPUT": str(folder),
                "CRS": "EPSG:32633", "LOAD_AS_LAYER": False})
        self.assertIn("refused the input", str(caught.exception))
        self.assertEqual([p.name for p in folder.iterdir() if p.suffix == ".gpkg"], [])

    def test_23_cancel_stops_the_extraction(self):
        from qgis.PyQt.QtCore import QTimer
        folder = self.out / "footprints_cancel"
        feedback = Feedback()
        started = time.monotonic()
        import threading
        threading.Timer(4.0, feedback.cancel).start()
        with self.assertRaises(QgsProcessingException) as caught:
            run("aeriallidar:buildingfootprints", {
                "INPUT": str(SOURCE), "CLASSIFICATION": 1, "OUTPUT": str(folder),
                "LOAD_AS_LAYER": False}, feedback)
        elapsed = time.monotonic() - started
        if "Cancelled" not in str(caught.exception):
            self.skipTest(f"the extraction finished before the cancel ({elapsed:.1f} s)")
        self.assertLess(elapsed, 12.0)
        self.assertFalse((folder / "t_delivery.gpkg").exists())
        del QTimer

    def test_24_unclassified_detection_and_workers(self):
        algorithm = module("processing.footprints_algorithm")
        self.assertTrue(algorithm.is_unclassified({"1": 10}))
        self.assertTrue(algorithm.is_unclassified({"0": 4, "1": 10}))
        self.assertFalse(algorithm.is_unclassified({"1": 10, "2": 3}))
        self.assertFalse(algorithm.is_unclassified({}))
        self.assertEqual(algorithm.default_workers(64e9, 16), 8)
        self.assertEqual(algorithm.default_workers(12e9, 16), 2)
        self.assertEqual(algorithm.default_workers(3e9, 16), 1)
        self.assertEqual(algorithm.default_workers(64e9, 2), 1)
        self.assertEqual(algorithm.default_workers(None, 16), 2)
        polygons = module("processing.polygon_class_algorithm")
        self.assertIsNone(polygons.parse_class_list(""))
        self.assertEqual(polygons.parse_class_list("2"), [2])
        self.assertEqual(polygons.parse_class_list("1, 2;8-10 31"), [1, 2, 8, 9, 10, 31])
        for bad in ("a", "2,x", "300", "9-3", "1-"):
            with self.assertRaises(ValueError):
                polygons.parse_class_list(bad)
        self.assertEqual(polygons.feature_class(9), 9)
        self.assertEqual(polygons.feature_class(9.0), 9)
        self.assertEqual(polygons.feature_class(" 6 "), 6)
        self.assertIsNone(polygons.feature_class(None))
        self.assertIsNone(polygons.feature_class("  "))
        for bad in (9.5, "water", 256, -1, True):
            with self.assertRaises(ValueError):
                polygons.feature_class(bad)

    # ---- panels ----------------------------------------------------------
    # ---- 3D buildings ----------------------------------------------------
    def test_40_roofer_is_pinned_checked_and_unpacked_safely(self):
        """The program is one published version per system; a file that is not
        the published one, or an archive with a path leaving its folder, installs
        nothing."""
        import zipfile
        from unittest.mock import patch
        roofer_config = module("core.roofer_config")
        program = module("utils.roofer_program")
        self.assertEqual(program.platform_key("win32", "AMD64"), ("windows", "x86_64"))
        self.assertEqual(program.platform_key("darwin", "arm64"), ("macos", "arm64"))
        self.assertEqual(program.platform_key("linux", "aarch64"), ("linux", "arm64"))
        for key, (name, size, digest) in roofer_config.ASSETS.items():
            self.assertIn(roofer_config.VERSION, name)
            self.assertEqual(len(digest), 64)
            self.assertGreater(size, 5_000_000)
        with self.assertRaisesRegex(program.RooferUnavailable, "not published for this computer"):
            program.asset("linux", "aarch64")
        with self.assertRaisesRegex(program.RooferUnavailable, "not published for this computer"):
            program.asset("darwin", "x86_64")
        scratch = self.out / "roofer_unit"
        scratch.mkdir()
        evil = scratch / "evil.zip"
        with zipfile.ZipFile(evil, "w") as archive:
            archive.writestr("bin/roofer.exe", b"x")
            archive.writestr("../outside.txt", b"x")
        with self.assertRaisesRegex(program.RooferUnavailable, "unsafe path"):
            program.unpack(evil, scratch / "unpacked")
        self.assertFalse((scratch / "outside.txt").exists())
        # A download that is not the published file: refused, nothing left behind.
        root = scratch / "root"

        def fake_download(url, target, report, cancelled):
            self.assertTrue(url.startswith(roofer_config.RELEASE_URL))
            Path(target).write_bytes(b"not the release")

        with patch.object(program, "root_dir", return_value=root):
            self.assertFalse(program.is_installed())
            with self.assertRaisesRegex(program.RooferUnavailable, "not the published one"):
                program.ensure(download=fake_download)
            self.assertFalse(program.is_installed())
            self.assertEqual([entry.name for entry in root.iterdir()], [])

    def test_41_buildings3d_models_a_roof(self):
        """A flat roof 6 m above flat ground and its outline: one 3D model of the
        right height, in CityJSON and GeoPackage; a footprint elsewhere is counted."""
        footprints = polygon_layer(
            self.out / "roofs.gpkg",
            [box_wkt(*self.roof), box_wkt(X0 + 900, Y0, X0 + 920, Y0 + 20)], name="roofs")
        folder = self.out / "buildings3d"
        stray = Path.cwd() / "roofer.log.json"      # roofer logs into its working folder
        if stray.exists():
            stray.unlink()
        result, feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
            "LOAD_AS_LAYER": False})
        text = feedback.text()
        self.assertFalse(stray.exists(), "roofer left a log file in the current folder")
        self.assertEqual(result["MODELLED"], 1, text)
        self.assertEqual(result["NOT_MODELLED"], 0, text)
        self.assertIn("1 footprint(s) lie outside the point cloud", text)
        self.assertIn("roofer 1.0.0", text)
        city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
        self.assertEqual(city["type"], "CityJSON")
        self.assertEqual(city["version"], "2.0")
        kinds = sorted({city_object["type"] for city_object in city["CityObjects"].values()})
        self.assertEqual(kinds, ["Building", "BuildingPart"])
        buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        surfaces = QgsVectorLayer(result["SURFACES"], "surfaces", "ogr")
        self.assertTrue(buildings.isValid() and surfaces.isValid())
        self.assertEqual(buildings.crs().authid(), "EPSG:32631")
        self.assertEqual(buildings.featureCount(), 1)
        feature = next(buildings.getFeatures())
        self.assertEqual(feature["modelled"], 1)
        self.assertAlmostEqual(float(feature["height"]), 6.0, delta=0.3)
        self.assertEqual(feature["roof_type"], "horizontal")
        truth = QgsGeometry.fromRect(QgsRectangle(*self.roof))
        outline = feature.geometry()
        self.assertGreater(outline.intersection(truth).area() / outline.combine(truth).area(), 0.9)
        for field in ("review", "review_why", "review_hint", "rmse", "volume", "nodata_frac"):
            self.assertGreaterEqual(buildings.fields().lookupField(field), 0, field)
        types = {f["type"] for f in surfaces.getFeatures()}
        self.assertTrue({"RoofSurface", "WallSurface"} <= types, types)
        roof = [f for f in surfaces.getFeatures() if f["type"] == "RoofSurface"]
        self.assertAlmostEqual(sum(float(f["area"]) for f in roof), 24.0 * 8.0, delta=12.0)
        self.assertAlmostEqual(float(roof[0]["z_max"]), 6.0, delta=0.3)
        record = json.loads((folder / "t_buildings_run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["modelled"], 1)
        self.assertIn("roofer 1.0.0", record["roofer"])
        # Nothing but the three files of the delivery is left in the folder.
        self.assertEqual(sorted(entry.name for entry in folder.iterdir()),
                         ["t_buildings.city.json", "t_buildings.gpkg", "t_buildings_run.json"])
        # While the result is open (its layers in QGIS), Windows cannot replace
        # it: the tool says so before running anything.
        if sys.platform == "win32":
            with self.assertRaisesRegex(QgsProcessingException, "is in use"):
                run("aeriallidar:buildings3d", {
                    "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
                    "LOAD_AS_LAYER": False})
        del feature, roof, buildings, surfaces
        # A second run replaces its own files.
        again, _feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "OUTPUT": str(folder), "LOD": 3,
            "LOAD_AS_LAYER": False})
        self.assertEqual(again["MODELLED"], 1)
        city = json.loads(Path(again["CITYJSON"]).read_text(encoding="utf-8"))
        lods = {str(geometry.get("lod")) for city_object in city["CityObjects"].values()
                for geometry in city_object.get("geometry") or []}
        self.assertTrue({"1.2", "1.3", "2.2"} <= lods, lods)

    def test_42_buildings3d_refusals_write_nothing(self):
        footprints = polygon_layer(self.out / "roof_only.gpkg", [box_wkt(*self.roof)], name="roof")
        # 1. Footprints that do not lie on the point cloud.
        far = polygon_layer(self.out / "far_roofs.gpkg",
                            [box_wkt(X0 + 900, Y0, X0 + 920, Y0 + 20)], name="far")
        folder = self.out / "buildings3d_far"
        with self.assertRaisesRegex(QgsProcessingException, "No footprint lies on the point cloud"):
            run("aeriallidar:buildings3d", {"INPUT": str(SOURCE), "FOOTPRINTS": far,
                                            "OUTPUT": str(folder), "LOAD_AS_LAYER": False})
        self.assertEqual(list(folder.iterdir()), [])
        # 2. A file without building points.
        everything = polygon_layer(self.out / "all.gpkg",
                                   [box_wkt(X0 - 5, Y0 - 5, X0 + 45, Y0 + 45)], name="all")
        no_buildings = self.out / "no_buildings.laz"
        run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": everything, "TARGET_CLASS": 1,
            "SOURCE_CLASSES": "6", "OUTPUT": str(no_buildings), "LOAD_AS_LAYER": False})
        folder = self.out / "buildings3d_none"
        with self.assertRaisesRegex(QgsProcessingException, "no point in class 6"):
            run("aeriallidar:buildings3d", {"INPUT": str(no_buildings), "FOOTPRINTS": footprints,
                                            "OUTPUT": str(folder), "LOAD_AS_LAYER": False})
        self.assertEqual(list(folder.iterdir()), [])
        # 3. A result file in the folder that this tool did not write.
        folder = self.out / "buildings3d_foreign"
        folder.mkdir()
        (folder / "t_buildings.gpkg").write_bytes(b"mine")
        with self.assertRaisesRegex(QgsProcessingException, "this tool did not"):
            run("aeriallidar:buildings3d", {"INPUT": str(SOURCE), "FOOTPRINTS": footprints,
                                            "OUTPUT": str(folder), "LOAD_AS_LAYER": False})
        self.assertEqual((folder / "t_buildings.gpkg").read_bytes(), b"mine")
        # 4. A roofer program that does not exist.
        with self.assertRaisesRegex(QgsProcessingException, "is not a file"):
            run("aeriallidar:buildings3d", {
                "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "ROOFER": str(self.out / "none.exe"),
                "OUTPUT": str(self.out / "buildings3d_custom"), "LOAD_AS_LAYER": False})
        # 5. The command line always names every level of detail and the pinned classes.
        algorithm = module("processing.buildings3d_algorithm")
        command = algorithm.roofer_command(
            "roofer", "cloud.laz", "fp.gpkg", "out", ("2.2",), 4,
            {"complexity": 0.888, "plane_epsilon": 0.3, "plane_min_points": 15,
             "density_cap": 20.0, "clip_terrain": True, "srs": ""})
        for expected in ("--no-lod12", "--no-lod13", "--lod22", "--bld-class", "--grnd-class",
                         "--no-tiling", "--clip-terrain"):
            self.assertIn(expected, command)
        self.assertNotIn("--srs", command)
        self.assertEqual(command[-3:], ["cloud.laz", "fp.gpkg", "out"])
        self.assertEqual(algorithm.default_jobs(36), 8)
        self.assertEqual(algorithm.default_jobs(1), 2)

    def _buildings3d(self, source, folder, feedback=None, footprints=None, **extra):
        footprints = footprints or polygon_layer(
            self.out / f"fp_{abs(hash(str(folder))) % 10 ** 8}.gpkg", [box_wkt(*self.roof)],
            name="roof")
        parameters = {"INPUT": str(source), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
                      "LOAD_AS_LAYER": False}
        parameters.update(extra)
        return run("aeriallidar:buildings3d", parameters, feedback)

    def _assert_one_roof(self, result, feedback, folder, stem="t"):
        self.assertEqual(result["MODELLED"], 1, feedback.text()[-3000:])
        buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        self.assertTrue(buildings.isValid())
        feature = next(buildings.getFeatures())
        self.assertAlmostEqual(float(feature["height"]), 6.0, delta=0.3)
        self.assertEqual(Path(result["CITYJSON"]).parent, Path(folder))
        self.assertEqual(Path(result["GEOPACKAGE"]).parent, Path(folder))
        record = json.loads((Path(folder) / f"{stem}_buildings_run.json").read_text(
            encoding="utf-8"))
        self.assertEqual(Path(record["cityjson"]).parent, Path(folder))
        del feature, buildings

    def test_43_crs_parameter_without_authority_code_is_refused_at_once(self):
        """roofer 1.0.0 takes --srs only as an authority code: a CRS without
        one is refused at the parameter check, before any setup, while a
        point cloud without CRS and an EPSG code still gives a model."""
        from qgis.core import QgsCoordinateReferenceSystem as Crs
        algorithm = module("processing.buildings3d_algorithm")
        custom = Crs.fromProj("+proj=tmerc +lat_0=0 +lon_0=3.00001 +k=0.9996 +x_0=500000 "
                              "+y_0=0 +ellps=GRS80 +units=m +no_defs")
        self.assertTrue(custom.isValid())
        self.assertEqual(custom.authid(), "")
        no_crs = self.out / "no_crs.las"
        if not no_crs.exists():
            strip_crs(SOURCE, no_crs)
        folder = self.out / "buildings3d_custom_crs"
        feedback = Feedback()
        with self.assertRaises(QgsProcessingException) as caught:
            self._buildings3d(no_crs, folder, feedback, CRS=custom)
        self.assertIn("authority code", str(caught.exception))
        # Refused before roofer was even looked for, and nothing was written.
        self.assertFalse(any("Reconstruction program" in line for line in feedback.infos),
                         feedback.text())
        self.assertFalse(folder.exists() and any(folder.iterdir()))
        context = QgsProcessingContext()
        instance = algorithm.Buildings3DAlgorithm()
        instance.initAlgorithm()
        footprints = polygon_layer(self.out / "fp_crs.gpkg", [box_wkt(*self.roof)], name="roof")
        ok, message = instance.checkParameterValues(
            {"INPUT": str(no_crs), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
             "CRS": custom}, context)
        self.assertFalse(ok)
        self.assertIn("authority code", message)
        self.assertEqual(algorithm.roofer_srs(Crs("EPSG:32631")), "EPSG:32631")
        self.assertEqual(algorithm.roofer_srs(custom), "")
        self.assertEqual(algorithm.roofer_srs(Crs()), "")
        self.assertEqual(algorithm.declared_crs_problem(Crs()), "")
        self.assertEqual(algorithm.declared_crs_problem(Crs("EPSG:32631")), "")
        # The same file with the CRS given by its code is modelled.
        folder = self.out / "buildings3d_epsg_param"
        result, feedback = self._buildings3d(no_crs, folder, footprints=footprints,
                                             CRS="EPSG:32631")
        self._assert_one_roof(result, feedback, folder, "no_crs")
        self.assertTrue(any("from the CRS parameter" in line for line in feedback.infos))

    def test_44_paths_with_accents_and_cjk_are_modelled(self):
        """On Windows roofer cannot open a path outside ASCII; it then works in
        a short work folder and the finished files are moved in."""
        before = work_folders()
        odd = self.out / "Donn\u00e9es \u00e9t\u00e9 \u5efa\u7269"
        odd.mkdir(exist_ok=True)
        source = odd / "B\u00e2timent \u4e00.las"
        shutil.copyfile(SOURCE, source)
        footprints = polygon_layer(odd / "emprises \u00e9.gpkg", [box_wkt(*self.roof)],
                                   name="roof")
        cases = [
            (source, odd / "R\u00e9sultats \u4e00", {}),
            (SOURCE, self.out / "\u7d50\u679c \u00fc", {"KEEP_RAW": True}),
            (source, self.out / "ascii_result_of_odd_input", {}),
        ]
        for case_source, folder, extra in cases:
            result, feedback = self._buildings3d(case_source, folder, footprints=footprints,
                                                 **extra)
            stem = Path(case_source).stem
            self._assert_one_roof(result, feedback, folder, stem)
            names = sorted(entry.name for entry in folder.iterdir())
            expected = sorted([stem + name[1:] for name in DELIVERY]
                              + ([f"{stem}_roofer_raw"] if extra else []))
            self.assertEqual(names, expected, ascii(names))
            if extra:
                kept = folder / f"{stem}_roofer_raw"
                self.assertTrue(list((kept / "out").glob("*.city.jsonl")))
                self.assertTrue((kept / "footprints.gpkg").is_file())
            if sys.platform == "win32":
                self.assertTrue(any("works in" in line for line in feedback.infos),
                                feedback.text())
            self.assertEqual(work_folders(), before, "a work folder of roofer was left")
        self.assertEqual(source.read_bytes(), self.before)

    def test_45_long_output_folder_is_modelled(self):
        """Paths past 259 characters fail inside roofer on Windows, sometimes
        without any message: a long output folder must still work."""
        before = work_folders()
        folder = self.out / "long"
        while len(str(folder)) < 225:
            folder = folder / ("d" * min(60, 225 - len(str(folder)) - 1 or 1))
        self.assertGreaterEqual(len(str(folder)), 220)
        result, feedback = self._buildings3d(SOURCE, folder)
        self._assert_one_roof(result, feedback, folder)
        self.assertEqual(sorted(entry.name for entry in folder.iterdir()), DELIVERY)
        if sys.platform == "win32":
            self.assertTrue(any("characters long" in line for line in feedback.infos),
                            feedback.text())
        self.assertEqual(work_folders(), before)

    def _assert_cancelled_cleanly(self, feedback, folder, before):
        self.assertTrue(feedback.isCanceled())
        names = sorted(entry.name for entry in Path(folder).iterdir()) \
            if Path(folder).exists() else []
        self.assertEqual(names, [], f"left in the output folder: {ascii(names)}")
        self.assertEqual(work_folders(), before, "a work folder of roofer was left")

    def test_46_cancel_during_roofer_leaves_nothing(self):
        before = work_folders()
        for label, folder in (("plain", self.out / "cancel_roofer"),
                              ("work folder", self.out / "cancel_roofer_\u00e9")):
            feedback = CancelOn("roofer: ")
            with self.assertRaises(QgsProcessingException) as caught:
                self._buildings3d(SOURCE, folder, feedback)
            self.assertIn("Cancelled", str(caught.exception), label)
            self._assert_cancelled_cleanly(feedback, folder, before)

    def test_47_cancel_during_the_result_writing_leaves_nothing(self):
        """A Cancel ends the step that writes the result at once (its own
        cleanup does not run): no hidden temporary file, no raw folder."""
        before = work_folders()
        for label, folder, marker in (
                ("finish step", self.out / "cancel_finish", "Merging"),
                ("finish step, work folder", self.out / "cancel_finish_\u00e9", "Merging"),
                ("moving the files", self.out / "cancel_deliver", 92),
                ("moving the files, work folder", self.out / "cancel_deliver_\u00e9", 92)):
            feedback = CancelOn(marker)
            with self.assertRaises(QgsProcessingException) as caught:
                self._buildings3d(SOURCE, folder, feedback)
            self.assertIn("Cancelled", str(caught.exception), label)
            self._assert_cancelled_cleanly(feedback, folder, before)

    def test_48_roofer_without_output_says_what_roofer_said(self):
        """roofer may end with code 0 and write nothing: the error gives its own
        last messages, not advice about footprints and CRS."""
        fake = self.out / "fake_roofer" / "bin"
        fake.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            program = fake / "roofer.bat"
            program.write_text(
                "@echo off\r\n"
                "if \"%~1\"==\"--version\" (\r\n"
                "  echo roofer 1.0.0 stand-in\r\n  exit /b 0\r\n)\r\n"
                "echo stand-in: no building written in this run\r\nexit /b 0\r\n",
                encoding="ascii")
        else:
            program = fake / "roofer"
            program.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"--version\" ]; then echo 'roofer 1.0.0 stand-in'; exit 0; fi\n"
                "echo 'stand-in: no building written in this run'\nexit 0\n",
                encoding="ascii")
            program.chmod(0o755)
        folder = self.out / "buildings3d_empty"
        with self.assertRaises(QgsProcessingException) as caught:
            self._buildings3d(SOURCE, folder, ROOFER=str(program))
        message = str(caught.exception)
        self.assertIn("no building written in this run", message)
        self.assertNotIn("coordinate reference system", message)
        self.assertEqual(list(folder.iterdir()), [])

    def test_48b_roofer_under_a_profile_with_accents(self):
        """roofer lives in the user's home: under an account name with an accent
        its PROJ data path is not ASCII, PROJ cannot open proj.db and every
        --srs is refused. The data files are then given to it by an ASCII path."""
        program_module = module("utils.roofer_program")
        if not program_module.is_installed():
            self.skipTest("roofer is not installed")
        home = self.out / "Frédéric 一" / "roofer"
        if not home.exists():
            shutil.copytree(program_module.install_dir(), home)
        program = program_module.executable(home)
        no_crs = self.out / "no_crs.las"
        if not no_crs.exists():
            strip_crs(SOURCE, no_crs)
        folder = self.out / "buildings3d_accented_home"
        result, feedback = self._buildings3d(no_crs, folder, ROOFER=str(program),
                                             CRS="EPSG:32631")
        self._assert_one_roof(result, feedback, folder, "no_crs")
        if sys.platform == "win32":
            self.assertTrue(any("data files" in line for line in feedback.infos),
                            feedback.text())

    def test_49_work_folder_helpers(self):
        """The pieces of the work folder, on their own: which paths need it,
        where it goes, the hard link, the copy that a Cancel stops."""
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        reasons = algorithm.work_folder_reasons
        short = Path("C:/data/tile.las")
        self.assertEqual(reasons(short, Path("C:/out"), "tile", platform="win32"), [])
        self.assertEqual(reasons(Path("/d\u00e9/t.las"), Path("/r\u00e9"), "t",
                                 platform="linux"), [])
        self.assertIn("point cloud", reasons(Path("C:/Donn\u00e9es/t.las"), Path("C:/out"), "t",
                                             platform="win32")[0])
        self.assertIn("output folder", reasons(short, Path("C:/\u7d50\u679c"), "tile",
                                               platform="win32")[0])
        self.assertIn("output folder", reasons(short, Path("C:/out"), "B\u00e2timent",
                                               platform="win32")[0])
        self.assertIn("characters long", reasons(short, Path("C:/" + "d" * 210), "tile",
                                                 platform="win32")[0])
        self.assertEqual(reasons(short, Path("C:/" + "d" * 180), "tile", platform="win32"), [])
        self.assertIn("data files", reasons(short, Path("C:/out"), "tile",
                                            share=Path("C:/Users/Fr\u00e9d\u00e9ric/share"),
                                            platform="win32")[0])
        # Per user account, best first: %LOCALAPPDATA% when its path is ASCII
        # and short, then a folder of the account in ProgramData; never the
        # Public folder, which every interactive user may change.
        local = "C:\\Users\\ann\\AppData\\Local"
        roots = algorithm.work_roots({"LOCALAPPDATA": local, "ProgramData": "C:\\ProgramData",
                                      "ALLUSERSPROFILE": "C:\\ProgramData",
                                      "PUBLIC": "C:\\Users\\Public"}, key="1a2b3c4d")
        self.assertEqual(roots[0], Path(local) / "LiDAR AI Classifier work")
        # Never inside the licence folder (its presence means "licence moved").
        self.assertNotIn("LiDAR AI Classifier", [part for part in roots[0].parts[:-1]])
        self.assertEqual(roots[1], Path("C:/ProgramData/LiDAR AI Classifier work 1a2b3c4d"))
        self.assertEqual(len([root for root in roots if "ProgramData" in str(root)]), 1)
        self.assertFalse([root for root in roots if "Public" in str(root)])
        self.assertTrue(all(str(root).isascii() for root in roots))
        accented = "C:\\Users\\Fr\u00e9d\u00e9ric\\AppData\\Local"
        roots = algorithm.work_roots({"LOCALAPPDATA": accented,
                                      "ProgramData": "C:\\ProgramData"}, key="1a2b3c4d")
        self.assertEqual(roots[0], Path("C:/ProgramData/LiDAR AI Classifier work 1a2b3c4d"))
        self.assertNotEqual(algorithm.work_roots({}, key="1a2b3c4d")[-1],
                            algorithm.work_roots({}, key="9f8e7d6c")[-1])
        # The work folder: a hard link on the same disk, a copy otherwise; the
        # data files of roofer likewise.
        scratch = self.out / "work_unit"
        odd = scratch / "Donn\u00e9es"
        odd.mkdir(parents=True, exist_ok=True)
        source = odd / "B\u00e2timent.las"
        shutil.copyfile(SOURCE, source)
        share = scratch / "Fr\u00e9d\u00e9ric" / "share"
        (share / "proj").mkdir(parents=True, exist_ok=True)
        (share / "proj" / "proj.db").write_bytes(b"db")
        instance = algorithm.Buildings3DAlgorithm()
        root = scratch / "root"
        with patch.object(algorithm, "work_roots", return_value=[root]):
            feedback = Feedback()
            folder, cloud, data = instance._work_folder(source, share, feedback)
            self.assertTrue(str(cloud).isascii() and str(data).isascii())
            self.assertEqual(os.stat(cloud).st_nlink, 2)
            self.assertEqual((data / "proj" / "proj.db").read_bytes(), b"db")
            self.assertTrue(any("hard link" in line for line in feedback.infos))
            self.assertTrue(algorithm.remove_tree(folder))
            self.assertEqual(os.stat(source).st_nlink, 1)
            with patch.object(algorithm.os, "link", side_effect=OSError("other disk")):
                feedback = Feedback()
                folder, cloud, _data = instance._work_folder(source, None, feedback)
                self.assertEqual(cloud.read_bytes(), source.read_bytes())
                self.assertEqual(os.stat(cloud).st_nlink, 1)
                self.assertTrue(any("copied" in line for line in feedback.infos))
                self.assertTrue(algorithm.remove_tree(folder))
                # Not enough room for the copy: said with the numbers, nothing left.
                with patch.object(algorithm.shutil, "disk_usage",
                                  return_value=shutil._ntuple_diskusage(1, 1, 1000)):
                    with self.assertRaisesRegex(QgsProcessingException, "GB free"):
                        instance._work_folder(source, None, Feedback())
                # Nothing left: the empty work root is removed with the folder.
                self.assertFalse(root.exists() and list(root.iterdir()))
        # Delivery: across disks the files are copied under hidden names, and a
        # Cancel during the copy leaves neither a temporary file nor a change.
        staging = scratch / "staging"
        target = scratch / "target"
        staging.mkdir()
        target.mkdir()
        for name in ("a.json", "b.gpkg"):
            (staging / name).write_bytes(b"new " + name.encode())
        (target / "a.json").write_bytes(b"old")
        real_replace = os.replace

        def across_disks(first, second):
            if Path(first).parent == staging:
                raise OSError(17, "not the same device")
            return real_replace(first, second)

        calls = {"n": 0}

        def cancel_on_second_file():
            calls["n"] += 1
            return calls["n"] > 2

        files = [(staging / "a.json", "a.json"), (staging / "b.gpkg", "b.gpkg")]
        with patch.object(algorithm.os, "replace", side_effect=across_disks):
            with self.assertRaisesRegex(QgsProcessingException, "Cancelled"):
                algorithm.deliver(files, target, cancel_on_second_file)
            self.assertEqual(sorted(p.name for p in target.iterdir()), ["a.json"])
            self.assertEqual((target / "a.json").read_bytes(), b"old")
            algorithm.deliver(files, target, lambda: False)
        self.assertEqual(sorted(p.name for p in target.iterdir()), ["a.json", "b.gpkg"])
        self.assertEqual((target / "a.json").read_bytes(), b"new a.json")
        with self.assertRaisesRegex(QgsProcessingException, "was not written"):
            algorithm.deliver([(staging / "missing.json", "missing.json")], target,
                              lambda: False)
        # A file that cannot be moved in is said in words, not as a traceback.
        (staging / "a.json").write_bytes(b"newer")
        with patch.object(algorithm, "copy_file",
                          side_effect=FileNotFoundError(2, "No such file or directory",
                                                        str(target / ".b3dx.0"))):
            with patch.object(algorithm.os, "replace", side_effect=across_disks):
                with self.assertRaisesRegex(QgsProcessingException,
                                            "could not be moved into the output folder"):
                    algorithm.deliver([(staging / "a.json", "a.json")], target, lambda: False)
        self.assertEqual((target / "a.json").read_bytes(), b"new a.json")
        shutil.rmtree(scratch, ignore_errors=True)

    # ---- 3D buildings: paths QGIS opens on Windows (review 2, #8) --------
    def test_50_paths_qgis_opens_stay_within_the_windows_limit(self):
        """QGIS on Windows is not long path aware: every path of a run in the
        output folder fits in 259 characters, or the run is refused before
        anything is written, with what to change."""
        algorithm = module("processing.buildings3d_algorithm")
        stem = "LHD_FXX_0897_6267_PTS_C_LAMB93_IGN69"
        self.assertEqual(len(stem), 36)

        def folder(length):
            text = "C:\\" + "d" * (length - 3)
            self.assertEqual(len(text), length)
            return text

        # The case of the review: a 160-character folder and a 36-character
        # name fit; so does a long folder with a short name.
        for length, name, keep in ((160, stem, False), (160, stem, True), (225, "t", False)):
            self.assertEqual(algorithm.output_path_problem(folder(length), name, keep,
                                                           platform="win32"), "")
            longest = max(len(path) for path in algorithm.output_paths(folder(length), name,
                                                                       keep))
            self.assertLessEqual(longest, 259, (length, name, keep))
        # Staged files have short fixed names: the longest the finish step
        # writes is the journal of the GeoPackage being written.
        self.assertEqual(Path(algorithm.STAGED_NAMES["geopackage"]).stem + ".part.gpkg-journal",
                         algorithm.LONGEST_STAGED_NAME)
        # Too long: refused, with the room left for the folder.
        problem = algorithm.output_path_problem(folder(230), stem, False, platform="win32")
        self.assertIn("259 characters", problem)
        self.assertIn("at most 199 characters", problem)
        self.assertIn("Nothing was written", problem)
        self.assertEqual(algorithm.output_path_problem(folder(199), stem, False,
                                                       platform="win32"), "")
        self.assertIn("do not keep the raw output",
                      algorithm.output_path_problem(folder(199), stem, True, platform="win32"))
        self.assertIn("259 characters",
                      algorithm.output_path_problem(folder(200), stem, False, platform="win32"))
        self.assertEqual(algorithm.output_path_problem(folder(400), stem, True,
                                                       platform="linux"), "")
        self.assertIn("262 characters long",
                      algorithm.source_path_problem(folder(256) + "\\t.las", platform="win32"))
        self.assertEqual(algorithm.source_path_problem(folder(250) + "\\t.las",
                                                       platform="win32"), "")
        # A run that would be refused writes nothing, not even its folder.
        if sys.platform == "win32":
            target = self.out / "too_long"
            while len(str(target)) < 236:
                target = target / ("d" * min(60, 236 - len(str(target)) - 1 or 1))
            with self.assertRaisesRegex(QgsProcessingException, "259 characters"):
                self._buildings3d(SOURCE, target, KEEP_RAW=True)
            self.assertFalse(target.exists())
        # A folder left with paths past the limit is still removed.
        deep = self.out / "deep_leftover"
        if sys.platform == "win32":
            long_file = algorithm.extended_path(deep) + "\\" + "\\".join(["e" * 60] * 5)
            os.makedirs(long_file)
            with open(long_file + "\\f.txt", "w") as stream:
                stream.write("x")
            self.assertTrue(algorithm.remove_tree(deep))
            self.assertFalse(os.path.lexists(algorithm.extended_path(deep)))

    # ---- 3D buildings: the work folder is private (review 2, #9) ---------
    def _security(self, path):
        algorithm = module("processing.buildings3d_algorithm")
        text = algorithm.security_text(path)
        rules = text.split("D:", 1)[1]
        import re
        return rules, set(re.findall(r";;;([^)]+)\)", rules))

    def test_51_work_folder_is_private_to_the_user_account(self):
        """The work folder holds a copy or link of the point cloud, the
        footprints and the result: no other account may list, read or add
        files in it, and a folder above it created by another account is
        refused."""
        if sys.platform != "win32":
            self.skipTest("Windows access rules")
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        me = algorithm.current_user_sid()
        scratch = self.out / "private_unit"
        odd = scratch / "Donn\u00e9es"
        odd.mkdir(parents=True, exist_ok=True)
        source = odd / "B\u00e2timent.las"
        shutil.copyfile(SOURCE, source)
        shared = scratch / "shared"
        shared.mkdir()
        # A parent folder whose rules let every user in, as ProgramData does.
        subprocess_run(["icacls", str(shared), "/grant", "*S-1-5-32-545:(OI)(CI)(M)"])
        root = shared / "LiDAR AI Classifier" / "work"
        instance = algorithm.Buildings3DAlgorithm()
        with patch.object(algorithm, "work_roots", return_value=[root]):
            folder, cloud, _data = instance._work_folder(source, None, Feedback())
            try:
                for path in (root, folder):
                    rules, sids = self._security(path)
                    self.assertTrue(rules.startswith("P"), f"{path}: {rules}")   # protected
                    self.assertEqual(sids, {me, "SY", "BA"}, f"{path}: {rules}")
                # What roofer writes there inherits the same rules.
                (folder / "out").mkdir()
                (folder / "out" / "x.txt").write_text("x")
                self.assertEqual(self._security(folder / "out" / "x.txt")[1], {me, "SY", "BA"})
                self.assertTrue((folder / algorithm.LOCK_NAME).is_file())
            finally:
                self.assertTrue(algorithm.remove_tree(folder))
        # A root that another account created first is refused, and the next
        # root is used.
        foreign = scratch / "foreign" / "LiDAR AI Classifier work 1a2b3c4d"
        foreign.mkdir(parents=True)
        second = scratch / "second" / "LiDAR AI Classifier work 1a2b3c4d"
        real_owner = algorithm.owner_sid

        def owner(path):
            return "S-1-5-21-1-2-3-4242" if "foreign" in str(path) else real_owner(path)

        feedback = Feedback()
        with patch.object(algorithm, "owner_sid", side_effect=owner), \
                patch.object(algorithm, "work_roots", return_value=[foreign, second]):
            self.assertIn("another user account", algorithm.prepare_work_root(foreign))
            folder, _cloud, _data = instance._work_folder(source, None, feedback)
            self.assertEqual(folder.parent, second)
            self.assertTrue(algorithm.remove_tree(folder))
            self.assertEqual(list(foreign.iterdir()), [])
            with patch.object(algorithm, "work_roots", return_value=[foreign]):
                with self.assertRaisesRegex(QgsProcessingException, "another user account"):
                    instance._work_folder(source, None, Feedback())
        # A root that is a junction to somewhere else is refused too.
        elsewhere = scratch / "elsewhere"
        elsewhere.mkdir()
        junction = scratch / "junction"
        subprocess_run(["cmd", "/c", "mklink", "/J", str(junction), str(elsewhere)])
        self.assertIn("not a plain folder", algorithm.prepare_work_root(junction))
        # Only the files roofer writes for a run are read back.
        results = scratch / "results"
        (results / "sub").mkdir(parents=True)
        for name in ("500008_5600016.city.jsonl", "-00012_-00034.city.jsonl",
                     "extra.city.jsonl", "sub/000001_000002.city.jsonl", "x.txt"):
            (results / name).write_text("{}")
        self.assertEqual([path.name for path in algorithm.roofer_outputs(results)],
                         ["-00012_-00034.city.jsonl", "500008_5600016.city.jsonl"])
        os.rmdir(junction)
        shutil.rmtree(scratch, ignore_errors=True)

    # ---- 3D buildings: work folders left by a stopped QGIS (review 2, #10) --
    def test_52_stale_work_folders_are_removed_and_said(self):
        """A work folder of a run that QGIS could not end (QGIS closed or
        killed) is removed at the start of the next run, which says so with
        the size; a folder that a running process uses is kept."""
        import subprocess
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        root = self.out / "stale_unit" / "LiDAR AI Classifier" / "work"
        self.assertEqual(algorithm.prepare_work_root(root), "")

        def folder(name, lock=None, age=0.0, size=0):
            path = root / name
            algorithm.make_private_folder(path)
            if size:
                (path / "cloud.laz").write_bytes(b"\0" * size)
            if lock is not None:
                (path / algorithm.LOCK_NAME).write_text(json.dumps(lock), encoding="utf-8")
            if age:
                moment = time.time() - age
                for item in [path] + list(path.iterdir()):
                    os.utime(item, (moment, moment))
            return path

        ended = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                               capture_output=True, text=True, check=True)
        dead_pid = int(ended.stdout.strip().splitlines()[-1])
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        try:
            running, started = algorithm.process_state(sleeper.pid)
            self.assertTrue(running)
            _me, my_start = algorithm.process_state(os.getpid())
            stale = [
                folder("aaaaaaa1", {"pid": dead_pid, "process_started": 1, "started": 0},
                       size=3_000_000),
                # The same process number, given to another program since.
                folder("aaaaaaa2", {"pid": sleeper.pid, "process_started": (started or 0) + 1,
                                    "started": 0}),
                folder("aaaaaaa3", age=2 * 86400),
            ]
            kept = [
                folder("bbbbbbb1", {"pid": sleeper.pid, "process_started": started,
                                    "started": 0}),
                folder("bbbbbbb2", {"pid": os.getpid(), "process_started": my_start,
                                    "started": 0}),
                folder("bbbbbbb3", age=600),
            ]
            other = root / "not-a-run"
            other.mkdir()
            with patch.object(algorithm, "work_roots", return_value=[root]), \
                    patch.object(algorithm, "legacy_work_roots", return_value=[]):
                self.assertEqual(sorted(algorithm.stale_work_folders()), sorted(stale))
                # Another account's folder in a shared root is not this run's to remove.
                real_owner = algorithm.owner_sid
                with patch.object(algorithm, "owner_sid",
                                  side_effect=lambda p: "S-1-5-21-9-9-9-9" if "aaaaaaa1" in
                                  str(p) else real_owner(p)):
                    self.assertNotIn(root / "aaaaaaa1", algorithm.stale_work_folders())
                feedback = Feedback()
                algorithm.Buildings3DAlgorithm._remove_stale_work_folders(feedback)
            text = feedback.text()
            self.assertIn("Removed 3 work folder(s)", text)
            self.assertIn("3 MB freed", text)
            self.assertIn("did not end", text)
            for path in stale:
                self.assertFalse(path.exists(), path)
            for path in kept + [other]:
                self.assertTrue(path.exists(), path)
        finally:
            sleeper.kill()
            sleeper.wait()
        # In a real run: a stale folder in the first work root is removed and said.
        first = algorithm.work_roots()[0]
        self.assertEqual(algorithm.prepare_work_root(first), "")
        leftover = first / "ccccccc1"
        algorithm.make_private_folder(leftover)
        (leftover / "cloud.laz").write_bytes(b"\0" * 2_000_000)
        (leftover / algorithm.LOCK_NAME).write_text(json.dumps({"pid": dead_pid}),
                                                    encoding="utf-8")
        result, feedback = self._buildings3d(SOURCE, self.out / "after_stale")
        self.assertEqual(result["MODELLED"], 1)
        self.assertFalse(leftover.exists())
        self.assertTrue(any("Removed 1 work folder(s)" in line and "2 MB freed" in line
                            for line in feedback.infos), feedback.text())
        for path in kept:
            algorithm.remove_tree(path)

    # ---- 3D buildings: a read-only point cloud (review 2, #11) -----------
    def test_53_read_only_point_cloud_link_is_removed(self):
        """The hard link to a read-only point cloud is removed at the end of
        the run, the point cloud stays read-only, and a folder that cannot be
        removed is said with its real reason."""
        if sys.platform != "win32":
            self.skipTest("read-only attribute of Windows")
        import stat as stat_module
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        scratch = self.out / "read_only_unit"
        odd = scratch / "Fr\u00e9d\u00e9ric"
        odd.mkdir(parents=True, exist_ok=True)
        source = odd / "tile.las"
        shutil.copyfile(SOURCE, source)
        os.chmod(source, stat_module.S_IREAD)
        instance = algorithm.Buildings3DAlgorithm()
        root = scratch / "root"

        def read_only(path):
            return bool(os.stat(path).st_file_attributes & stat_module.FILE_ATTRIBUTE_READONLY)

        try:
            for label, ignore in (("delete without touching the attribute", None),
                                  ("clear, delete and restore", False)):
                with patch.object(algorithm, "work_roots", return_value=[root]):
                    folder, cloud, _data = instance._work_folder(source, None, Feedback())
                self.assertEqual(os.stat(source).st_nlink, 2, label)
                self.assertTrue(read_only(cloud), label)
                started = time.monotonic()
                if ignore is None:
                    gone = algorithm.remove_tree(folder)
                else:
                    with patch.object(algorithm, "_delete_ignoring_read_only",
                                      return_value=ignore):
                        gone = algorithm.remove_tree(folder)
                self.assertTrue(gone, label)
                self.assertLess(time.monotonic() - started, 2.0, label)
                self.assertEqual(os.stat(source).st_nlink, 1, label)
                self.assertTrue(read_only(source), f"{label}: the point cloud lost read-only")
                self.assertEqual(source.read_bytes(), self.before)
            # The warning names what really stopped the removal.
            held = scratch / "held"
            held.mkdir()
            stream = open(held / "x.bin", "wb")
            try:
                self.assertEqual(algorithm.remove_tree_reason(held, attempts=1),
                                 "a program still holds a file in it")
            finally:
                stream.close()
            self.assertTrue(algorithm.remove_tree(held))
            locked = scratch / "locked"
            locked.mkdir()
            (locked / "cloud.las").write_bytes(b"x")
            os.chmod(locked / "cloud.las", stat_module.S_IREAD)
            refusal = PermissionError(13, "Access is denied", str(locked / "cloud.las"), 5)
            with patch.object(algorithm, "unlink_read_only", side_effect=refusal):
                reason = algorithm.remove_tree_reason(locked, attempts=1)
            self.assertEqual(reason, "Access is denied: cloud.las")
            self.assertTrue(algorithm.remove_tree(locked))
        finally:
            os.chmod(source, stat_module.S_IWRITE)
            shutil.rmtree(scratch, ignore_errors=True)

    # ---- 3D buildings inside the QGIS GUI executable (review 2, #8) -------
    def test_59_runs_inside_the_qgis_gui_executable(self):
        """qgis-bin.exe (qgis-ltr-bin.exe on QGIS 3) has no long path support,
        unlike python.exe that runs these checks: the cases of the review run
        inside it. A 160-character output folder with a 36-character tile
        name, the same keeping roofer's raw output, the same with a point
        cloud under a folder with an accent, a 225-character folder, and a
        236-character folder that is refused before anything is written."""
        if sys.platform != "win32":
            self.skipTest("Windows path limit")
        algorithm = module("processing.buildings3d_algorithm")
        executable = gui_executable()
        if executable is None:
            self.skipTest("no QGIS GUI executable next to this Python")
        stem = "LHD_FXX_0897_6267_PTS_C_LAMB93_IGN69"
        base = self.out / "gui"
        base.mkdir(exist_ok=True)
        tile = base / f"{stem}.las"
        shutil.copyfile(SOURCE, tile)
        accented = base / "Donn\u00e9es"
        accented.mkdir(exist_ok=True)
        accented_tile = accented / f"{stem}.las"
        shutil.copyfile(SOURCE, accented_tile)
        footprints = base / "roofs.gpkg"
        polygon_layer(footprints, [box_wkt(*self.roof)], name="roofs")

        def folder(label, length):
            path = base / label
            while len(str(path)) < length:
                path = path / ("d" * min(50, length - len(str(path)) - 1 or 1))
            self.assertEqual(len(str(path)), length)
            return path

        cases = [
            {"label": "160+36", "source": str(tile), "output": str(folder("a", 160)),
             "keep_raw": False, "expect": [f"{stem}{name[1:]}" for name in DELIVERY]},
            {"label": "160+36 keep raw", "source": str(tile), "output": str(folder("b", 160)),
             "keep_raw": True,
             "expect": [f"{stem}{name[1:]}" for name in DELIVERY] + [f"{stem}_roofer_raw"]},
            {"label": "160+36 accented source", "source": str(accented_tile),
             "output": str(folder("c", 160)), "keep_raw": False,
             "expect": [f"{stem}{name[1:]}" for name in DELIVERY]},
            {"label": "225+1", "source": str(SOURCE), "output": str(folder("e", 225)),
             "keep_raw": False, "expect": DELIVERY},
            {"label": "236+36 refused", "source": str(tile), "output": str(folder("f", 236)),
             "keep_raw": False, "expect": None},
        ]
        job = base / "job.json"
        report = base / "report.json"
        if report.exists():
            report.unlink()
        job.write_text(json.dumps({"plugin_root": str(ROOT), "footprints": str(footprints),
                                   "report": str(report), "cases": cases}), encoding="utf-8")
        environment = dict(os.environ, ALC_GUI_CHECK_JOB=str(job),
                           QGIS_CUSTOM_CONFIG_PATH=str(base / "profile"))
        environment.pop("QT_QPA_PLATFORM", None)     # the GUI executable crashes offscreen
        import subprocess
        script = Path(__file__).resolve().parent / "qgis_gui_buildings3d_check.py"
        try:
            subprocess.run([str(executable), "--profiles-path", str(base / "profile"),
                            "--nologo", "--noplugins", "--skipbadlayers", "--code", str(script)],
                           env=environment, timeout=1200, check=False)
        except subprocess.TimeoutExpired:
            self.fail("the QGIS GUI executable did not finish the cases in 20 minutes")
        self.assertTrue(report.is_file(), "the QGIS GUI executable wrote no report")
        outcome = json.loads(report.read_text(encoding="utf-8"))
        self.assertNotIn("fatal", outcome, outcome.get("fatal"))
        self.assertEqual(Path(outcome["executable"]).name.lower(), executable.name.lower(),
                         outcome["executable"])
        self.assertEqual(len(outcome["cases"]), len(cases))
        for case, done in zip(cases, outcome["cases"]):
            messages = "\n".join(done["messages"])
            if case["expect"] is None:
                self.assertFalse(done["ok"], case["label"])
                self.assertIn("259 characters", done["error"], case["label"])
                self.assertNotIn("Traceback", done["error"], case["label"])
                self.assertFalse(Path(case["output"]).exists(), case["label"])
                continue
            self.assertTrue(done["ok"], f"{case['label']}: {done.get('error')}\n{messages}")
            self.assertEqual(done["modelled"], 1, case["label"])
            self.assertEqual(sorted(done["listing"]), sorted(case["expect"]),
                             f"{case['label']}: {done['listing']}")
            self.assertEqual(done["deep"], [], f"{case['label']}: paths past 259 characters")
            self.assertEqual(done["work_after"], done["work_before"],
                             f"{case['label']}: a work folder was left")
            self.assertFalse([line for line in done["warnings"] if "could not be removed" in line],
                             case["label"])
        self.assertTrue(any("works in" in line for line in outcome["cases"][2]["messages"]))
        del algorithm

    def test_30_tool_panels_build_from_the_algorithms(self):
        from qgis.gui import QgsMapCanvas, QgsMessageBar
        from qgis.PyQt.QtWidgets import QMainWindow
        panel_module = module("gui.tool_panel")
        icons = module("gui.icons")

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

        iface = Interface()
        for algorithm_id, icon in (("aeriallidar:classfrompolygons", "polygon_class"),
                                   ("aeriallidar:buildingfootprints", "footprints"),
                                   ("aeriallidar:buildings3d", "buildings3d")):
            dock = panel_module.ToolDock(iface, algorithm_id, "Title", "Summary",
                                         icons.tool_icon(icon), iface.window)
            names = [d.name() for d in dock.algorithm.parameterDefinitions()]
            self.assertEqual(sorted(dock.parameter_names()), sorted(names))
            self.assertEqual(list(dock.inputs), ["INPUT"])
            dock.set_value("INPUT", str(SOURCE))
            self.assertEqual(dock.parameter_values()["INPUT"], str(SOURCE))
            self.assertEqual(Path(dock.parameter_values()["OUTPUT"]).parent, SOURCE.parent)
            dock.set_value("INPUT", "")
            dock.set_value("OUTPUT", "")
            values = dock.parameter_values()
            self.assertEqual(sorted(values), sorted(names))
            values["INPUT"] = str(SOURCE)
            values["OUTPUT"] = None
            notes = dock._propose_outputs(values)
            self.assertEqual(len(notes), 1)
            first = values["OUTPUT"]
            self.assertEqual(Path(first).parent, SOURCE.parent)
            self.assertNotEqual(Path(first), SOURCE)
            # Another input: the proposed name follows it (a name the panel
            # proposed is not kept as if the user had chosen it).
            other = self.out / "other_tile.las"
            shutil.copyfile(SOURCE, other)
            values["INPUT"] = str(other)
            dock._propose_outputs(values)
            self.assertIn("other_tile", Path(values["OUTPUT"]).name)
            self.assertEqual(Path(values["OUTPUT"]).parent, other.parent)
            # A name the user typed is kept.
            values["OUTPUT"] = str(self.out / "mine.laz")
            values["INPUT"] = str(SOURCE)
            self.assertEqual(dock._propose_outputs(values), [])
            self.assertEqual(values["OUTPUT"], str(self.out / "mine.laz"))
            dock.shutdown()
            dock.deleteLater()
        for name in ("airborne", "mobile_mapping", "railway", "power_lines", "footprints",
                     "polygon_class", "buildings3d", "lock"):
            self.assertFalse(icons.tool_icon(name).isNull(), name)
        self.assertFalse(icons.tool_icon("railway", locked=True).pixmap(24, 24).isNull())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ToolChecks)
    _ONLY = [prefix.strip() for prefix in os.environ.get("ALC_TOOLS_TESTS", "").split(",")
             if prefix.strip()]
    if _ONLY:
        suite = unittest.TestSuite(test for test in suite
                                   if test._testMethodName.startswith(tuple(_ONLY)))
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Not app.exitQgis(): tearing QGIS down after Processing ran crashes
    # some builds at exit, which would turn a passed run into a failure.
    os._exit(code)
