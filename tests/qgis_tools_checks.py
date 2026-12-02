"""Checks of the 1.3.5 tools in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_tools_checks.py [WORKDIR]

The checks write a small classified scene (t.las: a 24 x 8 m roof at 6 m
on 40 x 40 m of ground, ASPRS class codes, EPSG:32631) into WORKDIR, a new
temporary folder when none is given (ALC_TOOLS_WORK names one too). The
tools environment is the plugin's own: its first use creates it and adds
the packages of the two tools, which needs internet access once.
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
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Not app.exitQgis(): tearing QGIS down after Processing ran crashes
    # some builds at exit, which would turn a passed run into a failure.
    os._exit(code)
