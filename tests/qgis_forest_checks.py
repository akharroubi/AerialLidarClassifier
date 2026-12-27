"""Checks of the Forest inventory tool in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_forest_checks.py [WORKDIR]

What the run needs:

  - the AI environment of the classifiers (torch, spconv, laspy): the
    worker process of the tool runs in it;
  - ALC_FOREST_ASSETS: a folder with the forest engine package
    (python build_forest_engine.py writes it) and the two files of the tree
    model. The tool installs the engine from it, with the same checks as
    from the network. Without the variable every check that runs the engine
    is skipped (a skipped check is not a passed one).

The checks write a small synthetic forest (tests/forest_scene.py) into
WORKDIR, a new temporary folder when none is given. They install the forest
engine, and record the acceptance of its licence, in WORKDIR too
(``forest_home``): the engine and the record a user may have in the
plugin's own folder are never touched.

ALC_FOREST_TESTS (optional) runs only the checks whose names start with one
of its comma-separated prefixes. A selection that matches no check is an
error (exit code 2), never a passed run.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsCoordinateReferenceSystem, QgsFeature, QgsGeometry,
    QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback, QgsProject,
    QgsPointCloudLayer, QgsRasterLayer, QgsRectangle, QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

import qgis_layers  # noqa: E402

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

from qgis.gui import QgsMapCanvas, QgsMessageBar  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication  # noqa: E402
from qgis.PyQt.QtGui import QColor  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


provider_module = module("processing.provider")
PROVIDER = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
forest_config = module("core.forest_config")
forest_engine = module("utils.forest_engine")
forest_algorithm = module("processing.forest_algorithm")
venv_manager = module("utils.venv_manager")
run_lock = module("core.run_lock")
window_lock = module("utils.window_lock")
proc = module("utils.proc")
tool_process = module("utils.tool_process")
panel_module = module("gui.tool_panel")
icons = module("gui.icons")
plugin_module = module("plugin")

ALGORITHM = "aeriallidar:forestinventory"
ASSETS = os.environ.get(forest_config.LOCAL_ASSETS_VARIABLE, "").strip()
_WORK = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ALC_FOREST_WORK", "")
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_forest_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
# The engine of these checks lives in WORKDIR, not in the plugin's folder.
FOREST_HOME = WORK / "forest_home"
forest_engine.root_dir = lambda: FOREST_HOME
SCENE_TOOL = Path(__file__).resolve().parent / "forest_scene.py"
US_FOOT = 1200 / 3937
PLATFORM_TLS = 1


def venv_python() -> str:
    return venv_manager.get_venv_python_path()


def scene_tool(job) -> dict:
    """Run tests/forest_scene.py in the classifiers' environment."""
    job_path = WORK / f"scene_job_{time.monotonic_ns()}.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    # Without QGIS's own Python variables, which point another interpreter
    # at QGIS's packages.
    done = proc.run([venv_python(), "-B", str(SCENE_TOOL), str(job_path)], timeout=600,
                    env=tool_process.tool_environment())
    job_path.unlink()
    if done.returncode != 0:
        raise AssertionError(f"forest_scene.py failed: {done.stderr[-800:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def wkt1(epsg: int) -> str:
    return forest_algorithm.wkt1(QgsCoordinateReferenceSystem.fromEpsgId(epsg))


class Feedback(QgsProcessingFeedback):
    """Keeps what the run said; cancels when a stage text starts with ``stop_at``."""

    def __init__(self, stop_at=""):
        super().__init__()
        self.infos, self.warnings, self.stages = [], [], []
        self.stop_at = stop_at
        self.stopped_at = None

    def pushInfo(self, info):  # noqa: N802
        self.infos.append(str(info))
        super().pushInfo(info)

    def pushWarning(self, warning):  # noqa: N802
        self.warnings.append(str(warning))
        super().pushWarning(warning)

    def setProgressText(self, text):  # noqa: N802
        self.stages.append(str(text))
        if self.stop_at and self.stopped_at is None and \
                str(text).lower().startswith(self.stop_at.lower()):
            self.stopped_at = str(text)
            self.cancel()
        super().setProgressText(text)

    def said(self, text) -> bool:
        return any(text in line for line in self.infos + self.warnings)

    def warned(self, text) -> bool:
        return any(text in line for line in self.warnings)


def let_go_of_layers():
    """Delete the layers this script no longer uses. QGIS keeps the file of
    a layer open until the layer is deleted, which the event loop of a QGIS
    window does by itself; a script has to ask."""
    QCoreApplication.sendPostedEvents(None, forest_algorithm._DEFERRED_DELETE)


def plain_las(path, count, seed) -> None:
    """A LAS 1.2 file of ``count`` scattered points, large enough when
    asked for QGIS to need seconds for its display index."""
    import struct

    import numpy as np
    rng = np.random.default_rng(seed)
    points = np.zeros(count, dtype=[("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("i", "<u2"),
                                    ("r", "u1"), ("c", "u1"), ("a", "i1"), ("u", "u1"),
                                    ("p", "<u2")])
    for axis, size in (("x", 200_000), ("y", 200_000), ("z", 30_000)):
        points[axis] = rng.integers(0, size, count)
    points["r"], points["c"] = 0x11, 2
    header = bytearray(227)
    header[0:4] = b"LASF"
    header[24:26] = bytes([1, 2])
    struct.pack_into("<HHH", header, 90, 1, 2026, 227)
    struct.pack_into("<IIBHI", header, 96, 227, 0, 0, 20, count)
    struct.pack_into("<5I", header, 111, count, 0, 0, 0, 0)
    struct.pack_into("<6d", header, 131, 0.001, 0.001, 0.001, 500000.0, 5000000.0, 100.0)
    struct.pack_into("<6d", header, 179, 500200.0, 500000.0, 5000200.0, 5000000.0, 130.0, 100.0)
    with open(path, "wb") as out:
        out.write(header)
        out.write(points.tobytes())


def wait_for(condition, seconds) -> bool:
    """Turn the event loop until ``condition()`` is true (False after ``seconds``)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


_UTM10 = ('PROJCS["NAD83 / UTM zone 10N",GEOGCS["NAD83",DATUM["North_American_Datum_1983",'
          'SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],'
          'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4269"]],'
          'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],'
          'PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],'
          'PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],'
          'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","26910"]]')
_NAVD88 = ('VERT_CS["NAVD88 height",VERT_DATUM["North American Vertical Datum 1988",2005,'
           'AUTHORITY["EPSG","5103"]],UNIT["metre",1],AXIS["Gravity-related height",UP],'
           'AUTHORITY["EPSG","5703"]]')
# A horizontal and a vertical CRS, and no code for the two together.
COMPOUND_WKT = f'COMPD_CS["NAD83 / UTM zone 10N + NAVD88 height",{_UTM10},{_NAVD88}]'
# The same projection as another program writes it: no EPSG code anywhere.
CODELESS_WKT = ('PROJCS["NAD_1983_UTM_Zone_10N",GEOGCS["GCS_North_American_1983",'
                'DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],'
                'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
                'PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],'
                'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",-123.0],'
                'PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],'
                'UNIT["Meter",1.0]]')


def run_and_load(feedback=None, **parameters):
    """Run the tool and load its results into the project, as the Toolbox
    does. Returns (results, feedback, {layer name: layer})."""
    # Every result ticked (the terrain and surface rasters are not by
    # default): the checks below follow all nine files.
    values = {"PLATFORM": PLATFORM_TLS, "LOAD_RESULTS": True, "OPEN_REPORT": False,
              "WRITE_TERRAIN": True}
    values.update(parameters)
    feedback = feedback or Feedback()
    project = QgsProject.instance()
    qgis_layers.clear_project()
    let_go_of_layers()
    context = QgsProcessingContext()
    context.setProject(project)
    results = processing.runAndLoadResults(ALGORITHM, values, feedback=feedback, context=context)
    return results, feedback, {layer.name(): layer for layer in project.mapLayers().values()}


def run_tool(feedback=None, context=None, **parameters):
    values = {"PLATFORM": PLATFORM_TLS, "LOAD_RESULTS": False, "OPEN_REPORT": False,
              "WRITE_TERRAIN": True}
    values.update(parameters)
    feedback = feedback or Feedback()
    let_go_of_layers()
    return processing.run(ALGORITHM, values, feedback=feedback, context=context), feedback


def refusal(feedback=None, **parameters) -> str:
    """The text of the refusal of a run that must not complete."""
    try:
        run_tool(feedback, **parameters)
    except QgsProcessingException as exc:
        return str(exc)
    raise AssertionError("the run completed; a refusal was expected")


def listing(folder) -> list:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


def digest(folder) -> dict:
    return {name: hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest()
            for name in listing(folder) if (Path(folder) / name).is_file()}


def trees_of(geopackage) -> list:
    layer = QgsVectorLayer(f"{geopackage}|layername=trees", "trees", "ogr")
    assert layer.isValid(), geopackage
    names = [field.name() for field in layer.fields()]
    rows = []
    for feature in layer.getFeatures():
        row = dict(zip(names, feature.attributes()))
        point = feature.geometry().asPoint()
        row["_x"], row["_y"] = point.x(), point.y()
        rows.append(row)
    del layer
    let_go_of_layers()
    return rows


class RecordingBar(QgsMessageBar):
    """The QGIS message bar, keeping what a panel pushes."""

    def __init__(self):
        super().__init__()
        self.pushed = []

    def pushMessage(self, *args, **kwargs):  # noqa: N802
        self.pushed.append((args, kwargs))
        return super().pushMessage(*args, **kwargs)


class Interface:
    """What a tool panel asks of the QGIS window."""

    def __init__(self):
        self.window = QMainWindow()
        self.canvas = QgsMapCanvas()
        self.bar = RecordingBar()

    def mainWindow(self):  # noqa: N802
        return self.window

    def mapCanvas(self):  # noqa: N802
        return self.canvas

    def messageBar(self):  # noqa: N802
        return self.bar

    def browserModel(self):  # noqa: N802
        return None


def own_workers():
    """Command lines of the running workers of this copy of the plugin (other
    copies, tested at the same time on this computer, are not ours). None
    when Windows gave no list of processes."""
    worker = os.path.normcase(str(forest_algorithm.WORKER))
    listings = (
        ["wmic", "process", "where", "name='python.exe'", "get", "commandline"],
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "ForEach-Object { $_.CommandLine }"],
    )
    for command in listings:
        try:
            done = proc.run(command, timeout=120)
        except Exception:
            continue
        if done.returncode == 0:
            return [line.strip() for line in (done.stdout or "").splitlines()
                    if worker in os.path.normcase(line)]
    return None


def number(value):
    try:
        if value is None or (hasattr(value, "isNull") and value.isNull()):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def needs_engine(function):
    def wrapper(self):
        if not ASSETS:
            self.skipTest(f"{forest_config.LOCAL_ASSETS_VARIABLE} is not set: no forest engine "
                          "to install")
        return function(self)
    wrapper.__name__ = function.__name__
    wrapper.__doc__ = function.__doc__
    return wrapper


class ForestChecks(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.scene = WORK / "plot.las"
        cls.truth = scene_tool({"write": str(cls.scene), "epsg": 32631})
        forest_engine.withdraw_licence()
        shutil.rmtree(forest_engine.root_dir(), ignore_errors=True)

    # ---- the form -----------------------------------------------------
    def test_01_the_tool_is_registered_with_its_parameters(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        self.assertIsNotNone(algorithm)
        names = [definition.name() for definition in algorithm.parameterDefinitions()]
        for name in ("INPUT", "PLATFORM", "BOUNDARY", "INSIDE_ONLY", "AREA_HA", "OUTPUT",
                     "ACCEPT_LICENCE", "LOAD_RESULTS", "OPEN_REPORT", "DEVICE", "UNITS", "CRS",
                     "DBH_FEET_RULE"):
            self.assertIn(name, names)
        self.assertFalse(algorithm.parameterDefinition("INSIDE_ONLY").defaultValue())
        # One tick per result, all on but the terrain and surface rasters, in
        # the main parameters (not under Advanced).
        ticks = {"WRITE_POINT_CLOUD": True, "WRITE_TREES": True, "WRITE_CROWNS": True,
                 "WRITE_CHM": True, "WRITE_TERRAIN": False, "WRITE_REPORT": True}
        for name, default in ticks.items():
            definition = algorithm.parameterDefinition(name)
            self.assertIsNotNone(definition, name)
            self.assertEqual(bool(definition.defaultValue()), default, name)
            self.assertFalse(definition.flags() & forest_algorithm._FLAG_ADVANCED, name)
        options = algorithm.parameterDefinition("PLATFORM").options()
        self.assertEqual(len(options), 6)
        self.assertTrue(options[0].startswith("Choose"))
        for word in ("TLS", "MLS", "ULS", "ALS dense", "ALS standard"):
            self.assertTrue(any(option.startswith(word) for option in options), word)
        self.assertEqual([o for o in options if o.endswith("(coming)")], options[3:])
        shape = algorithm.parameterDefinition("PLATFORM").metadata()["alc_options"]
        self.assertEqual(shape["disabled"], [3, 4, 5])
        self.assertEqual(len(shape["details"]), 6)

    def test_02_what_users_read_names_no_architecture_and_has_no_dash(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        texts = [algorithm.shortHelpString(), algorithm.shortDescription(),
                 algorithm.displayName(), forest_engine.LICENCE_SUMMARY_HTML,
                 forest_algorithm.NOT_READY, forest_algorithm.PLATFORM_MISSING,
                 forest_algorithm.LICENCE_MISSING, forest_engine.NOT_PUBLISHED]
        texts += [definition.description() for definition in algorithm.parameterDefinitions()]
        texts += [output.description() for output in algorithm.outputDefinitions()]
        for path in ("processing/forest_algorithm.py", "tools/forest_worker.py",
                     "utils/forest_engine.py", "core/forest_config.py"):
            texts.append((ROOT / path).read_text(encoding="utf-8"))
        for text in texts:
            lowered = text.lower()
            for word in ("scatr", "forestformer", "oneformer", "superpoint transformer",
                         "fiv2", "for-instance", "laut", "—", "–"):
                self.assertNotIn(word, lowered.replace("spgen_fiv2_las.pt", "")
                                 .replace("model_fiv2_las.pt", ""))

    def test_03_the_platform_must_be_chosen_and_airborne_is_refused(self):
        algorithm = QgsApplication.processingRegistry().createAlgorithmById(ALGORITHM)
        context = QgsProcessingContext()
        base = {"INPUT": str(self.scene), "OUTPUT": str(WORK / "never"), "ACCEPT_LICENCE": True}
        ok, message = algorithm.checkParameterValues(dict(base, PLATFORM=0), context)
        self.assertFalse(ok)
        self.assertIn("Choose the platform", message)
        for index, name in ((3, "ULS: drone scanner"), (4, "ALS dense"), (5, "ALS standard")):
            ok, message = algorithm.checkParameterValues(dict(base, PLATFORM=index), context)
            self.assertFalse(ok)
            self.assertIn(name, message)
            self.assertIn("not available yet", message)
        text = refusal(INPUT=str(self.scene), OUTPUT=str(WORK / "never"), PLATFORM=0,
                       ACCEPT_LICENCE=True)
        self.assertIn("Choose the platform", text)
        self.assertFalse((WORK / "never").exists())

    # ---- licence and installation ----------------------------------------
    def test_10_without_the_licence_nothing_is_downloaded_or_run(self):
        forest_engine.withdraw_licence()
        shutil.rmtree(forest_engine.root_dir(), ignore_errors=True)
        text = refusal(INPUT=str(self.scene), OUTPUT=str(WORK / "never"), ACCEPT_LICENCE=False)
        self.assertIn("I accept the licence of the forest engine", text)
        self.assertIn("Nothing was downloaded or run", text)
        self.assertFalse(forest_engine.licence_accepted())
        self.assertFalse(forest_engine.install_dir().exists())
        self.assertFalse((WORK / "never").exists())

    @needs_engine
    def test_11_a_file_that_is_not_the_published_one_is_not_installed(self):
        forest_engine.withdraw_licence()
        shutil.rmtree(forest_engine.root_dir(), ignore_errors=True)
        bad = WORK / "bad_assets"
        shutil.rmtree(bad, ignore_errors=True)
        shutil.copytree(ASSETS, bad)
        weights = bad / forest_config.WEIGHTS[0].file
        data = bytearray(weights.read_bytes())
        data[len(data) // 2] ^= 0xFF
        weights.write_bytes(bytes(data))
        os.environ[forest_config.LOCAL_ASSETS_VARIABLE] = str(bad)
        try:
            text = refusal(INPUT=str(self.scene), OUTPUT=str(WORK / "never"),
                           ACCEPT_LICENCE=True)
        finally:
            os.environ[forest_config.LOCAL_ASSETS_VARIABLE] = ASSETS
            shutil.rmtree(bad, ignore_errors=True)
        self.assertIn("is not the published one", text)
        self.assertIn("nothing was installed", text)
        self.assertFalse((forest_engine.weights_dir() / forest_config.WEIGHTS[0].file).exists())
        self.assertEqual([name for name in listing(forest_engine.root_dir())
                          if name.endswith(".part") or ".partial" in name], [])
        self.assertFalse((WORK / "never").exists())
        # Nothing was run, but the licence was accepted: the record stays.
        self.assertTrue(forest_engine.licence_accepted())

    @needs_engine
    def test_12_the_pinned_values_are_those_of_the_package(self):
        package = Path(ASSETS) / forest_config.ENGINE_ARCHIVE.file
        self.assertEqual(package.stat().st_size, forest_config.ENGINE_ARCHIVE.size)
        self.assertEqual(forest_engine.sha256_of(package), forest_config.ENGINE_ARCHIVE.sha256)
        for asset in forest_config.WEIGHTS:
            path = Path(ASSETS) / asset.file
            self.assertEqual(path.stat().st_size, asset.size)
            self.assertEqual(forest_engine.sha256_of(path), asset.sha256)

    # ---- a first run ------------------------------------------------------
    @needs_engine
    def test_19_files_this_tool_did_not_make_are_not_replaced(self):
        """Tree segmentation writes <name>_trees.laz and _trees.gpkg too, and Building
        footprints a <name>_run.json."""
        algorithm = module("processing.forest_algorithm")
        folder = WORK / "names_of_others"
        folder.mkdir(exist_ok=True)
        files = {key: folder / name for key, name in algorithm.product_names("plot").items()}
        check = algorithm.ForestInventoryAlgorithm._refuse_other_files
        check(folder, files)                                            # an empty folder
        files["laz"].write_text("a result of Tree segmentation", encoding="utf-8")
        with self.assertRaises(QgsProcessingException) as caught:
            check(folder, files)
        self.assertIn("plot_trees.laz", str(caught.exception))
        for record, refused in (({"n_buildings": 3, "files": {}}, ["plot_run.json", "plot_trees.laz"]),
                                ({"stand": {}, "files": {"csv": "plot_trees.csv"}}, []),        # before 1.8.1
                                ({"stand": {}, "files": {"csv": "plot_trees.csv"}, "files_kept": []}, ["plot_trees.laz"]),
                                ({"stand": {}, "files": {"csv": "x/plot_trees.csv"}, "files_kept": ["plot_trees.laz"]}, []),
                                ({"stand": {}, "files": {"laz": str(files["laz"])}, "files_kept": []}, [])):
            files["run"].write_text(json.dumps(record), encoding="utf-8")
            if not refused:
                check(folder, files)
                continue
            with self.assertRaises(QgsProcessingException) as caught:
                check(folder, files)
            for name in ("plot_run.json", "plot_trees.laz"):
                self.assertEqual(name in str(caught.exception), name in refused, (name, record))
        self.assertEqual(files["laz"].read_text(encoding="utf-8"), "a result of Tree segmentation")

    def test_20_first_run_installs_the_engine_and_writes_every_result(self):
        forest_engine.withdraw_licence()
        shutil.rmtree(forest_engine.root_dir(), ignore_errors=True)
        output = WORK / "first"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output),
                                     ACCEPT_LICENCE=True)
        self.assertTrue(forest_engine.licence_accepted())
        self.assertTrue(forest_engine.is_installed())
        self.assertTrue(feedback.said("checksum verified"))
        listed = forest_engine.sums_of_package(forest_engine.install_dir())
        for asset in forest_config.WEIGHTS:
            self.assertEqual(listed[asset.file], asset.sha256)
        expected = sorted(forest_algorithm.product_names("plot").values())
        self.assertEqual(listing(output), expected)
        self.assertEqual(results["POINTS"], self.truth["points"])
        self.assertEqual(results["TREES"], 4)
        read = scene_tool({"read": results["POINT_CLOUD"]})
        self.assertEqual(read["points"], self.truth["points"])
        for field in ("treeID", "tree_score", "hag", "truth_tree", "intensity"):
            self.assertIn(field, read["fields"])
        self.assertEqual(read["tree_ids"], 4)
        self.assertEqual(len({found for _tree, found, _share in read["purity"]}), 4)
        for _tree, found, share in read["purity"]:
            self.assertNotEqual(found, 0)
            self.assertGreaterEqual(share, 0.9)
        self.assertGreaterEqual(read["ground_not_tree"], 0.9)
        # Every other field of the input is unchanged.
        source = scene_tool({"read": str(self.scene)})
        self.assertEqual(read["intensity"], source["intensity"])
        self.assertEqual(read["truth_tree"], source["truth_tree"])
        for field, checksum in source["fields_sha256"].items():
            self.assertEqual(read["fields_sha256"][field], checksum, field)
        rows = trees_of(results["TREES_FILE"])
        stems = [row for row in rows if number(row.get("dbh_cm")) is not None]
        self.assertEqual(len(stems), 4, [row.get("dbh_cm") for row in rows])
        origin = self.truth["origin"]
        for tree in self.truth["truth"]:
            near = min(stems, key=lambda row: (row["_x"] - origin[0] - tree["x"]) ** 2
                       + (row["_y"] - origin[1] - tree["y"]) ** 2)
            self.assertLess(abs(near["_x"] - origin[0] - tree["x"]), 0.1)
            self.assertLess(abs(near["_y"] - origin[1] - tree["y"]), 0.1)
            self.assertLess(abs(number(near["dbh_cm"]) - 200 * tree["radius"]), 1.5)
            self.assertLess(abs(number(near["tree_height_m"]) - tree["height"]), 0.5)
        for layer in ("crowns", "stem_circles"):
            vector = QgsVectorLayer(f"{results['TREES_FILE']}|layername={layer}", layer, "ogr")
            self.assertTrue(vector.isValid(), layer)
            self.assertGreaterEqual(vector.featureCount(), 4)
            self.assertEqual(vector.crs().authid(), "EPSG:32631")
        for key in ("DTM", "DSM", "CHM"):
            raster = QgsRasterLayer(results[key], key)
            self.assertTrue(raster.isValid(), key)
            self.assertEqual(raster.crs().authid(), "EPSG:32631")
        record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
        self.assertEqual(record["ground"], "class 2 of the file")
        self.assertEqual(record["platform"], "TLS")
        self.assertEqual(record["crs"]["epsg"], 32631)
        self.assertIn("forest engine", record["software"])
        self.assertTrue(Path(results["REPORT"]).read_text(encoding="utf-8").startswith("<!doctype"))
        self.assertTrue(feedback.warned("No plot boundary or area is given"))
        self.assertTrue(feedback.said("Ground: class 2 of the file"))
        self.assertFalse(feedback.warned("ground filter"))

    @needs_engine
    def test_21_a_second_run_asks_nothing_and_replaces_the_results(self):
        output = WORK / "first"
        self.assertTrue((output / "plot_trees.gpkg").is_file(), "test_20 must run first")
        products = sorted(forest_algorithm.product_names("plot").values())
        before = {name: (output / name).stat().st_mtime_ns for name in products}
        time.sleep(1.1)
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output),
                                     ACCEPT_LICENCE=False)
        self.assertFalse(feedback.said("First use"))
        # Next to the results, only what QGIS itself wrote when a raster was read.
        self.assertEqual([name for name in listing(output) if not name.endswith(".aux.xml")],
                         products)
        for name in before:
            self.assertGreater((output / name).stat().st_mtime_ns, before[name], name)
        self.assertEqual(results["TREES"], 4)

    @needs_engine
    def test_22_results_loaded_in_the_project_are_released_and_loaded_again(self):
        output = WORK / "first"
        self.assertTrue((output / "plot_trees.gpkg").is_file(), "test_20 must run first")
        project = QgsProject.instance()
        qgis_layers.clear_project()
        held = QgsVectorLayer(f"{output / 'plot_trees.gpkg'}|layername=trees", "old trees", "ogr")
        raster = QgsRasterLayer(str(output / "plot_chm.tif"), "old chm")
        self.assertTrue(held.isValid() and raster.isValid())
        project.addMapLayers([held, raster])
        del held, raster
        context = QgsProcessingContext()
        context.setProject(project)
        results, feedback = run_tool(context=context, INPUT=str(self.scene), OUTPUT=str(output),
                                     LOAD_RESULTS=True)
        self.assertTrue(feedback.said("were taken out of the project"))
        self.assertEqual(results["TREES"], 4)
        waiting = context.layersToLoadOnCompletion()
        sources = " ".join(str(key) for key in waiting.keys())
        for part in ("layername=trees", "layername=crowns", "layername=stem_circles",
                     "plot_dtm.tif", "plot_dsm.tif", "plot_chm.tif", "plot_trees"):
            self.assertIn(part, sources)
        # The tables are not loaded: the layer trees has their columns.
        self.assertNotIn(".csv", sources)
        # Every layer of the run goes into one group named after the file.
        if hasattr(QgsProcessingContext.LayerDetails("x", project, "x"), "groupName"):
            self.assertEqual({details.groupName for details in waiting.values()},
                             {"plot: forest inventory"})
        self.assertEqual([layer.name() for layer in project.mapLayers().values()
                          if layer.name().startswith("old")], [])
        qgis_layers.clear_project()

    @needs_engine
    def test_23_a_cancelled_rerun_gives_the_layers_back_as_they_were(self):
        """Style, id, name, place in the layer tree and visibility of the
        layers of the previous results, after a rerun that did not finish."""
        output = WORK / "first"
        self.assertTrue((output / "plot_trees.gpkg").is_file(), "test_20 must run first")
        project = QgsProject.instance()
        qgis_layers.clear_project()
        trees = QgsVectorLayer(f"{output / 'plot_trees.gpkg'}|layername=trees", "my trees", "ogr")
        raster = QgsRasterLayer(str(output / "plot_chm.tif"), "my chm")
        other = QgsVectorLayer("Point?crs=EPSG:32631", "not a result", "memory")
        self.assertTrue(trees.isValid() and raster.isValid() and other.isValid())
        trees.setCustomProperty("alc_test/note", "kept")
        trees.renderer().symbol().setColor(QColor(12, 34, 56))
        trees.setOpacity(0.5)
        project.addMapLayer(other)
        root = project.layerTreeRoot()
        group = root.addGroup("Plot results")
        project.addMapLayer(trees, False)
        project.addMapLayer(raster, False)
        group.addLayer(raster)
        group.addLayer(trees)
        root.findLayer(trees.id()).setItemVisibilityChecked(False)
        ids = (trees.id(), raster.id())
        del trees, raster, other, group
        context = QgsProcessingContext()
        context.setProject(project)
        before = digest(output)
        feedback = Feedback(stop_at="Trees")
        text = refusal(feedback, context=context, INPUT=str(self.scene), OUTPUT=str(output),
                       LOAD_RESULTS=True)
        self.assertIn("Cancelled", text)
        self.assertTrue(feedback.said("were taken out of the project"))
        self.assertEqual(digest(output), before)
        back = project.mapLayer(ids[0])
        self.assertIsNotNone(back, "the trees layer did not come back with its id")
        self.assertTrue(back.isValid())
        self.assertEqual(back.name(), "my trees")
        self.assertEqual(back.customProperty("alc_test/note"), "kept")
        self.assertEqual(back.renderer().symbol().color().name(), QColor(12, 34, 56).name())
        self.assertAlmostEqual(back.opacity(), 0.5)
        self.assertIsNotNone(project.mapLayer(ids[1]), "the raster did not come back")
        group = project.layerTreeRoot().findGroup("Plot results")
        self.assertEqual([node.layerId() for node in group.findLayers()], [ids[1], ids[0]])
        self.assertFalse(project.layerTreeRoot().findLayer(ids[0]).itemVisibilityChecked())
        self.assertTrue(project.layerTreeRoot().findLayer(ids[1]).itemVisibilityChecked())
        self.assertEqual(len(project.mapLayers()), 3)
        del back, group
        qgis_layers.clear_project()
        let_go_of_layers()

    @needs_engine
    def test_24_a_result_layer_being_edited_stops_the_rerun_before_anything(self):
        output = WORK / "first"
        self.assertTrue((output / "plot_trees.gpkg").is_file(), "test_20 must run first")
        project = QgsProject.instance()
        qgis_layers.clear_project()
        trees = QgsVectorLayer(f"{output / 'plot_trees.gpkg'}|layername=trees", "edited", "ogr")
        self.assertTrue(trees.isValid())
        project.addMapLayer(trees)
        self.assertTrue(trees.startEditing())
        context = QgsProcessingContext()
        context.setProject(project)
        try:
            text = refusal(context=context, INPUT=str(self.scene), OUTPUT=str(output))
            self.assertIn("is being edited", text)
            self.assertIn("Nothing was run", text)
            self.assertTrue(trees.isEditable())
            self.assertIsNotNone(project.mapLayer(trees.id()))
        finally:
            trees.rollBack()
            del trees
            qgis_layers.clear_project()
            let_go_of_layers()
        self.assertEqual(self._run_again_in(output), 4)

    def _run_again_in(self, output):
        results, _feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output))
        return results["TREES"]

    @needs_engine
    def test_25_an_environment_that_cannot_run_the_model_is_refused_at_once(self):
        """What the first look at the computer finds is said before the file
        is read: no worker run is started."""
        algorithm = forest_algorithm.ForestInventoryAlgorithm
        original = algorithm._worker
        cases = (
            ({"spconv": False}, {}, "no sparse convolution library"),
            ({"torch": None, "torch_error": "ImportError: no torch here"}, {},
             "could not load PyTorch (ImportError: no torch here)"),
            ({"cuda": False}, {"DEVICE": forest_algorithm.DEVICES.index("cuda")},
             "cannot use one on this computer"),
        )
        output = WORK / "no_model"
        for change, parameters, said in cases:
            modes = []

            def worker(self_, python, mode, job, work, feedback, on_message=None,
                       cancelled=None, change=change, modes=modes):
                modes.append(mode)
                code, state = original(self_, python, mode, job, work, feedback, on_message,
                                       cancelled)
                if mode == "probe" and isinstance(state["result"], dict):
                    state["result"].update(change)
                return code, state

            shutil.rmtree(output, ignore_errors=True)
            algorithm._worker = worker
            try:
                text = refusal(INPUT=str(self.scene), OUTPUT=str(output), **parameters)
            finally:
                algorithm._worker = original
            self.assertIn(said, text)
            self.assertIn("Nothing was run", text)
            self.assertEqual(modes, ["probe"], said)
            self.assertEqual(listing(output), [], said)

    # ---- units, ground, area ----------------------------------------------
    @needs_engine
    def test_26_only_the_ticked_results_are_written_and_returned(self):
        output = WORK / "ticked"
        shutil.rmtree(output, ignore_errors=True)
        none = {name: False for name, _key, _text in forest_algorithm.WRITE_PARAMETERS}
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output),
                                     ACCEPT_LICENCE=True, **dict(none, WRITE_CROWNS=True))
        self.assertEqual(listing(output), ["plot_run.json", "plot_trees.gpkg"])
        self.assertEqual(forest_algorithm._layer_names(output / "plot_trees.gpkg"), ["crowns"])
        crowns = QgsVectorLayer(f"{output / 'plot_trees.gpkg'}|layername=crowns", "c", "ogr")
        self.assertIn("crown_volume_m3", crowns.fields().names())
        self.assertGreater(crowns.featureCount(), 0)
        del crowns
        self.assertEqual(results["TREES"], 4)
        for key in ("POINT_CLOUD", "TREES_TABLE", "STAND_TABLE", "DTM", "DSM", "CHM", "REPORT"):
            self.assertNotIn(key, results, key)
        self.assertEqual(Path(results["TREES_FILE"]).name, "plot_trees.gpkg")
        record = json.loads((output / "plot_run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["products"], ["crowns"])
        self.assertEqual(sorted(record["files"]), ["gpkg", "run"])
        self.assertEqual(sorted(record["products_not_written"]),
                         ["chm", "cloud", "report", "terrain", "trees"])
        self.assertFalse([name for name in os.listdir(output) if name.startswith(".")])
        # A second run with another tick: the GeoPackage of the first stays,
        # and the run says it does not match.
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output),
                                     **dict(none, WRITE_CHM=True))
        self.assertEqual(listing(output), ["plot_chm.tif", "plot_run.json", "plot_trees.gpkg"])
        self.assertTrue(feedback.warned("come from an earlier run and were not replaced"),
                        feedback.warnings)
        self.assertTrue(feedback.warned("plot_trees.gpkg"))

    def test_27_a_run_with_nothing_ticked_is_refused_before_any_work(self):
        output = WORK / "nothing_ticked"
        shutil.rmtree(output, ignore_errors=True)
        none = {name: False for name, _key, _text in forest_algorithm.WRITE_PARAMETERS}
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        context = QgsProcessingContext()
        ok, message = algorithm.checkParameterValues(
            dict(none, INPUT=str(self.scene), OUTPUT=str(output), PLATFORM=PLATFORM_TLS,
                 ACCEPT_LICENCE=True), context)
        self.assertFalse(ok)
        self.assertIn("No result is ticked", message)
        self.assertIn("Nothing was run", message)
        text = refusal(INPUT=str(self.scene), OUTPUT=str(output), ACCEPT_LICENCE=True, **none)
        self.assertIn("No result is ticked", text)
        self.assertFalse(output.exists())

    @needs_engine
    def test_30_the_same_forest_in_us_survey_feet_gives_the_same_trees(self):
        metres = WORK / "first" / "plot_trees.gpkg"
        self.assertTrue(metres.is_file(), "test_20 must run first")
        scene = WORK / "plot_ft.las"
        scene_tool({"write": str(scene), "unit_m": US_FOOT, "wkt": wkt1(2277)})
        output = WORK / "feet"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output))
        self.assertTrue(feedback.warned("It is measured in metres and every result is written "
                                        "back in the units of the file"))
        stems_ft = [row for row in trees_of(results["TREES_FILE"])
                    if number(row.get("dbh_cm")) is not None]
        stems_m = [row for row in trees_of(metres) if number(row.get("dbh_cm")) is not None]
        self.assertEqual(len(stems_ft), len(stems_m))
        self.assertEqual(len(stems_ft), 4)
        used = set()
        for metre in stems_m:
            # Positions come back in the units of the file; sizes are the same trees.
            foot = min(stems_ft, key=lambda row: (row["_x"] * US_FOOT - metre["_x"]) ** 2
                       + (row["_y"] * US_FOOT - metre["_y"]) ** 2)
            used.add(id(foot))
            self.assertLess(abs(foot["_x"] * US_FOOT - metre["_x"]), 0.05)
            self.assertLess(abs(foot["_y"] * US_FOOT - metre["_y"]), 0.05)
            difference = abs(number(foot["dbh_cm"]) - number(metre["dbh_cm"]))
            print(f"TWIN metres {number(metre['dbh_cm'])} cm / feet {number(foot['dbh_cm'])} cm, "
                  f"height {number(metre['tree_height_m'])} / {number(foot['tree_height_m'])} m")
            self.assertLess(difference, 0.5)
            self.assertLess(
                abs(number(foot["tree_height_m"]) - number(metre["tree_height_m"])), 0.1)
            self.assertLess(abs(number(foot["dbh_in"]) - number(foot["dbh_cm"]) / 2.54), 0.06)
        self.assertEqual(len(used), 4)
        read = scene_tool({"read": results["POINT_CLOUD"]})
        self.assertEqual(read["tree_ids"], 4)
        # Height above ground in the file's unit: about 3.28 times the metres.
        top = max(tree["height"] for tree in self.truth["truth"])
        self.assertLess(abs(read["hag"][1] * US_FOOT - top), 0.5)
        record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
        self.assertLess(abs(record["crs"]["horizontal_unit_to_m"] - US_FOOT), 1e-9)
        raster = QgsRasterLayer(results["CHM"], "chm")
        self.assertTrue(raster.isValid())
        self.assertEqual(raster.crs().authid(), "EPSG:2277")
        del raster

    @needs_engine
    def test_31_units_set_by_hand_against_the_crs_are_said(self):
        output = WORK / "forced"
        shutil.rmtree(output, ignore_errors=True)
        _results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output), UNITS=2)
        self.assertTrue(feedback.warned("The units were set by hand (International feet), but "
                                        "the CRS of the point cloud says"))

    @needs_engine
    def test_32_without_a_ground_class_the_plugin_filter_is_used_and_said(self):
        scene = WORK / "plot_noground.las"
        scene_tool({"write": str(scene), "epsg": 32631, "ground_class": False})
        output = WORK / "noground"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output))
        self.assertTrue(feedback.warned("has no ground class (class 2): the ground is computed "
                                        "by the plugin's ground filter (SMRF)"))
        record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
        self.assertIn("SMRF of the plugin", record["ground"])
        self.assertEqual(record["run"]["ground"]["class2_points"], 0)
        self.assertGreater(record["run"]["ground"]["ground_points"],
                           0.9 * self.truth["ground_points"])
        self.assertEqual(results["TREES"], 4)

    @needs_engine
    def test_33_a_plot_boundary_gives_the_area_and_the_population(self):
        origin = self.truth["origin"]
        # 9 x 9 m around the first tree only.
        box = QgsRectangle(origin[0] - 4.5, origin[1] - 4.5, origin[0] + 4.5, origin[1] + 4.5)
        layer = QgsVectorLayer("Polygon?crs=EPSG:32631", "plot", "memory")
        feature = QgsFeature()
        feature.setGeometry(QgsGeometry.fromRect(box))
        layer.dataProvider().addFeatures([feature])
        project = QgsProject.instance()
        project.addMapLayer(layer)
        try:
            output = WORK / "boundary"
            shutil.rmtree(output, ignore_errors=True)
            results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output),
                                         BOUNDARY=layer.id())
            self.assertFalse(feedback.warned("No plot boundary or area is given"))
            record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
            self.assertEqual(record["area"]["source"], "plot boundary given")
            self.assertAlmostEqual(record["area"]["area_ha"], 0.0081, places=4)
            self.assertEqual(record["stand"]["stems"], 1)
            self.assertEqual(results["STEMS"], 1)
            output = WORK / "area"
            shutil.rmtree(output, ignore_errors=True)
            results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output), AREA_HA=0.05)
            record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
            self.assertEqual(record["area"]["source"], "area given")
            self.assertAlmostEqual(record["area"]["area_ha"], 0.05, places=4)
            self.assertEqual(record["stand"]["stems"], 4)
        finally:
            project.removeMapLayer(layer.id())

    @needs_engine
    def test_34_degrees_are_refused_before_any_work(self):
        scene = WORK / "plot_degrees.las"
        scene_tool({"write": str(scene), "geographic": True})
        output = WORK / "degrees"
        shutil.rmtree(output, ignore_errors=True)
        text = refusal(INPUT=str(scene), OUTPUT=str(output))
        self.assertIn("geographic coordinates (degrees)", text)
        self.assertIn("reproject the file", text)
        self.assertFalse(output.exists())

    @needs_engine
    def test_35_a_field_of_the_input_with_our_name_is_kept(self):
        scene = WORK / "plot_field.las"
        scene_tool({"write": str(scene), "epsg": 32631, "tree_field": True})
        output = WORK / "field"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output))
        self.assertTrue(feedback.warned("treeID is written as treeID_1"))
        read = scene_tool({"read": results["POINT_CLOUD"], "tree_field": "treeID_1"})
        self.assertEqual(read["first_treeID"], [7])
        self.assertEqual(read["tree_ids"], 4)

    @needs_engine
    def test_47_a_copc_file_and_paths_relative_to_the_start_folder(self):
        """The records of a COPC file (QGIS makes one beside each LAZ file it
        shows) describe the order of its own points: the result has none.
        The paths are those qgis_process and scripts give."""
        start = WORK / "start"
        shutil.rmtree(start, ignore_errors=True)
        start.mkdir()
        scene_tool({"write": str(start / "plot.copc.laz"), "epsg": 32631, "copc": True})
        self.assertIn("CopcInfoVlr", scene_tool({"read": str(start / "plot.copc.laz")})["vlrs"])
        before = os.getcwd()
        os.chdir(start)
        try:
            results, _feedback = run_tool(INPUT="plot.copc.laz", OUTPUT="result", ACCEPT_LICENCE=True)
        finally:
            os.chdir(before)
        read = scene_tool({"read": results["POINT_CLOUD"]})
        self.assertNotIn("CopcInfoVlr", read["vlrs"])
        self.assertIn([3072, 32631], read["geo_keys"])
        self.assertEqual(read["tree_ids"], 4)
        self.assertEqual(os.path.normcase(Path(results["POINT_CLOUD"]).parent), os.path.normcase(start / "result"))
        self.assertEqual(sorted(path.name for path in start.iterdir()), ["plot.copc.laz", "result"])

    @needs_engine
    def test_36_a_file_without_crs_takes_the_crs_given_and_says_so(self):
        scene = WORK / "plot_nocrs.las"
        scene_tool({"write": str(scene)})
        output = WORK / "nocrs"
        shutil.rmtree(output, ignore_errors=True)
        _results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output))
        self.assertTrue(feedback.warned("has no coordinate reference system: its coordinates "
                                        "are taken as metres"))
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output),
                                     CRS=QgsCoordinateReferenceSystem.fromEpsgId(32631))
        self.assertTrue(feedback.said("The file has no CRS: using EPSG:32631 (from the CRS "
                                      "parameter)"))
        self.assertFalse(feedback.warned("has no coordinate reference system"))
        vector = QgsVectorLayer(f"{results['TREES_FILE']}|layername=trees", "trees", "ogr")
        self.assertEqual(vector.crs().authid(), "EPSG:32631")
        del vector
        read = scene_tool({"read": results["POINT_CLOUD"]})
        self.assertIn("GeoKeyDirectoryVlr", read["vlrs"])
        self.assertIn([3072, 32631], read["geo_keys"])

    @needs_engine
    def test_38_a_crs_given_for_a_file_without_one_is_written_so_qgis_reads_it(self):
        """A LAS 1.2 file without CRS and a CRS given: the forest engine
        writes it as GeoTIFF keys (1.5.0 left an empty key that QGIS's
        reader refused; 1.5.1 writes the three keys only)."""
        scene = WORK / "plot_nocrs.las"
        if not scene.is_file():
            scene_tool({"write": str(scene)})
        output = WORK / "nocrs_loaded"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback, layers = run_and_load(
            INPUT=str(scene), OUTPUT=str(output), ACCEPT_LICENCE=True,
            CRS=QgsCoordinateReferenceSystem.fromEpsgId(32631))
        read = scene_tool({"read": results["POINT_CLOUD"]})
        self.assertNotIn([0, 0], read["geo_keys"])
        self.assertFalse(feedback.warned("as a record QGIS cannot read"))
        # The file alone, as another QGIS project would open it.
        on_disk = QgsPointCloudLayer(results["POINT_CLOUD"], "on disk", "pdal")
        self.assertTrue(on_disk.isValid())
        self.assertEqual(on_disk.crs().authid(), "EPSG:32631")
        qgis_layers.settle(on_disk)
        del on_disk
        let_go_of_layers()
        self.assertEqual(layers["plot_nocrs: trees (point cloud)"].crs().authid(), "EPSG:32631")
        self.assertEqual(layers["plot_nocrs: trees"].crs().authid(), "EPSG:32631")
        self.assertEqual(layers["plot_nocrs: canopy height (CHM)"].crs().authid(), "EPSG:32631")
        qgis_layers.clear_project()

    @needs_engine
    def test_39_results_the_engine_labels_with_another_crs_are_said_and_loaded_right(self):
        """Forest engine 1.5.0 labels rasters and GeoPackage with the last
        EPSG code of the file's WKT: the vertical part of a compound CRS,
        or nothing when the WKT has no code."""
        for name, wkt, said in (
                ("compound", COMPOUND_WKT, "which is not the CRS of the coordinates"),
                ("codeless", CODELESS_WKT, "writes the rasters and the GeoPackage of the "
                                           "result without a CRS")):
            scene = WORK / f"plot_{name}.las"
            scene_tool({"write": str(scene), "wkt": wkt})
            output = WORK / name
            shutil.rmtree(output, ignore_errors=True)
            results, feedback, layers = run_and_load(INPUT=str(scene), OUTPUT=str(output),
                                                     ACCEPT_LICENCE=True)
            on_disk = QgsRasterLayer(results["CHM"], "chm")
            written = on_disk.crs().authid()
            del on_disk
            print(f"CRS {name}: written in the rasters '{written}'; loaded layers "
                  + ", ".join(f"{title.split(': ')[1]} {layer.crs().authid()}"
                              for title, layer in sorted(layers.items())))
            if written != "EPSG:26910":
                self.assertTrue(feedback.warned(said), feedback.warnings)
                self.assertTrue(feedback.warned("The layers loaded here are given the CRS of "
                                                "the point cloud"))
            for title in (f"plot_{name}: trees", f"plot_{name}: crowns",
                          f"plot_{name}: stem circles", f"plot_{name}: terrain (DTM)",
                          f"plot_{name}: canopy height (CHM)"):
                self.assertEqual(layers[title].crs().authid(), "EPSG:26910", title)
            self.assertEqual(results["TREES"], 4)
            qgis_layers.clear_project()

    @needs_engine
    def test_37_the_processor_runs_the_engine_too_and_says_it_is_slower(self):
        output = WORK / "cpu"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output), DEVICE=2)
        self.assertTrue(feedback.warned("runs on the processor (CPU)"))
        self.assertEqual(results["TREES"], 4)

    # ---- cancel -------------------------------------------------------------
    def _cancel_at(self, stage, output, scene=None):
        feedback = Feedback(stop_at=stage)
        text = refusal(feedback, INPUT=str(scene or self.scene), OUTPUT=str(output))
        self.assertIsNotNone(feedback.stopped_at, f"the run never reached '{stage}': "
                             f"{feedback.stages}")
        self.assertIn("Cancelled", text)
        return feedback

    @needs_engine
    def test_40_cancel_at_every_stage_leaves_no_output(self):
        large = WORK / "plot_large.las"
        scene_tool({"write": str(large), "epsg": 32631, "copies": 6})
        for stage in ("Reading the point cloud", "Ground", "Trees", "Stems and DBH",
                      "Tree attributes", "Point cloud", "GeoPackage and tables", "Rasters"):
            output = WORK / "cancelled"
            shutil.rmtree(output, ignore_errors=True)
            started = time.monotonic()
            self._cancel_at(stage, output, large)
            seconds = time.monotonic() - started
            left = listing(output)
            print(f"CANCEL at '{stage}': output folder exists={output.exists()} "
                  f"content={left} ({seconds:.1f} s)")
            self.assertEqual(left, [], stage)
            self.assertFalse(output.exists(), stage)
        # The report is the last thing written before the results are put in
        # place, a few milliseconds later: a Cancel that arrives there either
        # stops the run (nothing written) or finds it complete (everything
        # written). Never a part of the results.
        output = WORK / "cancelled"
        shutil.rmtree(output, ignore_errors=True)
        feedback = Feedback(stop_at="Report")
        try:
            run_tool(feedback, INPUT=str(large), OUTPUT=str(output))
            complete = True
        except QgsProcessingException as exc:
            complete = False
            self.assertIn("Cancelled", str(exc))
        left = listing(output)
        print(f"CANCEL at 'Report': completed={complete} content={left}")
        self.assertIsNotNone(feedback.stopped_at)
        if complete:
            self.assertEqual(left, sorted(forest_algorithm.product_names("plot_large").values()))
            self.assertTrue(feedback.said("Cancel arrived after the results were complete"))
        else:
            self.assertFalse(output.exists())

    @needs_engine
    def test_41_cancel_leaves_the_previous_results_byte_for_byte(self):
        output = WORK / "first"
        self.assertTrue((output / "plot_trees.gpkg").is_file(), "test_20 must run first")
        before = digest(output)
        for stage in ("Trees", "Point cloud", "Rasters"):
            self._cancel_at(stage, output)
            after = digest(output)
            print(f"CANCEL over previous results at '{stage}': {len(after)} files, "
                  f"identical={after == before}")
            self.assertEqual(after, before, stage)

    @needs_engine
    def test_42_a_run_ended_from_outside_is_cleaned_up(self):
        """What the engine leaves when its process is ended while it writes:
        its staging folder, the previous results moved aside, a new file."""
        output = WORK / "killed"
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir()
        names = forest_algorithm.product_names("plot")
        (output / names["laz"]).write_bytes(b"old laz")
        (output / names["csv"]).write_bytes(b"old csv")
        (output / "notes.txt").write_bytes(b"mine")
        before = forest_algorithm.folder_listing(output)
        kept = digest(output)
        stage = output / ".staging_plot_1a2b3c4d"
        stage.mkdir()
        (stage / names["gpkg"]).write_bytes(b"half")
        aside = output / ".previous_5e6f7a8b"
        aside.mkdir()
        os.replace(output / names["laz"], aside / names["laz"])
        (output / names["laz"]).write_bytes(b"new laz")
        (output / names["report"]).write_bytes(b"new report")
        different = forest_algorithm.restore_folder(output, "plot", before)
        self.assertEqual(different, [])
        self.assertEqual(digest(output), kept)

    @needs_engine
    def test_45_results_in_place_are_said_when_the_message_after_them_is_lost(self):
        """The worker puts the new results in place, then its 'written'
        message fails. Before: the previous run wrote fewer results. The new
        results stay, complete, and the error says so; nothing is put back
        or deleted, and no folder of the run is left."""
        output = WORK / "lost_message"
        shutil.rmtree(output, ignore_errors=True)
        run_tool(INPUT=str(self.scene), OUTPUT=str(output), ACCEPT_LICENCE=True, WRITE_CROWNS=False,
                 WRITE_CHM=False, WRITE_TERRAIN=False, WRITE_REPORT=False)
        first = digest(output)
        names = forest_algorithm.product_names("plot")
        self.assertNotIn(names["chm"], first)
        algorithm_class = forest_algorithm.ForestInventoryAlgorithm
        real_worker = algorithm_class._worker

        def worker(algorithm, python, mode, job, work, feedback, on_message=None,
                   cancelled=None):
            if mode != "run":
                return real_worker(algorithm, python, mode, job, work, feedback,
                                   on_message, cancelled)

            def failing(message):
                if message.get("phase") == "written":
                    raise OSError(32, "the message channel failed")
                on_message(message)
            return real_worker(algorithm, python, mode, job, work, feedback, failing,
                               cancelled)

        algorithm_class._worker = worker
        try:
            text = refusal(INPUT=str(self.scene), OUTPUT=str(output), ACCEPT_LICENCE=True)
        finally:
            algorithm_class._worker = real_worker
        print(f"LOST MESSAGE: {text}")
        self.assertIn("already written when it stopped", text)
        self.assertNotIn("No result was written", text)
        after = digest(output)
        expected = {names[key] for key in ("laz", "gpkg", "csv", "chm", "stand", "report",
                                           "run")}
        self.assertTrue(expected <= set(after), sorted(after))
        # The run record names the results of its run: the new one is in place.
        record = json.loads((output / names["run"]).read_text(encoding="utf-8"))
        self.assertIn("chm", record["products"])
        self.assertFalse([entry for entry in listing(output)
                          if entry.startswith((".staging_", ".previous_"))])

    @needs_engine
    def test_46_a_projected_crs_named_by_its_code_alone_runs(self):
        """EPSG:4547 (CGCS2000 3-degree Gauss-Kruger, metres) in GeoTIFF keys
        alone: the engine's own reader, without a CRS database, takes the
        code for a geographic one by its range; QGIS knows it is projected."""
        scene = WORK / "plot_4547.las"
        scene_tool({"write": str(scene), "epsg": 4547})
        output = WORK / "code_only"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output),
                                     ACCEPT_LICENCE=True)
        self.assertEqual(results["TREES"], 4)
        self.assertTrue(feedback.said("Units of the point cloud: metre"), feedback.infos)

    def test_44_previous_results_that_cannot_be_put_back_are_kept(self):
        """The engine was ended while it replaced the results, and the place
        of a previous result cannot be taken back: its only copy stays."""
        output = WORK / "kept"
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir()
        names = forest_algorithm.product_names("plot")
        (output / names["csv"]).write_bytes(b"old csv")
        (output / names["laz"]).write_bytes(b"old laz")
        before = forest_algorithm.folder_listing(output)
        aside = output / ".previous_5e6f7a8b"
        aside.mkdir()
        for key in ("csv", "laz"):
            os.replace(output / names[key], aside / names[key])
        # The place of the table is held by something that cannot be replaced.
        (output / names["csv"]).mkdir()
        (output / names["csv"] / "held").write_bytes(b"x")
        different = forest_algorithm.restore_folder(output, "plot", before)
        self.assertEqual((output / names["laz"]).read_bytes(), b"old laz")      # put back
        self.assertEqual((aside / names["csv"]).read_bytes(), b"old csv")       # kept
        self.assertIn(".previous_5e6f7a8b", different)

        class Said:
            warnings = []

            def pushWarning(self, text):  # noqa: N802
                self.warnings.append(str(text))

        algorithm = forest_algorithm.ForestInventoryAlgorithm()
        said = Said()
        self.assertFalse(algorithm._leave_folder_as_it_was(output, "plot", before, True, said))
        self.assertIn("Do not delete .previous_5e6f7a8b", said.warnings[0])
        self.assertEqual((aside / names["csv"]).read_bytes(), b"old csv")

    @needs_engine
    def test_43_a_result_open_in_a_program_is_said_before_the_run(self):
        output = WORK / "first"
        target = output / "plot_stand.csv"
        self.assertTrue(target.is_file(), "test_20 must run first")
        if sys.platform != "win32":
            self.skipTest("an open file can be replaced on this system")
        before = digest(output)
        import ctypes
        handle = ctypes.windll.kernel32.CreateFileW(str(target), 0x80000000, 0, None, 3, 0, None)
        self.assertNotEqual(handle, -1)
        try:
            started = time.monotonic()
            text = refusal(INPUT=str(self.scene), OUTPUT=str(output))
            self.assertLess(time.monotonic() - started, 60)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
        self.assertIn("plot_stand.csv", text)
        self.assertIn("Nothing was run", text)
        self.assertEqual(digest(output), before)

    # ---- one job at a time ---------------------------------------------------
    @needs_engine
    def test_50_the_run_waits_for_a_classification_and_can_be_cancelled_meanwhile(self):
        import threading
        output = WORK / "waiting"
        shutil.rmtree(output, ignore_errors=True)
        entered, leave = threading.Event(), threading.Event()

        def hold():
            with run_lock.exclusive_run():
                entered.set()
                leave.wait(600)

        holder = threading.Thread(target=hold)
        holder.start()
        self.assertTrue(entered.wait(10))
        feedback = Feedback()
        stop = threading.Event()

        def cancel_once_it_waits():
            # Cancel when the tool has said that it waits, however long the computer
            # takes to get there (a fixed delay failed on a loaded computer).
            limit = time.monotonic() + 480
            while time.monotonic() < limit and not stop.is_set():
                if feedback.said("Another classification is running"):
                    break
                time.sleep(0.2)
            stop.wait(2.0)
            feedback.cancel()

        watcher = threading.Thread(target=cancel_once_it_waits, daemon=True)
        watcher.start()
        try:
            text = refusal(feedback, INPUT=str(self.scene), OUTPUT=str(output))
        finally:
            stop.set()
            leave.set()
            holder.join()
            watcher.join(10)
        self.assertTrue(feedback.said("Another classification is running"),
                        "the run never said that it waits for the classification")
        self.assertIn("Cancelled", text)
        self.assertFalse(output.exists())
        self.assertEqual([stage for stage in feedback.stages if stage.startswith("Trees")], [])

    @needs_engine
    def test_51_an_engine_changed_after_its_installation_is_installed_again(self):
        self.assertTrue(forest_engine.is_installed(), "test_20 must run first")
        target = forest_engine.install_dir() / "plugin_ready" / "forest_tools.py"
        original = target.read_bytes()
        target.write_bytes(original + b"\n# changed\n")
        self.assertFalse(forest_engine.engine_installed())
        output = WORK / "repaired"
        shutil.rmtree(output, ignore_errors=True)
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output))
        self.assertTrue(feedback.said("forest engine is installed (checksum verified)"))
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(results["TREES"], 4)

    # ---- only the points inside the plot boundary ----------------------
    def test_52_inside_only_without_a_boundary_is_refused(self):
        output = WORK / "inside_refused"
        shutil.rmtree(output, ignore_errors=True)
        text = refusal(INPUT=str(self.scene), OUTPUT=str(output), INSIDE_ONLY=True)
        self.assertIn("no plot boundary is given", text)
        self.assertIn("Nothing was run", text)
        self.assertEqual(listing(output), [])

    @needs_engine
    def test_53_only_the_points_inside_the_boundary_are_processed(self):
        """A file with the forest and a building 20 m away, and a boundary
        around the forest: with the option, nothing outside the boundary is
        a tree, every point is written back, and the trees of the plot are
        those of the forest alone."""
        scene = WORK / "with_building.las"
        made = scene_tool({"write": str(scene), "epsg": 32631, "building": True})
        origin = made["origin"]
        line = origin[0] + 20.0                      # between the forest and the building
        # Half a metre wider than the ground of the forest (-4.5 to 13.5 m), so that no
        # point lies on the boundary itself: outside it is then east of the line.
        box = QgsRectangle(origin[0] - 5.0, origin[1] - 5.0, origin[0] + 14.0, origin[1] + 14.0)
        layer = QgsVectorLayer("Polygon?crs=EPSG:32631", "plot", "memory")
        feature = QgsFeature()
        feature.setGeometry(QgsGeometry.fromRect(box))
        layer.dataProvider().addFeatures([feature])
        project = QgsProject.instance()
        project.addMapLayer(layer)
        try:
            output = WORK / "inside_only"
            shutil.rmtree(output, ignore_errors=True)
            results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output),
                                         BOUNDARY=layer.id(), INSIDE_ONLY=True)
            self.assertTrue(feedback.said("Only the points inside the plot boundary are processed"))
            self.assertTrue(feedback.warned("Trees are cut at the plot boundary"))
            self.assertEqual(results["POINTS"], made["points"])
            read = scene_tool({"read": results["POINT_CLOUD"], "east_of": line})
            self.assertEqual(read["points"], made["points"])          # every point written back
            self.assertEqual(read["tree_field_type"], "int32")
            self.assertGreater(read["far_points"], 100000)
            self.assertEqual(read["far_tree_points"], 0)              # nothing outside is a tree
            self.assertEqual(read["far_score_max"], 0.0)
            self.assertTrue(read["far_hag"][2])                       # heights of the whole file
            self.assertAlmostEqual(read["far_hag"][1], 6.0, delta=0.3)     # the roof
            self.assertEqual(read["near_tree_ids"], 4)
            rows = trees_of(results["TREES_FILE"])
            self.assertTrue(all(row["_x"] < line for row in rows), rows)
            stems = [row for row in rows if number(row.get("dbh_cm")) is not None]
            self.assertEqual(len(stems), 4)
            for row in stems:
                truth = min(self.truth["truth"], key=lambda t: (
                    (origin[0] + t["x"] - row["_x"]) ** 2 + (origin[1] + t["y"] - row["_y"]) ** 2))
                self.assertAlmostEqual(number(row["dbh_cm"]), 200 * truth["radius"], delta=1.0)
                self.assertAlmostEqual(number(row["tree_height_m"]), truth["height"], delta=0.5)
            record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
            self.assertEqual(record["area"]["source"], "plot boundary given")
            self.assertEqual(record["stand"]["stems"], 4)
            counted = record["run"]["inside_boundary_only"]
            self.assertEqual(counted["points_outside"], read["far_points"])
            self.assertEqual(counted["points_processed"] + counted["points_outside"],
                             made["points"])
            # The same file without the option: the whole file is processed; what the
            # tree model makes of the building is printed, and the stand is the same.
            output = WORK / "inside_whole"
            shutil.rmtree(output, ignore_errors=True)
            results, feedback = run_tool(INPUT=str(scene), OUTPUT=str(output),
                                         BOUNDARY=layer.id())
            self.assertFalse(feedback.said("Only the points inside the plot boundary"))
            whole = scene_tool({"read": results["POINT_CLOUD"], "east_of": line})
            print(f"BUILDING without the option: {whole['far_tree_ids']} tree number(s) on "
                  f"{whole['far_tree_points']:,} of {whole['far_points']:,} points outside the "
                  "boundary; with it: 0")
            record = json.loads(Path(results["RUN_RECORD"]).read_text(encoding="utf-8"))
            self.assertEqual(record["stand"]["stems"], 4)
        finally:
            project.removeMapLayer(layer.id())


    @needs_engine
    def test_54_a_run_waits_for_another_run_on_the_same_output_folder(self):
        """Another QGIS window (here: another holder of the lock) is writing
        into the output folder: the run waits, says so, and can be cancelled
        with nothing touched."""
        output = WORK / "shared"
        shutil.rmtree(output, ignore_errors=True)

        class Waiting(Feedback):
            def pushInfo(self, info):  # noqa: N802
                super().pushInfo(info)
                if "writing into this output folder" in str(info):
                    self.cancel()

        feedback = Waiting()
        with window_lock.window_lock(forest_engine.root_dir() / "locks",
                                     window_lock.lock_name("output", output)) as held:
            self.assertTrue(held)
            text = refusal(feedback, INPUT=str(self.scene), OUTPUT=str(output))
        self.assertIn("Cancelled: nothing was run", text)
        self.assertTrue(feedback.said("Another Forest inventory run is writing into this "
                                      "output folder"))
        self.assertFalse(output.exists())
        # The other run is done: the same run goes through.
        results, feedback = run_tool(INPUT=str(self.scene), OUTPUT=str(output))
        self.assertFalse(feedback.said("writing into this output folder"))
        self.assertEqual(results["TREES"], 4)

    def _clouds(self, name):
        """A point cloud whose display index takes QGIS seconds, in the
        project, and a small one that stands for a previous result."""
        folder = WORK / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        big, small = folder / "big.las", folder / "plot_trees.las"
        plain_las(big, 3_000_000, 1)
        plain_las(small, 20_000, 2)
        qgis_layers.clear_project()
        let_go_of_layers()
        self.assertTrue(wait_for(lambda: not QgsApplication.taskManager().activeTasks(), 300))
        return big, small

    def test_55_a_result_cloud_that_waits_for_its_index_is_released_without_a_crash(self):
        """QGIS builds one display index at a time, and crashes when a
        point cloud layer that was deleted while it waited comes to its
        turn. The next run takes such a layer of the previous results out
        of the project all the same: its file is free at once, and QGIS
        still runs when the index before it has ended."""
        big, small = self._clouds("index_waiting")
        project = QgsProject.instance()
        first = QgsPointCloudLayer(str(big), "another point cloud", "pdal")
        waiting = QgsPointCloudLayer(str(small), "plot: trees (point cloud)", "pdal")
        self.assertTrue(first.isValid() and waiting.isValid())
        project.addMapLayer(first)
        project.addMapLayer(waiting)
        self.assertEqual(qgis_layers.index_state(waiting), "waiting")
        self.assertTrue(forest_algorithm.index_pending(waiting))
        del waiting
        layers = forest_algorithm._Layers(project)
        self.assertEqual(layers.release([small]), 1)
        self.assertEqual(qgis_layers.index_state(first), "indexing",
                         "the first index ended before the layer was released: nothing checked")
        self.assertEqual([layer.name() for layer in project.mapLayers().values()],
                         ["another point cloud"])
        # The file of the released layer can be replaced at once.
        moved = small.with_name("moved.las")
        os.replace(small, moved)
        os.replace(moved, small)
        # The index before it ends, and QGIS turns to the layer that waited.
        self.assertTrue(wait_for(lambda: qgis_layers.index_state(first) == "indexed", 300))
        self.assertTrue(
            wait_for(lambda: not project.findChildren(forest_algorithm._KeptForQgis), 120),
            "the layer kept for QGIS was not deleted after its turn")
        wait_for(lambda: False, 1.0)
        # A cancelled run brings the layer back, like any other.
        layers.restore()
        self.assertTrue(wait_for(lambda: len(project.mapLayers()) == 2, 30))
        self.assertIn("plot: trees (point cloud)",
                      [layer.name() for layer in project.mapLayers().values()])
        qgis_layers.clear_project()
        let_go_of_layers()

    def test_56_a_result_cloud_released_while_its_index_is_built_does_not_stop_the_others(self):
        """A layer deleted while QGIS builds its index stops QGIS's list:
        the point clouds that wait behind it are never shown. The released
        layer is kept until its index is built, and the next one follows."""
        big, small = self._clouds("index_running")
        project = QgsProject.instance()
        running = QgsPointCloudLayer(str(big), "plot: trees (point cloud)", "pdal")
        behind = QgsPointCloudLayer(str(small), "another point cloud", "pdal")
        self.assertTrue(running.isValid() and behind.isValid())
        project.addMapLayer(running)
        project.addMapLayer(behind)
        self.assertEqual(qgis_layers.index_state(running), "indexing")
        self.assertEqual(qgis_layers.index_state(behind), "waiting")
        del running
        layers = forest_algorithm._Layers(project)
        self.assertEqual(layers.release([big]), 1)
        self.assertEqual(len(project.findChildren(forest_algorithm._KeptForQgis)), 1)
        self.assertTrue(wait_for(lambda: qgis_layers.index_state(behind) == "indexed", 300),
                        "the point cloud behind the released layer was never indexed")
        self.assertTrue(
            wait_for(lambda: not project.findChildren(forest_algorithm._KeptForQgis), 120))
        layers.forget()
        qgis_layers.clear_project()
        let_go_of_layers()


class ForestPanel(unittest.TestCase):
    """The panel of the tool, built from the algorithm, with real tasks."""

    @classmethod
    def setUpClass(cls):
        cls.scene = WORK / "panel" / "plot.las"
        shutil.rmtree(cls.scene.parent, ignore_errors=True)
        cls.scene.parent.mkdir(parents=True)
        cls.truth = scene_tool({"write": str(cls.scene), "epsg": 32631})
        cls.large = WORK / "panel" / "large.las"
        scene_tool({"write": str(cls.large), "epsg": 32631, "copies": 6})

    def setUp(self):
        qgis_layers.clear_project()
        let_go_of_layers()
        self.iface = Interface()
        self.iface.window.resize(1600, 1000)
        self.iface.window.show()
        _key, title, icon, algorithm_id, summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "forest")
        self.assertEqual(algorithm_id, ALGORITHM)
        self.dock = panel_module.ToolDock(self.iface, algorithm_id, title, summary,
                                          icons.tool_icon(icon))
        self.iface.window.addDockWidget(
            forest_algorithm.scoped_enum(forest_algorithm.Qt, "DockWidgetArea",
                                         "RightDockWidgetArea"), self.dock)

    def tearDown(self):
        self.dock.shutdown()
        self.iface.window.close()
        qgis_layers.clear_project()
        let_go_of_layers()

    def _run(self, seconds=300):
        self.dock._run()
        if self.dock._task is None:
            return False
        self.assertTrue(wait_for(lambda: self.dock._task is None, seconds), "the run did not end")
        return True

    def test_60_the_panel_asks_for_the_platform_and_the_licence_in_words(self):
        self.assertEqual(self.dock.windowTitle(), "Forest inventory")
        for name in ("INPUT", "PLATFORM", "BOUNDARY", "AREA_HA", "OUTPUT", "ACCEPT_LICENCE"):
            self.assertIn(name, self.dock.parameter_names())
        forest_engine.withdraw_licence()
        self.dock.set_value("INPUT", str(self.scene))
        self.assertFalse(self._run())
        self.assertIn("Choose the platform", self.dock.status.text())
        self.dock.set_value("PLATFORM", 4)
        self.assertFalse(self._run())
        self.assertIn("not available yet", self.dock.status.text())
        self.dock.set_value("PLATFORM", PLATFORM_TLS)
        # Drone and airborne are greyed out in the list; what TLS gives is shown under it.
        from qgis.PyQt.QtWidgets import QComboBox, QLabel
        combo = next(c for c in self.dock.findChildren(QComboBox)
                     if c.count() == 6 and c.itemText(1).startswith("TLS"))
        model = combo.model()
        self.assertEqual([model.item(i).isEnabled() for i in range(6)],
                         [True, True, True, False, False, False])
        self.assertTrue(any(label.text().startswith("Gives:") and "diameter" in label.text()
                            for label in self.dock.findChildren(QLabel)))
        self.assertFalse(self._run())
        self.assertIn("I accept the licence of the forest engine", self.dock.status.text())
        self.assertFalse((self.scene.parent / "plot_forest").exists())

    @needs_engine
    def test_61_a_run_from_the_panel_loads_the_results_and_shows_the_warnings(self):
        forest_engine.withdraw_licence()
        output = self.scene.parent / "plot_forest"
        shutil.rmtree(output, ignore_errors=True)
        self.dock.set_value("INPUT", str(self.scene))
        self.dock.set_value("PLATFORM", PLATFORM_TLS)
        self.dock.set_value("ACCEPT_LICENCE", True)
        self.dock.set_value("OPEN_REPORT", False)
        self.assertTrue(self._run())
        status = self.dock.status.text()
        self.assertIn("Finished in", status)
        self.assertIn("warning(s)", status)
        self.assertIn("Trees: 4", status)
        self.assertTrue(forest_engine.licence_accepted())
        self.assertTrue(any("No plot boundary or area is given" in text
                            for text in self.dock._warnings))
        pushed = " ".join(str(part) for args, kwargs in self.iface.bar.pushed for part in args)
        self.assertIn("Finished with", pushed)
        self.assertTrue((output / "plot_trees.laz").is_file(), listing(output))
        names = sorted(layer.name() for layer in QgsProject.instance().mapLayers().values())
        print("LAYERS loaded by the panel:", names)
        # The default results: no terrain and surface rasters, and the
        # tables are not loaded.
        self.assertEqual(names, sorted(["plot: trees", "plot: crowns", "plot: stem circles",
                                        "plot: canopy height (CHM)",
                                        "plot: trees (point cloud)"]))
        # (QGIS may add the display index of the point cloud, .copc.laz, and
        # its files while it builds it, .laz-indexing and .copc.laz_tmp.)
        written = [name for name in listing(output)
                   if not name.endswith((".copc.laz", ".laz-indexing", ".copc.laz_tmp"))]
        self.assertEqual(written, sorted(
            f"plot{suffix}" for suffix in ("_trees.laz", "_trees.gpkg", "_trees.csv",
                                           "_chm.tif", "_stand.csv", "_report.html",
                                           "_run.json")))
        group = QgsProject.instance().layerTreeRoot().findGroup("plot: forest inventory")
        self.assertIsNotNone(group, "the layers are not in one group named after the file")
        self.assertEqual(sorted(node.layer().name() for node in group.findLayers()), names)
        del group
        for layer in QgsProject.instance().mapLayers().values():
            self.assertTrue(layer.isValid(), layer.name())
        # A second run into the same folder, with the results loaded: their
        # layers are released from the task's thread, the files are replaced,
        # and the layers of the new results are loaded.
        before = {name: (output / name).stat().st_mtime_ns for name in written}
        time.sleep(1.1)
        self.dock.set_value("ACCEPT_LICENCE", False)
        # The panel proposes a free folder now; the same one is the user's choice.
        values = self.dock.parameter_values()
        self.dock._propose_outputs(values)
        self.assertEqual(Path(str(values["OUTPUT"])).name, "plot_2_forest")
        self.dock.set_value("OUTPUT", str(output))
        self.assertTrue(self._run())
        status = self.dock.status.text()
        self.assertIn("Finished in", status, self.dock.log.toPlainText()[-1500:])
        self.assertIn("were taken out of the project", self.dock.log.toPlainText())
        for name, stamp in before.items():
            self.assertGreater((output / name).stat().st_mtime_ns, stamp, name)
        names = sorted(layer.name() for layer in QgsProject.instance().mapLayers().values())
        for name in ("plot: trees", "plot: crowns", "plot: trees (point cloud)"):
            self.assertEqual(names.count(name), 1, names)
        # The second run loads into the same group.
        root = QgsProject.instance().layerTreeRoot()
        self.assertEqual([child.name() for child in root.children()
                          if child.name() == "plot: forest inventory"],
                         ["plot: forest inventory"])

    @needs_engine
    def test_62_cancel_from_the_panel_ends_the_worker_and_leaves_nothing(self):
        if not forest_engine.licence_accepted():
            forest_engine.accept_licence()
        output = self.large.parent / "large_forest"
        shutil.rmtree(output, ignore_errors=True)
        self.dock.set_value("INPUT", str(self.large))
        self.dock.set_value("PLATFORM", PLATFORM_TLS)
        self.dock.set_value("OPEN_REPORT", False)
        self.dock._run()
        self.assertIsNotNone(self.dock._task)
        self.assertTrue(wait_for(lambda: self.dock.progress.value() >= 30, 240),
                        self.dock.log.toPlainText()[-800:])
        self.dock.cancel_button.click()
        started = time.monotonic()
        self.assertTrue(wait_for(lambda: self.dock._task is None, 120))
        print(f"PANEL cancel: returned in {time.monotonic() - started:.1f} s; status "
              f"'{self.dock.status.text()}'; output folder exists={output.exists()}")
        self.assertIn("Cancelled: no result was written", self.dock.status.text())
        self.assertFalse(output.exists())
        if sys.platform == "win32":
            left = own_workers()
            self.assertIsNotNone(left, "the running processes could not be listed")
            self.assertEqual(left, [])


def _selected(suite, prefixes):
    picked = unittest.TestSuite()
    for test in suite:
        if any(test.id().split(".")[-1].startswith(prefix) for prefix in prefixes):
            picked.addTest(test)
    return picked


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ForestChecks)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ForestPanel))
    wanted = [part.strip() for part in os.environ.get("ALC_FOREST_TESTS", "").split(",")
              if part.strip()]
    if wanted:
        suite = _selected(suite, wanted)
        if suite.countTestCases() == 0:
            print(f"ALC_FOREST_TESTS={wanted} matches no check")
            sys.exit(2)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    QgsApplication.processingRegistry().removeProvider(PROVIDER)
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if outcome.wasSuccessful() else 1)
