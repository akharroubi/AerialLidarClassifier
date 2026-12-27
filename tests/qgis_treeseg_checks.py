"""Checks of the Tree segmentation tool in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_treeseg_checks.py [WORKDIR]

What the run needs:

  - the AI environment of the classifiers (torch, spconv, laspy): the
    worker process of the tool runs in it;
  - ALC_TREESEG_ASSETS: a folder holding the weights file of the tree model
    (core/treeseg_config.py names it). The tool installs it from there, with
    its checks;
  - ALC_TREESEG_PLOT: a folder with a real forest plot (``coord.npy`` and
    ``instance.npy``, the reference trees), turned into LAS files by
    tests/treeseg_scene.py. A synthetic forest would not test the model.
Without these two variables every check that runs the model is skipped (a
skipped check is not a passed one).

The checks write their files into WORKDIR, a new temporary folder when none
is given, and install the model there too: the plugin's own folder is never
touched.

ALC_TREESEG_TESTS (optional) runs only the checks whose names start with
one of its comma-separated prefixes; a selection that matches none is an
error (exit code 2).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback,
    QgsProject, QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sqlite3  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import qgis_layers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [entry for entry in sys.path
               if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, str(ROOT.parent))
import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()

from qgis.gui import QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, Qt  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


provider_module = module("processing.provider")
PROVIDER = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
config = module("core.treeseg_config")
treeseg_model = module("utils.treeseg_model")
algorithm_module = module("processing.treeseg_algorithm")
venv_manager = module("utils.venv_manager")
proc = module("utils.proc")
tool_process = module("utils.tool_process")
panel_module = module("gui.tool_panel")
icons = module("gui.icons")
plugin_module = module("plugin")

ALGORITHM = "aeriallidar:treesegmentation"
ASSETS = os.environ.get(config.LOCAL_ASSETS_VARIABLE, "").strip()
PLOT = os.environ.get("ALC_TREESEG_PLOT", "").strip()
_WORK = sys.argv[1] if len(sys.argv) > 1 else ""
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_treeseg_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
HOME = WORK / "treeseg_home"
treeseg_model.root_dir = lambda: HOME
SCENE_TOOL = Path(__file__).resolve().parent / "treeseg_scene.py"
FORBIDDEN = re.compile(r"litept|forpt|transformer|segformer|pointcept|forestformer",
                       re.IGNORECASE)
needs_model = unittest.skipUnless(
    ASSETS and PLOT, f"set {config.LOCAL_ASSETS_VARIABLE} and ALC_TREESEG_PLOT to run the model")


def venv_python() -> str:
    return venv_manager.get_venv_python_path()


def in_venv(code: str, *args) -> str:
    """Run Python ``code`` in the classifiers' environment; its last line."""
    script = WORK / f"snippet_{time.monotonic_ns()}.py"
    script.write_text(code, encoding="utf-8")
    done = proc.run([venv_python(), "-B", str(script), *map(str, args)], timeout=900,
                    env=tool_process.tool_environment())
    script.unlink()
    if done.returncode != 0:
        raise AssertionError(done.stderr[-1500:])
    return done.stdout.strip().splitlines()[-1]


def make_scene(path, **job) -> dict:
    job["write"] = str(path)
    job["plot"] = PLOT
    job_path = WORK / f"scene_{time.monotonic_ns()}.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    done = proc.run([venv_python(), "-B", str(SCENE_TOOL), str(job_path)], timeout=600,
                    env=tool_process.tool_environment())
    job_path.unlink()
    if done.returncode != 0:
        raise AssertionError(f"treeseg_scene.py failed: {done.stderr[-800:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


COMPARE = r'''
import json, sys
import laspy, numpy as np
src, out = laspy.read(sys.argv[1]), laspy.read(sys.argv[2])
class_field, tree_field = sys.argv[3], sys.argv[4]
trees = np.asarray(out[tree_field]).astype(np.int64)
report = {"points_in": len(src.points), "points_out": len(out.points),
          "codes": sorted(int(c) for c in np.unique(np.asarray(out.classification))),
          "input_class_kept": bool(np.array_equal(np.asarray(out[class_field]),
                                                  np.asarray(src.classification))),
          "tree_ids": int(len(np.unique(trees[trees > 0]))), "tree_max": int(trees.max()),
          "trees_on_ground": int(((np.asarray(out.classification) == 2) & (trees > 0)).sum()),
          "version": str(out.header.version), "format": int(out.header.point_format.id),
          "differing_fields": []}
for name in src.point_format.dimension_names:
    if name == "classification":
        continue
    if name not in out.point_format.dimension_names:
        report["differing_fields"].append(name + " (missing)")
    elif not np.array_equal(np.asarray(src[name]), np.asarray(out[name])):
        report["differing_fields"].append(name)
print(json.dumps(report))
'''

# Share of points whose tree agrees between two outputs (trees matched by
# majority), and of points with the same class.
AGREE = r'''
import json, sys
import laspy, numpy as np
a, b = laspy.read(sys.argv[1]), laspy.read(sys.argv[2])
x = np.asarray(a["tree_id"]).astype(np.int64); y = np.asarray(b["tree_id"]).astype(np.int64)
same = 0
for i in np.unique(x):
    m = x == i
    if i == 0:
        same += int((y[m] == 0).sum()); continue
    v, c = np.unique(y[m], return_counts=True)
    same += int(c.max()) if v[c.argmax()] > 0 else 0
classes = float((np.asarray(a.classification) == np.asarray(b.classification)).mean())
print(json.dumps({"trees": same / len(x), "classes": classes,
                  "count_a": int(len(np.unique(x[x > 0]))), "count_b": int(len(np.unique(y[y > 0])))}))
'''

# F1 of the trees against the reference trees of the plot: a found tree is a
# true positive when its best IoU with a reference tree is at least 0.5.
SCORE = r'''
import json, sys
import laspy, numpy as np
out = laspy.read(sys.argv[1])
gt = np.load(sys.argv[2]).reshape(-1).astype(np.int64)
pred = np.asarray(out["tree_id"]).astype(np.int64)
p_ids = np.unique(pred[pred > 0]); g_ids = np.unique(gt[gt > 0])
inter = {}
both = (pred > 0) & (gt > 0)
for a, b in zip(pred[both], gt[both]):
    inter[(a, b)] = inter.get((a, b), 0) + 1
psize = {i: int((pred == i).sum()) for i in p_ids}; gsize = {i: int((gt == i).sum()) for i in g_ids}
best = {i: 0.0 for i in p_ids}
for (a, b), n in inter.items():
    best[a] = max(best[a], n / (psize[a] + gsize[b] - n))
tp = sum(1 for v in best.values() if v >= 0.5)
precision = tp / max(len(p_ids), 1); recall = tp / max(len(g_ids), 1)
f1 = 2 * precision * recall / max(precision + recall, 1e-9)
print(json.dumps({"found": int(len(p_ids)), "reference": int(len(g_ids)), "tp": tp, "f1": f1}))
'''


class Feedback(QgsProcessingFeedback):
    def __init__(self, stop_at=""):
        super().__init__()
        self.infos, self.warnings, self.stages = [], [], []
        self.stop_at = stop_at

    def pushInfo(self, info):  # noqa: N802
        self.infos.append(str(info))
        super().pushInfo(info)

    def pushWarning(self, warning):  # noqa: N802
        self.warnings.append(str(warning))
        super().pushWarning(warning)

    def setProgressText(self, text):  # noqa: N802
        self.stages.append(str(text))
        if self.stop_at and str(text).lower().startswith(self.stop_at):
            self.cancel()
        super().setProgressText(text)


class RecordingBar:
    def __init__(self):
        self.pushed = []

    def pushMessage(self, *args, **kwargs):  # noqa: N802
        self.pushed.append((args, kwargs))

    def pushWidget(self, *args, **kwargs):  # noqa: N802
        self.pushed.append((args, kwargs))


class Interface:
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


def wait_for(condition, seconds) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(parameters, feedback=None, context=None):
    feedback = feedback or Feedback()
    context = context or QgsProcessingContext()
    params = dict({"LOAD_RESULT": False}, **parameters)
    results = processing.run(ALGORITHM, params, feedback=feedback, context=context)
    return results, feedback


def layer_count(geopackage, name) -> int:
    layer = QgsVectorLayer(f"{geopackage}|layername={name}", name, "ogr")
    return layer.featureCount() if layer.isValid() else -1


def tops_of(geopackage) -> list:
    layer = QgsVectorLayer(f"{geopackage}|layername=tree_tops", "tops", "ogr")
    return [{name: feature[name] for name in ("tree_id", "height_m", "z_top", "review",
                                              "ground_points", "wood_points", "leaf_points",
                                              "points", "score")}
            | {"x": feature.geometry().asPoint().x(), "y": feature.geometry().asPoint().y()}
            for feature in layer.getFeatures()]


def table_rows(geopackage, table) -> int:
    """Rows of ``table``, read with SQLite (closed at once: a layer opened by
    QGIS keeps its file open, which a rerun must be able to replace)."""
    import sqlite3
    connection = sqlite3.connect(str(geopackage))
    try:
        return int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
    finally:
        connection.close()


def gpkg_srs(geopackage) -> dict:
    import sqlite3
    connection = sqlite3.connect(str(geopackage))
    try:
        return dict(connection.execute("SELECT table_name, srs_id FROM gpkg_contents"))
    finally:
        connection.close()


def network_path(path):
    """``path`` of this computer by its name on the network, as a file on a
    network drive has it; None where Windows does not offer that name."""
    path = Path(path).resolve()
    if sys.platform != "win32" or not path.drive.endswith(":"):
        return None
    shared = Path(f"//127.0.0.1/{path.drive[0]}$") / path.relative_to(path.anchor)
    return shared if os.path.exists(shared) else None


def no_server_name(connect):
    """sqlite3.connect as it answers for a file on a network drive of Windows
    (a stand-in): an address that names a server is refused, a path is opened."""
    def opened(database, *args, **kwargs):
        if kwargs.get("uri"):
            raise sqlite3.OperationalError("invalid uri authority: server")
        return connect(database, *args, **kwargs)
    return opened


TREES = [{"tree_id": number, "x": 10.0 * number, "y": 5.0, "hull": [[0, 0], [4, 0], [4, 4], [0, 4]],
          "height_m": 12.5, "crown_area_m2": 16.0, "crown_diameter_m": 4.5, "points": 900,
          "ground_points": 1, "wood_points": 300, "leaf_points": 599, "review": "", "score": 0.9,
          "z_top": 112.5} for number in (1, 2, 3)]


def add_notes_table(geopackage) -> None:
    """A table of the user's own in an existing GeoPackage (one row)."""
    from qgis.core import QgsCoordinateTransformContext, QgsFeature, QgsVectorFileWriter
    notes = QgsVectorLayer("None?field=note:string", "survey_notes", "memory")
    feature = QgsFeature(notes.fields())
    feature.setAttributes(["plot visited in June"])
    notes.dataProvider().addFeatures([feature])
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName, options.layerName = "GPKG", "survey_notes"
    scoped_enum = module("utils.compat").scoped_enum
    if Path(geopackage).exists():
        options.actionOnExistingFile = scoped_enum(
            QgsVectorFileWriter, "ActionOnExistingFile", "CreateOrOverwriteLayer")
    error = QgsVectorFileWriter.writeAsVectorFormatV3(
        notes, str(geopackage), QgsCoordinateTransformContext(), options)
    assert error[0] == scoped_enum(QgsVectorFileWriter, "WriterError", "NoError"), error


class TreeSegmentationChecks(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not PLOT:
            return
        cls.plot = WORK / "plot.las"
        cls.scene = make_scene(cls.plot)
        cls.points = cls.scene["points"]
        cls.sparse = WORK / "sparse.las"
        make_scene(cls.sparse, keep=0.01)
        cls.feet = WORK / "plot_feet.las"
        make_scene(cls.feet, feet=True)
        cls.las14 = WORK / "plot_pf6.las"
        make_scene(cls.las14, point_format=6, extra="returns_id", tree_field=True)
        cls.no_crs = WORK / "plot_no_crs.las"
        make_scene(cls.no_crs, no_crs=True)
        cls.depth = WORK / "plot_depth.las"
        make_scene(cls.depth, depth=True)

    def test_01_the_tool_is_registered_with_its_panel_and_icon(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        self.assertIsNotNone(algorithm)
        names = [p.name() for p in algorithm.parameterDefinitions()]
        for name in ("INPUT", "OUTPUT", "LOAD_RESULT", "STEP", "DEVICE", "UNITS"):
            self.assertIn(name, names)
        self.assertEqual(algorithm.groupId(), "tools")
        key, title, icon, algorithm_id, _summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "treeseg")
        self.assertEqual((title, algorithm_id), ("Tree segmentation", ALGORITHM))
        self.assertTrue(Path(icons.icon_path(icon)).is_file())
        self.assertFalse(icons.tool_icon(icon).isNull())
        # The tools of the earlier releases are all still there, with their ids, first.
        registry = QgsApplication.processingRegistry()
        for old in ("classify_point_cloud", "classify_lidar", "classfrompolygons",
                    "buildingfootprints", "buildings3d", "forestinventory",
                    "woodleafseparation", "profiles"):
            self.assertIsNotNone(registry.algorithmById("aeriallidar:" + old), old)
        self.assertEqual([tool[0] for tool in plugin_module.TOOLS],
                         ["footprints", "polygon_class", "buildings3d", "forest", "woodleaf",
                          "profiles", "treeseg", "powerlines"])

    def test_02_what_users_read_names_no_model_and_says_what_data(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        summary = next(tool[4] for tool in plugin_module.TOOLS if tool[0] == "treeseg")

        # The help credits the model's authors, their paper and where the
        # weights come from, in a paragraph of its own: the only place where
        # the name of their work appears.
        credits = module("core.credits")
        credit = credits.forpt_model_credit_html('Tree segmentation')
        help_full = algorithm.shortHelpString()
        self.assertIn(f"<p><b>Credits.</b> {credit}</p>", help_full)
        for part in ("Yuanwen Yue", "Konrad Schindler", "ETH Zurich", "arXiv:2609.24787",
                     "Toward a foundation model for forest point clouds",
                     "https://huggingface.co/prs-eth/ForPT", "non-commercial use only"):
            self.assertIn(part, credit)
        texts = [help_full.replace(f"<p><b>Credits.</b> {credit}</p>", ""),
                 algorithm.shortDescription(),
                 algorithm.displayName(), summary, algorithm_module.SUITABLE_DATA,
                 algorithm_module.PLOT_SIZE]
        texts += [p.description() for p in algorithm.parameterDefinitions()]
        for parameter in algorithm.parameterDefinitions():
            texts += [str(option) for option in getattr(parameter, "options", lambda: [])()]
        for text in texts:
            self.assertIsNone(FORBIDDEN.search(text), text)
            self.assertNotIn("\u2014", text)
        help_text = algorithm.shortHelpString()
        for part in ("terrestrial", "handheld", "drone", "airborne", "not suitable",
                     "<code>67</code> wood", "<code>68</code> leaf", config.TREE_FIELD,
                     config.INPUT_CLASS_FIELD, "_trees.gpkg", "non-commercial", "4 m"):
            self.assertIn(part, help_text)

    def test_03_the_model_is_downloaded_from_its_authors_at_first_use(self):
        saved = os.environ.pop(config.LOCAL_ASSETS_VARIABLE, None)
        shutil.rmtree(HOME, ignore_errors=True)
        try:
            said = []
            path = treeseg_model.ensure(said.append)
            self.assertTrue(treeseg_model.is_installed())
            self.assertEqual(path.stat().st_size, config.WEIGHTS.size)
            self.assertTrue(any("Hugging Face" in text for text in said), said)
            print("DOWNLOAD", said[-1], flush=True)
        finally:
            if saved is not None:
                os.environ[config.LOCAL_ASSETS_VARIABLE] = saved

    def test_04_the_tree_layers_are_written_where_a_field_takes_the_older_type(self):
        """Before QGIS 3.38, QgsField takes a QVariant.Type and refuses a QMetaType.Type, which
        PyQt5 has all the same. A stand-in with that signature, in the version it had it; the
        layers are read back in every version."""
        from qgis.core import Qgis, QgsCoordinateReferenceSystem, QgsField
        from qgis.PyQt.QtCore import QVariant
        common = module("processing.tool_common")
        crs = QgsCoordinateReferenceSystem("EPSG:2154")

        class OlderField(QgsField):
            def __init__(self, name, kind):
                if not isinstance(kind, QVariant.Type):
                    raise TypeError("QgsField(): argument 2 has unexpected type 'Type'")
                super().__init__(name, kind)

        cases = [("this", Qgis.QGIS_VERSION_INT, algorithm_module.QgsField)]
        if Qgis.QGIS_VERSION_INT < 40000:           # (no QGIS before 3.38 runs with Qt 6)
            cases += [("older", 33400, OlderField), ("older", 33699, OlderField)]
        for name, version, field in cases:
            path = WORK / f"fields_{name}_{version}.gpkg"
            path.unlink(missing_ok=True)
            with mock.patch.object(common, "QGIS_VERSION", version, create=True), \
                    mock.patch.object(algorithm_module, "QgsField", field):
                algorithm_module.write_trees(path, TREES, crs)
            found = tops_of(path)
            self.assertEqual([(top["tree_id"], top["height_m"], top["points"], top["review"])
                              for top in found], [(n, 12.5, 900, "") for n in (1, 2, 3)], version)
            self.assertEqual(table_rows(path, "crowns"), 3)

    def test_05_the_geopackage_on_a_network_drive_is_written_and_read_back(self):
        """A file on a network drive has the name of a server in its path. For real through the
        network name of this computer where Windows offers it, and with a stand-in."""
        from qgis.core import QgsCoordinateReferenceSystem
        crs = QgsCoordinateReferenceSystem("EPSG:2154")
        folder = WORK / "network"
        folder.mkdir(exist_ok=True)

        def twice(place):
            target = Path(place) / "plot_trees_trees.gpkg"
            target.unlink(missing_ok=True)
            for kept in ([], ["survey_notes"]):
                if kept:
                    add_notes_table(target)
                staged, others = algorithm_module.stage_trees(target, TREES, crs)
                self.assertEqual(others, kept)
                os.replace(staged, target)
                self.assertEqual(algorithm_module._feature_counts(target),
                                 {"tree_tops": 3, "crowns": 3})
                self.assertIn("crowns", algorithm_module.geopackage_tables(target))

        with mock.patch.object(sqlite3, "connect", no_server_name(sqlite3.connect)):
            twice(folder)
        shared = network_path(folder)
        print("NETWORK", shared, flush=True)
        if shared is not None:
            twice(shared)
        # A file that is not there is not made by looking at it.
        missing = folder / "missing.gpkg"
        with self.assertRaises(QgsProcessingException):
            algorithm_module.geopackage_tables(missing)
        self.assertFalse(missing.exists())

    def test_07_an_output_that_is_open_is_said_before_the_run(self):
        """The model runs for minutes or hours; the files are replaced at its end."""
        check = module("processing.tool_common").check_outputs
        folder = WORK / "open_outputs"
        folder.mkdir(exist_ok=True)
        cloud, trees = folder / "plot_trees.las", folder / "plot_trees.gpkg"
        check(cloud, trees)
        check(folder / "not" / "made" / "yet.las")
        self.assertFalse((folder / "not").exists())
        trees.write_bytes(b"x")
        check(cloud, trees)
        if os.name != "nt":
            return
        with open(trees, "rb"):
            with self.assertRaises(QgsProcessingException) as caught:
                check(cloud, trees)
        self.assertIn("plot_trees.gpkg cannot be replaced", str(caught.exception))
        self.assertNotIn("plot_trees.las", str(caught.exception))

    def test_06_a_finished_point_cloud_is_kept_when_its_trees_cannot_be_written(self):
        """The model has run and every point was counted: whatever becomes of the tree layers,
        that point cloud is not deleted, and no earlier result is replaced by half of a new one."""
        from qgis.core import QgsCoordinateReferenceSystem
        source = WORK / "kept.las"
        source.write_bytes(b"a point cloud")
        output, trees = WORK / "kept_trees.laz", WORK / "kept_trees_trees.gpkg"

        def worker(_algorithm, _python, mode, job, _work, _feedback, _message=None, _stop=None):
            answer = {"file": {"points": 3}, "torch": "2.9", "spconv": "2.3", "cuda": True}
            if mode == "run":
                Path(job["output"]).write_bytes(b"finished")
                Path(job["trees_json"]).write_text("[]", encoding="utf-8")
                answer = {"points": 3, "points_written": written[0], "trees": 0, "ground": 1,
                          "wood": 1, "leaf": 1, "device": "cpu", "cylinders": 1, "step_m": 4.0,
                          "model_seconds": 1}
            return 0, {"result": answer, "error": "", "cancelled": False}

        def attempt(stage, feedback=None):
            for path in WORK.glob("kept_trees*"):
                if path not in earlier:
                    path.unlink()
            kind = algorithm_module.TreeSegmentationAlgorithm
            with mock.patch.object(kind, "_worker", worker), \
                    mock.patch.object(venv_manager, "get_venv_status", lambda: (True, "ready")), \
                    mock.patch.object(treeseg_model, "ensure", lambda *_: WORK / "weights"), \
                    mock.patch.object(algorithm_module, "stage_trees", stage):
                with self.assertRaises(QgsProcessingException) as caught:
                    run({"INPUT": str(source), "OUTPUT": str(output)}, feedback)
            self.assertFalse(list(WORK.glob(".kept_trees*")))
            return str(caught.exception)

        def unreadable(*_args):
            raise sqlite3.OperationalError("unable to open database file")

        def refused(*_args):
            raise QgsProcessingException("The trees could not be written to kept.gpkg: disk full")

        written, earlier = [3], []
        for stage, words in ((unreadable, "unable to open database file"), (refused, "disk full")):
            text = attempt(stage)
            self.assertIn(words, text)
            self.assertIn(f"is kept: {output}", text)
            self.assertEqual(output.read_bytes(), b"finished")
        # An earlier result stays as it is, both files of it.
        output.write_bytes(b"earlier")
        trees.unlink(missing_ok=True)
        algorithm_module.write_trees(trees, TREES, QgsCoordinateReferenceSystem("EPSG:2154"))
        earlier = [output, trees]
        before = sha(trees)
        text = attempt(unreadable)
        self.assertIn(f"is kept: {WORK / 'kept_trees_2.laz'}", text)
        self.assertEqual((WORK / "kept_trees_2.laz").read_bytes(), b"finished")
        self.assertEqual((output.read_bytes(), sha(trees)), (b"earlier", before))
        # Not kept: a run that was cancelled, and a point cloud with another number of points.
        stopped = Feedback()

        def stop(*_args):
            stopped.cancel()
            raise QgsProcessingException("Cancelled before the results replaced the output files")

        self.assertNotIn("is kept", attempt(stop, stopped))
        self.assertFalse((WORK / "kept_trees_2.laz").exists())
        written[0] = 2
        self.assertIn("Do not use it", attempt(unreadable))
        self.assertFalse((WORK / "kept_trees_2.laz").exists())

    @needs_model
    def test_10_a_run_keeps_every_point_and_field_and_finds_the_trees(self):
        output = WORK / "plot_trees.laz"
        output.unlink(missing_ok=True)
        results, feedback = run({"INPUT": str(self.plot), "OUTPUT": str(output)})
        self.assertEqual(results["POINTS"], self.points)
        report = json.loads(in_venv(COMPARE, self.plot, output, config.INPUT_CLASS_FIELD,
                                    config.TREE_FIELD))
        score = json.loads(in_venv(SCORE, output, Path(PLOT) / "instance.npy"))
        print("PLOT", report, score, results["TREES"], flush=True)
        self.assertEqual(report["points_out"], report["points_in"])
        self.assertEqual(report["differing_fields"], [])
        self.assertTrue(report["input_class_kept"])
        self.assertTrue(set(report["codes"]) <= set(config.CODES))
        self.assertEqual(report["tree_ids"], results["TREES"])
        self.assertEqual(report["tree_max"], results["TREES"])
        # The model gives a few ground points at the foot of a stem to its tree
        # (its own results do the same): a handful, never the ground itself.
        self.assertLess(report["trees_on_ground"], report["points_in"] // 1000, report)
        self.assertEqual((report["version"], report["format"]), ("1.4", 7))
        # The reference trees of the plot: most are found, one for one.
        self.assertGreater(score["f1"], 0.8, score)
        geopackage = Path(results["TREES_GEOPACKAGE"])
        self.assertEqual(geopackage, WORK / "plot_trees_trees.gpkg")
        self.assertEqual(layer_count(geopackage, "tree_tops"), results["TREES"])
        self.assertGreaterEqual(layer_count(geopackage, "crowns"), results["TREES"] - 2)
        tops = QgsVectorLayer(f"{geopackage}|layername=tree_tops", "tops", "ogr")
        self.assertEqual(tops.crs().authid(), "EPSG:32631")
        heights = [f["height_m"] for f in tops.getFeatures()]
        self.assertTrue(all(2.0 < h < 60.0 for h in heights), heights[:10])
        self.assertFalse(any("too far apart" in w for w in feedback.warnings))
        self.assertFalse(list(WORK.glob(".plot_trees.partial-*")))

    @needs_model
    def test_11_sparse_data_is_warned_in_the_log_and_the_message_bar(self):
        import qgis.utils
        output = WORK / "sparse_trees.laz"
        interface = Interface()
        saved, qgis.utils.iface = qgis.utils.iface, interface
        try:
            run({"INPUT": str(self.sparse), "OUTPUT": str(output)})
        finally:
            qgis.utils.iface = saved
        pushed = " ".join(str(part) for args, _kw in interface.bar.pushed for part in args)
        self.assertTrue(output.is_file())
        self.assertIn("too far apart", pushed)

    @needs_model
    def test_12_the_same_plot_in_us_survey_feet_gets_the_same_trees(self):
        metric, feet = WORK / "twin_m.laz", WORK / "twin_ft.laz"
        results_m, _f = run({"INPUT": str(self.plot), "OUTPUT": str(metric)})
        results_ft, feedback = run({"INPUT": str(self.feet), "OUTPUT": str(feet)})
        self.assertTrue(any("US survey foot" in text for text in feedback.infos), feedback.infos)
        agree = json.loads(in_venv(AGREE, metric, feet))
        print("FEET twin", agree, flush=True)
        self.assertGreater(agree["classes"], 0.995)
        self.assertGreater(agree["trees"], 0.97)
        self.assertLessEqual(abs(results_m["TREES"] - results_ft["TREES"]), 2)
        # Heights and areas in metres in both.
        tops = {name: sorted(f["height_m"] for f in QgsVectorLayer(
            f"{gp}|layername=tree_tops", "t", "ogr").getFeatures())
            for name, gp in (("m", WORK / "twin_m_trees.gpkg"), ("ft", WORK / "twin_ft_trees.gpkg"))}
        self.assertAlmostEqual(max(tops["m"]), max(tops["ft"]), delta=0.05)

    @needs_model
    def test_13_a_las14_file_keeps_its_format_and_a_field_named_like_ours(self):
        output = WORK / "pf6_trees.laz"
        _results, feedback = run({"INPUT": str(self.las14), "OUTPUT": str(output)})
        report = json.loads(in_venv(COMPARE, self.las14, output, "input_class", "tree_id_1"))
        self.assertEqual(report["format"], 6)
        self.assertEqual(report["differing_fields"], [])
        self.assertTrue(any("tree_id_1" in w for w in feedback.warnings), feedback.warnings)

    @needs_model
    def test_14_a_file_without_crs_is_said_and_its_layers_have_none(self):
        output = WORK / "no_crs_trees.laz"
        results, feedback = run({"INPUT": str(self.no_crs), "OUTPUT": str(output)})
        self.assertTrue(any("metres" in w for w in feedback.warnings), feedback.warnings)
        self.assertTrue(any("no coordinate reference system" in w for w in feedback.warnings))
        geopackage = results["TREES_GEOPACKAGE"]
        self.assertEqual(layer_count(geopackage, "tree_tops"), results["TREES"])
        # Reopened, both layers have no CRS (never the default WGS 84 of QGIS).
        srs = gpkg_srs(geopackage)
        print("NO CRS srs_id", srs, flush=True)
        for name in ("tree_tops", "crowns"):
            self.assertNotIn(srs[name], (4326, 4979), srs)
            layer = QgsVectorLayer(f"{geopackage}|layername={name}", name, "ogr")
            self.assertTrue(layer.isValid())
            self.assertFalse(layer.crs().isValid(), (name, layer.crs().authid()))

    @needs_model
    def test_15_a_wider_step_runs_fewer_cylinders_and_finds_about_the_same_trees(self):
        output = WORK / "step8_trees.laz"
        results, feedback = run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        said = " ".join(feedback.infos)
        self.assertIn("every 8 m", said)
        score = json.loads(in_venv(SCORE, output, Path(PLOT) / "instance.npy"))
        print("STEP 8", score, flush=True)
        self.assertGreater(score["f1"], 0.6, score)

    @needs_model
    def test_17_a_depth_twin_gets_the_same_tops_and_positive_heights(self):
        metric, depth = WORK / "twin_up.laz", WORK / "twin_depth.laz"
        run({"INPUT": str(self.plot), "OUTPUT": str(metric), "STEP": 2})
        results, feedback = run({"INPUT": str(self.depth), "OUTPUT": str(depth), "STEP": 2})
        self.assertTrue(any("depth" in text.lower() for text in feedback.infos
                            + feedback.warnings), feedback.infos)
        up, down = tops_of(WORK / "twin_up_trees.gpkg"), tops_of(WORK / "twin_depth_trees.gpkg")
        print("DEPTH twin", len(up), len(down), max(t["height_m"] for t in down), flush=True)
        self.assertEqual(len(down), results["TREES"])
        self.assertTrue(all(t["height_m"] > 0 for t in down), [t["height_m"] for t in down])
        self.assertLessEqual(abs(len(up) - len(down)), 2)
        # Same tops (plan position), Z of the top as a depth, same heights.
        by_xy = {(round(t["x"], 3), round(t["y"], 3)): t for t in up}
        matched = [(by_xy[(round(t["x"], 3), round(t["y"], 3))], t) for t in down
                   if (round(t["x"], 3), round(t["y"], 3)) in by_xy]
        self.assertGreater(len(matched), 0.9 * len(down), (len(matched), len(down)))
        for a, b in matched:
            self.assertAlmostEqual(b["z_top"], -a["z_top"], delta=0.002)
        # Two GPU runs can put a few points of a tree's foot in another tree:
        # nearly every height is the same, to the millimetre.
        same = sum(1 for a, b in matched if abs(b["height_m"] - a["height_m"]) <= 0.002)
        self.assertGreater(same, 0.85 * len(matched), (same, len(matched)))

    @needs_model
    def test_18_the_tree_layers_count_the_points_of_each_class(self):
        geopackage = WORK / "plot_trees_trees.gpkg"
        if not geopackage.exists():
            run({"INPUT": str(self.plot), "OUTPUT": str(WORK / "plot_trees.laz")})
        tops = tops_of(geopackage)
        for top in tops:
            self.assertEqual(top["ground_points"] + top["wood_points"] + top["leaf_points"],
                             top["points"], top)
            notes = [note for note in (top["review"] or "").split(", ") if note]
            self.assertEqual("mostly ground" in notes,
                             top["ground_points"] > top["wood_points"] + top["leaf_points"])
            self.assertEqual("no wood" in notes, top["wood_points"] == 0)
            self.assertGreater(top["score"], 0.0)

    @needs_model
    def test_16_the_processor_gives_the_trees_of_the_gpu(self):
        gpu, cpu = WORK / "dev_gpu.laz", WORK / "dev_cpu.laz"
        run({"INPUT": str(self.plot), "OUTPUT": str(gpu), "STEP": 2})
        started = time.monotonic()
        _results, feedback = run({"INPUT": str(self.plot), "OUTPUT": str(cpu), "STEP": 2,
                                  "DEVICE": 2})
        seconds = time.monotonic() - started
        self.assertTrue(any("processor (CPU)" in w for w in feedback.warnings))
        agree = json.loads(in_venv(AGREE, gpu, cpu))
        print(f"CPU vs GPU {agree}, CPU run {seconds:.0f} s", flush=True)
        self.assertGreater(agree["classes"], 0.99)
        self.assertGreater(agree["trees"], 0.95)

    @needs_model
    def test_20_cancel_leaves_the_previous_output_byte_for_byte(self):
        output = WORK / "cancel_trees.laz"
        run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        geopackage = WORK / "cancel_trees_trees.gpkg"
        before, before_trees = sha(output), sha(geopackage)
        for stage in ("trees", "writing"):
            feedback = Feedback(stop_at=stage)
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2}, feedback)
            self.assertIn("Cancelled", str(caught.exception))
            self.assertEqual(sha(output), before, stage)
            self.assertEqual(sha(geopackage), before_trees, stage)
            self.assertFalse(list(WORK.glob(".cancel_trees*partial-*")), stage)

    @needs_model
    def test_22_an_existing_geopackage_keeps_its_other_layers(self):
        output = WORK / "keep_trees.laz"
        geopackage = WORK / "keep_trees_trees.gpkg"
        output.unlink(missing_ok=True)
        geopackage.unlink(missing_ok=True)
        add_notes_table(geopackage)
        results, feedback = run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        self.assertTrue(any("survey_notes" in text for text in feedback.infos), feedback.infos)
        self.assertEqual(table_rows(geopackage, "survey_notes"), 1)
        self.assertEqual(table_rows(geopackage, "tree_tops"), results["TREES"])
        # A second run replaces the trees and still keeps the table.
        results, _feedback = run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        self.assertEqual(table_rows(geopackage, "survey_notes"), 1)
        self.assertEqual(table_rows(geopackage, "tree_tops"), results["TREES"])
        self.assertFalse(list(WORK.glob(".keep_trees*")))

    @needs_model
    def test_23_a_file_of_that_name_that_is_not_a_geopackage_is_never_replaced(self):
        output = WORK / "junk_trees.laz"
        geopackage = WORK / "junk_trees_trees.gpkg"
        output.unlink(missing_ok=True)
        geopackage.write_bytes(b"my own notes, not a GeoPackage\n")
        before = sha(geopackage)
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        self.assertIn("not a GeoPackage", str(caught.exception))
        self.assertIn("Nothing was replaced", str(caught.exception))
        self.assertEqual(sha(geopackage), before)
        self.assertFalse(output.exists())

    @needs_model
    def test_24_two_point_clouds_that_share_a_geopackage_are_not_run_together(self):
        tool_common = module("processing.tool_common")
        with tool_common.tool_output_lock(WORK / "pair_trees_trees.gpkg", "Tree segmentation",
                                          "the GeoPackage"):
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.plot), "OUTPUT": str(WORK / "pair_trees.las"),
                     "STEP": 2})
        self.assertIn("Another Tree segmentation run", str(caught.exception))
        self.assertFalse((WORK / "pair_trees.las").exists())

    @needs_model
    def test_25_a_geopackage_that_cannot_be_replaced_puts_both_files_back(self):
        output = WORK / "held_trees.laz"
        geopackage = WORK / "held_trees_trees.gpkg"
        run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        before, before_trees = sha(output), sha(geopackage)
        # Held open by another program: Windows refuses to move it. Said before the run; opened
        # during the run, the finished point cloud is kept under a free name.
        algorithm = module("processing.treeseg_algorithm")
        with open(geopackage, "rb"):
            if sys.platform != "win32":
                self.skipTest("only Windows refuses to move an open file")
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
            self.assertIn("Nothing was run", str(caught.exception))
            self.assertFalse((WORK / "held_trees_2.laz").exists())
            with mock.patch.object(algorithm, "check_outputs", lambda *paths: None), \
                    self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.plot), "OUTPUT": str(output), "STEP": 2})
        self.assertIn("Nothing was replaced", str(caught.exception))
        self.assertIn("held_trees_2.laz", str(caught.exception))
        self.assertEqual(sha(output), before)
        self.assertEqual(sha(geopackage), before_trees)
        self.assertGreater((WORK / "held_trees_2.laz").stat().st_size, 0)
        self.assertFalse(list(WORK.glob(".held_trees*")))

    @needs_model
    def test_21_the_output_cannot_be_the_input(self):
        copy = WORK / "self.las"
        shutil.copyfile(self.plot, copy)
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": str(copy), "OUTPUT": str(copy)})
        self.assertIn("replace the input", str(caught.exception))
        self.assertEqual(sha(copy), sha(self.plot))


class TreeSegmentationPanel(unittest.TestCase):

    def setUp(self):
        qgis_layers.clear_project()
        self.iface = Interface()
        self.iface.window.resize(1400, 900)
        self.iface.window.show()
        _key, title, icon, algorithm_id, summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "treeseg")
        self.dock = panel_module.ToolDock(self.iface, algorithm_id, title, summary,
                                          icons.tool_icon(icon))
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)

    def tearDown(self):
        self.dock.shutdown()
        self.iface.window.close()
        qgis_layers.clear_project()

    def test_30_the_panel_proposes_the_output_name(self):
        self.assertEqual(self.dock.windowTitle(), "Tree segmentation")
        self.dock.set_value("INPUT", str(WORK / "plot.las"))
        values = self.dock.parameter_values()
        self.dock._propose_outputs(values)
        proposed = Path(str(values["OUTPUT"]))
        self.assertEqual(proposed.parent, WORK)
        self.assertRegex(proposed.name, r"^plot(_\d+)?_trees\.laz$")
        self.assertFalse(proposed.exists())

    def test_32_the_proposed_name_is_free_for_the_geopackage_too(self):
        source = WORK / "duo.las"
        source.write_bytes(b"")
        (WORK / "duo_trees_trees.gpkg").write_bytes(b"")
        self.dock.set_value("INPUT", str(source))
        values = self.dock.parameter_values()
        self.dock._propose_outputs(values)
        self.assertEqual(Path(str(values["OUTPUT"])), WORK / "duo_2_trees.laz")
        # The note of the run names both files (the output field emptied).
        values["OUTPUT"] = ""
        notes = self.dock._propose_outputs(values)
        self.assertEqual(Path(str(values["OUTPUT"])), WORK / "duo_2_trees.laz")
        self.assertTrue(any("duo_2_trees_trees.gpkg" in note for note in notes), notes)

    @needs_model
    def test_31_a_run_from_the_panel_loads_the_cloud_the_crowns_and_the_tops(self):
        output = WORK / "panel_trees.laz"
        output.unlink(missing_ok=True)
        self.dock.set_value("INPUT", str(WORK / "plot.las"))
        self.dock.set_value("OUTPUT", str(output))
        self.dock.set_value("STEP", 2)
        self.dock._run()
        self.assertIsNotNone(self.dock._task)
        self.assertTrue(wait_for(lambda: self.dock._task is None, 900), "the run did not end")
        status = self.dock.status.text()
        self.assertIn("Finished in", status, self.dock.log.toPlainText()[-1500:])
        self.assertIn("Trees found", status)
        layers = {layer.name(): layer for layer in QgsProject.instance().mapLayers().values()}
        print("PANEL layers", sorted(layers), flush=True)
        self.assertEqual(sorted(layers), ["panel_trees", "panel_trees: crowns",
                                          "panel_trees: tree tops"])
        cloud = layers["panel_trees"]
        self.assertEqual(cloud.renderer().type(), "classified")
        categories = {c.value(): c.color().name().upper() for c in cloud.renderer().categories()}
        self.assertEqual(set(categories), set(config.CODES))
        group = QgsProject.instance().layerTreeRoot().findGroup("panel_trees: trees")
        self.assertIsNotNone(group)
        self.assertEqual(len(group.findLayers()), 3)


def _selected(suite, prefixes):
    picked = unittest.TestSuite()
    for test in suite:
        if any(test.id().split(".")[-1].startswith(prefix) for prefix in prefixes):
            picked.addTest(test)
    return picked


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TreeSegmentationChecks)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TreeSegmentationPanel))
    wanted = [part.strip() for part in os.environ.get("ALC_TREESEG_TESTS", "").split(",")
              if part.strip()]
    if wanted:
        suite = _selected(suite, wanted)
        if suite.countTestCases() == 0:
            print(f"ALC_TREESEG_TESTS={wanted} matches no check")
            sys.exit(2)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    QgsApplication.processingRegistry().removeProvider(PROVIDER)
    import qgis_exit
    qgis_exit.leave(0 if outcome.wasSuccessful() else 1)
