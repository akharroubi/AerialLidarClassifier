"""Checks of the Wood and leaf separation tool in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_woodleaf_checks.py [WORKDIR]

What the run needs:

  - the AI environment of the classifiers (torch, spconv, laspy): the
    worker process of the tool runs in it;
  - ALC_WOODLEAF_ASSETS: a folder holding the weights file of the wood and
    leaf model (core/woodleaf_config.py names it). The tool installs it from
    there, with its checks. Without the variable every check that runs the
    model is skipped (a skipped check is not a passed one).

The checks write small synthetic forests (tests/woodleaf_scene.py) into
WORKDIR, a new temporary folder when none is given, and install the model
there too: the plugin's own folder is never touched.

ALC_WOODLEAF_TESTS (optional) runs only the checks whose names start with
one of its comma-separated prefixes; a selection that matches none is an
error (exit code 2).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsCoordinateReferenceSystem, QgsProcessingContext, QgsProcessingException,
    QgsProcessingFeedback, QgsProject,
)

app = QgsApplication([], True)
app.initQgis()

import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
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
config = module("core.woodleaf_config")
woodleaf_model = module("utils.woodleaf_model")
algorithm_module = module("processing.woodleaf_algorithm")
venv_manager = module("utils.venv_manager")
proc = module("utils.proc")
tool_process = module("utils.tool_process")
panel_module = module("gui.tool_panel")
icons = module("gui.icons")
plugin_module = module("plugin")

ALGORITHM = "aeriallidar:woodleafseparation"
ASSETS = os.environ.get(config.LOCAL_ASSETS_VARIABLE, "").strip()
_WORK = sys.argv[1] if len(sys.argv) > 1 else ""
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_woodleaf_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
HOME = WORK / "woodleaf_home"
woodleaf_model.root_dir = lambda: HOME
SCENE_TOOL = Path(__file__).resolve().parent / "woodleaf_scene.py"
FORBIDDEN = re.compile(r"litept|forpt|transformer|segformer|pointcept", re.IGNORECASE)
needs_model = unittest.skipUnless(ASSETS, f"set {config.LOCAL_ASSETS_VARIABLE} to run the model")


def venv_python() -> str:
    return venv_manager.get_venv_python_path()


def in_venv(code: str, *args) -> str:
    """Run Python ``code`` in the classifiers' environment; its last line."""
    script = WORK / f"snippet_{time.monotonic_ns()}.py"
    script.write_text(code, encoding="utf-8")
    done = proc.run([venv_python(), "-B", str(script), *map(str, args)], timeout=600,
                    env=tool_process.tool_environment())
    script.unlink()
    if done.returncode != 0:
        raise AssertionError(done.stderr[-1500:])
    return done.stdout.strip().splitlines()[-1]


def make_scene(path, **job) -> int:
    job["write"] = str(path)
    job_path = WORK / f"scene_{time.monotonic_ns()}.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    done = proc.run([venv_python(), "-B", str(SCENE_TOOL), str(job_path)], timeout=600,
                    env=tool_process.tool_environment())
    job_path.unlink()
    if done.returncode != 0:
        raise AssertionError(f"woodleaf_scene.py failed: {done.stderr[-800:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])["points"]


COMPARE = r'''
import json, sys
import laspy, numpy as np
src, out = laspy.read(sys.argv[1]), laspy.read(sys.argv[2])
field = sys.argv[3]
report = {"points_in": len(src.points), "points_out": len(out.points),
          "codes": sorted(int(c) for c in np.unique(np.asarray(out.classification))),
          "input_class_kept": bool(np.array_equal(np.asarray(out[field]),
                                                  np.asarray(src.classification))),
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

LABELS = r'''
import json, sys
import laspy, numpy as np
a, b = laspy.read(sys.argv[1]), laspy.read(sys.argv[2])
same = np.asarray(a.classification) == np.asarray(b.classification)
print(json.dumps({"agreement": float(same.mean()), "points": int(len(same))}))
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


class WoodLeafChecks(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dense = WORK / "dense.las"
        cls.points = make_scene(cls.dense)
        cls.sparse = WORK / "sparse.las"
        make_scene(cls.sparse, keep=0.004)
        cls.feet = WORK / "dense_feet.las"
        make_scene(cls.feet, feet=True)
        cls.las14 = WORK / "dense_pf6.las"
        make_scene(cls.las14, point_format=6, extra="returns_id", input_class_field=True)

    def test_01_the_tool_is_registered_with_its_panel_and_icon(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        self.assertIsNotNone(algorithm)
        names = [p.name() for p in algorithm.parameterDefinitions()]
        for name in ("INPUT", "OUTPUT", "LOAD_RESULT", "DEVICE", "UNITS"):
            self.assertIn(name, names)
        self.assertEqual(algorithm.groupId(), "tools")
        key, title, icon, algorithm_id, summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "woodleaf")
        self.assertEqual(algorithm_id, ALGORITHM)
        self.assertEqual(title, "Wood and leaf separation")
        self.assertTrue(Path(icons.icon_path(icon)).is_file())
        self.assertFalse(icons.tool_icon(icon).isNull())

    def test_02_what_users_read_names_no_model_and_says_what_data(self):
        algorithm = QgsApplication.processingRegistry().algorithmById(ALGORITHM)
        summary = next(tool[4] for tool in plugin_module.TOOLS if tool[0] == "woodleaf")

        # The help credits the model's authors, their paper and where the
        # weights come from, in a paragraph of its own: the only place where
        # the name of their work appears.
        credits = module("core.credits")
        credit = credits.forpt_model_credit_html('Wood and leaf separation', converted=True)
        help_full = algorithm.shortHelpString()
        self.assertIn(f"<p><b>Credits.</b> {credit}</p>", help_full)
        for part in ("Yuanwen Yue", "Konrad Schindler", "ETH Zurich", "arXiv:2609.24787",
                     "Toward a foundation model for forest point clouds",
                     "https://huggingface.co/prs-eth/ForPT", "non-commercial use only"):
            self.assertIn(part, credit)
        texts = [help_full.replace(f"<p><b>Credits.</b> {credit}</p>", ""),
                 algorithm.shortDescription(),
                 algorithm.displayName(), summary, algorithm_module.SUITABLE_DATA,
                 algorithm_module.LEAF_OFF, woodleaf_model.NOT_PUBLISHED]
        texts += [p.description() for p in algorithm.parameterDefinitions()]
        for text in texts:
            self.assertIsNone(FORBIDDEN.search(text), text)
            self.assertNotIn("â€”", text)
        help_text = algorithm.shortHelpString()
        for part in ("terrestrial", "handheld", "drone", "airborne", "not suitable",
                     "Leaf-off", "fine branches", "<code>67</code> wood",
                     "<code>68</code> leaf", config.INPUT_CLASS_FIELD):
            self.assertIn(part, help_text)
        for part in ("sparse airborne data is not suitable", "leaf-off"):
            self.assertIn(part, summary)

    def test_03_the_model_is_downloaded_at_first_use_and_refused_without_a_source(self):
        saved = os.environ.pop(config.LOCAL_ASSETS_VARIABLE, None)
        address = config.RELEASE_URL
        shutil.rmtree(HOME, ignore_errors=True)
        output = WORK / "refused.laz"
        try:
            config.RELEASE_URL = ""
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.dense), "OUTPUT": str(output)})
            self.assertIn("not published yet", str(caught.exception))
            self.assertFalse(output.exists())
            self.assertFalse(woodleaf_model.weights_path().exists())
            # The published file, downloaded from the release and checked.
            config.RELEASE_URL = address
            said = []
            path = woodleaf_model.ensure(said.append)
            self.assertTrue(woodleaf_model.is_installed())
            self.assertEqual(path.stat().st_size, config.WEIGHTS.size)
            self.assertTrue(any("GitHub release" in text for text in said), said)
            print("DOWNLOAD", said[-1], flush=True)
        finally:
            config.RELEASE_URL = address
            if saved is not None:
                os.environ[config.LOCAL_ASSETS_VARIABLE] = saved

    @needs_model
    def test_04_without_an_nvidia_gpu_nothing_is_downloaded_or_set_up(self):
        """The three tools of the tree models say it first: the Setup installs the library
        their models need only with such a GPU."""
        venv = module("utils.venv_manager")
        downloads = [mock.patch.object(module(f"utils.{name}"), "ensure", side_effect=AssertionError("a download"))
                     for name in ("woodleaf_model", "treeseg_model", "forest_engine")]
        for patch in downloads:
            patch.start()
            self.addCleanup(patch.stop)
        tools = ((ALGORITHM, {}), ("aeriallidar:treesegmentation", {}),
                 ("aeriallidar:forestinventory", {"PLATFORM": 1, "ACCEPT_LICENCE": False}))
        for name, settings in tools:
            output = WORK / f"never_{name.split(':')[1]}"
            if "forest" not in name:
                output = output.with_suffix(".las")
            parameters = dict({"INPUT": str(self.dense), "OUTPUT": str(output)}, **settings)
            with mock.patch.object(venv, "_read_install_marker", return_value=None), \
                    mock.patch.object(venv, "detect_nvidia_gpu", return_value=(False, {})), \
                    mock.patch.object(venv, "get_venv_status", side_effect=AssertionError("asked for the Setup")), \
                    self.assertRaises(QgsProcessingException) as caught:
                processing.run(name, parameters, feedback=Feedback(), context=QgsProcessingContext())
            self.assertIn("needs a computer with an NVIDIA GPU", str(caught.exception), name)
            self.assertIn("Nothing was downloaded", str(caught.exception), name)
            self.assertFalse(output.is_file())
        help_text = " ".join(QgsApplication.processingRegistry().algorithmById(name).shortHelpString()
                             for name, _settings in tools)
        self.assertNotIn("the processor (CPU) works", help_text)

    def test_10_gpu_or_automatic_run_keeps_every_point_and_field(self):
        output = WORK / "dense_wood_leaf.laz"
        output.unlink(missing_ok=True)
        results, feedback = run({"INPUT": str(self.dense), "OUTPUT": str(output)})
        self.assertTrue(woodleaf_model.is_installed())
        self.assertEqual(results["POINTS"], self.points)
        self.assertEqual(results["GROUND"] + results["WOOD"] + results["LEAF"], self.points)
        report = json.loads(in_venv(COMPARE, self.dense, output, config.INPUT_CLASS_FIELD))
        print("DENSE", report, {k: results[k] for k in ("GROUND", "WOOD", "LEAF")})
        self.assertEqual(report["points_out"], report["points_in"])
        self.assertEqual(report["differing_fields"], [])
        self.assertTrue(report["input_class_kept"])
        self.assertTrue(set(report["codes"]) <= set(config.CODES))
        self.assertEqual((report["version"], report["format"]), ("1.4", 7))
        self.assertGreater(results["WOOD"], 0)
        self.assertGreater(results["GROUND"], 0)
        self.assertFalse(any("too far apart" in w for w in feedback.warnings))
        self.assertTrue(any("Leaf-off" in text for text in feedback.infos))
        self.assertFalse(list(WORK.glob(".dense_wood_leaf.partial-*")))

    @needs_model
    def test_11_sparse_data_is_warned_in_the_log_and_the_message_bar(self):
        import qgis.utils
        output = WORK / "sparse_wood_leaf.laz"
        interface = Interface()
        saved, qgis.utils.iface = qgis.utils.iface, interface
        try:
            results, feedback = run({"INPUT": str(self.sparse), "OUTPUT": str(output)})
        finally:
            qgis.utils.iface = saved
        self.assertTrue(output.is_file())
        self.assertTrue(any("too far apart" in w for w in feedback.warnings), feedback.warnings)
        pushed = " ".join(str(part) for args, _kw in interface.bar.pushed for part in args)
        self.assertIn("too far apart", pushed)

    @needs_model
    def test_12_the_same_forest_in_us_survey_feet_gets_the_same_classes(self):
        metric, feet = WORK / "twin_m.laz", WORK / "twin_ft.laz"
        run({"INPUT": str(self.dense), "OUTPUT": str(metric)})
        _results, feedback = run({"INPUT": str(self.feet), "OUTPUT": str(feet)})
        self.assertTrue(any("US survey foot" in text for text in feedback.infos), feedback.infos)
        agreement = json.loads(in_venv(LABELS, metric, feet))["agreement"]
        print(f"FEET twin agreement {agreement * 100:.3f} %")
        self.assertGreater(agreement, 0.995)

    @needs_model
    def test_13_a_las14_file_keeps_its_format_and_a_field_named_like_ours(self):
        output = WORK / "pf6_wood_leaf.laz"
        _results, feedback = run({"INPUT": str(self.las14), "OUTPUT": str(output)})
        report = json.loads(in_venv(COMPARE, self.las14, output, "input_class_1"))
        self.assertEqual(report["format"], 6)
        self.assertEqual(report["differing_fields"], [])
        self.assertTrue(report["input_class_kept"])
        self.assertTrue(any("input_class_1" in w for w in feedback.warnings), feedback.warnings)

    @needs_model
    def test_14_the_processor_gives_the_classes_of_the_gpu(self):
        gpu, cpu = WORK / "dev_gpu.laz", WORK / "dev_cpu.laz"
        run({"INPUT": str(self.dense), "OUTPUT": str(gpu)})
        started = time.monotonic()
        _results, feedback = run({"INPUT": str(self.dense), "OUTPUT": str(cpu), "DEVICE": 2})
        seconds = time.monotonic() - started
        self.assertTrue(any("processor (CPU)" in w for w in feedback.warnings))
        agreement = json.loads(in_venv(LABELS, gpu, cpu))["agreement"]
        print(f"CPU vs GPU agreement {agreement * 100:.4f} %, CPU run {seconds:.0f} s")
        self.assertGreater(agreement, 0.999)

    @needs_model
    def test_15_an_older_file_named_by_its_epsg_code_alone_is_read_in_its_units(self):
        """LAS 1.2, US survey feet, the CRS given by the code EPSG:2263 alone
        (no unit key): QGIS reads the units of the code for the worker, which
        has no QGIS, and writes the CRS as WKT in the LAS 1.4 output."""
        source = WORK / "dense_epsg_only.las"
        make_scene(source, feet=True, geotiff_epsg=2263)
        metric, output = WORK / "epsg_twin_m.laz", WORK / "epsg_only_wood_leaf.laz"
        run({"INPUT": str(self.dense), "OUTPUT": str(metric)})
        _results, feedback = run({"INPUT": str(source), "OUTPUT": str(output)})
        self.assertTrue(any("EPSG:2263" in text and "US survey foot" in text
                            for text in feedback.infos), feedback.infos)
        self.assertFalse([w for w in feedback.warnings if "metres assumed" in w
                          or "could not be rewritten" in w], feedback.warnings)
        agreement = json.loads(in_venv(LABELS, metric, output))["agreement"]
        print(f"EPSG-only feet twin agreement {agreement * 100:.3f} %")
        self.assertGreater(agreement, 0.995)
        crs = json.loads(in_venv(
            "import json, sys, laspy\n"
            "h = laspy.open(sys.argv[1]).header\n"
            "wkt = [v.string for v in h.vlrs if type(v).__name__ == 'WktCoordinateSystemVlr']\n"
            "keys = [v for v in h.vlrs if type(v).__name__ == 'GeoKeyDirectoryVlr']\n"
            "print(json.dumps({'bit': bool(h.global_encoding.wkt), 'wkt': wkt[0] if wkt else '',"
            " 'geotiff': len(keys)}))\n", output))
        self.assertTrue(crs["bit"] and crs["geotiff"] == 0, crs)
        self.assertIn("2263", crs["wkt"])
        layer_crs = QgsCoordinateReferenceSystem.fromWkt(crs["wkt"])
        self.assertTrue(layer_crs.isValid())
        self.assertEqual(layer_crs.authid(), "EPSG:2263")

    @needs_model
    def test_20_cancel_leaves_the_previous_output_byte_for_byte(self):
        output = WORK / "cancel_wood_leaf.laz"
        run({"INPUT": str(self.dense), "OUTPUT": str(output)})
        before = sha(output)
        for stage in ("wood and leaf", "writing"):
            feedback = Feedback(stop_at=stage)
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.dense), "OUTPUT": str(output)}, feedback)
            self.assertIn("Cancelled", str(caught.exception))
            self.assertEqual(sha(output), before, stage)
            self.assertFalse(list(WORK.glob(".cancel_wood_leaf.partial-*")), stage)

    @needs_model
    def test_22_a_result_that_cannot_be_loaded_is_said_to_be_complete_and_in_place(self):
        output = WORK / "finish_fails.laz"
        output.unlink(missing_ok=True)

        def fails(*_args, **_kwargs):
            raise RuntimeError("the layer could not be added")

        kept = algorithm_module.register_point_cloud_output
        algorithm_module.register_point_cloud_output = fails
        try:
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": str(self.dense), "OUTPUT": str(output), "LOAD_RESULT": True})
        finally:
            algorithm_module.register_point_cloud_output = kept
        text = str(caught.exception)
        self.assertIn("could not be reported or loaded", text)
        self.assertIn("the layer could not be added", text)
        self.assertIn("The complete result had already replaced finish_fails.laz", text)
        self.assertTrue(output.is_file())

    def test_23_the_outcome_says_only_what_the_file_shows(self):
        text = algorithm_module.outcome_text
        stamp = (10, 1, 7)
        self.assertIn("No output was written; the existing output file is unchanged",
                      text("out.laz", stamp, stamp))
        self.assertIn("there is no output file", text("out.laz", None, None))
        self.assertIn("had already replaced out.laz", text("out.laz", stamp, (11, 2, 8)))
        self.assertIn("had already replaced out.laz", text("out.laz", None, (11, 2, 8)))
        gone = text("out.laz", stamp, None)
        self.assertIn("no longer in its folder", gone)
        self.assertNotIn("replaced", gone)
        unreadable = algorithm_module.UNREADABLE
        for before, after in ((unreadable, stamp), (stamp, unreadable), (None, unreadable)):
            said = text("out.laz", before, after)
            self.assertIn("could not be read", said)
            self.assertNotIn("No output was written", said)
        # A folder the system refuses to show is not a missing file.
        real_stat = algorithm_module.os.stat

        def refused(path, *args, **kwargs):
            raise PermissionError(13, "Access is denied", str(path))

        algorithm_module.os.stat = refused
        try:
            self.assertEqual(algorithm_module._stamp(WORK / "any.laz"), unreadable)
        finally:
            algorithm_module.os.stat = real_stat
        self.assertIsNone(algorithm_module._stamp(WORK / "not_there.laz"))

    @needs_model
    def test_21_the_output_cannot_be_the_input(self):
        copy = WORK / "self.las"
        shutil.copyfile(self.dense, copy)
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": str(copy), "OUTPUT": str(copy)})
        self.assertIn("replace the input", str(caught.exception))
        self.assertEqual(sha(copy), sha(self.dense))


class WoodLeafPanel(unittest.TestCase):

    def setUp(self):
        qgis_layers.clear_project()
        self.iface = Interface()
        self.iface.window.resize(1400, 900)
        self.iface.window.show()
        _key, title, icon, algorithm_id, summary = next(
            tool for tool in plugin_module.TOOLS if tool[0] == "woodleaf")
        self.dock = panel_module.ToolDock(self.iface, algorithm_id, title, summary,
                                          icons.tool_icon(icon))
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)

    def tearDown(self):
        self.dock.shutdown()
        self.iface.window.close()
        qgis_layers.clear_project()

    def test_30_the_panel_proposes_the_output_name(self):
        self.assertEqual(self.dock.windowTitle(), "Wood and leaf separation")
        self.dock.set_value("INPUT", str(WORK / "dense.las"))
        values = self.dock.parameter_values()
        self.dock._propose_outputs(values)
        proposed = Path(str(values["OUTPUT"]))
        # Next to the input, never over a file that exists.
        self.assertEqual(proposed.parent, WORK)
        self.assertRegex(proposed.name, r"^dense(_\d+)?_wood_leaf\.laz$")
        self.assertFalse(proposed.exists())

    @needs_model
    def test_31_a_run_from_the_panel_loads_the_result_with_a_colour_per_class(self):
        source = WORK / "dense.las"
        output = WORK / "panel_wood_leaf.laz"
        output.unlink(missing_ok=True)
        self.dock.set_value("INPUT", str(source))
        self.dock.set_value("OUTPUT", str(output))
        self.dock._run()
        self.assertIsNotNone(self.dock._task)
        self.assertTrue(wait_for(lambda: self.dock._task is None, 600), "the run did not end")
        status = self.dock.status.text()
        self.assertIn("Finished in", status, self.dock.log.toPlainText()[-1500:])
        self.assertIn("Wood points", status)
        layers = list(QgsProject.instance().mapLayers().values())
        self.assertEqual(len(layers), 1, [layer.name() for layer in layers])
        layer = layers[0]
        self.assertTrue(layer.isValid())
        renderer = layer.renderer()
        self.assertEqual(renderer.type(), "classified")
        categories = {c.value(): c.color().name().upper() for c in renderer.categories()}
        print("PANEL categories", categories)
        self.assertEqual(set(categories), set(config.CODES))
        for code, colour in zip(config.CODES, config.COLOURS):
            self.assertEqual(categories[code], colour.upper())


def _selected(suite, prefixes):
    picked = unittest.TestSuite()
    for test in suite:
        if any(test.id().split(".")[-1].startswith(prefix) for prefix in prefixes):
            picked.addTest(test)
    return picked


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WoodLeafChecks)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(WoodLeafPanel))
    wanted = [part.strip() for part in os.environ.get("ALC_WOODLEAF_TESTS", "").split(",")
              if part.strip()]
    if wanted:
        suite = _selected(suite, wanted)
        if suite.countTestCases() == 0:
            print(f"ALC_WOODLEAF_TESTS={wanted} matches no check")
            sys.exit(2)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    QgsApplication.processingRegistry().removeProvider(PROVIDER)
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if outcome.wasSuccessful() else 1)
