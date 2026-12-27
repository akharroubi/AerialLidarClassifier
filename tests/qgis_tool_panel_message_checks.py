"""A long refusal of a tool run is shown in full, in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_tool_panel_message_checks.py

The Building footprints panel runs its real algorithm through Processing as
a background task; only the work of the algorithm is replaced by the refusal
it gives when the earlier result is loaded in QGIS (in_use_refusal, the
message of the windows checker's seq4_5_again_refused). Nothing is
extracted, so the tools environment is not needed.

The same panel is also unloaded while its task still runs (a progress
report that arrives after the panel is gone must touch nothing), and
started when QGIS does not take the task (the panel goes back to idle and
says so).

The end of a Building footprints run (its report and the loading of the
layers of the result) is also run on a small delivery written here, with
and without the layer of the rejected groups, which the extraction writes
only when there is something in it: nothing may be written in the log of
QGIS under the tag OGR, and the layers loaded are the layers of the file.

The layers of a finished panel run reach the project in every QGIS version:
QGIS 4.4 moved the function that loads them and changed the order of its
arguments.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsCoordinateTransformContext, QgsFeature, QgsGeometry, QgsProcessingContext,
    QgsProcessingException, QgsProcessingFeedback, QgsProcessingUtils, QgsProject, QgsVectorFileWriter,
    QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import importlib  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402

import qgis_layers  # noqa: E402
from unittest.mock import patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The plugin has a sub-package named "processing": started from the plugin
# folder, Python would import it instead of QGIS's Processing plugin.
sys.path[:] = [entry for entry in sys.path
               if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, str(ROOT.parent))
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()

from qgis.gui import QgsMapCanvas, QgsMessageBar  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow, QToolButton  # noqa: E402


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


provider_module = module("processing.provider")
PROVIDER = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
algorithm_module = module("processing.footprints_algorithm")
panel_module = module("gui.tool_panel")
results_module = module("utils.result_layers")
icons = module("gui.icons")
ALG = "aeriallidar:buildingfootprints"


class RecordingBar(QgsMessageBar):
    """The QGIS message bar, keeping what the panel pushes."""

    def __init__(self):
        super().__init__()
        self.pushed = []

    def pushMessage(self, *args, **kwargs):  # noqa: N802
        self.pushed.append((args, kwargs))
        return super().pushMessage(*args, **kwargs)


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

    def close(self):
        """Close the window. Panels to be deleted later are deleted now, while their
        window is still there, as in QGIS, whose window outlives the plugin. QGIS 4.4
        crashes when Python deletes a window that still holds such a panel."""
        self.window.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class LongRefusal(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="alc_tool_panel_"))
        self.message = str(algorithm_module.in_use_refusal(self.folder / "tile_sw_mosaic.gpkg"))
        self.assertGreater(len(self.message), 250)
        self.iface = Interface()
        self.iface.window.resize(1600, 1000)
        self.iface.window.show()

    def tearDown(self):
        self.iface.close()

    def run_refused(self, message):
        """Run the real algorithm from the panel; its work raises ``message``."""
        algorithm_class = algorithm_module.BuildingFootprintsAlgorithm

        def refuse(algorithm, parameters, context, feedback):
            raise QgsProcessingException(message)
        dock = panel_module.ToolDock(self.iface, ALG, "Building footprints", "Summary",
                                     icons.tool_icon("footprints"), self.iface.window)
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        dock.show()
        dock.set_value("OUTPUT", str(self.folder / "out"))
        with patch.object(algorithm_class, "checkParameterValues", lambda *args: (True, "")), \
                patch.object(algorithm_class, "processAlgorithm", refuse):
            dock._run()
            self.assertIsNotNone(dock._task)
            deadline = time.monotonic() + 120
            while dock._task is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.02)
        for _ in range(10):
            app.processEvents()
        self.assertIsNone(dock._task, "the run did not end")
        return dock

    def assert_status_in_full(self, dock, message):
        status = dock.status
        self.assertEqual(status.text(), message)
        self.assertTrue(status.wordWrap())
        self.assertGreaterEqual(status.height(), status.heightForWidth(status.width()), message)
        self.assertEqual(status.visibleRegion().boundingRect(), status.rect(),
                         "part of the status line is out of view")
        self.assertIn("#c62828", status.styleSheet())
        self.assertTrue(dock.run_button.isEnabled())

    def test_the_in_use_refusal_is_shown_in_full(self):
        dock = self.run_refused(self.message)
        try:
            self.assert_status_in_full(dock, self.message)
            self.assertNotIn("...", dock.status.text())
            # The message bar: one short line, and the whole refusal under Show more
            # (QgsMessageBar shows the text, then the refusal).
            self.assertEqual(len(self.iface.bar.pushed), 1)
            args, kwargs = self.iface.bar.pushed[0]
            self.assertEqual(args[0], "Building footprints")
            self.assertLessEqual(len(args[1]), panel_module._BAR_TEXT_LIMIT)
            self.assertEqual(len(args), 3, "the refusal goes under Show more")
            self.assertEqual(args[2], self.message)
            self.assertEqual(kwargs.get("duration"), 0)
            item = self.iface.bar.currentItem()
            self.assertIsNotNone(item)
            self.assertEqual(item.text(), args[1])
            self.assertIsInstance(item.widget(), QToolButton)      # Show more
            self.assertTrue(dock.log_button.isChecked())
            self.assertIn(self.message, dock.log.toPlainText())
        finally:
            dock.shutdown()
            dock.deleteLater()

    def test_a_short_refusal_stays_on_the_bar(self):
        short = "Choose another output folder."
        dock = self.run_refused(short)
        try:
            self.assert_status_in_full(dock, short)
            args, kwargs = self.iface.bar.pushed[-1]
            self.assertEqual(args[:2], ("Building footprints", short))
            self.assertEqual(len(args), 2)
            self.assertEqual(self.iface.bar.currentItem().text(), short)
        finally:
            dock.shutdown()
            dock.deleteLater()

    def test_text_out_of_a_file_is_shown_as_text(self):
        """The message bar reads its text as HTML. A warning or a refusal can
        quote a file somebody sent: a picture in it must not be loaded."""
        picture = '<img src="file://203.0.113.9/a">'
        dock = self.run_refused(f"The record '{picture}' cannot be written.")
        args, _more = self.iface.bar.pushed[-1]
        self.assertIn("&lt;img src=", args[1])
        self.assertNotIn("<img", args[1])
        self.assertIn(picture, dock.status.text())
        dock._warnings, dock._started = [f"One {picture}", f"Two {picture}"], 0.0
        for count in (2, 1):
            del dock._warnings[count:]
            warnings = list(dock._warnings)
            with patch.object(panel_module, "load_results", lambda *args: True):
                dock._finish(True, {})
            args, _more = self.iface.bar.pushed[-1]
            self.assertNotIn("<img", args[1])
            self.assertIn("One &lt;img", args[1])
            dock._warnings = warnings
        dock.shutdown()
        dock.deleteLater()

    def cancelled_run(self, warnings, sentence):
        """Run the real algorithm from the panel and click Cancel: its work ends with
        ``warnings`` and ``sentence``. Returns the panel and what it showed meanwhile."""
        started = threading.Event()

        def work(algorithm, parameters, context, feedback):
            started.set()
            while not feedback.isCanceled():
                time.sleep(0.01)
            feedback.pushInfo("Clearing the work folder...")
            time.sleep(0.3)
            for text in warnings:
                feedback.pushWarning(text)
            raise QgsProcessingException(sentence)
        dock = panel_module.ToolDock(self.iface, ALG, "Building footprints", "Summary",
                                     icons.tool_icon("footprints"), self.iface.window)
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        dock.show()
        dock.set_value("OUTPUT", str(self.folder / "out"))
        algorithm_class = algorithm_module.BuildingFootprintsAlgorithm
        with patch.object(algorithm_class, "checkParameterValues", lambda *args: (True, "")), \
                patch.object(algorithm_class, "processAlgorithm", work):
            dock._run()
            self.assertTrue(dock.cancel_button.isEnabled())
            limit = time.monotonic() + 60
            while not started.is_set() and time.monotonic() < limit:
                app.processEvents()
                time.sleep(0.01)
            dock.cancel_button.click()
            seen = {(dock.status.text(), dock.cancel_button.isEnabled())}
            deadline = time.monotonic() + 120
            while dock._task is not None and time.monotonic() < deadline:
                app.processEvents()
                if dock._task is not None:
                    seen.add((dock.status.text(), dock.cancel_button.isEnabled()))
                time.sleep(0.02)
        self.assertIsNone(dock._task, "the run did not end")
        return dock, seen

    def test_a_cancelled_run_says_what_became_of_the_results(self):
        """The sentence the tool ends with is shown, not the bare word; between the click and
        the end the panel says that it is stopping; a warning (it can name the only copy of an
        earlier result) opens the log and is on the message bar."""
        kept = "Do not delete .previous_1: it holds results of the previous run."
        for warnings, sentence, status in (
                ([], "Cancelled: no result was written; the folder is as it was.",
                 "Cancelled: no result was written; the folder is as it was."),
                ([], "No output was written; the existing output file is unchanged.",
                 "Cancelled. No output was written; the existing output file is unchanged."),
                ([], "", "Cancelled."),
                ([kept], "Cancelled: the results could not all be put back.",
                 "Cancelled: the results could not all be put back. 1 warning(s): read the log."),
                ([kept, "Second."], "Cancelled.", "Cancelled. 2 warning(s): read the log.")):
            del self.iface.bar.pushed[:]
            dock, seen = self.cancelled_run(warnings, sentence)
            try:
                self.assertEqual(seen, {("Cancelling...", False)})
                self.assertEqual(dock.status.text(), status)
                self.assertNotIn("#c62828", dock.status.styleSheet())
                self.assertEqual(dock.log_button.isChecked(), bool(warnings))
                self.assertTrue(dock.run_button.isEnabled())
                self.assertFalse(dock.cancel_button.isEnabled())
                self.assertEqual(len(self.iface.bar.pushed), 1 if warnings else 0)
                if warnings:
                    args, kwargs = self.iface.bar.pushed[0]
                    self.assertIn(kept, " ".join(args))
                    self.assertEqual(kwargs.get("duration"), 0)
                    self.assertIn(kept, dock.log.toPlainText())
            finally:
                dock.shutdown()
                dock.deleteLater()

    def test_a_proposed_folder_that_holds_a_result_is_not_replaced(self):
        """The folder the panel proposes itself is a free one at the second run of the two
        tools that would replace the earlier result without a word. The others keep their folder;
        a folder the user names is used as it is."""
        source = self.folder / "cloud.las"
        source.write_bytes(b"")
        for name, ending, record, free in (
                ("forestinventory", "forest", "cloud_run.json", True),
                ("profiles", "profiles", "run.json", True),
                ("buildingfootprints", "footprints", "cloud_run.json", False),
                ("buildings3d", "buildings3d", "cloud_buildings_run.json", False),
                ("powerlineclearance", "powerlines", "run.json", False)):
            dock = panel_module.ToolDock(self.iface, "aeriallidar:" + name, "Tool", "Summary",
                                         icons.tool_icon("footprints"), self.iface.window)

            def proposed():
                values = dock.parameter_values()
                notes = dock._propose_outputs(values)
                self.assertEqual(dock.parameter_values()["OUTPUT"], values["OUTPUT"])
                return Path(values["OUTPUT"]), " ".join(notes)

            try:
                first, second = self.folder / f"cloud_{ending}", self.folder / f"cloud_2_{ending}"
                dock.set_value("INPUT", str(source))
                self.assertEqual(proposed()[0], first, name)
                # A folder without a result (a run that was cancelled, files of the user): the same.
                first.mkdir()
                (first / "notes.txt").write_text("mine", encoding="utf-8")
                self.assertEqual(proposed()[0], first, name)
                (first / record).write_text("{}", encoding="utf-8")
                found, notes = proposed()
                if not free:
                    self.assertEqual(found, first, name)
                    continue
                self.assertEqual(found, second, name)
                self.assertIn(f"cloud_{ending} holds an earlier result, which stays as it is", notes)
                self.assertEqual(proposed()[0], second, "kept while it is free")
                second.mkdir()
                (second / record).write_text("{}", encoding="utf-8")
                self.assertEqual(proposed()[0], self.folder / f"cloud_3_{ending}", name)
                # The user's own choice is kept, also a folder that holds a result.
                dock.set_value("OUTPUT", str(first))
                self.assertEqual(proposed()[0], first, name)
            finally:
                dock.shutdown()
                dock.deleteLater()

    def test_a_refusal_of_several_lines_keeps_them_and_drops_a_trace(self):
        lines = ["The tiles do not form one set.", "tile_ne.las and tile_se.las overlap.",
                 "Nothing was written."]
        error = "\n".join(lines) + "\nTraceback (most recent call last):\n  File x, line 1"
        self.assertEqual(panel_module._first_error(["", error]), " ".join(lines))
        self.assertEqual(panel_module._first_error(["Traceback (most recent call last):\n x"]), "")


class UnloadAndRefusedTask(unittest.TestCase):
    """The panel across an unload during a run, and a task QGIS does not take."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="alc_tool_panel_"))
        self.iface = Interface()
        self.iface.window.resize(1600, 1000)
        self.iface.window.show()
        # An error raised in a Qt slot reaches sys.excepthook: kept here.
        self.errors = []
        self._hook = sys.excepthook
        sys.excepthook = lambda kind, value, trace: self.errors.append(f"{kind.__name__}: {value}")

    def tearDown(self):
        sys.excepthook = self._hook
        self.iface.close()

    def make_dock(self):
        dock = panel_module.ToolDock(self.iface, ALG, "Building footprints", "Summary",
                                     icons.tool_icon("footprints"), self.iface.window)
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        dock.show()
        dock.set_value("OUTPUT", str(self.folder / "out"))
        return dock

    @staticmethod
    def pump(condition, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not condition():
            app.processEvents()
            time.sleep(0.01)
        return condition()

    def test_progress_reported_after_the_panel_is_gone_touches_nothing(self):
        """RLY-11: the plugin is unloaded while the tool runs. The task ends
        the step under way and reports progress once more; the panel and its
        progress bar are deleted by then."""
        algorithm_class = algorithm_module.BuildingFootprintsAlgorithm
        entered, release = threading.Event(), threading.Event()
        reported = []

        def work(algorithm, parameters, context, feedback):
            entered.set()
            release.wait(20)
            feedback.setProgress(87)
            feedback.pushInfo("the step under way is finished")
            reported.append(87)
            return {}
        dock = self.make_dock()
        with patch.object(algorithm_class, "checkParameterValues", lambda *args: (True, "")), \
                patch.object(algorithm_class, "processAlgorithm", work):
            dock._run()
            self.assertTrue(self.pump(entered.is_set, 30), "the task did not start")
            # Progress reaches the panel while it is there.
            dock._feedback.setProgress(40)
            self.pump(lambda: dock.progress.value() == 40, 5)
            self.assertEqual(dock.progress.value(), 40)
            # As plugin.unload() does: shutdown, then the panel is deleted.
            dock.shutdown()
            self.iface.window.removeDockWidget(dock)
            dock.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            release.set()
            self.assertTrue(self.pump(lambda: bool(reported) and not panel_module._RUNNING, 30),
                            "the task did not end")
            for _ in range(20):
                app.processEvents()
        self.assertEqual(self.errors, [])

    def test_a_panel_that_was_shut_down_no_longer_follows_the_project(self):
        """plugin.unload() shuts the panel down, deletes it later and removes the
        Processing provider at once. A layer removed in between must not reach
        the field that follows the polygon layer (Class from polygons): that
        field would read its algorithm's deleted provider and end QGIS."""
        layers = []
        for name in ("result_a", "result_b"):
            layer = QgsVectorLayer("Polygon?crs=EPSG:32631&field=cls:integer", name, "memory")
            feature = QgsFeature(layer.fields())
            feature.setGeometry(QgsGeometry.fromWkt("POLYGON((0 0,10 0,10 10,0 10,0 0))"))
            feature.setAttributes([6])
            layer.dataProvider().addFeatures([feature])
            QgsProject.instance().addMapLayer(layer)
            layers.append(layer)
        first, second = layers
        dock = panel_module.ToolDock(self.iface, "aeriallidar:classfrompolygons",
                                     "Class from polygons", "Summary",
                                     icons.tool_icon("polygon_class"), self.iface.window)
        self.iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        dock.show()
        try:
            seen = []
            dock.wrappers["POLYGONS"].widgetValueHasChanged.connect(
                lambda *_args: seen.append(1))
            dock.set_value("POLYGONS", second.id())
            dock.set_value("POLYGONS", first.id())
            app.processEvents()
            self.assertTrue(seen, "the form follows the chosen layer while the panel lives")
            dock.shutdown()
            del seen[:]
            QgsProject.instance().removeMapLayer(first.id())   # the list moves to result_b
            app.processEvents()
            self.assertEqual(seen, [])
            self.assertTrue(all(w.signalsBlocked() for w in dock.wrappers.values()))
            self.assertEqual(self.errors, [])
        finally:
            self.iface.window.removeDockWidget(dock)
            dock.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            qgis_layers.settle()
            QgsProject.instance().removeAllMapLayers()

    def test_a_task_qgis_does_not_take_leaves_the_panel_idle(self):
        """The task manager refuses the task: nothing runs, so the panel is
        not left on 'Running...' with its Run button greyed out."""
        algorithm_class = algorithm_module.BuildingFootprintsAlgorithm

        class Refusing:
            def addTask(self, task, *args):  # noqa: N802
                return 0
        ran = []

        def work(algorithm, parameters, context, feedback):
            ran.append(1)
            return {}
        dock = self.make_dock()
        try:
            with patch.object(algorithm_class, "checkParameterValues", lambda *args: (True, "")), \
                    patch.object(algorithm_class, "processAlgorithm", work):
                with patch.object(panel_module.QgsApplication, "taskManager", return_value=Refusing()):
                    dock._run()
                self.assertIsNone(dock._task)
                self.assertTrue(dock.run_button.isEnabled())
                self.assertFalse(dock.cancel_button.isEnabled())
                self.assertTrue(dock.progress.isHidden())
                self.assertIn("QGIS did not accept the task", dock.status.text())
                self.assertIn("Nothing was run", dock.status.text())
                self.assertIn("#c62828", dock.status.styleSheet())
                self.assertEqual(len(panel_module._RUNNING), 0)
                args, kwargs = self.iface.bar.pushed[-1]
                self.assertEqual(args[0], "Building footprints")
                self.assertIn("QGIS did not accept the task", args[1])
                self.assertEqual(ran, [])
                # The next click runs.
                dock._run()
                self.assertIsNotNone(dock._task)
                self.assertTrue(self.pump(lambda: dock._task is None, 60), "the run did not end")
                self.assertEqual(ran, [1])
                self.assertTrue(dock.run_button.isEnabled())
            self.assertEqual(self.errors, [])
        finally:
            dock.shutdown()
            dock.deleteLater()


class Delivery:
    """A small delivery of Building footprints: ``self.delivery``, a GeoPackage."""

    TITLES = {"rejected_groups": "tile: no building here (check)", "review_queue": "tile: review worklist",
              "roof_outline": "tile: roof outline", "wall_footprint": "tile: wall footprint"}

    def write(self, layers):
        """A delivery with one building in each of ``layers``."""
        for index, name in enumerate(layers):
            memory = QgsVectorLayer("Polygon?crs=EPSG:31370&field=id:integer&field=review:integer",
                                    name, "memory")
            feature = QgsFeature(memory.fields())
            feature.setAttributes([1, 0])
            feature.setGeometry(QgsGeometry.fromWkt("POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))"))
            memory.dataProvider().addFeatures([feature])
            options = QgsVectorFileWriter.SaveVectorOptions()
            options.driverName = "GPKG"
            options.layerName = name
            if index:
                options.actionOnExistingFile = QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteLayer
            result = QgsVectorFileWriter.writeAsVectorFormatV3(
                memory, str(self.delivery), QgsCoordinateTransformContext(), options)
            self.assertEqual(result[0], QgsVectorFileWriter.WriterError.NoError, result)


class ResultLoadedWithoutLogNoise(Delivery, unittest.TestCase):
    """The report and the loading of a delivery ask OGR only for layers the file has."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="alc_tool_load_"))
        self.delivery = self.folder / "tile_delivery.gpkg"
        self.logged = []
        self.listen = lambda message, tag, *more: self.logged.append((tag, message))
        # The signal of this QGIS (QGIS 4 has another one than QGIS 3).
        self.signal = module("utils.logger").message_log_signal()
        self.signal.connect(self.listen)

    def tearDown(self):
        self.signal.disconnect(self.listen)
        qgis_layers.clear_project()

    def report_and_load(self, parameters=None):
        """The end of a run, as processAlgorithm and then QGIS do it: the
        report, then every layer registered for loading is opened and added
        to the project. Returns the log of the run and the layers loaded."""
        algorithm = QgsApplication.processingRegistry().createAlgorithmById(ALG)
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        feedback = QgsProcessingFeedback()
        result = algorithm._report(self.delivery, "tile", {"n_buildings": 1, "ground_supported": True},
                                   self.folder, parameters or {"LOAD_AS_LAYER": True}, context,
                                   feedback)
        self.assertEqual(result[algorithm.GEOPACKAGE], str(self.delivery))
        # The outputs of 1.4.2, whatever is loaded.
        self.assertEqual(sorted(result), sorted(
            ["WALL", "ROOF", "GEOPACKAGE", "OUTPUT", "BUILDINGS", "TO_REVIEW"]))
        loaded = {}
        self.groups = set()
        for uri, details in context.layersToLoadOnCompletion().items():
            layer = QgsProcessingUtils.mapLayerFromString(uri, context)
            self.assertIsNotNone(layer, uri)
            self.assertTrue(layer.isValid(), uri)
            loaded[uri.split("|layername=")[1]] = (details.name, layer.featureCount())
            self.groups.add(getattr(details, "groupName", None))
            QgsProject.instance().addMapLayer(context.takeResultLayer(layer.id()))
        for _ in range(20):
            app.processEvents()
        return feedback.textLog(), loaded

    def test_the_load_ticks_choose_the_layers_and_one_group_holds_them(self):
        present = ["roof_outline", "wall_footprint", "review_queue", "rejected_groups"]
        self.write(present)
        # 1.4.2's parameters alone: the four layers, as in 1.4.2.
        _log, loaded = self.report_and_load({"LOAD_AS_LAYER": True})
        self.assertEqual(sorted(loaded), sorted(present))
        if hasattr(QgsProcessingContext.LayerDetails("x", QgsProject.instance(), "x"),
                   "groupName"):
            self.assertEqual(self.groups, {"tile: building footprints"})
        qgis_layers.clear_project()
        _log, loaded = self.report_and_load({"LOAD_AS_LAYER": True, "LOAD_ROOF": False,
                                             "LOAD_REVIEW": False})
        self.assertEqual(sorted(loaded), ["wall_footprint"])
        qgis_layers.clear_project()
        _log, loaded = self.report_and_load({"LOAD_AS_LAYER": True, "LOAD_WALL": False,
                                             "LOAD_ROOF": False})
        self.assertEqual(sorted(loaded), ["rejected_groups", "review_queue"])

    def test_the_footprint_parameters_of_142_are_unchanged(self):
        """Names, types and defaults of 1.4.2 (only SHAPEFILES left Advanced);
        the new parameters load what 1.4.2 loaded and write no other file."""
        algorithm = QgsApplication.processingRegistry().algorithmById(ALG)
        of_142 = {"INPUT": ("file", None), "TILES": ("multilayer", None),
                  "CLASSIFICATION": ("enum", 0), "OUTPUT": ("folderDestination", None),
                  "AUDIT": ("boolean", True), "LOAD_AS_LAYER": ("boolean", True),
                  "WORKERS": ("number", 0), "CORE": ("extent", None), "CRS": ("crs", None),
                  "CRS_OVERRIDE": ("boolean", False), "PARAMS": ("file", None),
                  "SHAPEFILES": ("boolean", False)}
        for name, (kind, default) in of_142.items():
            definition = algorithm.parameterDefinition(name)
            self.assertIsNotNone(definition, name)
            self.assertEqual(definition.type(), kind, name)
            if default is not None:
                self.assertEqual(definition.defaultValue(), default, name)
        advanced = algorithm_module._FLAG_ADVANCED
        self.assertFalse(algorithm.parameterDefinition("SHAPEFILES").flags() & advanced)
        for name in ("WORKERS", "CORE", "CRS", "CRS_OVERRIDE", "PARAMS"):
            self.assertTrue(algorithm.parameterDefinition(name).flags() & advanced, name)
        for name, default in (("LOAD_WALL", True), ("LOAD_ROOF", True), ("LOAD_REVIEW", True),
                              ("LOAD_CLASSIFIED", False)):
            definition = algorithm.parameterDefinition(name)
            self.assertEqual((definition.type(), definition.defaultValue()),
                             ("boolean", default), name)
        self.assertEqual(sorted(output.name() for output in algorithm.outputDefinitions()),
                         sorted(["WALL", "ROOF", "GEOPACKAGE", "BUILDINGS", "TO_REVIEW",
                                 "OUTPUT"]))

    def from_ogr(self):
        return [entry for entry in self.logged if entry[0] == "OGR"]

    def test_a_delivery_without_rejected_groups_writes_nothing_in_the_log(self):
        present = ["roof_outline", "wall_footprint", "review_queue"]
        self.write(present)
        self.assertEqual(sorted(algorithm_module._layer_names(self.delivery)), sorted(present))
        log, loaded = self.report_and_load()
        self.assertEqual(self.from_ogr(), [])
        self.assertIn("groups of building points without a building: 0 ", log)
        # What is loaded is what the file has, under the same names as before.
        self.assertEqual(loaded, {name: (self.TITLES[name], 1) for name in present})
        self.assertEqual(len(QgsProject.instance().mapLayers()), 3)

    def test_a_delivery_with_rejected_groups_counts_and_loads_them(self):
        present = ["roof_outline", "wall_footprint", "rejected_groups", "review_queue"]
        self.write(present)
        log, loaded = self.report_and_load()
        self.assertEqual(self.from_ogr(), [])
        self.assertIn("groups of building points without a building: 1 ", log)
        self.assertEqual(loaded, {name: (self.TITLES[name], 1) for name in present})
        self.assertEqual(len(QgsProject.instance().mapLayers()), 4)

    def test_asking_ogr_for_a_layer_that_is_not_there_is_what_wrote_the_message(self):
        """What the report did before: the message this check looks for is
        the one QGIS writes, under this tag, in this build."""
        self.write(["roof_outline", "wall_footprint"])
        layer = QgsVectorLayer(f"{self.delivery}|layername=rejected_groups", "rejected", "ogr")
        self.assertFalse(layer.isValid())
        self.assertEqual(len(self.from_ogr()), 1, self.logged)
        self.assertIn("Cannot find layer rejected_groups", self.from_ogr()[0][1])


class ResultsReachTheProject(Delivery, unittest.TestCase):
    """The layers of a finished run are in the project, whichever function this
    QGIS has for it: up to 4.2 one of the Processing plugin, from 4.4 on one of
    the Processing registry. The panels of 1.7.0 loaded nothing in 4.4."""

    # From the top of the group, as the tool asks for it.
    TREE = [("tile: building footprints", [
        ("tile: wall footprint", "RuleRenderer"), ("tile: roof outline", "singleSymbol"),
        ("tile: review worklist", "singleSymbol"),
        ("tile: no building here (check)", "singleSymbol")])]

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="alc_tool_results_"))
        self.delivery = self.folder / "tile_delivery.gpkg"
        self.write(["roof_outline", "wall_footprint", "review_queue", "rejected_groups"])
        qgis_layers.clear_project()

    def tearDown(self):
        qgis_layers.clear_project()

    def finished(self):
        """What a run of the tool leaves: the algorithm, its context, its feedback."""
        algorithm = QgsApplication.processingRegistry().createAlgorithmById(ALG)
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        feedback = QgsProcessingFeedback()
        algorithm._report(self.delivery, "tile", {"n_buildings": 1, "ground_supported": True},
                          self.folder, {"LOAD_AS_LAYER": True}, context, feedback)
        return algorithm, context, feedback

    @staticmethod
    def tree():
        """The layer list of the project from the top: groups, and the name and style of
        each layer in them."""
        return [(node.name(), [(child.name(), child.layer().renderer().type())
                               for child in node.children()])
                for node in QgsProject.instance().layerTreeRoot().children()]

    @staticmethod
    def another_qgis(registry):
        """A QGIS without the function of the Processing plugin, and with ``registry`` as
        its Processing registry."""
        hidden = patch.dict(sys.modules, {"processing.gui.Postprocessing": None})
        other = patch.object(results_module, "QgsApplication",
                             types.SimpleNamespace(processingRegistry=lambda: registry))
        return hidden, other

    def load(self, registry=None, run=None):
        algorithm, context, feedback = run or self.finished()
        if registry is None:
            loaded = results_module.load_results(algorithm, context, {}, feedback)
        else:
            hidden, other = self.another_qgis(registry)
            with hidden, other:
                loaded = results_module.load_results(algorithm, context, {}, feedback)
        app.processEvents()
        return loaded, feedback.textLog()

    def test_a_panel_run_puts_its_layers_into_the_project(self):
        delivery, folder = self.delivery, self.folder

        def work(algorithm, parameters, context, feedback):
            return algorithm._report(delivery, "tile", {"n_buildings": 1, "ground_supported": True},
                                     folder, {"LOAD_AS_LAYER": True}, context, feedback)
        iface = Interface()
        iface.window.resize(1600, 1000)
        iface.window.show()
        dock = panel_module.ToolDock(iface, ALG, "Building footprints", "Summary",
                                     icons.tool_icon("footprints"), iface.window)
        try:
            iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            dock.show()
            dock.set_value("OUTPUT", str(folder / "out"))
            algorithm_class = algorithm_module.BuildingFootprintsAlgorithm
            with patch.object(algorithm_class, "checkParameterValues", lambda *args: (True, "")), \
                    patch.object(algorithm_class, "processAlgorithm", work):
                dock._run()
                self.assertTrue(UnloadAndRefusedTask.pump(lambda: dock._task is None, 60),
                                "the run did not end")
            self.assertEqual(self.tree(), self.TREE, dock.status.text())
            self.assertTrue(dock.status.text().startswith("Finished in"), dock.status.text())
            self.assertNotIn("warning", dock.status.text())
            self.assertEqual([args[1] for args, _more in iface.bar.pushed], ["Finished."])
        finally:
            dock.shutdown()
            dock.deleteLater()
            iface.close()

    def test_with_the_stable_interface_alone_the_project_looks_the_same(self):
        """For a later QGIS in which neither function can be called."""
        self.assertIs(self.load()[0], True)
        self.assertEqual(self.tree(), self.TREE)
        qgis_layers.clear_project()

        class Called:
            """The function is there, and called in another way."""

            def handleAlgorithmResults(self, results):  # noqa: N802
                raise AssertionError("not with one argument")
        for registry in (types.SimpleNamespace(), Called()):
            self.assertIs(self.load(registry)[0], True)
            self.assertEqual(self.tree(), self.TREE)
            qgis_layers.clear_project()
        # A second result of the same name goes into the same group, on top of the first;
        # the layers of a file that are in the project already are not loaded again.
        (name, layers), = self.TREE
        first = self.delivery
        second = first.with_name("second_delivery.gpkg")
        for registry in (None, types.SimpleNamespace()):
            self.delivery = first
            self.load(registry)
            self.load(registry)
            self.assertEqual(self.tree(), self.TREE)
            self.delivery = second
            if registry is None:
                self.write(["roof_outline", "wall_footprint", "review_queue", "rejected_groups"])
            self.load(registry)
            self.assertEqual(self.tree(), [(name, layers + layers)])
            top = QgsProject.instance().layerTreeRoot().children()[0].children()[0].layer()
            self.assertIn("second_delivery", top.source())
            qgis_layers.clear_project()

    def test_the_registry_gets_its_arguments_in_its_order(self):
        asked = []

        class Registry:
            answer = True

            def handleAlgorithmResults(self, algorithm, context, parameters, feedback=None):  # noqa: N802
                asked.append((algorithm, context, parameters, feedback))
                return self.answer
        run, registry = self.finished(), Registry()
        self.assertIs(self.load(registry, run)[0], True)
        algorithm, context, feedback = run
        self.assertEqual(len(asked), 1)
        self.assertIs(asked[0][0], algorithm)
        self.assertIs(asked[0][1], context)
        self.assertEqual(asked[0][2], {})
        self.assertIs(asked[0][3], feedback)
        registry.answer = False
        self.assertIs(self.load(registry, run)[0], False)

    def test_a_layer_that_cannot_be_loaded_is_named_and_the_others_are_there(self):
        for registry in (None, types.SimpleNamespace()):
            run = self.finished()
            context = run[1]
            source = f"{self.folder / 'gone.gpkg'}|layername=gone"
            context.addLayerToLoadOnCompletion(source, QgsProcessingContext.LayerDetails(
                "gone", QgsProject.instance(), "WALL"))
            loaded, log = self.load(registry, run)
            self.assertIs(loaded, False)
            self.assertIn("gone.gpkg", log)
            self.assertEqual(self.tree(), self.TREE)
            qgis_layers.clear_project()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LongRefusal)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(UnloadAndRefusedTask))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ResultLoadedWithoutLogNoise))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ResultsReachTheProject))
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave QGIS as QGIS itself does before ending the process: without
    # exitQgis(), QGIS 4 offscreen crashes in os._exit (also with 1.4.2),
    # and the crash would hide behind exit code 0.
    from qgis.core import QgsApplication as _Application
    if _Application.instance() is not None:
        _Application.exitQgis()
    os._exit(code)
