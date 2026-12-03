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
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import QgsApplication, QgsProcessingException  # noqa: E402

app = QgsApplication([], True)
app.initQgis()

import importlib  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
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


class LongRefusal(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="alc_tool_panel_"))
        self.message = str(algorithm_module.in_use_refusal(self.folder / "tile_sw_mosaic.gpkg"))
        self.assertGreater(len(self.message), 250)
        self.iface = Interface()
        self.iface.window.resize(1600, 1000)
        self.iface.window.show()

    def tearDown(self):
        self.iface.window.close()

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
        self.iface.window.close()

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


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LongRefusal)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(UnloadAndRefusedTask))
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Not app.exitQgis(): tearing QGIS down after Processing ran crashes
    # some builds at exit, which would turn a passed run into a failure.
    os._exit(code)
