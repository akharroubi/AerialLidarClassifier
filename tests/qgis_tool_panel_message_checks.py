"""A long refusal of a tool run is shown in full, in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_tool_panel_message_checks.py

The Building footprints panel runs its real algorithm through Processing as
a background task; only the work of the algorithm is replaced by the refusal
it gives when the earlier result is loaded in QGIS (in_use_refusal, the
message of the windows checker's seq4_5_again_refused). Nothing is
extracted, so the tools environment is not needed.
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
from qgis.PyQt.QtCore import Qt  # noqa: E402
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


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LongRefusal)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Not app.exitQgis(): tearing QGIS down after Processing ran crashes
    # some builds at exit, which would turn a passed run into a failure.
    os._exit(code)
