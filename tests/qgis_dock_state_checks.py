"""State of the panels across theme changes and runs.

- Icons follow a theme change made while QGIS runs: toolbar and menu
  buttons, the header of the classification panel and of the tool panels.
- During a run the controls the task was started with are greyed out, the
  status line names the engine of the running task, and everything comes
  back exactly when the run ends (completed, cancelled, failed, not started).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4); no network, GPU, or live settings needed. The task is a stand-in
that records its arguments: nothing is classified.
"""
import os
import sys
from pathlib import Path

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ.setdefault('ALC_LICENCE_STATE', str(Path(__file__).resolve().parent / '_no_licence' / 'licence.json'))
from qgis.core import QgsApplication  # noqa: E402
app = QgsApplication([], True)
app.initQgis()

import collections  # noqa: E402
import contextlib  # noqa: E402
import importlib  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest.mock import patch  # noqa: E402

from qgis.PyQt.QtCore import QObject, QSize, Qt, pyqtSignal  # noqa: E402
from qgis.PyQt.QtGui import QColor, QIcon, QPalette, QPixmap  # noqa: E402
from qgis.PyQt.QtWidgets import (  # noqa: E402
    QMainWindow, QProxyStyle, QStyle, QStyleFactory, QToolBar, QToolButton)
from qgis.gui import QgsMapCanvas, QgsMessageBar  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


def module(name):
    return importlib.import_module(ROOT.name + '.' + name)


icons = module('gui.icons')
panel_module = module('gui.main_panel')
plugin_module = module('plugin')
registry = module('core.registry')
readiness = module('utils.backend_readiness')
tasks = module('workers.classifier_task')

LIGHT_INK = icons._INK.lower()
DARK_INK = icons._INK_ON_DARK.lower()


def _set_window_colour(colour):
    palette = QPalette(app.palette())
    palette.setColor(QPalette.ColorRole.Window, QColor(colour))
    app.setPalette(palette)
    app.processEvents()


def _ink_of_pixmap(pixmap):
    """Most frequent opaque colour of a picture: the ink it is drawn in."""
    image = pixmap.toImage()
    counts = collections.Counter()
    for y in range(image.height()):
        for x in range(image.width()):
            colour = QColor(image.pixelColor(x, y))
            if colour.alpha() >= 250:
                counts[colour.name()] += 1
    return counts.most_common(1)[0][0] if counts else None


def _ink_of(icon):
    return _ink_of_pixmap(icon.pixmap(48, 48))


class Settings:
    """Never the user's QGIS settings."""
    store = {}

    def value(self, key, default=None, **kwargs):
        return self.store.get(key, default)

    def setValue(self, key, value):  # noqa: N802
        self.store[key] = value

    def remove(self, key):
        self.store.pop(key, None)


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

    def addToolBar(self, name):  # noqa: N802
        toolbar = QToolBar(name, self.window)
        self.window.addToolBar(toolbar)
        return toolbar

    def addPluginToMenu(self, *_args):  # noqa: N802
        pass

    def removePluginMenu(self, *_args):  # noqa: N802
        pass

    def addDockWidget(self, area, dock):  # noqa: N802
        self.window.addDockWidget(area, dock)

    def removeDockWidget(self, dock):  # noqa: N802
        self.window.removeDockWidget(dock)


class FakeTask(QObject):
    """Records the arguments of ClassificationTask; runs nothing."""
    progressChanged = pyqtSignal(float)
    taskCompleted = pyqtSignal()
    taskTerminated = pyqtSignal()
    log_message = pyqtSignal(str)
    made = []

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.kwargs = args, kwargs
        self.model_id, self.device = args[3], args[4]
        self.output_files = []
        self.error_message = ''
        self.notices = []
        self.unit_warnings = []
        self.status_text = ''
        self.current_file_name = ''
        self._cancelled = False
        FakeTask.made.append(self)

    def cancel(self):
        self._cancelled = True

    def isCanceled(self):  # noqa: N802
        return self._cancelled


class FakeManager:
    def addTask(self, task):  # noqa: N802
        return 1


class IconsFollowTheTheme(unittest.TestCase):
    """R2-005: icons already handed out are drawn again in the new ink."""

    def setUp(self):
        _set_window_colour('#f0f0f0')
        self.assertEqual(icons.ink().lower(), LIGHT_INK)

    def tearDown(self):
        _set_window_colour('#f0f0f0')

    def test_plugin_buttons_and_panel_headers_follow_a_live_palette_change(self):
        iface = Interface()
        plugin = plugin_module.AerialLidarClassifierPlugin(iface)
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
        stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
        stack.enter_context(patch.object(panel_module.ModelManager, 'is_model_available', return_value=True))
        with stack:
            plugin.initGui()
            try:
                plugin._deps_available = True
                plugin.open_classifier('airborne')
                tool_dock = plugin._create_tool_dock('footprints')
                actions = list(plugin.classifier_actions.values()) + list(plugin.tool_actions.values())
                self.assertEqual(len(actions), len(registry.CLASSIFIERS) + len(plugin_module.TOOLS))

                # The header picture of the tool panel: the 22 px label next
                # to the title (other labels of the panel may show pictures).
                header = [label for label in tool_dock.widget().findChildren(panel_module.QLabel)
                          if label.width() == 22 and label.height() == 22
                          and label.pixmap() is not None and not label.pixmap().isNull()]
                self.assertEqual(len(header), 1)

                def inks():
                    return ([_ink_of(action.icon()) for action in actions]
                            + [_ink_of_pixmap(plugin.dock.classifier_icon_label.pixmap()),
                               _ink_of_pixmap(header[0].pixmap())])

                self.assertEqual(set(inks()), {LIGHT_INK})
                _set_window_colour('#202020')
                self.assertEqual(icons.ink().lower(), DARK_INK)
                self.assertEqual(set(inks()), {DARK_INK})
                # The hidden panel follows too, and the way back to light.
                plugin.dock.hide()
                _set_window_colour('#f0f0f0')
                self.assertEqual(set(inks()), {LIGHT_INK})
                # The padlock of a locked classifier is kept.
                locked = [c for c in registry.CLASSIFIERS if c.locked]
                for classifier in locked:
                    icon = plugin.classifier_actions[classifier.id].icon()
                    self.assertEqual(icon.cacheKey(), icons.classifier_icon(classifier).cacheKey())
            finally:
                plugin.unload()
        self.assertIsNone(plugin._palette_watcher)

    def test_panel_header_follows_the_application_ink_when_the_panel_keeps_its_own_palette(self):
        """QGIS 3, windows checker seq5b: with a UI theme style sheet the
        classification panel keeps a palette of its own, so a new application
        palette reaches the toolbar icons and not the panel. Its header must
        still take the ink of the toolbar icons (plugin._refresh_icons)."""
        iface = Interface()
        iface.window.resize(1200, 800)
        iface.window.show()
        plugin = plugin_module.AerialLidarClassifierPlugin(iface)
        Settings.store = {}
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
        stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
        stack.enter_context(patch.object(panel_module.ModelManager, 'is_model_available', return_value=True))
        with stack:
            plugin.initGui()
            try:
                plugin._deps_available = True
                plugin.open_classifier('airborne')
                dock = plugin.dock
                airborne = plugin.classifier_actions['airborne']

                def toolbar_and_header():
                    app.processEvents()
                    return (_ink_of(airborne.icon()),
                            _ink_of_pixmap(dock.classifier_icon_label.pixmap()))

                self.assertEqual(toolbar_and_header(), (LIGHT_INK, LIGHT_INK))
                # The panel keeps a dark palette of its own (Night Mapping's
                # style sheet): the application palette no longer reaches it.
                own = QPalette(app.palette())
                own.setColor(QPalette.ColorRole.Window, QColor('#323232'))
                dock.setPalette(own)
                app.processEvents()
                for window, ink in (('#535353', DARK_INK), ('#f0f0f0', LIGHT_INK),
                                    ('#202020', DARK_INK), ('#efefef', LIGHT_INK)):
                    _set_window_colour(window)
                    self.assertEqual(icons.ink().lower(), ink)
                    self.assertEqual(toolbar_and_header(), (ink, ink), window)
            finally:
                plugin.unload()
                iface.window.close()

    def test_the_watcher_speaks_only_when_the_ink_changes(self):
        watcher = icons.PaletteWatcher()
        heard = []
        watcher.ink_changed.connect(heard.append)
        _set_window_colour('#eeeeee')          # another light colour: same ink
        self.assertEqual(heard, [])
        _set_window_colour('#101010')
        self.assertEqual([ink.lower() for ink in heard], [DARK_INK])
        self.assertFalse(watcher.isVisible())
        watcher.deleteLater()


class UpgradeKeepsTheAirborneField(unittest.TestCase):
    """The upgrade checker's probe135/probe140: a 1.3.5 user switched from
    Mobile mapping to Airborne and quit. 1.3.5 saved the classifier at the
    switch and the field only when the panel closed, so the settings hold
    classifier_id=airborne, field_name=classification and the user's own
    airborne_field_name. The panel opens on Airborne with that name, and
    closing it (shutdown at unload) keeps it."""

    PREFIX = panel_module.SETTINGS_PREFIX

    def setUp(self):
        Settings.store = {f'{self.PREFIX}/{key}': value for key, value in (
            ('classifier_id', 'airborne'), ('field_name', 'classification'),
            ('airborne_field_name', 'ai_class'), ('settings_version', 3), ('suffix', '_cls'))}
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
        self.stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
        self.stack.enter_context(patch.object(panel_module.ModelManager, 'is_model_available', return_value=True))

    def tearDown(self):
        self.stack.close()
        Settings.store = {}

    def saved(self, key):
        return Settings.store.get(f'{self.PREFIX}/{key}')

    def test_plugin_opens_on_airborne_with_the_saved_airborne_field(self):
        iface = Interface()
        plugin = plugin_module.AerialLidarClassifierPlugin(iface)
        plugin.initGui()
        try:
            plugin._deps_available = True
            plugin.open_classifier(None)               # the last classifier used
            dock = plugin.dock
            self.assertEqual(dock.classifier_id, 'airborne')
            self.assertEqual(dock.field_edit.text(), 'ai_class')
            self.assertEqual(dock._airborne_field_name, 'ai_class')
        finally:
            plugin.unload()
        self.assertEqual(self.saved('field_name'), 'ai_class')
        self.assertEqual(self.saved('airborne_field_name'), 'ai_class')

    def test_switches_after_the_upgrade_keep_the_name(self):
        panel = panel_module.ClassifierDockWidget(Interface(), None)
        try:
            self.assertEqual(panel.field_edit.text(), 'ai_class')
            mls = registry.get_classifier('mobile_mapping')
            if not mls.locked:
                self.assertTrue(panel.set_classifier('mobile_mapping'))
                self.assertEqual(panel.field_edit.text(), 'classification')
                self.assertTrue(panel.set_classifier('airborne'))
                self.assertEqual(panel.field_edit.text(), 'ai_class')
            panel.field_edit.setText('my_field')       # typed on Airborne
            self.assertEqual(panel._airborne_field_name, 'my_field')
        finally:
            panel.shutdown()
            panel.deleteLater()
        self.assertEqual(self.saved('field_name'), 'my_field')
        self.assertEqual(self.saved('airborne_field_name'), 'my_field')

    def test_a_panel_opening_on_an_engine_with_its_own_codes_keeps_the_name(self):
        Settings.store[f'{self.PREFIX}/classifier_id'] = 'mobile_mapping'
        panel = panel_module.ClassifierDockWidget(Interface(), None)
        try:
            self.assertEqual(panel.classifier_id, 'mobile_mapping')
            self.assertTrue(panel.set_classifier('airborne'))
            self.assertEqual(panel.field_edit.text(), 'ai_class')
        finally:
            panel.shutdown()
            panel.deleteLater()
        self.assertEqual(self.saved('airborne_field_name'), 'ai_class')

    def test_settings_older_than_the_airborne_name_keep_field_name(self):
        """Before airborne_field_name existed, field_name was the Airborne field."""
        del Settings.store[f'{self.PREFIX}/airborne_field_name']
        Settings.store[f'{self.PREFIX}/field_name'] = 'old_field'
        panel = panel_module.ClassifierDockWidget(Interface(), None)
        try:
            self.assertEqual(panel.field_edit.text(), 'old_field')
        finally:
            panel.shutdown()
            panel.deleteLater()
        self.assertEqual(self.saved('airborne_field_name'), 'old_field')


class LongFileNames(unittest.TestCase):
    def test_the_tiles_of_a_survey_are_told_apart_in_the_list(self):
        shorten = module("utils.helpers").shorten_file_name
        names = [f"USGS_LPC_CA_SanFrancisco_B23_10SEG00{number}{end}.laz"
                 for number in (45, 46) for end in ("", "_classified")]
        shown = [shorten(name) for name in names]
        self.assertEqual(len(set(shown)), 4, shown)
        self.assertEqual({len(text) for text in shown}, {40}, shown)
        self.assertEqual([text.endswith("_classified.laz") for text in shown], [False, True, False, True])
        self.assertTrue(all(text.startswith("USGS_LPC") for text in shown), shown)
        self.assertEqual(shorten("tile.las"), "tile.las")


class PanelCase(unittest.TestCase):
    """A classification panel with stand-ins for QGIS, settings, task and GPU."""

    def setUp(self):
        FakeTask.made.clear()
        Settings.store = {}
        self.folder = tempfile.TemporaryDirectory()
        self.stack = contextlib.ExitStack()
        readiness.litept_dependency_status.cache_clear()
        self.stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
        self.stack.enter_context(patch.object(readiness, 'litept_dependency_status', return_value=(True, '')))
        self.stack.enter_context(patch.object(panel_module.ModelManager, 'is_model_available', return_value=True))
        self.stack.enter_context(patch.object(tasks, 'ClassificationTask', FakeTask))
        self.stack.enter_context(patch.object(panel_module.QgsApplication, 'taskManager',
                                              return_value=FakeManager()))
        self.iface = Interface()

    def tearDown(self):
        self.stack.close()
        readiness.litept_dependency_status.cache_clear()
        self.folder.cleanup()

    def panel(self, gpu=True, classifier='airborne', tiles=False):
        info = ({'available': True, 'backend': 'cuda', 'mem': 24.0, 'name': 'NVIDIA Test GPU'}
                if gpu else {'available': False, 'reason': 'no_gpu'})
        with patch.object(panel_module, 'get_gpu_info', return_value=info):
            panel = panel_module.ClassifierDockWidget(self.iface, self.iface.window)
        self.addCleanup(self._close, panel)
        self.assertTrue(panel.set_classifier(classifier))
        if gpu:
            panel.gpu_check.setChecked(True)
        panel.tile_check.setChecked(tiles)
        panel.files = [Path(self.folder.name) / 'tile.las']
        panel.output_widget.setFilePath(self.folder.name)
        panel._update_run_button()
        return panel

    @staticmethod
    def _close(panel):
        panel.task = None
        panel._running = False
        panel.close()
        panel.deleteLater()

class RunState(PanelCase):
    """R2-006: the run's controls are frozen and the status names its engine."""

    @staticmethod
    def run_controls(panel):
        return {
            'gpu': panel.gpu_check, 'folder': panel.output_widget, 'suffix': panel.suffix_edit,
            'field': panel.field_edit, 'codes': panel.mms_codes_btn, 'tiles': panel.tile_check,
            'tile_auto': panel.tile_auto_check, 'tile_size': panel.tile_size_spin,
            'tile_buffer': panel.tile_buffer_spin, 'units': panel.units_combo,
            'load_result': panel.load_result_check, 'import': panel.import_btn,
            # Saved the moment it changes: a run under way must not see another value.
            'allocator': panel.allocator_combo,
        }

    def enabled(self, panel):
        return {name: widget.isEnabled() for name, widget in self.run_controls(panel).items()}

    def start(self, panel):
        before = self.enabled(panel)
        self.assertTrue(panel.run_btn.isEnabled(), panel.current_file_label.text())
        panel._run()
        self.assertTrue(panel._running)
        task = FakeTask.made[-1]
        self.assertIs(panel.task, task)
        during = self.enabled(panel)
        self.assertFalse(any(during.values()), during)
        self.assertFalse(panel.run_btn.isEnabled())
        self.assertTrue(panel.cancel_btn.isEnabled())
        return task, before

    def assert_idle_again(self, panel, before):
        self.assertFalse(panel._running)
        self.assertEqual(self.enabled(panel), before)
        self.assertFalse(panel.cancel_btn.isEnabled())
        self.assertNotIn('Running', panel.model_label.text())

    def test_status_names_the_running_engine_when_the_gpu_box_changes(self):
        panel = self.panel()
        task, before = self.start(panel)
        self.assertEqual((task.model_id, task.device), (registry.LITEPT_L_DALES.id, 'cuda'))
        self.assertIn(registry.LITEPT_L_DALES.engine_name, panel.model_label.text())
        self.assertIn('CUDA', panel.model_label.text())
        # The box is greyed out; a change made anyway (a script) is not shown
        # as the engine of the run in progress.
        panel.gpu_check.setChecked(False)
        self.assertIn(registry.LITEPT_L_DALES.engine_name, panel.model_label.text())
        self.assertNotIn(registry.SEGFORMER3D_URBANFILTERING.engine_name, panel.model_label.text())
        panel.gpu_check.setChecked(True)
        task.taskCompleted.emit()
        self.assert_idle_again(panel, before)
        self.assertEqual(before['gpu'], True)

    def test_run_then_cancel(self):
        panel = self.panel(tiles=True)
        task, before = self.start(panel)
        panel._cancel()
        self.assertTrue(task.isCanceled())
        self.assertTrue(panel._running)                # until the task says it ended
        self.assertFalse(any(self.enabled(panel).values()))
        task.taskTerminated.emit()
        self.assert_idle_again(panel, before)
        self.assertTrue(before['tile_auto'] and not before['tile_size'])  # auto-size on
        self.assertIn('Cancelled', panel.current_file_label.text())

    def test_run_then_fail(self):
        panel = self.panel()
        task, before = self.start(panel)
        task.error_message = 'CUDA out of memory'
        task.taskTerminated.emit()
        self.assert_idle_again(panel, before)
        self.assertIn('Error', panel.current_file_label.text())
        self.assertTrue(panel.log_btn.isChecked())

    def test_two_runs_in_a_row(self):
        panel = self.panel(gpu=False)
        first, before = self.start(panel)
        self.assertEqual(first.device, 'cpu')
        self.assertIn(registry.SEGFORMER3D_URBANFILTERING.engine_name, panel.model_label.text())
        self.assertIn('CPU', panel.model_label.text())
        first.taskCompleted.emit()
        self.assert_idle_again(panel, before)
        self.assertFalse(before['gpu'])                # no GPU: stays greyed out
        self.assertFalse(before['tile_auto'] or before['tile_size'] or before['tile_buffer'])
        second, again = self.start(panel)
        self.assertIsNot(first, second)
        self.assertEqual(again, before)
        # A late signal of the first run changes nothing.
        first.taskCompleted.disconnect()
        second.taskTerminated.emit()
        self.assert_idle_again(panel, before)

    def test_task_that_cannot_start_gives_the_panel_back(self):
        panel = self.panel()
        before = self.enabled(panel)

        def refuse(*args, **kwargs):
            raise ValueError('refused for the test')
        with patch.object(tasks, 'ClassificationTask', refuse):
            panel._run()
        self.assert_idle_again(panel, before)
        self.assertTrue(panel.run_btn.isEnabled())
        self.assertIsNone(panel.task)

    def test_engine_with_its_own_codes_keeps_the_field_fixed(self):
        mls = registry.get_classifier('mobile_mapping')
        if mls.locked:
            self.skipTest('Mobile mapping is locked in this version')
        panel = self.panel(classifier='mobile_mapping')
        self.assertFalse(panel.field_edit.isEnabled())     # 'classification' only
        task, before = self.start(panel)
        self.assertFalse(before['field'])
        self.assertTrue(before['codes'])
        task.taskCompleted.emit()
        self.assert_idle_again(panel, before)
        self.assertEqual(panel.field_edit.text(), 'classification')

    def test_lock_screen_while_idle_and_during_a_run(self):
        locked = [c for c in registry.CLASSIFIERS if c.locked]
        if not locked:
            self.skipTest('no locked classifier in this version')
        panel = self.panel()
        before = self.enabled(panel)
        # Idle: the lock screen greys out everything under it, and the
        # controls come back as they were with a free classifier.
        self.assertTrue(panel.set_classifier(locked[0].id))
        self.assertFalse(panel.gpu_check.isEnabled())
        self.assertFalse(panel.run_btn.isEnabled())
        self.assertTrue(panel.set_classifier('airborne'))
        self.assertEqual(self.enabled(panel), before)
        # During a run: the classifier cannot change, the controls stay frozen.
        task, before = self.start(panel)
        self.assertFalse(panel.set_classifier(locked[0].id))
        self.assertEqual(panel.classifier_id, 'airborne')
        self.assertFalse(any(self.enabled(panel).values()))
        task.taskCompleted.emit()
        self.assert_idle_again(panel, before)
        self.assertTrue(panel.set_classifier(locked[0].id))
        self.assertTrue(panel.set_classifier('airborne'))
        self.assertEqual(self.enabled(panel), before)

    def bar_texts(self):
        return [item.text() for item in self.iface.bar.items()]

    def test_closing_the_panel_during_a_run_keeps_the_run(self):
        """1.8.1: the X of the panel cancelled a run of hours, and only the
        panel that was just closed said so."""
        panel = self.panel()
        task, before = self.start(panel)
        panel.show()
        panel.close()
        self.assertFalse(task.isCanceled())
        self.assertTrue(panel._running)
        self.assertIs(panel.task, task)
        self.assertEqual(len([text for text in self.bar_texts() if 'goes on' in text]), 1, self.bar_texts())
        # The end reaches the closed panel and the message bar of QGIS.
        task.taskCompleted.emit()
        self.assert_idle_again(panel, before)
        self.assertTrue([text for text in self.bar_texts() if 'Classification complete' in text], self.bar_texts())
        # Nothing runs: closing says nothing.
        self.iface.bar.clearWidgets()
        panel.show()
        panel.close()
        self.assertEqual(self.bar_texts(), [])

    def shown_more(self, panel):
        """What the last message of QGIS's bar shows under "Show more"."""
        buttons = [b for b in self.iface.bar.findChildren(panel_module.QPushButton) if b.text() == 'Show more']
        self.assertTrue(buttons)
        with patch.object(panel, '_show_details') as details:
            buttons[-1].click()
        return details.call_args.args[0]

    def test_a_failed_run_shows_the_whole_reason(self):
        """1.8.1: the status line said 'see the Log', and the message bar was
        cut after 200 characters, just before the advice."""
        panel = self.panel()
        task, before = self.start(panel)
        reason = ('Failed on USGS_LPC_CA_SanFrancisco_B23_10SEG0045.laz: Not enough memory to classify '
                  'USGS_LPC_CA_SanFrancisco_B23_10SEG0045.laz in one piece: 350,000,000 points need about '
                  '98.6 GB of memory in one piece and 20.1 GB is available. '
                  "Tick 'Tile large files' (Advanced parameters) & run again: <advice>")
        task.error_message = reason + '\nTraceback (most recent call last):\n  File "x.py", line 1'
        task.taskTerminated.emit()
        self.assert_idle_again(panel, before)
        shown = panel.current_file_label.text()
        self.assertTrue(shown.startswith('Error: Failed on USGS'), shown)
        self.assertIn('& run again: <advice>', shown)
        self.assertNotIn('Traceback', shown)
        self.assertEqual(self.bar_texts()[-1:], [panel_module._BAR_LONG_FAILURE])
        self.assertIn(reason, self.shown_more(panel))
        # A short reason stands in the bar itself (which reads HTML).
        self.iface.bar.clearWidgets()
        task, before = self.start(panel)
        task.error_message = 'CUDA <out> of memory'
        task.taskTerminated.emit()
        self.assertEqual(self.bar_texts()[-1:], ['Classification failed: CUDA &lt;out&gt; of memory'])

    def finished(self, task, total, done, failures=()):
        """What a batch of ``total`` files leaves in its task."""
        out = Path(self.folder.name)
        task.files = [out / f'tile_{n}.las' for n in range(1, total + 1)]
        task.output_files = [out / f'tile_{n}_classified.las' for n in done]
        task.result_sources = dict(zip(task.output_files, [out / f'tile_{n}.las' for n in done]))
        task.failures = [(out / f'tile_{n}.las', why) for n, why in failures]

    def test_a_batch_with_failures_says_which_and_loads_the_others(self):
        panel = self.panel()
        task, before = self.start(panel)
        self.finished(task, 5, (1, 3, 5), ((2, 'cut <short>'), (4, 'in degrees')))
        task.files_begun = 5
        task.current_file_name, task.files_processed = 'tile_5.las', 4
        panel._on_progress(80)
        self.assertIn('2 failed so far', panel.current_file_label.text())
        with patch.object(panel, '_load_output_layers') as load:
            task.taskCompleted.emit()
        self.assert_idle_again(panel, before)
        self.assertEqual([path.name for path in load.call_args.args[0]],
                         [path.name for path in task.output_files])
        shown = panel.current_file_label.text()
        self.assertIn('3 of 5 files were classified', shown)
        self.assertIn('2 failed: tile_2.las, tile_4.las', shown)
        self.assertIn('tile_2.las: cut <short>', panel.log_text.toPlainText())
        item = self.iface.bar.items()[-1]
        self.assertEqual(item.level(), panel_module.Qgis.MessageLevel.Warning)      # not a success
        self.assertEqual(item.text(), '3 of 5 files were classified. 2 failed.')
        self.assertEqual([b.text() for b in item.findChildren(panel_module.QPushButton)],
                         ['Open folder', 'Show more'])
        more = self.shown_more(panel)
        for words in ('tile_2.las: cut <short>', 'tile_4.las: in degrees', 'tile_3_classified.las'):
            self.assertIn(words, more)

    def test_a_batch_that_stopped_says_what_is_finished(self):
        panel = self.panel()
        task, before = self.start(panel)
        self.finished(task, 200, range(1, 37), ((37, 'No space left on device'),))
        task.files_begun = 37
        task.error_message = ('Failed on tile_37.las: No space left on device. The run stopped here. '
                              'The disk of the output folder is full')
        with patch.object(panel, '_load_output_layers') as load:
            task.taskTerminated.emit()
        self.assert_idle_again(panel, before)
        self.assertEqual(len(load.call_args.args[0]), 36)
        rest = (f'36 of 200 files were classified and kept in {Path(self.folder.name)}. '
                '163 were not started.')
        self.assertEqual(panel.current_file_label.text(), f'Error: {task.error_message}. {rest}')
        self.assertEqual(self.iface.bar.items()[-1].text(), f'The classification stopped. {rest}')
        more = self.shown_more(panel)
        self.assertIn('Not started: 163 file(s).', more)
        self.assertIn('tile_36_classified.las', more)
        self.assertIn('tile_36_classified.las', panel.log_text.toPlainText())
        # Stopped before the first file (a folder that takes nothing): the reason only.
        task, before = self.start(panel)
        self.finished(task, 3, ())
        task.files_begun, task.error_message = 0, 'The output folder cannot be written.'
        task.taskTerminated.emit()
        self.assertEqual(panel.current_file_label.text(), 'Error: The output folder cannot be written.')
        # Loading is the user's choice, here as after a complete run.
        panel.load_result_check.setChecked(False)
        task, before = self.start(panel)
        self.finished(task, 2, (1,), ((2, 'why'),))
        task.error_message = 'why'
        with patch.object(panel, '_load_output_layers') as load:
            task.taskTerminated.emit()
        load.assert_not_called()


class FilesAndFolder(PanelCase):
    """1.8.1: which files are taken, where the results go, and that a result
    of another survey is not replaced without a question."""

    def survey(self, name, *files):
        folder = Path(self.folder.name) / name
        folder.mkdir(exist_ok=True)
        for file in files:
            (folder / file).write_bytes(b'x')
        return folder

    def empty_panel(self):
        with patch.object(panel_module, 'get_gpu_info', return_value={'available': False, 'reason': 'no_gpu'}):
            panel = panel_module.ClassifierDockWidget(self.iface, self.iface.window)
        self.addCleanup(self._close, panel)
        self.addCleanup(panel._stop_background_work)
        return panel

    def asked(self, panel, answer=False):
        """Run, and what the user was asked before it (None: nothing)."""
        # (create: with the code before 1.8.1 nothing is asked.)
        with patch.object(panel_module.ClassifierDockWidget, '_confirm_replace', create=True,
                          return_value=answer) as question:
            before = len(FakeTask.made)
            panel._run()
        started = len(FakeTask.made) > before
        if not question.called:
            self.assertTrue(started)
            return None
        self.assertEqual(started, answer)
        return [path.name for path in question.call_args.args[0]]

    def test_the_folder_follows_the_files_until_the_user_chooses_one(self):
        first = self.survey('survey_A', 'cloud_merged.las')
        second = self.survey('survey_B', 'cloud_merged.las')
        third = self.survey('survey_C', 'cloud_merged.las')
        panel = self.empty_panel()
        panel._on_files_dropped([first / 'cloud_merged.las'])
        self.assertEqual(Path(panel.output_widget.filePath()), first)
        self.assertNotIn('The results go to', panel.current_file_label.text())
        self.assertIsNone(self.asked(panel))
        FakeTask.made[-1].taskCompleted.emit()
        panel._on_files_dropped([third / 'cloud_merged.las'])       # the same list
        self.assertEqual(Path(panel.output_widget.filePath()), first)
        panel._clear_files()
        panel._on_files_dropped([second / 'cloud_merged.las'])
        self.assertEqual(Path(panel.output_widget.filePath()), second)
        panel._save_settings()
        # The next session shows the last folder, and follows a new list too.
        later = self.empty_panel()
        self.assertEqual(Path(later.output_widget.filePath()), second)
        later._on_files_dropped([third / 'cloud_merged.las'])
        self.assertEqual(Path(later.output_widget.filePath()), third)
        # A folder the user chose stays, in this session and the next one, and is named.
        chosen = self.survey('results')
        later.output_widget.setFilePath(str(chosen))
        later._clear_files()
        later._on_files_dropped([first / 'cloud_merged.las'])
        self.assertEqual(Path(later.output_widget.filePath()), chosen)
        self.assertIn(f'The results go to {chosen}', later.current_file_label.text())
        later._save_settings()
        last = self.empty_panel()
        last._on_files_dropped([second / 'cloud_merged.las'])
        self.assertEqual(Path(last.output_widget.filePath()), chosen)

    def test_a_folder_saved_by_an_older_version_stays(self):
        kept, new = self.survey('kept'), self.survey('new', 'tile.las')
        Settings.store[f'{panel_module.SETTINGS_PREFIX}/output_dir'] = str(kept)
        panel = self.empty_panel()
        panel._on_files_dropped([new / 'tile.las'])
        self.assertEqual(Path(panel.output_widget.filePath()), kept)
        self.assertIn(f'The results go to {kept}', panel.current_file_label.text())

    def test_a_list_made_during_a_run_gets_its_folder_after_it(self):
        first, second = self.survey('a', 'tile.las'), self.survey('b', 'tile.las')
        panel = self.empty_panel()
        panel._on_files_dropped([first / 'tile.las'])
        self.assertIsNone(self.asked(panel))
        panel._clear_files()
        panel._on_files_dropped([second / 'tile.las'])
        self.assertEqual(Path(panel.output_widget.filePath()), first)       # that of the run
        FakeTask.made[-1].taskCompleted.emit()
        self.assertEqual(Path(panel.output_widget.filePath()), second)

    def test_results_of_another_survey_are_replaced_only_after_a_question(self):
        old = self.survey('2021', 'tile_1_classified.las', 'tile_2_classified.las')
        new = self.survey('2024', 'tile_1.las', 'tile_2.las', 'tile_3.las')
        panel = self.empty_panel()
        panel.output_widget.setFilePath(str(old))
        panel._on_files_dropped([new / f'tile_{n}.las' for n in (1, 2, 3)])
        self.assertEqual(self.asked(panel, answer=False), ['tile_1_classified.las', 'tile_2_classified.las'])
        self.assertFalse(panel._running)
        self.assertTrue(panel.run_btn.isEnabled())
        panel.suffix_edit.setText('_2024')
        self.assertIsNone(self.asked(panel))                # nothing of that name
        task = FakeTask.made[-1]
        task.taskCompleted.emit()
        panel.suffix_edit.setText('_classified')
        self.assertEqual(len(self.asked(panel, answer=True)), 2)
        # The same files again: the results are this panel's own.
        task = FakeTask.made[-1]
        task.output_files = [old / f'tile_{n}_classified.las' for n in (1, 2, 3)]
        task.result_sources = {old / f'tile_{n}_classified.las': new / f'tile_{n}.las' for n in (1, 2, 3)}
        for path in task.output_files:
            path.write_bytes(b'result')
        panel.load_result_check.setChecked(False)
        task.taskCompleted.emit()
        self.assertIsNone(self.asked(panel))
        FakeTask.made[-1].taskCompleted.emit()
        # One was changed since (corrected by hand): asked again, for that one.
        (old / 'tile_2_classified.las').write_bytes(b'corrected by hand')
        self.assertEqual(self.asked(panel, answer=False), ['tile_2_classified.las'])

    def test_the_question_names_the_files_and_keeps_them_by_default(self):
        panel = self.empty_panel()
        panel.files = [Path(self.folder.name) / f'tile_{n}.las' for n in range(1, 9)]
        seen = []

        def answer(box, press):
            seen.append(box)
            button = [b for b in box.buttons() if b.text().replace('&', '') == press][0]
            button.click()
        for press, expected in (('Replace', True), ('Cancel', False)):
            with patch.object(panel_module.QMessageBox, 'exec', lambda box, p=press: answer(box, p)):
                self.assertIs(panel._confirm_replace(
                    [Path(f'tile_{n}_classified.las') for n in range(1, 6)], 'D:\\2021'), expected)
        text = seen[0].text()
        self.assertIn('5 of the 8 results already exist in D:\\2021', text)
        self.assertIn('tile_3_classified.las and 2 more', text)
        self.assertEqual(seen[0].defaultButton().text().replace('&', ''), 'Cancel')

    def test_display_copies_of_qgis_are_left_out_and_named(self):
        folder = self.survey('tiles', 'tile_1.laz', 'tile_1.copc.laz', 'tile_2.las', 'tile_2.copc.laz',
                             'TILE_3.LAZ', 'delivered.copc.laz', 'x.0123456789ab.qgis-view.copc.laz', 'notes.txt')
        from fnmatch import fnmatchcase
        panel = self.empty_panel()

        def glob(path, pattern, **_options):        # as on Linux: the case counts
            return [p for p in path.iterdir() if fnmatchcase(p.name, pattern)]
        with patch.object(panel_module.QFileDialog, 'getExistingDirectory', return_value=str(folder)), \
                patch.object(Path, 'glob', glob):
            panel._add_folder()
        self.assertEqual({path.name for path in panel.files},
                         {'tile_1.laz', 'tile_2.las', 'TILE_3.LAZ', 'delivered.copc.laz'})
        said = [item.text() for item in panel.message_bar.items()]
        self.assertEqual(len(said), 1, said)
        for words in ('2 display copies left out', 'tile_1.copc.laz', 'tile_2.copc.laz'):
            self.assertIn(words, said[0])
        self.assertIsNone(self.asked(panel))
        # The whole folder marked and dropped: the same.
        panel._clear_files()
        panel._on_files_dropped(sorted(p for p in folder.iterdir() if p.suffix == '.laz'))
        self.assertNotIn('tile_1.copc.laz', [path.name for path in panel.files])
        # One added by itself is the user's choice.
        panel._on_files_dropped([folder / 'tile_1.copc.laz'])
        self.assertIn('tile_1.copc.laz', [path.name for path in panel.files])

    def test_a_layer_on_the_viewing_copy_gives_the_result_itself(self):
        folder = self.survey('out', 'tile_classified.laz', 'tile_classified.0123456789ab.qgis-view.copc.laz',
                             'gone.0123456789ab.qgis-view.copc.laz')

        class Layer:
            def __init__(self, name): self.name = name
            def source(self): return str(folder / self.name)
        path = panel_module.ClassifierDockWidget._layer_source_path
        self.assertEqual(path(Layer('tile_classified.0123456789ab.qgis-view.copc.laz')),
                         folder / 'tile_classified.laz')
        self.assertEqual(path(Layer('tile_classified.laz')), folder / 'tile_classified.laz')
        self.assertIsNone(path(Layer('gone.0123456789ab.qgis-view.copc.laz')))
        self.assertIsNone(path(Layer('missing.laz')))
        self.assertIsNone(path(None))


class LinuxThemeFileIcon(QProxyStyle):
    """The style of a Linux desktop whose icon theme lists its large file
    icons first: the first size of SP_FileIcon is 128 px."""

    def standardIcon(self, which, option=None, widget=None):  # noqa: N802
        if which == QStyle.StandardPixmap.SP_FileIcon:
            icon = QIcon()
            for size in (128, 64, 16):
                pixmap = QPixmap(size, size)
                pixmap.fill(QColor('#3a7bd5'))
                icon.addPixmap(pixmap)
            return icon
        return super().standardIcon(which, option, widget)


class DockedInterface(Interface):
    """The stand-in interface, with the docked toolbar size QGIS reports."""

    def __init__(self, docked=16):
        super().__init__()
        self.docked = docked

    def iconSize(self, dockedToolbar=False):  # noqa: N802
        return QSize(self.docked, self.docked) if dockedToolbar else QSize(24, 24)


class FileToolbarSize(PanelCase):
    """GitHub issue 12: on Linux the file toolbar of the classification panel
    took the first size of the desktop theme's file icon (128 px and more),
    and Remove selected and Clear all went behind the overflow button."""

    def setUp(self):
        super().setUp()
        # The application deletes the style it replaces: keep its name only.
        self.style_before = QgsApplication.style().objectName() or 'Fusion'
        # setStyle takes the style over; a style of its own for each test.
        app.setStyle(LinuxThemeFileIcon(QStyleFactory.create('Fusion')))
        self.assertEqual(QgsApplication.style().standardIcon(
            QStyle.StandardPixmap.SP_FileIcon).availableSizes()[0], QSize(128, 128))

    def tearDown(self):
        app.setStyle(QStyleFactory.create(self.style_before))
        super().tearDown()

    def shown_panel(self, iface):
        self.iface = iface
        panel = self.panel()
        iface.window.resize(1200, 800)
        iface.window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, panel)
        iface.window.show()
        # The dock as narrow as its other rows allow: it must not grow to fit the toolbar.
        narrowest = max(panel.minimumSizeHint().width(), 420)
        panel.setMaximumWidth(narrowest)
        iface.window.resizeDocks([panel], [narrowest], Qt.Orientation.Horizontal)
        for _ in range(5):
            app.processEvents()
        self.addCleanup(iface.window.close)
        return panel

    @staticmethod
    def file_toolbar(panel):
        # Found by its actions, so that the same check runs on the code before the fix.
        found = [bar for bar in panel.findChildren(QToolBar)
                 if 'Clear all' in [action.text() for action in bar.actions()]]
        assert len(found) == 1, found
        return found[0]

    def assert_every_action_is_shown(self, panel):
        toolbar = self.file_toolbar(panel)
        actions = [action for action in toolbar.actions() if not action.isSeparator()]
        self.assertEqual([action.text() for action in actions],
                         ['Add files...', 'Add folder...', 'Pick from loaded layers...',
                          'Remove selected', 'Clear all'])
        hidden = [action.text() for action in actions
                  if not toolbar.widgetForAction(action).isVisible()]
        self.assertEqual(hidden, [], f'behind the overflow button at {toolbar.iconSize()}')
        overflow = toolbar.findChild(QToolButton, 'qt_toolbar_ext_button')
        self.assertFalse(overflow is not None and overflow.isVisible())
        right = toolbar.mapTo(panel, toolbar.rect().topRight()).x()
        self.assertLessEqual(right, panel.width(), 'the toolbar runs past the dock')
        self.assertLessEqual(toolbar.height(), 40)

    def test_the_toolbar_takes_the_docked_size_qgis_reports(self):
        panel = self.shown_panel(DockedInterface(16))
        self.assert_every_action_is_shown(panel)
        self.assertEqual(self.file_toolbar(panel).iconSize(), QSize(16, 16))

    def test_a_larger_qgis_icon_size_is_followed(self):
        panel = self.shown_panel(DockedInterface(24))
        self.assertEqual(self.file_toolbar(panel).iconSize(), QSize(24, 24))
        self.assert_every_action_is_shown(panel)

    def test_without_the_window_of_qgis_its_rule_on_its_setting(self):
        # The stand-in has no iconSize: QGIS's rule on qgis/toolbarIconSize.
        self.assertEqual(panel_module.docked_toolbar_icon_size(Interface()), QSize(16, 16))
        Settings.store['qgis/toolbarIconSize'] = 32
        self.assertEqual(panel_module.docked_toolbar_icon_size(Interface()), QSize(24, 24))
        Settings.store['qgis/toolbarIconSize'] = '48'
        self.assertEqual(panel_module.docked_toolbar_icon_size(Interface()), QSize(32, 32))
        Settings.store.clear()
        panel = self.shown_panel(Interface())
        self.assertEqual(self.file_toolbar(panel).iconSize(), QSize(16, 16))
        self.assert_every_action_is_shown(panel)


if __name__ == '__main__':
    suite = unittest.TestSuite()
    for case in (IconsFollowTheTheme, UpgradeKeepsTheAirborneField, LongFileNames, RunState, FilesAndFolder,
                 FileToolbarSize):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    app.exitQgis()
    sys.exit(0 if result.wasSuccessful() else 1)
