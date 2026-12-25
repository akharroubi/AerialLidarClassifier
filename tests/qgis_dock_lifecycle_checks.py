"""The classification panel and the plugin across licence changes, runs and
unloads, in real QGIS (offscreen).

- A key that ends or is removed during a run of its model leaves the
  running panel usable (Cancel, progress, log); the lock comes when the run
  ends.
- 'Show log' on the warning of a run's notes, with a locked classifier on
  screen, brings back the classifier of that run (or the default one when
  that is locked too), so the log is readable.
- unload() (reload, update, turning the plugin off, QGIS exit) saves the
  panel settings and cancels the running classification, as closing the
  panel does, and says so.
- At plugin start, keys removed from this computer without internet get
  their places freed at the licence service, away from the QGIS window;
  nothing is contacted when no removal is pending.
- A reload as QGIS makes it (the plugin's modules removed from sys.modules
  and imported again, plugin_reload.py) keeps one start-up freeing task,
  one licence lock and one run lock: a run started after the reload waits
  for the run the unload cancelled, and says so.

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4). The licence service is a stand-in on this computer
(licence_stand_in.py) or a dead local address; the task is a stand-in that
records its arguments: nothing is classified.
"""
import os
import sys
from pathlib import Path

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
# Never the live licence service, never the user's licence file.
os.environ['ALC_LICENCE_RELAY'] = 'http://127.0.0.1:9'
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the dock checks starts QGIS (offscreen) before anything imports SSL.
import qgis_dock_state_checks as base  # noqa: E402

import contextlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
from unittest.mock import patch  # noqa: E402

from qgis.PyQt.QtCore import QCoreApplication  # noqa: E402
from qgis.PyQt.QtWidgets import QPushButton  # noqa: E402

from licence_stand_in import StandInRelay  # noqa: E402
from plugin_reload import Reload  # noqa: E402

app = base.app
module = base.module
panel_module = base.panel_module
plugin_module = base.plugin_module
registry = base.registry
readiness = base.readiness
tasks = base.tasks
licence = module('utils.licence')
Settings, Interface, FakeTask, FakeManager = base.Settings, base.Interface, base.FakeTask, base.FakeManager
PREFIX = panel_module.SETTINGS_PREFIX
# The real task class (the cases below put a stand-in in its place).
REAL_TASK = tasks.ClassificationTask
# The real quiet check (PluginCase puts a stand-in in its place).
REAL_QUIET_CHECK = licence.refresh_quietly
GPU = {'available': True, 'backend': 'cuda', 'mem': 24.0, 'name': 'NVIDIA Test GPU'}
DEAD_RELAY = 'http://127.0.0.1:9'


def pump(seconds=0.05):
    end = time.monotonic() + seconds
    while True:
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, 0)
        if time.monotonic() >= end:
            return
        time.sleep(0.01)


def wait_for(condition, seconds=15.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        pump(0.02)
    return condition()


class LicenceFile:
    """A licence file of the test's own (never the user's)."""

    def __init__(self, folder):
        self.path = Path(folder) / 'licence.json'
        self._saved = os.environ.get('ALC_LICENCE_STATE')
        os.environ['ALC_LICENCE_STATE'] = str(self.path)

    def restore(self):
        if self._saved is None:
            os.environ.pop('ALC_LICENCE_STATE', None)
        else:
            os.environ['ALC_LICENCE_STATE'] = self._saved

    def write(self, entitlements):
        """A key checked just now that unlocks ``entitlements``; none: no file."""
        if not entitlements:
            if self.path.exists():
                self.path.unlink()
            return
        now = time.time()
        state = {'version': 2, 'instance_name': 'QGIS test0001', 'licences': [{
            'key': 'TEST-KEY-0000-0000', 'instance_id': 'inst-test', 'status': 'active',
            'expires_at': now + 200 * 86400, 'entitlements': list(entitlements), 'holder': 'Test',
            'validated_at': now, 'activated_at': now, 'asked_at': now, 'models': {}}]}
        self.path.write_text(json.dumps(state), encoding='utf-8')


class PluginCase(unittest.TestCase):
    """A plugin on a stand-in QGIS window, with stand-in settings and task."""

    def setUp(self):
        FakeTask.made.clear()
        Settings.store = {}
        self.folder = tempfile.mkdtemp(prefix='alc_dock_')
        self.licence = LicenceFile(self.folder)
        self.stack = contextlib.ExitStack()
        readiness.litept_dependency_status.cache_clear()
        self.stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
        self.stack.enter_context(patch.object(readiness, 'litept_dependency_status', return_value=(True, '')))
        self.stack.enter_context(patch.object(panel_module.ModelManager, 'is_model_available', return_value=True))
        self.stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value=GPU))
        self.stack.enter_context(patch.object(tasks, 'ClassificationTask', FakeTask))
        self.stack.enter_context(patch.object(panel_module.QgsApplication, 'taskManager',
                                              return_value=FakeManager()))
        # Opening a members' classifier asks for the daily check: not here.
        self.stack.enter_context(patch.object(licence, 'refresh_quietly', lambda: None))
        self.iface = Interface()
        self.plugin = None

    def tearDown(self):
        if self.plugin is not None:
            self.plugin.unload()
            pump()
        self.stack.close()
        readiness.litept_dependency_status.cache_clear()
        self.licence.restore()
        shutil.rmtree(self.folder, ignore_errors=True)

    def start_plugin(self):
        self.plugin = plugin_module.AerialLidarClassifierPlugin(self.iface)
        self.plugin.initGui()
        self.plugin._deps_available = True
        return self.plugin

    def open(self, classifier_id):
        self.plugin.open_classifier(classifier_id)
        dock = self.plugin.dock
        self.assertEqual(dock.classifier_id, classifier_id)
        return dock

    def start_run(self, dock):
        dock.gpu_check.setChecked(True)
        dock.files = [Path(self.folder) / 'tile.las']
        dock.output_widget.setFilePath(self.folder)
        dock._check_model()
        dock._update_run_button()
        self.assertTrue(dock.run_btn.isEnabled(), dock.current_file_label.text())
        dock._run()
        self.assertTrue(dock._running)
        return FakeTask.made[-1]

    @staticmethod
    def lock_shown(dock):
        return not dock.lock_overlay.isHidden()

    def assert_run_view_usable(self, dock):
        """Cancel, progress and log reachable: nothing of the run veiled."""
        self.assertFalse(self.lock_shown(dock))
        self.assertTrue(dock.cancel_btn.isEnabled())
        for widget in dock._lockable:
            self.assertTrue(widget.isEnabled(), widget)
        self.assertTrue(dock.progress_bar.isEnabled())
        self.assertTrue(dock.log_panel.isEnabled())

    def assert_locked(self, dock):
        self.assertFalse(dock._running)
        self.assertTrue(self.lock_shown(dock))
        self.assertFalse(dock.run_btn.isEnabled())
        self.assertFalse(dock.cancel_btn.isEnabled())
        for widget in dock._lockable:
            self.assertFalse(widget.isEnabled(), widget)

    def panel_messages(self, dock):
        return [item.text() for item in dock.message_bar.items()]

    def window_messages(self):
        texts = []
        for item in self.iface.bar.items():
            texts.append(f'{item.title()} {item.text()}')
        return texts


class KeyEndsDuringARun(PluginCase):
    """#21: the lock waits for the end of the run it would hide."""

    def members(self):
        locked = [c for c in registry.CLASSIFIERS if c.access]
        if not locked:
            self.skipTest('no members classifier in this version')
        return locked[0]

    def removed_during_run(self, finish):
        classifier = self.members()
        self.licence.write([classifier.id])
        self.assertFalse(classifier.locked)
        self.start_plugin()
        dock = self.open(classifier.id)
        task = self.start_run(dock)
        self.assertEqual(task.model_id, classifier.primary.id)
        # The key leaves this computer (licence window, 'Check now', or the
        # quiet check of another members' classifier): the plugin follows.
        self.licence.write([])
        self.assertTrue(classifier.locked)
        self.plugin.refresh_locks()
        pump()
        self.assertTrue(dock._running)
        self.assert_run_view_usable(dock)
        self.assertIn('Running', dock.model_label.text())
        # Said in the panel: the run goes on, the lock comes after it.
        said = ' '.join(self.panel_messages(dock))
        self.assertIn(classifier.display_name, said)
        self.assertIn('locks when', said)
        self.assertEqual(len(self.panel_messages(dock)), 1)
        # The panel is asked again (another refresh) during the run: same.
        dock.refresh_lock()
        self.assert_run_view_usable(dock)
        finish(dock, task)
        pump()
        self.assert_locked(dock)
        self.assertEqual(dock.classifier_id, classifier.id)

    def test_removed_then_run_completes(self):
        def finish(dock, task):
            task.taskCompleted.emit()
        self.removed_during_run(finish)

    def test_removed_then_cancel_from_the_panel(self):
        def finish(dock, task):
            dock.cancel_btn.click()
            self.assertTrue(task.isCanceled())
            self.assert_run_view_usable(dock)        # until the task says it ended
            task.taskTerminated.emit()
        self.removed_during_run(finish)

    def test_removed_then_panel_closed(self):
        def finish(dock, task):
            dock.close()                        # hidden: the run goes on
            self.assertFalse(task.isCanceled())
            self.assertTrue(dock._running)
            task.taskCompleted.emit()
            dock.show()
        self.removed_during_run(finish)

    def test_key_back_during_the_run_unlocks_after_it(self):
        classifier = self.members()
        self.licence.write([classifier.id])
        self.start_plugin()
        dock = self.open(classifier.id)
        task = self.start_run(dock)
        self.licence.write([])
        self.plugin.refresh_locks()
        self.assertIn('locks when', ' '.join(self.panel_messages(dock)))
        self.licence.write([classifier.id])
        self.plugin.refresh_locks()
        self.assert_run_view_usable(dock)
        # #14: the warning that the panel locks when the run ends goes as soon
        # as the key is back, not when the run ends.
        self.assertEqual(self.panel_messages(dock), [])
        # Gone again during the same run: said again, once.
        self.licence.write([])
        self.plugin.refresh_locks()
        self.assertEqual(len(self.panel_messages(dock)), 1)
        self.licence.write([classifier.id])
        self.plugin.refresh_locks()
        self.assertEqual(self.panel_messages(dock), [])
        task.taskCompleted.emit()
        pump()
        self.assertFalse(self.lock_shown(dock))
        self.assertTrue(dock.run_btn.isEnabled())

    def test_free_classifier_run_and_a_locked_one_after_it(self):
        # A run of a free classifier is untouched by a licence change, and
        # a locked classifier shows its lock screen once the run is over.
        classifier = self.members()
        self.start_plugin()
        dock = self.open('airborne')
        task = self.start_run(dock)
        self.plugin.refresh_locks()
        self.assert_run_view_usable(dock)
        self.assertEqual(self.panel_messages(dock), [])
        task.taskCompleted.emit()
        pump()
        self.assertTrue(dock.set_classifier(classifier.id))
        self.assert_locked(dock)
        self.assertTrue(dock.set_classifier('airborne'))
        self.assertFalse(self.lock_shown(dock))
        self.assertTrue(dock.run_btn.isEnabled())


class ShowLogOfARunNotice(PluginCase):
    """#22: 'Show log' of a run's warning shows a readable log."""

    def run_with_notice(self, dock):
        task = self.start_run(dock)
        task.notices = ['tile.las states no unit: metres assumed']
        task.output_files = [Path(self.folder) / 'tile_classified.las']
        with patch.object(dock, '_load_output_layers', lambda *a, **k: None):
            task.taskCompleted.emit()
        pump()
        buttons = [b for b in self.iface.bar.findChildren(QPushButton) if b.text() == 'Show log']
        self.assertTrue(buttons)
        return task, buttons[-1]

    def locked_classifier(self):
        locked = [c for c in registry.CLASSIFIERS if c.locked]
        if not locked:
            self.skipTest('no locked classifier in this version')
        return locked[0]

    def assert_log_readable(self, dock):
        self.assertTrue(dock.log_btn.isChecked())
        self.assertFalse(dock.log_panel.isHidden())
        self.assertFalse(self.lock_shown(dock))
        self.assertTrue(dock.log_panel.isEnabled())
        self.assertTrue(dock.log_text.isEnabled())
        self.assertIn('Classification complete', dock.log_text.toPlainText())

    def test_locked_classifier_on_screen_goes_back_to_the_run(self):
        locked = self.locked_classifier()
        self.start_plugin()
        dock = self.open('airborne')
        _task, show_log = self.run_with_notice(dock)
        self.assertTrue(dock.set_classifier(locked.id))
        self.assertTrue(self.lock_shown(dock))
        show_log.click()
        pump()
        self.assertEqual(dock.classifier_id, 'airborne')
        self.assert_log_readable(dock)
        # The toolbar follows the panel.
        self.assertTrue(self.plugin.classifier_actions['airborne'].isChecked())
        self.assertFalse(self.plugin.classifier_actions[locked.id].isChecked())

    def test_free_classifier_on_screen_is_kept(self):
        others = [c for c in registry.CLASSIFIERS if not c.locked and c.id != 'airborne']
        if not others:
            self.skipTest('a single free classifier in this version')
        self.start_plugin()
        dock = self.open('airborne')
        _task, show_log = self.run_with_notice(dock)
        self.assertTrue(dock.set_classifier(others[0].id))
        show_log.click()
        pump()
        self.assertEqual(dock.classifier_id, others[0].id)      # the log is readable here
        self.assert_log_readable(dock)

    def test_run_classifier_locked_since_goes_to_the_default_one(self):
        members = [c for c in registry.CLASSIFIERS if c.access]
        if not members:
            self.skipTest('no members classifier in this version')
        classifier = members[0]
        self.licence.write([classifier.id])
        self.start_plugin()
        dock = self.open(classifier.id)
        _task, show_log = self.run_with_notice(dock)
        self.licence.write([])
        self.plugin.refresh_locks()
        self.assert_locked(dock)
        show_log.click()
        pump()
        self.assertEqual(dock.classifier_id, registry.DEFAULT_CLASSIFIER_ID)
        self.assert_log_readable(dock)

    def test_never_switches_while_another_run_goes_on(self):
        self.locked_classifier()
        self.start_plugin()
        dock = self.open('airborne')
        _first, show_log = self.run_with_notice(dock)
        second = self.start_run(dock)
        show_log.click()
        pump()
        self.assertTrue(dock._running)
        self.assertIs(dock.task, second)
        self.assertEqual(dock.classifier_id, 'airborne')
        self.assertTrue(dock.log_btn.isChecked())
        second.taskCompleted.emit()
        pump()

    def test_show_log_after_the_panel_was_closed(self):
        locked = self.locked_classifier()
        self.start_plugin()
        dock = self.open('airborne')
        _task, show_log = self.run_with_notice(dock)
        self.assertTrue(dock.set_classifier(locked.id))
        dock.close()
        self.assertTrue(dock.isHidden())
        show_log.click()
        pump()
        self.assertFalse(dock.isHidden())
        self.assertEqual(dock.classifier_id, 'airborne')
        self.assert_log_readable(dock)

    def test_show_log_after_unload_does_nothing(self):
        self.start_plugin()
        dock = self.open('airborne')
        _task, show_log = self.run_with_notice(dock)
        self.plugin.unload()
        self.plugin = None
        pump()
        show_log.click()           # the dock is gone: no error
        pump()


class UnloadDuringARun(PluginCase):
    """#23: unload() saves the panel settings and stops the run."""

    def test_unload_saves_settings_without_a_run(self):
        self.start_plugin()
        dock = self.open('airborne')
        dock.suffix_edit.setText('_mine')
        dock.tile_check.setChecked(True)
        self.assertNotIn(f'{PREFIX}/suffix', Settings.store)
        self.plugin.unload()
        self.plugin = None
        pump()
        self.assertEqual(Settings.store.get(f'{PREFIX}/suffix'), '_mine')
        self.assertTrue(Settings.store.get(f'{PREFIX}/tile_enabled'))
        self.assertFalse([text for text in self.window_messages() if 'cancelled' in text])

    def test_unload_cancels_and_disconnects_the_run(self):
        self.start_plugin()
        dock = self.open('airborne')
        task = self.start_run(dock)
        dock.suffix_edit.setText('_late')      # greyed out; set by a script
        self.plugin.unload()
        self.plugin = None
        pump()
        self.assertTrue(task.isCanceled())
        self.assertEqual(Settings.store.get(f'{PREFIX}/suffix'), '_late')
        # Said in the QGIS window: the run will not finish.
        said = [text for text in self.window_messages() if 'cancelled' in text]
        self.assertEqual(len(said), 1, self.window_messages())
        # Late signals of the task reach nothing.
        for signal in (task.progressChanged, task.taskCompleted, task.taskTerminated, task.log_message):
            self.assertEqual(task.receivers(signal), 0)
        task.taskTerminated.emit()
        task.log_message.emit('late line')
        pump()

    def test_unload_with_a_hidden_panel_and_reload(self):
        self.start_plugin()
        dock = self.open('airborne')
        task = self.start_run(dock)
        dock.hide()
        self.plugin.unload()
        self.plugin = None
        pump()
        self.assertTrue(task.isCanceled())
        # The reload: a new instance opens an idle panel able to run.
        self.start_plugin()
        dock2 = self.open('airborne')
        self.assertFalse(dock2._running)
        second = self.start_run(dock2)
        self.assertIsNot(second, task)
        second.taskCompleted.emit()
        pump()

    def test_unload_and_close_after_a_finished_run(self):
        self.start_plugin()
        dock = self.open('airborne')
        task = self.start_run(dock)
        task.taskCompleted.emit()
        pump()
        summary = dock.current_file_label.text()
        self.assertIn('complete', summary)
        dock.close()
        self.assertEqual(dock.current_file_label.text(), summary)
        self.assertFalse(task.isCanceled())
        dock.show()
        self.iface.bar.clearWidgets()
        self.plugin.unload()
        self.plugin = None
        pump()
        self.assertFalse(task.isCanceled())
        self.assertFalse([text for text in self.window_messages() if 'cancelled' in text])

    def test_unload_after_the_panel_was_closed(self):
        self.start_plugin()
        dock = self.open('airborne')
        task = self.start_run(dock)
        dock.close()
        self.assertFalse(task.isCanceled())      # 1.8.1: closed is hidden
        self.assertTrue([text for text in self.window_messages() if 'goes on' in text], self.window_messages())
        task.taskCompleted.emit()
        pump()
        self.assertFalse(dock._running)
        self.iface.bar.clearWidgets()
        self.plugin.unload()
        self.plugin = None
        pump()
        # Closing already said it in the panel: no second message.
        self.assertFalse([text for text in self.window_messages() if 'cancelled' in text])


class FreePlacesAtStart(unittest.TestCase):
    """#5 / #38: places of keys removed without internet are freed at start."""

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix='alc_places_')
        self.licence = LicenceFile(self.folder)
        self.relay = StandInRelay()
        self.relay.add_key('GOOD-KEY', limit=1)
        self.base = self.relay.start()
        os.environ['ALC_LICENCE_RELAY'] = self.base
        self.iface = Interface()
        self.plugins = []
        self.calls = []
        self.threads = []
        self.refreshed = []
        if not hasattr(licence, 'free_pending_removals_quietly'):
            self.fail('utils.licence.free_pending_removals_quietly is missing')
        original = licence.free_pending_removals_quietly

        def recorded():
            self.threads.append(threading.current_thread() is threading.main_thread())
            result = original()
            self.calls.append(result)
            return result
        self._wrap = patch.object(licence, 'free_pending_removals_quietly', recorded)
        self._wrap.start()
        original_refresh = plugin_module.AerialLidarClassifierPlugin.refresh_locks

        def refresh(plugin):
            self.refreshed.append(threading.current_thread() is threading.main_thread())
            return original_refresh(plugin)
        self._refresh = patch.object(plugin_module.AerialLidarClassifierPlugin, 'refresh_locks', refresh)
        self._refresh.start()

    def tearDown(self):
        for plugin in self.plugins:
            plugin.unload()
        pump()
        self._refresh.stop()
        self._wrap.stop()
        self.relay.stop()
        os.environ['ALC_LICENCE_RELAY'] = DEAD_RELAY
        self.licence.restore()
        shutil.rmtree(self.folder, ignore_errors=True)

    def start_plugin(self):
        plugin = plugin_module.AerialLidarClassifierPlugin(self.iface)
        self.plugins.append(plugin)
        plugin.initGui()
        return plugin

    def removed_offline(self):
        """GOOD-KEY activated here, then removed while the service was unreachable."""
        licence.activate('GOOD-KEY')
        self.assertEqual(len(self.relay.keys['GOOD-KEY']['instances']), 1)
        os.environ['ALC_LICENCE_RELAY'] = DEAD_RELAY
        self.assertFalse(licence.deactivate('GOOD-KEY'))
        self.assertEqual(licence.pending_removals(), 1)
        os.environ['ALC_LICENCE_RELAY'] = self.base
        del self.relay.requests[:]

    def test_nothing_contacted_when_no_removal_is_pending(self):
        licence.activate('GOOD-KEY')
        del self.relay.requests[:]
        plugin = self.start_plugin()
        pump(0.5)
        self.assertEqual(self.relay.requests, [])
        self.assertEqual(self.calls, [])
        self.assertIsNone(plugin._places_task)
        # No licence file at all: the same.
        os.environ['ALC_LICENCE_STATE'] = str(Path(self.folder) / 'none' / 'licence.json')
        self.start_plugin()
        pump(0.5)
        self.assertEqual(self.relay.requests, [])
        self.assertEqual(self.calls, [])

    def test_place_freed_at_start_away_from_the_window(self):
        self.removed_offline()
        plugin = self.start_plugin()
        # initGui returns at once: the service is asked from a task.
        self.assertTrue(wait_for(lambda: self.refreshed), self.relay.requests)
        self.assertEqual(self.threads, [False])
        self.assertEqual(self.calls, [True])
        self.assertEqual(self.refreshed, [True])
        self.assertEqual(licence.pending_removals(), 0)
        self.assertEqual(self.relay.keys['GOOD-KEY']['instances'], {})
        self.assertEqual([path for _method, path in self.relay.requests], ['/v1/deactivate'])
        self.assertIsNone(plugin._places_task)
        # The key goes on to another computer.
        os.environ['ALC_LICENCE_STATE'] = str(Path(self.folder) / 'other.json')
        licence.activate('GOOD-KEY')

    def test_service_still_unreachable_keeps_the_removal(self):
        self.removed_offline()
        os.environ['ALC_LICENCE_RELAY'] = DEAD_RELAY
        plugin = self.start_plugin()
        self.assertTrue(wait_for(lambda: self.calls))
        pump(0.2)
        self.assertEqual(self.calls, [False])
        self.assertEqual(self.refreshed, [])
        self.assertEqual(licence.pending_removals(), 1)
        self.assertIsNone(plugin._places_task)
        # Back online, the next start frees it.
        os.environ['ALC_LICENCE_RELAY'] = self.base
        self.start_plugin()
        self.assertTrue(wait_for(lambda: self.refreshed))
        self.assertEqual(licence.pending_removals(), 0)

    def test_unload_before_the_answer(self):
        self.removed_offline()
        gate = threading.Event()
        original = licence.free_pending_removals_quietly

        def slow():
            gate.wait(10)
            return original()
        with patch.object(licence, 'free_pending_removals_quietly', slow):
            plugin = self.start_plugin()
            pump(0.2)
            plugin.unload()
            self.plugins.remove(plugin)
            gate.set()
            self.assertTrue(wait_for(lambda: licence.pending_removals() == 0))
            pump(0.5)
        # The unloaded instance is not called back.
        self.assertEqual(self.refreshed, [])

    def test_reload_while_the_first_attempt_runs(self):
        """#3 / #13: a reload as QGIS makes it (the plugin's modules removed
        from sys.modules and imported again) while the first attempt waits
        for the service: the new instance adopts that attempt, and both
        copies of utils.licence use one lock."""
        self.removed_offline()
        gate = threading.Event()
        attempts = []

        def slow(tag, original):
            def call():
                attempts.append(tag)
                gate.wait(10)
                return original()
            return call
        reload = Reload(base.ROOT.name)
        second = None
        refreshed = []
        try:
            with patch.object(licence, 'free_pending_removals_quietly',
                              slow('old', licence.free_pending_removals_quietly)):
                first = self.start_plugin()
                self.assertTrue(wait_for(lambda: attempts, 10))
                first.unload()
                self.plugins.remove(first)
                self.assertGreater(reload.unload_modules(), 10)
                new_plugin = reload.module('plugin')
                new_licence = reload.module('utils.licence')
                self.assertIsNot(new_plugin, plugin_module)
                self.assertIsNot(new_licence, licence)
                with patch.object(new_licence, 'free_pending_removals_quietly',
                                  slow('new', new_licence.free_pending_removals_quietly)), \
                        patch.object(new_plugin.AerialLidarClassifierPlugin, 'refresh_locks',
                                     lambda plugin: refreshed.append(
                                         threading.current_thread() is threading.main_thread())):
                    second = new_plugin.AerialLidarClassifierPlugin(self.iface)
                    second.initGui()
                    pump(0.3)
                    self.assertIsNotNone(second._places_task)
                    gate.set()
                    self.assertTrue(wait_for(lambda: licence.pending_removals() == 0
                                             and second._places_task is None))
                    pump(0.3)
                # One attempt, one request; its answer reaches the live instance only.
                self.assertEqual(attempts, ['old'])
                self.assertEqual(self.calls, [True])
                self.assertEqual([path for _method, path in self.relay.requests],
                                 ['/v1/deactivate'])
                self.assertEqual(refreshed, [True])
                self.assertEqual(self.refreshed, [])
                self.assertEqual(self.relay.keys['GOOD-KEY']['instances'], {})
                # One licence lock and one record of what was last read for both copies.
                self.assertIs(new_licence._LOCK, licence._LOCK)
                self.assertIs(new_licence._LAST_READ, licence._LAST_READ)
                self.assertIs(new_plugin._PLACES_TASKS, plugin_module._PLACES_TASKS)
        finally:
            gate.set()
            if second is not None:
                second.unload()
                pump()
            reload.restore()


class _RealRun(threading.Thread):
    """ClassificationTask.run of one copy of the plugin's modules, in a thread
    as the QGIS task manager runs it: the run lock, then the run itself,
    which here only waits for ``release``."""

    def __init__(self, task_class, cancelled):
        super().__init__(daemon=True)
        self.task_class = task_class
        self.entered = threading.Event()
        self.release = threading.Event()
        self.log = []
        self.result = None
        self.isCanceled = cancelled
        self.log_message = types.SimpleNamespace(emit=self.log.append)

    def _run(self):
        self.entered.set()
        self.release.wait(20)
        return True

    def run(self):
        self.result = self.task_class.run(self)


class RunLockAcrossReload(PluginCase):
    """#12: the run lock outlives a reload as QGIS makes it."""

    def test_a_run_started_after_a_reload_waits_for_the_cancelled_one(self):
        self.start_plugin()
        dock = self.open('airborne')
        panel_task = self.start_run(dock)
        # The task of that run, in the task manager: inside its run, holding the lock.
        old = _RealRun(REAL_TASK, panel_task.isCanceled)
        old.start()
        self.assertTrue(old.entered.wait(10))
        self.plugin.unload()
        self.plugin = None
        pump()
        self.assertTrue(panel_task.isCanceled())
        said = [text for text in self.window_messages() if 'cancelled' in text]
        self.assertEqual(len(said), 1, self.window_messages())
        self.assertIn('waits for it', said[0])
        reload = Reload(base.ROOT.name)
        new = None
        try:
            reload.unload_modules()
            new_tasks = reload.module('workers.classifier_task')
            self.assertIsNot(new_tasks.ClassificationTask, REAL_TASK)
            # A run of the reloaded plugin (dock or Processing) while the old one
            # is still finishing the step it cannot interrupt.
            new = _RealRun(new_tasks.ClassificationTask, lambda: False)
            new.start()
            self.assertFalse(new.entered.wait(1.5), 'the new run did not wait for the old one')
            self.assertTrue(wait_for(lambda: new.log, 5))
            self.assertEqual(len(new.log), 1, new.log)
            self.assertIn('was cancelled', new.log[0])
            self.assertIn('starts when it has stopped', new.log[0])
            old.release.set()
            old.join(10)
            self.assertIs(old.result, True)
            self.assertTrue(new.entered.wait(10))
            new.release.set()
            new.join(10)
            self.assertIs(new.result, True)
            # A run that waits for one not cancelled says it as before.
            first = _RealRun(new_tasks.ClassificationTask, lambda: False)
            first.start()
            self.assertTrue(first.entered.wait(10))
            third = _RealRun(new_tasks.ClassificationTask, lambda: False)
            third.start()
            self.assertTrue(wait_for(lambda: third.log, 5))
            self.assertIn('starts when it finishes', third.log[0])
            first.release.set()
            self.assertTrue(third.entered.wait(10))
            third.release.set()
            first.join(10)
            third.join(10)
        finally:
            old.release.set()
            if new is not None:
                new.release.set()
            reload.restore()


class AllocatorDuringARun(PluginCase):
    """RLY-12: the GPU memory allocator of a run is the one chosen when it started."""

    def test_the_allocator_choice_is_frozen_and_handed_to_the_task(self):
        self.start_plugin()
        dock = self.open('airborne')
        combo = dock.allocator_combo
        self.assertTrue(combo.isEnabled())
        combo.setCurrentIndex(combo.findData('standard'))
        self.assertEqual(Settings.store.get(PREFIX + '/cuda_allocator'), 'standard')
        task = self.start_run(dock)
        # The task has the value of its start, whatever happens to the setting later.
        self.assertEqual(task.kwargs['allocator_mode'], 'standard')
        # During the run the choice cannot change: a run that waits (for
        # another run, for its weights) builds its backend later.
        self.assertFalse(combo.isEnabled())
        self.assertEqual(Settings.store.get(PREFIX + '/cuda_allocator'), 'standard')
        task.taskCompleted.emit()
        pump()
        self.assertFalse(dock._running)
        self.assertTrue(combo.isEnabled())
        combo.setCurrentIndex(combo.findData('expandable'))
        self.assertEqual(Settings.store.get(PREFIX + '/cuda_allocator'), 'expandable')
        task = self.start_run(dock)
        self.assertEqual(task.kwargs['allocator_mode'], 'expandable')
        self.assertFalse(combo.isEnabled())
        task.taskTerminated.emit()
        pump()
        self.assertTrue(combo.isEnabled())
        # The environment override wins over the control, as it always did,
        # and is part of what the run takes.
        allocator = module('core.cuda_allocator')
        with patch.dict(os.environ, {allocator.ENV_OVERRIDE: 'standard'}):
            task = self.start_run(dock)
        self.assertEqual(task.kwargs['allocator_mode'], 'standard')
        task.taskCompleted.emit()
        pump()
        # A run that could not be queued leaves the choice usable.
        with patch.object(panel_module.QgsApplication, 'taskManager') as manager:
            manager.return_value.addTask.return_value = 0
            dock._run()
        self.assertFalse(dock._running)
        self.assertTrue(combo.isEnabled())

    def test_the_run_of_the_panel_applies_the_choice_of_its_start(self):
        """The whole way: the panel makes the real task with its choice
        ("standard"); the setting says something else by the time the task
        loads its model (changed by another panel, a script, or Processing
        options); the backend applies "standard"."""
        allocator = module('core.cuda_allocator')
        key = PREFIX + '/cuda_allocator'
        applied, messages = [], []

        class Backend:
            allocator_mode = None

            def load(self, device):
                torch = types.SimpleNamespace(_C=types.SimpleNamespace(
                    _accelerator_setAllocatorSettings=lambda setting: None), uint8='uint8',
                    empty=lambda *args, **kwargs: object())
                applied.append(allocator.configure_cuda_allocator(
                    torch, messages.append, mode=self.allocator_mode))
                raise RuntimeError('the stand-in stops after the allocator')

            def unload(self):
                pass
        self.start_plugin()
        dock = self.open('airborne')
        dock.allocator_combo.setCurrentIndex(dock.allocator_combo.findData('standard'))
        with patch.dict(os.environ):
            for name in (allocator.ENV_OVERRIDE, 'PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'):
                os.environ.pop(name, None)
            with patch.object(tasks, 'ClassificationTask', REAL_TASK):
                dock.gpu_check.setChecked(True)
                dock.files = [Path(self.folder) / 'tile.las']
                dock.output_widget.setFilePath(self.folder)
                dock._check_model()
                dock._update_run_button()
                dock._run()
            task = dock.task
            self.assertIsInstance(task, REAL_TASK)
            self.assertEqual(task.allocator_mode, 'standard')
            # The model is loaded later; the setting has changed meanwhile.
            Settings.store[key] = 'expandable'
            with contextlib.ExitStack() as loading:
                for patcher in (
                        patch('qgis.core.QgsSettings', Settings),
                        # The task imports laspy before anything else; no file is read here.
                        patch.dict(sys.modules, {'laspy': types.ModuleType('laspy')}),
                        patch.object(allocator, '_PLATFORM_UNSUPPORTED', False),
                        patch.dict(allocator._active),
                        patch.object(tasks, '_get_torch'),
                        patch.object(tasks, 'validate_output_paths'),
                        patch.object(tasks.ModelManager, 'get_model_path',
                                     return_value=Path('unused.pt')),
                        patch.object(tasks, 'create_backend', return_value=Backend())):
                    loading.enter_context(patcher)
                self.assertEqual(allocator.preferred_mode(), 'expandable')
                self.assertFalse(task.run())
            self.assertIn('stops after the allocator', task.error_message or '')
        self.assertEqual(applied, ['standard'])
        self.assertIn('standard allocator (plugin setting)', messages[0])
        dock._on_task_terminated()
        pump()


class QuietCheckInATask(unittest.TestCase):
    """CL-04: opening a members' classifier never waits for the licence service."""

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix='alc_check_')
        self.licence = LicenceFile(self.folder)
        self.relay = StandInRelay()
        self.relay.add_key('RAIL-KEY', limit=1, entitlements=['railway'])
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        # The key is on this computer before QGIS starts, so the buttons say
        # what the licence says (an activation in the licence window refreshes
        # them; a check that ends compares them with the licence, see
        # plugin._locks_on_screen_differ).
        licence.activate('RAIL-KEY')
        self.iface = Interface()
        self.plugin = plugin_module.AerialLidarClassifierPlugin(self.iface)
        self.plugin.initGui()
        self.stack = contextlib.ExitStack()
        # No panel here: the click stops where the environment is asked for.
        self.opened = []
        self.stack.enter_context(patch.object(self.plugin, '_deps_ready', lambda: False))
        self.stack.enter_context(patch.object(self.plugin, '_ensure_dependencies',
                                              lambda: self.opened.append('setup')))
        self.stack.enter_context(patch.object(self.plugin, '_show_access_dialog',
                                              lambda classifier: self.opened.append('locked')))
        self.refreshed = []
        original = self.plugin.refresh_locks
        self.stack.enter_context(patch.object(
            self.plugin, 'refresh_locks',
            lambda: (self.refreshed.append(threading.current_thread() is threading.main_thread()),
                     original())[1]))

    def tearDown(self):
        self.stack.close()
        if self.plugin is not None:
            self.plugin.unload()
        wait_for(lambda: not self.checks(), 20)
        self.relay.stop()
        os.environ['ALC_LICENCE_RELAY'] = DEAD_RELAY
        self.licence.restore()
        shutil.rmtree(self.folder, ignore_errors=True)

    @staticmethod
    def checks():
        return getattr(plugin_module, '_CHECK_TASKS', ())

    def due(self):
        """The last answer of the licence service is 31 days old: a check is due."""
        state = json.loads(self.licence.path.read_text(encoding='utf-8'))
        for entry in state['licences']:
            entry['validated_at'] = entry['asked_at'] = time.time() - 31 * 86400
        self.licence.path.write_text(json.dumps(state), encoding='utf-8')

    def heartbeat(self, action, done, limit=40.0):
        from qgis.PyQt.QtCore import QTimer
        ticks = []
        timer = QTimer()
        timer.setInterval(50)
        timer.timeout.connect(lambda: ticks.append(time.monotonic()))
        timer.start()
        start = time.monotonic()
        action()
        returned = time.monotonic() - start
        while not done() and time.monotonic() - start < limit:
            app.processEvents()
            time.sleep(0.005)
        end = time.monotonic()
        timer.stop()
        moments = [start] + ticks + [end]
        return returned, end - start, ticks, max(b - a for a, b in zip(moments, moments[1:]))

    def test_a_silent_licence_service_does_not_stop_the_window(self):
        import socket
        self.due()
        self.relay.stop()
        listener = socket.socket()
        listener.bind(('127.0.0.1', 0))
        listener.listen(8)
        held = []

        def accept():
            try:
                while True:
                    held.append(listener.accept()[0])       # taken, never answered
            except OSError:
                pass
        threading.Thread(target=accept, daemon=True).start()
        os.environ['ALC_LICENCE_RELAY'] = f'http://127.0.0.1:{listener.getsockname()[1]}'
        try:
            with patch.object(module('core.licence_config'), 'BACKGROUND_TIMEOUT_MS', 3000):
                returned, spent, ticks, silence = self.heartbeat(
                    lambda: self.plugin.open_classifier('railway'),
                    lambda: bool(held) and not self.checks())
            print(f'RESULT heartbeat members classifier opened, silent service: returned after '
                  f'{returned:.3f} s, check over after {spent:.3f} s, {len(ticks)} ticks of 50 ms, '
                  f'longest silence {silence:.3f} s')
            # Without a task the click returns after the time-out (3 s) and no
            # timer fires meanwhile: the limits leave room for a busy computer.
            self.assertLess(returned, 1.0)
            self.assertEqual(self.opened, ['setup'])              # the click went on at once
            self.assertGreaterEqual(spent, 2.5)
            self.assertGreaterEqual(len(ticks), int(spent / 0.05 * 0.3))
            self.assertLess(silence, 1.0)
            # No answer changes nothing.
            self.assertFalse(registry.RAILWAY.locked)
            self.assertEqual(self.refreshed, [])
        finally:
            listener.close()
            for connection in held:
                connection.close()

    def test_the_answer_reaches_the_buttons_and_nothing_is_asked_for_nothing(self):
        # Nothing due (the key was checked just now): no task, no request.
        asked = len(self.relay.requests)
        self.plugin.open_classifier('railway')
        self.assertEqual(len(self.checks()), 0)
        pump(0.3)
        self.assertEqual(len(self.relay.requests), asked)
        # Due, and the key was disabled meanwhile: the check runs in a task
        # (never in the thread of the QGIS window) and the buttons follow.
        threads = []

        def quiet_check():
            threads.append(threading.current_thread() is threading.main_thread())
            REAL_QUIET_CHECK()
        self.due()
        self.relay.keys['RAIL-KEY']['status'] = 'disabled'
        with patch.object(licence, 'refresh_quietly', quiet_check):
            self.plugin.open_classifier('railway')
            self.assertEqual(len(self.checks()), 1)
            self.assertFalse(registry.RAILWAY.locked)             # until the answer
            self.assertTrue(wait_for(lambda: not self.checks(), 20))
        self.assertEqual(threads, [False])
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(self.refreshed, [True])
        self.assertEqual(self.relay.requests.count(('POST', '/v1/validate')), 1)
        # No licence on this computer: nothing is started and nobody is asked.
        self.licence.write([])
        licence._LAST_READ.clear()
        asked = len(self.relay.requests)
        self.plugin.open_classifier('railway')
        self.plugin.open_classifier('power_lines')
        self.assertEqual(len(self.checks()), 0)
        pump(0.3)
        self.assertEqual(len(self.relay.requests), asked)

    def test_a_damaged_licence_file_is_said_at_start_and_nobody_is_asked(self):
        """CL-07: a damaged licence file locks the members' models. A QGIS
        started after the damage says so in plain view, from the file alone."""
        self.licence.path.write_text('{"version": 2, "instance_name": ', encoding='utf-8')
        licence._LAST_READ.clear()
        asked = len(self.relay.requests)
        iface = Interface()
        plugin = plugin_module.AerialLidarClassifierPlugin(iface)
        plugin.initGui()
        try:
            said = [item.text() for item in iface.bar.items()]
            self.assertEqual(len([text for text in said if 'damaged' in text]), 1, said)
            self.assertIn("Licence of the members' models", ' '.join(said))
            self.assertTrue(registry.RAILWAY.locked)
            pump(0.3)
            self.assertEqual(len(self.relay.requests), asked)
            self.assertEqual(len(plugin_module._PLACES_TASKS), 0)
        finally:
            plugin.unload()
        # A licence file that is fine, or none: nothing is said.
        for text in (None, json.dumps({'version': 2, 'instance_name': 'QGIS test0001', 'licences': []})):
            if text is None:
                self.licence.path.unlink()
            else:
                self.licence.path.write_text(text, encoding='utf-8')
            licence._LAST_READ.clear()
            iface = Interface()
            plugin = plugin_module.AerialLidarClassifierPlugin(iface)
            plugin.initGui()
            try:
                self.assertEqual([item.text() for item in iface.bar.items()], [])
            finally:
                plugin.unload()
        self.assertEqual(len(self.relay.requests), asked)

    def test_the_plugin_unloaded_during_the_check(self):
        self.due()
        self.relay.delay_s = 1.0
        self.plugin.open_classifier('railway')
        self.assertEqual(len(self.checks()), 1)
        self.plugin.unload()
        self.plugin = None
        self.assertTrue(wait_for(lambda: not self.checks(), 20))
        pump(0.2)
        self.assertEqual(self.refreshed, [])
        # The answer is on the licence file all the same.
        entry = licence.licences()[0]
        self.assertGreater(entry['validated_at'], time.time() - 60)


class WhatIsShownFollowsTheQuietCheck(unittest.TestCase):
    """The quiet check of the licence runs in a task when a members'
    classifier is clicked. When its answer changes the lock of that
    classifier, what is on screen follows by itself: the classification
    panel, the access notice, the Setup panel. One click is enough, nothing
    is brought in front, and a panel showing another classifier is left as
    it is. Real plugin, panel and notice; the licence service is the
    stand-in, answering after a moment."""

    DELAY = 0.6

    def setUp(self):
        Settings.store = {}
        FakeTask.made.clear()
        self.folder = tempfile.mkdtemp(prefix='alc_follow_')
        self.licence = LicenceFile(self.folder)
        self.relay = StandInRelay()
        self.relay.add_key('RAIL-KEY', limit=1, entitlements=['railway'])
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        self.stack = contextlib.ExitStack()
        readiness.litept_dependency_status.cache_clear()
        self.stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
        self.stack.enter_context(patch.object(readiness, 'litept_dependency_status', return_value=(True, '')))
        self.stack.enter_context(patch.object(panel_module.ModelManager, 'is_model_available', return_value=True))
        self.stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value=GPU))
        self.stack.enter_context(patch.object(tasks, 'ClassificationTask', FakeTask))
        self.iface = Interface()
        self.iface.window.resize(1400, 900)
        self.iface.window.show()
        self.plugin = plugin_module.AerialLidarClassifierPlugin(self.iface)
        self.plugin.initGui()
        self.plugin._deps_available = True
        licence.activate('RAIL-KEY')
        self.railway = registry.get_classifier('railway')
        self.timers = []
        self.relay.delay_s = self.DELAY

    def tearDown(self):
        for timer in self.timers:
            timer.stop()
        self.relay.delay_s = 0.0
        notice = getattr(self.plugin, '_access_notice', None)
        if notice is not None:
            notice['dialog'].reject()
        self.plugin.unload()
        wait_for(lambda: not getattr(plugin_module, '_CHECK_TASKS', ()), 20)
        pump()
        self.stack.close()
        readiness.litept_dependency_status.cache_clear()
        self.relay.stop()
        os.environ['ALC_LICENCE_RELAY'] = DEAD_RELAY
        self.licence.restore()
        self.iface.window.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    # ---- the licence on this computer, and at the service --------------
    def stored(self, **changes):
        state = json.loads(self.licence.path.read_text(encoding='utf-8'))
        state['licences'][0].update(changes)
        self.licence.path.write_text(json.dumps(state), encoding='utf-8')
        licence._LAST_READ.clear()

    def ended_here_extended_at_the_service(self):
        """The key ended on this computer; its holder has extended it since."""
        now = time.time()
        self.stored(status='expired', reason='This licence has reached its end date.',
                    expires_at=now - 20 * 86400, validated_at=now - 2 * 86400,
                    asked_at=now - 2 * 86400)
        self.relay.keys['RAIL-KEY']['expires_at'] = now + 300 * 86400
        self.assertTrue(self.railway.locked)
        self.assertTrue(licence.check_due())

    def active_here_revoked_at_the_service(self):
        now = time.time()
        self.stored(validated_at=now - 31 * 86400, asked_at=now - 31 * 86400)
        self.relay.keys['RAIL-KEY']['status'] = 'disabled'
        self.assertFalse(self.railway.locked)
        self.assertTrue(licence.check_due())

    def in_grace_here_past_it_at_the_service(self):
        now = time.time()
        self.stored(expires_at=now - 5 * 86400, validated_at=now - 2 * 86400,
                    asked_at=now - 2 * 86400)
        self.relay.keys['RAIL-KEY']['expires_at'] = now - 20 * 86400
        self.assertFalse(self.railway.locked)
        self.assertTrue(licence.check_due())

    # ---- helpers ----------------------------------------------------------
    def checked(self):
        return wait_for(lambda: not plugin_module._CHECK_TASKS, 30)

    def window_messages(self):
        return [f'{item.title()} {item.text()}' for item in self.iface.bar.items()]

    @contextlib.contextmanager
    def front_watched(self, dock):
        """Within the block: every call that would bring the panel in front."""
        calls = []
        with contextlib.ExitStack() as stack:
            for name in ('show', 'raise_', 'activateWindow', 'setFocus'):
                stack.enter_context(patch.object(
                    dock, name, lambda *args, _name=name, **kwargs: calls.append(_name)))
            yield calls

    def later(self, seconds, callback):
        from qgis.PyQt.QtCore import QTimer
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(callback)
        timer.start(int(seconds * 1000))
        self.timers.append(timer)
        return timer

    def no_environment(self, real_setup=False):
        """PyTorch is not installed: a click opens Setup, or the access notice."""
        self.plugin._deps_available = False
        self.opened = []
        self.stack.enter_context(patch.object(self.plugin, '_deps_ready', lambda: False))
        if not real_setup:
            self.stack.enter_context(patch.object(
                self.plugin, '_ensure_dependencies', lambda: self.opened.append('setup')))

    @staticmethod
    def panel_state(dock):
        """Everything of the panel a user would see change."""
        return {
            'classifier': dock.classifier_id, 'title': dock.windowTitle(),
            'header': dock.classifier_label.text(), 'status': dock.model_label.text(),
            'line': dock.current_file_label.text(), 'lock': dock.lock_overlay.isHidden(),
            'files': list(dock.files), 'rows': dock.file_list.count(),
            'folder': dock.output_widget.filePath(), 'suffix': dock.suffix_edit.text(),
            'field': dock.field_edit.text(), 'gpu': dock.gpu_check.isChecked(),
            'run': dock.run_btn.isEnabled(), 'cancel': dock.cancel_btn.isEnabled(),
            'running': dock._running, 'visible': dock.isVisible(),
            'progress': dock.progress_bar.isHidden(),
            'controls': [widget.isEnabled() for widget in dock._lockable],
            'messages': [item.text() for item in dock.message_bar.items()],
        }

    def fill(self, dock):
        dock.gpu_check.setChecked(True)
        dock.files = [Path(self.folder) / 'tile.las']
        dock.output_widget.setFilePath(self.folder)
        dock.suffix_edit.setText('_mine')
        dock._check_model()
        dock._update_run_button()

    # ---- the classification panel ----------------------------------------
    def test_the_panel_unlocks_by_itself_when_the_key_was_extended(self):
        self.ended_here_extended_at_the_service()
        self.plugin.open_classifier('railway')
        dock = self.plugin.dock
        action = self.plugin.classifier_actions['railway']
        # At once, on what the licence file says: locked, with the lock screen.
        self.assertEqual(dock.classifier_id, 'railway')
        self.assertFalse(dock.lock_overlay.isHidden())
        self.assertFalse(dock.run_btn.isEnabled())
        self.assertIn('members only', dock.classifier_label.text())
        self.assertIn('members only', action.text())
        self.assertEqual(len(plugin_module._CHECK_TASKS), 1)
        self.fill(dock)
        with self.front_watched(dock) as front:
            self.assertTrue(self.checked())
            pump()
        # The answer: unlocked, on the same click.
        self.assertFalse(self.railway.locked)
        self.assertTrue(dock.lock_overlay.isHidden())
        self.assertNotIn('members only', dock.classifier_label.text())
        self.assertNotIn('members only', action.text())
        self.assertNotIn('Members only', dock.model_label.text())
        self.assertTrue(dock.status_row.isVisibleTo(dock))
        for widget in dock._lockable:
            self.assertTrue(widget.isEnabled(), widget)
        self.assertTrue(dock.run_btn.isEnabled(), dock.current_file_label.text())
        self.assertIn('Ready', dock.current_file_label.text())
        self.assertEqual(dock.files, [Path(self.folder) / 'tile.las'])
        self.assertEqual(front, [])                               # nothing brought in front
        said = [text for text in self.window_messages() if 'is unlocked' in text]
        self.assertEqual(len(said), 1, self.window_messages())
        self.assertIn(self.railway.display_name, said[0])

    def test_the_panel_locks_by_itself_when_the_key_was_revoked_or_its_grace_ended(self):
        for name, prepare, reason in (
                ('revoked', self.active_here_revoked_at_the_service, 'disabled'),
                ('end of grace', self.in_grace_here_past_it_at_the_service,
                 'days of grace ended on')):
            with self.subTest(case=name):
                self.relay.keys['RAIL-KEY'].update(status='active', expires_at=None)
                self.stored(status='active', expires_at=None, validated_at=time.time(),
                            asked_at=time.time())
                self.plugin.refresh_locks()
                self.iface.bar.clearWidgets()
                prepare()
                self.plugin.open_classifier('railway')
                dock = self.plugin.dock
                if not dock.isVisible():                          # hidden by the second click
                    self.plugin.open_classifier('railway')
                self.fill(dock)
                self.assertTrue(dock.lock_overlay.isHidden())
                self.assertTrue(dock.run_btn.isEnabled(), dock.current_file_label.text())
                with self.front_watched(dock) as front:
                    self.assertTrue(self.checked())
                    pump()
                self.assertTrue(self.railway.locked)
                self.assertFalse(dock.lock_overlay.isHidden())
                self.assertFalse(dock.run_btn.isEnabled())
                self.assertIn('members only', dock.classifier_label.text())
                self.assertIn('members only', self.plugin.classifier_actions['railway'].text())
                for widget in dock._lockable:
                    self.assertFalse(widget.isEnabled(), widget)
                self.assertEqual(dock.classifier_id, 'railway')
                self.assertEqual(dock.files, [Path(self.folder) / 'tile.las'])   # nothing lost
                self.assertEqual(front, [])
                said = [text for text in self.window_messages() if 'no longer active' in text]
                self.assertEqual(len(said), 1, self.window_messages())
                self.assertIn(reason, said[0])
                self.assertIn("Licence of the members' models", said[0])
                self.assertNotIn(chr(0x2014), said[0])

    def test_a_panel_on_another_classifier_is_left_as_it_is(self):
        """The user clicked Railway, then Airborne, before the answer came.
        The answer changes the Railway button; the Airborne panel, idle or in
        the middle of a run, is not touched."""
        for name, prepare, locked_after, running in (
                ('unlocked meanwhile', self.ended_here_extended_at_the_service, False, False),
                ('locked meanwhile', self.active_here_revoked_at_the_service, True, False),
                ('locked meanwhile, during a run', self.active_here_revoked_at_the_service, True, True)):
            with self.subTest(case=name):
                self.relay.keys['RAIL-KEY'].update(status='active', expires_at=None)
                self.stored(status='active', expires_at=None, validated_at=time.time(),
                            asked_at=time.time())
                self.plugin.refresh_locks()
                prepare()
                self.plugin.open_classifier('railway')
                self.assertEqual(len(plugin_module._CHECK_TASKS), 1)
                self.plugin.open_classifier('airborne')           # the user moves on
                dock = self.plugin.dock
                self.assertEqual(dock.classifier_id, 'airborne')
                self.fill(dock)
                if running:
                    with patch.object(panel_module.QgsApplication, 'taskManager',
                                      return_value=FakeManager()):
                        dock._run()
                    self.assertTrue(dock._running)
                pump()
                before = self.panel_state(dock)
                checked = self.plugin.classifier_actions['airborne'].isChecked()
                self.assertTrue(checked)
                self.assertEqual(len(plugin_module._CHECK_TASKS), 1)   # the answer is still to come
                with self.front_watched(dock) as front:
                    self.assertTrue(self.checked())
                    pump()
                self.assertEqual(self.railway.locked, locked_after)
                self.assertEqual(self.panel_state(dock), before)
                self.assertEqual(front, [])
                self.assertTrue(self.plugin.classifier_actions['airborne'].isChecked())
                self.assertFalse(self.plugin.classifier_actions['railway'].isChecked())
                # The Railway button says the new state.
                self.assertEqual('members only' in self.plugin.classifier_actions['railway'].text(),
                                 locked_after)
                if running:
                    FakeTask.made[-1].taskCompleted.emit()
                    pump()
                    self.assertFalse(dock._running)
                dock.files = []

    # ---- before the environment is installed -----------------------------
    def test_the_access_notice_gives_way_when_the_key_was_extended(self):
        """PyTorch is not installed and the key ended here: the click shows the
        access notice. The check finds the key extended: the notice goes by
        itself and the click goes on to Setup, as for an unlocked classifier."""
        self.no_environment()
        self.ended_here_extended_at_the_service()
        seen = {}

        def look():
            shown = self.plugin._access_notice
            seen['open'] = shown is not None and shown['dialog'].isVisible()
            if shown is not None:
                seen['checking'] = (not shown['checking'].isHidden(), shown['checking'].text())
                seen['title'] = shown['dialog'].windowTitle()

        def give_up():
            shown = getattr(self.plugin, '_access_notice', None)
            if shown is not None:
                seen['closed by the test'] = True
                shown['dialog'].reject()
        self.later(0.2, look)
        self.later(15, give_up)
        self.plugin.open_classifier('railway')                    # one click
        self.assertNotIn('closed by the test', seen)
        self.assertIs(seen.get('open'), True)
        self.assertEqual(seen['checking'][0], True)
        self.assertIn('Checking the licence', seen['checking'][1])
        self.assertEqual(seen['title'], self.railway.display_name)
        self.assertFalse(self.railway.locked)
        self.assertIsNone(self.plugin._access_notice)
        self.assertEqual(self.opened, ['setup'])
        self.assertEqual(self.plugin._pending_open, ('classifier', 'railway'))
        self.assertNotIn('members only', self.plugin.classifier_actions['railway'].text())
        self.assertEqual(len([text for text in self.window_messages() if 'is unlocked' in text]), 1)

    def test_the_access_notice_stays_when_the_key_is_still_ended(self):
        self.no_environment()
        self.ended_here_extended_at_the_service()
        self.relay.keys['RAIL-KEY']['expires_at'] = time.time() - 20 * 86400   # not extended
        seen = {}

        def look(name):
            shown = self.plugin._access_notice
            seen[name] = (shown is not None and shown['dialog'].isVisible(),
                          shown is not None and not shown['checking'].isHidden())

        def close():
            self.plugin._access_notice['dialog'].reject()
        self.later(0.2, lambda: look('during the check'))
        self.later(self.DELAY + 1.5, lambda: look('after the answer'))
        self.later(self.DELAY + 1.7, close)
        self.plugin.open_classifier('railway')
        self.assertEqual(seen['during the check'], (True, True))
        self.assertEqual(seen['after the answer'], (True, False))  # still there, no longer "checking"
        self.assertTrue(self.railway.locked)
        self.assertEqual(self.opened, [])
        self.assertIsNone(self.plugin._pending_open)

    def test_the_setup_panel_gives_way_to_the_notice_when_the_key_was_revoked(self):
        """PyTorch is not installed and the key is active here: the click opens
        Setup. The check finds the key revoked: Setup gives way to the access
        notice (installing first would only delay it), with the reason said."""
        self.no_environment(real_setup=True)
        self.active_here_revoked_at_the_service()
        seen = {}

        def look():
            shown = self.plugin._access_notice
            if shown is not None and 'notice' not in seen:
                seen['notice'] = (shown['dialog'].isVisible(), shown['classifier_id'],
                                  not shown['checking'].isHidden())
                shown['dialog'].reject()
        from qgis.PyQt.QtCore import QTimer
        watcher = QTimer()
        watcher.timeout.connect(look)
        watcher.start(50)
        self.timers.append(watcher)
        self.plugin.open_classifier('railway')
        setup = self.plugin._deps_dock
        self.assertIsNotNone(setup)
        self.assertTrue(setup.isVisible())
        self.assertEqual(self.plugin._pending_open, ('classifier', 'railway'))
        self.assertTrue(self.checked())
        self.assertTrue(wait_for(lambda: 'notice' in seen, 10))
        pump()
        self.assertEqual(seen['notice'], (True, 'railway', False))
        self.assertTrue(self.railway.locked)
        self.assertIsNone(self.plugin._deps_dock)
        self.assertIsNone(self.plugin._pending_open)
        said = [text for text in self.window_messages() if 'no longer active' in text]
        self.assertEqual(len(said), 1, self.window_messages())
        self.assertIn('disabled', said[0])

    def test_the_setup_panel_stays_when_the_user_has_gone_on(self):
        """The same answer, but the user has meanwhile asked for another
        classifier, or started the installation: Setup is left alone."""
        for name in ('another classifier', 'installing'):
            with self.subTest(case=name):
                self.relay.keys['RAIL-KEY'].update(status='active', expires_at=None)
                self.stored(status='active', expires_at=None, validated_at=time.time(),
                            asked_at=time.time())
                self.plugin.refresh_locks()
                if name == 'another classifier':
                    self.no_environment(real_setup=True)
                self.active_here_revoked_at_the_service()
                self.plugin.open_classifier('railway')
                setup = self.plugin._deps_dock
                self.assertTrue(setup.isVisible())
                if name == 'another classifier':
                    self.plugin.open_classifier('airborne')
                    pending = ('classifier', 'airborne')
                else:
                    self.plugin._deps_worker = types.SimpleNamespace(
                        isRunning=lambda: True, cancel=lambda: None,
                        progress=types.SimpleNamespace(disconnect=lambda *args: None),
                        completed=types.SimpleNamespace(disconnect=lambda *args: None))
                    pending = ('classifier', 'railway')
                self.assertTrue(self.checked())
                pump(0.3)
                self.assertTrue(self.railway.locked)
                self.assertIs(self.plugin._deps_dock, setup)
                self.assertTrue(setup.isVisible())
                self.assertEqual(self.plugin._pending_open, pending)
                self.assertIsNone(self.plugin._access_notice)
                self.plugin._deps_worker = None


if __name__ == '__main__':
    suite = unittest.TestSuite()
    for case in (KeyEndsDuringARun, ShowLogOfARunNotice, UnloadDuringARun, FreePlacesAtStart,
                 RunLockAcrossReload, AllocatorDuringARun, QuietCheckInATask,
                 WhatIsShownFollowsTheQuietCheck):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    app.exitQgis()
    sys.exit(0 if result.wasSuccessful() else 1)
