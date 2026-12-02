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
            dock.close()
            self.assertTrue(task.isCanceled())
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
        self.assertTrue(task.isCanceled())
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


if __name__ == '__main__':
    suite = unittest.TestSuite()
    for case in (KeyEndsDuringARun, ShowLogOfARunNotice, UnloadDuringARun, FreePlacesAtStart,
                 RunLockAcrossReload):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    app.exitQgis()
    sys.exit(0 if result.wasSuccessful() else 1)
