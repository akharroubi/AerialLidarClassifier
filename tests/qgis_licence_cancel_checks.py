"""QGIS closes during a request to the licence service.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
The licence service is a stand-in on this computer (licence_stand_in.py):
no internet, no account. Every test has its own licence file and its own
stand-in, so nothing of the user's is read or written.

A request of the licence window, the quiet check and the freeing of the
places at start each run in a task of QGIS. While one waits for the
licence service, QGIS asks before it closes whether its active tasks
should be cancelled. "Yes" cancels them (QgsTaskManager.cancelAll): the
request must then stop waiting at once, so that QGIS can close, and write
nothing more.

Each check starts a real request with the real task manager, the stand-in
keeping the request without answering (as a slow service does), then
cancels the tasks as QGIS does and looks at:

- how long the task takes to end (the service still has not answered);
- the licence file: as it was when the request left (for a removal, the
  key already moved to "leaving", which is written before the service is
  asked);
- what the window reports for the case where QGIS stays open;
- the next start, in the two cases the computer cannot tell apart: the
  service received the request and did what it asks (its answer was not
  waited for), or the request never reached it. In both, this computer and
  the stand-in agree again: an activation takes one place and the same one,
  the place of a removed key is freed, the places of a key are freed once.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from unittest.mock import patch  # noqa: E402

from qgis.core import QgsApplication  # noqa: E402

from licence_stand_in import StandInRelay  # noqa: E402

app = base.app
module = base.module
registry = base.registry
licence = module('utils.licence')
licence_config = module('core.licence_config')
dialog_module = module('dialogs.licence_dialog')
plugin_module = module('plugin')
DAY = 86400.0
# QGIS can close "at once": the task of a cancelled request ends within this
# long, while the service still keeps the request (measured: a few hundredths).
AT_ONCE_S = 2.0
STOPPED_TEXT = ("QGIS cancelled the request before the licence service answered. Nothing was written "
                "on this computer. Try again.")


def pump(condition, limit):
    """Run the events of QGIS until ``condition()`` or ``limit`` seconds."""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return bool(condition())


class CancelledRequests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='alc_licence_cancel_'))
        self.relay = StandInRelay()
        self.relay.add_key('GOOD-KEY', limit=1)
        self.relay.add_key('POWER-ONLY', entitlements=['power_lines'])
        self.base = self.relay.start()
        self._saved = {name: os.environ.get(name) for name in ('ALC_LICENCE_RELAY', 'ALC_LICENCE_STATE')}
        os.environ['ALC_LICENCE_RELAY'] = self.base
        self.use_state('licence.json')
        self.manager = QgsApplication.taskManager()
        self.assertEqual(self.manager.countActiveTasks(), 0)
        self._patches = [
            patch.object(dialog_module.LicenceDialog, '_confirm_removal', lambda dialog, entry: True),
            patch.object(dialog_module.LicenceDialog, '_confirm_free', lambda dialog, key: True)]
        for item in self._patches:
            item.start()
        self.reports = []

    def tearDown(self):
        hold, self.relay.hold = self.relay.hold, None
        if hold is not None:
            hold.set()
        pump(lambda: self.manager.countActiveTasks() == 0, 30)
        for item in self._patches:
            item.stop()
        self.relay.stop()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        shutil.rmtree(self.folder, ignore_errors=True)

    # ---- helpers -------------------------------------------------------
    def use_state(self, name):
        """Another licence file = another computer for the stand-in."""
        os.environ['ALC_LICENCE_STATE'] = str(self.folder / name)

    def file(self):
        """The licence file, byte for byte (None when there is none)."""
        path = licence.state_path()
        return path.read_bytes() if path.exists() else None

    def state(self):
        content = self.file()
        return json.loads(content.decode('utf-8')) if content else {'licences': [], 'instance_name': ''}

    def places(self, key):
        return dict(self.relay.keys[key]['instances'])

    def window(self):
        dialog = dialog_module.LicenceDialog()
        dialog.reported.connect(lambda text, is_error: self.reports.append((text, is_error)))
        dialog.show()
        self.addCleanup(dialog.deleteLater)
        return dialog

    def cancel_as_qgis_does(self, start, path, what, keep_every_request=True):
        """``start()`` a request, which the service keeps without answering;
        then cancel the tasks as "Yes" to QGIS's "Active Tasks" question does.
        The task must end at once and the licence file stay as it was when
        the request left. Returns that file."""
        if keep_every_request:
            self.relay.hold = threading.Event()
        waiting = len(self.relay.held)
        start()
        self.assertTrue(pump(lambda: len(self.relay.held) > waiting, 30), f'{what}: nothing was asked')
        self.assertEqual(self.relay.held[-1], path)
        self.assertEqual(self.manager.countActiveTasks(), 1)
        when_it_left = self.file()
        began = time.monotonic()
        self.manager.cancelAll()
        self.assertTrue(pump(lambda: self.manager.countActiveTasks() == 0, 30),
                        f'{what}: the task did not end')
        took = time.monotonic() - began
        # The service has still not answered, nor even looked at the request.
        self.assertEqual(len(self.relay.released), waiting)
        self.assertLess(took, AT_ONCE_S, f'{what}: QGIS waited {took:.1f} s for the cancelled task')
        pump(lambda: False, 0.2)
        self.assertEqual(self.file(), when_it_left, f'{what}: the licence file changed after the cancel')
        print(f'MEASURE {what}: no active task {took:.2f} s after the cancel, the service still '
              'keeping the request', flush=True)
        return when_it_left

    def let_the_service_go_on(self, received):
        """The request kept by the service is handled now (``received``: it
        does what was asked, and nobody waits for the answer) or was lost on
        the way. Either way nothing reaches the licence file."""
        before = self.file()
        self.relay.lose_held = not received
        hold, self.relay.hold = self.relay.hold, None
        hold.set()
        self.assertTrue(pump(lambda: len(self.relay.released) == len(self.relay.held), 30))
        self.assertEqual(self.relay.released[-1][1], 'handled' if received else 'lost')
        pump(lambda: False, 0.2)
        self.assertEqual(self.file(), before)
        self.relay.lose_held = False

    def next_start(self):
        """What the plugin does when QGIS starts: nothing remembered from the
        session before, the places of removed keys freed in a task, and the
        quiet check when one is due."""
        licence._LAST_READ.clear()
        for shared in (licence._FREEING, licence._ASKING, licence._ACTIVATING):
            self.assertEqual(set(shared), set(), 'a cancelled request left a mark in memory')
        if licence.pending_removals():
            freeing = plugin_module._FreePlacesTask()
            plugin_module._PLACES_TASKS.add(freeing)
            self.manager.addTask(freeing)
            self.assertTrue(pump(lambda: self.manager.countActiveTasks() == 0, 30))
        if licence.check_due():
            check = plugin_module._QuietCheckTask()
            plugin_module._CHECK_TASKS.add(check)
            self.manager.addTask(check)
            self.assertTrue(pump(lambda: self.manager.countActiveTasks() == 0, 30))
        pump(lambda: False, 0.1)

    def age_state(self, days):
        state = self.state()
        for entry in state['licences']:
            entry['validated_at'] = entry['asked_at'] = time.time() - days * DAY
        licence.state_path().write_text(json.dumps(state), encoding='utf-8')

    # ---- activation ----------------------------------------------------
    def activation_cancelled(self, received):
        licence.activate('POWER-ONLY')                  # the label of this installation exists
        before = self.file()
        label = self.state()['instance_name']
        dialog = self.window()
        dialog.key_edit.setText('GOOD-KEY')

        def start():
            dialog.activate_button.click()
            dialog.close()                              # the window is closed, the request goes on
        left = self.cancel_as_qgis_does(start, '/v1/activate', 'activation')
        self.assertEqual(left, before)                  # nothing of the key, before or after
        self.assertEqual(self.reports, [(STOPPED_TEXT, True)])
        self.assertTrue(registry.RAILWAY.locked)
        self.let_the_service_go_on(received)
        self.assertEqual(len(self.places('GOOD-KEY')), 1 if received else 0)
        taken = list(self.places('GOOD-KEY'))
        # The next start asks nothing about a key that is not on this computer.
        asked = len(self.relay.requests)
        self.next_start()
        self.assertEqual(len(self.relay.requests), asked)
        self.assertEqual(self.file(), before)
        # The key entered again: one place, the same one when the service had given it.
        entry = licence.activate('GOOD-KEY')
        self.assertEqual(entry['instance_name'], label)
        self.assertEqual(list(self.places('GOOD-KEY')), [entry['instance_id']])
        if received:
            self.assertEqual([entry['instance_id']], taken)
        self.assertFalse(registry.RAILWAY.locked)

    def test_01_activation_cancelled_and_the_service_never_received_it(self):
        self.activation_cancelled(received=False)

    def test_02_activation_cancelled_and_the_service_received_it(self):
        self.activation_cancelled(received=True)

    def test_03_first_activation_of_a_computer_keeps_its_label_and_its_place(self):
        """No licence file yet: the label of the installation is written
        before the service is asked (as before), so that the place the
        service may have given is found again. The cancel writes nothing."""
        self.assertIsNone(self.file())
        task = dialog_module._RequestTask('Licence: activation', lambda: licence.activate('GOOD-KEY'))
        ended = []
        task.done = ended.append
        dialog_module._TASKS.add(task)
        left = self.cancel_as_qgis_does(lambda: self.manager.addTask(task), '/v1/activate',
                                        'first activation')
        self.assertTrue(pump(lambda: bool(ended), 5))
        self.assertIsInstance(task.error, licence.LicenceCancelled)
        self.assertIsNone(task.result)
        state = json.loads(left.decode('utf-8'))
        self.assertEqual(state['licences'], [])
        self.assertRegex(state['instance_name'], r'^QGIS [0-9a-f]{8}$')
        self.let_the_service_go_on(received=True)
        taken = list(self.places('GOOD-KEY'))
        self.assertEqual(len(taken), 1)
        self.next_start()
        entry = licence.activate('GOOD-KEY')
        self.assertEqual(entry['instance_name'], state['instance_name'])
        self.assertEqual([entry['instance_id']], taken)
        self.assertEqual(list(self.places('GOOD-KEY')), taken)

    # ---- removal -------------------------------------------------------
    def removal_cancelled(self, received):
        entry = licence.activate('GOOD-KEY')
        licence.activate('POWER-ONLY')
        self.assertFalse(registry.RAILWAY.locked)
        dialog = self.window()
        dialog._show_state(select='GOOD-KEY')
        self.assertEqual(dialog.selected_key(), 'GOOD-KEY')

        def start():
            dialog.remove_button.click()
            dialog.close()
        left = self.cancel_as_qgis_does(start, '/v1/deactivate', 'removal')
        # The documented state of a removal whose place is not freed yet: the
        # key is off this computer (written before the service is asked) and
        # listed in "leaving".
        state = json.loads(left.decode('utf-8'))
        self.assertEqual([item['key'] for item in state['licences']], ['POWER-ONLY'])
        self.assertEqual([(item['key'], item['instance_id']) for item in state['leaving']],
                         [('GOOD-KEY', entry['instance_id'])])
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(licence.pending_removals(), 1)
        self.assertEqual(len(self.reports), 1)
        text, is_error = self.reports[0]
        self.assertFalse(is_error)
        self.assertIn('was removed from this computer.', text)
        self.assertIn('QGIS cancelled the request before the licence service answered', text)
        self.assertIn('not free yet', text)
        self.let_the_service_go_on(received)
        self.assertEqual(len(self.places('GOOD-KEY')), 0 if received else 1)
        # The next start frees the place (asked again: already freed is freed).
        self.next_start()
        self.assertEqual(self.places('GOOD-KEY'), {})
        after = self.state()
        self.assertEqual([item['key'] for item in after['licences']], ['POWER-ONLY'])
        self.assertNotIn('leaving', after)
        self.assertEqual(licence.pending_removals(), 0)
        self.assertEqual(len(self.places('POWER-ONLY')), 1)

    def test_04_removal_cancelled_and_the_service_never_received_it(self):
        self.removal_cancelled(received=False)

    def test_05_removal_cancelled_and_the_service_received_it(self):
        self.removal_cancelled(received=True)

    # ---- the places of the other computers -----------------------------
    def freeing_cancelled(self, received):
        licence.activate('GOOD-KEY')                     # its only place, on another computer
        other = list(self.places('GOOD-KEY'))
        self.use_state('this_computer.json')
        licence.activate('POWER-ONLY')
        before = self.file()
        dialog = self.window()
        dialog.key_edit.setText('GOOD-KEY')
        dialog.activate_button.click()
        self.assertTrue(pump(lambda: not dialog.is_busy(), 30))
        self.assertIn('maximum number of computers', dialog.message.text())
        self.assertFalse(dialog.free_button.isHidden())
        self.assertEqual(self.file(), before)

        def start():
            dialog.free_button.click()
            dialog.close()
        left = self.cancel_as_qgis_does(start, '/v1/free-places', 'freeing of the places')
        self.assertEqual(left, before)
        self.assertEqual(self.reports, [(STOPPED_TEXT, True)])
        self.let_the_service_go_on(received)
        record = self.relay.keys['GOOD-KEY']
        self.assertEqual(list(record['instances']), [] if received else other)
        self.assertEqual(len(record['frees']), 1 if received else 0)
        self.next_start()
        # Asked again: places freed by the cancelled request are not counted twice.
        result = licence.free_places('GOOD-KEY')
        self.assertEqual(result, {'freed': 0 if received else 1, 'frees_left': 1})
        self.assertEqual(len(record['frees']), 1)
        entry = licence.activate('GOOD-KEY')
        self.assertEqual(list(record['instances']), [entry['instance_id']])
        self.assertFalse(registry.RAILWAY.locked)

    def test_06_freeing_the_places_cancelled_and_the_service_never_received_it(self):
        self.freeing_cancelled(received=False)

    def test_07_freeing_the_places_cancelled_and_the_service_received_it(self):
        self.freeing_cancelled(received=True)

    # ---- "Check now" ---------------------------------------------------
    def with_a_key_and_a_removal_waiting(self):
        """POWER-ONLY active and last checked 40 days ago; GOOD-KEY removed
        while the service could not be reached (its place still taken)."""
        licence.activate('GOOD-KEY')
        licence.activate('POWER-ONLY')
        self.relay.busy = 1                              # the service does not free the place
        self.assertFalse(licence.deactivate('GOOD-KEY'))
        self.assertEqual(licence.pending_removals(), 1)
        self.assertEqual(len(self.places('GOOD-KEY')), 1)
        state = self.state()
        for entry in state['licences']:
            entry['validated_at'] = entry['asked_at'] = time.time() - 40 * DAY
        for item in state['leaving']:
            item['asked'] = time.time() - 2 * DAY
        licence.state_path().write_text(json.dumps(state), encoding='utf-8')
        licence._LAST_READ.clear()
        self.assertTrue(licence.check_due())
        return self.file()

    def check_cancelled(self, received):
        before = self.with_a_key_and_a_removal_waiting()
        dialog = self.window()

        def start():
            dialog.check_button.click()
            dialog.close()
        # The place of the removed key is asked first.
        left = self.cancel_as_qgis_does(start, '/v1/deactivate', 'Check now')
        self.assertEqual(left, before)
        self.assertEqual(self.reports, [(STOPPED_TEXT, True)])
        checks = len(self.relay.checks)
        self.let_the_service_go_on(received)
        self.assertEqual(len(self.places('GOOD-KEY')), 0 if received else 1)
        self.assertEqual(len(self.relay.checks), checks)     # the key was not asked about
        self.assertTrue(licence.check_due())                 # and is still due
        self.next_start()
        after = self.state()
        self.assertNotIn('leaving', after)
        self.assertEqual(self.places('GOOD-KEY'), {})
        self.assertEqual(len(self.relay.checks), checks + 1)
        self.assertGreater(after['licences'][0]['validated_at'], time.time() - 60)
        self.assertFalse(licence.check_due())

    def test_08_check_now_cancelled_and_the_service_never_received_it(self):
        self.check_cancelled(received=False)

    def test_09_check_now_cancelled_and_the_service_received_it(self):
        self.check_cancelled(received=True)

    def test_10_check_now_cancelled_while_a_key_is_asked_about(self):
        """Cancelled at the second request of the check: the first one was
        answered (the place of the removed key is freed), and that answer is
        not written either. The next start asks again and is told the same."""
        before = self.with_a_key_and_a_removal_waiting()
        task = dialog_module._RequestTask('Licence: check', lambda: licence.refresh(force=True))
        dialog_module._TASKS.add(task)
        gate = threading.Event()
        real_post = licence._post

        def post(path, payload, timeout_ms=None):
            if path == '/v1/validate':
                self.relay.hold = gate               # only this request is kept
            return real_post(path, payload, timeout_ms)
        with patch.object(licence, '_post', post):
            left = self.cancel_as_qgis_does(lambda: self.manager.addTask(task), '/v1/validate',
                                            'Check now, at its second request', keep_every_request=False)
        self.assertEqual(left, before)
        self.assertIsInstance(task.error, licence.LicenceCancelled)
        self.assertEqual(self.places('GOOD-KEY'), {})        # freed by the first request
        self.assertEqual(licence.pending_removals(), 1)      # which this computer did not write
        self.let_the_service_go_on(received=True)
        self.next_start()
        after = self.state()
        self.assertNotIn('leaving', after)
        self.assertFalse(licence.check_due())

    # ---- the tasks the plugin starts by itself --------------------------
    def test_11_the_quiet_check_cancelled(self):
        licence.activate('POWER-ONLY')
        self.age_state(40)
        licence._LAST_READ.clear()
        before = self.file()
        self.assertTrue(licence.check_due())
        for received in (False, True):
            task = plugin_module._QuietCheckTask()
            done = []
            task.done = lambda: done.append(1)
            plugin_module._CHECK_TASKS.add(task)
            left = self.cancel_as_qgis_does(lambda: self.manager.addTask(task), '/v1/validate',
                                            'quiet check')
            self.assertEqual(left, before)
            self.assertTrue(pump(lambda: bool(done), 5))
            self.let_the_service_go_on(received)
            self.assertTrue(licence.check_due())             # asked again at the next check
            self.assertFalse(registry.POWER_LINES.locked)
        self.next_start()
        self.assertFalse(licence.check_due())
        self.assertGreater(self.state()['licences'][0]['validated_at'], time.time() - 60)

    def test_12_the_freeing_of_the_places_at_start_cancelled(self):
        for received in (False, True):
            self.use_state(f'computer_{received}.json')
            entry = licence.activate('GOOD-KEY')
            self.relay.busy = 1
            self.assertFalse(licence.deactivate('GOOD-KEY'))
            before = self.file()
            task = plugin_module._FreePlacesTask()
            freed = []
            task.done = freed.append
            plugin_module._PLACES_TASKS.add(task)
            left = self.cancel_as_qgis_does(lambda: self.manager.addTask(task), '/v1/deactivate',
                                            'freeing of the places at start')
            self.assertEqual(left, before)
            self.assertTrue(pump(lambda: bool(freed), 5))
            self.assertEqual(freed, [False])
            self.assertEqual(licence.pending_removals(), 1)
            self.let_the_service_go_on(received)
            self.assertEqual(entry['instance_id'] in self.places('GOOD-KEY'), not received)
            self.next_start()
            self.assertEqual(self.places('GOOD-KEY'), {})
            self.assertIsNone(self.file())                   # no key, no place to free: no file

    # ---- the wait for another QGIS that holds the licence file ----------
    def test_13_cancelled_while_it_waits_for_the_licence_file(self):
        """Another QGIS holds the lock of the licence file: a request waits
        up to ten seconds for it. Cancelled, it stops waiting; nothing was
        asked and nothing is written."""
        self.cancelled_before_anything_is_written(lambda: licence.activate('GOOD-KEY'))
        licence.activate('GOOD-KEY')                         # nothing is left held
        self.assertEqual(len(self.places('GOOD-KEY')), 1)

    def test_15_removal_cancelled_before_its_first_step_removes_nothing(self):
        """The same wait, for a removal: cancelled before the key is moved
        to "leaving", it removes nothing and frees nothing."""
        self.cancelled_before_anything_is_written(lambda: licence.deactivate('POWER-ONLY'))
        self.assertFalse(registry.POWER_LINES.locked)
        self.assertEqual(licence.pending_removals(), 0)
        self.assertEqual(len(self.places('POWER-ONLY')), 1)

    def cancelled_before_anything_is_written(self, call):
        licence.activate('POWER-ONLY')
        before = self.file()
        asked = len(self.relay.requests)
        lock = licence.hold_file_lock(licence._lock_path(licence.state_path()))
        self.assertIsNotNone(lock)
        try:
            task = dialog_module._RequestTask('Licence: a request', call)
            ended = []
            task.done = ended.append
            dialog_module._TASKS.add(task)
            self.manager.addTask(task)
            end = time.monotonic() + 10
            while not task.ran and time.monotonic() < end:
                time.sleep(0.01)                         # (no events: the window does not read the file)
            self.assertTrue(task.ran)
            time.sleep(0.3)
            began = time.monotonic()
            self.manager.cancelAll()
            # (No window of the plugin is open: nothing here reads the licence
            # file while the events of QGIS run.)
            self.assertTrue(pump(lambda: self.manager.countActiveTasks() == 0, 30))
            took = time.monotonic() - began
            self.assertLess(took, AT_ONCE_S)
        finally:
            licence.release_file_lock(lock)
        self.assertTrue(pump(lambda: bool(ended), 5))
        self.assertIsInstance(task.error, licence.LicenceCancelled)
        self.assertEqual(len(self.relay.requests), asked)
        self.assertEqual(self.file(), before)
        print(f'MEASURE request waiting for the licence file: ended {took:.2f} s after the cancel', flush=True)
        self.next_start()
        self.assertEqual(self.file(), before)

    # ---- nothing changes when QGIS is not closed ------------------------
    def test_14_a_request_that_is_not_cancelled_ends_as_before(self):
        """The same slow service, and nobody cancels: the window waits, then
        says what it said before."""
        dialog = self.window()
        dialog.key_edit.setText('GOOD-KEY')
        self.relay.hold = threading.Event()
        dialog.activate_button.click()
        self.assertTrue(pump(lambda: len(self.relay.held) == 1, 30))
        self.assertTrue(dialog.is_busy())
        self.assertTrue(pump(lambda: False, 0.5) or dialog.is_busy())
        self.assertEqual(self.manager.countActiveTasks(), 1)
        hold, self.relay.hold = self.relay.hold, None
        hold.set()
        self.assertTrue(pump(lambda: not dialog.is_busy(), 30))
        self.assertEqual(dialog.message.text(), 'The key is activated on this computer.')
        self.assertEqual(self.reports, [])                   # the window is open: said in it
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(len(self.places('GOOD-KEY')), 1)


if __name__ == '__main__':
    outcome = unittest.main(verbosity=2, exit=False).result
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave QGIS as QGIS itself does before ending the process: without
    # exitQgis(), QGIS 4 offscreen crashes in os._exit (also with 1.4.2),
    # and the crash would hide behind exit code 0.
    from qgis.core import QgsApplication as _Application
    if _Application.instance() is not None:
        _Application.exitQgis()
    os._exit(0 if outcome.wasSuccessful() else 1)
