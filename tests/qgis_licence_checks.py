"""Checks of the licence of the members' models, with real QGIS and Qt.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
The licence service is a stand-in on this computer (licence_stand_in.py):
no internet, no account. Every test has its own licence file and its own
stand-in, so nothing of the user's is read or written.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from dataclasses import replace  # noqa: E402
from unittest.mock import patch  # noqa: E402

from qgis.core import QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback  # noqa: E402

from licence_stand_in import StandInRelay  # noqa: E402

app = base.app
module = base.module
registry = base.registry
processing = base.processing
manager_module = base.manager_module
config = base.config
licence = module('utils.licence')
licence_config = module('core.licence_config')
RAIL = registry.get_model('litept_l_rail_5cm')
DAY = 86400.0


def settle(dialog, timeout=90.0):
    """Let the request of the licence window that is under way end: the window
    asks the licence service in a task and shows the answer when the task ends
    (Qt delivers it from the event loop)."""
    end = time.monotonic() + timeout
    while dialog.is_busy() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return not dialog.is_busy()


def say_why_not_settled(dialog, doing):
    """A request of the licence window did not end: everything that can tell
    why goes to the log before the error is raised. The error is raised in a
    slot (the click of a button), where PyQt ends the process without a
    word: without these lines the log would stop in the middle of a test."""
    import faulthandler
    from qgis.core import QgsApplication
    lines = [f'NOT SETTLED: the request "{doing}" of the licence window did not end.']
    try:
        task = dialog._task
        lines.append(f'  its task: {task!r}, ran {getattr(task, "ran", None)}, '
                     f'status {task.status() if task is not None else None}, '
                     f'error {getattr(task, "error", None)!r}, done set {getattr(task, "done", None) is not None}')
        manager = QgsApplication.taskManager()
        lines.append(f'  task manager: {manager.count()} tasks, {manager.countActiveTasks()} active')
        for other in manager.tasks():
            lines.append(f'    task "{other.description()}" status {other.status()}')
        lines.append('  threads: ' + ', '.join(thread.name for thread in threading.enumerate()))
    except Exception as error:      # the report must not hide the failure it reports
        lines.append(f'  (the report itself failed: {error!r})')
    print('\n'.join(lines), file=sys.stderr, flush=True)
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    sys.stderr.flush()


def waiting_start(original):
    """LicenceDialog._start that returns once the request (and one it starts in
    turn) has ended, for the checks that read the window right after a click."""
    def start(dialog, call, done, doing):
        started = original(dialog, call, done, doing)
        if not getattr(dialog, '_settling', False):
            dialog._settling = True
            try:
                if not settle(dialog):
                    say_why_not_settled(dialog, doing)
                    raise AssertionError('the request of the licence window did not end')
            finally:
                dialog._settling = False
        return started
    return start


class LicenceChecks(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='alc_licence_'))
        self.relay = StandInRelay()
        self.relay.add_key('GOOD-KEY', limit=1)
        self.relay.add_key('TWO-SEATS', limit=2)
        self.relay.add_key('POWER-ONLY', entitlements=['power_lines'])
        self.relay.add_key('RAIL-ONLY', entitlements=['railway'], holder='Rail Holder')
        self.relay.add_key('OTHER-PRODUCT', product_ok=False)
        self.relay.add_key('DISABLED', status='disabled')
        self.relay.add_key('ENDED', expires_at=time.time() - 10)
        self.base = self.relay.start()
        self._saved = {name: os.environ.get(name) for name in ('ALC_LICENCE_RELAY', 'ALC_LICENCE_STATE')}
        os.environ['ALC_LICENCE_RELAY'] = self.base
        self.use_state('licence.json')
        # A removal asks for a confirmation in a window of its own: answered "Remove"
        # here, and checked for itself in test_18.
        self.confirmed = []
        self._confirm = patch.object(
            module('dialogs.licence_dialog').LicenceDialog, '_confirm_removal',
            lambda dialog, entry: self.confirmed.append(entry['key']) or True)
        self._confirm.start()
        dialog_class = module('dialogs.licence_dialog').LicenceDialog
        # The window asks the licence service in a task: the checks that read
        # the window right after a click wait for the answer (see _unwaited
        # for those that look at the window during the request).
        self._start = None
        if hasattr(dialog_class, '_start'):
            self._start = patch.object(dialog_class, '_start', waiting_start(dialog_class._start))
            self._start.start()

    def tearDown(self):
        if self._start is not None:
            self._start.stop()
        self._confirm.stop()
        self.relay.stop()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        shutil.rmtree(self.folder, ignore_errors=True)

    def use_state(self, name):
        """Another licence file = another computer for the relay."""
        os.environ['ALC_LICENCE_STATE'] = str(self.folder / name)

    def age_state(self, days):
        state = json.loads(licence.state_path().read_text(encoding='utf-8'))
        for entry in state['licences']:
            entry['validated_at'] = entry['asked_at'] = time.time() - days * DAY
        licence.state_path().write_text(json.dumps(state), encoding='utf-8')

    def posts(self, path):
        return sum(1 for method, seen in self.relay.requests if method == 'POST' and seen == path)

    # ------------------------------------------------------------------
    def test_01_the_service_of_this_build_and_a_build_without_one(self):
        """This build names its licence service and the pages of its licences.
        Without a service no key is ever asked, and even a licence file on
        disk unlocks nothing."""
        os.environ.pop('ALC_LICENCE_RELAY')
        self.assertTrue(licence_config.RELAY_URL.startswith('https://'))
        self.assertTrue(licence_config.available())
        self.assertEqual(sorted(licence_config.PURCHASE_URLS), ['power_lines', 'railway'])
        for page in (*licence_config.PURCHASE_URLS.values(), licence_config.MANAGE_URL):
            self.assertTrue(page.startswith('https://'), page)
            self.assertNotIn('?', page)                     # plain addresses, no tag
        self.assertEqual(licence_config.purchase_url('railway'), registry.RAILWAY.access_url)
        self.assertEqual(licence_config.purchase_url('power_lines'), registry.POWER_LINES.access_url)
        self.assertNotEqual(registry.RAILWAY.access_url, registry.POWER_LINES.access_url)
        self.assertEqual(licence_config.manage_url(), licence_config.MANAGE_URL)
        with patch.object(licence_config, 'RELAY_URL', ''):
            self.assertFalse(licence_config.available())
            licence.state_path().write_text(json.dumps({
                'key': 'X', 'status': 'active', 'entitlements': ['railway'],
                'validated_at': time.time(), 'expires_at': None}), encoding='utf-8')
            self.assertFalse(licence.entitled('railway'))
            self.assertTrue(registry.RAILWAY.locked)
            self.assertEqual(registry.RAILWAY.list_label, 'Railway classifier (members only)')
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate('GOOD-KEY')
            self.assertEqual(caught.exception.code, 'unavailable')
            notice = module('widgets.lock_overlay').LockNotice()
            notice.set_classifier(registry.RAILWAY)
            self.assertTrue(notice.key_button.isHidden())
            # No licence service: one step only, without a number, and the texts
            # of Processing say the same (no key can be entered in this build).
            self.assertEqual(notice.button.text(), 'Buy a licence ↗')
            self.assertEqual(registry.RAILWAY.access_message(),
                             f'{registry.RAILWAY.access} Buy a licence: {registry.RAILWAY.access_url}')
            help_text = module('processing.classify_algorithm').ClassifyLidarAlgorithm._classifiers_help()
            self.assertNotIn('Enter your key', help_text)
            self.assertIn('Buy a licence:', help_text)
            algorithms = module('processing.classify_algorithm')
            for algorithm in (algorithms.ClassifyPointCloudAlgorithm(), algorithms.ClassifyLidarAlgorithm()):
                whole = algorithm.shortHelpString()
                self.assertNotIn('entered in the plugin', whole)
                self.assertIn('cannot take a licence key', whole)
            self.assertFalse(module('gui.main_panel')._has_licence_window(registry.RAILWAY))
            self.assertEqual(notice.text.text(), 'A licence key unlocks this model for one year.')
        # With the service of this build, the help says where the key is entered.
        os.environ['ALC_LICENCE_RELAY'] = self.base
        algorithms = module('processing.classify_algorithm')
        for algorithm in (algorithms.ClassifyPointCloudAlgorithm(), algorithms.ClassifyLidarAlgorithm()):
            self.assertIn('entered in the plugin', algorithm.shortHelpString())
        os.environ.pop('ALC_LICENCE_RELAY')
        # Only HTTPS, or this computer itself.
        for url, accepted in (('http://example.org', False), ('ftp://example.org', False),
                              ('https://licence.example.org/', True),
                              ('http://127.0.0.1:8080', True), ('http://localhost:1', True)):
            os.environ['ALC_LICENCE_RELAY'] = url
            self.assertEqual(licence_config.available(), accepted, url)

    def test_02_refused_keys_store_nothing(self):
        for key, code in (('NOT-A-KEY', 'invalid_key'), ('OTHER-PRODUCT', 'wrong_product'),
                          ('DISABLED', 'disabled'), ('ENDED', 'expired'), ('   ', 'bad_request')):
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate(key)
            self.assertEqual(caught.exception.code, code, key)
            self.assertTrue(str(caught.exception))
            self.assertFalse(licence.state_path().exists(), key)
            self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(licence.describe()[0], 'none')

    def test_03_activation_unlocks_what_the_key_covers(self):
        state = licence.activate('  GOOD-KEY ')
        self.assertEqual(state['key'], 'GOOD-KEY')
        self.assertTrue(state['instance_id'])
        # The label sent for this installation says nothing about the computer or its user.
        self.assertRegex(state['instance_name'], r'^QGIS [0-9a-f]{8}$')
        names = list(self.relay.keys['GOOD-KEY']['instances'].values())
        self.assertEqual(names, [state['instance_name']])
        self.assertTrue(licence.entitled('railway'))
        self.assertFalse(licence.entitled('airborne'))
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(registry.RAILWAY.list_label, 'Railway classifier')
        self.assertFalse(registry.model_locked(RAIL.id))
        # The key covers both models: both classifiers are unlocked.
        self.assertFalse(registry.POWER_LINES.locked)
        self.assertFalse(registry.POWER_LINES.licensed_without_model)
        self.assertFalse(registry.model_locked(registry.LITEPT_L_POWER.id))
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'active')
        self.assertIn('Test Holder', sentence)
        self.assertEqual(licence.covered_names(), ['Railway classifier', 'Power lines classifier'])
        # A classifier a key covers but whose model this version does not carry
        # says so (a model sold before the plugin version that runs it).
        without_model = tuple(replace(c, engines=()) if c.id == 'power_lines' else c
                              for c in registry.CLASSIFIERS)
        with patch.object(registry, 'CLASSIFIERS', without_model):
            waiting = without_model[3]
            self.assertTrue(waiting.locked)
            self.assertTrue(waiting.licensed_without_model)
            self.assertEqual(licence.covered_names(), [
                'Railway classifier',
                'Power lines classifier (its model arrives with a coming version)'])
        self.assertEqual(licence.mask('ABCDEFGHIJKLMNOP'), 'ABCD...MNOP')
        # The proof of activation is kept and goes back with every request; the
        # holder's name, given once, stays.
        proof = f"proof-of-GOOD-KEY-{state['instance_id']}"
        self.assertEqual(licence.licences()[0]['proof'], proof)
        licence.refresh(force=True)
        self.assertEqual(self.relay.checks[-1], {'key': 'GOOD-KEY', 'instance_id': state['instance_id'],
                                                 'proof': proof})
        self.assertIn('Test Holder', licence.describe()[1])
        self.relay.add_model(RAIL.id, b'x', entitlement='railway')
        licence.model_download(RAIL.id)
        self.assertEqual(self.relay.downloads[-1]['proof'], proof)
        # A key that covers only the other model leaves this one locked.
        self.use_state('second.json')
        licence.activate('POWER-ONLY')
        self.assertTrue(registry.RAILWAY.locked)
        self.assertFalse(registry.POWER_LINES.locked)

    def test_04_seat_limit_and_removal(self):
        licence.activate('GOOD-KEY')                       # one seat
        self.use_state('other_computer.json')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('GOOD-KEY')
        self.assertEqual(caught.exception.code, 'limit_reached')
        self.assertIn('Remove it', str(caught.exception))
        self.assertFalse(licence.state_path().exists())
        self.use_state('licence.json')
        licence.deactivate()
        self.assertFalse(licence.state_path().exists())
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(self.relay.keys['GOOD-KEY']['instances'], {})
        self.use_state('other_computer.json')
        licence.activate('GOOD-KEY')                       # the seat is free again
        self.assertFalse(registry.RAILWAY.locked)

    def test_05_the_key_is_checked_about_once_a_month_and_a_refusal_locks(self):
        licence.activate('GOOD-KEY')
        licence.refresh()
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), 0)     # checked a moment ago
        self.age_state(29)
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), 0)     # a month has not passed
        self.age_state(31)
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), 1)
        self.assertFalse(registry.RAILWAY.locked)
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), 1)
        # The issuer disables the key: the next check locks, with the reason.
        self.relay.keys['GOOD-KEY']['status'] = 'disabled'
        state = licence.refresh(force=True)
        self.assertEqual([entry['status'] for entry in state], ['disabled'])
        self.assertTrue(registry.RAILWAY.locked)
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'ended')
        self.assertIn('disabled', sentence)

        def set_end(seconds_from_now, asked_days_ago=2):
            state = json.loads(licence.state_path().read_text(encoding='utf-8'))
            state['licences'][0]['expires_at'] = time.time() + seconds_from_now
            state['licences'][0]['asked_at'] = time.time() - asked_days_ago * DAY
            state['licences'][0]['validated_at'] = time.time() - max(asked_days_ago, 0.5) * DAY
            licence.state_path().write_text(json.dumps(state), encoding='utf-8')

        # A key just past its end date keeps working while the renewal is looked for...
        self.use_state('ending.json')
        licence.activate('TWO-SEATS')
        set_end(-DAY)
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(licence.describe()[0], 'active')
        # ...and the renewal is seen by itself: the relay gives the new end date.
        self.relay.keys['TWO-SEATS']['expires_at'] = time.time() + 365 * DAY
        before = self.posts('/v1/validate')
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), before + 1)
        self.assertGreater(licence.licences()[0]['expires_at'], time.time() + 300 * DAY)
        # Long past its end date and not renewed: locked, and it says what to do.
        set_end(-15 * DAY, asked_days_ago=0)
        self.assertTrue(registry.RAILWAY.locked)
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'ended')
        self.assertIn('new licence key', sentence)
        # This computer was removed at the issuer's side.
        self.use_state('removed.json')
        licence.activate('TWO-SEATS')
        self.relay.keys['TWO-SEATS']['instances'].clear()
        self.assertEqual(licence.refresh(force=True)[0]['status'], 'instance_unknown')
        self.assertTrue(registry.RAILWAY.locked)
        # A subscription renewed after it ended unlocks again a day later, by itself.
        self.use_state('licence.json')
        self.relay.keys['GOOD-KEY']['status'] = 'active'
        self.assertTrue(registry.RAILWAY.locked)
        licence.refresh()
        self.assertTrue(registry.RAILWAY.locked)           # asked a moment ago: not again yet
        self.age_state(1.5)
        licence.refresh()
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(licence.describe()[0], 'active')

    def test_06_without_internet_the_licence_holds_for_a_year(self):
        licence.activate('GOOD-KEY')
        self.relay.stop()
        self.age_state(40)
        licence.refresh()                                  # no answer: nothing changes
        self.assertFalse(registry.RAILWAY.locked)
        # The attempt is remembered: a computer without internet is not made
        # to wait again at every panel that opens.
        with patch.object(licence, '_post', side_effect=AssertionError('asked again')):
            licence.refresh()
            licence.refresh_quietly()
        self.assertFalse(registry.RAILWAY.locked)
        with self.assertRaises(licence.LicenceUnreachable):
            licence.refresh(force=True)                    # 'Check now' always asks
        self.assertFalse(registry.RAILWAY.locked)
        self.age_state(364)
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(licence.describe()[0], 'active')
        self.age_state(366)
        self.assertTrue(registry.RAILWAY.locked)
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'check_needed')
        self.assertIn('internet', sentence)
        self.assertIn('a year', sentence)
        # Removing it offline still clears this computer, and says that the
        # place at the service is not free yet; it is freed at the next contact.
        seats = self.relay.keys['GOOD-KEY']['instances']
        self.assertEqual(len(seats), 1)
        self.assertIs(licence.deactivate(), False)
        self.assertEqual(licence.licences(), [])
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(licence.pending_removals(), 1)
        self.assertEqual(licence.describe()[0], 'none')
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()          # the internet is back
        with patch.object(licence, '_post', side_effect=AssertionError('asked again')):
            licence.refresh()                 # tried a moment ago: not again before a day
        licence.refresh(force=True)           # 'Check now'
        self.assertEqual(seats, {})
        self.assertEqual(licence.pending_removals(), 0)
        self.assertFalse(licence.state_path().exists())

    def test_07b_a_download_refused_as_refunded_locks_at_once(self):
        """The order of a key is refunded at the store; the computer has not
        checked the key since. Its next model download is refused by the
        licence service with "the key has ended": the key ends here at once
        (as after "Check now"), the classifiers lock, the panel shows the lock
        screen and tells the toolbar, and the message says why, with no advice
        about the network or about importing the model."""
        power = registry.LITEPT_L_POWER
        content = b'power lines weights for the test ' * 4096
        self.relay.add_model(power.id, content, entitlement='power_lines')
        spec = replace(power, weights_sha256=hashlib.sha256(content).hexdigest(), weights_urls=(),
                       weights_size_mb=len(content) / 1e6)
        models = self.folder / 'models'
        panel_module = module('gui.main_panel')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 3, f'{prefix}/classifier_id': 'power_lines'}

        class Settings:
            def value(self, key, default=None, **kwargs):
                return settings.get(key, default)

            def setValue(self, key, value):
                settings[key] = value

        with ExitStack() as stack:
            stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                             staticmethod(lambda: models)))
            stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                             lambda self, key, default=None, **kw: default))
            manager = manager_module.ModelManager(spec)
            # A refusal that does not end a key (this key does not cover the
            # model) leaves it as it is.
            licence.activate('RAIL-ONLY')
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertEqual(licence.licences()[0]['status'], 'active')
            self.assertFalse(registry.RAILWAY.locked)
            licence.deactivate()
            # The key of the order that is refunded.
            licence.activate('GOOD-KEY')
            self.assertFalse(registry.POWER_LINES.locked)
            stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
            stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
            panel = panel_module.ClassifierDockWidget(None)
            told = []
            panel.lock_changed.connect(lambda: told.append(1))
            try:
                self.assertTrue(panel.lock_overlay.isHidden())
                self.relay.keys['GOOD-KEY'].update(status='disabled', reason='refund')
                checks = len(self.relay.checks)
                ok, message = manager.ensure_available()
                self.assertFalse(ok)
                self.assertTrue(message.startswith('This licence key has ended'), message)
                self.assertTrue(message.endswith(
                    'The Power lines classifier is locked again on this computer.'), message)
                for word in ('internet', 'proxy', 'import', 'folder icon', 'LitePT', 'litept', power.id):
                    self.assertNotIn(word, message)
                self.assertFalse(manager.get_model_path().exists())
                # Ended on this computer, without waiting for a check.
                entry = licence.licences()[0]
                self.assertEqual((entry['status'], entry.get('why')), ('disabled', 'refund'))
                self.assertEqual(licence.describe_entry(entry)[0], 'ended')
                self.assertTrue(registry.POWER_LINES.locked)
                self.assertTrue(registry.RAILWAY.locked)
                self.assertEqual(len(self.relay.checks), checks)
                # The panel, after the failed run, shows the lock screen and tells
                # the plugin once (toolbar and menu follow).
                panel._check_model()
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertTrue(panel.licence_btn.isHidden())
                self.assertEqual(told, [1])
                panel._check_model()
                self.assertEqual(told, [1])
            finally:
                panel.close()

    def test_07d_a_refusal_that_answers_an_older_state_never_undoes_a_renewal(self):
        """A model download is asked for a key the service holds as ended.
        While the request is under way, the subscription is renewed and a
        check brings the new end date. The refusal, which answers the key as
        it was before, then arrives: it changes nothing. The key stays
        active with its new end date, the classifier stays unlocked, the
        file is the one the check wrote, and nobody is told that a key ended."""
        power = registry.LITEPT_L_POWER
        content = b'power lines weights for the test ' * 4096
        self.relay.add_model(power.id, content, entitlement='power_lines')
        spec = replace(power, weights_sha256=hashlib.sha256(content).hexdigest(), weights_urls=(),
                       weights_size_mb=len(content) / 1e6)
        models = self.folder / 'models'
        self.relay.add_key('RENEWED', limit=1, expires_at=time.time() + 3600.0)
        licence.activate('RENEWED')
        self.assertFalse(registry.POWER_LINES.locked)
        record = self.relay.keys['RENEWED']
        # At the service the key is past its end date and its days of grace.
        record['expires_at'] = time.time() - 30 * 86400.0
        renewed_to = time.time() + 365 * 86400.0
        real_post = licence._post
        after_check = {}
        heard = []

        def counted():
            heard.append(1)

        def post(path, payload, timeout_ms=None):
            answer = real_post(path, payload, timeout_ms)
            if path == '/v1/download' and not after_check:
                self.assertEqual(answer.get('code'), 'expired')
                # Renewed while the refusal travels, and checked at once.
                record['expires_at'] = renewed_to
                with patch.object(licence, '_post', real_post):
                    licence.refresh(force=True)
                after_check['digest'] = hashlib.sha256(licence.state_path().read_bytes()).hexdigest()
                after_check['entry'] = dict(licence.licences()[0])
            return answer

        licence.when_read(counted)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                                 staticmethod(lambda: models)))
                stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                                 lambda self, key, default=None, **kw: default))
                stack.enter_context(patch.object(manager_module.ModelManager, 'PART_WAITS_S', (0.0,)))
                manager = manager_module.ModelManager(spec)
                with patch.object(licence, '_post', post):
                    ok, message = manager.ensure_available()
                self.assertTrue(after_check)
                self.assertFalse(ok)
                self.assertNotIn('locked again', message)
                entry = licence.licences()[0]
                self.assertEqual(entry['status'], 'active')
                self.assertAlmostEqual(entry['expires_at'], renewed_to, delta=1.0)
                self.assertEqual(entry, after_check['entry'])
                self.assertEqual(licence.describe_entry(entry)[0], 'active')
                self.assertFalse(registry.POWER_LINES.locked)
                self.assertEqual(hashlib.sha256(licence.state_path().read_bytes()).hexdigest(),
                                 after_check['digest'])
                self.assertEqual(heard, [])
                # The next run, asked with the renewed key, gets the model.
                ok, message = manager.ensure_available()
                self.assertTrue(ok, message)
                # The same refusal for a key that did not change meanwhile ends it
                # (the refund of test 07b), also with the state at the request given.
                record.update(status='disabled', reason='refund')
                manager.delete_model()
                ok, message = manager.ensure_available()
                self.assertFalse(ok)
                self.assertTrue(message.endswith(
                    'The Power lines classifier is locked again on this computer.'), message)
                self.assertTrue(registry.POWER_LINES.locked)
                self.assertEqual(heard, [1])
            # The request left with an older reading of the key (the file was
            # held by another program, so what was last read stood), and the
            # key has had no newer answer since: the refund applies.
            self.relay.add_key('LATE-READ', limit=1)
            licence.deactivate()
            licence.activate('LATE-READ')
            entry = dict(licence.licences()[0])
            older = dict(entry, holder='read before the other window wrote')
            refund = {'ok': False, 'code': 'disabled', 'reason': 'refund',
                      'message': 'This licence key has ended: its order was refunded.'}
            report = {}
            self.assertTrue(licence._record_refusal(licence._ident(entry), refund, asked=older,
                                                    report=report, sent=time.time()))
            self.assertEqual((report['taken'], report['saved']), (True, True))
            self.assertEqual(licence.licences()[0]['status'], 'disabled')
            # ... and without the time the request left, a key that differs is left alone.
            licence.deactivate()
            licence.activate('LATE-READ')
            entry = dict(licence.licences()[0])
            self.assertFalse(licence._record_refusal(licence._ident(entry), refund,
                                                     asked=dict(entry, holder='other')))
            self.assertEqual(licence.licences()[0]['status'], 'active')
        finally:
            licence.stop_hearing(counted)

    def test_07e_a_refusal_that_cannot_be_written_says_so(self):
        """The service says the key ended, and the licence file of this
        computer cannot be written (a folder without the right to write).
        Nothing changes on this computer, and the message says that: the
        reason of the service, that it could not be recorded, and the folder
        to check. No advice about the network or about importing the model,
        and nobody is told that a key ended."""
        power = registry.LITEPT_L_POWER
        content = b'power lines weights for the test ' * 4096
        self.relay.add_model(power.id, content, entitlement='power_lines')
        spec = replace(power, weights_sha256=hashlib.sha256(content).hexdigest(), weights_urls=(),
                       weights_size_mb=len(content) / 1e6)
        models = self.folder / 'models'
        licence.activate('GOOD-KEY')
        path = licence.state_path()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.relay.keys['GOOD-KEY'].update(status='disabled', reason='refund')
        heard = []

        def counted():
            heard.append(1)

        def refused(target, _content):
            raise PermissionError(13, 'Permission denied', str(target))

        licence.when_read(counted)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                                 staticmethod(lambda: models)))
                stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                                 lambda self, key, default=None, **kw: default))
                stack.enter_context(patch.object(licence, '_write_file', refused))
                manager = manager_module.ModelManager(spec)
                ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('This licence key has ended', message)
            self.assertIn(licence.NOT_RECORDED_TEXT, message)
            self.assertIn('Permission denied', message)
            self.assertIn(str(path.parent), message)
            for word in ('internet', 'proxy', 'import', 'folder icon', 'locked again',
                         path.name, power.id, power.weights_filename):
                self.assertNotIn(word, message)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertEqual(licence.licences()[0]['status'], 'active')
            self.assertFalse(registry.POWER_LINES.locked)
            self.assertEqual(heard, [])
            # The lock of the file held by another QGIS window for too long: said
            # as that, with "run again", and without advice about the folder.
            def busy():
                raise licence.LicenceFileBusy('held')
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                                 staticmethod(lambda: models)))
                stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                                 lambda self, key, default=None, **kw: default))
                stack.enter_context(patch.object(licence, '_transaction', busy))
                ok, message = manager_module.ModelManager(spec).ensure_available()
            self.assertFalse(ok)
            self.assertIn(licence.NOT_RECORDED_TEXT + ' (it is in use by another QGIS window). '
                          'Run again in a moment.', message)
            for word in ('can be written', 'internet', 'proxy', 'held', path.name):
                self.assertNotIn(word, message)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            # Setup: the same message once, in the message bar, and no promise
            # that these weights come at the first run. The other members'
            # model of the same key is not asked for.
            worker_module = module('workers.deps_install_worker')
            rail = replace(registry.LITEPT_L_RAIL, weights_urls=())
            said, asked_for = [], []
            real_ensure = manager_module.ModelManager.ensure_available

            def ensure(manager, *args, **kwargs):
                asked_for.append(manager.spec.id)
                return real_ensure(manager, *args, **kwargs)

            worker = worker_module.DepsInstallWorker(cuda_enabled=True)
            worker.licence_ended.connect(said.append)
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                                 staticmethod(lambda: models)))
                stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                                 lambda self, key, default=None, **kw: default))
                stack.enter_context(patch.object(licence, '_write_file', refused))
                stack.enter_context(patch.object(registry, 'MODELS', (spec, rail)))
                stack.enter_context(patch.object(manager_module.ModelManager, 'ensure_available', ensure))
                stack.enter_context(patch.object(module('utils.venv_manager'), '_read_install_marker',
                                                 return_value={'spconv_version': '2.3.8'}))
                text = worker._download_weights('Setup complete')
            self.assertEqual(asked_for, [spec.id])
            self.assertEqual(len(said), 1, said)
            self.assertIn(licence.NOT_RECORDED_TEXT, said[0])
            self.assertIn(licence.NOT_RECORDED_TEXT, text)
            self.assertNotIn('when you first run', text)
        finally:
            licence.stop_hearing(counted)

    def test_07c_setup_says_a_refunded_key_ended_and_tells_the_plugin(self):
        """Setup fetches the weights of the unlocked models; the key of both
        was refunded at the store. The first download is refused as ended: the
        key ends here, the plugin is told (toolbar and menu follow without a
        panel run), Setup says why instead of "will be downloaded later", and
        the second model of the same key is not asked for."""
        worker_module = module('workers.deps_install_worker')
        venv_module = module('utils.venv_manager')
        models = self.folder / 'models'
        heard = []

        def hear():
            heard.append(1)
        licence.when_read(hear)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                                 staticmethod(lambda: models)))
                stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                                 lambda self, key, default=None, **kw: default))
                stack.enter_context(patch.object(registry, 'MODELS',
                                                 (registry.LITEPT_L_POWER, registry.LITEPT_L_RAIL)))
                stack.enter_context(patch.object(venv_module, '_read_install_marker',
                                                 return_value={'spconv_version': '2.3.8'}))
                for spec in (registry.LITEPT_L_POWER, registry.LITEPT_L_RAIL):
                    self.relay.add_model(spec.id, b'not used', entitlement=(
                        'power_lines' if spec is registry.LITEPT_L_POWER else 'railway'))
                licence.activate('GOOD-KEY')
                self.relay.keys['GOOD-KEY'].update(status='disabled', reason='refund')
                worker = worker_module.DepsInstallWorker(cuda_enabled=True)
                signalled = []
                worker.licence_ended.connect(signalled.append)
                tried = []
                real = manager_module.ModelManager.ensure_available

                def counted(manager, *args, **kwargs):
                    tried.append(manager.spec.id)
                    return real(manager, *args, **kwargs)
                with patch.object(manager_module.ModelManager, 'ensure_available', counted):
                    said = worker._download_weights('Virtual environment ready')
            self.assertEqual(said, 'Virtual environment ready. This licence key has ended: a full refund '
                                   'of its order, or the withdrawal of its licence benefit, ends the key. '
                                   'The Power lines classifier is locked again on this computer.')
            self.assertEqual(tried, [registry.LITEPT_L_POWER.id])  # the second model was not tried
            self.assertEqual(self.posts('/v1/download'), 1)
            self.assertTrue(registry.POWER_LINES.locked and registry.RAILWAY.locked)
            self.assertEqual(heard, [1])                          # the plugin is told once
            # The Setup panel closes when Setup succeeds: the reason goes to the
            # QGIS message bar, where it stays until closed.
            self.assertEqual(len(signalled), 1)
            self.assertTrue(signalled[0].startswith('This licence key has ended'))
            pushed = []

            class Bar:
                def pushMessage(self, *args, **kwargs):
                    pushed.append((args, kwargs))

            class Iface:
                def messageBar(self):
                    return Bar()
            plugin = module('plugin').AerialLidarClassifierPlugin(Iface())
            plugin._on_licence_ended_in_setup(signalled[0])
            self.assertEqual(pushed[0][0][1], signalled[0])
            self.assertEqual(pushed[0][1]['duration'], 0)
        finally:
            licence.stop_hearing(hear)

    def test_07_a_members_model_downloads_by_itself_and_is_verified(self):
        content = b'railway weights for the test ' * 4096
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        spec = replace(RAIL, weights_sha256=hashlib.sha256(content).hexdigest(), weights_urls=(),
                       weights_size_mb=len(content) / 1e6)
        models = self.folder / 'models'
        with ExitStack() as stack:
            stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                             staticmethod(lambda: models)))
            stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                             lambda self, key, default=None, **kw: default))
            manager = manager_module.ModelManager(spec)
            # No licence: nothing to download from, and it says so.
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('no download URL', message)
            # A key that does not cover this model.
            licence.activate('POWER-ONLY')
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('does not cover this model', message)
            self.assertFalse(manager.get_model_path().exists())
            licence.deactivate()
            # The right key: the model arrives and is the released one.
            licence.activate('GOOD-KEY')
            ok, message = manager.ensure_available()
            self.assertTrue(ok, message)
            self.assertEqual(manager.get_model_path().read_bytes(), content)
            self.assertTrue(manager.is_model_available())
            self.assertEqual(self.posts('/v1/download'), 2)
            gets = [seen for method, seen in self.relay.requests if method == 'GET']
            self.assertEqual(len(gets), 1)
            # A download address works for a few minutes only.
            token = gets[0].split('token=')[1]
            self.assertEqual(self.relay.content_for(RAIL.id, token), content)
            self.relay.expire_addresses()
            self.assertIsNone(self.relay.content_for(RAIL.id, token))
            # The plugin names the version it carries, by its SHA-256.
            self.assertEqual(self.relay.downloads[-1]['sha256'], spec.weights_sha256)
            # What the service sends is checked: altered content is discarded.
            manager.get_model_path().unlink()
            self.relay.models[RAIL.id]['content'] = b'x' * len(content)
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('SHA-256 mismatch', message)
            self.assertFalse(manager.get_model_path().exists())

    def test_08_processing_follows_the_licence(self):
        algorithm = processing.ClassifyPointCloudAlgorithm()
        algorithm.initAlgorithm()
        arguments = ({'CLASSIFIER': 2}, QgsProcessingContext(), QgsProcessingFeedback())
        with self.assertRaisesRegex(QgsProcessingException, 'locked on this computer'):
            algorithm._requested_engines(*arguments)
        licence.activate('GOOD-KEY')
        classifier, engines = algorithm._requested_engines(*arguments)
        self.assertEqual(classifier.id, 'railway')
        self.assertEqual(engines, registry.RAILWAY.engines)
        # Power lines: the same key covers it.
        classifier, engines = algorithm._requested_engines({'CLASSIFIER': 3}, *arguments[1:])
        self.assertEqual(classifier.id, 'power_lines')
        self.assertEqual(engines, (registry.LITEPT_L_POWER,))
        # A key disabled since the last check is found by the next quiet check.
        self.relay.keys['GOOD-KEY']['status'] = 'disabled'
        self.age_state(31)
        with self.assertRaisesRegex(QgsProcessingException, 'locked on this computer'):
            algorithm._requested_engines(*arguments)

    def test_09_lock_screen_and_panel_follow_the_licence(self):
        panel_module = module('gui.main_panel')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 3, f'{prefix}/classifier_id': 'railway'}

        class Settings:
            def value(self, key, default=None, **kwargs):
                return settings.get(key, default)

            def setValue(self, key, value):
                settings[key] = value

        with ExitStack() as stack:
            stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
            stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
            stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available', return_value=True))
            panel = panel_module.ClassifierDockWidget(None)
            asked = []
            panel.licence_requested.connect(lambda: asked.append(1))
            try:
                self.assertEqual(panel.classifier_id, 'railway')
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertFalse(panel.lock_overlay.key_button.isHidden())
                # Two numbered steps, the same width, one above the other.
                self.assertEqual(panel.lock_overlay.button.text(), '1. Buy a licence ↗')
                self.assertEqual(panel.lock_overlay.key_button.text(), '2. Enter your key')
                self.assertEqual(panel.lock_overlay.button.minimumWidth(),
                                 panel.lock_overlay.key_button.minimumWidth())
                self.assertGreater(panel.lock_overlay.key_button.minimumWidth(), 0)
                # Locked: only the lock screen's button leads to the licence window.
                self.assertTrue(panel.licence_btn.isHidden())
                panel.lock_overlay.key_button.click()
                self.assertEqual(asked, [1])
                licence.activate('GOOD-KEY')
                panel.refresh_lock()
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Railway classifier')
                self.assertFalse(panel.status_row.isHidden())
                for widget in panel._lockable:
                    self.assertTrue(widget.isEnabled())
                self.assertNotIn('Members only', panel.model_label.text())
                # Unlocked: the header's "Licence key" button opens the licence
                # window (check the key, or remove it from this computer).
                self.assertFalse(panel.licence_btn.isHidden())
                self.assertEqual(panel.licence_btn.text(), 'Licence key')
                self.assertIn('remove it', panel.licence_btn.toolTip())
                panel.licence_btn.click()
                self.assertEqual(asked, [1, 1])
                # Power lines: the key covers it too, and it has the button.
                panel.set_classifier('power_lines')
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Power lines classifier')
                self.assertIs(panel._current_spec(), registry.LITEPT_L_POWER)
                self.assertFalse(panel.licence_btn.isHidden())
                # The free classifiers have no licence: no button.
                for free in ('airborne', 'mobile_mapping'):
                    panel.set_classifier(free)
                    self.assertTrue(panel.licence_btn.isHidden(), free)
                panel.set_classifier('railway')
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertFalse(panel.licence_btn.isHidden())
                licence.deactivate()
                panel.refresh_lock()
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertFalse(panel.lock_overlay.button.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Railway classifier (members only)')
                self.assertTrue(panel.licence_btn.isHidden())
                for widget in panel._lockable:
                    self.assertFalse(widget.isEnabled())
            finally:
                panel.close()

    def test_09b_an_open_panel_locks_itself_when_the_key_ends(self):
        """The last key of a members' model ends (its end date and days of
        grace) while its panel is open and nobody clicks: at that moment the
        panel shows the lock screen and the "Licence key" button goes, with no
        request to the licence service. Reopening the panel looks again."""
        from qgis.PyQt.QtCore import QTimer
        panel_module = module('gui.main_panel')
        plugin_module = module('plugin')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 3, f'{prefix}/classifier_id': 'railway'}

        class Settings:
            def value(self, key, default=None, **kwargs):
                return settings.get(key, default)

            def setValue(self, key, value):
                settings[key] = value

        class Iface:
            def messageBar(self):
                return None

        licence.activate('GOOD-KEY')
        # Its end date and 14 days of grace are over 3 s from now.
        state = json.loads(licence.state_path().read_text(encoding='utf-8'))
        for entry in state['licences']:
            entry['expires_at'] = time.time() - licence_config.RENEWAL_GRACE_S + 3.0
        licence.state_path().write_text(json.dumps(state), encoding='utf-8')
        deadline = licence.access_deadline('railway')
        self.assertIsNotNone(deadline)
        self.assertAlmostEqual(deadline, time.time() + 3.0, delta=1.5)
        self.assertIsNone(licence.access_deadline('airborne'))       # no key covers it
        with ExitStack() as stack:
            stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
            stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
            stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available', return_value=True))
            panel = panel_module.ClassifierDockWidget(None)
            plugin = plugin_module.AerialLidarClassifierPlugin(Iface())
            plugin.dock = panel
            plugin._deadline_timer = QTimer()
            plugin._deadline_timer.setSingleShot(True)
            plugin._deadline_timer.timeout.connect(plugin.refresh_locks)
            try:
                plugin._schedule_lock_refresh()
                self.assertTrue(plugin._deadline_timer.isActive())
                self.assertLessEqual(plugin._deadline_timer.remainingTime(), 6000)
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertFalse(panel.licence_btn.isHidden())
                asked = len(self.relay.requests)
                # Nobody clicks; Qt runs until the deadline has passed.
                self.assertTrue(self._pump_until(lambda: not panel.lock_overlay.isHidden(), 10.0))
                self.assertTrue(registry.RAILWAY.locked)
                self.assertTrue(panel.licence_btn.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Railway classifier (members only)')
                self.assertEqual(len(self.relay.requests), asked)      # the service was not asked
                self.assertFalse(plugin._deadline_timer.isActive())   # nothing unlocked any more
                # A panel left unlocked by an older state is looked at again when
                # its classifier is opened again (same classifier: no switch).
                panel.lock_overlay.hide()
                panel.licence_btn.show()
                plugin._show_classifier('railway')
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertTrue(panel.licence_btn.isHidden())
                # A quiet check ends: what is on screen follows the file also when
                # the locks look unchanged since the check started (the key may
                # have locked by itself meanwhile and been extended by the answer).
                refreshed = []
                with patch.object(plugin, 'refresh_locks', lambda: refreshed.append(1)):
                    before = [item.locked for item in registry.CLASSIFIERS]
                    plugin._on_licence_checked(before, 'railway')
                    self.assertEqual(refreshed, [])        # the screen says what the file says
                    panel._shown_lock = ('railway', False)   # the screen says "unlocked", the file "ended"
                    plugin._on_licence_checked(before, 'railway')
                    self.assertEqual(refreshed, [1])
            finally:
                plugin._deadline_timer.stop()
                plugin.dock = None
                panel.close()

    def test_09d_a_key_that_ends_in_another_qgis_window_locks_this_one(self):
        """Two QGIS windows share the licence file. A refund is recorded by the
        other one (it writes the file); this window is told nothing. Within a
        few seconds its panel shows the lock screen and its buttons follow,
        with no request to the licence service and no click. A key the other
        window brings back unlocks it the same way. Nothing is redrawn while
        the file does not change."""
        panel_module = module('gui.main_panel')
        plugin_module = module('plugin')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 3, f'{prefix}/classifier_id': 'railway'}

        class Settings:
            def value(self, key, default=None, **kwargs):
                return settings.get(key, default)

            def setValue(self, key, value):
                settings[key] = value

        class Iface:
            def messageBar(self):
                return None

        def written_by_another_window(change):
            """The file replaced in one step, as the plugin writes it."""
            path = licence.state_path()
            state = json.loads(path.read_text(encoding='utf-8'))
            for entry in state['licences']:
                change(entry)
            part = path.with_name(path.name + '.other.part')
            part.write_text(json.dumps(state, indent=1), encoding='utf-8')
            for attempt in range(8):        # as the plugin does: the file may be open for an instant
                try:
                    os.replace(part, path)
                    break
                except OSError:
                    if attempt == 7:
                        raise
                    time.sleep(0.05)

        def settled():
            """How many times the locks were redrawn, once it stops moving."""
            self._pump_until(lambda: False, 0.6)
            count = len(refreshed)
            self._pump_until(lambda: False, 0.6)
            self.assertEqual(len(refreshed), count)
            return count

        licence.activate('GOOD-KEY')
        active = json.loads(licence.state_path().read_text(encoding='utf-8'))['licences'][0]
        with ExitStack() as stack:
            stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
            stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value={'available': False}))
            stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available', return_value=True))
            panel = panel_module.ClassifierDockWidget(None)
            plugin = plugin_module.AerialLidarClassifierPlugin(Iface())
            plugin.dock = panel
            plugin._LICENCE_LOOK_MS = 150
            refreshed = []
            refresh_locks = plugin.refresh_locks

            def counted():
                refreshed.append(time.monotonic())
                refresh_locks()
            plugin.refresh_locks = counted
            plugin._watch_licence()
            try:
                self.assertTrue(plugin._licence_look_timer.isActive())
                self.assertEqual(plugin._licence_look_timer.interval(), 150)
                self.assertEqual(type(plugin)._LICENCE_LOOK_MS, 2000)
                self.assertTrue(panel.lock_overlay.isHidden())
                asked = len(self.relay.requests)
                # The file does not change: several looks, nothing redrawn.
                self._pump_until(lambda: False, 1.0)
                self.assertEqual(refreshed, [])
                # The other window records a refund.
                written_by_another_window(lambda entry: entry.update(
                    status='disabled', why='refund', reason='This licence key has ended.',
                    validated_at=time.time()))
                start = time.monotonic()
                self.assertTrue(self._pump_until(lambda: not panel.lock_overlay.isHidden(), 5.0))
                print(f'RESULT a refund written by another window locks this one in '
                      f'{time.monotonic() - start:.2f} s (look every 0.15 s here, 2 s in QGIS)')
                self.assertTrue(registry.RAILWAY.locked)
                self.assertTrue(panel.licence_btn.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Railway classifier (members only)')
                # Redrawn for this writing (once; once more if the file had to be
                # read again by its thread), then nothing while it does not change.
                count = settled()
                self.assertIn(count, (1, 2))
                # The other window activates the key again.
                written_by_another_window(lambda entry: (entry.clear(), entry.update(active)))
                self.assertTrue(self._pump_until(lambda: panel.lock_overlay.isHidden(), 5.0))
                self.assertFalse(registry.RAILWAY.locked)
                self.assertFalse(panel.licence_btn.isHidden())
                # A change this window makes itself and redraws at once (as the
                # licence window does) does not come back as a second redraw: the
                # redraw takes the date of the file.
                count = settled()
                plugin._licence_look_timer.stop()
                written_by_another_window(lambda entry: entry.update(asked_at=time.time()))
                plugin.refresh_locks()
                plugin._licence_look_timer.start()
                self.assertEqual(settled(), count + 1)
                # The file removed by the other window (its last key removed).
                for attempt in range(8):
                    try:
                        licence.state_path().unlink()
                        break
                    except OSError:
                        if attempt == 7:
                            raise
                        time.sleep(0.05)
                self.assertTrue(self._pump_until(lambda: not panel.lock_overlay.isHidden(), 5.0))
                self.assertEqual(len(self.relay.requests), asked)      # the service was never asked
                # One look is one query of the file where it is written: the move
                # of a file left by an earlier version is never started by it.
                with patch.object(licence, '_move_old_file', side_effect=AssertionError('moved')), \
                        patch.object(licence, 'state_path', side_effect=AssertionError('resolved')):
                    self.assertIsNone(licence.file_stamp())
            finally:
                # As unload does, and nothing of this plugin object is left for
                # the garbage collector to find later, in another test.
                plugin._licence_look_timer.stop()
                plugin._licence_look_timer.timeout.disconnect(plugin._look_at_licence_file)
                plugin._deadline_timer.stop()
                plugin._deadline_timer.timeout.disconnect(plugin.refresh_locks)
                licence.stop_hearing(plugin._licence_heard)
                plugin._licence_watcher.read.disconnect(plugin.refresh_locks)
                plugin._licence_watcher.deleteLater()
                plugin._licence_watcher = plugin._licence_heard = None
                plugin._licence_look_timer = plugin._deadline_timer = None
                del plugin.refresh_locks
                plugin.dock = None
                panel.close()
                app.processEvents()

    def test_09c_the_two_steps_fit_a_narrow_panel(self):
        """A narrow panel (201 px, or the narrowest the buttons allow with the
        fonts of this run): both step buttons stay whole inside the card, with
        the service and without it (one button). The card gives up the space
        kept around it before it would cut a button."""
        from qgis.PyQt.QtWidgets import QWidget
        overlay_module = module('widgets.lock_overlay')
        for service in (True, False):
            host = QWidget()
            host.resize(201, 800)
            overlay = overlay_module.LockOverlay(host)
            try:
                with ExitStack() as stack:
                    if not service:
                        os.environ.pop('ALC_LICENCE_RELAY')
                        stack.enter_context(patch.object(licence_config, 'RELAY_URL', ''))
                    host.show()
                    overlay.set_classifier(registry.RAILWAY)
                    app.processEvents()
                    # Offscreen runs have no real fonts and measure text wider
                    # than QGIS does; the panel is then as narrow as the rule allows.
                    tightest = (overlay.notice.buttons_width() + 2 * overlay_module._CARD_MARGIN
                                + 2 * overlay_module._OVERLAY_MIN_MARGIN)
                    width = max(201, tightest)
                    host.resize(width, 800)
                    app.processEvents()
                    print(f'RESULT narrow lock card, service {service}: panel {width} px '
                          f'(buttons need {overlay.notice.buttons_width()} px), card '
                          f'{overlay.notice.width()} px')
                    self.assertLess(overlay.notice.x(), overlay_module._OVERLAY_MARGIN + 1)
                    card = overlay.notice.rect()
                    shown = [b for b in (overlay.button, overlay.key_button) if not b.isHidden()]
                    self.assertEqual(len(shown), 2 if service else 1)
                    for button in shown:
                        self.assertTrue(card.contains(button.geometry()),
                                        (service, button.text(), button.geometry(), card))
                        self.assertGreaterEqual(button.width(), button.sizeHint().width())
                    self.assertTrue(overlay.rect().contains(overlay.notice.geometry()))
                    if service:
                        # A bigger font while the lock screen is shown (QGIS Options,
                        # Appearance): the two buttons stay as wide as each other.
                        host.resize(max(width, 600), 800)
                        host.setStyleSheet('QPushButton { font-size: 22pt; }')
                        app.processEvents()
                        overlay._place()
                        app.processEvents()
                        widths = {overlay.button.minimumWidth(), overlay.key_button.minimumWidth()}
                        self.assertEqual(len(widths), 1, widths)
                        self.assertGreaterEqual(min(widths), max(overlay.button.sizeHint().width(),
                                                                 overlay.key_button.sizeHint().width()))
                        self.assertEqual(overlay.button.width(), overlay.key_button.width())
            finally:
                os.environ['ALC_LICENCE_RELAY'] = self.base
                host.close()
                host.deleteLater()

    def test_10_the_dialog_activates_checks_and_removes(self):
        dialog_module = module('dialogs.licence_dialog')
        dialog = dialog_module.LicenceDialog()
        changes = []
        dialog.changed.connect(lambda: changes.append(1))
        try:
            self.assertFalse(dialog.key_edit.isHidden())
            self.assertTrue(dialog.remove_button.isHidden())
            self.assertIn('No licence', dialog.state_label.text())
            dialog.key_edit.setText('NOT-A-KEY')
            dialog.activate_button.click()
            self.assertIn('not known', dialog.message.text())
            self.assertEqual(changes, [])
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            self.assertEqual(changes, [1])
            self.assertIn('active', dialog.state_label.text())
            self.assertIn('Railway classifier', dialog.covered_label.text())
            # Another key can always be added: each model has its own.
            self.assertFalse(dialog.key_edit.isHidden())
            self.assertIn('Another licence key', dialog.key_edit.placeholderText())
            # The key is listed with what it unlocks, even alone: "Remove" acts on it.
            self.assertFalse(dialog.keys_list.isHidden())
            self.assertEqual(dialog.keys_list.count(), 1)
            self.assertIn('Railway classifier', dialog.keys_list.item(0).text())
            self.assertEqual(dialog.selected_key(), 'GOOD-KEY')
            self.assertFalse(dialog.remove_button.isHidden())
            self.assertEqual(dialog.key_edit.text(), '')
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            self.assertIn('already on this computer', dialog.message.text())
            self.assertEqual(len(licence.licences()), 1)
            dialog.key_edit.clear()
            dialog.check_button.click()
            self.assertIn('Checked', dialog.message.text())
            self.relay.keys['GOOD-KEY']['status'] = 'disabled'
            dialog.check_button.click()
            self.assertIn('disabled', dialog.state_label.text())
            self.assertFalse(dialog.key_edit.isHidden())      # another key can be entered
            dialog.remove_button.click()
            self.assertEqual(self.confirmed, ['GOOD-KEY'])
            self.assertIn('No licence', dialog.state_label.text())
            self.assertIn('Railway classifier', dialog.message.text())     # says what left
            self.assertIn('activated again', dialog.message.text())
            self.assertFalse(licence.state_path().exists())
            self.assertTrue(dialog.keys_list.isHidden())
            # Two keys, one per model: both are listed and each can be removed on its own.
            for key in ('RAIL-ONLY', 'POWER-ONLY'):
                dialog.key_edit.setText(key)
                dialog.activate_button.click()
                self.assertIn('activated', dialog.message.text())
            self.assertFalse(dialog.keys_list.isHidden())
            self.assertEqual(dialog.keys_list.count(), 2)
            rows = [dialog.keys_list.item(row).text() for row in range(2)]
            self.assertIn('Railway classifier', rows[0])
            self.assertNotIn('Power lines', rows[0])
            self.assertIn('Power lines classifier', rows[1])
            self.assertNotIn('RAIL-ONLY', rows[0])              # keys are shown shortened
            self.assertIn('2 licences active', dialog.state_label.text())
            self.assertEqual(dialog.selected_key(), 'POWER-ONLY')   # the key just added
            dialog.keys_list.setCurrentRow(0)
            dialog.remove_button.click()
            self.assertEqual([entry['key'] for entry in licence.licences()], ['POWER-ONLY'])
            self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], {})
            self.assertEqual(len(self.relay.keys['POWER-ONLY']['instances']), 1)
            self.assertEqual(self.confirmed, ['GOOD-KEY', 'RAIL-ONLY'])
            self.assertEqual(dialog.keys_list.count(), 1)
            self.assertIn('Power lines classifier', dialog.keys_list.item(0).text())
            self.assertTrue(registry.RAILWAY.locked)
            self.assertFalse(registry.POWER_LINES.locked)
        finally:
            dialog.close()

    def test_11_one_key_per_model_on_the_same_computer(self):
        content = b'railway weights for the test ' * 2048
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        power = licence.activate('POWER-ONLY')
        self.assertTrue(registry.RAILWAY.locked)
        self.assertFalse(registry.POWER_LINES.locked)
        rail = licence.activate('RAIL-ONLY')
        self.assertFalse(registry.RAILWAY.locked)
        self.assertFalse(registry.POWER_LINES.locked)
        # One label for this installation, whatever the number of keys.
        self.assertEqual(power['instance_name'], rail['instance_name'])
        self.assertEqual([entry['key'] for entry in licence.licences()], ['POWER-ONLY', 'RAIL-ONLY'])
        self.assertEqual(licence.covered_names(), ['Railway classifier', 'Power lines classifier'])
        self.assertEqual(licence.covered_names(licence.licences()[1]), ['Railway classifier'])
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('RAIL-ONLY')
        self.assertEqual(caught.exception.code, 'already_here')
        self.assertEqual(len(self.relay.keys['RAIL-ONLY']['instances']), 1)   # no second seat taken
        # The download is asked with the key that covers the model, first.
        before = self.posts('/v1/download')
        grant = licence.model_download(RAIL.id)
        self.assertEqual(grant['sha256'], hashlib.sha256(content).hexdigest())
        self.assertEqual(self.posts('/v1/download'), before + 1)
        # One key is disabled by the issuer: the other model stays unlocked.
        self.relay.keys['POWER-ONLY']['status'] = 'disabled'
        states = licence.refresh(force=True)
        self.assertEqual([entry['status'] for entry in states], ['disabled', 'active'])
        self.assertFalse(registry.RAILWAY.locked)
        self.assertTrue(registry.POWER_LINES.locked)
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'active')
        self.assertIn('1 of the 2', sentence)
        self.assertTrue(licence.model_download(RAIL.id)['url'])
        # A key that ended here can be entered again once it works again.
        self.relay.keys['POWER-ONLY']['status'] = 'active'
        self.relay.keys['POWER-ONLY']['instances'].clear()
        licence.activate('POWER-ONLY')
        self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY', 'POWER-ONLY'])
        self.assertTrue(all(entry['status'] == 'active' for entry in licence.licences()))
        # Removing one key leaves the other; removing the last one removes the file.
        licence.deactivate('RAIL-ONLY')
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual([entry['key'] for entry in licence.licences()], ['POWER-ONLY'])
        with self.assertRaises(licence.LicenceError) as caught:
            licence.model_download(RAIL.id)
        self.assertEqual(caught.exception.code, 'not_entitled')
        licence.deactivate('POWER-ONLY')
        self.assertFalse(licence.state_path().exists())
        with self.assertRaises(licence.LicenceError) as caught:
            licence.model_download(RAIL.id)
        self.assertEqual(caught.exception.code, 'no_licence')

    def test_12_the_first_file_layout_is_still_read(self):
        licence.state_path().write_text(json.dumps({
            'key': 'GOOD-KEY', 'instance_id': 'abc', 'instance_name': 'QGIS 0a1b2c3d',
            'status': 'active', 'entitlements': ['railway'], 'holder': 'Test Holder',
            'validated_at': time.time(), 'activated_at': time.time(), 'expires_at': None}),
            encoding='utf-8')
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(licence.load_state()['instance_name'], 'QGIS 0a1b2c3d')
        self.assertEqual([entry['key'] for entry in licence.licences()], ['GOOD-KEY'])
        # Adding a key rewrites the file in the current layout and keeps the label.
        added = licence.activate('POWER-ONLY')
        self.assertEqual(added['instance_name'], 'QGIS 0a1b2c3d')
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        self.assertEqual(stored['version'], 2)
        self.assertEqual([entry['key'] for entry in stored['licences']], ['GOOD-KEY', 'POWER-ONLY'])
        # A file that is not a licence file unlocks nothing in a QGIS that
        # never read it whole, and is never taken for "no licence" (test_43).
        for junk in ('', '[]', '{"licences": "x"}', '{"licences": [{"status": "active"}]}', 'not json'):
            licence.state_path().write_text(junk, encoding='utf-8')
            licence._LAST_READ.clear()
            self.assertEqual(licence.licences(), [], junk)
            self.assertTrue(registry.RAILWAY.locked)
            self.assertEqual(licence.describe()[0], 'damaged', junk)
            self.assertEqual(licence.state_path().read_text(encoding='utf-8'), junk)

    def test_13_each_model_has_its_own_purchase_page(self):
        notice_module = module('widgets.lock_overlay')
        pages = {'railway': 'https://shop.example.org/buy/rail',
                 'power_lines': 'https://shop.example.org/buy/power'}
        with patch.object(licence_config, 'PURCHASE_URLS', pages):
            self.assertEqual(licence_config.purchase_url('railway'), pages['railway'])
            self.assertEqual(licence_config.purchase_url('power_lines'), pages['power_lines'])
            self.assertEqual(licence_config.purchase_url('airborne'), '')
            notice = notice_module.LockNotice()
            notice.set_classifier(registry.RAILWAY)
            self.assertEqual(notice.button.text(), '1. Buy a licence ↗')
            self.assertEqual(notice.key_button.text(), '2. Enter your key')
            self.assertIn(pages['railway'], notice.button.toolTip())
            notice.set_classifier(registry.POWER_LINES)
            self.assertIn(pages['power_lines'], notice.button.toolTip())
            with patch.object(licence_config, 'PURCHASE_URL', 'https://shop.example.org'):
                self.assertEqual(licence_config.purchase_url('airborne'), 'https://shop.example.org')
            os.environ.pop('ALC_LICENCE_RELAY')
            with patch.object(licence_config, 'RELAY_URL', ''):     # no service: no page either
                self.assertEqual(licence_config.purchase_url('railway'), '')
        with patch.object(licence_config, 'PURCHASE_URLS', {'railway': 'http://shop.example.org/x'}):
            os.environ['ALC_LICENCE_RELAY'] = self.base
            self.assertEqual(licence_config.purchase_url('railway'), '')     # HTTPS only

    # ------------------------------------------------------------------
    def _model_manager(self, stack, content, part=64 * 1024):
        """A manager of the Railway model whose released file is ``content``,
        with small parts and no pause between tries."""
        spec = replace(RAIL, weights_sha256=hashlib.sha256(content).hexdigest(), weights_urls=(),
                       weights_size_mb=len(content) / 1e6)
        models = self.folder / 'models'
        stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                         staticmethod(lambda: models)))
        stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                         lambda self, key, default=None, **kw: default))
        stack.enter_context(patch.object(manager_module.ModelManager, 'PART_BYTES', part))
        stack.enter_context(patch.object(manager_module.ModelManager, 'PART_WAITS_S', (0.0, 0.0, 0.0)))
        return manager_module.ModelManager(spec), spec, models

    def test_14_a_download_survives_a_bad_connection(self):
        content = os.urandom(300_000)
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        licence.activate('GOOD-KEY')

        def trouble(relay):
            served = len(relay.ranges)
            if served == 1:
                relay.cuts.append(10_000)        # the 2nd part stops after 10 000 bytes
            elif served == 2:
                relay.failures = 1               # then the service answers an error once
            elif served == 4:
                relay.expire_addresses()         # and the download address ends

        self.relay.after_get = trouble
        with ExitStack() as stack:
            manager, spec, models = self._model_manager(stack, content)
            seen = []
            ok, message = manager.ensure_available(progress_callback=lambda got, total: seen.append((got, total)))
            self.assertTrue(ok, message)
            self.assertEqual(manager.get_model_path().read_bytes(), content)
            self.assertTrue(manager.is_model_available())
            starts = [int(wanted[len('bytes='):].split('-')[0]) for wanted in self.relay.ranges]
            print('    part requests started at', starts)
            self.assertEqual(self.relay.ranges[0], 'bytes=0-65535')
            self.assertEqual(starts, sorted(starts))            # never started over
            self.assertIn(starts[2], (65536, 75536))            # went on where the file stopped
            self.assertGreater(len(starts), 6)                  # the troubles did happen
            self.assertEqual(seen[-1], (len(content), len(content)))
            self.assertTrue(all(got <= len(content) for got, _total in seen))
            self.assertGreaterEqual(len(self.relay.downloads), 3)   # addresses were renewed
            self.assertTrue(all(body['sha256'] == spec.weights_sha256 for body in self.relay.downloads))
            self.assertEqual(list(models.rglob('*.part')), [])

    def test_15_a_download_that_cannot_finish_says_so_and_leaves_nothing(self):
        content = os.urandom(200_000)
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        licence.activate('GOOD-KEY')
        with ExitStack() as stack:
            manager, spec, models = self._model_manager(stack, content)
            self.relay.failures = 99
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('after 4 tries', message)
            self.assertIn('0 MB', message)
            self.assertFalse(manager.get_model_path().exists())
            self.assertEqual(list(models.rglob('*.part')), [])
            self.assertEqual(len(self.relay.ranges), 4)
            # A service that sends the whole file whatever is asked still delivers.
            self.relay.failures = 0
            self.relay.ignore_range = True
            ok, message = manager.ensure_available()
            self.assertTrue(ok, message)
            self.assertEqual(manager.get_model_path().read_bytes(), content)
            # Cancel stops between two parts and leaves nothing behind.
            manager.delete_model()
            self.relay.ignore_range = False
            served = len(self.relay.ranges)
            with self.assertRaises(InterruptedError):
                manager.ensure_available(cancel_callback=lambda: len(self.relay.ranges) > served)
            self.assertFalse(manager.get_model_path().exists())
            self.assertEqual(list(models.rglob('*.part')), [])
            self.assertLess(len(self.relay.ranges), served + 3)
            # The service is not reachable at all: said in plain words.
            self.relay.stop()
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('could not be reached', message)

    def test_16_a_newer_model_never_reaches_a_plugin_that_does_not_carry_it(self):
        carried = b'the model this plugin carries ' * 3000
        newer = b'a newer model of the same classifier ' * 3000
        self.relay.add_model(RAIL.id, carried, entitlement='railway', plugin='1.3.0')
        self.relay.add_model(RAIL.id, newer, entitlement='railway', plugin='99.0.0')
        licence.activate('GOOD-KEY')
        with ExitStack() as stack:
            manager, spec, _models = self._model_manager(stack, carried)
            ok, message = manager.ensure_available()
            self.assertTrue(ok, message)
            self.assertEqual(manager.get_model_path().read_bytes(), carried)
            # A version the service does not hold: said, with what to do.
            gone = manager_module.ModelManager(replace(spec, weights_sha256='f' * 64))
            gone.delete_model()
            ok, message = gone.ensure_available()
            self.assertFalse(ok)
            self.assertIn('Update the plugin', message)
        # The newer model is announced, with the plugin version that brings it.
        updates = licence.model_updates()
        self.assertEqual([(update['classifier'], update['model'], update['plugin']) for update in updates],
                         [('railway', RAIL.id, '99.0.0')])
        self.assertIn('99.0.0', updates[0]['text'])
        dialog = module('dialogs.licence_dialog').LicenceDialog()
        try:
            self.assertFalse(dialog.updates_label.isHidden())
            self.assertIn('version 99.0.0', dialog.updates_label.text())
        finally:
            dialog.close()
        # Nothing is announced for a version this plugin is not older than, or a
        # version text that is not a version.
        for said in ('0.0.1', config.PLUGIN_VERSION, 'latest', '<b>9</b>', ''):
            self.relay.models[RAIL.id]['versions'][0]['plugin'] = said
            licence.refresh(force=True)
            self.assertEqual(licence.model_updates(), [], said)
        # Nor when the newest model is the one this plugin carries.
        self.relay.models[RAIL.id]['versions'][0].update(plugin='99.0.0', sha256=RAIL.weights_sha256)
        licence.refresh(force=True)
        self.assertEqual(licence.model_updates(), [])
        dialog = module('dialogs.licence_dialog').LicenceDialog()
        try:
            self.assertTrue(dialog.updates_label.isHidden())
        finally:
            dialog.close()

    def test_17_the_order_and_what_is_charged_are_in_plain_view(self):
        dialog_module = module('dialogs.licence_dialog')
        licence.activate('GOOD-KEY')
        with patch.object(licence_config, 'MANAGE_URL', ''):
            dialog = dialog_module.LicenceDialog()
            try:
                self.assertTrue(dialog.manage_button.isHidden())     # no such page: no button
            finally:
                dialog.close()
        with patch.object(licence_config, 'MANAGE_URL', 'https://store.example.org/billing'):
            dialog = dialog_module.LicenceDialog()
            try:
                self.assertFalse(dialog.manage_button.isHidden())
                self.assertEqual(dialog.manage_button.text(), 'Your purchase and invoice ↗')
                self.assertFalse(dialog.manage_note.isHidden())
                self.assertIn('Nothing renews by itself', dialog.manage_note.text())
                self.assertNotIn('subscription', dialog.manage_note.text()
                                 + dialog.manage_button.text() + dialog.manage_button.toolTip())
                with patch.object(dialog_module.QDesktopServices, 'openUrl') as opened:
                    dialog.manage_button.click()
                self.assertEqual(opened.call_args[0][0].toString(), 'https://store.example.org/billing')
                # Without a key on this computer there is nothing to manage from here.
                dialog.remove_button.click()
                self.assertTrue(dialog.manage_button.isHidden())
                self.assertTrue(dialog.manage_note.isHidden())
            finally:
                dialog.close()
        with patch.object(licence_config, 'MANAGE_URL', 'http://store.example.org/billing'):
            self.assertEqual(licence_config.manage_url(), '')    # HTTPS only

    def test_19_a_place_at_the_service_is_never_lost(self):
        """A lost answer, the same key entered again, a file that cannot be
        written, a removal without internet: none of them costs a computer."""
        seats = self.relay.keys['GOOD-KEY']['instances']          # a key for ONE computer
        real_post = licence._post
        lost = []

        def answer_lost_once(path, payload, timeout_ms=None):
            answer = real_post(path, payload, timeout_ms)
            if path == '/v1/activate' and not lost:
                lost.append(payload['instance_name'])
                raise licence.LicenceUnreachable('the answer was lost on the way', 'unreachable')
            return answer
        with patch.object(licence, '_post', answer_lost_once):
            with self.assertRaises(licence.LicenceUnreachable):
                licence.activate('GOOD-KEY')
            self.assertEqual(len(seats), 1)                   # the service did take a place
            self.assertEqual(licence.licences(), [])
            self.assertTrue(registry.RAILWAY.locked)
            state = licence.activate('GOOD-KEY')              # the user tries again
        self.assertEqual(state['instance_name'], lost[0])     # the same label was sent
        self.assertEqual(list(seats), [state['instance_id']])     # and it got the same place
        self.assertFalse(registry.RAILWAY.locked)
        # The same key entered again after it "ended" here: its own place is checked,
        # no second one is taken (there is none: the key is for one computer).
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        stored['licences'][0].update(status='disabled', reason='said by mistake')
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        self.assertTrue(registry.RAILWAY.locked)
        again = licence.activate('GOOD-KEY')
        self.assertEqual(again['instance_id'], state['instance_id'])
        self.assertEqual(len(seats), 1)
        self.assertFalse(registry.RAILWAY.locked)
        # ...and when the key really ended, entering it again says why and takes nothing.
        self.relay.keys['GOOD-KEY']['status'] = 'disabled'
        licence.refresh(force=True)
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('GOOD-KEY')
        self.assertEqual(caught.exception.code, 'disabled')
        self.relay.keys['GOOD-KEY']['status'] = 'active'
        licence.deactivate()
        self.assertEqual(seats, {})
        # Accepted by the service but the file cannot be written: the place is given back.
        with patch.object(licence.os, 'replace', side_effect=PermissionError(13, 'in use')):
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate('GOOD-KEY')
        self.assertEqual(caught.exception.code, 'not_saved')
        self.assertIn('could not be saved', str(caught.exception))
        self.assertEqual(seats, {})
        self.assertEqual(list(self.folder.glob('*.part')), [])    # no half-written file with the key
        # A file that is busy for an instant (another QGIS window) is retried, not failed.
        real_replace = licence.os.replace
        busy = [2]

        def replace_after_two(source, target):
            if busy[0]:
                busy[0] -= 1
                raise PermissionError(13, 'in use')
            return real_replace(source, target)
        with patch.object(licence.os, 'replace', replace_after_two):
            licence.activate('GOOD-KEY')
        self.assertEqual(len(seats), 1)
        self.assertFalse(registry.RAILWAY.locked)
        # A refused key leaves nothing behind, not even the label.
        licence.deactivate()
        with self.assertRaises(licence.LicenceError):
            licence.activate('NOT-A-KEY')
        self.assertFalse(licence.state_path().exists())

    def test_20_the_days_of_grace_hold_online_too(self):
        # A licence service that refuses every request from the end date on:
        # the days of grace then hold on this computer by themselves. (The
        # service that goes on serving activated installations: test_49.)
        self.relay.serve_grace = False
        self.relay.add_key('ENDS-SOON', limit=1, entitlements=['railway'], expires_at=time.time() + 3600)
        licence.activate('ENDS-SOON')

        def end_was(days_ago):
            moment = time.time() - days_ago * DAY
            self.relay.keys['ENDS-SOON']['expires_at'] = moment
            stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
            stored['licences'][0]['expires_at'] = moment
            stored['licences'][0]['validated_at'] = stored['licences'][0]['asked_at'] = time.time() - 2 * DAY
            licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        end_was(1)
        before = self.posts('/v1/validate')
        licence.refresh()                                    # online, the service says "ended"
        self.assertEqual(self.posts('/v1/validate'), before + 1)
        self.assertFalse(registry.RAILWAY.locked)            # one day past the end: still usable
        self.assertEqual(licence.licences()[0]['status'], 'active')
        licence.refresh(force=True)
        self.assertFalse(registry.RAILWAY.locked)
        end_was(13)
        licence.refresh()
        self.assertFalse(registry.RAILWAY.locked)
        end_was(15)                                          # past the 14 days
        licence.refresh()
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(licence.licences()[0]['status'], 'expired')
        self.assertIn('This licence key ended on', licence.describe()[1])
        self.assertIn('days of grace ended on', licence.describe()[1])
        # Extended by the author meanwhile: the same key works again by itself.
        self.relay.keys['ENDS-SOON']['expires_at'] = time.time() + 300 * DAY
        self.age_state(2)
        licence.refresh()
        self.assertFalse(registry.RAILWAY.locked)

    def test_21_nothing_unexpected_ends_or_empties_a_licence(self):
        licence.activate('GOOD-KEY')
        before = licence.licences()[0]
        # The service is busy: nothing changes, and it is said as such with 'Check now'.
        self.relay.busy = 2
        self.age_state(40)
        licence.refresh()
        self.assertFalse(registry.RAILWAY.locked)
        with self.assertRaises(licence.LicenceError) as caught:
            licence.refresh(force=True)
        self.assertEqual(caught.exception.code, 'upstream_unavailable')
        self.assertFalse(registry.RAILWAY.locked)
        # "ok" that says nothing of what the key unlocks is not an answer.
        for answer in ({'ok': True}, {'ok': True, 'entitlements': []}, {'ok': True, 'entitlements': 'railway'}):
            with patch.object(licence, '_post', return_value=answer):
                with self.assertRaises(licence.LicenceError):
                    licence.refresh(force=True)
            self.assertEqual(licence.licences()[0]['entitlements'], before['entitlements'], answer)
            self.assertFalse(registry.RAILWAY.locked)
        # An end date that is not a number, in an answer or in the file: no error, no lock for ever.
        for odd in ('2027-12-01T00:00:00Z', '', [], {'a': 1}, True, float('nan'), 1.9e15):
            stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
            stored['licences'][0]['expires_at'] = odd if odd == odd else 'NaN'
            licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
            self.assertFalse(registry.RAILWAY.locked, repr(odd))
            self.assertEqual(licence.describe()[0], 'active', repr(odd))
            dialog = module('dialogs.licence_dialog').LicenceDialog()
            try:
                self.assertIn('Active', dialog.keys_list.item(0).text(), repr(odd))
            finally:
                dialog.close()
            licence.refresh_quietly()
        # The clock of the computer went back: the key is asked about, not kept for ever.
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        stored['licences'][0]['validated_at'] = stored['licences'][0]['asked_at'] = time.time() + 10 * DAY
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        asked = self.posts('/v1/validate')
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), asked + 1)
        # A key that ended long ago is not asked about at every panel for ever.
        self.relay.keys['GOOD-KEY']['status'] = 'disabled'
        licence.refresh(force=True)
        self.assertTrue(registry.RAILWAY.locked)
        self.age_state(3)
        asked = self.posts('/v1/validate')
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), asked + 1)       # daily for the first month
        self.age_state(45)
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        stored['licences'][0]['asked_at'] = time.time() - 3 * DAY
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        asked = self.posts('/v1/validate')
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), asked)           # then monthly

    def test_22_the_window_never_says_a_place_is_free_when_it_is_not(self):
        dialog_module = module('dialogs.licence_dialog')
        licence.activate('GOOD-KEY')
        seats = self.relay.keys['GOOD-KEY']['instances']
        dialog = dialog_module.LicenceDialog()
        try:
            self.assertTrue(dialog.waiting_label.isHidden())
            self.relay.stop()                                 # no internet
            dialog.remove_button.click()
            self.assertIn('removed from this computer', dialog.message.text())
            self.assertIn('not free yet', dialog.message.text())
            self.assertNotIn('activated again', dialog.message.text())
            self.assertFalse(dialog.waiting_label.isHidden())
            self.assertIn('still holds its place', dialog.waiting_label.text())
            self.assertFalse(dialog.check_button.isHidden())      # the way to free it stays in view
            self.assertTrue(dialog.keys_list.isHidden())
            self.assertTrue(registry.RAILWAY.locked)
            self.assertEqual(len(seats), 1)
            dialog.check_button.click()                       # still no internet
            self.assertFalse(dialog.waiting_label.isHidden())
            os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
            dialog.check_button.click()
            self.assertEqual(seats, {})
            self.assertTrue(dialog.waiting_label.isHidden())
            self.assertFalse(licence.state_path().exists())
        finally:
            dialog.close()

    def test_23_a_download_waits_for_a_busy_service_and_says_a_full_disk(self):
        content = bytes(range(256)) * 1200
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        licence.activate('GOOD-KEY')
        with ExitStack() as stack:
            manager, spec, models = self._model_manager(stack, content)
            # The service says "not just now" when the address is asked: asked again.
            self.relay.busy = 2
            ok, message = manager.ensure_available()
            self.assertTrue(ok, message)
            self.assertEqual(manager.get_model_path().read_bytes(), content)
            manager.delete_model()
            # ...and it gives up, with the service's own words, when it stays busy.
            self.relay.busy = 50
            ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('could not be checked just now', message)
            self.assertIn('goes on by itself', message)           # advice for a members' model
            self.assertNotIn('import the weights', message)
            self.relay.busy = 0
            # A disk that is full: said plainly, nothing half-written is left.
            real_open = open

            def full_disk(path, mode='r', *args, **kwargs):
                handle = real_open(path, mode, *args, **kwargs)
                if 'w' in mode and str(path).endswith('.resume'):
                    handle.close()
                    raise OSError(28, 'No space left on device')
                return handle
            with patch('builtins.open', full_disk):
                ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('Cannot write the model file', message)
            self.assertIn('MB free', message)
            # The reason of the system and the folder that holds the models,
            # without the folder or the file of this model (internal names).
            self.assertIn('No space left on device', message)
            self.assertIn(str(manager.models_root()), message)
            for word in (manager.spec.id, manager.spec.weights_filename, 'Errno'):
                self.assertNotIn(word, message)
            self.assertEqual(list(manager.model_dir().glob('*.part')), [])
            self.assertEqual(list(manager.model_dir().glob('*.resume')), [])
            # What a QGIS that was killed left behind is cleared at the next download.
            old = manager.model_dir() / 'weights-old.part'
            young = manager.model_dir() / 'weights-young.part'
            old.write_bytes(b'x' * 10)
            young.write_bytes(b'y' * 10)
            os.utime(old, (time.time() - 3 * DAY, time.time() - 3 * DAY))
            ok, message = manager.ensure_available()
            self.assertTrue(ok, message)
            self.assertFalse(old.exists())
            self.assertTrue(young.exists())
            # No download token in a text shown or logged.
            # (Since 1.4.1 the whole address goes: the host says where it came from.)
            self.assertEqual(manager._without_token('error for https://x/v1/models/m?token=abc.def-123 (reset)'),
                             'error for x (reset)')
            self.assertEqual(manager._without_token('token=abc.def-123 was refused'),
                             'token=... was refused')

    def test_23b_errors_of_the_network_and_the_system_name_the_model(self):
        """What the network and the system say about a weights file reaches
        the user with the name of the model: a download refused by the server
        (QGIS quotes the whole address), weights kept by version 1.0 moved to
        their folder, a weights file that went away or cannot be opened. An
        address that cannot be read does not stop the next one, which
        delivers the model. The files and folders keep their names on disk."""
        import errno
        import re
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        weights_module = module('utils.weights')
        forbidden = re.compile('litept|segformer|treeaibox|urbanfiltering|transformer|pointcept|ptv3',
                               re.IGNORECASE)
        mobile = registry.MODELS[2]
        content = b'mobile mapping weights for the test ' * 2048
        served = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                served.append(self.path)
                if self.path == '/good/' + mobile.weights_filename:
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                else:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b'not found')

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{server.server_port}'
        missing = f'{base}/gone/{mobile.weights_filename}'
        good = f'{base}/good/{mobile.weights_filename}'
        models = self.folder / 'models'
        models.mkdir(parents=True, exist_ok=True)
        lines = []
        saved_url = {}

        def neutral(text, *names):
            self.assertIsNone(forbidden.search(text), text)
            for name in names:
                self.assertNotIn(name, text)

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                                 staticmethod(lambda: models)))
                stack.enter_context(patch.object(
                    manager_module.QgsSettings, 'value',
                    lambda self, key, default=None, **kw: saved_url.get(key, default)))
                for name in ('log_info', 'log_warning', 'log_error'):
                    stack.enter_context(patch.object(manager_module, name, lines.append))
                # 1. The server refuses the file: QGIS quotes its whole address.
                spec = replace(mobile, weights_sha256=hashlib.sha256(content).hexdigest(),
                               weights_urls=(missing,), weights_size_mb=len(content) / 1e6)
                manager = manager_module.ModelManager(spec)
                ok, message = manager.ensure_available()
                self.assertFalse(ok)
                self.assertIn('Could not get the Mobile mapping model weights', message)
                self.assertIn('127.0.0.1', message)
                for text in [message] + lines:
                    neutral(text, mobile.id, mobile.weights_filename, '/gone/')
                self.assertTrue(any('127.0.0.1' in line and 'failed' in line for line in lines), lines)
                # 2. A saved address that cannot be read, then one that works:
                # both are tried, and the model arrives from the second.
                del lines[:]
                del served[:]
                saved_url[manager._url_setting_key()] = 'http://[bad'
                spec = replace(spec, weights_urls=(good,))
                manager = manager_module.ModelManager(spec)
                self.assertEqual(manager.get_candidate_urls(), ['http://[bad', good])
                ok, message = manager.ensure_available()
                self.assertTrue(ok, message)
                self.assertEqual(manager.get_model_path().read_bytes(), content)
                self.assertEqual(served, ['/good/' + mobile.weights_filename])
                self.assertTrue(any('source 1 of 2: the download address' in line for line in lines), lines)
                self.assertTrue(any('source 2 of 2: 127.0.0.1' in line for line in lines), lines)
                for text in lines:
                    neutral(text, mobile.id, mobile.weights_filename)
                saved_url.clear()
                # 3. Weights kept by version 1.0, directly in the models folder.
                del lines[:]
                standard = registry.MODELS[1]
                payload = b'weights kept by an earlier version'
                kept = replace(standard, weights_sha256=hashlib.sha256(payload).hexdigest())
                legacy = models / kept.weights_filename
                legacy.write_bytes(payload)
                manager = manager_module.ModelManager(kept)
                path = manager.get_model_path()
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(path, models / kept.id / kept.weights_filename)   # names on disk unchanged
                self.assertFalse(legacy.exists())
                self.assertEqual(len(lines), 1, lines)
                self.assertIn('Airborne standard engine', lines[0])
                neutral(lines[0], kept.id, kept.weights_filename)
                # ... and when they cannot be moved, with the reason of the system only.
                del lines[:]
                path.unlink()
                legacy.write_bytes(payload)

                def refused(self, target):
                    raise PermissionError(errno.EACCES, 'Permission denied', str(self), None, str(target))
                with patch.object(type(legacy), 'replace', refused):
                    self.assertEqual(manager.get_model_path(), legacy)
                self.assertEqual(len(lines), 1, lines)
                self.assertIn('Permission denied', lines[0])
                neutral(lines[0], kept.id, kept.weights_filename, str(models))
            # 4. A weights file that went away, or that cannot be opened, when the run loads it.
            for spec in registry.MODELS:
                gone = self.folder / spec.id / spec.weights_filename
                with self.assertRaises(weights_module.WeightsUnreadable) as caught:
                    with weights_module.verified_weights(gone, spec.id):
                        self.fail('a file that is not there was opened')
                text = str(caught.exception)
                self.assertIn(spec.short_name, text)
                self.assertIn('downloads it again', text)
                neutral(text, spec.id, spec.weights_filename, str(self.folder))
                self.assertIsInstance(caught.exception, OSError)
                self.assertIsNone(caught.exception.__cause__)
                self.assertTrue(caught.exception.__suppress_context__)
                denied = PermissionError(errno.EACCES, 'Permission denied', str(gone))
                with patch('builtins.open', side_effect=denied):
                    with self.assertRaises(weights_module.WeightsUnreadable) as caught:
                        with weights_module.verified_weights(gone, spec.id):
                            self.fail('a file that cannot be opened was opened')
                text = str(caught.exception)
                self.assertIn(spec.short_name, text)
                self.assertIn('Permission denied', text)
                neutral(text, spec.id, spec.weights_filename, str(self.folder))
        finally:
            server.shutdown()
            server.server_close()

    def test_24_no_key_and_no_token_in_the_log(self):
        import logging
        content = b'railway weights for the test ' * 2048
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        self.relay.add_key('LIDAR-RAIL-11112222-3333-4444-5555-666677778888', limit=1, entitlements=['railway'])
        key = 'LIDAR-RAIL-11112222-3333-4444-5555-666677778888'
        seen = []

        class Keep(logging.Handler):
            def emit(self, record):
                seen.append(record.getMessage())
        handler = Keep()
        root = logging.getLogger()
        root.addHandler(handler)
        previous = root.level
        root.setLevel(logging.DEBUG)
        try:
            with ExitStack() as stack:
                manager, spec, models = self._model_manager(stack, content)
                licence.activate(key)
                self.relay.cuts = [1000]
                ok, message = manager.ensure_available()
                self.assertTrue(ok, message)
                licence.refresh(force=True)
                licence.deactivate(key)
        finally:
            root.setLevel(previous)
            root.removeHandler(handler)
        text = '\n'.join(seen)
        self.assertIn(licence.mask(key), text)                # it was logged, shortened
        self.assertNotIn(key, text)
        self.assertNotIn(key[10:30], text)
        for token in self.relay.tokens:
            self.assertNotIn(token, text)

    def test_18_remove_names_its_key_and_is_confirmed(self):
        """The window is the same from every classifier: "Remove" acts on the key
        selected in the list, says which one, and does nothing without a yes."""
        dialog_module = module('dialogs.licence_dialog')
        licence.activate('RAIL-ONLY')
        # Opened from the Power lines lock screen while only a Railway key is here.
        dialog = dialog_module.LicenceDialog(classifier_id='power_lines')
        try:
            self.assertFalse(dialog.keys_list.isHidden())
            self.assertIn('Railway classifier', dialog.keys_list.item(0).text())
            self.assertIn('No key on this computer unlocks the Power lines classifier',
                          dialog.message.text())
            self.assertIn('other models', dialog.message.text())
            self.assertIn('selected', dialog.remove_button.toolTip())
            # "Keep" in the confirmation: nothing leaves, nothing is asked to the service.
            before = self.posts('/v1/deactivate')
            asked = []
            with patch.object(dialog_module.LicenceDialog, '_confirm_removal',
                              lambda dialog, entry: asked.append(entry) or False):
                dialog.remove_button.click()
            self.assertEqual([entry['key'] for entry in asked], ['RAIL-ONLY'])
            self.assertEqual(asked[0]['entitlements'], ['railway'])
            self.assertEqual(self.posts('/v1/deactivate'), before)
            self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
            self.assertFalse(registry.RAILWAY.locked)
            self.assertIn('Nothing was removed', dialog.message.text())
        finally:
            dialog.close()
        # The real confirmation names the key (shortened) and what it unlocks, and
        # its default answer keeps the key.
        self._confirm.stop()
        try:
            seen = {}

            def answer(box):
                seen['text'] = box.text()
                seen['more'] = box.informativeText()
                seen['default'] = box.defaultButton().text()
                seen['buttons'] = sorted(button.text() for button in box.buttons())
                return 0
            dialog = dialog_module.LicenceDialog(classifier_id='railway')
            try:
                self.assertEqual(dialog.selected_key(), 'RAIL-ONLY')
                self.assertEqual(dialog.message.text(), '')          # a key here covers Railway
                with patch.object(dialog_module.QMessageBox, 'exec', answer):
                    dialog.remove_button.click()
                self.assertIn('Railway classifier', seen['text'])
                self.assertIn(licence.mask('RAIL-ONLY'), seen['text'])
                self.assertIn('stays valid', seen['more'])
                self.assertEqual(seen['default'], 'Keep')
                self.assertEqual(seen['buttons'], ['Keep', 'Remove'])
                self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
            finally:
                dialog.close()
        finally:
            self._confirm.start()
        # From the menu (no classifier): no remark, the first key is selected.
        dialog = dialog_module.LicenceDialog()
        try:
            self.assertEqual(dialog.message.text(), '')
            self.assertEqual(dialog.selected_key(), 'RAIL-ONLY')
        finally:
            dialog.close()

    # ------------------------------------------------------------------
    def _hold_file(self, target):
        """Patch Path.read_text so that ``target`` cannot be read while the
        returned list is not empty (another program holds the file)."""
        held = []
        real_read = Path.read_text

        def read_text(path, *args, **kwargs):
            if held and str(path) == str(target):
                raise PermissionError(13, 'held by another program')
            return real_read(path, *args, **kwargs)
        return held, patch.object(Path, 'read_text', read_text)

    def test_25_a_licence_file_that_cannot_be_read_is_never_taken_for_no_licence(self):
        licence.activate('RAIL-ONLY')
        licence.activate('POWER-ONLY')
        held, holding = self._hold_file(licence.state_path())
        real_post = licence._post

        def answer_then_hold(path, payload, timeout_ms=None):
            answer = real_post(path, payload, timeout_ms)
            held.append(1)                    # held from the first answer on
            return answer
        self.age_state(31)
        with holding:
            # The quiet check: the file is held while the relay answers.
            with patch.object(licence, '_post', answer_then_hold):
                licence.refresh()
            self.assertEqual(self.posts('/v1/validate'), 2)
            self.assertTrue(licence.state_path().exists())
            # What was last read stands while the file is held.
            self.assertFalse(registry.RAILWAY.locked)
            self.assertFalse(registry.POWER_LINES.locked)
        held.clear()
        self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY', 'POWER-ONLY'])

    def test_25b_adding_or_removing_a_key_waits_for_a_readable_file(self):
        licence.activate('RAIL-ONLY')
        licence.activate('POWER-ONLY')
        held, holding = self._hold_file(licence.state_path())
        held.append(1)
        with holding:
            # Adding or removing a key, or 'Check now', is refused and changes nothing.
            for call in (lambda: licence.activate('TWO-SEATS'), lambda: licence.deactivate('RAIL-ONLY'),
                         lambda: licence.refresh(force=True)):
                with self.assertRaises(licence.LicenceError) as caught:
                    call()
                self.assertEqual(caught.exception.code, 'not_read')
                self.assertIn('could not be read', str(caught.exception))
            self.assertEqual(self.posts('/v1/validate'), 0)
            self.assertEqual(self.posts('/v1/activate'), 2)
            self.assertEqual(self.posts('/v1/deactivate'), 0)
        held.clear()
        self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY', 'POWER-ONLY'])
        self.assertTrue(all(entry['status'] == 'active' for entry in licence.licences()))
        self.assertEqual(self.relay.keys['TWO-SEATS']['instances'], {})
        self.assertEqual(len(self.relay.keys['RAIL-ONLY']['instances']), 1)
        # The window says it in plain words.
        dialog = module('dialogs.licence_dialog').LicenceDialog()
        try:
            held.append(1)
            with holding:
                dialog.check_button.click()
            held.clear()
            self.assertIn('could not be read', dialog.message.text())
            self.assertEqual(dialog.keys_list.count(), 2)
        finally:
            dialog.close()

    def test_26_a_key_entered_again_keeps_the_place_the_relay_gives_back(self):
        """Removed without internet, entered again when the removal still gets no
        answer: the relay gives the same place back, which is never freed later."""
        seats = self.relay.keys['GOOD-KEY']['instances']
        first = licence.activate('GOOD-KEY')
        self.relay.stop()
        self.assertIs(licence.deactivate(), False)
        self.assertEqual(licence.pending_removals(), 1)
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        self.relay.busy = 1                   # the pending removal gets "not just now"
        again = licence.activate('GOOD-KEY')
        self.assertEqual(again['instance_id'], first['instance_id'])
        self.assertEqual(licence.pending_removals(), 0)
        licence.refresh(force=True)
        self.assertEqual(licence.licences()[0]['status'], 'active')
        self.assertEqual(list(seats), [first['instance_id']])
        self.assertFalse(registry.RAILWAY.locked)
        self.assertTrue(licence.free_pending_removals_quietly() is False)
        self.assertEqual(list(seats), [first['instance_id']])

    def _other_window(self, when, action):
        """A patched _post that runs ``action`` (done in another QGIS window)
        just before the first request for which ``when(path, payload)`` holds."""
        real_post = licence._post
        done = []

        def post(path, payload, timeout_ms=None):
            if not done and when(path, payload):
                done.append(1)
                action()
            return real_post(path, payload, timeout_ms)
        return done, patch.object(licence, '_post', post)

    def test_27_one_window_never_undoes_what_another_did_meanwhile(self):
        licence.activate('RAIL-ONLY')
        licence.activate('POWER-ONLY')
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        rail, power = stored['licences']
        rail.update(status='disabled', reason='said by mistake', asked_at=time.time() - 3 * 3600,
                    validated_at=time.time() - 3 * 3600)
        power.update(validated_at=time.time() - 31 * DAY, asked_at=time.time() - 31 * DAY)
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        self.assertTrue(registry.RAILWAY.locked)
        # The quiet check asks about Power lines only; the Railway key is entered
        # again in another window meanwhile.
        done, other = self._other_window(
            lambda path, payload: path == '/v1/validate' and payload['key'] == 'POWER-ONLY',
            lambda: licence.activate('RAIL-ONLY'))
        with other:
            licence.refresh()
        self.assertEqual(done, [1])
        self.assertEqual({entry['key']: entry['status'] for entry in licence.licences()},
                         {'RAIL-ONLY': 'active', 'POWER-ONLY': 'active'})
        self.assertFalse(registry.RAILWAY.locked)

    def test_27b_a_removal_keeps_a_key_added_meanwhile_in_another_window(self):
        licence.activate('RAIL-ONLY')
        done, other = self._other_window(lambda path, payload: path == '/v1/deactivate',
                                         lambda: licence.activate('TWO-SEATS'))
        with other:
            licence.deactivate('RAIL-ONLY')
        self.assertEqual(done, [1])
        self.assertEqual([entry['key'] for entry in licence.licences()], ['TWO-SEATS'])
        self.assertFalse(registry.RAILWAY.locked)

    def test_27c_an_activation_keeps_a_removal_done_meanwhile_in_another_window(self):
        licence.activate('TWO-SEATS')
        done, other = self._other_window(lambda path, payload: path == '/v1/activate',
                                         lambda: licence.deactivate('TWO-SEATS'))
        with other:
            licence.activate('GOOD-KEY')
        self.assertEqual(done, [1])
        self.assertEqual([entry['key'] for entry in licence.licences()], ['GOOD-KEY'])
        self.assertEqual(self.relay.keys['TWO-SEATS']['instances'], {})
        self.assertEqual(licence.pending_removals(), 0)

    def test_28_offline_a_key_keeps_its_whole_year_and_its_days_of_grace(self):
        checked = time.time() - 400 * DAY

        def entry(**changes):
            return dict({'key': 'K', 'instance_id': 'i', 'status': 'active', 'entitlements': ['railway'],
                         'validated_at': checked, 'expires_at': checked + 365 * DAY}, **changes)
        end = checked + 365 * DAY
        # Checked on the day of the purchase only: usable for the 14 days past the end.
        self.assertEqual(licence._kind(entry(), end + 3600), 'active')
        self.assertEqual(licence._kind(entry(), end + 13 * DAY), 'active')
        self.assertEqual(licence._kind(entry(), end + 15 * DAY), 'ended')
        # A paid year of 366 days (29 February) is not cut short.
        leap = entry(expires_at=checked + 366 * DAY)
        self.assertEqual(licence._kind(leap, checked + 366 * DAY - 3600), 'active')
        # Without an end date, a year without an answer stays the limit.
        self.assertEqual(licence._kind(entry(expires_at=None), checked + 364 * DAY), 'active')
        self.assertEqual(licence._kind(entry(expires_at=None), checked + 366 * DAY), 'check_needed')
        # The same through the file, as the panels ask it.
        licence.state_path().write_text(json.dumps({'version': 2, 'instance_name': 'QGIS 0a1b2c3d',
                                                    'licences': [entry()]}), encoding='utf-8')
        self.assertTrue(licence.entitled('railway', now=end + 3600))
        self.assertEqual(licence.describe(now=end + 3600)[0], 'active')
        self.assertFalse(licence.entitled('railway', now=end + 15 * DAY))

    def test_29_the_licence_file_is_kept_out_of_the_cache_folder(self):
        home = self.folder / 'home'
        with patch.object(Path, 'home', return_value=home):
            # Windows: the machine-local folder, never the roaming one (a roaming
            # profile would carry the activation to other computers).
            with patch.dict(os.environ, {'LOCALAPPDATA': str(self.folder / 'local'),
                                         'APPDATA': str(self.folder / 'roaming')}):
                self.assertEqual(licence.config_dir('win32'), self.folder / 'local' / 'LiDAR AI Classifier')
                # The roaming folder of the development builds is an old place, on Windows only.
                self.assertEqual(licence._old_state_paths('win32')[-1],
                                 self.folder / 'roaming' / 'LiDAR AI Classifier' / 'licence.json')
                self.assertNotIn(self.folder / 'roaming' / 'LiDAR AI Classifier' / 'licence.json',
                                 licence._old_state_paths('linux'))
            for value in ('', 'relative\\folder'):
                with patch.dict(os.environ, {'LOCALAPPDATA': value, 'APPDATA': str(self.folder / 'roaming')}):
                    self.assertEqual(licence.config_dir('win32'),
                                     home / 'AppData' / 'Local' / 'LiDAR AI Classifier')
            self.assertEqual(licence.config_dir('darwin'),
                             home / 'Library' / 'Application Support' / 'LiDAR AI Classifier')
            with patch.dict(os.environ, {'XDG_CONFIG_HOME': str(self.folder / 'xdg')}):
                self.assertEqual(licence.config_dir('linux'), self.folder / 'xdg' / 'lidar-ai-classifier')
            with patch.dict(os.environ, {'XDG_CONFIG_HOME': 'relative/folder'}):
                self.assertEqual(licence.config_dir('linux'), home / '.config' / 'lidar-ai-classifier')
            with patch.dict(os.environ):
                os.environ.pop('XDG_CONFIG_HOME', None)
                self.assertEqual(licence.config_dir('linux'), home / '.config' / 'lidar-ai-classifier')
        # Not in the cache folder, which may be deleted, or moved by a variable.
        cache = Path(module('utils.venv_manager').CACHE_DIR)
        self.assertNotIn(cache, [licence.config_dir(), *licence.config_dir().parents])
        self.assertNotIn(licence.config_dir(), [cache, *cache.parents])
        self.assertEqual(licence._old_state_paths()[0], cache / 'licence.json')

    def _moving(self, name, olds):
        """state_path() as for a user (no ALC_LICENCE_STATE), with the new
        folder and the old places inside this test's folder."""
        os.environ.pop('ALC_LICENCE_STATE', None)
        new = self.folder / name / 'LiDAR AI Classifier'
        stack = ExitStack()
        stack.enter_context(patch.object(licence, 'config_dir', return_value=new))
        stack.enter_context(patch.object(licence, '_old_state_paths', return_value=list(olds)))
        return new / 'licence.json', stack

    def test_30_a_licence_file_of_an_earlier_version_is_moved_once_and_never_lost(self):
        cache = self.folder / 'cache' / 'licence.json'
        default = self.folder / 'default' / 'licence.json'
        self.use_state('cache/licence.json')
        cache.parent.mkdir()
        licence.activate('RAIL-ONLY')
        text = cache.read_text(encoding='utf-8')
        # Nothing at the old places: nothing is made.
        new, stack = self._moving('empty', [self.folder / 'none' / 'licence.json'])
        with stack:
            self.assertEqual(licence.licences(), [])
            self.assertFalse(new.parent.exists())
        # The new folder cannot be written: the old file is used where it is.
        new, stack = self._moving('config', [cache, default])
        with stack:
            with patch.object(licence.os, 'link', side_effect=OSError(1, 'no')), \
                    patch.object(licence.os, 'replace', side_effect=PermissionError(13, 'denied')):
                self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
                self.assertFalse(registry.RAILWAY.locked)
            # Nothing moved: the new file and the mark of a finished move are not there.
            self.assertFalse(new.exists())
            self.assertFalse((new.parent / 'licence.moved').exists())
            self.assertEqual(cache.read_text(encoding='utf-8'), text)
            # The old file cannot be read just now: nothing moves, nothing is removed.
            held, holding = self._hold_file(cache)
            held.append(1)
            with holding:
                with self.assertRaises(licence.LicenceError) as caught:
                    licence.activate('TWO-SEATS')
                self.assertEqual(caught.exception.code, 'not_read')
            self.assertFalse(new.exists())
            self.assertFalse((new.parent / 'licence.moved').exists())
            # Then it moves (here on a file system without hard links), once.
            with patch.object(licence.os, 'link', side_effect=OSError(1, 'no links here')):
                self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
            self.assertEqual(new.read_text(encoding='utf-8'), text)
            self.assertFalse(cache.exists())
            self.assertTrue((new.parent / 'licence.moved').exists())
            self.assertEqual(list(new.parent.glob('*.part')), [])
            # The cache folder is deleted: the licence stays.
            shutil.rmtree(cache.parent)
            self.assertFalse(registry.RAILWAY.locked)
            self.assertEqual(licence.state_path(), new)
            # Keys are added and removed at the new place.
            licence.activate('POWER-ONLY')
            self.assertEqual(len(json.loads(new.read_text(encoding='utf-8'))['licences']), 2)
            licence.deactivate()
            self.assertFalse(new.exists())
            self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], {})
            # A file put back at the old place later is not read again.
            cache.parent.mkdir()
            cache.write_text(text, encoding='utf-8')
            self.assertEqual(licence.licences(), [])
            self.assertTrue(cache.exists())
        # A file in the cache folder in use and one in the default folder: both kept.
        self.use_state('two/cache.json')
        (self.folder / 'two').mkdir()
        licence.activate('RAIL-ONLY')
        first = Path(os.environ['ALC_LICENCE_STATE'])
        self.use_state('two/default.json')
        licence.activate('POWER-ONLY')
        second = Path(os.environ['ALC_LICENCE_STATE'])
        label = json.loads(first.read_text(encoding='utf-8'))['instance_name']
        new, stack = self._moving('merged', [first, second])
        with stack:
            self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY', 'POWER-ONLY'])
            self.assertEqual(json.loads(new.read_text(encoding='utf-8'))['instance_name'], label)
            self.assertFalse(first.exists() or second.exists())
            self.assertFalse(registry.RAILWAY.locked)
            self.assertFalse(registry.POWER_LINES.locked)

    def test_31_a_removal_without_internet_is_freed_at_the_next_start(self):
        # Nothing waiting: nothing is asked, nobody is contacted.
        with patch.object(licence, '_post', side_effect=AssertionError('asked')):
            self.assertIs(licence.free_pending_removals_quietly(), False)      # no file at all
        licence.activate('GOOD-KEY')
        seats = self.relay.keys['GOOD-KEY']['instances']
        with patch.object(licence, '_post', side_effect=AssertionError('asked')):
            self.assertIs(licence.free_pending_removals_quietly(), False)
        self.relay.stop()
        self.assertIs(licence.deactivate(), False)
        # Still without internet at the next start: nothing changes, nothing raised.
        self.assertIs(licence.free_pending_removals_quietly(), False)
        self.assertEqual(licence.pending_removals(), 1)
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        # The relay is busy: kept for later.
        self.relay.busy = 1
        self.assertIs(licence.free_pending_removals_quietly(), False)
        self.assertEqual(licence.pending_removals(), 1)
        # A failure nobody expected is swallowed.
        with patch.object(licence, '_post', side_effect=RuntimeError('unexpected')):
            self.assertIs(licence.free_pending_removals_quietly(), False)
        self.assertEqual(licence.pending_removals(), 1)
        # The next start, minutes later (no wait of a day), from two threads at once.
        asked = []
        real_post = licence._post

        def watch(path, payload, timeout_ms=None):
            asked.append((path, timeout_ms))
            return real_post(path, payload, timeout_ms)
        results = []
        with patch.object(licence, '_post', watch):
            threads = [threading.Thread(target=lambda: results.append(licence.free_pending_removals_quietly()))
                       for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
        self.assertEqual(sorted(results), [False, True])
        self.assertEqual(asked, [('/v1/deactivate', licence_config.BACKGROUND_TIMEOUT_MS)])
        self.assertEqual(seats, {})
        self.assertEqual(licence.pending_removals(), 0)
        self.assertFalse(licence.state_path().exists())

    def test_32_the_window_says_who_frees_the_place_of_a_lost_computer(self):
        dialog_module = module('dialogs.licence_dialog')
        metadata = (Path(dialog_module.__file__).resolve().parents[1] / 'metadata.txt').read_text(encoding='utf-8')
        self.assertIn(f'email={licence_config.SUPPORT_CONTACT}\n', metadata)
        licence.activate('GOOD-KEY')                           # its only computer
        self.use_state('another_computer.json')
        dialog = dialog_module.LicenceDialog()
        try:
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            text = dialog.message.text()
            self.assertIn('maximum number of computers', text)  # the relay's own words, kept
            self.assertIn('no longer has it', text)
            self.assertIn("'Free the places of my other computers' below frees the places of every "
                          'computer that has the key.', text)
            self.assertIn(f'If that is not possible, write to {licence_config.SUPPORT_CONTACT}.', text)
            self.assertNotIn('—', text)
            # Only under that refusal.
            dialog.key_edit.setText('NOT-A-KEY')
            dialog.activate_button.click()
            self.assertNotIn(licence_config.SUPPORT_CONTACT, dialog.message.text())
            # A removal without internet says when its place is freed.
            self.use_state('licence.json')
            dialog._show_state()
            self.relay.stop()
            dialog.remove_button.click()
            self.assertIn('the next time QGIS starts with internet access', dialog.waiting_label.text())
        finally:
            dialog.close()

    # ------------------------------------------------------------------
    @unittest.skipUnless(sys.platform.startswith('win'), 'the folders of Windows')
    def test_30b_a_licence_file_in_the_roaming_folder_is_moved_to_the_local_one(self):
        """Development builds kept the licence file in %APPDATA% (roaming): it is
        moved once to %LOCALAPPDATA%, with a file of the cache folder if there is one."""
        licence.activate('RAIL-ONLY')
        rail_text = licence.state_path().read_text(encoding='utf-8')
        self.use_state('power.json')
        licence.activate('POWER-ONLY')
        power_text = licence.state_path().read_text(encoding='utf-8')
        venv_manager = module('utils.venv_manager')

        def computer(name):
            """state_path() as for a user, every folder of Windows inside this test's folder."""
            os.environ.pop('ALC_LICENCE_STATE', None)
            root = self.folder / name
            stack = ExitStack()
            stack.enter_context(patch.dict(os.environ, {
                'LOCALAPPDATA': str(root / 'Local'), 'APPDATA': str(root / 'Roaming'),
                'USERPROFILE': str(root / 'profile')}))
            stack.enter_context(patch.object(venv_manager, 'CACHE_DIR', root / 'cache'))
            roaming = root / 'Roaming' / 'LiDAR AI Classifier' / 'licence.json'
            roaming.parent.mkdir(parents=True)
            return stack, root / 'Local' / 'LiDAR AI Classifier' / 'licence.json', roaming, root / 'cache'

        # Only the roaming file: moved, and the roaming folder, empty now, removed.
        stack, local, roaming, _cache = computer('one')
        roaming.write_text(rail_text, encoding='utf-8')
        with stack:
            self.assertEqual(licence.state_path(), local)
            self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
            self.assertEqual(local.read_text(encoding='utf-8'), rail_text)
            self.assertFalse(roaming.exists())
            self.assertFalse(roaming.parent.exists())
            self.assertFalse(registry.RAILWAY.locked)
            # A file put back in the roaming folder later is not read again.
            roaming.parent.mkdir()
            roaming.write_text(power_text, encoding='utf-8')
            self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
            self.assertTrue(registry.POWER_LINES.locked)
        # A file in the cache folder and one in the roaming folder: both kept,
        # the label of the cache folder first; the roaming folder keeps its other files.
        stack, local, roaming, cache = computer('two')
        cache.mkdir()
        (cache / 'licence.json').write_text(rail_text, encoding='utf-8')
        roaming.write_text(power_text, encoding='utf-8')
        (roaming.parent / 'notes.txt').write_text('kept', encoding='utf-8')
        with stack:
            self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY', 'POWER-ONLY'])
            self.assertEqual(json.loads(local.read_text(encoding='utf-8'))['instance_name'],
                             json.loads(rail_text)['instance_name'])
            self.assertFalse((cache / 'licence.json').exists() or roaming.exists())
            self.assertTrue((roaming.parent / 'notes.txt').exists())
            self.assertFalse(registry.RAILWAY.locked)
            self.assertFalse(registry.POWER_LINES.locked)

    def test_33_free_places_frees_every_computer_of_a_key(self):
        seats = self.relay.keys['TWO-SEATS']['instances']
        record = self.relay.keys['TWO-SEATS']
        self.use_state('a.json')
        licence.activate('TWO-SEATS')
        licence.activate('RAIL-ONLY')
        self.use_state('b.json')
        licence.activate('TWO-SEATS')
        self.use_state('c.json')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('TWO-SEATS')
        self.assertEqual(caught.exception.code, 'limit_reached')
        self.assertFalse(licence.state_path().exists())
        held = set(seats)
        result = licence.free_places(' TWO-SEATS ')
        self.assertEqual(result, {'freed': 2, 'frees_left': 1})
        self.assertEqual(seats, {})
        self.assertEqual(set(record['removed']), held)
        self.assertEqual(len(record['frees']), 1)
        # Sent: the key and the label of this installation, nothing else.
        body = self.relay.free_requests[-1]
        self.assertEqual(sorted(body), ['instance_name', 'key'])
        self.assertEqual(body['key'], 'TWO-SEATS')
        self.assertRegex(body['instance_name'], r'^QGIS [0-9a-f]{8}$')
        # The activation that follows carries the same label and takes a place.
        state = licence.activate('TWO-SEATS')
        self.assertEqual(state['instance_name'], body['instance_name'])
        self.assertEqual(list(seats), [state['instance_id']])
        self.assertFalse(registry.RAILWAY.locked)
        # The other computers must activate the key again: their next check says so.
        self.use_state('b.json')
        self.assertEqual(licence.refresh(force=True)[0]['status'], 'instance_unknown')
        self.assertTrue(registry.RAILWAY.locked)
        # Freed from a computer that has the key itself, with another key and
        # places to free: only its own entries of this key are dropped.
        self.use_state('a.json')
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        stored['leaving'] = [{'key': 'TWO-SEATS', 'instance_id': 'gone-1', 'since': time.time()},
                             {'key': 'GOOD-KEY', 'instance_id': 'kept-1', 'since': time.time()}]
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        rail_seats = dict(self.relay.keys['RAIL-ONLY']['instances'])
        self.assertEqual(licence.free_places('TWO-SEATS'), {'freed': 1, 'frees_left': 0})
        self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        self.assertEqual([item['key'] for item in stored['leaving']], ['GOOD-KEY'])
        self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], rail_seats)
        self.assertFalse(registry.RAILWAY.locked)                     # RAIL-ONLY still unlocks it
        self.use_state('c.json')
        self.assertEqual(licence.refresh(force=True)[0]['status'], 'instance_unknown')
        # A third free within 365 days is refused, with the date from when it is possible.
        self.use_state('a.json')
        licence.activate('TWO-SEATS')
        before = licence.state_path().read_text(encoding='utf-8')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.free_places('TWO-SEATS')
        error = caught.exception
        self.assertEqual(error.code, 'free_limit')
        expected = int(math.ceil(record['frees'][0] + 365 * DAY))
        self.assertEqual(error.next_at, expected)
        self.assertIn('freed twice in the last 365 days', str(error))
        self.assertIn(f'They can be freed again from {licence.moment_text(expected)}.', str(error))
        self.assertRegex(licence.moment_text(expected), r'^\d\d \w+ \d{4} at \d\d:\d\d$')
        self.assertEqual(len(seats), 1)
        self.assertEqual(len(record['frees']), 2)
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), before)
        # Frees older than 365 days no longer count; the one that leaves first names the date.
        record['frees'] = [time.time() - 400 * DAY, time.time() - 300 * DAY, time.time() - 100 * DAY]
        with self.assertRaises(licence.LicenceError) as caught:
            licence.free_places('TWO-SEATS')
        self.assertEqual(caught.exception.next_at, int(math.ceil(record['frees'][1] + 365 * DAY)))
        record['frees'] = [time.time() - 400 * DAY, time.time() - 366 * DAY]
        self.assertEqual(licence.free_places('TWO-SEATS'), {'freed': 1, 'frees_left': 1})
        # A key with no place frees nothing, and it does not count.
        self.assertEqual(licence.free_places('GOOD-KEY'), {'freed': 0, 'frees_left': 2})
        self.assertEqual(self.relay.keys['GOOD-KEY']['frees'], [])
        self.assertEqual(licence.free_places('TWO-SEATS'), {'freed': 0, 'frees_left': 1})
        # Refused keys: their own codes, nothing kept on a computer without a key.
        self.use_state('fresh.json')
        for key, code in (('NOT-A-KEY', 'invalid_key'), ('DISABLED', 'disabled'), ('ENDED', 'expired'),
                          ('  ', 'bad_request')):
            with self.assertRaises(licence.LicenceError) as caught:
                licence.free_places(key)
            self.assertEqual(caught.exception.code, code, key)
            self.assertFalse(licence.state_path().exists(), key)
        # No answer: said as elsewhere, nothing changes here.
        self.relay.stop()
        with self.assertRaises(licence.LicenceUnreachable) as caught:
            licence.free_places('TWO-SEATS')
        self.assertEqual(caught.exception.code, 'unreachable')
        self.assertFalse(licence.state_path().exists())
        self.use_state('a.json')
        before = licence.state_path().read_text(encoding='utf-8')
        with self.assertRaises(licence.LicenceUnreachable):
            licence.free_places('TWO-SEATS')
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), before)

    def _limit_reached_dialog(self, confirm):
        """GOOD-KEY on its only computer; a window on another computer, the
        confirmation of a free answered by ``confirm`` (a list: [answer])."""
        dialog_module = module('dialogs.licence_dialog')
        licence.activate('GOOD-KEY')
        self.use_state('another_computer.json')
        asked = []
        stack = ExitStack()
        stack.enter_context(patch.object(dialog_module.LicenceDialog, '_confirm_free',
                                          lambda dialog, key: asked.append(key) or confirm[0]))
        dialog = dialog_module.LicenceDialog()
        stack.callback(dialog.close)
        return dialog, asked, stack

    def test_34_the_window_frees_the_places_after_a_refusal_for_too_many_computers(self):
        seats = self.relay.keys['GOOD-KEY']['instances']
        confirm = [False]
        dialog, asked, stack = self._limit_reached_dialog(confirm)
        first = list(seats)
        changes = []
        dialog.changed.connect(lambda: changes.append(1))
        with stack:
            self.assertTrue(dialog.free_button.isHidden())
            dialog.key_edit.setText('NOT-A-KEY')
            dialog.activate_button.click()
            self.assertTrue(dialog.free_button.isHidden())            # only after limit_reached
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            self.assertIn('maximum number of computers', dialog.message.text())
            self.assertFalse(dialog.free_button.isHidden())
            self.assertEqual(dialog.free_button.text(), 'Free the places of my other computers')
            # Another key in the field: the button is gone (it acts on the refused key).
            dialog.key_edit.setText('TWO-SEATS')
            self.assertTrue(dialog.free_button.isHidden())
            dialog.key_edit.setText('GOOD-KEY')
            self.assertTrue(dialog.free_button.isHidden())
            dialog.activate_button.click()
            self.assertFalse(dialog.free_button.isHidden())
            # "Cancel" in the confirmation: nothing is asked, nothing changes.
            dialog.free_button.click()
            self.assertEqual(asked, ['GOOD-KEY'])
            self.assertEqual(self.posts('/v1/free-places'), 0)
            self.assertEqual(dialog.message.text(), 'Nothing was freed.')
            self.assertFalse(dialog.free_button.isHidden())
            self.assertEqual(list(seats), first)
            self.assertEqual(changes, [])
            # Confirmed: the places are freed and the key is activated here at once.
            confirm[0] = True
            activations = self.posts('/v1/activate')
            dialog.free_button.click()
            self.assertEqual(asked, ['GOOD-KEY', 'GOOD-KEY'])
            self.assertEqual(self.posts('/v1/free-places'), 1)
            self.assertEqual(self.posts('/v1/activate'), activations + 1)
            text = dialog.message.text()
            self.assertIn('1 place of this key was freed.', text)
            self.assertIn('possible once more for now', text)
            self.assertIn('The key is activated on this computer.', text)
            self.assertNotIn('—', text)
            self.assertTrue(dialog.free_button.isHidden())
            self.assertEqual(dialog.key_edit.text(), '')
            self.assertEqual(changes, [1])
            self.assertEqual(dialog.keys_list.count(), 1)
            self.assertFalse(registry.RAILWAY.locked)
            self.assertEqual(len(seats), 1)
            self.assertNotEqual(list(seats), first)
        # The first computer must activate the key again.
        self.use_state('licence.json')
        self.assertEqual(licence.refresh(force=True)[0]['status'], 'instance_unknown')

    def test_34b_what_follows_a_request_is_never_started_inside_finished(self):
        """A task given to the QGIS task manager from inside ``finished`` of
        another task is sometimes never started (utils.tasks: measured with
        QGIS alone). The licence window starts a request right after another
        (a key is activated once its places were freed), so the answer of a
        request reaches the window from the event loop, after ``finished``
        returned. The same holds for the two licence tasks of the plugin.
        Then 400 pairs of requests, the second started by the answer of the
        first: every one of them ends."""
        import inspect
        dialog_module = module('dialogs.licence_dialog')
        plugin_module = module('plugin')
        told = []

        def inside_finished():
            return any(frame.function == 'finished' for frame in inspect.stack())

        cases = (
            (lambda: dialog_module._RequestTask('a request of the test', lambda: 1), 'request'),
            (plugin_module._FreePlacesTask, 'places'),
            (plugin_module._QuietCheckTask, 'check'),
        )
        for make, name in cases:
            del told[:]
            task = make()
            task.done = lambda *answer, _name=name: told.append((_name, inside_finished()))
            task.finished(True)
            self.assertEqual(told, [], name)                 # not from inside finished
            self.assertTrue(self._pump_until(lambda: told, 5.0), name)
            self.assertEqual(told, [(name, False)])
            self.assertIsNone(task.done)
            # Let go of between the two (the plugin unloaded, the window closed
            # for good): nobody is told.
            del told[:]
            task = make()
            task.done = lambda *answer, _name=name: told.append(_name)
            task.finished(True)
            task.done = None
            self._pump_until(lambda: False, 0.3)
            self.assertEqual(told, [], name)
        # The pairs, through the window and the real task manager.
        dialog = dialog_module.LicenceDialog()
        answers = []
        try:
            started = time.monotonic()
            for number in range(400):
                def second(error, result, _number=number):
                    answers.append((_number, error, result))

                def first(error, result, _number=number, _second=second):
                    # As the window does after "free the places": the next
                    # request at once, from the answer of the first.
                    self.assertTrue(dialog._start(lambda: ('second', _number), _second, 'second'))

                self.assertTrue(dialog._start(lambda: ('first', number), first, 'first'), number)
                self.assertFalse(dialog.is_busy(), number)
                self.assertEqual(answers[-1], (number, '', ('second', number)))
            print(f'RESULT 400 pairs of licence requests, the second started by the answer of the '
                  f'first: all ended, in {time.monotonic() - started:.1f} s')
            self.assertEqual(len(answers), 400)
            from qgis.core import QgsApplication
            self.assertTrue(self._pump_until(
                lambda: QgsApplication.taskManager().countActiveTasks() == 0, 10.0))
        finally:
            dialog.close()

    def test_35_the_confirmation_says_what_freeing_the_places_means(self):
        dialog_module = module('dialogs.licence_dialog')
        licence.activate('GOOD-KEY')
        self.use_state('another_computer.json')
        seen = {}

        def answer(box):
            seen['text'] = box.text()
            seen['more'] = box.informativeText()
            seen['default'] = box.defaultButton().text()
            seen['buttons'] = sorted(button.text() for button in box.buttons())
            return 0                              # closed without a choice: the default
        dialog = dialog_module.LicenceDialog()
        try:
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            with patch.object(dialog_module.QMessageBox, 'exec', answer):
                dialog.free_button.click()
            self.assertIn(licence.mask('GOOD-KEY'), seen['text'])
            self.assertIn('Free the places of every computer that has the key', seen['text'])
            self.assertIn('Every computer that has this key will have to activate it again.', seen['more'])
            self.assertIn('This can be done twice a year', seen['more'])
            self.assertIn(f'If it is not possible, write to {licence_config.SUPPORT_CONTACT}.', seen['more'])
            self.assertNotIn('—', seen['text'] + seen['more'])
            self.assertEqual(seen['default'], 'Cancel')
            self.assertEqual(seen['buttons'], ['Cancel', 'Free the places'])
            self.assertEqual(self.posts('/v1/free-places'), 0)
            self.assertEqual(dialog.message.text(), 'Nothing was freed.')
        finally:
            dialog.close()

    def test_36_the_window_says_when_the_places_can_be_freed_again(self):
        record = self.relay.keys['GOOD-KEY']
        record['frees'] = [time.time() - 200 * DAY, time.time() - 10 * DAY]
        expected = int(math.ceil(record['frees'][0] + 365 * DAY))
        dialog, asked, stack = self._limit_reached_dialog([True])
        with stack:
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            activations = self.posts('/v1/activate')
            dialog.free_button.click()
            text = dialog.message.text()
            self.assertIn('freed twice in the last 365 days', text)
            self.assertIn(f'They can be freed again from {licence.moment_text(expected)}.', text)
            self.assertIn(f'If you need it sooner, write to {licence_config.SUPPORT_CONTACT}.', text)
            self.assertEqual(self.posts('/v1/activate'), activations)    # nothing activated
            self.assertEqual(len(record['instances']), 1)
            self.assertFalse(licence.state_path().exists())               # nothing kept here
            self.assertTrue(registry.RAILWAY.locked)
            # Without internet: said as elsewhere, and the button stays for another try.
            record['frees'] = []
            self.relay.stop()
            dialog.free_button.click()
            self.assertIn('could not be reached', dialog.message.text())
            self.assertFalse(dialog.free_button.isHidden())
            self.assertFalse(licence.state_path().exists())
            self.assertEqual(len(record['instances']), 1)
            self.assertEqual(asked, ['GOOD-KEY', 'GOOD-KEY'])

    # ------------------------------------------------------------------
    def _assert_message_in_full(self, dialog, every_label):
        """The message is laid out at its full height and wholly in view;
        with ``every_label``, every wrapped line of the window too (no scrolling)."""
        from qgis.PyQt.QtWidgets import QLabel
        for _ in range(5):
            app.processEvents()
        message = dialog.message
        text = message.text()
        self.assertTrue(text)
        self.assertTrue(message.wordWrap())
        self.assertGreaterEqual(message.height(), message.heightForWidth(message.width()), text)
        self.assertEqual(message.visibleRegion().boundingRect(), message.rect(),
                         f'part of the message is out of view: {text}')
        if every_label:
            for label in dialog.findChildren(QLabel):
                if not label.isVisible() or not label.text():
                    continue
                needed = (label.heightForWidth(label.width()) if label.wordWrap()
                          else label.sizeHint().height())
                self.assertGreaterEqual(label.height(), needed, label.text())
                self.assertEqual(label.visibleRegion().boundingRect(), label.rect(), label.text())
        # Never taller than the screen allows (the screen of the case: _room).
        self.assertLessEqual(dialog.height(), dialog._room())

    def _long_message_cases(self, scenario):
        """``scenario()`` leaves a long message: checked with a tall screen (the
        window grows), a short one (the content scrolls) and the screen of the
        test (offscreen: 800 x 600)."""
        dialog_module = module('dialogs.licence_dialog')
        for room, every_label in ((3000, True), (320, False), (None, False)):
            with self.subTest(room=room), ExitStack() as stack:
                if room is not None:
                    stack.enter_context(patch.object(dialog_module.LicenceDialog, '_room',
                                                     lambda dialog, r=room: r, create=True))
                dialog = scenario()
                try:
                    self._assert_message_in_full(dialog, every_label)
                finally:
                    dialog.close()
                    dialog.deleteLater()

    def test_41_a_refusal_for_too_many_computers_is_shown_in_full(self):
        """Windows checker seq2_4_limit_reached: the relay's refusal, the way to free
        the places and the support address under the key field, every line in view."""
        dialog_module = module('dialogs.licence_dialog')
        licence.activate('GOOD-KEY')                           # its only computer
        self.use_state('another_computer.json')
        licence.activate('POWER-ONLY')

        def scenario():
            dialog = dialog_module.LicenceDialog()
            dialog.show()
            app.processEvents()
            dialog.key_edit.setText('GOOD-KEY')
            dialog.activate_button.click()
            text = dialog.message.text()
            self.assertIn('maximum number of computers', text)
            self.assertIn(f'If that is not possible, write to {licence_config.SUPPORT_CONTACT}.', text)
            self.assertFalse(dialog.free_button.isHidden())
            return dialog
        self._long_message_cases(scenario)

    def test_42_a_removal_without_internet_is_shown_in_full(self):
        """Windows checker seq2_9_removed_offline: the removal said without
        internet, and the line on the place still held, every line in view."""
        dialog_module = module('dialogs.licence_dialog')

        def scenario():
            if self.relay._server is None:                  # stopped by the case before
                os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
            case = time.monotonic_ns()
            self.use_state(f'offline_{case}.json')
            rail, power = f'RAIL-{case}', f'POWER-{case}'
            self.relay.add_key(rail, entitlements=['railway'])
            self.relay.add_key(power, entitlements=['power_lines'])
            licence.activate(rail)
            licence.activate(power)
            dialog = dialog_module.LicenceDialog()
            dialog.show()
            app.processEvents()
            row = next(i for i in range(dialog.keys_list.count())
                       if dialog.keys_list.item(i).data(dialog_module._KEY_ROLE) == power)
            dialog.keys_list.setCurrentRow(row)
            self.relay.stop()
            dialog.remove_button.click()
            self.assertIn('could not be reached', dialog.message.text())
            self.assertIn('is not free yet', dialog.message.text())
            self.assertTrue(dialog.waiting_label.isVisible())
            return dialog
        self._long_message_cases(scenario)

    def _refuse_writes(self):
        """os.replace refused for the licence file (held by another program for
        longer than the retries, a read-only folder, a full disk)."""
        path = str(licence.state_path())
        real_replace = os.replace

        def refuse(source, target):
            if str(target) == path:
                raise PermissionError(13, 'Access is denied', path)
            return real_replace(source, target)
        return patch.object(licence.os, 'replace', refuse)

    def test_37_a_key_active_again_that_cannot_be_saved_says_so(self):
        """#1: a key that ended here is entered again, the relay still holds its
        place, and the file cannot be written: a message, never a Python error."""
        first = licence.activate('GOOD-KEY')
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        stored['licences'][0].update(status='disabled', reason='Disabled by its issuer.')
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        before = licence.state_path().read_text(encoding='utf-8')
        self.assertTrue(registry.RAILWAY.locked)
        with self._refuse_writes():
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate('GOOD-KEY')
        self.assertEqual(caught.exception.code, 'not_saved')
        self.assertIn('could not be saved on this computer', str(caught.exception))
        self.assertIn(str(licence.state_path().parent), str(caught.exception))
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), before)
        # The place stays this computer's: entering the key again finds it.
        self.assertEqual(list(self.relay.keys['GOOD-KEY']['instances']), [first['instance_id']])
        self.assertEqual(self.posts('/v1/deactivate'), 0)
        again = licence.activate('GOOD-KEY')
        self.assertEqual(again['instance_id'], first['instance_id'])
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(self.posts('/v1/activate'), 1)
        # Through the window: said in the window.
        stored = json.loads(licence.state_path().read_text(encoding='utf-8'))
        stored['licences'][0].update(status='disabled', reason='Disabled by its issuer.')
        licence.state_path().write_text(json.dumps(stored), encoding='utf-8')
        dialog = module('dialogs.licence_dialog').LicenceDialog()
        try:
            dialog.key_edit.setText('GOOD-KEY')
            with self._refuse_writes():
                dialog.activate_button.click()
            self.assertIn('could not be saved on this computer', dialog.message.text())
            self.assertEqual(dialog.key_edit.text(), 'GOOD-KEY')
        finally:
            dialog.close()

    def test_37b_the_window_says_an_unexpected_file_error(self):
        """#1: any OSError left by a licence request becomes a message."""
        dialog = module('dialogs.licence_dialog').LicenceDialog()
        try:
            for button, name in ((dialog.activate_button, 'activate'),
                                 (dialog.check_button, 'refresh')):
                dialog.key_edit.setText('GOOD-KEY')
                refused = PermissionError(13, 'Access is denied')
                with patch.object(licence, name, side_effect=refused):
                    button.click()
                self.assertIn('could not be read or written', dialog.message.text())
                self.assertIn('Access is denied', dialog.message.text())
                self.assertIn(str(licence.state_path().parent), dialog.message.text())
        finally:
            dialog.close()

    def _requests_need_the_window(self):
        """A patched _post: from a thread other than the QGIS window's, a request
        waits until the window has handled an event first, as a request does
        behind a proxy that asks for a password or a certificate to accept
        (QgsNetworkAccessManager hands those to the main thread). Returns
        (in_request, timed_out, patch); a wait longer than 8 s is recorded in
        timed_out (the QGIS window did not answer: it would hang for good)."""
        from qgis.PyQt.QtCore import QObject, pyqtSignal, pyqtSlot

        class Window(QObject):
            asked = pyqtSignal()

            def __init__(self):
                super().__init__()
                self.answered = threading.Event()
                self.asked.connect(self.answer)

            @pyqtSlot()
            def answer(self):
                if threading.current_thread() is threading.main_thread():
                    self.answered.set()
        window = Window()
        self.addCleanup(window.deleteLater)
        in_request = threading.Event()
        timed_out = []
        real_post = licence._post

        def post(path, payload, timeout_ms=None):
            if threading.current_thread() is not threading.main_thread():
                window.answered.clear()
                in_request.set()
                window.asked.emit()
                if not window.answered.wait(8):
                    timed_out.append(path)
            return real_post(path, payload, timeout_ms)
        return in_request, timed_out, patch.object(licence, '_post', post)

    @staticmethod
    def _pump_until(condition, seconds=20.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not condition():
            app.processEvents()
            time.sleep(0.01)
        return condition()

    def test_38_the_qgis_window_never_waits_for_a_request_of_a_task(self):
        """#2: the start-up freeing (a task thread) does not hold the licence lock
        during its request, which may itself wait for the QGIS window; the
        window's own licence actions meanwhile go on at once."""
        licence.activate('GOOD-KEY')
        licence.activate('RAIL-ONLY')
        self.relay.stop()
        self.assertIs(licence.deactivate('GOOD-KEY'), False)
        self.assertEqual(licence.pending_removals(), 1)
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        in_request, timed_out, needs_window = self._requests_need_the_window()
        results = []
        with needs_window:
            worker = threading.Thread(
                target=lambda: results.append(licence.free_pending_removals_quietly()), daemon=True)
            worker.start()
            self.assertTrue(in_request.wait(10))
            # The QGIS window: a click on a members' classifier (the daily check),
            # then a key added in the licence window, while the request waits.
            start = time.monotonic()
            licence.refresh_quietly()
            licence.activate('POWER-ONLY')
            spent = time.monotonic() - start
            self.assertLess(spent, 3.0)
            # The same key cannot take back the place being freed (the request
            # under way would free it after the activation): said, nothing sent.
            activations = self.posts('/v1/activate')
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate('GOOD-KEY')
            self.assertEqual(caught.exception.code, 'busy')
            self.assertIn('Try again in a few seconds', str(caught.exception))
            self.assertEqual(self.posts('/v1/activate'), activations)
            self.assertTrue(self._pump_until(lambda: not worker.is_alive()))
        self.assertLess(spent, 3.0)
        self.assertEqual(timed_out, [])
        self.assertEqual(results, [True])
        self.assertEqual(licence.pending_removals(), 0)
        self.assertEqual(self.relay.keys['GOOD-KEY']['instances'], {})
        self.assertEqual(sorted(entry['key'] for entry in licence.licences()),
                         ['POWER-ONLY', 'RAIL-ONLY'])
        # Once freed, the key goes on here again, and keeps its place.
        entry = licence.activate('GOOD-KEY')
        licence.refresh(force=True)
        self.assertEqual(list(self.relay.keys['GOOD-KEY']['instances']), [entry['instance_id']])
        self.assertEqual({item['key']: item['status'] for item in licence.licences()},
                         {'GOOD-KEY': 'active', 'POWER-ONLY': 'active', 'RAIL-ONLY': 'active'})

    def test_38b_a_check_from_processing_never_holds_the_window(self):
        """#2: the quiet check run by Processing (a task thread) does not hold the
        licence lock during its requests either; a key removed meanwhile in the
        window stays removed, and the answers about the others are kept."""
        licence.activate('RAIL-ONLY')
        licence.activate('TWO-SEATS')
        self.age_state(31)
        in_request, timed_out, needs_window = self._requests_need_the_window()
        with needs_window:
            worker = threading.Thread(target=licence.refresh_quietly, daemon=True)
            worker.start()
            self.assertTrue(in_request.wait(10))
            start = time.monotonic()
            self.assertIs(licence.deactivate('TWO-SEATS'), True)
            # A second quiet check meanwhile asks nothing already being asked.
            asked = self.posts('/v1/validate')
            licence.refresh()
            self.assertEqual(self.posts('/v1/validate'), asked)
            spent = time.monotonic() - start
            self.assertTrue(self._pump_until(lambda: not worker.is_alive()))
        self.assertLess(spent, 3.0)
        self.assertEqual(timed_out, [])
        self.assertEqual(self.relay.keys['TWO-SEATS']['instances'], {})
        entries = licence.licences()
        self.assertEqual([entry['key'] for entry in entries], ['RAIL-ONLY'])
        self.assertGreater(entries[0]['validated_at'], time.time() - 60)
        self.assertFalse(registry.RAILWAY.locked)

    def test_39_a_reload_keeps_one_licence_lock_and_one_record_of_requests(self):
        """#3 / #13: after a reload as QGIS makes it (the plugin's modules removed
        from sys.modules and imported again), the new utils.licence uses the
        lock and the record of places being freed of the old one, which a task
        started before the reload still runs."""
        from plugin_reload import Reload
        licence.activate('GOOD-KEY')
        self.relay.stop()
        self.assertIs(licence.deactivate('GOOD-KEY'), False)
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        in_request, timed_out, needs_window = self._requests_need_the_window()
        reload = Reload(base.ROOT.name)
        results = []
        try:
            with needs_window:
                # The start-up freeing of the plugin before the reload.
                worker = threading.Thread(
                    target=lambda: results.append(licence.free_pending_removals_quietly()),
                    daemon=True)
                worker.start()
                self.assertTrue(in_request.wait(10))
                reload.unload_modules()
                new = reload.module('utils.licence')
                self.assertIsNot(new, licence)
                self.assertIs(new._LOCK, licence._LOCK)
                self.assertIs(new._LAST_READ, licence._LAST_READ)
                self.assertIs(new._FREEING, licence._FREEING)
                # The licence window of the reloaded plugin.
                with self.assertRaises(new.LicenceError) as caught:
                    new.activate('GOOD-KEY')
                self.assertEqual(caught.exception.code, 'busy')
                self.assertIs(new.free_pending_removals_quietly(), False)    # not a second request
                self.assertTrue(self._pump_until(lambda: not worker.is_alive()))
                held = threading.Event()
                release = threading.Event()

                def hold():
                    with licence._LOCK:
                        held.set()
                        release.wait(10)
                holder = threading.Thread(target=hold, daemon=True)
                holder.start()
                self.assertTrue(held.wait(5))
                self.assertFalse(new._LOCK.acquire(blocking=False))
                release.set()
                holder.join(5)
            self.assertEqual(results, [True])
            self.assertEqual(timed_out, [])
            self.assertEqual(self.posts('/v1/deactivate'), 1)
            self.assertEqual(new.pending_removals(), 0)
            new.activate('GOOD-KEY')
            self.assertEqual(len(self.relay.keys['GOOD-KEY']['instances']), 1)
        finally:
            reload.restore()

    def test_40_the_days_of_grace_are_named_after_the_end_date(self):
        """#19: during the days of grace the window never says 'valid until' a
        date already passed; it says the end date has passed and until when
        the key stays usable."""
        now = time.time()
        end = now - 5 * DAY
        entry = {'key': 'GOOD-KEY', 'instance_id': 'i-1', 'status': 'active', 'expires_at': end,
                 'entitlements': ['railway'], 'holder': 'Test Holder', 'validated_at': now - DAY,
                 'activated_at': now - 360 * DAY, 'asked_at': now - DAY}
        grace = licence_config.RENEWAL_GRACE_S
        self.assertEqual(grace, 14 * DAY)
        until = time.strftime('%d %B %Y', time.localtime(end + grace))
        ended = time.strftime('%d %B %Y', time.localtime(end))
        kind, sentence = licence.describe_entry(entry, now)
        self.assertEqual(kind, 'active')
        self.assertNotIn(f'Valid until {ended}', sentence)
        self.assertEqual(licence.grace_days(), 14)
        self.assertIn(f'Its end date, {ended}, has passed', sentence)
        self.assertIn(f'usable until {until} (14 days of grace)', sentence)
        self.assertIn('Holder: Test Holder.', sentence)
        self.assertNotIn('Valid until', sentence)
        self.assertNotIn('—', sentence)
        self.assertTrue(licence.in_grace(entry, now))
        # Before the end date: as before.
        kind, sentence = licence.describe_entry(dict(entry, expires_at=now + 5 * DAY), now)
        self.assertIn('Valid until', sentence)
        self.assertNotIn('grace', sentence)
        # After the days of grace: ended.
        self.assertEqual(licence.describe_entry(entry, end + grace + 1)[0], 'ended')
        self.assertFalse(licence.in_grace(entry, end + grace + 1))
        # The window: the row of the key and the state line.
        licence.state_path().write_text(json.dumps({'version': 2, 'instance_name': 'QGIS t0000001',
                                                    'licences': [entry]}), encoding='utf-8')
        self.assertFalse(registry.RAILWAY.locked)
        dialog = module('dialogs.licence_dialog').LicenceDialog()
        try:
            row = dialog.keys_list.item(0).text()
            self.assertIn(f'end date {ended} passed, usable until {until} (14 days of grace)', row)
            self.assertNotIn('valid until', row)
            self.assertIn('has passed', dialog.state_label.text())
        finally:
            dialog.close()

    # ------------------------------------------------------------------
    # A damaged licence file, a removal that cannot be written, requests
    # away from the QGIS window, the days of grace at the licence service.
    # (Two processes on one licence file: qgis_licence_process_checks.py.)
    # ------------------------------------------------------------------
    @staticmethod
    def _dialog_class():
        return module('dialogs.licence_dialog').LicenceDialog

    def _unwaited(self):
        """The licence window as the user has it: a click returns at once and the
        request goes on in a task (setUp makes the other checks wait for it)."""
        if self._start is not None:
            self._start.stop()
            self._start = None

    @staticmethod
    def _busy(dialog):
        return bool(getattr(dialog, 'is_busy', lambda: False)())

    def _heartbeat(self, action, done, limit=60.0):
        """Run ``action`` (a click), then let Qt work until ``done()``. Returns
        (seconds before ``action`` returned, seconds in all, the times a 50 ms
        timer of the QGIS window fired meanwhile, its longest silence)."""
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
        silence = max(later - earlier for earlier, later in zip(moments, moments[1:]))
        return returned, end - start, ticks, silence

    def _lock_wait_during_request(self):
        """A thread that waits for the next request to reach the relay, then
        takes the licence lock, as a second request would: returns the list its
        wait (seconds) is put in, and the thread."""
        waits = []
        seen = len(self.relay.requests)

        def contend():
            end = time.monotonic() + 30
            while len(self.relay.requests) == seen and time.monotonic() < end:
                time.sleep(0.01)
            start = time.monotonic()
            with licence._LOCK:
                waits.append(time.monotonic() - start)
        thread = threading.Thread(target=contend, daemon=True)
        thread.start()
        return waits, thread

    def test_43_a_damaged_licence_file_is_never_taken_for_no_licence(self):
        """CL-07: a licence file cut short, or with a number where a list is
        expected, is neither "no licence" nor a Python error. It is left as it
        is, every change is refused, and the window says how to recover; the
        user can put it aside (it is kept) and start again."""
        licence.activate('RAIL-ONLY')
        good = licence.state_path().read_text(encoding='utf-8')
        seats = dict(self.relay.keys['RAIL-ONLY']['instances'])
        damaged = {
            'cut short': good[:len(good) // 2],
            'a number for the keys': '{"version": 2, "instance_name": "QGIS a", "licences": 3}',
            'a number for the removed keys': '{"licences": [], "leaving": 3}',
            'a number for a key': '{"licences": [7]}',
            'a list for a place': '{"licences": [{"key": "K", "instance_id": []}]}',
            'empty': '',
            'not a record': '[]',
        }
        for name, text in damaged.items():
            with self.subTest(damage=name):
                licence.state_path().write_text(text, encoding='utf-8')
                # A QGIS that read the file before the damage goes on with what it read.
                self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
                self.assertFalse(registry.RAILWAY.locked)
                self.assertIn('stay in use until QGIS is closed', licence.storage_problem()['text'])
                # A QGIS started after the damage knows no key, and does not say "no licence".
                licence._LAST_READ.clear()
                self.assertEqual(licence.licences(), [])
                self.assertEqual(licence.pending_removals(), 0)
                kind, sentence = licence.describe()
                self.assertEqual(kind, 'damaged')
                self.assertNotIn('No licence', sentence)
                problem = licence.storage_problem()
                self.assertEqual(problem['kind'], 'damaged')
                self.assertIn(str(licence.state_path()), problem['text'])
                self.assertIn('backup', problem['text'])
                self.assertIn("'Start again with an empty licence file'", problem['text'])
                self.assertNotIn('—', problem['text'])
                # Nothing is asked and nothing is written, whatever is tried.
                before = len(self.relay.requests)
                for call in (lambda: licence.activate('POWER-ONLY'), lambda: licence.deactivate('RAIL-ONLY'),
                             licence.deactivate, lambda: licence.free_places('RAIL-ONLY'),
                             lambda: licence.refresh(force=True)):
                    with self.assertRaises(licence.LicenceError) as caught:
                        call()
                    self.assertEqual(caught.exception.code, 'damaged')
                    self.assertIn('damaged', str(caught.exception))
                licence.refresh()
                licence.refresh_quietly()
                self.assertIs(licence.free_pending_removals_quietly(), False)
                self.assertFalse(licence.check_due())
                self.assertEqual(len(self.relay.requests), before)
                self.assertEqual(licence.state_path().read_text(encoding='utf-8'), text)
                self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], seats)
                licence.state_path().write_text(good, encoding='utf-8')
                self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
                self.assertIsNone(licence.storage_problem())
        # A file that is fine is never put aside.
        with self.assertRaises(licence.LicenceError) as caught:
            licence.start_fresh()
        self.assertEqual(caught.exception.code, 'not_damaged')
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), good)
        # The window: the damage, the ways to recover, and a button that asks first.
        text = damaged['cut short']
        licence.state_path().write_text(text, encoding='utf-8')
        licence._LAST_READ.clear()
        dialog = self._dialog_class()()
        answers = [False, True]
        asked = []
        try:
            with patch.object(self._dialog_class(), '_confirm_fresh',
                              lambda window, path: asked.append(path) or answers.pop(0)):
                self.assertFalse(dialog.problem_label.isHidden())
                self.assertIn('damaged', dialog.problem_label.text())
                self.assertIn('damaged', dialog.state_label.text())
                self.assertNotIn('No licence', dialog.state_label.text())
                self.assertFalse(dialog.fresh_button.isHidden())
                self.assertTrue(dialog.fresh_button.isEnabled())
                for control in (dialog.key_edit, dialog.activate_button, dialog.check_button,
                                dialog.remove_button):
                    self.assertFalse(control.isEnabled())
                # "Cancel" in the confirmation: nothing moves.
                dialog.fresh_button.click()
                self.assertEqual(asked, [str(licence.state_path())])
                self.assertIn('Nothing was changed', dialog.message.text())
                self.assertEqual(licence.state_path().read_text(encoding='utf-8'), text)
                # "Start again": the damaged file is kept under another name.
                changes = []
                dialog.changed.connect(lambda: changes.append(1))
                dialog.fresh_button.click()
                self.assertFalse(licence.state_path().exists())
                kept = list(self.folder.glob('licence.damaged-*.json'))
                self.assertEqual(len(kept), 1)
                self.assertEqual(kept[0].read_text(encoding='utf-8'), text)
                self.assertIn(str(kept[0]), dialog.message.text())
                self.assertIn('enter each key again', dialog.message.text())
                self.assertEqual(changes, [1])
                self.assertTrue(dialog.problem_label.isHidden())
                self.assertTrue(dialog.fresh_button.isHidden())
                self.assertIn('No licence', dialog.state_label.text())
                self.assertTrue(dialog.activate_button.isEnabled())
                # The key is entered again: a new place (the label went with the file).
                dialog.key_edit.setText('RAIL-ONLY')
                dialog.activate_button.click()
                self.assertIn('activated', dialog.message.text())
                self.assertFalse(registry.RAILWAY.locked)
                self.assertEqual(kept[0].read_text(encoding='utf-8'), text)
        finally:
            dialog.close()
        # The confirmation itself: what is kept, what must be done again.
        licence.state_path().write_text('{"licences": 3}', encoding='utf-8')
        boxes = []

        def answer(box):
            boxes.append((box.text(), box.informativeText(), [b.text() for b in box.buttons()],
                          box.escapeButton().text(), box.defaultButton().text()))
            return 0                              # closed without a choice: the default
        dialog = self._dialog_class()()
        try:
            with patch.object(module('dialogs.licence_dialog').QMessageBox, 'exec', answer):
                dialog.fresh_button.click()
        finally:
            dialog.close()
        self.assertEqual(len(boxes), 1)
        question, details, buttons, escape, default = boxes[0]
        self.assertIn('damaged licence file', question)
        self.assertIn('nothing is deleted', details)
        self.assertIn('entered again', details)
        self.assertEqual(sorted(buttons), ['Cancel', 'Start again'])
        self.assertEqual((escape, default), ('Cancel', 'Cancel'))
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), '{"licences": 3}')

    def test_44_a_key_that_cannot_be_removed_is_never_said_removed(self):
        """CL-02: with a licence file that cannot be written (read-only), the
        removal of a key, the last one included, fails and says so. The key
        stays on this computer with its place: the relay is not asked, so a
        key is never usable here while its place is free."""
        import stat
        for keys in (['RAIL-ONLY'], ['RAIL-ONLY', 'POWER-ONLY']):
            with self.subTest(keys=keys):
                for key in keys:
                    licence.activate(key)
                path = licence.state_path()
                text = path.read_text(encoding='utf-8')
                seats = dict(self.relay.keys['RAIL-ONLY']['instances'])
                self.assertEqual(len(seats), 1)
                path.chmod(stat.S_IREAD)
                try:
                    before = self.posts('/v1/deactivate')
                    with self.assertRaises(licence.LicenceError) as caught:
                        licence.deactivate('RAIL-ONLY')
                    self.assertEqual(caught.exception.code, 'not_saved')
                    self.assertIn('could not be removed', str(caught.exception))
                    self.assertIn('Nothing was removed', str(caught.exception))
                    self.assertIn('was not freed', str(caught.exception))
                    self.assertIn(str(path), str(caught.exception))
                    # Nothing changed anywhere: here, and at the relay.
                    self.assertEqual(self.posts('/v1/deactivate'), before)
                    self.assertEqual(path.read_text(encoding='utf-8'), text)
                    self.assertEqual([entry['key'] for entry in licence.licences()], keys)
                    self.assertTrue(licence.entitled('railway'))
                    self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], seats)
                    self.assertEqual(licence.pending_removals(), 0)
                    # The window says the same, and reports nothing as removed or freed.
                    dialog = self._dialog_class()()
                    try:
                        dialog.keys_list.setCurrentRow(0)
                        self.assertEqual(dialog.selected_key(), 'RAIL-ONLY')
                        dialog.remove_button.click()
                        said = dialog.message.text()
                        self.assertIn('could not be removed', said)
                        self.assertIn('Nothing was removed', said)
                        self.assertNotIn('was removed from this computer', said)
                        self.assertNotIn('activated again', said)
                        self.assertEqual(dialog.keys_list.count(), len(keys))
                        self.assertTrue(dialog.waiting_label.isHidden())
                    finally:
                        dialog.close()
                    self.assertEqual(self.posts('/v1/deactivate'), before)
                    self.assertTrue(licence.entitled('railway'))
                    self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], seats)
                finally:
                    path.chmod(stat.S_IWRITE | stat.S_IREAD)
                # Writable again: the key leaves and its place is freed.
                self.assertIs(licence.deactivate(), True)
                self.assertEqual(licence.licences(), [])
                self.assertFalse(path.exists())
                for key in keys:
                    self.assertEqual(self.relay.keys[key]['instances'], {})
        # A licence file that cannot be removed for another reason than "not
        # there": the last key still leaves it (an empty record is written),
        # and a failure of both is an error, never a silent success.
        licence.activate('RAIL-ONLY')
        path = licence.state_path()
        real_unlink = Path.unlink

        def held(target, *args, **kwargs):
            if str(target) == str(path):
                raise PermissionError(13, 'held by another program')
            return real_unlink(target, *args, **kwargs)
        with patch.object(Path, 'unlink', held):
            self.assertIs(licence.deactivate('RAIL-ONLY'), True)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['licences'], [])
        self.assertEqual(licence.licences(), [])
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], {})

    def test_45_check_now_never_says_checked_for_a_removal_that_did_not_reach_the_service(self):
        """CL-06: the only thing to do is the freeing of a removed key's place,
        and the licence service cannot be reached: 'Check now' says so and the
        removal stays queued."""
        licence.activate('GOOD-KEY')
        self.relay.stop()
        self.assertIs(licence.deactivate('GOOD-KEY'), False)
        self.assertEqual(licence.pending_removals(), 1)
        self.assertEqual(licence.licences(), [])
        with self.assertRaises(licence.LicenceError) as caught:
            licence.refresh(force=True)
        self.assertEqual(caught.exception.code, 'removal_pending')
        self.assertIn('still holds its place', str(caught.exception))
        self.assertIn('could not be reached', str(caught.exception))
        self.assertIn('stays queued', str(caught.exception))
        self.assertEqual(licence.pending_removals(), 1)
        licence.refresh()                                   # the quiet check says nothing
        dialog = self._dialog_class()()
        try:
            self.assertFalse(dialog.check_button.isHidden())
            dialog.check_button.click()
            said = dialog.message.text()
            self.assertNotIn('Checked just now', said)
            self.assertIn('still holds its place', said)
            self.assertIn('could not be reached', said)
            self.assertFalse(dialog.waiting_label.isHidden())
            self.assertEqual(licence.pending_removals(), 1)
            self.assertEqual(len(self.relay.keys['GOOD-KEY']['instances']), 1)
            # The service answers, but not for this ("not just now"): the same.
            os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
            self.relay.busy = 1
            dialog.check_button.click()
            self.assertNotIn('Checked just now', dialog.message.text())
            self.assertIn('did not free it', dialog.message.text())
            self.assertEqual(licence.pending_removals(), 1)
            # Reached at last: freed, and only now "Checked just now".
            dialog.check_button.click()
            self.assertEqual(dialog.message.text(), 'Checked just now.')
            self.assertTrue(dialog.waiting_label.isHidden())
            self.assertEqual(licence.pending_removals(), 0)
            self.assertEqual(self.relay.keys['GOOD-KEY']['instances'], {})
        finally:
            dialog.close()
        # A key to check and a removal to free, service out of reach: one
        # message says both, and the key keeps its state.
        licence.activate('RAIL-ONLY')
        licence.activate('POWER-ONLY')
        self.relay.stop()
        self.assertIs(licence.deactivate('POWER-ONLY'), False)
        with self.assertRaises(licence.LicenceUnreachable) as caught:
            licence.refresh(force=True)
        self.assertEqual(caught.exception.code, 'unreachable')
        self.assertIn('still holds its place', str(caught.exception))
        self.assertEqual(licence.pending_removals(), 1)
        self.assertFalse(registry.RAILWAY.locked)

    def test_46_the_window_stays_alive_during_a_slow_answer(self):
        """RLY-03 / CL-04: a click in the licence window returns at once; the
        request runs in a task, the timers of the QGIS window keep firing
        during a reply that takes two seconds, and a second request does not
        wait for the licence lock meanwhile."""
        self._unwaited()
        licence.activate('GOOD-KEY')
        licence.activate('TWO-SEATS')
        self.relay.add_key('FULL', limit=1)
        self.relay.keys['FULL']['instances']['elsewhere'] = 'QGIS other001'
        dialog_class = self._dialog_class()
        dialog = dialog_class()
        confirm_free = patch.object(dialog_class, '_confirm_free', lambda window, key: True)
        confirm_free.start()
        self.addCleanup(confirm_free.stop)
        try:
            dialog.key_edit.setText('FULL')
            dialog.activate_button.click()
            self.assertTrue(self._pump_until(lambda: not self._busy(dialog)))
            self.assertFalse(dialog.free_button.isHidden())
            self.relay.delay_s = 2.0
            done = lambda: not self._busy(dialog)                   # noqa: E731
            clicks = {
                'free places': (dialog.free_button.click, 3.9),     # freed, then activated
                'check now': (dialog.check_button.click, 5.9),      # three keys, 2 s each
                'activate': (lambda: (dialog.key_edit.setText('POWER-ONLY'),
                                      dialog.activate_button.click()), 1.9),
                'remove': (lambda: (dialog.keys_list.setCurrentRow(0),
                                    dialog.remove_button.click()), 1.9),
            }
            for name, (click, least) in clicks.items():
                with self.subTest(action=name):
                    waits, contender = self._lock_wait_during_request()
                    states = []
                    record = states.append
                    if hasattr(dialog, 'busy_changed'):
                        dialog.busy_changed.connect(record)
                    returned, spent, ticks, silence = self._heartbeat(click, done)
                    if hasattr(dialog, 'busy_changed'):
                        dialog.busy_changed.disconnect(record)
                    contender.join(10)
                    print(f'RESULT heartbeat {name}: returned after {returned:.3f} s, answer after '
                          f'{spent:.3f} s, {len(ticks)} ticks of 50 ms, longest silence '
                          f'{silence:.3f} s, lock wait of a second thread {waits}')
                    # Without a task the click returns after the answer (2 s or
                    # more), no timer fires and the lock is held as long: the
                    # limits leave room for a busy computer.
                    self.assertLess(returned, 1.0)
                    self.assertGreaterEqual(spent, least)
                    self.assertGreaterEqual(len(ticks), int(spent / 0.05 * 0.3))
                    self.assertLess(silence, 1.0)
                    self.assertEqual(len(waits), 1)
                    self.assertLess(waits[0], 1.0)
                    self.assertEqual((states[:1], states[-1:]), ([True], [False]))
        finally:
            self.relay.delay_s = 0.0
            dialog.close()
        self.assertEqual(sorted(entry['key'] for entry in licence.licences()),
                         ['FULL', 'POWER-ONLY', 'TWO-SEATS'])
        self.assertEqual(self.relay.keys['GOOD-KEY']['instances'], {})

    def test_47_the_window_shows_the_request_under_way_and_can_be_closed(self):
        """RLY-03 / CL-04: while a request is under way the window says what is
        asked, only the controls that would start another request are greyed
        out, and the window can be closed: the request ends by itself, the
        licence file gets its answer and the answer is handed on."""
        self._unwaited()
        self.relay.delay_s = 1.0
        dialog = self._dialog_class()()
        reported = []
        changes = []
        dialog.reported.connect(lambda text, error: reported.append((text, error)))
        dialog.changed.connect(lambda: changes.append(1))
        try:
            dialog.show()
            dialog.key_edit.setText('RAIL-ONLY')
            dialog.activate_button.click()
            self.assertTrue(dialog.is_busy())
            self.assertFalse(dialog.busy_label.isHidden())
            self.assertIn('activate', dialog.busy_label.text())
            self.assertFalse(dialog.busy_bar.isHidden())
            for control in (dialog.key_edit, dialog.activate_button, dialog.check_button,
                            dialog.remove_button, dialog.free_button):
                self.assertFalse(control.isEnabled())
            # A second click starts nothing.
            dialog._activate()
            dialog._check()
            self.assertTrue(self._pump_until(lambda: not dialog.is_busy()))
            self.assertEqual(self.posts('/v1/activate'), 1)
            self.assertEqual(self.posts('/v1/validate'), 0)
            self.assertTrue(dialog.busy_label.isHidden())
            self.assertTrue(dialog.busy_bar.isHidden())
            self.assertTrue(dialog.activate_button.isEnabled())
            self.assertTrue(dialog.check_button.isEnabled())
            self.assertIn('activated', dialog.message.text())
            self.assertEqual(reported, [])                         # shown in the window itself
            self.assertEqual(changes, [1])
            # Closed during a request: the key still leaves, and the answer is handed on.
            dialog.keys_list.setCurrentRow(0)
            dialog.remove_button.click()
            self.assertTrue(dialog.is_busy())
            dialog.close()
            self.assertFalse(dialog.isVisible())
            self.assertTrue(self._pump_until(lambda: not dialog.is_busy()))
            self.assertEqual(licence.licences(), [])
            self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], {})
            self.assertEqual(len(reported), 1)
            self.assertIn('was removed from this computer', reported[0][0])
            self.assertIs(reported[0][1], False)
            self.assertEqual(changes, [1, 1])
            # The plugin shows it in the message bar and keeps the panels in step.
            plugin_module = module('plugin')
            pushed = []

            class Bar:
                def pushMessage(self, *args, **kwargs):
                    pushed.append((args, kwargs))

            class Iface:
                def messageBar(self):
                    return Bar()
            plugin = plugin_module.AerialLidarClassifierPlugin(Iface())
            refreshed = []
            plugin.refresh_locks = lambda: refreshed.append(1)
            plugin._on_licence_reported('The key was removed.', False)
            plugin._on_licence_reported('The key could not be removed.', True)
            self.assertEqual(refreshed, [1, 1])
            self.assertEqual([args[1] for args, _kwargs in pushed],
                             ['The key was removed.', 'The key could not be removed.'])
            self.assertEqual(pushed[1][1]['duration'], 0)          # an error stays until closed
            # The plugin unloaded during a request: the request ends, nothing is called back.
            dialog.key_edit.setText('POWER-ONLY')
            dialog._activate()
            self.assertTrue(dialog.is_busy())
            dialog.detach()
            self.assertFalse(dialog.is_busy())
            self.assertTrue(self._pump_until(lambda: len(licence.licences()) == 1))
            self.assertTrue(self._pump_until(
                lambda: not module('dialogs.licence_dialog')._TASKS))
            self.assertEqual(len(reported), 1)
            self.assertFalse(registry.POWER_LINES.locked)
        finally:
            self.relay.delay_s = 0.0
            dialog.close()

    def test_48_a_silent_licence_service_never_stops_the_window(self):
        """CL-04: a licence service that takes the connection and never answers.
        'Check now' ends with the time-out of a request, and meanwhile the
        timers of the QGIS window keep firing."""
        import socket
        self._unwaited()
        licence.activate('GOOD-KEY')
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
        dialog = self._dialog_class()()
        try:
            with patch.object(licence_config, 'REQUEST_TIMEOUT_MS', 4000):
                returned, spent, ticks, silence = self._heartbeat(
                    dialog.check_button.click, lambda: not self._busy(dialog))
            print(f'RESULT heartbeat silent service, check now: returned after {returned:.3f} s, '
                  f'answer after {spent:.3f} s, {len(ticks)} ticks of 50 ms, longest silence '
                  f'{silence:.3f} s')
            self.assertLess(returned, 1.0)
            self.assertGreaterEqual(spent, 3.5)
            self.assertGreaterEqual(len(ticks), int(spent / 0.05 * 0.3))
            self.assertLess(silence, 1.0)
            self.assertIn('could not be reached', dialog.message.text())
            self.assertNotIn('Checked just now', dialog.message.text())
            self.assertFalse(registry.RAILWAY.locked)          # no answer changes nothing
        finally:
            dialog.close()
            listener.close()
            for connection in held:
                connection.close()

    def test_49_in_its_days_of_grace_a_key_serves_the_installations_it_has(self):
        """During the 14 days after the end date the licence service goes on
        answering the installations activated before (checks and downloads);
        a new installation is refused, and told that the key ended and until
        when the installations already activated keep working."""
        content = b'railway weights for the days of grace ' * 512
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        sha = hashlib.sha256(content).hexdigest()
        self.relay.add_key('ENDING', limit=2, entitlements=['railway'], expires_at=time.time() + 300 * DAY)
        licence.activate('ENDING')
        end = time.time() - 3 * DAY

        def end_was(moment):
            self.relay.keys['ENDING']['expires_at'] = moment
        end_was(end)
        ended = time.strftime('%d %B %Y', time.localtime(end))
        until = time.strftime('%d %B %Y', time.localtime(end + 14 * DAY))
        # This installation, activated before: checked and served as before.
        licence.refresh(force=True)
        entry = licence.licences()[0]
        self.assertEqual(entry['status'], 'active')
        self.assertAlmostEqual(entry['expires_at'], end, delta=1)
        self.assertFalse(registry.RAILWAY.locked)
        self.assertTrue(licence.in_grace(entry))
        self.assertIn(f'usable until {until} (14 days of grace)', licence.describe()[1])
        self.assertEqual(licence.model_download(RAIL.id, sha)['sha256'], sha)
        # A new installation (another licence file): refused, with the dates.
        self.use_state('second-computer.json')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('ENDING')
        self.assertEqual(caught.exception.code, 'expired')
        said = str(caught.exception)
        self.assertIn(f'reached its end date on {ended}', said)
        self.assertIn('can no longer be activated on a new installation', said)
        self.assertIn(f'Installations activated before that date keep working until {until}', said)
        self.assertIn('(14 days of grace)', said)
        self.assertNotIn('—', said)
        self.assertFalse(licence.state_path().exists())
        self.assertEqual(len(self.relay.keys['ENDING']['instances']), 1)
        with self.assertRaises(licence.LicenceError) as caught:
            licence.free_places('ENDING')
        self.assertEqual(caught.exception.code, 'expired')
        self.assertIn('its places can no longer be freed', str(caught.exception))
        self.assertEqual(len(self.relay.keys['ENDING']['instances']), 1)
        # The window says the same.
        dialog = self._dialog_class()()
        try:
            dialog.key_edit.setText('ENDING')
            dialog.activate_button.click()
            self.assertIn(f'keep working until {until}', dialog.message.text())
            self.assertIn('No licence', dialog.state_label.text())
        finally:
            dialog.close()
        # A relay that gives no end date with its refusal: said without dates.
        real_post = licence._post

        def no_date(path, payload, timeout_ms=None):
            answer = real_post(path, payload, timeout_ms)
            answer.pop('expires_at', None) if not answer.get('ok') else None
            return answer
        with patch.object(licence, '_post', no_date):
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate('ENDING')
        self.assertIn('keep working for 14 days after it', str(caught.exception))
        # After the days of grace: nothing is served, here as elsewhere.
        self.use_state('licence.json')
        end_was(time.time() - 15 * DAY)
        with self.assertRaises(licence.LicenceError) as caught:
            licence.model_download(RAIL.id, sha)
        self.assertEqual(caught.exception.code, 'expired')
        licence.refresh(force=True)
        self.assertEqual(licence.licences()[0]['status'], 'expired')
        self.assertTrue(registry.RAILWAY.locked)
        self.use_state('second-computer.json')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('ENDING')
        self.assertIn('days of grace are over', str(caught.exception))

    def test_50_the_about_window_shows_the_terms_of_this_version(self):
        """RLY-13: the link to the licence of the members' models names the
        release tag of this version, and a button shows the copy shipped with
        the plugin, without internet."""
        about = module('dialogs.about_dialog')
        version = config.PLUGIN_VERSION
        self.assertEqual(
            about.MEMBERS_LICENCE_URL,
            f'https://github.com/akharroubi/AerialLidarClassifier/blob/v{version}/MEMBERS_MODELS_LICENCE.md')
        self.assertNotIn('/main/', about.MEMBERS_LICENCE_URL)
        shipped = about.members_licence_path()
        self.assertEqual(shipped, base.ROOT / 'MEMBERS_MODELS_LICENCE.md')
        self.assertTrue(shipped.is_file())
        self.assertTrue((shipped.parent / 'metadata.txt').is_file())
        from qgis.PyQt.QtWidgets import QLabel
        dialog = about.AboutDialog()
        try:
            texts = ' '.join(label.text() for label in dialog.findChildren(QLabel))
            self.assertIn(about.MEMBERS_LICENCE_URL, texts)
            self.assertNotIn('blob/main/MEMBERS_MODELS_LICENCE.md', texts)
            self.assertIn(f'of version {version}', texts)
            self.assertIn('members', dialog.terms_button.text())
            shown = []
            with patch.object(about.MembersLicenceDialog, 'exec', lambda window: shown.append(window)):
                dialog.terms_button.click()
            self.assertEqual(len(shown), 1)
            window = shown[0]
            self.assertTrue(window.found)
            self.assertIn(version, window.windowTitle())
            words = shipped.read_text(encoding='utf-8')
            first = next(line.lstrip('# ').strip() for line in words.splitlines() if line.strip())
            self.assertIn(first, window.view.toPlainText())
            self.assertGreater(len(window.view.toPlainText()), len(words) // 2)
        finally:
            dialog.close()
        # The shipped file missing (a damaged installation): said, with the address.
        with patch.object(about, 'members_licence_path', return_value=self.folder / 'missing.md'):
            window = about.MembersLicenceDialog()
            self.assertFalse(window.found)
            self.assertIn(about.MEMBERS_LICENCE_URL, window.note.text())
            window.close()

    def test_51_the_requests_and_answers_of_the_licence_service_field_by_field(self):
        """What the plugin sends and what the licence service answers, as its
        contract lists them: the names of the fields, the codes, the times in
        seconds. The stand-in answers like the service; the plugin reads the
        end of the days of grace the service states."""
        import re
        uuid_shape = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
        content = b'railway weights, contract ' * 256
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        sha = hashlib.sha256(content).hexdigest()
        self.relay.add_key('CONTRACT', limit=1, entitlements=['railway'],
                           expires_at=time.time() + 100 * DAY)
        exchanged = []
        handle = self.relay.handle

        def recorded(path, body):
            answer = handle(path, body)
            exchanged.append((path, dict(body), dict(answer)))
            return answer
        self.relay.handle = recorded

        def last(path):
            return next(item for item in reversed(exchanged) if item[0] == path)
        granted = {'ok', 'expires_at', 'in_grace', 'grace_until', 'entitlements', 'holder',
                   'models', 'proof'}
        # Activation.
        entry = licence.activate('CONTRACT')
        _path, sent, answer = last('/v1/activate')
        self.assertEqual(set(sent), {'key', 'instance_name'})
        self.assertEqual(set(answer), granted | {'instance_id'})
        self.assertRegex(answer['instance_id'], uuid_shape)
        self.assertIs(answer['in_grace'], False)
        self.assertAlmostEqual(answer['grace_until'] - answer['expires_at'], 14 * DAY, delta=1)
        self.assertEqual(answer['models'][RAIL.id], {'sha256': sha, 'plugin': None})
        self.assertEqual(entry['instance_id'], answer['instance_id'])
        # Check: the proof of the activation goes with it; no holder comes back.
        licence.refresh(force=True)
        _path, sent, answer = last('/v1/validate')
        self.assertEqual(set(sent), {'key', 'instance_id', 'proof'})
        self.assertEqual(set(answer), granted)
        self.assertEqual(answer['holder'], '')
        self.assertEqual(licence.licences()[0]['holder'], 'Test Holder')
        # Download: the model and the version this plugin carries.
        address = licence.model_download(RAIL.id, sha)
        _path, sent, answer = last('/v1/download')
        self.assertEqual(set(sent), {'key', 'instance_id', 'proof', 'model', 'sha256'})
        self.assertEqual(set(answer), {'ok', 'url', 'sha256', 'size', 'newest',
                                       'in_grace', 'grace_until'})
        self.assertIs(answer['in_grace'], False)
        self.assertEqual((address['sha256'], address['size'], address['newest']), (sha, len(content), True))
        # A key without end date: no dates.
        self.relay.add_key('FOR-EVER', limit=1)
        self.use_state('for-ever.json')
        licence.activate('FOR-EVER')
        answer = last('/v1/activate')[2]
        self.assertEqual((answer['expires_at'], answer['in_grace'], answer['grace_until']),
                         (None, False, None))
        self.assertNotIn('grace_s', licence.licences()[0])
        # Freeing the places, and its limit.
        self.use_state('licence.json')
        self.assertEqual(licence.free_places('CONTRACT'), {'freed': 1, 'frees_left': 1})
        _path, sent, answer = last('/v1/free-places')
        self.assertEqual(set(sent), {'key', 'instance_name'})
        self.assertEqual(set(answer), {'ok', 'freed', 'frees_left'})
        licence.activate('CONTRACT')
        licence.free_places('CONTRACT')
        licence.activate('CONTRACT')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.free_places('CONTRACT')
        self.assertEqual(caught.exception.code, 'free_limit')
        answer = last('/v1/free-places')[2]
        self.assertEqual(set(answer), {'ok', 'code', 'message', 'next_at'})
        self.assertAlmostEqual(caught.exception.next_at, answer['next_at'])
        self.assertGreater(answer['next_at'], time.time() + 364 * DAY)
        # Removal.
        seat = licence.licences()[0]['instance_id']
        self.assertRegex(seat, uuid_shape)
        # Past the end date, in the days of grace the service states (20 here,
        # not the 14 the plugin assumes without an answer).
        self.relay.GRACE_S = 20 * DAY
        end = time.time() - 16 * DAY
        self.relay.keys['CONTRACT']['expires_at'] = end
        licence.refresh(force=True)
        answer = last('/v1/validate')[2]
        self.assertEqual(set(answer), granted)
        self.assertIs(answer['in_grace'], True)
        self.assertAlmostEqual(answer['grace_until'], end + 20 * DAY, delta=1)
        stored = licence.licences()[0]
        self.assertAlmostEqual(stored['grace_s'], 20 * DAY, delta=1)
        self.assertFalse(registry.RAILWAY.locked)                 # day 16 of 20
        self.assertTrue(licence.in_grace(stored))
        self.assertEqual(licence.grace_days(stored), 20)
        until = time.strftime('%d %B %Y', time.localtime(end + 20 * DAY))
        self.assertIn(f'usable until {until} (20 days of grace)', licence.describe()[1])
        self.assertTrue(licence.entitled('railway', now=end + 19 * DAY))
        self.assertFalse(licence.entitled('railway', now=end + 21 * DAY))
        # The same installation entering the key again is served (same place).
        label = licence.load_state()['instance_name']
        again = self.relay.handle('/v1/activate', {'key': 'CONTRACT', 'instance_name': label})
        self.assertEqual((again['ok'], again['instance_id'], again['in_grace']), (True, seat, True))
        # A new installation, and the freeing of the places: refused, with the dates.
        self.use_state('another-computer.json')
        for call, path in ((lambda: licence.activate('CONTRACT'), '/v1/activate'),
                           (lambda: licence.free_places('CONTRACT'), '/v1/free-places')):
            with self.assertRaises(licence.LicenceError) as caught:
                call()
            self.assertEqual(caught.exception.code, 'expired')
            answer = last(path)[2]
            self.assertEqual(set(answer), {'ok', 'code', 'message', 'expires_at', 'grace_until'})
            self.assertAlmostEqual(answer['grace_until'] - answer['expires_at'], 20 * DAY, delta=1)
            self.assertIn(f'keep working until {until} (20 days of grace)', str(caught.exception))
        self.assertIn('places were left as they are', last('/v1/free-places')[2]['message'])
        self.assertEqual(list(self.relay.keys['CONTRACT']['instances']), [seat])
        # A check for a place the key does not hold, or for a key never seen:
        # "this computer is not registered", whatever else the key says.
        for key, instance in (('CONTRACT', '00000000-0000-4000-8000-000000000000'), ('NEVER-SEEN', seat)):
            for path in ('/v1/validate', '/v1/download'):
                answer = self.relay.handle(path, {'key': key, 'instance_id': instance, 'model': RAIL.id})
                self.assertEqual(answer['code'], 'instance_unknown', (key, path))
        self.assertEqual(self.relay.handle('/v1/activate', {'key': 'NEVER-SEEN', 'instance_name': 'x'})['code'],
                         'invalid_key')
        # After the days of grace: refused for the installation too, with both
        # dates; the plugin takes them and ends the key.
        self.use_state('licence.json')
        self.relay.keys['CONTRACT']['expires_at'] = time.time() - 21 * DAY
        licence.refresh(force=True)
        answer = last('/v1/validate')[2]
        self.assertEqual(set(answer), {'ok', 'code', 'message', 'expires_at', 'grace_until'})
        stored = licence.licences()[0]
        self.assertEqual(stored['status'], 'expired')
        self.assertAlmostEqual(stored['expires_at'], answer['expires_at'], delta=1)
        self.assertIn('days of grace ended on', stored['reason'])
        self.assertTrue(registry.RAILWAY.locked)
        # Removal: the key and the place, nothing else.
        self.assertIs(licence.deactivate('CONTRACT'), True)
        _path, sent, answer = last('/v1/deactivate')
        self.assertEqual(set(sent), {'key', 'instance_id'})
        self.assertEqual(answer, {'ok': True})
        # Every time in an answer is in seconds (not milliseconds, not a text).
        for _path, _sent, answer in exchanged:
            for name in ('expires_at', 'grace_until', 'next_at', 'replaced_at'):
                if answer.get(name) is not None:
                    self.assertIsInstance(answer[name], (int, float), name)
                    self.assertLess(abs(answer[name] - time.time()), 3 * 365 * DAY, name)

    def test_52_a_key_replaced_in_the_store_says_so_and_leaves_with_the_new_one(self):
        """The holder made a new key in the customer page of the store (a
        rotation). The former key is refused from then on, with the reason;
        the plugin says to enter the new key, keeps the former one in view
        until then, and removes it when the new key is activated."""
        stand_in = sys.modules[StandInRelay.__module__]
        self.relay.add_key('POWER-OLD', limit=2, entitlements=['power_lines'])
        licence.activate('RAIL-ONLY')
        licence.activate('POWER-OLD')
        self.assertFalse(registry.RAILWAY.locked)
        self.relay.replace_key('RAIL-ONLY', 'RAIL-NEW')
        self.relay.replace_key('POWER-OLD', 'POWER-NEW')
        # The next check: refused as "disabled", with the reason "key_replaced".
        answer = self.relay.handle('/v1/validate', {
            'key': 'RAIL-ONLY', 'instance_id': licence.licences()[0]['instance_id']})
        self.assertEqual(set(answer), {'ok', 'code', 'message', 'reason', 'replaced_at'})
        self.assertEqual((answer['code'], answer['reason']), ('disabled', 'key_replaced'))
        self.assertEqual(answer['message'], stand_in.REPLACED_TEXT)
        licence.refresh(force=True)
        rail, power = licence.licences()
        self.assertEqual((rail['status'], rail['why']), ('disabled', 'key_replaced'))
        self.assertEqual(rail['reason'], stand_in.REPLACED_TEXT)
        self.assertEqual(rail['entitlements'], ['railway'])       # kept: what the key was for
        self.assertTrue(registry.RAILWAY.locked)
        self.assertTrue(registry.POWER_LINES.locked)
        kind, sentence = licence.describe_entry(rail)
        self.assertEqual(kind, 'ended')
        self.assertIn('replaced by a new one', sentence)
        self.assertIn('Enter the new key', sentence)
        self.assertNotIn(chr(0x2014), sentence)
        # The former key is refused everywhere, with the same words, and takes nothing.
        self.use_state('another-computer.json')
        for call in (lambda: licence.activate('RAIL-ONLY'), lambda: licence.free_places('RAIL-ONLY')):
            with self.assertRaises(licence.LicenceError) as caught:
                call()
            self.assertEqual(caught.exception.code, 'disabled')
            self.assertIn('Enter the new key', str(caught.exception))
        self.assertFalse(licence.state_path().exists())
        self.use_state('licence.json')
        # A service that gives the reason without words: the plugin has its own.
        real_post = licence._post

        def wordless(path, payload, timeout_ms=None):
            answer = real_post(path, payload, timeout_ms)
            answer.pop('message', None) if not answer.get('ok') else None
            return answer
        with patch.object(licence, '_post', wordless):
            licence.refresh(force=True)
            self.assertIn('replaced by a new one in the customer page of the store',
                          licence.licences()[0]['reason'])
            self.assertIn('Enter the new key', licence.licences()[0]['reason'])
        licence.refresh(force=True)
        # The window: the former keys stay in view, each with what to do.
        dialog = self._dialog_class()()
        try:
            self.assertEqual(dialog.keys_list.count(), 2)
            self.assertIn('Railway classifier', dialog.keys_list.item(0).text())
            self.assertIn('replaced by a new one', dialog.keys_list.item(0).text())
            dialog.check_button.click()
            self.assertEqual(dialog.message.text(), 'Checked just now.')
            # The new Railway key is entered: activated, and the former Railway
            # key leaves by itself. The former Power lines key stays: the new
            # key is not for its model.
            deactivations = self.posts('/v1/deactivate')
            dialog.key_edit.setText('RAIL-NEW')
            dialog.activate_button.click()
            said = dialog.message.text()
            self.assertIn('The key is activated on this computer.', said)
            self.assertIn(f"The former key {licence.mask('RAIL-ONLY')}, which it replaces in the store, "
                          'was removed from this computer.', said)
            self.assertEqual([entry['key'] for entry in licence.licences()], ['POWER-OLD', 'RAIL-NEW'])
            self.assertEqual(licence.pending_removals(), 0)
            self.assertEqual(self.posts('/v1/deactivate'), deactivations)   # nothing to free
            self.assertEqual(len(self.relay.keys['RAIL-NEW']['instances']), 1)
            self.assertEqual(self.relay.keys['RAIL-ONLY']['instances'], {})
            self.assertFalse(registry.RAILWAY.locked)
            self.assertTrue(registry.POWER_LINES.locked)
            self.assertEqual(dialog.keys_list.count(), 2)
            self.assertIn('replaced by a new one', dialog.keys_list.item(0).text())
            # The former Power lines key removed by hand: gone, nothing left to free.
            dialog.keys_list.setCurrentRow(0)
            dialog.remove_button.click()
            self.assertIn('was removed from this computer', dialog.message.text())
            self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-NEW'])
            self.assertEqual(licence.pending_removals(), 0)
        finally:
            dialog.close()
        # A refund is not a replacement: said as such, and the key stays in
        # view when another key of the same model is activated.
        self.relay.add_key('RAIL-REFUNDED', limit=1, entitlements=['railway'])
        self.use_state('refund.json')
        licence.activate('RAIL-REFUNDED')
        self.relay.keys['RAIL-REFUNDED'].update(status='disabled', reason='refund')
        licence.refresh(force=True)
        entry = licence.licences()[0]
        self.assertEqual((entry['status'], entry['why']), ('disabled', 'refund'))
        self.assertEqual(entry['reason'], stand_in.REFUND_TEXT)
        licence.activate('RAIL-NEW')
        self.assertEqual([item['key'] for item in licence.licences()], ['RAIL-REFUNDED', 'RAIL-NEW'])
        # A key the author disabled says "revoked", with the general words.
        self.assertEqual(self.relay.handle('/v1/activate', {'key': 'DISABLED', 'instance_name': 'x'})['reason'],
                         'revoked')

    # ------------------------------------------------------------------
    # CL-10: a licence file held by another program never stops the window.
    # CL-11 / SALE-02: a key rotated in the store, in both orders and in the
    # days of grace.
    # ------------------------------------------------------------------
    def _hold_exclusively(self, path, seconds):
        """Another program holds ``path`` for ``seconds``: on Windows an
        exclusive handle (no sharing at all), opened now and closed by a
        thread. Returns that thread, and what undoes the hold at the end of
        the test (elsewhere, reads of the file are refused meanwhile)."""
        if os.name != 'nt':
            held, holding = self._hold_file(path)
            holding.start()
            held.append(1)
            thread = threading.Timer(seconds, held.clear)
            thread.start()
            return thread, holding.stop
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        # GENERIC_READ, no sharing, OPEN_EXISTING.
        handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())

        def release():
            time.sleep(seconds)
            kernel.CloseHandle(handle)
        thread = threading.Thread(target=release, daemon=True)
        thread.start()
        return thread, lambda: None

    # The longest stop of the QGIS window that test 53 accepts. A window that
    # waited for the held file would stop for the retries of one reading
    # (0.63 s) at each reading, or for the whole hold (2 s). A computer under
    # load delays a 50 ms timer by itself (0.109 s was measured during a
    # release run, where a bound of 0.1 s failed for no fault of the plugin):
    # 0.4 s tells the two apart. The control inside the test shows that the
    # same measure does catch a reading that waits.
    _WINDOW_FREE_S = 0.4

    def test_53_a_licence_file_held_by_another_program_never_stops_the_window(self):
        """CL-10: with the licence file held for 2 s by another program (an
        exclusive Windows handle), the licence window opens at once and a 50
        ms timer of the QGIS window keeps firing. What was last read is
        shown, with a line that says the file is being read again; once it
        can be read, the window follows by itself. Never "no licence", and
        the file is left as it was."""
        from qgis.PyQt.QtCore import QTimer
        licence.activate('RAIL-ONLY')
        path = licence.state_path()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        heard = []

        def counted():
            heard.append(time.monotonic())
        licence.when_read(counted)
        try:
            # A status read while the file is held: at once, from what was last read.
            thread, undo = self._hold_exclusively(path, 1.0)
            try:
                start = time.monotonic()
                kind, _sentence = licence.describe()
                locked = registry.RAILWAY.locked
                problem = licence.storage_problem()
                spent = time.monotonic() - start
            finally:
                thread.join()
                undo()
            print(f'RESULT held licence file, status read: {spent:.3f} s')
            self.assertLess(spent, self._WINDOW_FREE_S)
            self.assertEqual(kind, 'active')
            self.assertFalse(locked)
            self.assertEqual(problem['kind'], 'unreadable')
            self.assertIn('What is shown here is what was last read', problem['text'])
            self.assertIn('being read again', problem['text'])
            self.assertTrue(self._pump_until(lambda: not licence.rereading(), 10))
            # Control: the same measure catches a reading that waits. With the
            # wait of a task thread forced in this thread, the same status read
            # stops for the retries of the held file, longer than the bound.
            thread, undo = self._hold_exclusively(path, 1.0)
            try:
                with patch.object(licence, "_on_gui_thread", return_value=False):
                    start = time.monotonic()
                    licence.describe()
                    waited = time.monotonic() - start
            finally:
                thread.join()
                undo()
            print(f'RESULT held licence file, a reading that waits (control): {waited:.3f} s')
            self.assertGreater(waited, self._WINDOW_FREE_S)
            self.assertTrue(self._pump_until(lambda: not licence.rereading(), 10))
            # The licence window opened while the file is held for 2 s, as the
            # review measured it: a 50 ms timer, the window opened after 100 ms.
            ticks, windows, opened = [], [], []

            def open_window():
                stamp = time.monotonic()
                window = self._dialog_class()()
                window.show()
                windows.append(window)
                opened.append(time.monotonic() - stamp)
            timer = QTimer()
            timer.setInterval(50)
            timer.timeout.connect(lambda: ticks.append(time.monotonic()))
            heard.clear()
            thread, undo = self._hold_exclusively(path, 2.0)
            try:
                timer.start()
                start = time.monotonic()
                QTimer.singleShot(100, open_window)
                during = None
                while time.monotonic() - start < 3.0 or not windows:
                    app.processEvents()
                    if windows and during is None and thread.is_alive():
                        window = windows[0]
                        during = (window.problem_label.isHidden(), window.problem_label.text(),
                                  window.keys_list.count(), window.state_label.text())
                    time.sleep(0.003)
                end = time.monotonic()
                timer.stop()
            finally:
                thread.join()
                undo()
            moments = [start] + ticks + [end]
            gap = max(later - earlier for earlier, later in zip(moments, moments[1:]))
            print(f'RESULT held licence file 2 s, window opened in {opened[0]:.3f} s, '
                  f'{len(ticks)} ticks of 50 ms, largest gap {gap:.3f} s')
            window = windows[0]
            try:
                # The window is back and its timer fires while the file is still
                # held (a window stopped for the 2 s of the hold leaves 20 ticks
                # at most in these 3 s).
                self.assertLess(gap, self._WINDOW_FREE_S)
                self.assertLess(opened[0], self._WINDOW_FREE_S)
                self.assertGreaterEqual(len(ticks), 30)
                self.assertIsNotNone(during)
                hidden, said, rows, state = during
                self.assertFalse(hidden)
                self.assertIn('cannot be read just now', said)
                self.assertIn('being read again', said)
                self.assertEqual(rows, 1)
                self.assertIn('Licence active', state)
                # Read again by itself once released: the window follows.
                self.assertTrue(self._pump_until(lambda: window.problem_label.isHidden(), 10))
                self.assertTrue(heard)
                self.assertEqual(window.keys_list.count(), 1)
            finally:
                window.close()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            # Nothing read before (a QGIS started while the file is held): the
            # window says the file is being read, never "no licence", and shows
            # the key once it can be read.
            self.assertTrue(self._pump_until(lambda: not licence.rereading(), 10))
            licence._LAST_READ.clear()
            heard.clear()
            thread, undo = self._hold_exclusively(path, 1.5)
            try:
                start = time.monotonic()
                window = self._dialog_class()()
                spent = time.monotonic() - start
                window.show()
                kind = licence.describe()[0]
                first = (window.state_label.text(), window.problem_label.text(), window.keys_list.count())
            finally:
                thread.join()
                undo()
            try:
                print(f'RESULT held licence file, nothing read before: window opened in {spent:.3f} s')
                self.assertLess(spent, self._WINDOW_FREE_S)
                self.assertEqual(kind, 'reading')
                self.assertIn('being read', first[0])
                self.assertNotIn('No licence', first[0])
                self.assertIn('keys it holds are shown as soon as it can be read', first[1])
                self.assertEqual(first[2], 0)
                self.assertTrue(self._pump_until(lambda: window.keys_list.count() == 1, 10))
                self.assertIn('Licence active', window.state_label.text())
                self.assertTrue(window.problem_label.isHidden())
                self.assertFalse(registry.RAILWAY.locked)
            finally:
                window.close()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            # A change asked for while the file is held still waits for it (in
            # its task, never in the window) and refuses without writing.
            thread, undo = self._hold_exclusively(path, 1.5)
            try:
                with self.assertRaises(licence.LicenceError) as caught:
                    licence.activate('POWER-ONLY')
                self.assertEqual(caught.exception.code, 'not_read')
            finally:
                thread.join()
                undo()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        finally:
            licence.stop_hearing(counted)
            self._pump_until(lambda: not licence.rereading(), 10)

    def test_54_a_key_rotated_in_the_store_leaves_this_computer_in_both_orders(self):
        """CL-11: after a rotation in the store, the former key stops on each
        computer at its next check with the licence service (the quiet check
        asks nothing sooner). The former row leaves this computer whether the
        new key is entered after the former one was checked or before."""
        for name in ('ORDER1', 'ORDER2', 'ORDER3'):
            self.relay.add_key(f'{name}-OLD-KEY', limit=2, entitlements=['railway'])
        # 1. Checked first, then the new key entered.
        self.use_state('order1.json')
        licence.activate('ORDER1-OLD-KEY')
        self.use_state('order1-other.json')            # another computer with the key
        licence.activate('ORDER1-OLD-KEY')
        self.use_state('order1.json')
        self.relay.replace_key('ORDER1-OLD-KEY', 'ORDER1-NEW-KEY')
        before = len(self.relay.requests)
        licence.refresh()
        self.assertEqual(len(self.relay.requests), before)    # not due: nothing asked
        self.assertFalse(registry.RAILWAY.locked)              # until the next check
        licence.refresh(force=True)
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(licence.licences()[0]['why'], 'key_replaced')
        entry = licence.activate('ORDER1-NEW-KEY')
        self.assertEqual(entry['replaced_keys'], ['ORDER1-OLD-KEY'])
        self.assertEqual([item['key'] for item in licence.licences()], ['ORDER1-NEW-KEY'])
        self.assertFalse(registry.RAILWAY.locked)
        licence.refresh(force=True)
        self.assertEqual([item['key'] for item in licence.licences()], ['ORDER1-NEW-KEY'])
        # The other computer: the former key works until its next check, then stops
        # there with the reason.
        self.use_state('order1-other.json')
        self.assertFalse(registry.RAILWAY.locked)
        self.age_state(31)
        asked = self.posts('/v1/validate')
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), asked + 1)
        self.assertTrue(registry.RAILWAY.locked)
        self.assertIn('Enter the new key', licence.describe_entry(licence.licences()[0])[1])
        # 2. The new key entered before the former one was checked: the relay
        # finds the former key among those this computer sends, and names it.
        self.use_state('order2.json')
        old = licence.activate('ORDER2-OLD-KEY')
        self.relay.replace_key('ORDER2-OLD-KEY', 'ORDER2-NEW-KEY')
        self.assertFalse(registry.RAILWAY.locked)
        deactivations = self.posts('/v1/deactivate')
        entry = licence.activate('ORDER2-NEW-KEY')
        self.assertEqual(self.relay.formers[-1], [{'key': 'ORDER2-OLD-KEY', 'instance_id': old['instance_id'],
                                                   'proof': old['proof']}])
        self.assertEqual(entry['replaced_keys'], ['ORDER2-OLD-KEY'])
        self.assertEqual([item['key'] for item in licence.licences()], ['ORDER2-NEW-KEY'])
        self.assertEqual(self.posts('/v1/deactivate'), deactivations)   # no place to free
        licence.refresh(force=True)
        self.assertEqual([item['key'] for item in licence.licences()], ['ORDER2-NEW-KEY'])
        self.assertFalse(registry.RAILWAY.locked)
        # 3. The same with a licence service that does not name the former key:
        # both rows stay, also after the check (another key of the same model is
        # no sign of a replacement). The former one says that it was replaced,
        # and is removed by hand.
        self.relay.report_replaced = False
        self.use_state('order3.json')
        licence.activate('ORDER3-OLD-KEY')
        self.relay.replace_key('ORDER3-OLD-KEY', 'ORDER3-NEW-KEY')
        entry = licence.activate('ORDER3-NEW-KEY')
        self.assertEqual(entry['replaced_keys'], [])
        self.assertEqual([item['key'] for item in licence.licences()], ['ORDER3-OLD-KEY', 'ORDER3-NEW-KEY'])
        dialog = self._dialog_class()()
        try:
            self.assertEqual(dialog.keys_list.count(), 2)
            dialog.check_button.click()
            self.assertEqual(dialog.message.text(), 'Checked just now.')
            self.assertEqual(dialog.keys_list.count(), 2)
            self.assertIn('replaced by a new one', dialog.keys_list.item(0).text())
            dialog.keys_list.setCurrentRow(0)
            dialog.remove_button.click()
            self.assertIn('was removed from this computer', dialog.message.text())
            self.assertEqual(dialog.keys_list.count(), 1)
            self.assertIn(licence.mask('ORDER3-NEW-KEY'), dialog.keys_list.item(0).text())
        finally:
            dialog.close()
        self.assertEqual([item['key'] for item in licence.licences()], ['ORDER3-NEW-KEY'])
        self.assertEqual(licence.pending_removals(), 0)
        self.assertFalse(registry.RAILWAY.locked)

    def test_55_a_key_rotated_in_its_days_of_grace_binds_through_the_former_proof(self):
        """SALE-02: the store let the key expire at its end date and the holder
        rotated it in the days of grace. A computer that had the former key
        sends its proof with the activation of the new key: accepted, in the
        days of grace, the model is served, and the former row leaves. A new
        computer, and a computer with only an unrelated key, are refused as
        expired, and nothing changes on them."""
        content = b'railway weights, rotated in the days of grace ' * 256
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        sha = hashlib.sha256(content).hexdigest()
        self.relay.add_key('GRACE-OLD-KEY', limit=2, entitlements=['railway'],
                           expires_at=time.time() + 300 * DAY)
        self.use_state('former-computer.json')
        old = licence.activate('GRACE-OLD-KEY')
        self.use_state('unrelated-computer.json')
        unrelated = licence.activate('RAIL-ONLY')
        end = time.time() - 3 * DAY
        self.relay.keys['GRACE-OLD-KEY']['expires_at'] = end
        self.relay.replace_key('GRACE-OLD-KEY', 'GRACE-NEW-KEY')
        until = time.strftime('%d %B %Y', time.localtime(end + 14 * DAY))
        # (1) The computer that had the former key.
        self.use_state('former-computer.json')
        entry = licence.activate('GRACE-NEW-KEY')
        self.assertEqual(self.relay.formers[-1], [{'key': 'GRACE-OLD-KEY', 'instance_id': old['instance_id'],
                                                   'proof': old['proof']}])
        self.assertEqual(entry['replaced_keys'], ['GRACE-OLD-KEY'])
        self.assertEqual([item['key'] for item in licence.licences()], ['GRACE-NEW-KEY'])
        stored = licence.licences()[0]
        self.assertTrue(licence.in_grace(stored))
        self.assertIn(f'usable until {until} (14 days of grace)', licence.describe()[1])
        self.assertFalse(registry.RAILWAY.locked)
        address = licence.model_download(RAIL.id, sha)
        self.assertEqual((address['sha256'], address['in_grace']), (sha, True))
        self.assertEqual(len(self.relay.keys['GRACE-NEW-KEY']['instances']), 1)
        licence.refresh(force=True)
        self.assertEqual(licence.licences()[0]['status'], 'active')
        # The relay names the former key as the store shows it ("****-" and its
        # last six characters), also when the same installation asks again.
        seat = {'key': 'GRACE-OLD-KEY', 'instance_id': old['instance_id'], 'proof': old['proof']}
        again = self.relay.handle('/v1/activate', {'key': 'GRACE-NEW-KEY', 'former': [seat],
                                                   'instance_name': licence.load_state()['instance_name']})
        self.assertEqual((again['ok'], again['instance_id'], again['replaced_keys'], again['replaced_former']),
                         (True, stored['instance_id'], ['****-' + 'GRACE-OLD-KEY'[-6:]], [old['instance_id']]))
        # (2) A new computer (no former proof): refused as expired, nothing kept.
        self.use_state('new-computer.json')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('GRACE-NEW-KEY')
        self.assertEqual(caught.exception.code, 'expired')
        self.assertIsNone(self.relay.formers[-1])
        self.assertFalse(licence.state_path().exists())
        # (3) A computer whose only proof is of an unrelated key: refused, and
        # its own key is left as it was.
        self.use_state('unrelated-computer.json')
        before = licence.state_path().read_text(encoding='utf-8')
        with self.assertRaises(licence.LicenceError) as caught:
            licence.activate('GRACE-NEW-KEY')
        self.assertEqual(caught.exception.code, 'expired')
        self.assertEqual(self.relay.formers[-1], [{'key': 'RAIL-ONLY', 'instance_id': unrelated['instance_id'],
                                                   'proof': unrelated['proof']}])
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), before)
        self.assertEqual([item['key'] for item in licence.licences()], ['RAIL-ONLY'])
        self.assertEqual(len(self.relay.keys['GRACE-NEW-KEY']['instances']), 1)
        # A former proof serves once: the same former place again is refused.
        replay = {'key': 'GRACE-NEW-KEY', 'instance_name': 'QGIS replay00',
                  'former': [{'key': 'GRACE-OLD-KEY', 'instance_id': old['instance_id'], 'proof': old['proof']}]}
        self.assertEqual(self.relay.handle('/v1/activate', replay)['code'], 'expired')

    def _write_entries(self, entries, label='QGIS f0000001'):
        licence.state_path().write_text(json.dumps({'version': 2, 'instance_name': label,
                                                    'licences': entries}), encoding='utf-8')

    @staticmethod
    def _entries(count, proof_length=0, replaced=()):
        now = time.time()
        entries = [{'key': f'SOME-KEY-{number:02d}', 'instance_id': f'i-{number:02d}', 'status': 'active',
                    'expires_at': now + 100 * DAY, 'entitlements': ['power_lines'], 'holder': '',
                    'validated_at': now, 'activated_at': now, 'asked_at': now,
                    'proof': f'p-{number:02d}'.ljust(proof_length, 'x')}
                   for number in range(count)]
        for number in replaced:
            entries[number].update(status='disabled', why='key_replaced', reason='replaced')
        return entries

    def test_56_an_activation_sends_its_former_keys_in_at_most_two_bounded_batches(self):
        """The ``former`` of an activation: the other keys of this computer that
        have a proof, those refused as replaced first, at most 16 per request
        and under 8192 bytes. Refused as expired with some left out, the
        activation is asked once more with the next ones, and only then.
        Nothing else changes in the request, and the keys sent stay here."""
        entries = self._entries(20, replaced=(19,))
        entries.append({'key': 'NO-PROOF-KEY', 'instance_id': 'i-x', 'status': 'active', 'expires_at': None,
                        'entitlements': ['power_lines'], 'validated_at': time.time(), 'asked_at': time.time()})
        self._write_entries(entries)
        sent = []
        handle = self.relay.handle
        self.relay.handle = lambda path, body: sent.append((path, dict(body))) or handle(path, body)
        licence.activate('RAIL-ONLY')
        activations = [body for path, body in sent if path == '/v1/activate']
        self.assertEqual(len(activations), 1)                   # accepted: asked once
        body = activations[0]
        self.assertEqual(set(body), {'key', 'instance_name', 'former'})
        former = body['former']
        self.assertEqual(len(former), 16)
        self.assertEqual(former[0]['key'], 'SOME-KEY-19')               # the replaced one first
        self.assertEqual([item['key'] for item in former[1:]], [f'SOME-KEY-{n:02d}' for n in range(15)])
        self.assertTrue(all(set(item) == {'key', 'instance_id', 'proof'} for item in former))
        self.assertNotIn('NO-PROOF-KEY', [item['key'] for item in former])
        self.assertEqual(len(licence.licences()), 22)
        self.relay.handle = handle
        # Long proofs: each request stays under the relay's 24576 bytes (a proof
        # over 4096 characters, which the relay skips, is never sent); refused
        # as expired, the next batch is sent once, and nothing is written.
        self.use_state('long-proofs.json')
        entries = self._entries(40, proof_length=2000)
        entries.insert(0, dict(entries[0], key='TOO-LONG-PROOF', instance_id='i-long', proof='x' * 4097))
        self._write_entries(entries)
        before = licence.state_path().read_text(encoding='utf-8')
        posted = []

        def refuse(path, payload, timeout_ms=None):
            posted.append((path, json.loads(json.dumps(payload))))
            return {'ok': False, 'code': 'expired', 'message': 'This licence key has reached its end date.'}
        with patch.object(licence, '_post', refuse):
            with self.assertRaises(licence.LicenceError) as caught:
                licence.activate('ENDED-KEY')
        self.assertEqual(caught.exception.code, 'expired')
        self.assertEqual(len(posted), 2)
        first, second = (payload['former'] for _path, payload in posted)
        for _path, payload in posted:
            self.assertLess(len(json.dumps(payload).encode('utf-8')), 24576)
            self.assertLess(len(json.dumps(dict(payload, former=[])).encode('utf-8')), 8192)
            self.assertLessEqual(len(payload['former']), 16)
        self.assertLess(len(first), 16)                                  # cut by the size
        self.assertEqual([item['key'] for item in first + second],
                         [f'SOME-KEY-{n:02d}' for n in range(len(first) + len(second))])
        self.assertEqual(licence.state_path().read_text(encoding='utf-8'), before)
        # Another refusal is not asked again.
        posted.clear()

        def full(path, payload, timeout_ms=None):
            posted.append(path)
            return {'ok': False, 'code': 'limit_reached', 'message': 'full'}
        with patch.object(licence, '_post', full):
            with self.assertRaises(licence.LicenceError):
                licence.activate('FULL-KEY')
        self.assertEqual(posted, ['/v1/activate'])
        # What the relay's answer names: the places it matched, exactly; with
        # only masked keys (a relay of before), a key only when one sent ends so.
        sent = [{'key': 'ALPHA-SHARED', 'instance_id': 'i-a'}, {'key': 'BRAVO-SHARED', 'instance_id': 'i-b'},
                {'key': 'CHARLIE-ONE1', 'instance_id': 'i-c'}]
        for answer, keys, unclear in (
                ({'replaced_former': ['i-b'], 'replaced_keys': ['****-SHARED']}, ['BRAVO-SHARED'], []),
                ({'replaced_former': [], 'replaced_keys': ['****-SHARED']}, [], []),
                ({'replaced_keys': ['****-SHARED']}, [], ['****-SHARED']),
                ({'replaced_keys': ['****-IE-ONE1']}, ['CHARLIE-ONE1'], []),
                ({'replaced_keys': ['****-ONE']}, [], []),             # too short to be a key's end
                ({'replaced_keys': 'nonsense'}, [], []), ({}, [], [])):
            found, said = licence._replaced_seats(answer, sent)
            self.assertEqual(([seat['key'] for seat in found], said), (keys, unclear), answer)

    def _grace_fixture(self, *keys, entitlements=('railway',)):
        """Keys bought 300 days ahead, each for two computers."""
        for key in keys:
            self.relay.add_key(key, limit=2, entitlements=list(entitlements),
                               expires_at=time.time() + 300 * DAY)

    def _rotate_on_day_seven(self, old, new):
        end = time.time() - 7 * DAY
        self.relay.keys[old]['expires_at'] = end
        self.relay.replace_key(old, new)
        return end

    def test_57_two_purchases_of_one_model_and_a_rotation_in_the_days_of_grace(self):
        """Two separate purchases of the Railway model on one installation (K1,
        K2). K1 is rotated in the store on day 7 of its days of grace. Whether
        'Check now' comes first or the replacement is entered first, the
        replacement is accepted in grace through K1's proof, K2 is untouched,
        and only K1's row leaves (another key of the same model is no sign of a
        replacement)."""
        for order in ('CHECK', 'ENTER'):
            k1, k2, new = f'{order}-PURCHASE-K1', f'{order}-PURCHASE-K2', f'{order}-ROTATED-K1'
            self._grace_fixture(k1, k2)
            self.use_state(f'two-purchases-{order}.json')
            first = licence.activate(k1)
            second = licence.activate(k2)
            end = self._rotate_on_day_seven(k1, new)
            until = time.strftime('%d %B %Y', time.localtime(end + 14 * DAY))
            dialog = self._dialog_class()()
            try:
                if order == 'CHECK':
                    dialog.check_button.click()
                    self.assertEqual(dialog.message.text(), 'Checked just now.')
                    rows = {item['key']: item for item in licence.licences()}
                    self.assertEqual(list(rows), [k1, k2])               # K1 stays, with its proof
                    self.assertEqual((rows[k1]['status'], rows[k1]['why']), ('disabled', 'key_replaced'))
                    self.assertEqual(rows[k1]['proof'], first['proof'])
                    self.assertEqual(dialog.keys_list.count(), 2)
                    self.assertFalse(registry.RAILWAY.locked)            # K2 still unlocks it
                dialog.key_edit.setText(new)
                dialog.activate_button.click()
                said = dialog.message.text()
                self.assertIn('The key is activated on this computer.', said)
                self.assertIn(f'The former key {licence.mask(k1)}, which it replaces in the store, '
                              'was removed from this computer.', said)
                self.assertNotIn(licence.mask(k2), said)
                self.assertEqual(dialog.keys_list.count(), 2)
            finally:
                dialog.close()
            sent = {item['key'] for item in self.relay.formers[-1]}
            self.assertEqual(sent, {k1, k2})
            rows = {item['key']: item for item in licence.licences()}
            self.assertEqual(list(rows), [k2, new], order)
            self.assertEqual((rows[k2]['status'], rows[k2]['instance_id'], rows[k2]['proof']),
                             ('active', second['instance_id'], second['proof']))
            self.assertTrue(licence.in_grace(rows[new]))
            self.assertIn(f'usable until {until}', licence.describe_entry(rows[new])[1])
            self.assertEqual(len(self.relay.keys[new]['instances']), 1)
            self.assertEqual(list(self.relay.keys[k2]['instances']), [second['instance_id']])
            licence.refresh(force=True)
            self.assertEqual([item['key'] for item in licence.licences()], [k2, new])
            self.assertFalse(registry.RAILWAY.locked)

    def test_58_a_former_key_is_removed_only_when_named_without_doubt(self):
        """Two keys of this computer that end with the same six characters. A
        relay that names the place it matched removes exactly that row. A
        relay of before, that names the masked key alone, removes none of
        them and the window says so; with a single key ending so, that one."""
        # The places named: exactly the one.
        self._grace_fixture('ALPHA-SHARED', 'BRAVO-SHARED')
        self.use_state('shared-named.json')
        licence.activate('ALPHA-SHARED')
        bravo = licence.activate('BRAVO-SHARED')
        self._rotate_on_day_seven('ALPHA-SHARED', 'ALPHA-NEW-001')
        entry = licence.activate('ALPHA-NEW-001')
        self.assertEqual((entry['replaced_keys'], entry['unclear_replaced']), (['ALPHA-SHARED'], []))
        self.assertEqual([item['key'] for item in licence.licences()], ['BRAVO-SHARED', 'ALPHA-NEW-001'])
        self.assertEqual(licence.licences()[0]['instance_id'], bravo['instance_id'])
        # A relay of before (masked keys alone): ambiguous, none removed, said.
        self.relay.report_former_ids = False
        self._grace_fixture('CHARLIE-SHARED', 'DELTA-SHARED')
        self.use_state('shared-masked.json')
        licence.activate('CHARLIE-SHARED')
        licence.activate('DELTA-SHARED')
        self._rotate_on_day_seven('CHARLIE-SHARED', 'CHARLIE-NEW-01')
        dialog = self._dialog_class()()
        try:
            dialog.key_edit.setText('CHARLIE-NEW-01')
            dialog.activate_button.click()
            said = dialog.message.text()
            self.assertIn('The key is activated on this computer.', said)
            self.assertIn('replaces the key shown as ****-SHARED', said)
            self.assertIn('several keys of this computer end the same way, so none of them was removed',
                          said)
            self.assertNotIn('was removed from this computer', said)
            self.assertNotIn(chr(0x2014), said)
        finally:
            dialog.close()
        self.assertEqual([item['key'] for item in licence.licences()],
                         ['CHARLIE-SHARED', 'DELTA-SHARED', 'CHARLIE-NEW-01'])
        # ... and a single key ending so: that one.
        self._grace_fixture('ECHO-UNIQUE1', 'FOXTROT-OTHER')
        self.use_state('unique-masked.json')
        licence.activate('ECHO-UNIQUE1')
        licence.activate('FOXTROT-OTHER')
        self._rotate_on_day_seven('ECHO-UNIQUE1', 'ECHO-NEW-0001')
        entry = licence.activate('ECHO-NEW-0001')
        self.assertEqual((entry['replaced_keys'], entry['unclear_replaced']), (['ECHO-UNIQUE1'], []))
        self.assertEqual([item['key'] for item in licence.licences()], ['FOXTROT-OTHER', 'ECHO-NEW-0001'])

    def test_59_the_ninth_and_the_seventeenth_receipt(self):
        """The former key of a key rotated in its days of grace is the ninth
        key of this computer (its eight others, real activations of another
        model, come first): sent at once. As the seventeenth, after sixteen
        others: the first request is refused as expired, and the second, with
        the next receipts, is accepted. The other keys stay as they are."""
        for count, name in ((8, 'NINTH'), (16, 'SEVENTEENTH')):
            others = [f'{name}-POWER-{number:02d}' for number in range(count)]
            self._grace_fixture(*others, entitlements=('power_lines',))
            target, new = f'{name}-TARGET-OLD', f'{name}-TARGET-NEW'
            self._grace_fixture(target)
            self.use_state(f'{name.lower()}.json')
            for key in others:
                licence.activate(key)
            old = licence.activate(target)
            self._rotate_on_day_seven(target, new)
            asked = self.posts('/v1/activate')
            entry = licence.activate(new)
            self.assertEqual(entry['replaced_keys'], [target])
            if count == 8:
                self.assertEqual(self.posts('/v1/activate'), asked + 1)
                self.assertEqual([item['key'] for item in self.relay.formers[-1]], others + [target])
            else:
                self.assertEqual(self.posts('/v1/activate'), asked + 2)
                self.assertEqual([item['key'] for item in self.relay.formers[-2]], others)
                self.assertEqual(self.relay.formers[-1], [{'key': target, 'instance_id': old['instance_id'],
                                                           'proof': old['proof']}])
            self.assertEqual([item['key'] for item in licence.licences()], others + [new])
            self.assertTrue(licence.in_grace(licence.licences()[-1]))
            self.assertFalse(registry.RAILWAY.locked)
            self.assertTrue(all(item['status'] == 'active' for item in licence.licences()))


if __name__ == '__main__':
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
