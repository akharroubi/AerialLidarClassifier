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

    def tearDown(self):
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
            self.assertEqual(notice.button.text(), 'About the licence ↗')
            self.assertEqual(notice.text.text(), 'A licence key unlocks this model for one year.')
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
                self.assertEqual(panel.lock_overlay.key_button.text(), 'I have a licence key')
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
                # Power lines: the key covers it too.
                panel.set_classifier('power_lines')
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Power lines classifier')
                self.assertIs(panel._current_spec(), registry.LITEPT_L_POWER)
                panel.set_classifier('railway')
                self.assertTrue(panel.lock_overlay.isHidden())
                licence.deactivate()
                panel.refresh_lock()
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertFalse(panel.lock_overlay.button.isHidden())
                self.assertEqual(panel.classifier_label.text(), 'Railway classifier (members only)')
                for widget in panel._lockable:
                    self.assertFalse(widget.isEnabled())
            finally:
                panel.close()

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
        # A file that is not a licence file is no licence.
        for junk in ('', '[]', '{"licences": "x"}', '{"licences": [{"status": "active"}]}', 'not json'):
            licence.state_path().write_text(junk, encoding='utf-8')
            self.assertEqual(licence.licences(), [], junk)
            self.assertTrue(registry.RAILWAY.locked)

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
            self.assertEqual(notice.button.text(), 'About the licence ↗')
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
        self.assertIn('end date', licence.describe()[1])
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
                if 'w' in mode and str(path).endswith('.part'):
                    handle.close()
                    raise OSError(28, 'No space left on device')
                return handle
            with patch('builtins.open', full_disk):
                ok, message = manager.ensure_available()
            self.assertFalse(ok)
            self.assertIn('Cannot write the model file', message)
            self.assertIn('MB free', message)
            self.assertEqual(list(manager.model_dir().glob('*.part')), [])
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
            self.assertEqual(manager._without_token('error for https://x/v1/models/m?token=abc.def-123 (reset)'),
                             'error for https://x/v1/models/m?token=... (reset)')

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
            self.assertFalse(new.parent.exists())
            self.assertEqual(cache.read_text(encoding='utf-8'), text)
            # The old file cannot be read just now: nothing moves, nothing is removed.
            held, holding = self._hold_file(cache)
            held.append(1)
            with holding:
                with self.assertRaises(licence.LicenceError) as caught:
                    licence.activate('TWO-SEATS')
                self.assertEqual(caught.exception.code, 'not_read')
            self.assertFalse(new.parent.exists())
            # Then it moves (here on a file system without hard links), once.
            with patch.object(licence.os, 'link', side_effect=OSError(1, 'no links here')):
                self.assertEqual([entry['key'] for entry in licence.licences()], ['RAIL-ONLY'])
            self.assertEqual(new.read_text(encoding='utf-8'), text)
            self.assertFalse(cache.exists())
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


if __name__ == '__main__':
    unittest.main(verbosity=2)
