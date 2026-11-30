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
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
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

    def tearDown(self):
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
            entry['validated_at'] = time.time() - days * DAY
        licence.state_path().write_text(json.dumps(state), encoding='utf-8')

    def posts(self, path):
        return sum(1 for method, seen in self.relay.requests if method == 'POST' and seen == path)

    # ------------------------------------------------------------------
    def test_01_without_a_licence_service_nothing_changes(self):
        """A build that knows no service behaves as 1.3.5: no key is ever asked,
        and even a licence file on disk unlocks nothing."""
        os.environ.pop('ALC_LICENCE_RELAY')
        self.assertEqual(licence_config.RELAY_URL, '')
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
        self.assertEqual(notice.button.text(), 'Enrol to unlock ↗')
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
        # Power lines has no model in this version: covered, and still locked.
        self.assertTrue(registry.POWER_LINES.locked)
        self.assertTrue(registry.POWER_LINES.licensed_without_model)
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'active')
        self.assertIn('Test Holder', sentence)
        self.assertEqual(licence.covered_names(), [
            'Railway classifier',
            'Power lines classifier (its model arrives with a coming version)'])
        self.assertEqual(licence.mask('ABCDEFGHIJKLMNOP'), 'ABCD...MNOP')
        # A key that covers only the other model leaves this one locked.
        self.use_state('second.json')
        licence.activate('POWER-ONLY')
        self.assertTrue(registry.RAILWAY.locked)
        self.assertTrue(registry.POWER_LINES.licensed_without_model)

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

    def test_05_the_key_is_checked_once_a_day_and_a_refusal_locks(self):
        licence.activate('GOOD-KEY')
        licence.refresh()
        licence.refresh()
        self.assertEqual(self.posts('/v1/validate'), 0)     # checked a moment ago
        self.age_state(1.5)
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
        # The key reaches its end date between two checks: locked without asking.
        self.use_state('ending.json')
        licence.activate('TWO-SEATS')
        state = json.loads(licence.state_path().read_text(encoding='utf-8'))
        state['licences'][0]['expires_at'] = time.time() - 1
        licence.state_path().write_text(json.dumps(state), encoding='utf-8')
        self.assertTrue(registry.RAILWAY.locked)
        self.assertEqual(licence.describe()[0], 'ended')
        # This computer was removed at the issuer's side.
        self.use_state('removed.json')
        licence.activate('TWO-SEATS')
        self.relay.keys['TWO-SEATS']['instances'].clear()
        self.assertEqual(licence.refresh(force=True)[0]['status'], 'instance_unknown')
        self.assertTrue(registry.RAILWAY.locked)
        # A subscription renewed after it ended unlocks again at the daily check, by itself.
        self.use_state('licence.json')
        self.relay.keys['GOOD-KEY']['status'] = 'active'
        self.assertTrue(registry.RAILWAY.locked)
        self.age_state(1.5)
        licence.refresh()
        self.assertFalse(registry.RAILWAY.locked)
        self.assertEqual(licence.describe()[0], 'active')

    def test_06_without_internet_the_licence_holds_for_the_grace_period(self):
        licence.activate('GOOD-KEY')
        self.relay.stop()
        self.age_state(2)
        licence.refresh()                                  # no answer: nothing changes
        licence.refresh_quietly()
        self.assertFalse(registry.RAILWAY.locked)
        with self.assertRaises(licence.LicenceUnreachable):
            licence.refresh(force=True)
        self.assertFalse(registry.RAILWAY.locked)
        self.age_state(13.9)
        self.assertFalse(registry.RAILWAY.locked)
        self.age_state(14.1)
        self.assertTrue(registry.RAILWAY.locked)
        kind, sentence = licence.describe()
        self.assertEqual(kind, 'check_needed')
        self.assertIn('internet', sentence)
        # Removing it offline still clears this computer.
        licence.deactivate()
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
            self.relay.tokens[token] = (RAIL.id, time.time() - 1)
            self.assertIsNone(self.relay.content_for(RAIL.id, token))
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
        with self.assertRaisesRegex(QgsProcessingException, 'not run by the plugin'):
            algorithm._requested_engines(*arguments)
        licence.activate('GOOD-KEY')
        classifier, engines = algorithm._requested_engines(*arguments)
        self.assertEqual(classifier.id, 'railway')
        self.assertEqual(engines, registry.RAILWAY.engines)
        # Power lines: covered, but no model in this version.
        with self.assertRaisesRegex(QgsProcessingException, 'not run by the plugin'):
            algorithm._requested_engines({'CLASSIFIER': 3}, *arguments[1:])
        # A key disabled since the last check is found by the daily check.
        self.relay.keys['GOOD-KEY']['status'] = 'disabled'
        self.age_state(1.5)
        with self.assertRaisesRegex(QgsProcessingException, 'not run by the plugin'):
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
                # Power lines: the key covers it, the model is not in this version.
                panel.set_classifier('power_lines')
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertIn('Included in your licence', panel.lock_overlay.text.text())
                self.assertTrue(panel.lock_overlay.button.isHidden())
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
            self.assertTrue(dialog.keys_list.isHidden())       # one key: no list needed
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
            self.assertIn('No licence', dialog.state_label.text())
            self.assertFalse(licence.state_path().exists())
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
            self.assertTrue(dialog.keys_list.isHidden())
            self.assertTrue(registry.RAILWAY.locked)
        finally:
            dialog.close()

    def test_11_one_key_per_model_on_the_same_computer(self):
        content = b'railway weights for the test ' * 2048
        self.relay.add_model(RAIL.id, content, entitlement='railway')
        power = licence.activate('POWER-ONLY')
        self.assertTrue(registry.RAILWAY.locked)
        self.assertTrue(registry.POWER_LINES.licensed_without_model)
        rail = licence.activate('RAIL-ONLY')
        self.assertFalse(registry.RAILWAY.locked)
        self.assertTrue(registry.POWER_LINES.licensed_without_model)
        # One label for this installation, whatever the number of keys.
        self.assertEqual(power['instance_name'], rail['instance_name'])
        self.assertEqual([entry['key'] for entry in licence.licences()], ['POWER-ONLY', 'RAIL-ONLY'])
        self.assertEqual(licence.covered_names(), [
            'Railway classifier', 'Power lines classifier (its model arrives with a coming version)'])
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
        self.assertFalse(registry.POWER_LINES.licensed_without_model)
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
            self.assertEqual(notice.button.text(), 'Get a licence ↗')
            self.assertIn(pages['railway'], notice.button.toolTip())
            notice.set_classifier(registry.POWER_LINES)
            self.assertIn(pages['power_lines'], notice.button.toolTip())
            with patch.object(licence_config, 'PURCHASE_URL', 'https://shop.example.org'):
                self.assertEqual(licence_config.purchase_url('airborne'), 'https://shop.example.org')
            os.environ.pop('ALC_LICENCE_RELAY')         # no service: no purchase page either
            self.assertEqual(licence_config.purchase_url('railway'), '')
        with patch.object(licence_config, 'PURCHASE_URLS', {'railway': 'http://shop.example.org/x'}):
            os.environ['ALC_LICENCE_RELAY'] = self.base
            self.assertEqual(licence_config.purchase_url('railway'), '')     # HTTPS only


if __name__ == '__main__':
    unittest.main(verbosity=2)
