"""A members' model download that stops goes on at the next run.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
The licence service is the stand-in of licence_stand_in.py on this
computer: no internet, no account, nothing of the user's read or written.

What a run received is kept between runs as ``weights-<sha>.resume`` in the
model's folder; the next run asks for the rest only (a Range from its
size). When the file completed from it fails the SHA-256 check, the whole
file is downloaded once more from its first byte in the same run. It is
removed when it belongs to other weights and when it is too old. The
failure message of a members' model also says how to bring the weights from
another QGIS profile or version, and after a SHA-256 mismatch it says that
the next run starts from the beginning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import hashlib  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from dataclasses import replace  # noqa: E402
from unittest.mock import patch  # noqa: E402

from licence_stand_in import StandInRelay  # noqa: E402

registry = base.registry
manager_module = base.manager_module
licence = base.module('utils.licence')
RAIL = registry.get_model('litept_l_rail_5cm')
PART = 64 * 1024
DAY = 86400.0


def _starts(ranges):
    return [int(wanted[len('bytes='):].split('-')[0]) for wanted in ranges if wanted]


class DownloadResumeChecks(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='alc_resume_'))
        self.relay = StandInRelay()
        self.relay.add_key('GOOD-KEY', limit=1)
        self.content = os.urandom(5 * PART + 1234)
        self.relay.add_model(RAIL.id, self.content, entitlement='railway')
        self._saved = {name: os.environ.get(name) for name in ('ALC_LICENCE_RELAY', 'ALC_LICENCE_STATE')}
        os.environ['ALC_LICENCE_RELAY'] = self.relay.start()
        os.environ['ALC_LICENCE_STATE'] = str(self.folder / 'licence.json')
        licence.activate('GOOD-KEY')
        self.stack = ExitStack()
        self.spec = replace(RAIL, weights_sha256=hashlib.sha256(self.content).hexdigest(),
                            weights_urls=(), weights_size_mb=len(self.content) / 1e6)
        models = self.folder / 'models'
        self.stack.enter_context(patch.object(manager_module.ModelManager, 'models_root',
                                              staticmethod(lambda: models)))
        self.stack.enter_context(patch.object(manager_module.QgsSettings, 'value',
                                              lambda s, key, default=None, **kw: default))
        self.stack.enter_context(patch.object(manager_module.ModelManager, 'PART_BYTES', PART))
        self.stack.enter_context(patch.object(manager_module.ModelManager, 'PART_WAITS_S', (0.0, 0.0, 0.0)))
        self.manager = manager_module.ModelManager(self.spec)
        self.resume = self.manager.model_dir() / f'weights-{self.spec.weights_sha256[:16]}.resume'

    def tearDown(self):
        self.stack.close()
        self.relay.stop()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        shutil.rmtree(self.folder, ignore_errors=True)

    def _fail_after(self, parts):
        """The service answers errors from the part after ``parts`` good ones."""
        def trouble(relay):
            if len(relay.ranges) == parts:
                relay.failures = 99
        self.relay.after_get = trouble

    def test_01_a_second_run_goes_on_from_where_the_first_stopped(self):
        self._fail_after(2)
        ok, message = self.manager.ensure_available()
        self.assertFalse(ok)
        self.assertIn('after 4 tries', message)
        self.assertFalse(self.manager.get_model_path().exists())
        self.assertTrue(self.resume.exists(), 'the received part was not kept')
        self.assertEqual(self.resume.read_bytes(), self.content[:2 * PART])
        self.assertEqual(list(self.manager.model_dir().glob('*.part')), [])
        # The line is back: the next run asks for the rest only.
        self.relay.failures = 0
        self.relay.after_get = None
        first = len(self.relay.ranges)
        seen = []
        ok, message = self.manager.ensure_available(
            progress_callback=lambda got, total: seen.append((got, total)))
        self.assertTrue(ok, message)
        starts = _starts(self.relay.ranges[first:])
        print('    second run part requests started at', starts)
        self.assertEqual(starts[0], 2 * PART)
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(self.manager.get_model_path().read_bytes(), self.content)
        self.assertTrue(self.manager.is_model_available())
        self.assertFalse(self.resume.exists())
        self.assertEqual(seen[0], (2 * PART, len(self.content)))
        self.assertEqual(seen[-1], (len(self.content), len(self.content)))

    def test_02_a_cancelled_download_is_kept_too(self):
        served = len(self.relay.ranges)
        with self.assertRaises(InterruptedError):
            self.manager.ensure_available(cancel_callback=lambda: len(self.relay.ranges) >= served + 3)
        self.assertTrue(self.resume.exists())
        kept = self.resume.stat().st_size
        self.assertGreater(kept, 0)
        self.assertEqual(self.resume.read_bytes(), self.content[:kept])
        first = len(self.relay.ranges)
        ok, message = self.manager.ensure_available()
        self.assertTrue(ok, message)
        self.assertEqual(_starts(self.relay.ranges[first:])[0], kept)
        self.assertEqual(self.manager.get_model_path().read_bytes(), self.content)

    def test_03_a_kept_part_that_fails_the_sha256_check_is_downloaded_again_in_the_same_run(self):
        self.resume.write_bytes(b'x' * (3 * PART))         # not the beginning of the weights
        first = len(self.relay.ranges)
        warnings = []
        with patch.object(manager_module, 'log_warning', warnings.append):
            ok, message = self.manager.ensure_available()
        self.assertTrue(ok, message)
        starts = _starts(self.relay.ranges[first:])
        print('    part requests started at', starts)
        # The rest after the kept part, then the whole file from its first byte.
        self.assertEqual(starts, [3 * PART, 4 * PART, 5 * PART,
                                  0, PART, 2 * PART, 3 * PART, 4 * PART, 5 * PART])
        self.assertEqual(len(self.relay.downloads), 2)
        self.assertEqual(self.manager.get_model_path().read_bytes(), self.content)
        self.assertTrue(self.manager.is_model_available())
        self.assertFalse(self.resume.exists())
        self.assertEqual(list(self.manager.model_dir().glob('weights-*')), [])
        notes = [text for text in warnings if 'SHA-256' in text]
        print('    warning:', notes)
        self.assertEqual(len(notes), 1)
        self.assertIn('from the beginning', notes[0])

    def test_03b_a_fresh_download_that_fails_the_sha256_check_is_not_retried(self):
        self.relay.models[RAIL.id]['content'] = b'z' * len(self.content)   # not the released file
        first = len(self.relay.ranges)
        ok, message = self.manager.ensure_available()
        self.assertFalse(ok)
        print('    message:', message)
        self.assertEqual(_starts(self.relay.ranges[first:]), [0, PART, 2 * PART, 3 * PART, 4 * PART,
                                                              5 * PART])
        self.assertIn('SHA-256 mismatch', message)
        self.assertIn('the next run downloads the whole file again from the beginning',
                      message.lower())
        self.assertNotIn('part already received', message)
        self.assertNotIn('goes on', message)
        self.assertIn('another QGIS profile or QGIS version', message)
        self.assertNotIn('—', message)
        self.assertFalse(self.resume.exists())
        self.assertEqual(list(self.manager.model_dir().glob('weights-*')), [])
        self.assertFalse(self.manager.get_model_path().exists())

    def test_03c_a_kept_part_and_a_whole_file_that_both_fail_cost_one_retry_only(self):
        self.relay.models[RAIL.id]['content'] = b'z' * len(self.content)   # not the released file
        self.resume.write_bytes(b'z' * (2 * PART))
        first = len(self.relay.ranges)
        ok, message = self.manager.ensure_available()
        self.assertFalse(ok)
        self.assertEqual(_starts(self.relay.ranges[first:]),
                         [2 * PART, 3 * PART, 4 * PART, 5 * PART,
                          0, PART, 2 * PART, 3 * PART, 4 * PART, 5 * PART])
        self.assertIn('SHA-256 mismatch', message)
        self.assertNotIn('part already received', message)
        self.assertFalse(self.resume.exists())
        self.assertEqual(list(self.manager.model_dir().glob('weights-*')), [])

    def test_03c2_a_file_that_cannot_be_put_in_place_is_not_downloaded_again(self):
        self.resume.write_bytes(self.content[:2 * PART])   # a good kept part
        first = len(self.relay.ranges)
        in_use = OSError('the file is in use')
        with patch.object(manager_module.Path, 'replace', side_effect=in_use):
            ok, message = self.manager.ensure_available()
        self.assertFalse(ok)
        self.assertIn('Cannot replace the model file', message)
        self.assertEqual(_starts(self.relay.ranges[first:]),
                         [2 * PART, 3 * PART, 4 * PART, 5 * PART])
        self.assertEqual(len(self.relay.downloads), 1)

    def test_03d_a_retry_from_the_beginning_that_stops_keeps_its_own_part(self):
        self.resume.write_bytes(b'x' * (3 * PART))         # not the beginning of the weights
        # The rest of the damaged file (3 parts), then 2 good parts from byte 0, then errors.
        self._fail_after(len(self.relay.ranges) + 5)
        ok, message = self.manager.ensure_available()
        self.assertFalse(ok)
        self.assertIn('after 4 tries', message)
        self.assertIn('goes on by itself from the part already received', message)
        # What is kept now is the true beginning of the file, received from byte 0.
        self.assertEqual(self.resume.read_bytes(), self.content[:2 * PART])
        self.relay.failures = 0
        self.relay.after_get = None
        first = len(self.relay.ranges)
        ok, message = self.manager.ensure_available()
        self.assertTrue(ok, message)
        self.assertEqual(_starts(self.relay.ranges[first:])[0], 2 * PART)
        self.assertEqual(self.manager.get_model_path().read_bytes(), self.content)

    def test_04_stale_parts_are_removed(self):
        other = self.manager.model_dir() / 'weights-0123456789abcdef.resume'   # other weights
        other.write_bytes(b'y' * 100)
        self.resume.write_bytes(self.content[:PART])
        old = time.time() - (manager_module.ModelManager.RESUME_KEEP_DAYS + 1) * DAY
        os.utime(self.resume, (old, old))
        self.relay.failures = 99                           # this run gets nothing
        ok, _message = self.manager.ensure_available()
        self.assertFalse(ok)
        self.assertFalse(other.exists())
        self.assertFalse(self.resume.exists(), 'a part older than the limit was taken back')
        # A recent one is taken back.
        self.relay.failures = 0
        self.resume.write_bytes(self.content[:PART])
        first = len(self.relay.ranges)
        ok, message = self.manager.ensure_available()
        self.assertTrue(ok, message)
        self.assertEqual(_starts(self.relay.ranges[first:])[0], PART)

    def test_05_a_kept_part_longer_than_the_file_is_not_trusted(self):
        self.resume.write_bytes(self.content + b'extra bytes')
        first = len(self.relay.ranges)
        ok, message = self.manager.ensure_available()
        self.assertTrue(ok, message)
        self.assertEqual(_starts(self.relay.ranges[first:])[0], 0)
        self.assertEqual(self.manager.get_model_path().read_bytes(), self.content)

    def test_06_an_imported_file_removes_the_kept_part(self):
        self.resume.write_bytes(self.content[:PART])
        source = self.folder / RAIL.weights_filename
        source.write_bytes(self.content)
        ok, message = self.manager.import_file(source)
        self.assertTrue(ok, message)
        self.assertFalse(self.resume.exists())

    def test_07_the_message_says_how_to_bring_the_model_from_another_profile(self):
        self.relay.stop()                                   # no internet
        ok, message = self.manager.ensure_available()
        self.assertFalse(ok)
        print('    message:', message)
        self.assertIn('goes on by itself from the part already received', message)
        self.assertIn('once per QGIS profile', message)
        self.assertIn('another QGIS profile or QGIS version', message)
        self.assertIn(RAIL.weights_filename, message)
        self.assertIn(f'AerialLidarClassifier/models/{RAIL.id}', message)
        self.assertIn('folder icon', message)
        self.assertNotIn('—', message)


if __name__ == '__main__':
    unittest.main(verbosity=2)
