"""The lock files of the plugin between processes, with any Python.

    python3 tests/file_lock_checks.py

Standard library only: no QGIS, no package to install. It is the way the
lock of Linux and macOS (``fcntl.flock``) is exercised for real; on Windows
the same checks run on ``msvcrt.locking``.

Two lock files are checked, each with real processes of this Python:

- the lock of the licence file (``utils.licence.hold_file_lock``,
  ``_transaction``): one holder at a time, a second one waits and then
  gets it, gives up after its wait, and gets it at once when the holder is
  killed; a lock file that was removed and made again meanwhile is seen;
  on a file system without locks the change is still made, and said once
  in the log;
- the lock of a model download under way (``ModelManager._hold_resume``):
  one run writes the kept download, a second one is refused, a killed run
  gives it back, the lock file is removed after use.

The folder the lock files are made in is a temporary one; the variable
``ALC_LOCK_CHECKS_DIR`` names another parent folder, to try a given file
system (a network drive, a drive of another system).
"""
import json
import os
import sys
import time
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
SHA = 'ab' * 32


def load():
    """utils.licence and utils.model_manager, with a stand-in for QGIS when
    this Python has none (the lock functions use nothing of it)."""
    import importlib.util
    from unittest import mock
    if importlib.util.find_spec('qgis') is None:
        for name in ('qgis', 'qgis.core', 'qgis.PyQt', 'qgis.PyQt.QtCore', 'qgis.PyQt.QtNetwork'):
            sys.modules.setdefault(name, mock.MagicMock(name=name))
    from _load import load_plugin_module
    return load_plugin_module('utils.licence'), load_plugin_module('utils.model_manager')


def manager_for(manager_module, root):
    """The manager of a members' model whose folder is under ``root``."""
    from dataclasses import replace
    from _load import load_plugin_module
    registry = load_plugin_module('core.registry')
    manager_module.ModelManager.models_root = staticmethod(lambda: Path(root))
    return manager_module.ModelManager(replace(registry.get_model('litept_l_rail_5cm'),
                                               weights_sha256=SHA))


def child(job_file):
    """Another process: try or hold a lock, write what happened."""
    job = json.loads(Path(job_file).read_text(encoding='utf-8'))
    licence, manager_module = load()
    if job['what'] == 'licence':
        handle = licence.hold_file_lock(Path(job['path']), float(job.get('wait', 0.0)))
        release = licence.release_file_lock
    else:
        manager = manager_for(manager_module, job['path'])
        handle, _works = manager._hold_resume()
        release = manager._release_resume
    Path(job['result']).write_text(json.dumps({'held': handle is not None}), encoding='utf-8')
    if handle is not None:
        time.sleep(float(job.get('seconds', 0.0)))
        release(handle)
    return 0


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == '--child':
    sys.exit(child(sys.argv[2]))

import errno  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402  # nosec B404 - a test tool, not shipped in the plugin ZIP
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest.mock import patch  # noqa: E402

licence, manager_module = load()
POSIX = os.name != 'nt'


class LockCase(unittest.TestCase):
    def setUp(self):
        parent = os.environ.get('ALC_LOCK_CHECKS_DIR') or None
        self.folder = Path(tempfile.mkdtemp(prefix='alc_locks_', dir=parent))
        self.jobs = 0
        self.children = []

    def tearDown(self):
        for process in self.children:
            if process.poll() is None:
                process.kill()
                process.wait(10)
            process.stdout.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def other_process(self, what, path, seconds=0.0, wait=0.0):
        """Start another process that tries the lock (and holds it for
        ``seconds`` when it gets it). Returns (process, the file of its result)."""
        self.jobs += 1
        job = self.folder / f'job-{self.jobs}.json'
        result = self.folder / f'result-{self.jobs}.json'
        job.write_text(json.dumps({'what': what, 'path': str(path), 'seconds': seconds,
                                   'wait': wait, 'result': str(result)}), encoding='utf-8')
        process = subprocess.Popen(  # nosec B603 - this Python, this file
            [sys.executable, str(Path(__file__).resolve()), '--child', str(job)],
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.children.append(process)
        return process, result

    def answer(self, process, result, seconds=60):
        """What the other process found: True when it got the lock."""
        end = time.monotonic() + seconds
        while not result.exists():
            if process.poll() is not None and not result.exists():
                self.fail(process.stdout.read().decode('utf-8', 'replace'))
            self.assertLess(time.monotonic(), end, 'the other process did not answer')
            time.sleep(0.01)
        time.sleep(0.02)
        return json.loads(result.read_text(encoding='utf-8'))['held']

    def tried_by_another_process(self, what, path):
        process, result = self.other_process(what, path)
        held = self.answer(process, result)
        process.wait(30)
        return held


class LicenceFileLock(LockCase):
    def test_one_holder_at_a_time(self):
        path = self.folder / 'licence.json.lock'
        first = licence.hold_file_lock(path)
        self.assertIsNotNone(first)
        self.assertTrue(path.exists())
        # Another open file of this process, and another process: refused.
        self.assertIsNone(licence.hold_file_lock(path, 0.0))
        self.assertFalse(self.tried_by_another_process('licence', path))
        licence.release_file_lock(first)
        licence.release_file_lock(None)                  # accepted
        self.assertTrue(self.tried_by_another_process('licence', path))
        again = licence.hold_file_lock(path)
        self.assertIsNotNone(again)
        licence.release_file_lock(again)

    def test_a_second_holder_waits_gives_up_and_a_killed_holder_gives_the_lock_back(self):
        path = self.folder / 'licence.json.lock'
        # Held for two seconds by another process: waited for.
        process, result = self.other_process('licence', path, seconds=2.0)
        self.assertTrue(self.answer(process, result))
        start = time.monotonic()
        handle = licence.hold_file_lock(path, 20.0)
        waited = time.monotonic() - start
        self.assertIsNotNone(handle)
        self.assertGreater(waited, 0.5)
        self.assertLess(waited, 15.0)
        licence.release_file_lock(handle)
        process.wait(30)
        # Held for a minute: the wait ends without the lock.
        process, result = self.other_process('licence', path, seconds=60.0)
        self.assertTrue(self.answer(process, result))
        start = time.monotonic()
        self.assertIsNone(licence.hold_file_lock(path, 0.6))
        self.assertGreaterEqual(time.monotonic() - start, 0.55)
        # The same through a change of the licence file: refused, with the reason.
        state = self.folder / 'licence.json'
        with patch.object(licence, '_FILE_LOCK_WAIT_S', 0.5):
            with self.assertRaises(licence.LicenceFileBusy) as caught:
                with licence._transaction(state):
                    self.fail('entered while another process holds the lock')
        self.assertIn('in use by another QGIS window', str(caught.exception))
        # The holder is killed (SIGKILL / TerminateProcess): the lock is free at once.
        process.kill()
        process.wait(30)
        start = time.monotonic()
        handle = licence.hold_file_lock(path, 20.0)
        self.assertIsNotNone(handle)
        self.assertLess(time.monotonic() - start, 10.0)
        licence.release_file_lock(handle)
        with licence._transaction(state):
            with licence._transaction(state):            # entered again by its holder
                self.assertFalse(self.tried_by_another_process('licence', path))
        self.assertTrue(self.tried_by_another_process('licence', path))

    def test_a_lock_file_removed_and_made_again_is_seen(self):
        """A lock file can be removed while a process that opened it has not
        locked it yet (the download lock is removed after use). The lock is
        only held when the open file is still the file at the path."""
        path = self.folder / 'weights.resume.lock'
        first = licence.hold_file_lock(path)
        late = open(str(path), 'a+b')                    # opened, not locked yet
        try:
            if not POSIX:
                # Windows does not remove a file that is open: nothing to see.
                with self.assertRaises(OSError):
                    path.unlink()
                self.assertTrue(licence._still_there(late, path))
                return
            path.unlink()
            licence.release_file_lock(first)
            first = None
            self.assertTrue(licence._try_file_lock(late))   # the lock of a file that is gone
            self.assertFalse(licence._still_there(late, path))
            # hold_file_lock does not stop there: it makes the file again and holds that one.
            held = licence.hold_file_lock(path)
            self.assertIsNotNone(held)
            self.assertTrue(path.exists())
            self.assertTrue(licence._still_there(held, path))
            self.assertFalse(self.tried_by_another_process('licence', path))
            licence.release_file_lock(held)
        finally:
            late.close()
            licence.release_file_lock(first)

    def test_a_file_system_without_locks_is_said_once_and_the_change_is_made(self):
        """Where the system says it has no file locks (some network drives),
        a change of the licence file is still made, kept apart inside this
        QGIS only, and that is said once in the log."""
        state = self.folder / 'licence.json'
        no_locks = OSError(errno.ENOLCK, 'No locks available')
        with patch.dict(os.environ, {'ALC_LICENCE_STATE': str(state),
                                     'ALC_LICENCE_RELAY': 'http://127.0.0.1:9'}):
            real = licence._try_file_lock

            def refused(handle):
                if os.name == 'nt':
                    import msvcrt
                    with patch.object(msvcrt, 'locking', side_effect=no_locks):
                        return real(handle)
                import fcntl
                with patch.object(fcntl, 'flock', side_effect=no_locks):
                    return real(handle)
            accept = {'ok': True, 'instance_id': 'seat', 'entitlements': ['railway'],
                      'expires_at': time.time() + 86400}
            try:
                with patch.object(licence, '_try_file_lock', refused), \
                        patch.object(licence, '_post', lambda *args, **kwargs: dict(accept)):
                    with self.assertRaises(licence.NoFileLocks):
                        licence.hold_file_lock(licence._lock_path(state))
                    with self.assertLogs(licence._LOG, logging.WARNING) as logged:
                        entry = licence.activate('KEY-WITHOUT-LOCKS')
                    self.assertEqual(len(logged.records), 1)
                    self.assertIn('has no file locks', logged.records[0].getMessage())
                    self.assertEqual(entry['instance_id'], 'seat')
                    self.assertIn(str(state.parent), licence._NO_FILE_LOCKS)
                    # Said once: the next change is quiet.
                    with self.assertRaises(AssertionError):
                        with self.assertLogs(licence._LOG, logging.WARNING):
                            licence.deactivate('KEY-WITHOUT-LOCKS')
                    self.assertFalse(state.exists())
            finally:
                licence._NO_FILE_LOCKS.discard(str(state.parent))
                licence._LAST_READ.clear()


class DownloadResumeLock(LockCase):
    def setUp(self):
        super().setUp()
        self.manager = manager_for(manager_module, self.folder)
        self.lock = self.manager._resume_lock_path()

    def test_one_run_writes_the_kept_download(self):
        self.assertEqual(self.lock.name, f'weights-{SHA[:16]}.resume.lock')
        held, works = self.manager._hold_resume()
        self.assertTrue(works)
        self.assertIsNotNone(held)
        self.assertTrue(self.lock.exists())
        # A second run, in this process or another: refused, and told that locks work.
        self.assertEqual(self.manager._hold_resume(), (None, True))
        self.assertFalse(self.tried_by_another_process('resume', self.folder))
        self.assertTrue(self.lock.exists())              # the refused run left it alone
        self.manager._release_resume(held)
        self.assertFalse(self.lock.exists())             # removed after use
        self.assertTrue(self.tried_by_another_process('resume', self.folder))
        self.assertFalse(self.lock.exists())

    def test_a_killed_run_gives_the_kept_download_back(self):
        process, result = self.other_process('resume', self.folder, seconds=60.0)
        self.assertTrue(self.answer(process, result))
        self.assertEqual(self.manager._hold_resume(), (None, True))
        process.kill()
        process.wait(30)
        end = time.monotonic() + 10
        held, works = self.manager._hold_resume()
        while held is None and time.monotonic() < end:
            time.sleep(0.05)
            held, works = self.manager._hold_resume()
        self.assertIsNotNone(held)
        self.assertTrue(works)
        self.manager._release_resume(held)
        self.assertFalse(self.lock.exists())

    def test_a_folder_without_locks_is_told_apart_from_a_run_under_way(self):
        with patch.object(licence, 'hold_file_lock', side_effect=licence.NoFileLocks('no locks')):
            self.assertEqual(self.manager._hold_resume(), (None, False))
        with patch.object(licence, 'hold_file_lock', side_effect=PermissionError(13, 'denied')):
            self.assertEqual(self.manager._hold_resume(), (None, False))


if __name__ == '__main__':
    print(f'Python {sys.version.split()[0]} on {sys.platform}, lock files under '
          f"{os.environ.get('ALC_LOCK_CHECKS_DIR') or tempfile.gettempdir()}", flush=True)
    unittest.main(verbosity=2)
