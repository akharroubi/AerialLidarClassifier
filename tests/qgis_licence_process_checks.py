"""The licence file shared by two QGIS that run at the same time.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
The licence file and its lock need nothing of QGIS: the same checks run
with any Python 3.9 or later that has no QGIS (standard library only),
which is how the lock of Linux and macOS (fcntl.flock) is exercised:

    python3 tests/qgis_licence_process_checks.py

QGIS 3 and QGIS 4, or two QGIS windows, read and write the same licence
file. Each check here starts two real processes of this Python that change
the file at the same instant, then reads the file again from scratch: what
a process reported as done must be on the file.

- two activations, with both processes brought to the point where the file
  is written at the same instant (the schedule that loses a key without a
  lock between processes), and left to run freely;
- the first activations of a computer, which also make the label of the
  installation: one label, used by both;
- the last key removed while another is added;
- the lock: a change waits for the process that holds it, gives up with a
  message when it is held too long, and a process that dies gives it back;
- the licence file of an earlier version: a move that stopped half-way is
  done again, two processes move it at once, and a key removed on purpose
  never comes back from the old place.

The children load utils/licence.py without QGIS and answer the requests to
the licence service themselves (every activation is accepted): no network,
no account, nothing of the user's read or written.
"""
import json
import os
import sys
import time
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
YEAR = 365 * 86400


def accept(path, payload, timeout_ms=None):
    """The licence service of these checks: every request is accepted."""
    if path == '/v1/activate':
        return {'ok': True, 'instance_id': f"seat-{payload['key']}-{payload['instance_name']}",
                'entitlements': ['railway'], 'holder': 'Test Holder',
                'expires_at': time.time() + YEAR}
    if path == '/v1/deactivate':
        return {'ok': True}
    return {'ok': False, 'code': 'bad_request', 'message': 'Not played by these checks.'}


def child(job_file):
    """One of the two processes: do what the job says, write the result."""
    job = json.loads(Path(job_file).read_text(encoding='utf-8'))
    from _load import load_plugin_module
    lic = load_plugin_module('utils.licence')
    sync = Path(job['sync'])
    name, other = job['name'], job.get('other', '')
    lic._post = accept
    if job.get('config_dir'):
        # As for a user: no named licence file, the folder and the old places given.
        os.environ.pop('ALC_LICENCE_STATE', None)
        lic.config_dir = lambda platform=None: Path(job['config_dir'])
        lic._old_state_paths = lambda platform=None: [Path(old) for old in job['olds']]
    if job.get('overlap'):
        # At the point where the file is written, wait for the other process
        # to be there too: both have read the file by then. A lock between
        # processes makes that impossible, and the wait simply ends.
        real_save = lic._save_state

        def save(state, **kwargs):
            (sync / f'at-write-{name}').write_text('x', encoding='utf-8')
            end = time.monotonic() + float(job['overlap'])
            while not (sync / f'at-write-{other}').exists() and time.monotonic() < end:
                time.sleep(0.005)
            return real_save(state, **kwargs)
        lic._save_state = save
    (sync / f'ready-{name}').write_text('x', encoding='utf-8')
    end = time.monotonic() + 30
    while not (sync / 'go').exists() and time.monotonic() < end:
        time.sleep(0.002)
    try:
        if job['action'] == 'activate':
            entry = lic.activate(job['key'])
            result = {'ok': True, 'label': entry['instance_name'], 'instance': entry['instance_id']}
        elif job['action'] == 'deactivate':
            result = {'ok': True, 'freed': lic.deactivate(job['key'])}
        elif job['action'] == 'read':
            result = {'ok': True, 'keys': [entry['key'] for entry in lic.licences()],
                      'pending': lic.pending_removals(), 'path': str(lic.state_path())}
        elif job['action'] == 'hold':
            with lic._transaction():
                (sync / f'holding-{name}').write_text('x', encoding='utf-8')
                time.sleep(float(job['seconds']))
            result = {'ok': True}
        else:
            result = {'ok': False, 'code': 'unknown_action'}
    except lic.LicenceError as error:
        result = {'ok': False, 'code': error.code, 'text': str(error)}
    except Exception as error:      # the parent shows it
        result = {'ok': False, 'code': 'exception', 'text': repr(error)}
    (sync / f'result-{name}.json').write_text(json.dumps(result), encoding='utf-8')
    return 0


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == '--child':
    sys.exit(child(sys.argv[2]))

import importlib.util  # noqa: E402

if importlib.util.find_spec('qgis') is not None:
    # Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
    import qgis_mls_checks as base  # noqa: E402
    licence = base.module('utils.licence')
else:
    # A Python without QGIS: the module is loaded on its own, as the two
    # processes of each check load it.
    from _load import load_plugin_module  # noqa: E402
    licence = load_plugin_module('utils.licence')

import shutil  # noqa: E402
import subprocess  # noqa: E402  # nosec B404 - a test tool, not shipped in the plugin ZIP
import tempfile  # noqa: E402
import threading  # noqa: E402
import unittest  # noqa: E402
import uuid  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from unittest.mock import patch  # noqa: E402

ROUNDS = 20
OVERLAP_S = 0.4


class TwoProcesses(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='alc_two_'))
        self.state = self.folder / 'licence.json'
        self._saved = {name: os.environ.get(name) for name in ('ALC_LICENCE_RELAY', 'ALC_LICENCE_STATE')}
        os.environ['ALC_LICENCE_RELAY'] = 'http://127.0.0.1:9'       # never contacted
        os.environ['ALC_LICENCE_STATE'] = str(self.state)
        self._post = patch.object(licence, '_post', accept)
        self._post.start()
        self.rounds = 0
        self.children = []

    def tearDown(self):
        for process in self.children:
            if process.poll() is None:
                process.kill()
                process.wait(10)
        self._post.stop()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        licence._LAST_READ.clear()
        shutil.rmtree(self.folder, ignore_errors=True)

    # ------------------------------------------------------------------
    def start(self, jobs, env=None):
        """Start one process per job, all let go at the same instant. Returns
        (the folder of this round, the processes)."""
        self.rounds += 1
        sync = self.folder / f'round-{self.rounds}'
        sync.mkdir()
        names = [job['name'] for job in jobs]
        processes = []
        for job in jobs:
            job = dict(job, sync=str(sync),
                       other=next((name for name in names if name != job['name']), ''))
            job_file = sync / f"job-{job['name']}.json"
            job_file.write_text(json.dumps(job), encoding='utf-8')
            process = subprocess.Popen(  # nosec B603 - this Python, this file
                [sys.executable, str(Path(__file__).resolve()), '--child', str(job_file)],
                env=dict(os.environ, **(env or {})), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            processes.append(process)
            self.children.append(process)
        end = time.monotonic() + 60
        while not all((sync / f'ready-{name}').exists() for name in names):
            self.assertLess(time.monotonic(), end, 'the processes did not start')
            self.assertTrue(all(process.poll() is None for process in processes),
                            [process.communicate()[0] for process in processes if process.poll() is not None])
            time.sleep(0.005)
        (sync / 'go').write_text('x', encoding='utf-8')
        return sync, processes

    def results(self, sync, processes, names=('a', 'b')):
        found = []
        for name, process in zip(names, processes):
            output = process.communicate(timeout=90)[0].decode('utf-8', 'replace')
            self.assertEqual(process.returncode, 0, output)
            found.append(json.loads((sync / f'result-{name}.json').read_text(encoding='utf-8')))
        return found

    def pair(self, first, second, env=None):
        sync, processes = self.start([dict(first, name='a'), dict(second, name='b')], env)
        return self.results(sync, processes)

    def on_disk(self):
        """The licence file read from scratch: as text, and by a reader that
        has nothing in memory."""
        licence._LAST_READ.clear()
        stored = json.loads(self.state.read_text(encoding='utf-8')) if self.state.exists() else {}
        keys = [entry['key'] for entry in stored.get('licences', [])]
        self.assertEqual([entry['key'] for entry in licence.licences()], keys)
        return stored, keys

    def seed(self, keys=(), label='QGIS fixed001', leaving=()):
        state = {'version': 2, 'instance_name': label, 'licences': [
            {'key': key, 'instance_id': f'seat-{key}-{label}', 'status': 'active',
             'expires_at': time.time() + YEAR, 'entitlements': ['railway'], 'holder': 'Test Holder',
             'validated_at': time.time(), 'activated_at': time.time(), 'asked_at': time.time()}
            for key in keys]}
        if leaving:
            state['leaving'] = list(leaving)
        self.state.write_text(json.dumps(state, indent=1), encoding='utf-8')
        licence._LAST_READ.clear()

    def no_leftovers(self):
        self.assertEqual([path.name for path in self.folder.glob('*.part')], [])

    # ------------------------------------------------------------------
    def test_01_two_activations_at_the_same_instant_both_stay(self):
        """CL-01: both processes have read the file when the first one writes
        it. Each reports its key as activated; both keys are on the file."""
        lost = []
        for number in range(ROUNDS):
            self.seed()
            first, second = uuid.uuid4().hex, uuid.uuid4().hex
            results = self.pair({'action': 'activate', 'key': first, 'overlap': OVERLAP_S},
                                {'action': 'activate', 'key': second, 'overlap': OVERLAP_S})
            self.assertEqual([result['ok'] for result in results], [True, True], results)
            stored, keys = self.on_disk()
            if sorted(keys) != sorted([first, second]):
                lost.append((number + 1, len(keys)))
            self.assertEqual(stored['instance_name'], 'QGIS fixed001')
            self.no_leftovers()
        print(f'RESULT overlapping activations: {ROUNDS} rounds, both reported success in every '
              f'round, rounds with a key missing on the file: {lost}')
        self.assertEqual(lost, [])

    def test_02_two_first_activations_share_one_label(self):
        """CL-01, first-label creation: no licence file yet. Both processes
        need a label for this installation; one is kept, both activations
        carry it, and both keys are on the file."""
        wrong = []
        for number in range(ROUNDS):
            if self.state.exists():
                self.state.unlink()
            first, second = uuid.uuid4().hex, uuid.uuid4().hex
            results = self.pair({'action': 'activate', 'key': first, 'overlap': OVERLAP_S},
                                {'action': 'activate', 'key': second, 'overlap': OVERLAP_S})
            self.assertEqual([result['ok'] for result in results], [True, True], results)
            stored, keys = self.on_disk()
            label = stored.get('instance_name')
            if (sorted(keys) != sorted([first, second]) or not label
                    or [result['label'] for result in results] != [label, label]
                    or any(not entry['instance_id'].endswith(label) for entry in stored['licences'])):
                wrong.append(number + 1)
            self.no_leftovers()
        print(f'RESULT first activations: {ROUNDS} rounds, rounds with a key missing or two '
              f'labels: {wrong}')
        self.assertEqual(wrong, [])

    def test_03_the_last_key_removed_while_another_is_added(self):
        """CL-01, last-key deletion: one process removes the only key (the
        file would be deleted) while the other adds a key. The removed key is
        gone, the added one is there."""
        wrong = []
        for number in range(ROUNDS):
            old, new = uuid.uuid4().hex, uuid.uuid4().hex
            self.seed([old])
            results = self.pair({'action': 'deactivate', 'key': old, 'overlap': OVERLAP_S},
                                {'action': 'activate', 'key': new, 'overlap': OVERLAP_S})
            self.assertEqual([result['ok'] for result in results], [True, True], results)
            self.assertIs(results[0]['freed'], True)
            stored, keys = self.on_disk()
            # The label on the file is the one the activation used: the one
            # that was there, or a new one when the removal had already
            # emptied (and so removed) the file before the activation read it.
            label = stored.get('instance_name')
            if (keys != [new] or stored.get('leaving') or not label
                    or label != results[1]['label']
                    or not stored['licences'][0]['instance_id'].endswith(label)):
                wrong.append((number + 1, len(keys), len(stored.get('leaving') or [])))
            self.no_leftovers()
        print(f'RESULT last key removed while another is added: {ROUNDS} rounds, rounds where '
              f'the file is not the added key alone: {wrong}')
        self.assertEqual(wrong, [])

    def test_04_free_running_changes_all_stay(self):
        """CL-01: nothing arranged, both processes run as they come, 25 times,
        on a file that also holds a key and a removal to free."""
        wrong = []
        for number in range(25):
            kept, first, second = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
            if number % 2:
                self.seed([kept, first])
                jobs = ({'action': 'deactivate', 'key': first}, {'action': 'activate', 'key': second})
                expected = [kept, second]
            else:
                self.seed([kept])
                jobs = ({'action': 'activate', 'key': first}, {'action': 'activate', 'key': second})
                expected = [kept, first, second]
            results = self.pair(*jobs)
            self.assertEqual([result['ok'] for result in results], [True, True], results)
            stored, keys = self.on_disk()
            if sorted(keys) != sorted(expected) or stored.get('leaving'):
                wrong.append(number + 1)
            self.no_leftovers()
        # A third process, started after: the same file.
        sync, processes = self.start([{'action': 'read', 'name': 'a'}])
        fresh = self.results(sync, processes, names=('a',))[0]
        self.assertEqual(sorted(fresh['keys']), sorted(expected))
        print(f'RESULT free-running changes: 25 rounds, rounds with a change missing: {wrong}')
        self.assertEqual(wrong, [])

    def test_05_a_change_waits_for_the_lock_and_a_dead_holder_gives_it_back(self):
        """The lock between processes: held for the time of a read and a
        write. A change waits for it; held too long, the change is refused
        with a message and nothing is asked; a process that is killed while
        it holds the lock gives it back."""
        self.seed()
        lock = licence._lock_path(self.state)
        # Held by another process for two seconds: the change waits, then is made.
        sync, processes = self.start([{'action': 'hold', 'name': 'a', 'seconds': 2.0}])
        end = time.monotonic() + 30
        while not (sync / 'holding-a').exists():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)
        self.assertIsNone(licence.hold_file_lock(lock, 0.0))
        start = time.monotonic()
        entry = licence.activate('WAITED')
        waited = time.monotonic() - start
        self.assertEqual(self.results(sync, processes, names=('a',))[0], {'ok': True})
        self.assertEqual(self.on_disk()[1], ['WAITED'])
        self.assertTrue(entry['instance_id'])
        self.assertGreater(waited, 0.5)
        self.assertLess(waited, 9.0)
        # Held for longer than a change waits: refused, with the reason, nothing asked.
        sync, processes = self.start([{'action': 'hold', 'name': 'a', 'seconds': 60}])
        end = time.monotonic() + 30
        while not (sync / 'holding-a').exists():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)
        asked = []
        with patch.object(licence, '_FILE_LOCK_WAIT_S', 0.4), \
                patch.object(licence, '_post', lambda *args, **kwargs: asked.append(args) or accept(*args)):
            for call, code in ((lambda: licence.activate('REFUSED'), 'not_saved'),
                               (lambda: licence.deactivate('WAITED'), 'not_saved')):
                with self.assertRaises(licence.LicenceError) as caught:
                    call()
                self.assertEqual(caught.exception.code, code)
                self.assertIn('in use by another QGIS window', str(caught.exception))
        self.assertEqual(asked, [])
        self.assertEqual(self.on_disk()[1], ['WAITED'])
        # Reading never waits for the lock.
        start = time.monotonic()
        self.assertEqual([entry['key'] for entry in licence.licences()], ['WAITED'])
        self.assertTrue(licence.entitled('railway'))
        self.assertLess(time.monotonic() - start, 2.0)
        # The holder is killed: the system gives the lock back at once (a
        # lock left behind would refuse the change after its wait of 10 s).
        processes[0].kill()
        processes[0].wait(10)
        start = time.monotonic()
        self.assertIs(licence.deactivate('WAITED'), True)
        self.assertLess(time.monotonic() - start, 8.0)
        self.assertEqual(self.on_disk()[1], [])
        # A thread of this process holds it: another thread waits its turn too.
        order = []

        def hold():
            with licence._transaction():
                order.append('held')
                time.sleep(0.5)
                order.append('released')
        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        while not order:
            time.sleep(0.005)
        licence.activate('AFTER')
        order.append('activated')
        thread.join(5)
        self.assertEqual(order, ['held', 'released', 'activated'])

    # ------------------------------------------------------------------
    def moving(self, name, olds):
        """state_path() as for a user (no ALC_LICENCE_STATE), with the new
        folder and the old places inside this test's folder."""
        os.environ.pop('ALC_LICENCE_STATE', None)
        new = self.folder / name / 'LiDAR AI Classifier'
        stack = ExitStack()
        stack.enter_context(patch.object(licence, 'config_dir', return_value=new))
        stack.enter_context(patch.object(licence, '_old_state_paths', return_value=list(olds)))
        licence._LAST_READ.clear()
        return new / 'licence.json', stack

    def old_file(self, name, key):
        self.seed([key], label='QGIS old00001')
        old = self.folder / name / 'licence.json'
        old.parent.mkdir(parents=True)
        shutil.move(str(self.state), str(old))
        return old, old.read_text(encoding='utf-8')

    def test_06_a_move_that_stopped_half_way_is_done_again(self):
        """CL-08: the folder of the licence file exists and is empty (a first
        move that stopped), the old file is still at its old place: the key
        is found and moved. The end of a move is a mark in the folder, not
        the folder itself."""
        # Stopped before the copy: an empty folder, perhaps with a part of a file.
        for leftover in (False, True):
            with self.subTest(leftover=leftover):
                old, text = self.old_file(f'cache-{leftover}', 'OLD-KEY')
                new, stack = self.moving(f'config-{leftover}', [old])
                new.parent.mkdir(parents=True)
                part = new.parent / 'licence.json.0a1b2c3d.part'
                if leftover:
                    part.write_text(text[:40], encoding='utf-8')
                    os.utime(part, (time.time() - 3600, time.time() - 3600))
                with stack:
                    self.assertEqual([entry['key'] for entry in licence.licences()], ['OLD-KEY'])
                    self.assertTrue(licence.entitled('railway'))
                    self.assertEqual(new.read_text(encoding='utf-8'), text)
                    self.assertFalse(old.exists())
                    self.assertFalse(part.exists())
                    self.assertTrue((new.parent / 'licence.moved').is_file())
                    self.assertEqual(licence.state_path(), new)
        # Stopped after the copy, before the old file was removed.
        old, text = self.old_file('cache-copied', 'OLD-KEY')
        new, stack = self.moving('config-copied', [old])
        new.parent.mkdir(parents=True)
        new.write_text(text, encoding='utf-8')
        with stack:
            self.assertEqual([entry['key'] for entry in licence.licences()], ['OLD-KEY'])
            self.assertFalse(old.exists())
            self.assertTrue((new.parent / 'licence.moved').is_file())
            # A key removed on purpose never comes back from the old place.
            self.assertIs(licence.deactivate(), True)
            self.assertFalse(new.exists())
            old.write_text(text, encoding='utf-8')
            licence._LAST_READ.clear()
            self.assertEqual(licence.licences(), [])
            self.assertFalse(licence.entitled('railway'))
            self.assertTrue(old.exists())
        # Written at the new place first (no old file then): a file that turns
        # up at an old place later is not read.
        old = self.folder / 'cache-later' / 'licence.json'
        new, stack = self.moving('config-first', [old])
        with stack:
            self.assertEqual(licence.licences(), [])
            self.assertFalse(new.parent.exists())                 # nothing made for nothing
            licence.activate('NEW-KEY')
            self.assertTrue((new.parent / 'licence.moved').is_file())
            self.assertIs(licence.deactivate(), True)
            self.assertFalse(new.exists())
            self.old_file('cache-later', 'OLD-KEY')
            os.environ.pop('ALC_LICENCE_STATE', None)
            licence._LAST_READ.clear()
            self.assertEqual(licence.licences(), [])

    def test_07_two_processes_move_the_old_file_at_once(self):
        """CL-01 with the one-time move: QGIS 3 and QGIS 4 started together
        after the update. Both find the key, the file is moved once."""
        for number in range(10):
            key = uuid.uuid4().hex
            old, text = self.old_file(f'cache-{number}', key)
            new = self.folder / f'config-{number}' / 'LiDAR AI Classifier' / 'licence.json'
            if number % 2:
                new.parent.mkdir(parents=True)                    # a move that stopped before
            job = {'action': 'read', 'config_dir': str(new.parent), 'olds': [str(old)]}
            results = self.pair(dict(job), dict(job))
            self.assertEqual([result['ok'] for result in results], [True, True], results)
            self.assertEqual([result['keys'] for result in results], [[key], [key]])
            self.assertEqual(new.read_text(encoding='utf-8'), text)
            self.assertFalse(old.exists())
            self.assertTrue((new.parent / 'licence.moved').is_file())
            self.assertEqual([path.name for path in new.parent.glob('*.part')], [])
            os.environ['ALC_LICENCE_STATE'] = str(self.state)


if __name__ == '__main__':
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
