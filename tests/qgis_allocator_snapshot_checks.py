"""A run applies the GPU memory allocator chosen when it was created.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).

The allocator choice is saved the moment it changes in the panel, and the
model of a run can be loaded much later: the run waits for another one
(one classification at a time in a QGIS session), or downloads its weights
first. The run must then apply the choice of its start, in the panel's
task and in Processing.

The real task and the real Processing algorithm run here; the weights
download is a stand-in that changes the setting while it "downloads", the
queue is the real run lock held by the test, and the backend is a stand-in
that applies the allocator at load the way the LitePT-L backend does
(the real ``configure_cuda_allocator``, on a stand-in for torch that
records what is applied). No GPU, no network, and never the user's QGIS
settings (a stand-in holds the setting).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from unittest.mock import patch  # noqa: E402

from qgis.core import (  # noqa: E402
    QgsApplication, QgsProcessingAlgRunnerTask, QgsProcessingContext, QgsProcessingFeedback,
)

app = base.app
module = base.module
tasks = base.tasks
processing = base.processing
manager_module = base.manager_module
allocator = module('core.cuda_allocator')
run_lock = module('core.run_lock')
KEY = f'{base.config.SETTINGS_PREFIX}/{allocator.SETTING_NAME}'


class Settings:
    """Stands in for QgsSettings where the allocator reads its setting."""
    store = {}

    def value(self, key, default=None, **kwargs):
        return self.store.get(key, default)

    def setValue(self, key, value):  # noqa: N802
        self.store[key] = value

    def remove(self, key):
        self.store.pop(key, None)


class RecordingTorch:
    """What the allocator needs of torch: the setter, and a probe allocation."""
    uint8 = 'uint8'

    def __init__(self):
        self.calls = []
        self._C = types.SimpleNamespace(_accelerator_setAllocatorSettings=self.calls.append)

    def empty(self, *args, **kwargs):
        return object()


class AllocatorBackend(base.StubBackend):
    """A backend that applies the allocator when it is loaded, as the LitePT-L
    backend does: the mode of its run when it was given one, the user's
    preference of that moment otherwise."""

    def __init__(self):
        super().__init__()
        self.allocator_mode = None
        self.torch = RecordingTorch()
        self.applied = []
        self.messages = []

    def load(self, device):
        super().load(device)
        self.applied.append(allocator.configure_cuda_allocator(
            self.torch, self.messages.append, mode=self.allocator_mode))


def wait_for(condition, seconds=30.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not condition():
        app.processEvents()
        time.sleep(0.01)
    return condition()


class AllocatorCase(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='alc_allocator_'))
        self.source = self.folder / 'input.las'
        base.make_source(self.source)
        Settings.store = {KEY: 'standard'}
        self.stack = ExitStack()
        self.stack.enter_context(patch('qgis.core.QgsSettings', Settings))
        self.stack.enter_context(patch.dict(os.environ))
        for name in (allocator.ENV_OVERRIDE, 'PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'):
            os.environ.pop(name, None)
        self.stack.enter_context(patch.object(allocator, '_PLATFORM_UNSUPPORTED', False))
        self.stack.enter_context(patch.dict(allocator._active))
        self.backend = AllocatorBackend()
        self.held = False

    def tearDown(self):
        self.release()
        self.stack.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    # ---- the two ways a run waits ---------------------------------------
    def hold(self):
        """Another classification is running: the run lock is taken."""
        self.assertTrue(run_lock._RUN_LOCK.acquire(timeout=10))
        self.held = True

    def release(self):
        if self.held:
            self.held = False
            run_lock._RUN_LOCK.release()

    def download(self, *args, **kwargs):
        """The stand-in for the weights download: while it lasts, the user
        changes the allocator in the panel."""
        self.assertEqual(self.backend.loaded, [])
        Settings.store[KEY] = 'expandable'
        return True, ''

    def patches(self, downloading):
        stack = self.stack
        stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available',
                                         return_value=not downloading))
        stack.enter_context(patch.object(manager_module.ModelManager, 'ensure_available',
                                         self.download))
        stack.enter_context(patch.object(manager_module.ModelManager, 'get_model_path',
                                         return_value=Path('unused.pt')))

    def assert_applied(self, mode):
        setting = {'standard': 'expandable_segments:False', 'expandable': 'expandable_segments:True'}
        self.assertEqual(self.backend.applied, [mode])
        self.assertEqual(self.backend.torch.calls, [setting[mode]])
        self.assertEqual(len(self.backend.messages), 1)
        self.assertTrue(self.backend.messages[0].startswith('CUDA memory: '))
        self.assertIn('(plugin setting)', self.backend.messages[0])


class PanelTaskKeepsItsAllocator(AllocatorCase):
    """The task the panel starts (workers.classifier_task.ClassificationTask)."""

    def task(self, **kwargs):
        return tasks.ClassificationTask([self.source], self.folder, '_out', base.MLS.id, 'cuda',
                                        'classification', units_override='metre', **kwargs)

    def task_patches(self, downloading):
        self.patches(downloading)
        self.stack.enter_context(patch.object(tasks, '_get_torch'))
        self.stack.enter_context(patch.object(tasks, 'create_backend', return_value=self.backend))

    def test_a_run_that_downloads_its_weights_applies_the_choice_of_its_start(self):
        self.task_patches(downloading=True)
        task = self.task(allocator_mode=allocator.preferred_mode())
        self.assertEqual(task.allocator_mode, 'standard')
        self.assertTrue(task.run(), task.error_message)
        self.assertEqual(Settings.store[KEY], 'expandable')       # changed during the download
        self.assertEqual(self.backend.allocator_mode, 'standard')
        self.assert_applied('standard')
        self.assertTrue((self.folder / 'input_out.las').exists())

    def test_a_run_that_waits_for_another_applies_the_choice_of_its_start(self):
        self.task_patches(downloading=False)
        task = self.task(allocator_mode=allocator.preferred_mode())
        self.hold()
        results = []
        worker = threading.Thread(target=lambda: results.append(task.run()), daemon=True)
        worker.start()
        time.sleep(0.8)
        self.assertTrue(worker.is_alive())                        # waiting for the other run
        self.assertEqual(self.backend.loaded, [])
        Settings.store[KEY] = 'expandable'
        self.release()
        worker.join(60)
        self.assertEqual(results, [True], task.error_message)
        self.assert_applied('standard')

    def test_the_override_of_the_environment_is_part_of_the_choice(self):
        """ALC's environment variable for the allocator wins over the setting,
        as it always did; a run takes it with the rest of its choice."""
        self.task_patches(downloading=False)
        os.environ[allocator.ENV_OVERRIDE] = 'expandable'
        task = self.task(allocator_mode=allocator.preferred_mode('standard'))
        self.assertEqual(task.allocator_mode, 'expandable')
        os.environ.pop(allocator.ENV_OVERRIDE)                    # gone by the time the model loads
        self.assertEqual(allocator.preferred_mode(), 'standard')
        self.assertTrue(task.run(), task.error_message)
        self.assert_applied('expandable')

    def test_a_task_given_no_choice_reads_the_setting_when_its_model_loads(self):
        """As every caller before: no mode given, the preference of the
        moment of the load is applied."""
        self.task_patches(downloading=True)
        task = self.task()
        self.assertIsNone(task.allocator_mode)
        self.assertTrue(task.run(), task.error_message)
        self.assertIsNone(self.backend.allocator_mode)
        self.assert_applied('expandable')

    def test_a_backend_without_an_allocator_is_left_alone(self):
        self.task_patches(downloading=False)
        plain = base.StubBackend()
        with patch.object(tasks, 'create_backend', return_value=plain):
            self.assertTrue(self.task(allocator_mode='standard').run())
        self.assertFalse(hasattr(plain, 'allocator_mode'))
        self.assertEqual(plain.loaded, ['cuda'])


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.errors = []

    def reportError(self, error, fatalError=False):  # noqa: N802,N803
        self.errors.append(str(error))
        super().reportError(error, fatalError)


class ProcessingKeepsItsAllocator(AllocatorCase):
    """The Processing algorithm (toolbox, models, scripts, qgis_process)."""

    def setUp(self):
        super().setUp()
        self.algorithm = processing.ClassifyLidarAlgorithm()
        self.algorithm.initAlgorithm()
        self.parameters = base.MlsChecks.processing_params(None, self.algorithm, self.source, self.folder)
        self.feedback = Feedback()
        self.context = QgsProcessingContext()

    def processing_patches(self, downloading):
        base.MlsChecks.processing_patches(None, self.stack, self.backend)
        self.patches(downloading)

    def test_a_prepared_run_that_downloads_its_weights_applies_the_choice_of_its_start(self):
        """QgsProcessingAlgorithm.run: a copy of the algorithm is prepared,
        then processed. The choice is taken at the preparation."""
        self.processing_patches(downloading=True)
        results, ok = self.algorithm.run(self.parameters, self.context, self.feedback)
        self.assertTrue(ok, self.feedback.errors)
        self.assertEqual(Settings.store[KEY], 'expandable')
        self.assert_applied('standard')
        self.assertTrue(Path(results[self.algorithm.OUTPUT_FILE]).exists())

    def test_a_queued_run_applies_the_choice_of_its_creation(self):
        """The task of the Processing toolbox: prepared when it is created (in
        the QGIS window), run later by the task manager, here behind another
        classification. The setting changes while it waits."""
        self.processing_patches(downloading=False)
        task = QgsProcessingAlgRunnerTask(self.algorithm, self.parameters, self.context, self.feedback)
        done = []
        task.executed.connect(lambda ok, results: done.append((ok, results)))
        self.hold()
        self.assertTrue(QgsApplication.taskManager().addTask(task))
        self.assertFalse(wait_for(lambda: bool(done), 1.0))       # waiting for the other run
        self.assertEqual(self.backend.loaded, [])
        Settings.store[KEY] = 'expandable'
        self.release()
        self.assertTrue(wait_for(lambda: bool(done), 60))
        self.assertTrue(done[0][0], self.feedback.errors)
        self.assert_applied('standard')

    def test_a_direct_call_takes_the_choice_before_it_waits(self):
        """processAlgorithm called without its preparation step (a script):
        the choice is taken on entry, before the wait for another run."""
        self.processing_patches(downloading=False)
        self.hold()
        results = []
        worker = threading.Thread(target=lambda: results.append(self.algorithm.processAlgorithm(
            self.parameters, QgsProcessingContext(), self.feedback)), daemon=True)
        worker.start()
        time.sleep(0.8)
        self.assertTrue(worker.is_alive())
        Settings.store[KEY] = 'expandable'
        self.release()
        worker.join(60)
        self.assertEqual(len(results), 1, self.feedback.errors)
        self.assert_applied('standard')

    def test_each_run_takes_the_choice_of_its_own_start(self):
        """Two runs of the same algorithm object: the second one, started
        after the setting changed, applies the new value."""
        self.processing_patches(downloading=False)
        results, ok = self.algorithm.run(self.parameters, self.context, self.feedback)
        self.assertTrue(ok, self.feedback.errors)
        self.assert_applied('standard')
        Settings.store[KEY] = 'expandable'
        self.backend = AllocatorBackend()
        with patch.object(base.backends, 'create_backend', return_value=self.backend):
            parameters = dict(self.parameters)
            parameters[self.algorithm.SUFFIX] = '_second'
            results, ok = self.algorithm.run(parameters, QgsProcessingContext(), self.feedback)
        self.assertTrue(ok, self.feedback.errors)
        self.assert_applied('expandable')


if __name__ == '__main__':
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
