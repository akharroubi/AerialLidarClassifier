"""The ground of the height above ground in the panel task and in Processing.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
Stubbed inference, no GPU, no network, nothing of the user's touched.

- Processing gives a model that takes the height above ground one ground
  for the whole file when it tiles or streams it, as the panel does
  (prepare_ground, ground_builder, set_ground, clear_ground).
- The cost of the ground raster (it covers the bounding box of the file)
  is counted before the run: a warning with the figures when it is large,
  a clear refusal when it cannot fit; in the panel task and in Processing.
- The ground computation stops between its steps when the run is
  cancelled, and the progress moves while the ground of a streamed file is
  computed.
- The Processing help and the output-code label name Power lines.
- A streamed run drops the ground builder (and its rasters) once the ground
  is built: it is gone before the first tile is classified.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import tempfile  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from unittest.mock import patch  # noqa: E402

import laspy  # noqa: E402
import numpy as np  # noqa: E402
from qgis.core import QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback  # noqa: E402

tasks = base.tasks
processing = base.processing
memory = base.module('core.memory')
ground = base.module('core.ground')
streaming = base.module('workers.streaming_classifier')
MLS = base.MLS
GB = 1024 ** 3


class FakeBuilder:
    def __init__(self, lows):
        self.origin = np.floor(np.asarray(lows, dtype=np.float64))
        self.read = [0, 0]

    def add_lowest(self, xyz):
        self.read[0] += len(xyz)

    def close_lowest(self):
        pass

    def add_ground(self, xyz):
        self.read[1] += len(xyz)

    def finish(self):
        return 'the ground of the whole file'


class GroundStub(base.StubBackend):
    """A backend whose model takes the height above ground."""
    needs_ground = True

    def __init__(self, real_ground=False):
        super().__init__()
        self.smrf = {'cell': 1.0}
        self.calls = []
        self.ground = None
        self.real_ground = real_ground
        self.predicted_with_ground = []
        self.builders = []

    def prepare_ground(self, xyz):
        self.calls.append('prepare')
        if self.real_ground:
            ground.smrf((xyz - np.floor(xyz.min(axis=0))).astype(np.float32))
        self.ground = 'the ground of the whole file'

    def ground_builder(self, lows, highs):
        self.calls.append('builder')
        builder = FakeBuilder(lows)
        self.builders.append(builder)
        return builder

    def set_ground(self, model, origin):
        self.calls.append('set')
        self.ground = model

    def clear_ground(self):
        self.calls.append('clear')
        self.ground = None

    def predict(self, xyz, progress=None, cancel=None):
        self.predicted_with_ground.append(self.ground is not None)
        return base.predictions(xyz, progress, cancel)


class Feedback(QgsProcessingFeedback):
    def __init__(self, cancel_in_ground=False):
        super().__init__()
        self.warnings = []
        self.texts = []
        self.cancel_in_ground = cancel_in_ground

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(text)
        super().pushWarning(text)

    def setProgressText(self, text):  # noqa: N802
        self.texts.append(text)
        if self.cancel_in_ground and 'ground' in text and len(self.texts) > 3:
            self.cancel()
        super().setProgressText(text)


def write_cloud(path, xyz):
    header = laspy.LasHeader(point_format=3, version='1.2')
    header.scales = [.01, .01, .01]
    header.offsets = [500000., 5600000., 0.]
    cloud = laspy.LasData(header)
    cloud.points = laspy.ScaleAwarePointRecord.zeros(len(xyz), header=header)
    cloud.x, cloud.y, cloud.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cloud.write(path)


def corridor(box, seed=5):
    """A 30 m wide diagonal strip across a ``box`` metre square."""
    rng = np.random.default_rng(seed)
    n = int(box * 1.414 * 30 * 1.5)
    t, d = rng.uniform(0, 1, n), rng.uniform(-15, 15, n)
    z = 40 + rng.normal(0, 0.05, n)
    z[rng.uniform(0, 1, n) < 0.05] += 10
    return np.column_stack([500000 + t * box + d / 1.414, 5600000 + t * box - d / 1.414, z])


def two_corners(size):
    return np.array([[500000., 5600000., 10.], [500000. + size, 5600000. + size, 10.]])


class GroundChecks(unittest.TestCase):
    def processing_run(self, stack, backend, source, folder, tiled, streamed, feedback=None):
        algorithm = processing.ClassifyLidarAlgorithm()
        algorithm.initAlgorithm()
        base.MlsChecks.processing_patches(None, stack, backend)
        parameters = base.MlsChecks.processing_params(None, algorithm, source, folder, streamed)
        parameters[algorithm.TILE_ENABLED] = tiled
        return algorithm.processAlgorithm(parameters, QgsProcessingContext(), feedback or Feedback())

    # ---- Processing: one ground for the whole file (#20, #12) -------------
    def test_01_processing_tiled_run_computes_one_ground_for_the_file(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            backend = GroundStub()
            result = self.processing_run(stack, backend, source, folder, tiled=True, streamed=False)
            self.assertTrue(Path(result['OUTPUT_FILE']).is_file())
            print('    tiled calls:', backend.calls, 'predicts:', len(backend.predicted_with_ground))
            self.assertEqual(backend.calls, ['prepare', 'clear'])
            self.assertGreater(len(backend.predicted_with_ground), 1)       # several tiles
            self.assertTrue(all(backend.predicted_with_ground))

    def test_02_processing_streamed_run_computes_one_ground_for_the_file(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            backend = GroundStub()
            result = self.processing_run(stack, backend, source, folder, tiled=True, streamed=True)
            self.assertTrue(Path(result['OUTPUT_FILE']).is_file())
            print('    streamed calls:', backend.calls)
            self.assertEqual(backend.calls, ['builder', 'set', 'clear'])
            self.assertEqual(backend.builders[0].read, [27, 27])     # two reads of every point
            self.assertTrue(backend.predicted_with_ground and all(backend.predicted_with_ground))

    def test_03_models_without_the_ground_are_untouched(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            backend = GroundStub()
            backend.needs_ground = False
            self.processing_run(stack, backend, source, folder, tiled=True, streamed=True)
            self.assertEqual(backend.calls, ['clear'])

    # ---- the cost of the ground raster (#11) ------------------------------
    def test_04_processing_warns_with_the_figures_and_refuses_what_cannot_fit(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            stack.enter_context(patch.object(memory, 'available_memory_bytes', return_value=16 * GB))
            source = folder / 'corridor.las'
            write_cloud(source, two_corners(4000))                   # 16 M cells, 1.3 GB
            feedback = Feedback()
            self.processing_run(stack, GroundStub(), source, folder, tiled=False, streamed=False,
                                feedback=feedback)
            notes = [text for text in feedback.warnings if 'bounding box' in text]
            print('    warning:', notes[0] if notes else feedback.warnings)
            self.assertEqual(len(notes), 1)
            self.assertIn('4,000 m x 4,000 m', notes[0])
            self.assertIn('1.3 GB', notes[0])
            # A 30 km box: more than the ground filter handles; refused before any work.
            far = folder / 'far.las'
            write_cloud(far, two_corners(30000))
            backend = GroundStub()
            with self.assertRaisesRegex(QgsProcessingException, 'Not enough memory for the ground'):
                self.processing_run(stack, backend, far, folder, tiled=True, streamed=True)
            self.assertEqual(backend.loaded, [])
            self.assertFalse(list(folder.glob('far_processed*')))
            # The same file with a model that does not take the ground runs.
            backend = GroundStub()
            backend.needs_ground = False
            feedback = Feedback()
            self.processing_run(stack, backend, far, folder, tiled=False, streamed=False,
                                feedback=feedback)
            self.assertFalse([text for text in feedback.warnings if 'bounding box' in text])

    def test_05_panel_task_warns_and_refuses(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            stack.enter_context(patch.object(memory, 'available_memory_bytes', return_value=16 * GB))
            warnings = []
            stack.enter_context(patch.object(tasks, 'log_warning', warnings.append))
            source = folder / 'corridor.las'
            write_cloud(source, two_corners(4000))
            task = tasks.ClassificationTask([source], folder, '_out', MLS.id, 'cuda', 'classification',
                                            tile_enabled=True, units_override='metre')
            task._ground_cell = 1.0               # as set from a backend that takes the ground
            self.assertIn(task._plan(source, laspy), ('untiled', 'tiled', 'streaming'))
            notes = [text for text in warnings if 'bounding box' in text]
            self.assertEqual(len(notes), 1)
            self.assertIn('corridor.las: ', notes[0])
            self.assertIn('1.3 GB', task._ground_size)
            far = folder / 'far.las'
            write_cloud(far, two_corners(30000))
            with self.assertRaisesRegex(RuntimeError, 'Not enough memory for the ground of far.las'):
                task._plan(far, laspy)
            task._ground_cell = None              # a model without the ground
            task._plan(far, laspy)

    # ---- cancel and progress during the ground (#11) ----------------------
    def test_06_processing_cancel_stops_the_ground_computation(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            source = folder / 'corridor.las'
            write_cloud(source, corridor(400))
            backend = GroundStub(real_ground=True)
            asked = []
            real_smrf = ground.smrf

            def smrf(*args, **kwargs):
                asked.append('smrf')
                return real_smrf(*args, **kwargs)
            stack.enter_context(patch.object(ground, 'smrf', smrf))
            feedback = Feedback(cancel_in_ground=True)
            with self.assertRaisesRegex(QgsProcessingException, 'Cancelled'):
                self.processing_run(stack, backend, source, folder, tiled=True, streamed=False,
                                    feedback=feedback)
            self.assertEqual(asked, ['smrf'])
            self.assertEqual(backend.predicted_with_ground, [])       # no tile ran
            texts = [text for text in feedback.texts if 'ground' in text]
            print('    progress texts:', texts[:4], '...')
            self.assertGreater(len(texts), 3)

    def test_07_streamed_ground_reports_progress_and_stops_between_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'corridor.las'
            xyz = corridor(300)
            write_cloud(source, xyz)
            units = base.module('utils.las_units').resolve_units(laspy.read(source).header, 'metre')
            infos = []

            def builder():
                return ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0))
            seen = []
            model = streaming._ground_passes(source, builder(), 1000, laspy, lambda: False, units,
                                             infos.append, seen.append, span=(25.0, 40.0))
            self.assertIsNotNone(model)
            print(f'    progress: {len(seen)} updates from {seen[0]:.1f} to {seen[-1]:.1f}')
            self.assertEqual(seen, sorted(seen))
            self.assertGreaterEqual(seen[0], 25.0)
            self.assertEqual(seen[-1], 40.0)
            self.assertGreater(len(seen), 20)
            # Cancelled during the raster of the lowest returns: stops there.
            state = {'raster': False, 'asked': 0}

            def cancel():
                if state['raster']:
                    state['asked'] += 1
                return state['asked'] > 3

            def progress(value):
                state['raster'] = state['raster'] or 31.0 <= value < 32.5
            with self.assertRaises(InterruptedError):
                streaming._ground_passes(source, builder(), 1000, laspy, cancel, units,
                                         infos.append, progress, span=(25.0, 40.0))
            # Cancelled while reading: no ground.
            self.assertIsNone(streaming._ground_passes(source, builder(), 1000, laspy, lambda: True,
                                                       units, infos.append, None))

    # ---- the builder's rasters are released once the ground is built -----
    def test_09_streamed_run_drops_the_ground_builder_before_the_inference(self):
        import gc
        import weakref

        class RealGroundStub(GroundStub):
            """The real GroundBuilder; each tile notes whether it is still alive."""
            def __init__(self):
                super().__init__()
                self.builder_ref = None
                self.alive_in_predict = []

            def ground_builder(self, lows, highs):
                self.calls.append('builder')
                builder = ground.GroundBuilder(lows, highs, cell=1.0)
                self.builder_ref = weakref.ref(builder)
                return builder

            def predict(self, xyz, progress=None, cancel=None):
                gc.collect()
                self.alive_in_predict.append(self.builder_ref() is not None)
                return super().predict(xyz, progress, cancel)

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            source = folder / 'corridor.las'
            write_cloud(source, corridor(300))
            backend = RealGroundStub()
            result = self.processing_run(stack, backend, source, folder, tiled=True, streamed=True)
            self.assertTrue(Path(result['OUTPUT_FILE']).is_file())
            print(f'    builder alive in {sum(backend.alive_in_predict)} of '
                  f'{len(backend.alive_in_predict)} tile predictions')
            self.assertEqual(backend.calls, ['builder', 'set', 'clear'])
            self.assertTrue(backend.alive_in_predict)
            self.assertTrue(all(backend.predicted_with_ground))
            self.assertFalse(any(backend.alive_in_predict))

    # ---- a cloud narrower than one ground cell ----------------------------
    def test_10_strip_narrower_than_one_cell_runs_in_every_mode(self):
        """200 points on a flat strip 99 m by 0.4 m: a ground raster of one
        row. The plan accepts it; the real ground must be computed in one
        piece, in tiles and streamed (1.3.5 stopped on numpy's gradient)."""
        class RealGround(GroundStub):
            def __init__(self):
                super().__init__(real_ground=True)
                self.shapes = []
                self.heights = []

            def prepare_ground(self, xyz):
                self.calls.append('prepare')
                origin = np.floor(xyz.min(axis=0))
                model = ground.smrf((xyz - origin).astype(np.float32))[2]
                self.set_ground(model, origin)

            def ground_builder(self, lows, highs):
                self.calls.append('builder')
                return ground.GroundBuilder(lows, highs, cell=1.0)

            def set_ground(self, model, origin):
                self.calls.append('set')
                self.ground = (model, np.asarray(origin, dtype=np.float64))
                self.shapes.append(model.dem.shape)

            def predict(self, xyz, progress=None, cancel=None):
                if self.ground is None:          # one piece: the ground of the call
                    origin = np.floor(xyz.min(axis=0))
                    local = (xyz - origin).astype(np.float32)
                    model = ground.smrf(local)[2]
                    self.shapes.append(model.dem.shape)
                else:
                    model, origin = self.ground
                    local = (xyz - origin).astype(np.float32)
                self.heights.append(model.hag(local))
                return base.predictions(xyz, progress, cancel)

        x, y = np.meshgrid(np.arange(100) + .1, [.1, .5])
        xyz = np.column_stack([500000 + x.ravel(), 5600000 + y.ravel(), np.full(x.size, 10.)])
        cells = memory.ground_raster_cells(*xyz.min(axis=0)[:2], *xyz.max(axis=0)[:2])
        self.assertEqual(cells, 100)
        for tiled, streamed in ((False, False), (True, False), (True, True)):
            with self.subTest(tiled=tiled, streamed=streamed), \
                    tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                folder = Path(folder)
                source = folder / 'strip.las'
                write_cloud(source, xyz)
                backend = RealGround()
                result = self.processing_run(stack, backend, source, folder, tiled, streamed)
                written = laspy.read(result['OUTPUT_FILE'])
                self.assertEqual(len(written.points), 200)
                self.assertTrue(backend.shapes and all(shape == (1, 100) for shape in backend.shapes),
                                backend.shapes)
                heights = np.concatenate(backend.heights)
                print(f'    tiled={tiled} streamed={streamed}: ground raster {backend.shapes[0]}, '
                      f'{len(backend.heights)} prediction(s), heights within '
                      f'{float(np.abs(heights).max()):.2e} m of the ground')
                self.assertLess(float(np.abs(heights).max()), 1e-4)

    # ---- help names Power lines (#13, #40) --------------------------------
    def test_08_processing_help_names_power_lines(self):
        for algorithm in (processing.ClassifyLidarAlgorithm(), processing.ClassifyPointCloudAlgorithm()):
            algorithm.initAlgorithm()
            label = algorithm.parameterDefinition('OUTPUT_CODES_JSON').description()
            self.assertIn('Power lines', label)
            help_text = algorithm.shortHelpString()
            self.assertIn('1-6 for Power lines', help_text)
            self.assertIn('Mobile Mapping, Railway and Power lines models', help_text)
            self.assertIn('Mobile Mapping, Railway and Power lines output codes', help_text)
            self.assertNotIn('—', help_text)


if __name__ == '__main__':
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
