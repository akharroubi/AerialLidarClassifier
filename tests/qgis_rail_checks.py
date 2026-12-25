"""v1.3 integration checks of the Railway model with real QGIS/Qt and LAS I/O.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
Inference is stubbed (real CUDA inference: test_litept_rail_backend.py and
qgis_rail_gpu.py). No network, GPU, installed plugin or user settings needed.
Shares the synthetic source file and Processing patches of qgis_mls_checks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import json  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from unittest.mock import patch  # noqa: E402

import laspy  # noqa: E402
import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402
from qgis.core import (  # noqa: E402
    QgsPointCloudLayer, QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback,
)

app = base.app
module = base.module
registry = base.registry
tasks = base.tasks
mapping = base.mapping
processing = base.processing
manager_module = base.manager_module
config = base.config
RAIL = registry.get_model('litept_l_rail_5cm')
MLS = base.MLS
DEFAULT_CODES = [2, 10, 15, 14, 5, 64, 1]
# What the pages of the two licences start with (each model has its own page).
ACCESS_URL = 'https://buy.polar.sh/polar_cl_'


def unlock_railway(stack):
    """Lift the lock for one test: the railway path itself must keep working
    (for the holders of a licence), independently of the gate."""
    unlocked = tuple(replace(c, access='') if c.id == 'railway' else c for c in registry.CLASSIFIERS)
    stack.enter_context(patch.object(registry, 'CLASSIFIERS', unlocked))
    stack.enter_context(patch.object(processing, 'CLASSIFIERS', unlocked))


def rail_predictions(xyz, progress=None, cancel=None):
    if progress is not None:
        progress(80.)
    return ((np.rint(xyz[:, 0]).astype(np.int64) - 500000) % 7 + 1).astype(np.int32)


class RecordingFeedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.messages = []

    def pushInfo(self, info):  # noqa: N802
        self.messages.append(info)
        super().pushInfo(info)


class RailStubBackend(base.StubBackend):
    def predict(self, xyz, progress=None, cancel=None):
        return rail_predictions(xyz, progress, cancel)


def expected_codes(overrides=None):
    codes = list(DEFAULT_CODES)
    for class_id, code in (overrides or {}).items():
        codes[class_id - 1] = code
    # make_source writes 27 points with x = 0..26 m.
    return np.array([codes[i % 7] for i in range(27)], dtype=np.uint8)


class RailChecks(unittest.TestCase):
    assert_preserved = base.MlsChecks.assert_preserved

    def assert_metadata(self, cloud, field, codes):
        records = [v for v in cloud.vlrs if v.user_id == 'AerialLiDAR' and v.record_id == 1]
        self.assertEqual(len(records), 1)
        data = json.loads(records[0].record_data_bytes().decode('utf8'))
        self.assertEqual(data['model'], 'railway')
        self.assertEqual(data['model'], RAIL.public_id)
        self.assertEqual(data['weights_sha256'], RAIL.weights_sha256)
        self.assertEqual(data['field'], field)
        self.assertEqual(data['encoding'], 'ASPRS')
        self.assertEqual(sorted(data['classes']), [str(i) for i in range(1, 8)])
        for class_id, code in codes.items():
            self.assertEqual(data['classes'][str(class_id)]['asprs'], code)
        self.assertEqual(data['classes']['2']['name'], 'Rail')

    def test_registry_order_processing_enum_and_flags(self):
        # The legacy MODEL parameter stores an engine index: the first three never move.
        self.assertEqual([s.id for s in registry.MODELS],
                         ['litept_l_dales_10cm', 'segformer3d_urbanfiltering', MLS.id, RAIL.id,
                          'litept_l_power_20cm'])
        self.assertEqual([c.id for c in registry.CLASSIFIERS],
                         ['airborne', 'mobile_mapping', 'railway', 'power_lines'])
        self.assertEqual([c.display_name for c in registry.CLASSIFIERS],
                         ['Airborne classifier', 'Mobile mapping classifier', 'Railway classifier',
                          'Power lines classifier'])
        # 1.3.4: both are listed and locked; the free ones are untouched.
        self.assertEqual([c.locked for c in registry.CLASSIFIERS], [False, False, True, True])
        self.assertTrue(registry.model_locked(RAIL.id))
        self.assertFalse(registry.model_locked(MLS.id))
        self.assertEqual(registry.AIRBORNE.engines,
                         (registry.LITEPT_L_DALES, registry.SEGFORMER3D_URBANFILTERING))
        self.assertEqual(registry.RAILWAY.engines, (RAIL,))
        algorithm = processing.ClassifyPointCloudAlgorithm()
        algorithm.initAlgorithm()
        self.assertEqual(algorithm.name(), 'classify_point_cloud')
        classifier = algorithm.parameterDefinition('CLASSIFIER')
        self.assertEqual(classifier.options(), [c.list_label for c in registry.CLASSIFIERS])
        self.assertEqual(classifier.options()[2:], ['Railway classifier (members only)',
                                                   'Power lines classifier (members only)'])
        self.assertEqual(classifier.defaultValue(), 0)
        self.assertIsNone(algorithm.parameterDefinition('MODEL'))
        self.assertFalse(algorithm.flags() & processing._ALG_DEPRECATED)
        self.assertEqual([mapping.supports_output_codes(s) for s in registry.MODELS],
                         [False, False, True, True, True])
        self.assertIn('Railway classifier', algorithm.shortHelpString())
        self.assertIn('Power lines classifier', algorithm.shortHelpString())
        self.assertIn(ACCESS_URL, algorithm.shortHelpString())
        self.assertIn('Locked on this computer', algorithm.shortHelpString())
        self.assertIn(registry.RAILWAY.access_url, algorithm.shortHelpString())
        self.assertIn(registry.POWER_LINES.access_url, algorithm.shortHelpString())
        self.assertNotIn('Cohort', algorithm.shortHelpString())
        self.assertIn('Rail 10', algorithm.shortHelpString())
        self.assertIn('its standard engine', algorithm.shortHelpString())
        # The works the plugin builds on are credited at the end of both helps, and
        # named nowhere before.
        credits = module('core.credits')
        for help_text in (algorithm.shortHelpString(), processing.ClassifyLidarAlgorithm().shortHelpString()):
            before, heading, after = help_text.partition('<h4>Credits</h4>')
            self.assertTrue(heading)
            self.assertIn(credits.credits_html(), after)
            for word in ('LitePT', 'SegFormer', 'TreeAIBox', 'ransformer'):
                self.assertNotIn(word, before)
        about = module('dialogs.about_dialog').AboutDialog(None)
        try:
            shown = [block.text() for block in about.credit_blocks]
            self.assertEqual(len(shown), len(credits.CREDITS))
            for (title, credit, url), text in zip(credits.CREDITS, shown):
                self.assertIn(title, text)
                self.assertIn(credit, text)
                self.assertIn(url, text)
        finally:
            about.close()
            about.deleteLater()
        self.assertIn('aeriallidar:classify_lidar', algorithm.shortHelpString())
        # The 1.0-1.2 algorithm keeps its id and its visible MODEL parameter,
        # flagged deprecated so the Toolbox lists only the classifier one.
        legacy_alg = processing.ClassifyLidarAlgorithm()
        legacy_alg.initAlgorithm()
        self.assertEqual(legacy_alg.name(), 'classify_lidar')
        self.assertTrue(legacy_alg.flags() & processing._ALG_DEPRECATED)
        self.assertIsNone(legacy_alg.parameterDefinition('CLASSIFIER'))
        legacy = legacy_alg.parameterDefinition('MODEL')
        self.assertEqual(legacy.options(), [s.display_name for s in registry.MODELS])
        self.assertEqual(legacy.defaultValue(), 0)
        self.assertFalse(legacy.flags() & processing._FLAG_ADVANCED)
        self.assertIn('3 Railway model', legacy_alg.shortHelpString())
        self.assertEqual(legacy.options(), ['Airborne (NVIDIA GPU engine)', 'Airborne (standard engine)',
                                            'Mobile mapping model', 'Railway model',
                                            'Power lines model'])
        self.assertIn('aeriallidar:classify_point_cloud', legacy_alg.shortHelpString())
        # Both share every other parameter, in the same order.
        names = [d.name() for d in algorithm.parameterDefinitions()]
        legacy_names = [d.name() for d in legacy_alg.parameterDefinitions()]
        self.assertEqual(names[0], 'INPUT')
        self.assertEqual(names[1:2] + legacy_names[1:2], ['CLASSIFIER', 'MODEL'])
        self.assertEqual(names[2:], legacy_names[2:])
        provider = module('processing.provider').AerialLidarProvider()
        from qgis.core import QgsApplication
        registry_ = QgsApplication.processingRegistry()
        if registry_.providerById(provider.id()) is None:
            registry_.addProvider(provider)
        self.assertIsNotNone(registry_.algorithmById('aeriallidar:classify_point_cloud'))
        self.assertIsNotNone(registry_.algorithmById('aeriallidar:classify_lidar'))

    def test_default_codes_are_asprs_where_a_class_exists(self):
        codes = {i: c.asprs_code for i, c in RAIL.class_mapping.items()}
        self.assertEqual(codes, {1: 2, 2: 10, 3: 15, 4: 14, 5: 5, 6: 64, 7: 1})
        meanings = [mapping.asprs_code_name(c) for c in codes.values()]
        self.assertEqual(meanings, ['Ground', 'Rail', 'Transmission tower', 'Wire conductor (phase)',
                                    'High vegetation', 'User definable', 'Unclassified'])
        # The only user-defined default is the lowest user-definable code.
        self.assertEqual([c for c in codes.values() if c >= 64], [64])

    def test_task_modes_default_and_custom_codes_preserve_attributes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            original = base.make_source(source)
            source_bytes = source.read_bytes()
            for overrides in (None, {2: 200, 6: 17, 7: 0}):
                for mode in ('memory', 'tiled', 'streaming'):
                    with self.subTest(mode=mode, overrides=overrides):
                        output = folder / f"{mode}_{'custom' if overrides else 'default'}.laz"
                        task = tasks.ClassificationTask(
                            [source], folder, '_out', RAIL.id, 'cuda', 'classification',
                            tile_enabled=mode != 'memory', tile_auto=False, tile_size_m=10,
                            tile_buffer_m=1, tile_streaming=mode == 'streaming',
                            units_override='metre', output_codes=overrides)
                        task._process_one(source, output, rail_predictions, laspy, 0, 100)
                        result = laspy.read(output)
                        # 64 and 200 exceed the 5-bit legacy range: LAS 1.4 upgrade.
                        self.assertEqual(result.point_format.id, 7)
                        self.assertEqual(str(result.header.version), '1.4')
                        np.testing.assert_array_equal(result.classification, expected_codes(overrides))
                        self.assertEqual(list(result.point_format.extra_dimension_names), ['precise'])
                        self.assert_preserved(original, result)
                        written = {i + 1: c for i, c in enumerate(DEFAULT_CODES)}
                        written.update(overrides or {})
                        self.assert_metadata(result, 'classification', written)
                        self.assertEqual(source.read_bytes(), source_bytes)
        self.assertEqual(RAIL.class_mapping[6].asprs_code, 64)

    def test_legacy_file_stays_legacy_when_codes_fit_five_bits(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            original = base.make_source(source, extras=False)
            output = folder / 'small_codes.las'
            task = tasks.ClassificationTask([source], folder, '_out', RAIL.id, 'cuda',
                                            'classification', units_override='metre',
                                            output_codes={6: 20})
            task._process_one(source, output, rail_predictions, laspy, 0, 100)
            result = laspy.read(output)
            self.assertEqual(result.point_format.id, 3)
            np.testing.assert_array_equal(result.classification, expected_codes({6: 20}))
            self.assert_preserved(original, result)

    def test_rail_refuses_extra_class_field_without_writing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            original_bytes = source.read_bytes()
            for stream in (False, True):
                with self.assertRaisesRegex(ValueError, 'The Railway model writes.*classification'):
                    tasks.ClassificationTask([source], folder, '_raw', RAIL.id, 'cuda', 'rail_ids',
                        tile_enabled=stream, tile_auto=False, tile_size_m=10, tile_buffer_m=0,
                        tile_streaming=stream, units_override='metre')
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual(list(folder.iterdir()), [source])

    def test_outputs_open_in_qgis_without_new_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            original = base.make_source(source, extras=False)
            for stream in (False, True):
                for extension in ('.las', '.laz'):
                    with self.subTest(stream=stream, extension=extension):
                        output = folder / (('stream' if stream else 'memory') + extension)
                        task = tasks.ClassificationTask([source], folder, '_out', RAIL.id, 'cuda',
                            'classification', tile_enabled=stream, tile_auto=False, tile_size_m=10,
                            tile_buffer_m=0, tile_streaming=stream, units_override='metre')
                        task._process_one(source, output, rail_predictions, laspy, 0, 100)
                        written = laspy.read(output)
                        self.assertEqual(list(written.point_format.extra_dimension_names), [])
                        self.assert_preserved(original, written)
                        options = QgsPointCloudLayer.LayerOptions()
                        options.skipIndexGeneration = True
                        options.skipStatisticsCalculation = True
                        options.skipCrsValidation = True
                        layer = QgsPointCloudLayer(str(output), output.stem, 'pdal', options)
                        self.assertTrue(layer.isValid(), layer.error().message())
                        self.assertEqual(layer.dataProvider().pointCount(), 27)

    def test_classified_style_lists_every_rail_class(self):
        helpers = module('utils.helpers')
        categories = helpers._point_cloud_categories(RAIL.class_mapping)
        self.assertEqual([c.value() for c in categories], [1, 2, 5, 10, 14, 15, 64])
        labels = {c.value(): c.label() for c in categories}
        self.assertEqual(labels[10], 'Rail')
        self.assertEqual(labels[64], 'Fence')
        merged = mapping.output_model_spec(RAIL, {3: 14})
        labels = {c.value(): c.label() for c in helpers._point_cloud_categories(merged.class_mapping)}
        self.assertEqual(labels[14], 'Pole / Wire')

    def processing_params(self, algorithm, source, folder, stream=False, codes='{"2":200,"6":17}'):
        params = base.MlsChecks.processing_params(self, algorithm, source, folder, stream)
        del params['MODEL']
        params['CLASSIFIER'] = 2
        params[algorithm.OUTPUT_CODES_JSON] = codes
        return params

    def test_processing_railway_classifier_parses_codes_and_writes_classification(self):
        algorithm = processing.ClassifyPointCloudAlgorithm()
        algorithm.initAlgorithm()
        for stream, codes, overrides in ((False, '{"2":200,"6":17}', {2: 200, 6: 17}),
                                         (True, '', None)):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as folder, \
                    ExitStack() as stack:
                folder = Path(folder)
                source = folder / 'input.las'
                original = base.make_source(source)
                backend = RailStubBackend()
                factory = base.MlsChecks.processing_patches(self, stack, backend)
                unlock_railway(stack)
                feedback = RecordingFeedback()
                result = algorithm.processAlgorithm(
                    self.processing_params(algorithm, source, folder, stream, codes),
                    QgsProcessingContext(), feedback)
                written = laspy.read(result[algorithm.OUTPUT_FILE])
                self.assertEqual(factory.call_args.args[0].id, RAIL.id)
                self.assertEqual(backend.loaded, ['cuda'])
                self.assertEqual(backend.unloaded, 1)
                np.testing.assert_array_equal(written.classification, expected_codes(overrides))
                self.assert_preserved(original, written)
                expected = {i + 1: c for i, c in enumerate(DEFAULT_CODES)}
                expected.update(overrides or {})
                self.assert_metadata(written, 'classification', expected)
                self.assertTrue(any(m.startswith('Output codes of the Railway model:')
                                    for m in feedback.messages), feedback.messages)

    def test_processing_rejects_bad_codes_field_and_cpu_before_inference(self):
        algorithm = processing.ClassifyPointCloudAlgorithm()
        algorithm.initAlgorithm()
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            source = Path(folder) / 'input.las'
            base.make_source(source)
            factory = base.MlsChecks.processing_patches(self, stack, RailStubBackend())
            unlock_railway(stack)
            parameters = self.processing_params(algorithm, source, folder)
            # ID 8 exists for Mobile Mapping but not for Railway.
            for invalid in ('{"8":3}', '{"9":1}', '{"6":256}', '{"0":3}', '{"6":true}', '{broken}'):
                with self.subTest(value=invalid), self.assertRaises(QgsProcessingException):
                    parameters[algorithm.OUTPUT_CODES_JSON] = invalid
                    algorithm.processAlgorithm(parameters, QgsProcessingContext(), QgsProcessingFeedback())
            parameters[algorithm.OUTPUT_CODES_JSON] = ''
            parameters[algorithm.FIELD_NAME] = 'rail_extra'
            with self.assertRaisesRegex(QgsProcessingException, 'classification'):
                algorithm.processAlgorithm(parameters, QgsProcessingContext(), QgsProcessingFeedback())
            factory.assert_not_called()
            self.assertFalse((Path(folder) / 'input_processed.las').exists())
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            source = Path(folder) / 'input.las'
            base.make_source(source)
            factory = base.MlsChecks.processing_patches(self, stack, RailStubBackend(), cuda=False)
            unlock_railway(stack)
            parameters = self.processing_params(algorithm, source, folder)
            parameters[algorithm.DEVICE] = 0
            with self.assertRaisesRegex(QgsProcessingException, 'Railway'):
                algorithm.processAlgorithm(parameters, QgsProcessingContext(), QgsProcessingFeedback())
            factory.assert_not_called()

    def run_processing(self, parameters, cuda=True, litept_ready=True, legacy=False, context=None):
        """Processing run with stubbed inference; returns (engine id, warnings, infos)."""
        algorithm = (processing.ClassifyLidarAlgorithm() if legacy
                     else processing.ClassifyPointCloudAlgorithm())
        algorithm.initAlgorithm()
        readiness = module('utils.backend_readiness')
        with ExitStack() as stack:
            backend = RailStubBackend()
            factory = base.MlsChecks.processing_patches(self, stack, backend, cuda=cuda)
            stack.enter_context(patch.object(readiness, 'litept_dependency_status',
                                             return_value=(litept_ready, '' if litept_ready else 'spconv missing')))
            warnings = []

            class Feedback(RecordingFeedback):
                def pushWarning(self, warning):  # noqa: N802
                    warnings.append(warning)
                    super().pushWarning(warning)

            feedback = Feedback()
            algorithm.processAlgorithm(parameters, context or QgsProcessingContext(), feedback)
            return factory.call_args.args[0].id, warnings, feedback.messages

    def test_processing_airborne_engine_selection_and_legacy_model_indexes(self):
        algorithm = processing.ClassifyPointCloudAlgorithm()
        algorithm.initAlgorithm()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'input.las'
            base.make_source(source)
            base_params = self.processing_params(algorithm, source, folder, codes='')
            airborne = dict(base_params, **{'CLASSIFIER': 0, algorithm.FIELD_NAME: 'classification'})
            # CUDA and LitePT ready: LitePT-L Airborne, nothing to explain.
            engine, warnings, _ = self.run_processing(airborne)
            self.assertEqual(engine, 'litept_l_dales_10cm')
            self.assertFalse([w for w in warnings if 'ran instead' in w or 'Using its' in w], warnings)
            # Dependencies missing on a CUDA machine: SegFormer 3D, with the reason.
            engine, warnings, _ = self.run_processing(airborne, litept_ready=False)
            self.assertEqual(engine, 'segformer3d_urbanfiltering')
            self.assertTrue(any('spconv missing' in w and 'Using its standard engine' in w
                                for w in warnings), warnings)
            # Explicit CPU device: SegFormer 3D on the CPU.
            engine, warnings, _ = self.run_processing(dict(airborne, **{algorithm.DEVICE: 2}))
            self.assertEqual(engine, 'segformer3d_urbanfiltering')
            self.assertTrue(any("does not run on 'cpu'" in w for w in warnings), warnings)
            # Auto device without CUDA: SegFormer 3D.
            engine, _, _ = self.run_processing(dict(airborne, **{algorithm.DEVICE: 0}), cuda=False)
            self.assertEqual(engine, 'segformer3d_urbanfiltering')
            # Mobile mapping never falls back to an airborne engine.
            for index in (1, '1', 1.0):
                engine, _, _ = self.run_processing(dict(airborne, **{'CLASSIFIER': index}))
                self.assertEqual(engine, MLS.id)
            # 1.3.4: Railway (2) and Power lines (3) stop before any check, with
            # the access page, whatever the device.
            for index in (2, '2', 2.0, 3, '3'):
                for device in (1, 2):
                    with self.subTest(classifier=index, device=device), \
                            self.assertRaisesRegex(QgsProcessingException, ACCESS_URL):
                        self.run_processing(dict(airborne, **{'CLASSIFIER': index, algorithm.DEVICE: device}))
            with self.assertRaisesRegex(QgsProcessingException, 'Railway classifier: locked on this computer'):
                self.run_processing(dict(airborne, **{'CLASSIFIER': 2}))
            with self.assertRaisesRegex(QgsProcessingException, 'Power lines classifier: locked on this computer'):
                self.run_processing(dict(airborne, **{'CLASSIFIER': 3}))
            # With the lock lifted (course build) Railway runs its own model, never another.
            with ExitStack() as unlocked:
                unlock_railway(unlocked)
                for index in (2, '2', 2.0):
                    engine, _, _ = self.run_processing(dict(airborne, **{'CLASSIFIER': index}))
                    self.assertEqual(engine, RAIL.id)
                with self.assertRaisesRegex(QgsProcessingException, 'Railway'):
                    self.run_processing(dict(airborne, **{'CLASSIFIER': 2, algorithm.DEVICE: 2}))
            # Without CLASSIFIER (Python calls that omit it) the default is Airborne.
            engine, _, _ = self.run_processing({k: v for k, v in airborne.items() if k != 'CLASSIFIER'})
            self.assertEqual(engine, 'litept_l_dales_10cm')
            # 1.0 - 1.2 algorithm: MODEL selects that exact engine, never another.
            legacy = {k: v for k, v in airborne.items() if k != 'CLASSIFIER'}
            # MODEL=3 (LitePT-L Railway) is refused with the access page since 1.3.4.
            with self.assertRaisesRegex(QgsProcessingException,
                                        re.escape(RAIL.display_name) + ' is locked on this computer'):
                self.run_processing(dict(legacy, MODEL=3), legacy=True)
            with self.assertRaisesRegex(QgsProcessingException, ACCESS_URL):
                self.run_processing(dict(legacy, MODEL='3'), legacy=True)
            with ExitStack() as unlocked:
                unlock_railway(unlocked)
                engine, _, _ = self.run_processing(dict(legacy, MODEL=3), legacy=True)
                self.assertEqual(engine, RAIL.id)
            for index, expected in ((0, 'litept_l_dales_10cm'), (1, 'segformer3d_urbanfiltering'),
                                    (2, MLS.id), ('2', MLS.id), (None, 'litept_l_dales_10cm')):
                with self.subTest(model=index):
                    params = dict(legacy, MODEL=index) if index is not None else dict(legacy)
                    engine, warnings, _ = self.run_processing(params, legacy=True)
                    self.assertEqual(engine, expected)
                    self.assertFalse([w for w in warnings if 'ran instead' in w or 'Using its' in w], warnings)
                    # 1.4.0: a call without MODEL is told it runs the default of 1.1+.
                    self.assertEqual(len([w for w in warnings if 'does not set MODEL' in w]),
                                     1 if index is None else 0, warnings)
            # 1.4.0: MODEL=0 on the CPU runs the Airborne classifier's SegFormer 3D
            # engine, as classify_point_cloud does, with a warning (it was refused).
            engine, warnings, _ = self.run_processing(dict(legacy, MODEL=0, **{algorithm.DEVICE: 2}),
                                                      legacy=True)
            self.assertEqual(engine, 'segformer3d_urbanfiltering')
            self.assertTrue(any("does not run on 'cpu'" in w and 'MODEL=1' in w for w in warnings),
                            warnings)
            # Mobile mapping (MODEL=2) has no other engine: still refused on the CPU.
            with self.assertRaisesRegex(QgsProcessingException, "does not run on 'cpu'"):
                self.run_processing(dict(legacy, MODEL=2, **{algorithm.DEVICE: 2}), legacy=True)

    def test_out_of_range_or_invalid_choices_are_refused_also_from_expressions(self):
        """An index no version ever had is refused, never mapped to the default."""
        from qgis.core import QgsProperty
        algorithm = processing.ClassifyPointCloudAlgorithm()
        algorithm.initAlgorithm()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'input.las'
            base.make_source(source)
            params = dict(self.processing_params(algorithm, source, folder, codes=''),
                          **{algorithm.FIELD_NAME: 'classification'})
            legacy = {k: v for k, v in params.items() if k != 'CLASSIFIER'}
            # Expression results are never "omitted": empty or 'NULL' text and a
            # NULL result are refused like any other invalid value.
            expression_blanks = (QgsProperty.fromExpression("''"), QgsProperty.fromExpression("'NULL'"),
                                 QgsProperty.fromExpression("'  '"), QgsProperty.fromExpression('NULL'))
            bad = (4, '9', -2, '2.9', 2.5, 'garbage', 'NULL', True, QgsProperty.fromExpression('99'),
                   QgsProperty.fromExpression("'text'")) + expression_blanks
            for value in bad:
                with self.subTest(classifier=value), \
                        self.assertRaisesRegex(QgsProcessingException, 'CLASSIFIER must be an integer from 0 to 3'):
                    self.run_processing(dict(params, CLASSIFIER=value))
            for value in (5, '7', -1, QgsProperty.fromExpression('5'),
                          QgsProperty.fromExpression('2 + 3')) + expression_blanks:
                with self.subTest(model=value), \
                        self.assertRaisesRegex(QgsProcessingException, 'MODEL must be an integer from 0 to 4'):
                    self.run_processing(dict(legacy, MODEL=value), legacy=True)
            # 4 is the Power lines model: a valid choice, refused for lack of access.
            for value in (4, QgsProperty.fromExpression('1 + 3')):
                with self.subTest(locked_model=value), self.assertRaisesRegex(
                        QgsProcessingException,
                        re.escape(registry.MODELS[4].display_name) + ' is locked on this computer'):
                    self.run_processing(dict(legacy, MODEL=value), legacy=True)
            from qgis.PyQt.QtCore import QVariant
            inactive = QgsProperty.fromExpression('2')
            inactive.setActive(False)
            for omitted in (None, '', '  ', inactive, QVariant()):
                with self.subTest(omitted=omitted):
                    engine, _, _ = self.run_processing(dict(params, CLASSIFIER=omitted))
                    self.assertEqual(engine, 'litept_l_dales_10cm')
                    engine, _, _ = self.run_processing(dict(legacy, MODEL=omitted), legacy=True)
                    self.assertEqual(engine, 'litept_l_dales_10cm')
            # Valid expressions select what they compute, the lock included.
            engine, _, _ = self.run_processing(dict(params, CLASSIFIER=QgsProperty.fromExpression('0 + 1')))
            self.assertEqual(engine, MLS.id)
            engine, _, _ = self.run_processing(dict(legacy, MODEL=QgsProperty.fromExpression('2')),
                                               legacy=True)
            self.assertEqual(engine, MLS.id)
            for expression in ('1 + 1', '3'):
                with self.assertRaisesRegex(QgsProcessingException, ACCESS_URL):
                    self.run_processing(dict(params, CLASSIFIER=QgsProperty.fromExpression(expression)))
            with self.assertRaisesRegex(QgsProcessingException, ACCESS_URL):
                self.run_processing(dict(legacy, MODEL=QgsProperty.fromExpression('3')), legacy=True)
            with ExitStack() as unlocked:
                unlock_railway(unlocked)
                engine, _, _ = self.run_processing(dict(params, CLASSIFIER=QgsProperty.fromExpression('1 + 1')))
                self.assertEqual(engine, RAIL.id)
                engine, _, _ = self.run_processing(dict(legacy, MODEL=QgsProperty.fromExpression('3')),
                                                   legacy=True)
                self.assertEqual(engine, RAIL.id)

    def test_graphical_modeler_editor_keeps_the_chosen_model(self):
        """Opening and accepting a saved model step keeps its model or classifier.

        Uses QGIS's own ModelerParametersDialog, as a user editing a step does. QGIS 4.4
        does not open that dialog to Python: there, the fields it is made of.
        """
        from qgis.core import (QgsApplication, QgsProcessingModelAlgorithm,
                               QgsProcessingModelChildAlgorithm,
                               QgsProcessingModelChildParameterSource)
        plugins_dir = Path(QgsApplication.pkgDataPath()) / 'python' / 'plugins'
        if str(plugins_dir) not in sys.path:
            sys.path.insert(0, str(plugins_dir))
        from processing.core.Processing import Processing
        Processing.initialize()
        try:
            from processing.modeler.ModelerParametersDialog import ModelerParametersDialog
        except ImportError:
            ModelerParametersDialog = None

        def sources_after_editing(algorithm, model):
            """The values of the step 'step' after its editor was opened and accepted."""
            if ModelerParametersDialog is not None:
                dialog = ModelerParametersDialog(algorithm, model, 'step')
                try:
                    return dialog.widget.widget.createAlgorithm().parameterSources()
                finally:
                    dialog.close()
            from qgis.gui import QgsGui
            context, answer = QgsProcessingContext(), {}
            for key, sources in model.childAlgorithm('step').parameterSources().items():
                definition = algorithm.parameterDefinition(key)
                if definition is None or definition.isDestination():
                    answer[key] = sources
                    continue
                field = QgsGui.processingGuiRegistry().createModelerParameterWidget(
                    model, 'step', definition, context)
                field.setWidgetValue(sources)
                value = field.value()
                answer[key] = value if isinstance(value, list) else [value]
            return answer
        provider = module('processing.provider').AerialLidarProvider()
        registry_ = QgsApplication.processingRegistry()
        if registry_.providerById(provider.id()) is None:
            registry_.addProvider(provider)
        # Every entry of both lists, Power lines included (the fifth model of
        # the legacy algorithm, the fourth classifier).
        self.assertEqual(registry.MODELS[4].id, 'litept_l_power_20cm')
        self.assertEqual(registry.CLASSIFIERS[3].id, 'power_lines')
        cases = [('aeriallidar:classify_lidar', 'MODEL', index)
                 for index in range(len(registry.MODELS))]
        cases += [('aeriallidar:classify_point_cloud', 'CLASSIFIER', index)
                  for index in range(len(registry.CLASSIFIERS))]
        self.assertEqual(len(cases), 9)
        for algorithm_id, name, index in cases:
            with self.subTest(algorithm=algorithm_id, value=index):
                algorithm = registry_.algorithmById(algorithm_id)
                model = QgsProcessingModelAlgorithm()
                child = QgsProcessingModelChildAlgorithm(algorithm.id())
                child.setChildId('step')
                for key, value in {name: index, 'INPUT': 'input.las', 'OUTPUT_FOLDER': '.',
                                   'DEVICE': 0, 'FIELD_NAME': 'classification'}.items():
                    child.addParameterSources(key, [QgsProcessingModelChildParameterSource.fromStaticValue(value)])
                model.addChildAlgorithm(child)
                values = {key: sources[0].staticValue() for key, sources
                          in sources_after_editing(algorithm, model).items() if sources}
                self.assertEqual(int(values[name]), index, values)
                other = 'CLASSIFIER' if name == 'MODEL' else 'MODEL'
                self.assertNotIn(other, values)
                # The editor keeps the index; a locked choice is then refused at run
                # time with the access page, never mapped to another model.
                locked = (registry.model_locked(registry.MODELS[index].id) if name == 'MODEL'
                          else registry.CLASSIFIERS[index].locked)
                if locked:
                    with self.assertRaisesRegex(QgsProcessingException, ACCESS_URL):
                        algorithm._requested_engines(values, QgsProcessingContext(), QgsProcessingFeedback())
                else:
                    resolved = algorithm._requested_engines(values, QgsProcessingContext(), QgsProcessingFeedback())
                    expected = (registry.MODELS[index],) if name == 'MODEL' else registry.CLASSIFIERS[index].engines
                    self.assertEqual(resolved[1], expected)

    def test_dock_opened_on_locked_railway_keeps_the_airborne_field_name(self):
        """1.3.3 saved Railway selected, so field_name reads 'classification' while
        airborne_field_name holds the user's raw-ID name: after the 1.3.4 lock, the
        dock opens on Railway and Airborne must still get 'my_raw_ids'."""
        panel_module = module('gui.main_panel')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 3, f'{prefix}/classifier_id': 'railway',
                    f'{prefix}/field_name': 'classification',
                    f'{prefix}/airborne_field_name': 'my_raw_ids'}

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
            try:
                self.assertEqual(panel.classifier_id, 'railway')
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertEqual(panel.field_edit.text(), 'my_raw_ids')
                # Under the lock screen every control is greyed out.
                self.assertFalse(panel.field_edit.isEnabled())
                panel.set_classifier('airborne')
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertTrue(panel.field_edit.isEnabled())
                self.assertEqual(panel.field_edit.text(), 'my_raw_ids')
                panel._save_settings()
                self.assertEqual(settings[f'{prefix}/airborne_field_name'], 'my_raw_ids')
            finally:
                panel.close()

    def test_leaving_a_locked_classifier_keeps_the_gpu_engine(self):
        """1.3.5 greyed the controls out under the lock screen; the panel then
        read the greyed 'Use GPU' box as 'no GPU' and showed the CPU engine of
        the Airborne classifier on a computer with an NVIDIA GPU."""
        panel_module = module('gui.main_panel')
        readiness = module('utils.backend_readiness')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 3, f'{prefix}/classifier_id': 'power_lines',
                    f'{prefix}/use_gpu': True}

        class Settings:
            def value(self, key, default=None, **kwargs):
                return settings.get(key, default)

            def setValue(self, key, value):
                settings[key] = value

        gpu = {'available': True, 'backend': 'cuda', 'name': 'NVIDIA GeForce RTX 3090', 'mem': 24.0}
        with ExitStack() as stack:
            stack.enter_context(patch.object(panel_module, 'QgsSettings', Settings))
            stack.enter_context(patch.object(panel_module, 'get_gpu_info', return_value=gpu))
            stack.enter_context(patch.object(readiness, 'litept_dependency_status', return_value=(True, '')))
            stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available', return_value=True))
            panel = panel_module.ClassifierDockWidget(None)
            try:
                self.assertEqual(panel.classifier_id, 'power_lines')
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertTrue(panel.gpu_check.isChecked())
                # Greyed out with everything else, but still the user's choice.
                self.assertFalse(panel.gpu_check.isEnabled())
                self.assertEqual(panel._current_device(), 'cuda')
                for locked_first in ('power_lines', 'railway'):
                    panel.set_classifier(locked_first)
                    panel.set_classifier('airborne')
                    self.assertEqual(panel._current_device(), 'cuda')
                    self.assertIs(panel._current_spec(), registry.AIRBORNE.primary)
                    self.assertTrue(panel.model_gate_ok)
                    self.assertEqual(panel.engine_note, '')
                    self.assertNotIn('standard engine', panel.model_label.text())
                    panel.set_classifier(locked_first)
                    panel.set_classifier('mobile_mapping')
                    self.assertIs(panel._current_spec(), MLS)
                    self.assertTrue(panel.model_gate_ok)
                # The log stays out of the way until its button is clicked.
                self.assertTrue(panel.log_panel.isHidden())
                self.assertFalse(panel.log_btn.isChecked())
                panel.log_btn.click()
                self.assertFalse(panel.log_panel.isHidden())
                panel.log_btn.click()
                self.assertTrue(panel.log_panel.isHidden())
                # The choice is saved while a lock screen is up, too.
                panel.set_classifier('railway')
                panel.gpu_check.setChecked(False)
                panel._save_settings()
                self.assertIs(settings[f'{prefix}/use_gpu'], False)
            finally:
                panel.close()

    def test_rail_weights_are_published_not_bundled(self):
        # A members' model: no public address, the licence service is its only source.
        self.assertEqual(RAIL.weights_urls, ())
        self.assertTrue(RAIL.licensed)
        card = json.loads(RAIL.config_path.read_text(encoding='utf-8'))
        self.assertEqual(card['weights_file'], RAIL.weights_filename)
        self.assertAlmostEqual(card['weights_bytes'] / 1e6, RAIL.weights_size_mb, delta=0.1)
        self.assertNotIn('weights_sha256', card)

    def test_dock_editor_persistence_and_field_name_across_models(self):
        panel_module = module('gui.main_panel')
        dialog_module = module('dialogs.class_mapping_dialog')
        prefix = config.SETTINGS_PREFIX
        settings = {f'{prefix}/settings_version': 2,
                    f'{prefix}/model_id': 'litept_l_dales_10cm',
                    f'{prefix}/field_name': 'my_raw_ids',
                    f'{prefix}/airborne_field_name': 'my_raw_ids',
                    f'{prefix}/output_codes/{MLS.id}': json.dumps({'5': 99}),
                    f'{prefix}/output_codes/{RAIL.id}': json.dumps({'6': 65})}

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
            try:
                self.assertEqual(panel.field_edit.text(), 'my_raw_ids')
                self.assertTrue(panel.mms_codes_row.isHidden())
                self.assertEqual([c.list_label for c in registry.CLASSIFIERS],
                                 ['Airborne classifier', 'Mobile mapping classifier',
                                  'Railway classifier (members only)', 'Power lines classifier (members only)'])
                # 1.2 saved the LitePT-L Airborne model id: Airborne classifier, which
                # runs its SegFormer 3D engine on this GPU-less test machine.
                self.assertEqual(panel.classifier_id, 'airborne')
                self.assertEqual(panel._current_spec(), registry.SEGFORMER3D_URBANFILTERING)
                self.assertTrue(panel.model_gate_ok)
                self.assertIn('· standard engine', panel.model_label.text())
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertFalse(panel.status_row.isHidden())
                # Airborne -> Mobile mapping keeps the user's raw-ID field name
                # for later (1.2 replaced it by 'classification').
                panel.set_classifier('mobile_mapping')
                self.assertEqual(panel.classifier_id, 'mobile_mapping')
                self.assertEqual(panel._current_spec(), MLS)
                self.assertFalse(panel.mms_codes_row.isHidden())
                self.assertEqual(panel.field_edit.text(), 'classification')
                self.assertFalse(panel.field_edit.isEnabled())
                self.assertIn('Pole like: 99', panel.mms_codes_btn.toolTip())
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertTrue(panel.import_btn.isEnabled())
                # 1.3.4: Railway is locked. The classifier still names its engine,
                # but nothing is editable, importable or runnable. Since 1.3.5 the
                # panel shows a lock screen: the controls are greyed out under a
                # veil, with the padlock, one line and the button to the access page.
                access_module = module('widgets.lock_overlay')
                panel.set_classifier('railway')
                self.assertEqual(panel.classifier_id, 'railway')
                self.assertEqual(panel._current_spec(), RAIL)
                self.assertTrue(panel.mms_codes_row.isHidden())
                self.assertFalse(panel.field_edit.isEnabled())
                self.assertEqual(panel.field_edit.text(), 'my_raw_ids')
                self.assertFalse(panel.model_gate_ok)
                self.assertEqual(panel.model_gate_message, registry.RAILWAY.access_message())
                self.assertIn(registry.RAILWAY.access_url, panel.model_gate_message)
                self.assertIn('Licence of the members', panel.model_gate_message)
                self.assertIn('Members only', panel.model_label.text())
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertEqual(panel.lock_overlay.title.text(), 'Railway classifier')
                self.assertEqual(panel.lock_overlay.text.text(), 'A licence key unlocks this model for one year.')
                self.assertEqual(panel.lock_overlay.text.toolTip(), registry.RAILWAY.access)
                self.assertEqual(registry.RAILWAY.access, 'The Railway model is unlocked by a licence key, valid for one year.')
                self.assertEqual(panel.lock_overlay.button.text(), '1. Buy a licence \u2197')
                self.assertIn(registry.RAILWAY.access_url, panel.lock_overlay.button.toolTip())
                self.assertFalse(panel.lock_overlay.key_button.isHidden())
                self.assertEqual(panel.lock_overlay.key_button.text(), '2. Enter your key')
                # Only the classifier's name stays above the veil; the status row,
                # the import button and every control under it are off.
                self.assertTrue(panel.status_row.isHidden())
                self.assertTrue(panel.import_btn.isHidden())
                for widget in panel._lockable:
                    self.assertFalse(widget.isEnabled())
                self.assertNotIn('model is available', panel.log_text.toPlainText())
                self.assertFalse(panel.import_btn.isEnabled())
                self.assertFalse(panel.run_btn.isEnabled())
                self.assertIn('members only', panel.run_btn.toolTip())
                with patch.object(access_module.QDesktopServices, 'openUrl', return_value=True) as browser:
                    panel.lock_overlay.button.click()
                    url = browser.call_args.args[0].toString()
                self.assertEqual(url, registry.RAILWAY.access_url)      # the plain address, no tag
                self.assertNotIn('?', url)
                # Neither the editor nor the import dialog opens for a locked classifier.
                panel._edit_output_codes()
                panel._import_model_file()
                self.assertIsNone(app.activeModalWidget())
                # Power lines: a members' classifier like Railway, the same notice.
                panel.set_classifier('power_lines')
                self.assertEqual(panel.classifier_id, 'power_lines')
                self.assertIs(panel._current_spec(), registry.LITEPT_L_POWER)
                self.assertTrue(panel.mms_codes_row.isHidden())
                self.assertEqual(panel.model_gate_message, registry.POWER_LINES.access_message())
                self.assertEqual(panel.field_edit.text(), 'my_raw_ids')
                self.assertFalse(panel.model_gate_ok)
                self.assertFalse(panel.lock_overlay.isHidden())
                self.assertEqual(panel.lock_overlay.title.text(), 'Power lines classifier')
                self.assertTrue(panel.lock_overlay.text.toolTip().startswith('The Power lines model is unlocked by a licence key'))
                self.assertIn(registry.POWER_LINES.access_url, panel.lock_overlay.button.toolTip())
                self.assertFalse(panel.run_btn.isEnabled())
                panel._edit_output_codes()
                panel._import_model_file()
                self.assertIsNone(app.activeModalWidget())
                # The railway code editor itself still works (holders of a licence).
                dialog = dialog_module.ClassMappingDialog(RAIL, panel._output_codes_by_model.get(RAIL.id), panel)
                self.assertEqual(dialog.windowTitle(), 'Railway model: output class codes')
                self.assertEqual(len(dialog._spins), 7)
                self.assertEqual(dialog.table.item(1, 1).text(), 'Rail')
                self.assertEqual(dialog.table.item(1, 4).text(), 'Rail')
                self.assertEqual(dialog.table.item(5, 4).text(), 'User definable')
                dialog._spins[2].setValue(30)
                self.assertEqual(dialog.table.item(1, 4).text(), 'Reserved')
                dialog._spins[2].setValue(10)
                self.assertEqual(dialog.output_codes()[6], 65)
                dialog.close()
                self.assertEqual(panel._output_codes_by_model[RAIL.id][6], 65)
                self.assertEqual(panel._output_codes_by_model[MLS.id][5], 99)
                # Class lists: every selector item, the selector and the status line.
                from qgis.PyQt.QtCore import Qt
                tips = list(panel.classifier_tooltips().values())
                self.assertIn('On this computer: Airborne (standard engine), 7 classes', tips[0])
                self.assertIn('Building</td><td align=\'right\'>&nbsp;&nbsp;6<', tips[0])
                self.assertIn('Pole like</td><td align=\'right\'>&nbsp;&nbsp;99<', tips[1])
                self.assertNotIn('<i>', tips[0])
                self.assertNotIn('<i>', tips[1])
                self.assertIn('On this computer: Railway model, 7 classes', tips[2])
                self.assertIn("Rail</td><td align='right'>&nbsp;&nbsp;10</td><td>&nbsp;&nbsp;Rail<", tips[2])
                # The saved custom fence code (65) shows at once, with its meaning.
                self.assertIn("Fence</td><td align='right'>&nbsp;&nbsp;65</td><td>&nbsp;&nbsp;User definable", tips[2])
                self.assertIn('#E31A1C', tips[2])
                self.assertIn('<i>The Railway model is unlocked by a licence key', tips[2])
                self.assertIn('<b>Power lines classifier</b>', tips[3])
                self.assertIn('<i>The Power lines model is unlocked by a licence key', tips[3])
                # Power lines has a model now: its six classes are listed like the others.
                self.assertIn('On this computer: Power lines model, 6 classes', tips[3])
                for tip in tips:
                    for word in ('LitePT', 'SegFormer', 'TreeAIBox', 'ransformer'):
                        self.assertNotIn(word, tip)
                self.assertIn("Wire</td><td align='right'>&nbsp;&nbsp;14<", tips[3])
                self.assertIn("Pole</td><td align='right'>&nbsp;&nbsp;15<", tips[3])
                self.assertEqual(panel.classifier_label.toolTip(), tips[3])
                self.assertTrue(panel.model_label.toolTip().startswith('The Power lines model is unlocked by a licence key'))
                self.assertTrue(panel.model_label.toolTip().endswith(tips[3]))
                panel.set_classifier('airborne')
                self.assertTrue(panel.mms_codes_row.isHidden())
                self.assertTrue(panel.field_edit.isEnabled())
                self.assertEqual(panel.field_edit.text(), 'my_raw_ids')
                self.assertTrue(panel.lock_overlay.isHidden())
                self.assertFalse(panel.status_row.isHidden())
                self.assertFalse(panel.import_btn.isHidden())
                for widget in panel._lockable:
                    self.assertTrue(widget.isEnabled())
                self.assertTrue(panel.import_btn.isEnabled())
                self.assertTrue(panel.model_gate_ok)
                panel.set_classifier('railway')
                panel._save_settings()
                self.assertEqual(settings[f'{prefix}/classifier_id'], 'railway')
            finally:
                panel.close()
            restored = panel_module.ClassifierDockWidget(None)
            try:
                self.assertEqual(restored.classifier_id, 'railway')
                self.assertEqual(restored._output_codes_by_model[RAIL.id][6], 65)
                self.assertEqual(restored._output_codes_by_model[MLS.id][5], 99)
                dialog = dialog_module.ClassMappingDialog(RAIL, restored._output_codes_by_model[RAIL.id])
                capture_dir = base.os.environ.get('ALC_UI_CAPTURE_DIR')
                if capture_dir:
                    capture_dir = Path(capture_dir)
                    capture_dir.mkdir(parents=True, exist_ok=True)
                    dialog.show()
                    app.processEvents()
                    self.assertTrue(dialog.grab().save(str(capture_dir / 'rail_output_codes.png')))
                self.assertEqual(dialog.output_codes()[6], 65)
                dialog._reset_defaults()
                self.assertEqual(dialog.output_codes(), dict(enumerate(DEFAULT_CODES, start=1)))
                self.assertEqual(dialog.table.item(5, 4).text(), 'User definable')
                dialog.close()
            finally:
                restored.close()


LITEPT_AIR = registry.LITEPT_L_DALES
SEGFORMER = registry.SEGFORMER3D_URBANFILTERING


_KEEP = []


class LegacyCallChecks(unittest.TestCase):
    """1.4.0: calls and saved models of version 1.0 through aeriallidar:classify_lidar.

    Version 1.0 had one model, SegFormer 3D, and no MODEL parameter; 1.1 added
    MODEL with LitePT-L Airborne (0) as its default, so a 1.0 call asks for
    LitePT-L Airborne. Where it cannot run, the Airborne classifier's other
    engine runs, chosen as classify_point_cloud chooses it, with a warning;
    where it runs, a call without MODEL keeps that default with a warning.
    Inference is stubbed (the labels of real runs are compared with 1.0's
    outside this suite)."""

    def call_1_0(self, source, folder, device):
        """A call written for 1.0: its parameter names, no MODEL."""
        return {'INPUT': str(source), 'OUTPUT_FOLDER': str(folder), 'SUFFIX': '_proc',
                'DEVICE': device, 'FIELD_NAME': 'classification', 'LOAD_AS_LAYER': False,
                'TILE_ENABLED': False}

    def run_alg(self, parameters, cuda=True, mps=False, litept_ready=True, current=False):
        """Run one algorithm with stubbed inference.

        Returns (engine id, warnings, infos, devices the backend was loaded on,
        classification written)."""
        algorithm = (processing.ClassifyPointCloudAlgorithm() if current
                     else processing.ClassifyLidarAlgorithm())
        algorithm.initAlgorithm()
        readiness = module('utils.backend_readiness')
        backends = module('core.backends')
        venv = module('utils.venv_manager')
        import types
        with ExitStack() as stack:
            backend = RailStubBackend()
            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: cuda),
                backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)))
            stack.enter_context(patch.dict(sys.modules, {'torch': fake_torch}))
            stack.enter_context(patch.object(venv, 'get_venv_status', return_value=(True, 'ready')))
            stack.enter_context(patch.object(venv, 'ensure_venv_packages_available'))
            stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available',
                                             return_value=True))
            stack.enter_context(patch.object(manager_module.ModelManager, 'get_model_path',
                                             return_value=Path('unused.pt')))
            factory = stack.enter_context(patch.object(backends, 'create_backend', return_value=backend))
            self.last_factory = factory
            stack.enter_context(patch.object(readiness, 'litept_dependency_status',
                                             return_value=(litept_ready, '' if litept_ready
                                                           else 'spconv missing')))
            warnings = []

            class Feedback(RecordingFeedback):
                def pushWarning(self, warning):  # noqa: N802
                    # The warnings about the model (the synthetic file also gets the
                    # 'no CRS' one, a second run the 'overwriting' one).
                    if 'MODEL' in warning or 'engine' in warning:
                        warnings.append(warning)
                    super().pushWarning(warning)

            feedback = Feedback()
            result = algorithm.processAlgorithm(parameters, QgsProcessingContext(), feedback)
            written = laspy.read(result['OUTPUT_FILE'])
            return (factory.call_args.args[0].id, warnings, feedback.messages, backend.loaded,
                    np.asarray(written.classification))

    @staticmethod
    def model_warnings(warnings):
        return [w for w in warnings if 'MODEL' in w]

    def test_1_0_cpu_call_runs_segformer_like_classify_point_cloud(self):
        """The CPU call of 1.0 (no MODEL, DEVICE=2 CPU) was refused since 1.1:
        it runs SegFormer 3D Airborne, labels as classify_point_cloud's
        Airborne classifier on the CPU (whose own run and text are unchanged)."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            engine, warnings, infos, loaded, labels = self.run_alg(
                self.call_1_0(source, folder / 'legacy', 2))
            self.assertEqual(engine, SEGFORMER.id)
            self.assertEqual(loaded, ['cpu'])
            self.assertIn(f'Model: {SEGFORMER.display_name}', infos)
            self.assertEqual(len(warnings), 1, warnings)
            warning = warnings[0]
            for part in ('This call does not set MODEL', f'the default model, {LITEPT_AIR.display_name}',
                         f"{LITEPT_AIR.display_name} does not run on 'cpu'",
                         f'{SEGFORMER.display_name} ran instead', 'versions 1.0.x',
                         "'Classify LiDAR point cloud'", 'MODEL=1', 'MODEL=0'):
                self.assertIn(part, warning)
            current = dict(self.call_1_0(source, folder / 'current', 2), CLASSIFIER=0)
            c_engine, c_warnings, _, c_loaded, c_labels = self.run_alg(current, current=True)
            self.assertEqual((c_engine, c_loaded), (engine, loaded))
            np.testing.assert_array_equal(labels, c_labels)
            self.assertEqual(c_warnings, [
                f"Airborne classifier: {LITEPT_AIR.display_name} does not run on 'cpu' "
                f"(NVIDIA CUDA GPU required). Using its {SEGFORMER.engine_name} "
                f"({len(SEGFORMER.class_mapping)} classes)."])

    def test_model_0_where_litept_cannot_run_uses_the_engine_classify_point_cloud_uses(self):
        """MODEL=0 given, or left to its default, on a device LitePT-L Airborne
        does not run on, or without its dependencies: the other engine, the one
        classify_point_cloud picks in the same case, with one warning."""
        cases = (  # device, CUDA, Apple MPS, LitePT-L dependencies, reason in the warning
            (2, True, False, True, "does not run on 'cpu'"),
            (0, False, False, True, "does not run on 'cpu'"),
            (3, False, True, True, "does not run on 'mps'"),
            (0, True, False, False, 'spconv missing'))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            for device, cuda, mps, ready, reason in cases:
                for model in (0, None):
                    with self.subTest(device=device, cuda=cuda, litept=ready, model=model):
                        call = self.call_1_0(source, folder / f'{device}{cuda}{ready}{model}', device)
                        if model is not None:
                            call['MODEL'] = model
                        engine, warnings, _, loaded, _ = self.run_alg(call, cuda=cuda, mps=mps,
                                                                  litept_ready=ready)
                        current = dict(call, CLASSIFIER=0, OUTPUT_FOLDER=str(folder / 'c'))
                        current.pop('MODEL', None)
                        expected, _, _, _, _ = self.run_alg(current, cuda=cuda, mps=mps,
                                                        litept_ready=ready, current=True)
                        self.assertEqual(engine, expected)
                        self.assertEqual(engine, SEGFORMER.id)
                        self.assertEqual(loaded, ['cpu' if device == 2 else 'cuda' if cuda
                                                  else 'mps' if mps else 'cpu'])
                        self.assertEqual(len(warnings), 1, warnings)
                        self.assertIn(reason, warnings[0])
                        self.assertIn(f'{SEGFORMER.display_name} ran instead', warnings[0])
                        self.assertTrue(warnings[0].startswith(
                            'MODEL=0 asks for' if model == 0 else 'This call does not set MODEL'),
                            warnings[0])

    def test_1_0_auto_call_on_cuda_keeps_litept_and_says_so(self):
        """No MODEL with a CUDA GPU (Auto, or GPU): LitePT-L Airborne as since
        1.1, with one warning naming how to keep the model of 1.0. An explicit
        MODEL=0 runs the same without a warning."""
        from qgis.core import QgsProperty
        from qgis.PyQt.QtCore import QVariant
        inactive = QgsProperty.fromExpression('1')
        inactive.setActive(False)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            for device in (0, 1):
                for omitted in ('absent', None, '', inactive, QVariant()):
                    with self.subTest(device=device, model=omitted):
                        call = self.call_1_0(source, folder / 'auto', device)
                        if omitted != 'absent':
                            call['MODEL'] = omitted
                        engine, warnings, infos, loaded, _ = self.run_alg(call)
                        self.assertEqual(engine, LITEPT_AIR.id)
                        self.assertEqual(loaded, ['cuda'])
                        self.assertIn(f'Model: {LITEPT_AIR.display_name}', infos)
                        self.assertEqual(len(warnings), 1, warnings)
                        for part in ('This call does not set MODEL',
                                     f'the default model, {LITEPT_AIR.display_name}',
                                     'since version 1.1', SEGFORMER.display_name,
                                     'labels differ', 'MODEL=1',
                                     'aeriallidar:classify_point_cloud', 'DEVICE=2', 'MODEL=0'):
                            self.assertIn(part, warnings[0])
                engine, warnings, _, _, _ = self.run_alg(dict(self.call_1_0(source, folder / 'm0', device),
                                                          MODEL=0))
                self.assertEqual((engine, warnings), (LITEPT_AIR.id, []))

    def test_model_1_and_members_models_are_unchanged_next_to_the_fallback(self):
        """On the CPU, MODEL=0 now runs (the other engine) while MODEL=1 runs
        SegFormer 3D without any warning, Mobile mapping (2) is still refused
        and the members' models (3, 4) are still refused with the licence
        message, before any inference."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            engine, _, _, _, labels_0 = self.run_alg(dict(self.call_1_0(source, folder / 'm0', 2), MODEL=0))
            self.assertEqual(engine, SEGFORMER.id)
            for device, cuda in ((2, True), (0, True), (0, False)):
                with self.subTest(model=1, device=device, cuda=cuda):
                    engine, warnings, _, _, labels_1 = self.run_alg(
                        dict(self.call_1_0(source, folder / 'm1', device), MODEL=1), cuda=cuda)
                    self.assertEqual(engine, SEGFORMER.id)
                    self.assertEqual(warnings, [])
                    np.testing.assert_array_equal(labels_1, labels_0)
            with self.assertRaisesRegex(QgsProcessingException, "does not run on 'cpu'"):
                self.run_alg(dict(self.call_1_0(source, folder / 'm2', 2), MODEL=2))
            for model, spec in ((3, RAIL), (4, registry.MODELS[4])):
                for device in (0, 1, 2):
                    with self.subTest(model=model, device=device):
                        with self.assertRaisesRegex(
                                QgsProcessingException,
                                re.escape(spec.display_name) + ' is locked on this computer.*'
                                + re.escape(ACCESS_URL)):
                            self.run_alg(dict(self.call_1_0(source, folder / 'm34', device), MODEL=model))
                        self.last_factory.assert_not_called()

    def test_model_step_saved_by_1_0_reaches_the_algorithm_without_model(self):
        """A Graphical Modeler model saved by 1.0 stores the step's parameters
        of 1.0 only. QGIS passes a child step only the parameters it stores
        (no default is filled in for MODEL), so the step asks for the default
        model: on the CPU it now runs SegFormer 3D Airborne with the warning."""
        from qgis.core import (QgsApplication, QgsProcessingModelAlgorithm,
                               QgsProcessingModelChildAlgorithm,
                               QgsProcessingModelChildParameterSource, QgsProcessingModelOutput)
        provider = module('processing.provider').AerialLidarProvider()
        registry_ = QgsApplication.processingRegistry()
        if registry_.providerById(provider.id()) is None:
            registry_.addProvider(provider)
            # Kept: a provider whose Python object is collected cannot create
            # its algorithms for the next checks.
            _KEEP.append(provider)
        received = []
        requested = processing.ClassifyLidarAlgorithm._requested_engines

        def recording(algorithm, parameters, context, feedback):
            received.append(dict(parameters))
            return requested(algorithm, parameters, context, feedback)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            base.make_source(source)
            # Built as 1.0 built it: the 1.0 parameters of the step, no MODEL.
            model = QgsProcessingModelAlgorithm('legacy_1_0', 'checks')
            child = QgsProcessingModelChildAlgorithm('aeriallidar:classify_lidar')
            child.setChildId('classify')
            for key, value in self.call_1_0(source, folder, 2).items():
                if key != 'OUTPUT_FOLDER':
                    child.addParameterSources(
                        key, [QgsProcessingModelChildParameterSource.fromStaticValue(value)])
            output = QgsProcessingModelOutput('outfolder', 'outfolder')
            output.setChildOutputName('OUTPUT_FOLDER')
            output.setChildId('classify')
            child.setModelOutputs({'outfolder': output})
            model.addChildAlgorithm(child)
            model.updateDestinationParameters()
            path = folder / 'legacy_1_0.model3'
            self.assertTrue(model.toFile(str(path)))
            self.assertNotIn('"MODEL"', path.read_text(encoding='utf-8'))
            saved = QgsProcessingModelAlgorithm()
            self.assertTrue(saved.fromFile(str(path)))
            warnings = []

            class Feedback(QgsProcessingFeedback):
                def pushWarning(self, warning):  # noqa: N802
                    warnings.append(warning)

            import types
            backends = module('core.backends')
            readiness = module('utils.backend_readiness')
            venv = module('utils.venv_manager')
            with ExitStack() as stack:
                fake_torch = types.SimpleNamespace(
                    cuda=types.SimpleNamespace(is_available=lambda: True),
                    backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)))
                stack.enter_context(patch.dict(sys.modules, {'torch': fake_torch}))
                stack.enter_context(patch.object(venv, 'get_venv_status', return_value=(True, 'ready')))
                stack.enter_context(patch.object(venv, 'ensure_venv_packages_available'))
                stack.enter_context(patch.object(manager_module.ModelManager, 'is_model_available',
                                                 return_value=True))
                stack.enter_context(patch.object(manager_module.ModelManager, 'get_model_path',
                                                 return_value=Path('unused.pt')))
                factory = stack.enter_context(patch.object(backends, 'create_backend',
                                                           return_value=RailStubBackend()))
                stack.enter_context(patch.object(readiness, 'litept_dependency_status',
                                                 return_value=(True, '')))
                stack.enter_context(patch.object(processing.ClassifyLidarAlgorithm,
                                                 '_requested_engines', recording))
                out = folder / 'out'
                results, ok = saved.run({'outfolder': str(out)}, QgsProcessingContext(), Feedback())
            self.assertTrue(ok, warnings)
            self.assertEqual(len(received), 1)
            print(f'MEASURE parameters QGIS passed to the step of a 1.0 model: {sorted(received[0])}',
                  flush=True)
            self.assertNotIn('MODEL', received[0])
            self.assertEqual(received[0]['DEVICE'], 2)
            self.assertEqual(factory.call_args.args[0].id, SEGFORMER.id)
            self.assertTrue(any(w.startswith('This call does not set MODEL') for w in warnings),
                            warnings)
            self.assertTrue(list(out.glob('input_proc.la*')), list(out.iterdir()))


if __name__ == '__main__':
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
