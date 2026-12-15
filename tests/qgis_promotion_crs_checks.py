"""The CRS of a classified file promoted to LAS 1.4, read back by QGIS itself.

Run with QGIS's python-qgis-ltr.bat (QGIS 3) or python-qgis.bat (QGIS 4).
Stubbed inference, no GPU, no network, nothing of the user's touched.

A legacy LAS (1.0 to 1.3, point formats 0 to 5) that receives a class code
above 31 is written as LAS 1.4 with point format 6 to 10. There the CRS
must be a WKT record with the WKT bit set: PDAL, which QGIS uses to read
LAS files, finds nothing else. Versions 1.2 to 1.3.5 kept the GeoTIFF
records of the source, so the classified file opened without a CRS in QGIS
while laspy still found one, and no check noticed (the fixtures had no CRS).

Every output here is opened as a QGIS point cloud layer through the PDAL
provider, with the CRS validation left on, and with laspy:

- in one piece, in tiles and streamed, from the panel task and from
  Processing, as LAS and LAZ: the CRS of the input, in QGIS and in laspy;
- a vertical CRS, heights in another unit than the grid, and a CRS given by
  its parameters all come through;
- a CRS that cannot be converted never stops a run: the file is classified,
  the output keeps the CRS records of the input byte for byte (what 1.2 to
  1.3.5 wrote), and a warning decided before the inference is shown in the
  notices of the panel task and in the Processing warnings;
- files that are not promoted, and files already in formats 6 to 10, keep
  their CRS records byte for byte.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Importing the MLS checks starts QGIS (offscreen) before anything imports SSL.
import qgis_mls_checks as base  # noqa: E402

import json  # noqa: E402
import subprocess  # nosec B404 - developer test, runs the pdal program of the QGIS install  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from unittest.mock import patch  # noqa: E402

import laspy  # noqa: E402
import numpy as np  # noqa: E402
from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsPointCloudLayer,  # noqa: E402
                       QgsProcessingContext, QgsProcessingFeedback)

import crs_fixtures as fixtures  # noqa: E402

tasks = base.tasks
processing = base.processing
safety = base.module('utils.output_safety')
las_units = base.module('utils.las_units')
MLS = base.MLS
FT_US = 1200.0 / 3937.0
UTM_ASCII = b'WGS 84 / UTM zone 31N|'


def qgis_layer(path, validate=True):
    """The file as QGIS opens it: a point cloud layer of the PDAL provider."""
    options = QgsPointCloudLayer.LayerOptions()
    options.skipIndexGeneration = True
    options.skipStatisticsCalculation = True
    options.skipCrsValidation = not validate
    layer = QgsPointCloudLayer(str(path), Path(path).stem, 'pdal', options)
    if not layer.isValid():
        raise AssertionError(f'QGIS cannot open {path}: {layer.error().message()}')
    return layer


def horizontal(crs):
    """The horizontal part of a CRS (the whole CRS before QGIS 3.38)."""
    part = getattr(crs, 'horizontalCrs', None)
    return part() if part is not None else crs


def pdal_metadata(path):
    """(has a CRS, warnings) from the pdal program of the QGIS install. An
    install without it fails the check: a CRS that only laspy reads is the
    fault this suite guards against, so PDAL's answer is required."""
    program = Path(QgsApplication.prefixPath()).parents[1] / 'bin' / 'pdal.exe'
    if not program.is_file():
        raise AssertionError(f'pdal program not found at {program}: the PDAL check '
                             'of the CRS cannot run')
    result = subprocess.run([str(program), 'info', '--metadata', str(path)],  # nosec B603
                            capture_output=True, encoding='utf-8', errors='replace', timeout=120)
    if result.returncode:
        raise AssertionError(f'pdal info failed on {path}: {result.stderr}')
    metadata = json.loads(result.stdout)['metadata']
    return bool(metadata.get('srs', {}).get('wkt')), result.stderr.strip()


def laspy_crs(path):
    """The CRS laspy reads, as QGIS identifies it (laspy parses it with
    pyproj where QGIS's Python has it; the record text otherwise)."""
    header = laspy.read(path).header
    try:
        import pyproj  # noqa: F401
    except ImportError:
        return QgsCoordinateReferenceSystem.fromWkt(fixtures.wkt_of(header))
    crs = header.parse_crs()
    return QgsCoordinateReferenceSystem.fromWkt(crs.to_wkt()) if crs is not None else QgsCoordinateReferenceSystem()


def all_to(model_id):
    """A model that gives every point one class."""
    calls = []

    def predict(xyz, progress=None, cancel=None):
        calls.append(len(xyz))
        return np.full(len(xyz), model_id, dtype=np.int32)
    predict.calls = calls
    return predict


def run_task(source, output, mode, predict, codes=None, units=None):
    task = tasks.ClassificationTask(
        [source], output.parent, '_out', MLS.id, 'cuda', 'classification',
        tile_enabled=mode != 'memory', tile_auto=False, tile_size_m=5, tile_buffer_m=1,
        tile_streaming=mode == 'streaming', units_override=units, output_codes=codes)
    task._process_one(source, output, predict, laspy, 0, 100)
    return task


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.infos = []
        self.warnings = []

    def pushInfo(self, text):  # noqa: N802
        self.infos.append(text)
        super().pushInfo(text)

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(text)
        super().pushWarning(text)


MODES = ('memory', 'tiled', 'streaming')


class PromotionCrsChecks(unittest.TestCase):
    def assert_points_kept(self, source, written):
        for name in ('X', 'Y', 'Z', 'intensity', 'point_source_id', 'gps_time', 'red', 'green', 'blue'):
            if name in source.point_format.dimension_names:
                np.testing.assert_array_equal(source[name], written[name], err_msg=name)
        np.testing.assert_array_equal(source.header.scales, written.header.scales)
        np.testing.assert_array_equal(source.header.offsets, written.header.offsets)
        self.assertEqual(fixtures.other_records(source.header), fixtures.other_records(written.header))

    def assert_promoted_with_wkt(self, written):
        self.assertEqual(written.point_format.id, 7)
        self.assertEqual(str(written.header.version), '1.4')
        self.assertTrue(written.header.global_encoding.wkt)
        self.assertEqual(fixtures.projection_ids(written.header), [fixtures.WKT])

    # ---- the panel task: one piece, tiles, streamed -----------------------
    def test_01_task_outputs_keep_the_crs_in_qgis_and_in_laspy(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=UTM_ASCII).write(source)
            original = laspy.read(source)
            source_bytes = source.read_bytes()
            self.assertEqual(qgis_layer(source).crs().authid(), 'EPSG:32631')
            self.assertEqual(fixtures.projection_ids(original.header), [fixtures.DIRECTORY, fixtures.ASCII])
            units = las_units.resolve_units(original.header)
            for mode in MODES:
                for extension in ('.las', '.laz'):
                    with self.subTest(mode=mode, extension=extension):
                        output = folder / (mode + extension)
                        predict = all_to(5)                 # Mobile mapping class 5: code 64
                        run_task(source, output, mode, predict)
                        self.assertTrue(predict.calls)
                        written = laspy.read(output)
                        self.assert_promoted_with_wkt(written)
                        np.testing.assert_array_equal(written.classification, 64)
                        self.assert_points_kept(original, written)
                        layer = qgis_layer(output)
                        self.assertEqual(layer.crs().authid(), 'EPSG:32631')
                        self.assertEqual(layer.crs().toWkt(), qgis_layer(source).crs().toWkt())
                        self.assertEqual(layer.dataProvider().pointCount(), 30)
                        self.assertEqual(laspy_crs(output).authid(), 'EPSG:32631')
                        pdal = pdal_metadata(output)
                        if pdal is not None:
                            self.assertTrue(pdal[0], 'pdal finds no CRS')
                            self.assertNotIn('WKT flag', pdal[1])
                        again = las_units.resolve_units(written.header)
                        self.assertEqual((again.xy_to_m, again.z_to_m, again.detected),
                                         (units.xy_to_m, units.z_to_m, True))
                        print(f'    {mode}{extension}: QGIS {layer.crs().authid()}, laspy '
                              f'{laspy_crs(output).authid()}, pdal CRS '
                              f'{"not run" if pdal is None else pdal[0]}, {len(predict.calls)} tile(s)')
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             sorted(['input.las'] + [m + e for m in MODES for e in ('.las', '.laz')]))

    # ---- Processing: in memory and streamed -------------------------------
    def test_02_processing_outputs_keep_the_crs_and_say_so(self):
        algorithm = processing.ClassifyLidarAlgorithm()
        algorithm.initAlgorithm()
        for stream in (False, True):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                folder = Path(folder)
                source = folder / 'input.las'
                fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=UTM_ASCII).write(source)
                original = laspy.read(source)
                backend = base.StubBackend()
                base.MlsChecks.processing_patches(None, stack, backend)
                parameters = base.MlsChecks.processing_params(None, algorithm, source, folder, stream)
                feedback = Feedback()
                result = algorithm.processAlgorithm(parameters, QgsProcessingContext(), feedback)
                output = Path(result[algorithm.OUTPUT_FILE])
                written = laspy.read(output)
                self.assert_promoted_with_wkt(written)
                self.assertEqual(int(np.asarray(written.classification).max()), 255)
                self.assert_points_kept(original, written)
                self.assertEqual(qgis_layer(output).crs().authid(), 'EPSG:32631')
                self.assertEqual(laspy_crs(output).authid(), 'EPSG:32631')
                notes = [text for text in feedback.infos if 'carries the same CRS as WKT' in text]
                self.assertEqual(len(notes), 1, feedback.infos)
                print(f'    stream={stream}: QGIS {qgis_layer(output).crs().authid()}; {notes[0]}')

    # ---- the vertical part and the units ----------------------------------
    def test_03_vertical_crs_and_units_come_through(self):
        from osgeo import osr
        cases = (
            ('UTM 31N + NAVD88 height', fixtures.UTM31N_NAVD88, 'EPSG:32631', '5703', (1.0, 1.0)),
            ('New York ftUS + NAVD88 height ftUS', fixtures.NEW_YORK_FTUS_NAVD88_FTUS,
             'EPSG:2263', '6360', (FT_US, FT_US)),
            ('New York ftUS, heights in metres', fixtures.NEW_YORK_FTUS_METRE_HEIGHTS,
             'EPSG:2263', None, (FT_US, 1.0)),
            ('UTM 31N, vertical unit key in metres', fixtures.UTM31N_VERTICAL_UNIT,
             'EPSG:32631', None, (1.0, 1.0)),
            ('New York ftUS', fixtures.NEW_YORK_FTUS, 'EPSG:2263', '', (FT_US, FT_US)),
        )
        for label, keys, authid, vertical, factors in cases:
            for mode in ('memory', 'streaming'):
                with self.subTest(case=label, mode=mode), tempfile.TemporaryDirectory() as folder:
                    folder = Path(folder)
                    source = folder / 'input.las'
                    fixtures.legacy_cloud(laspy, keys).write(source)
                    original = laspy.read(source)
                    before = las_units.resolve_units(original.header)
                    self.assertAlmostEqual(before.xy_to_m, factors[0], places=12)
                    self.assertAlmostEqual(before.z_to_m, factors[1], places=12)
                    seen = []

                    def predict(xyz, progress=None, cancel=None):
                        seen.append(xyz.copy())
                        return np.full(len(xyz), 5, dtype=np.int32)
                    output = folder / 'out.las'
                    run_task(source, output, mode, predict)
                    written = laspy.read(output)
                    self.assert_promoted_with_wkt(written)
                    self.assert_points_kept(original, written)
                    # The model saw metres on every axis.
                    metres = np.vstack(seen)
                    self.assertAlmostEqual(float(np.ptp(metres[:, 2])),
                                           float(np.ptp(original.z)) * factors[1], places=9)
                    self.assertAlmostEqual(float(np.ptp(metres[:, 0])),
                                           float(np.ptp(original.x)) * factors[0], places=6)
                    # The output states the same units and the same CRS.
                    after = las_units.resolve_units(written.header)
                    self.assertAlmostEqual(after.xy_to_m, factors[0], places=12)
                    self.assertAlmostEqual(after.z_to_m, factors[1], places=12)
                    srs = osr.SpatialReference()
                    self.assertEqual(srs.ImportFromWkt(fixtures.wkt_of(written.header)), 0)
                    self.assertEqual(bool(srs.IsCompound()), vertical != '')
                    if vertical:
                        self.assertEqual(srs.GetAuthorityCode('COMPD_CS|VERT_CS'), vertical)
                    layer = qgis_layer(output)
                    self.assertTrue(layer.crs().isValid())
                    self.assertEqual(horizontal(layer.crs()).authid(), authid)
                    self.assertEqual(horizontal(laspy_crs(output)).authid(), authid)
                    # QGIS reads from the output the CRS it reads from the input,
                    # vertical part included.
                    self.assertEqual(layer.crs().toWkt(), qgis_layer(source).crs().toWkt())
                    print(f'    {label}, {mode}: QGIS {layer.crs().authid() or layer.crs().description()}'
                          f' (horizontal {horizontal(layer.crs()).authid()}), units XY '
                          f'{las_units.unit_label(after.xy_to_m)}, Z {las_units.unit_label(after.z_to_m)}')

    def test_04_crs_given_by_its_parameters_comes_through(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            fixtures.legacy_cloud(laspy, fixtures.CUSTOM_TM, fixtures.CUSTOM_TM_DOUBLES,
                                  fixtures.CUSTOM_TM_ASCII).write(source)
            source_crs = qgis_layer(source).crs()
            self.assertTrue(source_crs.isValid())
            for mode in MODES:
                with self.subTest(mode=mode):
                    output = folder / (mode + '.las')
                    run_task(source, output, mode, all_to(5))
                    written = laspy.read(output)
                    self.assert_promoted_with_wkt(written)
                    crs = qgis_layer(output).crs()
                    self.assertTrue(crs.isValid())
                    self.assertEqual(crs.toProj(), source_crs.toProj())
                    self.assertEqual(crs.toWkt(), source_crs.toWkt())
                    for part in ('+proj=tmerc', '+lon_0=4.5', '+k=0.9999', '+x_0=200000'):
                        self.assertIn(part, crs.toProj())
                    self.assertIn('Custom TM', fixtures.wkt_of(written.header))
                    self.assertEqual(laspy_crs(output).toProj(), source_crs.toProj())
                    print(f'    {mode}: QGIS reads {crs.toProj()}')

    def test_09_local_coordinates_keep_the_unit_their_keys_state(self):
        """Keys that say "projected" without naming or defining a CRS: local
        coordinates. GDAL reads them as a local system in metres whatever
        the unit key says; the output states the unit of the keys."""
        for label, keys, factor in (('feet', fixtures.LOCAL_FEET, 0.3048),
                                    ('metres', fixtures.LOCAL_METRES, 1.0)):
            for mode in ('memory', 'streaming'):
                with self.subTest(unit=label, mode=mode), tempfile.TemporaryDirectory() as folder:
                    folder = Path(folder)
                    source = folder / 'input.las'
                    fixtures.legacy_cloud(laspy, keys).write(source)
                    original = laspy.read(source)
                    self.assertAlmostEqual(las_units.resolve_units(original.header).xy_to_m, factor)
                    output = folder / 'out.las'
                    run_task(source, output, mode, all_to(5))
                    written = laspy.read(output)
                    self.assert_promoted_with_wkt(written)
                    self.assert_points_kept(original, written)
                    text = fixtures.wkt_of(written.header)
                    self.assertTrue(text.startswith('LOCAL_CS['), text)
                    after = las_units.resolve_units(written.header)
                    self.assertTrue(after.detected)
                    self.assertAlmostEqual(after.xy_to_m, factor)
                    self.assertAlmostEqual(after.z_to_m, factor)
                    crs = qgis_layer(output).crs()
                    self.assertTrue(crs.isValid())
                    self.assertEqual(crs.authid(), '')
                    print(f'    local coordinates in {label}, {mode}: {text}')

    # ---- one CRS, two units ------------------------------------------------
    def test_10_three_axis_crs_gives_the_model_metres_on_every_axis(self):
        """A single projected CRS with three axes: easting and northing in US
        survey feet, heights in metres (LAS 1.4, WKT2). 1.3.5 took the
        horizontal unit for the heights: 1.40 m of relief reached the model,
        and the ground of the height above ground, as 0.43 m."""
        ground = base.module('core.ground')

        class GroundBackend(base.StubBackend):
            needs_ground = True

            def __init__(self):
                super().__init__()
                self.smrf = {'cell': 1.0}
                self.seen, self.ground_seen = [], []

            def prepare_ground(self, xyz):
                self.ground_seen.append(np.array(xyz, dtype=np.float64))

            def ground_builder(self, lows, highs):
                backend = self

                class Builder(ground.GroundBuilder):
                    def add_lowest(self, xyz):
                        backend.ground_seen.append(np.array(xyz, dtype=np.float64))
                        super().add_lowest(xyz)
                self.ground_seen.append(np.array([lows, highs], dtype=np.float64))
                return Builder(lows, highs, cell=1.0)

            def set_ground(self, model, origin):
                pass

            def clear_ground(self):
                pass

            def predict(self, xyz, progress=None, cancel=None):
                self.seen.append(np.array(xyz, dtype=np.float64))
                return np.full(len(xyz), 5, dtype=np.int32)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            fixtures.legacy_cloud(laspy, point_format=6, version='1.4', wkt_bit=True,
                                  wkt=fixtures.WKT2_FTUS_GRID_METRE_HEIGHTS).write(source)
            original = laspy.read(source)
            relief = float(np.ptp(original.z))
            width = float(np.ptp(original.x))
            self.assertAlmostEqual(relief, 1.40, places=9)
            units = las_units.resolve_units(original.header)
            self.assertAlmostEqual(units.xy_to_m, FT_US, places=12)
            self.assertEqual(units.z_to_m, 1.0)

            def check(label, backend, ground_expected):
                metres = np.vstack(backend.seen)
                self.assertAlmostEqual(float(np.ptp(metres[:, 2])), relief, places=9)
                self.assertAlmostEqual(float(np.ptp(metres[:, 0])), width * FT_US, places=6)
                self.assertEqual(bool(backend.ground_seen), ground_expected)
                for points in backend.ground_seen:
                    self.assertAlmostEqual(float(np.ptp(points[:, 2])), relief, places=9)
                    self.assertAlmostEqual(float(np.ptp(points[:, 0])), width * FT_US, places=6)
                print(f'    {label}: the model saw {np.ptp(metres[:, 2]):.2f} m of relief over '
                      f'{np.ptp(metres[:, 0]):.2f} m' + (', the ground too' if ground_expected else ''))

            for mode in MODES:
                with self.subTest(path='task', mode=mode):
                    backend = GroundBackend()
                    predict = tasks.bind_ground_hooks(
                        lambda xyz, progress, _b=backend: _b.predict(xyz, progress),
                        backend, lambda: False, lambda fraction: None)
                    output = folder / (mode + '.las')
                    run_task(source, output, mode, predict)
                    check(f'task, {mode}', backend, mode != 'memory')
                    written = laspy.read(output)
                    self.assertEqual(written.point_format.id, 6)
                    self.assert_points_kept(original, written)
            algorithm = processing.ClassifyLidarAlgorithm()
            algorithm.initAlgorithm()
            for tiled, stream in ((False, False), (True, False), (True, True)):
                with self.subTest(path='Processing', tiled=tiled, stream=stream), ExitStack() as stack:
                    backend = GroundBackend()
                    base.MlsChecks.processing_patches(None, stack, backend)
                    parameters = base.MlsChecks.processing_params(None, algorithm, source, folder, stream)
                    parameters[algorithm.TILE_ENABLED] = tiled
                    parameters[algorithm.UNITS] = 0             # read the CRS
                    parameters[algorithm.OUTPUT_CODES_JSON] = ''
                    algorithm.processAlgorithm(parameters, QgsProcessingContext(), Feedback())
                    check(f'Processing, tiled={tiled}, streamed={stream}', backend, tiled)
            # One forced unit cannot fit a CRS of two units: the run says so.
            for forced in ('us_foot', 'metre'):
                with self.subTest(forced=forced):
                    task = run_task(source, folder / f'forced_{forced}.las', 'memory', all_to(5), units=forced)
                    self.assertEqual(len(task.unit_warnings), 1, task.unit_warnings)
                    self.assertIn('US survey feet (XY) and metres (Z)', task.unit_warnings[0])
            self.assertEqual(run_task(source, folder / 'auto.las', 'memory', all_to(5)).unit_warnings, [])

    # ---- GEO-10: a vertical axis pointing down ------------------------------
    @staticmethod
    def depth_twins(folder):
        """The same small cloud twice (LAS 1.4, WKT 2): heights on EPSG:5714
        (MSL height, axis up), and depths on EPSG:5715 (MSL depth, axis down)
        with every Z negated. Physically the same points."""
        from qgis.core import Qgis
        try:
            variant = Qgis.CrsWktVariant.Wkt2_2019
        except AttributeError:                           # QGIS before 3.36
            variant = QgsCoordinateReferenceSystem.WKT2_2019

        def compound(vertical):
            parts = [QgsCoordinateReferenceSystem(f'EPSG:{code}').toWkt(variant)
                     for code in (32631, vertical)]
            return f'COMPOUNDCRS["WGS 84 / UTM zone 31N + EPSG:{vertical}",{parts[0]},{parts[1]}]'

        up = fixtures.legacy_cloud(laspy, point_format=6, version='1.4', wkt_bit=True,
                                   wkt=compound(5714), count=60)
        down = fixtures.legacy_cloud(laspy, point_format=6, version='1.4', wkt_bit=True,
                                     wkt=compound(5715), count=60)
        paths = folder / 'up.las', folder / 'down.las'
        up.write(paths[0])
        PromotionCrsChecks.negated(down).write(paths[1])
        return paths

    @staticmethod
    def negated(cloud):
        """``cloud`` with every Z negated (the same integers) and the z offset
        negated: its z values are the heights of ``cloud`` turned into depths."""
        header = cloud.header
        header.offsets = [header.offsets[0], header.offsets[1], -header.offsets[2]]
        array = cloud.points.array.copy()
        array['Z'] = -array['Z']
        out = laspy.LasData(header)
        out.points = laspy.ScaleAwarePointRecord(array, header.point_format, header.scales,
                                                 header.offsets)
        return out

    class HeightBackend(base.StubBackend):
        """A stand-in model whose classes follow the heights it is given: a
        building (6) above 100.7 m, ground (2) below. A depth fed as it is
        would give only ground."""

        def __init__(self):
            super().__init__()
            self.seen = []

        def predict(self, xyz, progress=None, cancel=None):
            self.seen.append(np.array(xyz, dtype=np.float64))
            return np.where(np.asarray(xyz)[:, 2] > 100.7, 6, 2).astype(np.int32)

    def test_11_depth_axis_gives_the_model_heights_and_keeps_the_z_of_the_file(self):
        """GEO-10 twin: the file whose heights point up and its twin holding
        depths give the model the same heights and get the same classes, in
        one piece, in tiles and streamed, from the panel task and from
        Processing. The output of the twin keeps its own Z values and CRS:
        only the classes change. A warning names the file."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            up, down = self.depth_twins(folder)
            for path, factor in ((up, 1.0), (down, -1.0)):
                units = las_units.resolve_units(laspy.read(path).header)
                self.assertEqual((units.xy_to_m, units.z_to_m), (1.0, factor), path.name)
            self.assertTrue(las_units.resolve_units(laspy.read(down).header).z_down)
            np.testing.assert_allclose(-np.asarray(laspy.read(down).z), np.asarray(laspy.read(up).z), atol=1e-9, rtol=0)
            labels = {}
            for mode in MODES:
                for path in (up, down):
                    with self.subTest(path='task', mode=mode, file=path.name):
                        backend = self.HeightBackend()
                        output = folder / f'{path.stem}_{mode}.las'
                        task = run_task(source=path, output=output, mode=mode,
                                        predict=lambda xyz, progress=None, _b=backend: _b.predict(xyz))
                        seen = np.vstack(backend.seen)
                        self.assertGreater(float(seen[:, 2].min()), 99.9, path.name)
                        written = laspy.read(output)
                        original = laspy.read(path)
                        self.assert_points_kept(original, written)
                        self.assertEqual(fixtures.wkt_of(written.header), fixtures.wkt_of(original.header))
                        labels[(mode, path.stem)] = np.asarray(written.classification).copy()
                        said = [n for n in task.notices if 'points down' in n]
                        self.assertEqual(len(said), 1 if path is down else 0, task.notices)
                        if path is down:
                            self.assertIn('down.las', said[0])
                with self.subTest(compare=mode):
                    np.testing.assert_array_equal(labels[(mode, 'up')], labels[(mode, 'down')])
                    # both classes of the stand-in model: the heights reached it
                    self.assertEqual(len(np.unique(labels[(mode, 'up')])), 2)
            algorithm = processing.ClassifyLidarAlgorithm()
            algorithm.initAlgorithm()
            for stream in (False, True):
                found = {}
                for path in (up, down):
                    with self.subTest(path='Processing', stream=stream, file=path.name), \
                            ExitStack() as stack:
                        backend = self.HeightBackend()
                        base.MlsChecks.processing_patches(None, stack, backend)
                        out = folder / f'processing_{path.stem}_{int(stream)}'
                        out.mkdir()
                        parameters = base.MlsChecks.processing_params(None, algorithm, path, out, stream)
                        parameters[algorithm.UNITS] = 0             # read the CRS
                        parameters[algorithm.OUTPUT_CODES_JSON] = ''
                        feedback = Feedback()
                        result = algorithm.processAlgorithm(parameters, QgsProcessingContext(), feedback)
                        written = laspy.read(result[algorithm.OUTPUT_FILE])
                        self.assert_points_kept(laspy.read(path), written)
                        found[path.stem] = (np.asarray(written.classification).copy(),
                                            np.vstack(backend.seen)[:, 2])
                        said = [w for w in feedback.warnings if 'points down' in w]
                        self.assertEqual(len(said), 1 if path is down else 0, feedback.warnings)
                np.testing.assert_array_equal(found['up'][0], found['down'][0])
                np.testing.assert_allclose(np.sort(found['up'][1]), np.sort(found['down'][1]),
                                           atol=1e-9, rtol=0)
            # LAS 1.2: the vertical CRS named by its GeoTIFF key alone (read through
            # QGIS); the output is promoted to LAS 1.4 with its CRS as WKT, depth kept.
            legacy = {}
            for name, code, sign in (('legacy_up', 5714, 1), ('legacy_down', 5715, -1)):
                cloud = fixtures.legacy_cloud(laspy, fixtures.UTM31N + [(4096, code), (4099, 9001)],
                                              count=60)
                if sign < 0:
                    cloud = self.negated(cloud)
                path = folder / f'{name}.las'
                cloud.write(path)
                units = las_units.resolve_units(laspy.read(path).header)
                self.assertEqual(units.z_to_m, float(sign), (name, units.source))
                backend = self.HeightBackend()
                output = folder / f'{name}_out.las'
                run_task(path, output, 'memory', lambda xyz, progress=None, _b=backend: _b.predict(xyz))
                written = laspy.read(output)
                self.assert_points_kept(laspy.read(path), written)
                again = las_units.resolve_units(written.header)
                self.assertEqual(again.z_to_m, float(sign), (name, fixtures.wkt_of(written.header)))
                legacy[name] = np.asarray(written.classification).copy()
            np.testing.assert_array_equal(legacy['legacy_up'], legacy['legacy_down'])
            self.assertEqual(len(np.unique(legacy['legacy_up'])), 2)
            counts = {f'{mode} {name}': dict(zip(*(part.tolist() for part in
                                                   np.unique(value, return_counts=True))))
                      for (mode, name), value in labels.items()}
            print(f'    depth twin: same classes up and down in every mode; points per class {counts}')

    def test_12_cut_file_is_named_and_nothing_is_written(self):
        """GEO-02: a LAS whose last points were cut off is refused by the
        classifier with its name and both point counts: in Processing as a
        message, never a traceback, and by the panel task; nothing is written."""
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            whole = folder / 'whole.las'
            fixtures.legacy_cloud(laspy, point_format=6, version='1.4', wkt_bit=True,
                                  wkt=QgsCoordinateReferenceSystem('EPSG:32631').toWkt(),
                                  count=300).write(whole)
            data = whole.read_bytes()
            cut = folder / 'cut_survey.las'
            cut.write_bytes(data[: len(data) - 100 * 30])
            out = folder / 'out'
            out.mkdir()
            algorithm = processing.ClassifyLidarAlgorithm()
            algorithm.initAlgorithm()
            base.MlsChecks.processing_patches(None, stack, base.StubBackend())
            parameters = base.MlsChecks.processing_params(None, algorithm, cut, out, False)
            with self.assertRaises(base.QgsProcessingException) as caught:
                algorithm.processAlgorithm(parameters, QgsProcessingContext(), Feedback())
            message = str(caught.exception)
            for words in ('cut_survey.las', '300', '200', 'truncated or damaged', 'Nothing was written'):
                self.assertIn(words, message)
            self.assertNotIn('Traceback', message)
            self.assertEqual(list(out.iterdir()), [])
            with self.assertRaises(safety.TruncatedFileError) as caught:
                run_task(cut, out / 'task.las', 'memory', all_to(5))
            for words in ('cut_survey.las', '300', '200'):
                self.assertIn(words, str(caught.exception))
            self.assertEqual(list(out.iterdir()), [])
            print(f'    cut file: {message}')

    # ---- a CRS that cannot be converted ------------------------------------
    def test_05_crs_that_cannot_be_rewritten_never_stops_the_run_and_is_said(self):
        """A projected CRS code no registry knows (and, below, every other
        check that can fail): the file is classified as any other, the
        promoted output keeps the CRS records of the input as they are, and
        the user is told so in the notices of the run."""
        def crs_records(header):
            return [(r.record_id, r.description, bytes(r.record_data_bytes())) for r in header.vlrs
                    if r.user_id == fixtures.PROJECTION]

        def assert_said(messages, name):
            said = [text for text in messages if 'could not be rewritten' in text]
            self.assertEqual(len(said), 1, messages)
            for part in (f'{name}: the CRS of this file could not be rewritten in the form LAS 1.4 '
                         'requires (', 'QGIS may open it without a CRS',
                         'Layer properties, or Set CRS',
                         'export the file again with a standard CRS before classifying',
                         'The classification results are not affected.'):
                self.assertIn(part, said[0])
            self.assertNotIn('—', said[0])
            return said[0]

        def assert_kept(original, written):
            self.assertEqual((written.point_format.id, str(written.header.version)), (7, '1.4'))
            self.assertEqual(crs_records(written.header), crs_records(original.header))
            self.assertFalse(written.header.global_encoding.wkt)
            self.assertEqual(int(written.header.global_encoding.value),
                             int(original.header.global_encoding.value))
            self.assert_points_kept(original, written)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            fixtures.legacy_cloud(laspy, fixtures.UNKNOWN_PROJECTED).write(source)
            original = laspy.read(source)
            source_bytes = source.read_bytes()
            expected = (np.rint(np.asarray(original.x)).astype(np.int64) - 500000) % 9 + 1
            codes = np.array([0, 2, 3, 5, 6, 64, 65, 66, 14, 1])[expected]
            message = ''
            for mode in MODES:
                for extension in ('.las', '.laz'):
                    with self.subTest(mode=mode, extension=extension):
                        output = folder / (mode + extension)
                        task = run_task(source, output, mode, base.predictions, units='metre')
                        written = laspy.read(output)
                        assert_kept(original, written)
                        np.testing.assert_array_equal(written.classification, codes)
                        message = assert_said(task.notices, 'input.las')
                        self.assertIn('code 1000', message)
                        self.assertTrue(qgis_layer(output, validate=False).isValid())
            print('    warning:', message)
            # Decided before the inference: shown even when the run is cancelled.
            def cancelled(xyz, progress=None, cancel=None):
                raise InterruptedError()
            for mode in MODES:
                with self.subTest(cancelled=mode):
                    task = tasks.ClassificationTask(
                        [source], folder, '_out', MLS.id, 'cuda', 'classification',
                        tile_enabled=mode != 'memory', tile_auto=False, tile_size_m=5, tile_buffer_m=1,
                        tile_streaming=mode == 'streaming', units_override='metre')
                    target = folder / f'cancelled_{mode}.las'
                    try:
                        result = task._process_one(source, target, cancelled, laspy, 0, 100)
                    except (InterruptedError, ValueError):
                        result = None
                    self.assertIsNone(result)
                    self.assertFalse(target.exists())
                    assert_said(task.notices, 'input.las')
            # Processing: the same, as a warning of the algorithm.
            algorithm = processing.ClassifyLidarAlgorithm()
            algorithm.initAlgorithm()
            for stream in (False, True):
                with self.subTest(processing_stream=stream), ExitStack() as stack:
                    backend = base.StubBackend()
                    base.MlsChecks.processing_patches(None, stack, backend)
                    out = folder / f'processing_{stream}'
                    parameters = base.MlsChecks.processing_params(None, algorithm, source, out, stream)
                    parameters[algorithm.OUTPUT_CODES_JSON] = ''
                    feedback = Feedback()
                    result = algorithm.processAlgorithm(parameters, QgsProcessingContext(), feedback)
                    written = laspy.read(result[algorithm.OUTPUT_FILE])
                    assert_kept(original, written)
                    np.testing.assert_array_equal(written.classification, codes)
                    self.assertEqual(assert_said(feedback.warnings, 'input.las'), message)
                    self.assertEqual([t for t in feedback.infos if 'carries the same CRS as WKT' in t], [])
            self.assertEqual(source.read_bytes(), source_bytes)
            # With codes of 31 or lower the file is not promoted: no warning,
            # LAS 1.2 as the input.
            low = {5: 20, 6: 21, 7: 22}
            for mode in MODES:
                with self.subTest(mode=mode, codes='31 or lower'):
                    output = folder / (mode + '_low.las')
                    task = run_task(source, output, mode, all_to(5), codes=low, units='metre')
                    written = laspy.read(output)
                    self.assertEqual((written.point_format.id, str(written.header.version)), (3, '1.2'))
                    self.assertEqual(crs_records(written.header), crs_records(original.header))
                    np.testing.assert_array_equal(written.classification, 20)
                    self.assertEqual(task.notices, [])

        # Every check of the conversion that can fail, in every mode.
        utm_wkt = safety.promoted_crs_wkt(fixtures.legacy_cloud(laspy, fixtures.UTM31N).header)
        failures = (
            ('GDAL reads no CRS', fixtures.UTM31N, (None, frozenset())),
            ('another kind of CRS', fixtures.UTM31N, (utm_wkt, frozenset(['geographic']))),
            ('heights not read', fixtures.UTM31N_NAVD88, (utm_wkt, frozenset(['projected']))),
            ('units differ', fixtures.NEW_YORK_FTUS, (utm_wkt, frozenset(['projected']))),
            ('no WKT round trip', fixtures.UTM31N, safety.CrsConversionError('cannot write it as WKT')),
            ('library error', fixtures.UTM31N, RuntimeError('PROJ: database not found')),
        )
        for label, keys, outcome in failures:
            for mode in MODES:
                with self.subTest(failure=label, mode=mode), tempfile.TemporaryDirectory() as folder, \
                        patch.object(safety, '_wkt_from_geotiff_gdal',
                                     side_effect=outcome if isinstance(outcome, Exception) else None,
                                     return_value=None if isinstance(outcome, Exception) else outcome):
                    folder = Path(folder)
                    source = folder / 'tile.las'
                    fixtures.legacy_cloud(laspy, keys).write(source)
                    original = laspy.read(source)
                    output = folder / 'out.las'
                    task = run_task(source, output, mode, all_to(5))
                    written = laspy.read(output)
                    assert_kept(original, written)
                    np.testing.assert_array_equal(written.classification, 64)
                    assert_said(task.notices, 'tile.las')

    # ---- what must not change ----------------------------------------------
    def test_06_files_that_are_not_promoted_keep_their_crs_records(self):
        def projection(header):
            return [(r.record_id, r.description, bytes(r.record_data_bytes())) for r in header.vlrs
                    if r.user_id == fixtures.PROJECTION]

        wkt = safety.promoted_crs_wkt(
            fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=UTM_ASCII).header)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            # Already LAS 1.4 point format 7 with a WKT record: codes above 31 fit.
            modern = folder / 'modern.las'
            fixtures.legacy_cloud(laspy, point_format=7, version='1.4', wkt=wkt, wkt_bit=True).write(modern)
            # Legacy with GeoTIFF records, codes of 31 or lower: not promoted.
            legacy = folder / 'legacy.las'
            fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=UTM_ASCII).write(legacy)
            for source, codes, version in ((modern, None, (7, '1.4')), (legacy, {5: 20, 6: 21, 7: 22}, (3, '1.2'))):
                original = laspy.read(source)
                for mode in MODES:
                    with self.subTest(source=source.name, mode=mode), \
                            patch.object(safety, '_wkt_from_geotiff_gdal',
                                         side_effect=AssertionError('no CRS conversion expected')) \
                            if source is modern else ExitStack():
                        output = folder / f'{source.stem}_{mode}.las'
                        run_task(source, output, mode, all_to(5), codes=codes)
                        written = laspy.read(output)
                        self.assertEqual((written.point_format.id, str(written.header.version)), version)
                        self.assertEqual(projection(written.header), projection(original.header))
                        self.assertEqual(int(written.header.global_encoding.value),
                                         int(original.header.global_encoding.value))
                        self.assertEqual(qgis_layer(output).crs().authid(), 'EPSG:32631')
                        self.assert_points_kept(original, written)

    def test_07_legacy_file_without_crs_is_promoted_with_the_wkt_bit(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'input.las'
            fixtures.legacy_cloud(laspy).write(source)
            for mode in MODES:
                with self.subTest(mode=mode):
                    output = folder / (mode + '.las')
                    run_task(source, output, mode, all_to(5))
                    written = laspy.read(output)
                    self.assertEqual(written.point_format.id, 7)
                    self.assertTrue(written.header.global_encoding.wkt)
                    self.assertEqual(fixtures.projection_ids(written.header), [])
                    layer = qgis_layer(output, validate=False)
                    self.assertFalse(layer.crs().isValid())
                    pdal = pdal_metadata(output)
                    if pdal is not None:
                        self.assertEqual(pdal, (False, ''))

    # ---- where the conversion runs -----------------------------------------
    def test_08_conversion_in_a_worker_thread_and_without_the_gdal_module(self):
        utm = fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=UTM_ASCII).header
        compound = fixtures.legacy_cloud(laspy, fixtures.UTM31N_NAVD88).header
        custom = fixtures.legacy_cloud(laspy, fixtures.CUSTOM_TM, fixtures.CUSTOM_TM_DOUBLES,
                                       fixtures.CUSTOM_TM_ASCII).header
        expected = safety.promoted_crs_wkt(utm)
        self.assertTrue(expected.startswith('PROJCS["WGS 84 / UTM zone 31N"'))
        # The classification runs in a task thread: the same answer there.
        results = []
        threads = [threading.Thread(target=lambda: results.append(safety.promoted_crs_wkt(utm)))
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, [expected] * 4)
        # GDAL set to raise exceptions (another plugin's choice, and the
        # default of GDAL 4): the same answers and the same refusal.
        from osgeo import gdal
        unknown = fixtures.legacy_cloud(laspy, fixtures.UNKNOWN_PROJECTED).header
        with gdal.ExceptionMgr(useExceptions=True):
            self.assertEqual(safety.promoted_crs_wkt(utm), expected)
            self.assertIn('Custom TM', safety.promoted_crs_wkt(custom))
            with self.assertRaisesRegex(safety.CrsConversionError, 'not a known EPSG code'):
                safety.promoted_crs_wkt(unknown)
        with gdal.ExceptionMgr(useExceptions=False):
            self.assertEqual(safety.promoted_crs_wkt(utm), expected)
            with self.assertRaisesRegex(safety.CrsConversionError, 'not a known EPSG code'):
                safety.promoted_crs_wkt(unknown)
        # A QGIS whose Python has no GDAL module: codes are resolved by QGIS;
        # a CRS given by parameters is not guessed (its records are then kept
        # as they are, with the warning).
        with patch.dict(sys.modules, {'osgeo': None}):
            text = safety.promoted_crs_wkt(utm)
            self.assertEqual(QgsCoordinateReferenceSystem.fromWkt(text).authid(), 'EPSG:32631')
            both = QgsCoordinateReferenceSystem.fromWkt(safety.promoted_crs_wkt(compound))
            self.assertTrue(both.isValid())
            self.assertEqual(horizontal(both).authid(), 'EPSG:32631')
            self.assertIn('NAVD88', both.toWkt())
            with self.assertRaisesRegex(safety.CrsConversionError, 'GDAL Python module'):
                safety.promoted_crs_wkt(custom)
            print('    without the GDAL module: QGIS gives', QgsCoordinateReferenceSystem.fromWkt(text).authid(),
                  'and', both.description())


if __name__ == '__main__':
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
