"""Release regressions runnable with the plugin Python, without QGIS."""
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import types
import unittest
from unittest.mock import patch

import laspy
import numpy as np
from _load import load_plugin_module
from read_only_folder import read_only_folder

safety = load_plugin_module('utils.output_safety')
weights = load_plugin_module('utils.weights')
registry = load_plugin_module('core.registry')


class ReleaseSafety(unittest.TestCase):
    def test_batch_alias_and_duplicate_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, link = [Path(folder) / n for n in ('a.las', 'a_out.las', 'link.las')]
            a.write_bytes(b'a'); b.write_bytes(b'b')
            with self.assertRaises(ValueError):
                safety.validate_output_paths([a, b], [b, Path(folder) / 'b_out.las'])
            os.link(a, link)
            with self.assertRaises(ValueError):
                safety.validate_output_paths([a], [link])
            with self.assertRaises(ValueError):
                safety.validate_output_paths([a], [b, b])
            self.assertEqual(a.read_bytes(), b'a')
            self.assertEqual(b.read_bytes(), b'b')

    def test_two_inputs_with_one_result_are_both_named(self):
        """1.8.1: 'Use separate output folders' named neither of them, and the
        panel has one output folder."""
        with tempfile.TemporaryDirectory() as folder:
            tile, copy = Path(folder) / 'tile_1.laz', Path(folder) / 'tile_1.copc.laz'
            result = Path(folder) / 'tile_1_classified.laz'
            with self.assertRaises(ValueError) as caught:
                safety.validate_output_paths([tile, copy], [result, result])
            said = str(caught.exception)
            self.assertIn('Two inputs have the same output: tile_1.laz and tile_1.copc.laz', said)
            self.assertIn('Remove one of them from the list', said)
            # The same name in two folders: told apart by their folders.
            one, other = Path(folder) / 'a' / 't.laz', Path(folder) / 'b' / 't.laz'
            with self.assertRaises(ValueError) as caught:
                safety.validate_output_paths([one, other], [result, result])
            self.assertIn(f'{one} and {other}', str(caught.exception))

    def test_every_path_of_a_batch_is_resolved_once(self):
        """1.8.1: every file was compared with every other one, two paths
        resolved on the disk each time: more than ten minutes for 300 tiles."""
        with tempfile.TemporaryDirectory() as folder:
            inputs = [Path(folder) / f'tile_{n}.laz' for n in range(12)]
            outputs = [Path(folder) / 'out' / f'tile_{n}_classified.laz' for n in range(12)]
            resolved = []
            real = Path.resolve

            def resolve(path, *args, **kwargs):
                resolved.append(path)
                return real(path, *args, **kwargs)
            with patch.object(Path, 'resolve', resolve):
                safety.validate_output_paths(inputs, outputs)
            self.assertLessEqual(len(resolved), len(inputs) + len(outputs))
            # Cancel is looked at meanwhile.
            with self.assertRaises(InterruptedError):
                safety.validate_output_paths(inputs, outputs, lambda: True)

    def test_a_folder_that_takes_no_file_is_refused_at_once(self):
        """1.8.1: on Windows tempfile tried two thousand million names in such
        a folder (here twenty, so that this check ends with the old code)."""
        with tempfile.TemporaryDirectory() as folder, patch.object(tempfile, 'TMP_MAX', 20):
            shared = Path(folder) / 'shared'
            shared.mkdir()
            target = shared / 'result.laz'
            target.write_bytes(b'good')
            with read_only_folder(shared):
                with self.assertRaises(PermissionError) as caught:
                    with safety.atomic_output_path(target) as temporary:
                        temporary.write_bytes(b'new')
                self.assertIn(str(shared), str(caught.exception))
                self.assertIn('Choose another output folder', str(caught.exception))
                for subfolder in (False, True):
                    with self.assertRaises(safety.OutputFolderError):
                        safety.require_writable_folder(shared, subfolder=subfolder)
                # A folder that would have to be made in it.
                with self.assertRaises(safety.OutputFolderError):
                    safety.require_writable_folder(shared / 'results')
            self.assertEqual(target.read_bytes(), b'good')
            for subfolder in (False, True):
                safety.require_writable_folder(shared / 'made' / 'now', subfolder=subfolder)
            self.assertEqual(list((shared / 'made' / 'now').iterdir()), [])
            self.assertEqual(sorted(path.name for path in shared.iterdir()), ['made', 'result.laz'])

    def test_a_result_has_the_permissions_of_any_new_file(self):
        """1.8.1: on Linux and macOS only its maker could read a result (the
        file of tempfile.mkstemp), and a file the group could read became
        private when it was written again."""
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'result.laz'
            with patch.object(tempfile, 'mkstemp', side_effect=AssertionError('private file')):
                with safety.atomic_output_path(target) as temporary:
                    temporary.write_bytes(b'one')
            if os.name == 'nt':
                # Stand-in for the other systems: what is asked of them.
                target.write_bytes(b'one')
                asked = []
                new = Path(folder) / 'new.laz'
                new.write_bytes(b'two')
                with patch.object(safety.os, 'chmod', lambda path, mode: asked.append((path, mode))):
                    safety._keep_permissions(new, target, system='nt')
                    self.assertEqual(asked, [])
                    safety._keep_permissions(new, target, system='posix')
                    self.assertEqual(asked, [(str(new), stat.S_IMODE(os.stat(target).st_mode))])
                    asked.clear()
                    safety._keep_permissions(new, Path(folder) / 'none.laz', system='posix')
                    self.assertEqual(asked, [])        # nothing is replaced: a new file
                with patch.object(safety.os, 'chmod', side_effect=PermissionError('no modes here')):
                    safety._keep_permissions(new, target, system='posix')      # not a failure
                return
            mask = os.umask(0o022)
            try:
                for expected in (0o644, 0o664, 0o600):
                    if expected != 0o644:
                        os.chmod(target, expected)
                    with safety.atomic_output_path(target) as temporary:
                        temporary.write_bytes(b'two')
                    self.assertEqual(stat.S_IMODE(os.stat(target).st_mode), expected)
            finally:
                os.umask(mask)

    def test_atomic_failure_retains_existing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'result.laz'
            target.write_bytes(b'good')
            with self.assertRaises(InterruptedError):
                with safety.atomic_output_path(target) as temporary:
                    self.assertEqual(temporary.suffix, '.laz')
                    temporary.write_bytes(b'partial')
                    raise InterruptedError()
            self.assertEqual(target.read_bytes(), b'good')
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_standard_dimensions_cannot_be_label_fields(self):
        for name in ('X', 'x', 'red', 'intensity', 'gps_time', 'scan_angle_rank'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safety.validate_label_field(laspy.PointFormat(6), name, laspy)

    def test_incompatible_extra_fields_rejected(self):
        for dtype, options in [('float64', {}), ('3int16', {}), ('uint64', {'scales': [.01], 'offsets': [0]})]:
            h = laspy.LasHeader(point_format=6, version='1.4')
            h.add_extra_dim(laspy.ExtraBytesParams(name='labels', type=dtype, **options))
            with self.assertRaises(ValueError):
                safety.validate_label_field(h.point_format, 'labels', laspy)

    def test_raw_classes_and_unmapped_rejection(self):
        ids = np.array([3, 4, 6], dtype=np.int32)
        mapping = registry.LITEPT_L_DALES.class_mapping
        np.testing.assert_array_equal(safety.label_values(ids, mapping, True), ids)
        np.testing.assert_array_equal(safety.label_values(ids, mapping), [1, 1, 1])
        with self.assertRaises(ValueError):
            safety.label_values(np.array([0]), mapping)
        with self.assertRaises(ValueError):
            safety.checked_predictions(np.array([1]), 2)

    def test_added_dimension_preserves_scaled_uint64_bytes(self):
        h = laspy.LasHeader(point_format=6, version='1.4')
        h.add_extra_dim(laspy.ExtraBytesParams(name='scaled', type='uint64', scales=[.001], offsets=[100]))
        d = laspy.LasData(h)
        d.points = laspy.ScaleAwarePointRecord.zeros(9, header=h)
        original = np.uint64(2**63) + np.arange(9, dtype=np.uint64)
        d.points.array['scaled'] = original
        safety.add_extra_dim_preserving_raw(d, laspy.ExtraBytesParams(name='labels', type='int32'))
        np.testing.assert_array_equal(d.points.array['scaled'], original)

    def test_upgrade_preserves_rgb_and_legacy_angle(self):
        for source, target in [(1, 6), (3, 7), (5, 10)]:
            h = laspy.LasHeader(point_format=source, version='1.3')
            d = laspy.LasData(h)
            d.points = laspy.ScaleAwarePointRecord.zeros(3, header=h)
            d.scan_angle_rank = [-89, 1, 89]
            if source in (3, 5):
                d.red = [123, 456, 789]
            new = safety.upgrade_header_preserving_fields(h, laspy)
            converted = safety.convert_points_preserving_fields(d.points, new.point_format, new.scales, new.offsets, laspy)
            self.assertEqual(new.point_format.id, target)
            np.testing.assert_array_equal(converted['scan_angle_rank'], d.scan_angle_rank)
            np.testing.assert_allclose(converted.scan_angle * .006, d.scan_angle_rank, atol=.0031)
            if source in (3, 5):
                np.testing.assert_array_equal(converted.red, d.red)

    def test_scoped_enum_prefers_scoped_then_legacy(self):
        compat = load_plugin_module('utils.compat')

        class Scoped:
            class Flag:
                CanCancel = 1
            CanCancel = 2

        class Legacy:
            CanCancel = 3

        self.assertEqual(compat.scoped_enum(Scoped, 'Flag', 'CanCancel'), 1)
        self.assertEqual(compat.scoped_enum(Legacy, 'Flag', 'CanCancel'), 3)

    def test_provenance_record_replaced_per_field(self):
        import json
        spec = registry.LITEPT_L_DALES
        h = laspy.LasHeader(point_format=6, version='1.4')
        safety.add_label_metadata(h, spec, 'classification')
        safety.add_label_metadata(h, spec, 'ai_label')
        safety.add_label_metadata(h, spec, 'classification')  # re-run
        records = [json.loads(bytes(v.record_data).decode()) for v in h.vlrs
                   if v.user_id == 'AerialLiDAR']
        self.assertEqual(sorted(r['field'] for r in records), ['ai_label', 'classification'])

    def test_verdict_is_never_reused_for_a_file_rewritten_at_once(self):
        """Same size, same clock tick: the remembered verdict must not answer
        for the new content (200 rewrites, none may be reported as verified)."""
        digest = hashlib.sha256(b'approved').hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            stale = 0
            for trial in range(200):
                p = Path(folder) / f'w{trial}.pth'
                p.write_bytes(b'approved')
                self.assertTrue(weights.is_verified(p, digest))
                p.write_bytes(b'tampered')
                stale += bool(weights.is_verified(p, digest))
            self.assertEqual(stale, 0)

    def test_verdict_is_remembered_only_for_a_settled_file(self):
        digest = hashlib.sha256(b'approved').hexdigest()
        reads = []
        real = weights.digest_stream

        def counting(stream):
            reads.append(1)
            return real(stream)

        with tempfile.TemporaryDirectory() as folder, patch.object(weights, 'digest_stream', counting):
            p = Path(folder) / 'weights.pth'
            p.write_bytes(b'approved')
            # Just written: hashed at every call, nothing remembered.
            self.assertTrue(weights.is_verified(p, digest))
            self.assertTrue(weights.is_verified(p, digest))
            self.assertEqual(len(reads), 2)
            # Not written for ten seconds: hashed once, then remembered.
            old = p.stat().st_mtime_ns - 10_000_000_000
            os.utime(p, ns=(old, old))
            self.assertTrue(weights.is_verified(p, digest))
            self.assertTrue(weights.is_verified(p, digest))
            self.assertTrue(weights.is_verified(p, digest))
            self.assertEqual(len(reads), 3)
            # Any later change has another time or size: hashed again, refused.
            p.write_bytes(b'tampered')
            self.assertFalse(weights.is_verified(p, digest))
            self.assertEqual(len(reads), 4)
            # A time in the future never settles.
            p.write_bytes(b'approved')
            future = p.stat().st_mtime_ns + 60_000_000_000
            os.utime(p, ns=(future, future))
            before = len(reads)
            self.assertTrue(weights.is_verified(p, digest))
            self.assertTrue(weights.is_verified(p, digest))
            self.assertEqual(len(reads), before + 2)

    def test_file_changed_while_it_is_hashed_is_not_remembered(self):
        digest = hashlib.sha256(b'approved').hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'weights.pth'
            p.write_bytes(b'approved')
            old = p.stat().st_mtime_ns - 10_000_000_000
            os.utime(p, ns=(old, old))
            real = weights.digest_stream

            def racing(stream):
                value = real(stream)
                later = old + 5_000_000_000
                os.utime(p, ns=(later, later))        # the file is touched during the read
                return value

            with patch.object(weights, 'digest_stream', racing):
                self.assertTrue(weights.is_verified(p, digest))
            self.assertEqual([key for key in weights._validation_cache if key[0] == str(p.resolve())], [])

    def test_load_guard_mismatch_drops_the_remembered_verdict(self):
        digest = hashlib.sha256(b'approved').hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'weights.pth'
            p.write_bytes(b'approved')
            old = p.stat().st_mtime_ns - 10_000_000_000
            os.utime(p, ns=(old, old))
            self.assertTrue(weights.is_verified(p, digest))
            key = (str(p.resolve()), digest)
            self.assertIn(key, weights._validation_cache)
            # Same size and the same time put back: only the content differs.
            p.write_bytes(b'tampered')
            os.utime(p, ns=(old, old))
            with patch.object(registry, 'get_model', return_value=types.SimpleNamespace(weights_sha256=digest)):
                with self.assertRaises(ValueError):
                    with weights.verified_weights(p, 'test'):
                        self.fail('tampered weights opened')
            self.assertNotIn(key, weights._validation_cache)
            self.assertFalse(weights.is_verified(p, digest))

    def test_corrupted_cached_weights_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'weights.pth'
            p.write_bytes(b'approved')
            digest = hashlib.sha256(b'approved').hexdigest()
            with patch.object(registry, 'get_model', return_value=types.SimpleNamespace(weights_sha256=digest)):
                self.assertTrue(weights.is_verified(p, digest))
                with weights.verified_weights(p, 'test') as stream:
                    self.assertEqual(stream.read(), b'approved')
                p.write_bytes(b'tampered')
                self.assertFalse(weights.is_verified(p, digest))
                with self.assertRaises(ValueError):
                    with weights.verified_weights(p, 'test'):
                        self.fail('tampered weights opened')


if __name__ == '__main__':
    unittest.main(verbosity=2)
