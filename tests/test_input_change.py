"""Regression tests of the input-change guard (utils/output_safety.py).

A run reads its input several times (streaming reads it four times); the
guard refuses to publish when another program rewrote the input in
between. Size and modification time alone missed rewrites of the same size
within one tick of the file system clock. Here a rewrite within the same
tick is modelled by putting the modification time back with os.utime.

Run with the plugin venv Python (numpy)::

    ~/.qgis_aerial_lidar_classifier/venv_py3.12/Scripts/python.exe -m pytest tests/test_input_change.py

No QGIS, no GPU, no network.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

safety = load_plugin_module("utils.output_safety")

MIB = 1024 * 1024


def _write(path, data):
    with open(path, "wb") as stream:
        stream.write(data)


def _patch(path, offset, data):
    with open(path, "r+b") as stream:
        stream.seek(offset)
        stream.write(data)


def _same_tick(path, signature):
    """Give ``path`` back the modification time of ``signature``."""
    os.utime(path, ns=(signature[1], signature[1]))


def _refused(path, signature):
    try:
        safety.require_unchanged(path, signature)
    except RuntimeError as exc:
        assert "changed during the run" in str(exc)
        return True
    return False


def test_unchanged_file_is_accepted(tmp_path):
    source = tmp_path / "in.las"
    _write(source, os.urandom(3 * MIB))
    signature = safety.file_signature(source)
    source.read_bytes()
    for _ in range(5):
        safety.require_unchanged(source, signature)


def test_signature_keeps_size_and_mtime_first(tmp_path):
    source = tmp_path / "in.las"
    _write(source, b"12345")
    signature = safety.file_signature(source)
    stat = os.stat(source)
    assert signature[0] == stat.st_size
    assert signature[1] == stat.st_mtime_ns


def test_small_same_size_rewrite_in_same_tick_is_refused(tmp_path):
    source = tmp_path / "in.las"
    _write(source, b"AAAAAAAA")
    signature = safety.file_signature(source)
    _write(source, b"BBBBBBBB")
    _same_tick(source, signature)
    assert _refused(source, signature)


def test_rapid_small_rewrites_are_refused(tmp_path):
    """The review's probe: eight-byte files rewritten at once, same size."""
    source = tmp_path / "in.las"
    missed = 0
    for i in range(200):
        _write(source, i.to_bytes(8, "little"))
        signature = safety.file_signature(source)
        _write(source, (i + 1000).to_bytes(8, "little"))
        missed += not _refused(source, signature)
    assert missed == 0


def test_header_rewrite_of_large_file_in_same_tick_is_refused(tmp_path):
    source = tmp_path / "in.las"
    _write(source, os.urandom(16 * MIB))
    signature = safety.file_signature(source)
    _patch(source, 107, b"\x01\x02\x03\x04")  # point count area of a LAS header
    _same_tick(source, signature)
    assert _refused(source, signature)


def test_end_of_large_file_rewrite_in_same_tick_is_refused(tmp_path):
    source = tmp_path / "in.las"
    _write(source, os.urandom(16 * MIB))
    signature = safety.file_signature(source)
    _patch(source, 16 * MIB - 10, b"\x00" * 10)
    _same_tick(source, signature)
    assert _refused(source, signature)


def test_replaced_file_with_same_size_and_times_is_refused(tmp_path):
    """Another file moved over the input, its times copied from the input."""
    source = tmp_path / "in.las"
    other = tmp_path / "other.las"
    _write(source, b"A" * 4096)
    signature = safety.file_signature(source)
    _write(other, b"B" * 4096)
    os.replace(other, source)
    _same_tick(source, signature)
    assert _refused(source, signature)


def test_replaced_file_with_same_content_is_refused_where_file_numbers_exist(tmp_path):
    source = tmp_path / "in.las"
    other = tmp_path / "other.las"
    _write(source, b"A" * 4096)
    signature = safety.file_signature(source)
    if not os.stat(source).st_ino:
        pytest.skip("this file system gives no file numbers")
    _write(other, b"A" * 4096)
    os.replace(other, source)
    _same_tick(source, signature)
    assert _refused(source, signature)


def test_missing_file_numbers_do_not_refuse(tmp_path):
    """Some network drives give 0 for the file and volume numbers."""
    source = tmp_path / "in.las"
    _write(source, b"12345678")
    signature = list(safety.file_signature(source))
    without_numbers = list(signature)
    without_numbers[3] = without_numbers[4] = 0
    safety.require_unchanged(source, without_numbers)
    assert safety._signatures_match(without_numbers, signature)
    if signature[3]:
        other_numbers = list(signature)
        other_numbers[3] += 1
        assert not safety._signatures_match(other_numbers, signature)


def test_growing_file_is_refused(tmp_path):
    source = tmp_path / "in.las"
    _write(source, b"12345678")
    signature = safety.file_signature(source)
    with open(source, "ab") as stream:
        stream.write(b"9")
    _same_tick(source, signature)
    assert _refused(source, signature)


def test_unreadable_file_is_reported(tmp_path):
    source = tmp_path / "in.las"
    _write(source, b"12345678")
    signature = safety.file_signature(source)
    source.unlink()
    with pytest.raises(RuntimeError, match="no longer readable"):
        safety.require_unchanged(source, signature)


@pytest.mark.parametrize("size", [0, 1, 6 * MIB, 6 * MIB + 1, 2 * 1024 ** 3, 10 ** 12 + 3])
def test_sample_ranges_stay_in_the_file_and_small(size):
    ranges = safety._sample_ranges(size)
    assert all(0 <= start and start + length <= size for start, length in ranges)
    assert sum(length for _, length in ranges) <= size
    assert sum(length for _, length in ranges) <= 6 * MIB + 64 * 1024
    if size <= safety._SAMPLE_WHOLE:
        assert ranges == [(0, size)]
    else:
        assert ranges[0] == (0, MIB)
        assert ranges[-1] == (size - MIB, MIB)
        starts = [start for start, _ in ranges]
        assert starts == sorted(starts)


def test_refusal_does_not_claim_every_change_is_detected():
    text = (safety.file_signature.__doc__ or "") + (safety.require_unchanged.__doc__ or "")
    assert "still missed" in text
