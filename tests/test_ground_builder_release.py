"""GroundBuilder releases its rasters once the ground is built (core/ground.py).

A streamed run of a model that takes the height above ground keeps the
ground model through the whole inference. The builder's own rasters (the
provisional ground with its slope, the sums and the counts per cell, about
32 bytes per cell of the bounding box) are not needed after ``finish()``
and must not stay in memory with it. The ground itself must stay the same.

Run with the plugin venv Python (numpy, scipy)::

    ~/.qgis_aerial_lidar_classifier/venv_py3.12/Scripts/python.exe -m pytest \
        tests/test_ground_builder_release.py

No QGIS, no GPU, no network.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

ground = load_plugin_module("core.ground")


def _corridor(box=400.0, seed=11):
    """A 30 m wide diagonal strip with raised points, in file coordinates."""
    rng = np.random.default_rng(seed)
    n = int(box * 1.414 * 30 * 2)
    t = rng.uniform(0, 1, n)
    d = rng.uniform(-15, 15, n)
    x = 500000.0 + t * box + d / 1.414
    y = 5600000.0 + t * box - d / 1.414
    z = 50 + 0.02 * t * box + rng.normal(0, 0.05, n)
    z[rng.uniform(0, 1, n) < 0.1] += 8.0
    return np.column_stack([x, y, z])


def _fed_builder(xyz):
    builder = ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0))
    for part in np.array_split(xyz, 3):
        builder.add_lowest(part)
    builder.close_lowest()
    for part in np.array_split(xyz, 3):
        builder.add_ground(part)
    return builder


def _held_bytes(obj, seen=None):
    """Bytes of the numpy arrays an object holds (through its attributes)."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, (list, tuple)):
        return sum(_held_bytes(item, seen) for item in obj)
    if hasattr(obj, "__dict__"):
        return sum(_held_bytes(value, seen) for value in vars(obj).values())
    return 0


def test_finish_releases_the_builder_rasters():
    xyz = _corridor()
    builder = _fed_builder(xyz)
    cells = builder.shape[0] * builder.shape[1]
    before = _held_bytes(builder)
    assert before >= 32 * cells             # sums, counts, provisional dem and slope
    model = builder.finish()
    after = _held_bytes(builder)
    print(f"builder holds {before / cells:.1f} B/cell before finish(), {after / cells:.1f} after")
    assert after < 1024                     # the origin only
    assert model.dem.shape == builder.shape
    assert builder.origin is not None and builder.shape and builder.cell == 1.0


def test_the_ground_is_unchanged():
    """The DEM is the one the earlier code computed from the same sums and counts."""
    xyz = _corridor()
    builder = _fed_builder(xyz)
    sums, counts = builder._sums.copy(), builder._counts.copy()
    valid = counts > 0
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=valid)
    expected = ground._inpaint(mean.reshape(builder.shape), valid.reshape(builder.shape))
    model = builder.finish()
    np.testing.assert_array_equal(model.dem, expected)
    assert np.array_equal(model.slope, ground.GroundModel(expected, np.zeros(2), 1.0).slope)


def test_a_builder_gives_one_ground():
    builder = _fed_builder(_corridor(150.0))
    builder.finish()
    with pytest.raises(RuntimeError, match="already called"):
        builder.finish()
    with pytest.raises(RuntimeError, match="already called"):
        builder.add_ground(np.zeros((1, 3)))
    fresh = ground.GroundBuilder(np.zeros(3), np.ones(3))
    with pytest.raises(RuntimeError, match="close_lowest"):
        fresh.finish()
