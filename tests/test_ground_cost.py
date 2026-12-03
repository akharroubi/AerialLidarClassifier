"""The ground raster of the height above ground: its cost in the memory
plan, and cancel and progress between its steps (core/ground.py,
core/memory.py).

The raster covers the bounding box of the file, empty parts included, so a
long diagonal corridor costs gigabytes of memory and minutes of computing.
The plan counts it, refuses what cannot fit, and the computation stops
between its steps when cancelled. The ground itself must stay the same.

Run with the plugin venv Python (numpy, scipy)::

    ~/.qgis_aerial_lidar_classifier/venv_py3.12/Scripts/python.exe -m pytest tests/test_ground_cost.py

No QGIS, no GPU, no network.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

ground = load_plugin_module("core.ground")
memory = load_plugin_module("core.memory")

GB = 1024 ** 3


def _corridor(box=300.0, seed=3):
    """A 30 m wide diagonal strip with a few raised points, in metres."""
    rng = np.random.default_rng(seed)
    n = int(box * 1.414 * 30 * 2)
    t = rng.uniform(0, 1, n)
    d = rng.uniform(-15, 15, n)
    x = t * box + d / 1.414
    y = t * box - d / 1.414
    z = 50 + 0.02 * x + rng.normal(0, 0.05, n)
    up = rng.uniform(0, 1, n) < 0.05
    z[up] += rng.uniform(5, 30, up.sum())
    return np.column_stack([x + 700000.0, y + 5000000.0, z])


# --- the memory plan ---------------------------------------------------------

def test_raster_cells_follow_the_bounding_box_as_the_ground_sizes_it():
    xyz = _corridor()
    lows, highs = xyz.min(axis=0), xyz.max(axis=0)
    builder = ground.GroundBuilder(lows, highs)
    cells = memory.ground_raster_cells(lows[0], lows[1], highs[0], highs[1], 1.0)
    assert abs(cells - builder.shape[0] * builder.shape[1]) <= builder.shape[0] + builder.shape[1] + 1
    local = (xyz - np.floor(lows)).astype(np.float32)
    shape = ground.smrf(local)[2].dem.shape
    assert abs(cells - shape[0] * shape[1]) <= shape[0] + shape[1] + 1
    # A 10 km box: about 101 million cells whatever the number of points.
    assert memory.ground_raster_cells(0.5, 0.5, 10000.4, 10000.4) == 10001 * 10001


def test_plan_counts_the_ground_raster():
    """30 M points in a 7 km box on a computer with 10 GB available: without
    the raster (4.4 GB) the file fits in one piece and tiled in memory; with
    it, the plan asks for tiling, then streams."""
    available = 10 * GB
    cells = memory.ground_raster_cells(0, 0, 7000, 7000)
    n = 30_000_000
    assert memory.plan_processing(n, 30, False, available=available)[0] == "untiled"
    mode, reason = memory.plan_processing(n, 30, False, available=available, ground_cells=cells)
    assert mode == "too_large"
    assert memory.plan_processing(n, 30, True, available=available)[0] == "tiled"
    assert memory.plan_processing(n, 30, True, available=available,
                                  ground_cells=cells)[0] == "streaming"


def test_plan_refuses_a_ground_that_cannot_fit_in_any_mode():
    cells = memory.ground_raster_cells(0, 0, 10000, 10000)          # about 8.5 GB
    for tiling, streaming in ((False, False), (True, False), (True, True), (False, True)):
        mode, reason = memory.plan_processing(707_000, 30, tiling, force_streaming=streaming,
                                              available=8 * GB, ground_cells=cells)
        assert mode == "ground_too_large"
        assert "bounding box" in reason and "GB" in reason
    # Above the size core.ground handles: refused even with memory to spare.
    huge = memory.ground_raster_cells(0, 0, 25000, 25000)
    mode, reason = memory.plan_processing(1000, 30, True, available=1024 * GB, ground_cells=huge)
    assert mode == "ground_too_large" and "at most 400 million cells" in reason


def test_models_without_the_ground_plan_as_before():
    for args in ((10 ** 9, 30, True), (5000, 30, False), (10 ** 10, 30, True)):
        for streaming in (False, True):
            before = memory.plan_processing(*args, force_streaming=streaming, available=8 * GB)
            assert memory.plan_processing(*args, force_streaming=streaming, available=8 * GB,
                                          ground_cells=0) == before
            assert before[0] != "ground_too_large"


def test_warning_names_the_figures_when_the_raster_is_large():
    small = memory.ground_raster_cells(0, 0, 1000, 1000)
    assert memory.ground_warning(small, 1000, 1000, "a.laz", available=16 * GB) == ""
    big = memory.ground_raster_cells(0, 0, 10000, 10000)
    text = memory.ground_warning(big, 10000, 10000, "corridor.laz", available=16 * GB)
    assert text.startswith("corridor.laz: ")
    assert "10,000 m x 10,000 m" in text and "100 million cells" in text
    assert "8.4 GB" in text and "16.0 GB available" in text
    assert "minutes" in text and "along the line" in text
    assert "—" not in text
    # A smaller raster on a computer with little memory.
    middle = memory.ground_raster_cells(0, 0, 2500, 2500)
    assert memory.ground_warning(middle, 2500, 2500, available=16 * GB) == ""
    assert memory.ground_warning(middle, 2500, 2500, available=2 * GB) != ""


# --- the ground stays the same, and can be cancelled --------------------------

def _builder_ground(xyz):
    builder = ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0))
    for part in np.array_split(xyz, 3):
        builder.add_lowest(part)
    builder.close_lowest()
    for part in np.array_split(xyz, 3):
        builder.add_ground(part)
    return builder.finish()


def test_watching_changes_nothing_in_the_ground():
    xyz = _corridor()
    local = (xyz - np.floor(xyz.min(axis=0))).astype(np.float32)
    plain = ground.smrf(local)
    seen = []
    with ground.watch(lambda: False, seen.append):
        watched = ground.smrf(local)
    np.testing.assert_array_equal(plain[0], watched[0])
    np.testing.assert_array_equal(plain[1], watched[1])
    np.testing.assert_array_equal(plain[2].dem, watched[2].dem)
    assert seen and seen == sorted(seen) and seen[-1] == 1.0 and seen[0] == 0.0
    model = _builder_ground(xyz)
    seen = []
    with ground.watch(lambda: False, seen.append):
        watched_model = _builder_ground(xyz)
    np.testing.assert_array_equal(model.dem, watched_model.dem)
    assert seen and min(seen) == 0.0 and max(seen) == 1.0


@pytest.mark.parametrize("after", [1, 5, 12, 30])
def test_smrf_stops_between_its_steps_when_cancelled(after):
    xyz = _corridor()
    local = (xyz - np.floor(xyz.min(axis=0))).astype(np.float32)
    asked = []

    def cancel():
        asked.append(1)
        return len(asked) > after

    with ground.watch(cancel), pytest.raises(InterruptedError):
        ground.smrf(local)
    assert len(asked) == after + 1          # stopped at the first check after the cancel


def test_builder_steps_stop_when_cancelled():
    xyz = _corridor()
    builder = ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0))
    builder.add_lowest(xyz)
    asked = []

    def cancel():
        asked.append(1)
        return len(asked) > 4

    with ground.watch(cancel), pytest.raises(InterruptedError):
        builder.close_lowest()
    builder = ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0))
    builder.add_lowest(xyz)
    builder.close_lowest()
    builder.add_ground(xyz)
    with ground.watch(lambda: True), pytest.raises(InterruptedError):
        builder.finish()


def test_without_a_watch_nothing_is_asked():
    xyz = _corridor(120)
    local = (xyz - np.floor(xyz.min(axis=0))).astype(np.float32)
    ground.smrf(local)                    # no watch: runs to the end
    with ground.watch(lambda: True):
        pass
    ground.smrf(local)                    # the watch ended with its block


# --- a raster with a single row or column ------------------------------------
# A cloud narrower than one ground cell (a strip of points along a wall, a
# single scan line, a small sample) gives a raster of one row, one column or
# one cell. The plan accepts it, so the ground must be computed, with the
# same answer in memory (smrf) and streamed (GroundBuilder). 1.3.5 stopped
# there on numpy's gradient.

def _strip(shape, slope=0.0, seed=11):
    """A strip 99 m long and 0.4 m wide: flat or sloping ground at 10 m, and
    an object 3 m high between 40 and 45 m along it. ``shape``: "row" (along
    X), "column" (along Y) or "cell" (0.4 m by 0.4 m, no object)."""
    rng = np.random.default_rng(seed)
    along = np.sort(np.concatenate([[0.1, 99.05], rng.uniform(0.1, 99.0, 598)]))
    across = rng.uniform(0.1, 0.5, along.size)
    z = 10.0 + slope * along
    z[(along >= 40.0) & (along < 45.0)] += 3.0
    if shape == "cell":
        along = rng.uniform(0.1, 0.5, along.size)
        z = np.full(along.size, 10.0) + rng.uniform(0.0, 0.02, along.size)
    x, y = (along, across) if shape != "column" else (across, along)
    return np.column_stack([x, y, z])


@pytest.mark.parametrize("shape,raster", [("row", (1, 100)), ("column", (100, 1)),
                                          ("cell", (1, 1))])
def test_cloud_narrower_than_one_cell_gets_its_ground_in_both_paths(shape, raster):
    xyz = _strip(shape)
    lows, highs = xyz.min(axis=0), xyz.max(axis=0)
    cells = memory.ground_raster_cells(lows[0], lows[1], highs[0], highs[1])
    assert cells == raster[0] * raster[1]
    assert memory.plan_processing(len(xyz), 34, False, available=4 * GB,
                                  ground_cells=cells) == ("untiled", "")
    # In the coordinates the model backend uses (float32 from the floor of
    # the minimum), which are also those of the streamed ground.
    local = (xyz - np.floor(lows)).astype(np.float32)
    is_ground, hag, model = ground.smrf(local)
    assert model.dem.shape == raster and model.slope.shape == raster
    np.testing.assert_array_equal(model.slope, 0.0)       # flat ground
    along = xyz[:, 1] if shape == "column" else xyz[:, 0]
    raised = (along >= 40.0) & (along < 45.0) if shape != "cell" else np.zeros(len(xyz), bool)
    assert is_ground[~raised].all() and not is_ground[raised].any()
    assert np.abs(hag[~raised]).max() < 0.05
    if raised.any():
        np.testing.assert_allclose(hag[raised], 3.0, atol=1e-5)
    streamed = _builder_ground(xyz)
    assert streamed.dem.shape == raster
    np.testing.assert_allclose(streamed.dem, model.dem, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(streamed.slope, 0.0)
    np.testing.assert_allclose(streamed.hag(local), hag, rtol=0, atol=1e-6)


def test_single_row_keeps_the_slope_along_it_and_none_across():
    xyz = _strip("row", slope=0.05)
    model = ground.smrf(xyz)[2]
    assert model.dem.shape == (1, 100)
    np.testing.assert_allclose(model.slope[0, 5:35], 0.05, atol=0.01)


def test_single_row_equals_the_same_row_repeated():
    # The filter repeats the raster edges in every step, so one row stands
    # for the same row repeated: the ground of the strip must be the ground
    # of two identical strips side by side, where numpy computes the
    # gradient across (zero).
    xyz = _strip("row", slope=0.05)
    twice = np.vstack([xyz, xyz + [0.0, 1.0, 0.0]])
    one_ground, one_hag, one = ground.smrf(xyz)
    two_ground, two_hag, two = ground.smrf(twice)
    assert one.dem.shape == (1, 100) and two.dem.shape == (2, 100)
    np.testing.assert_array_equal(two.dem[0], two.dem[1])
    np.testing.assert_allclose(one.dem[0], two.dem[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(one.slope[0], two.slope[0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(one_ground, two_ground[:len(xyz)])
    np.testing.assert_allclose(one_hag, two_hag[:len(xyz)], rtol=0, atol=1e-6)


def test_slope_of_a_raster_with_rows_and_columns_is_unchanged():
    rng = np.random.default_rng(2)
    for shape in ((2, 2), (2, 9), (7, 2), (40, 31)):
        dem = rng.normal(100.0, 3.0, shape)
        gy, gx = np.gradient(dem, 1.0)
        np.testing.assert_array_equal(ground.GroundModel(dem, (0.0, 0.0), 1.0).slope,
                                      np.hypot(gx, gy))
