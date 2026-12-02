"""Power lines backend contracts, without a GPU.

The Power lines model takes the height above ground as its second input.
These tests cover the ground filter, the ground of a whole file built in
parts, and the rule that every tile of a file reads its heights from that
one ground, so that a tiled run gives the labels of an untiled run.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import PLUGIN_ROOT, load_plugin_module


CARD = PLUGIN_ROOT / "core" / "litept_l_power_20cm.json"
RAIL_CARD = PLUGIN_ROOT / "core" / "litept_l_rail_5cm.json"
ORIGIN = np.array([500000.0, 5400000.0, 0.0])


def _backend(card=CARD):
    return load_plugin_module("core.backends.litept").LitePTBackend(card, "unused.pt")


def _scene(n=60000, size=120.0, seed=0):
    """A sloping ground with a 30 x 20 m building 8 m high and returns 12 m up (wires)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, size, (n, 2))
    terrain = 100.0 + 0.03 * xy[:, 0] + 2.0 * np.sin(xy[:, 1] / 25.0)
    z = terrain + rng.normal(0, 0.03, n)
    roof = (xy[:, 0] > 40) & (xy[:, 0] < 70) & (xy[:, 1] > 50) & (xy[:, 1] < 70)
    z[roof] = terrain[roof] + 8.0
    wire = (~roof) & (rng.random(n) < 0.01)
    z[wire] = terrain[wire] + 12.0
    return np.column_stack([xy, z]) + ORIGIN, roof, wire


def _by_height(coord, heights=None):
    """A stand-in network: the class is read from the height input alone."""
    assert heights is not None, "the Power lines model must be given heights"
    classes = np.digitize(heights, [0.5, 5.0, 10.0])          # ground, low, building, wire
    probabilities = np.zeros((len(coord), 6), dtype=np.float32)
    probabilities[np.arange(len(coord)), classes] = 1.0
    return probabilities


def test_card_keeps_the_released_inference_settings():
    backend = _backend()
    assert backend.num_classes == 6
    assert backend.in_channels == 2
    assert backend.grid_size == 0.2
    assert (backend.points_per_crop, backend.max_radius, backend.center_spacing) == (250000, 50.0, 45.0)
    assert backend.amp is False
    assert backend.needs_ground
    assert backend.height_range == (-5.0, 150.0)
    assert backend.card["class_names"] == ["ground", "vegetation", "building", "wire", "pole", "other"]
    # Same network as the other LitePT-L models, with a 6-class head.
    assert backend.architecture == _backend(RAIL_CARD).architecture


def test_reduced_memory_never_expands_the_crops():
    for memory_gb, expected in [(6, 100000), (7.49, 100000), (12.49, 160000), (16, 250000), (24, 250000),
                                (0, 250000)]:
        backend = _backend()
        backend._configure_crop_budget(memory_gb)
        assert backend.points_per_crop == expected
        assert backend.max_radius <= 50.0 and backend.center_spacing <= 45.0
        # Less context per crop is kept for the visible summary of the run.
        assert bool(backend.notices) == (expected < 250000), (memory_gb, backend.notices)
        assert all("less context" in notice for notice in backend.notices)


def test_the_other_models_do_not_compute_a_ground():
    backend = _backend(RAIL_CARD)
    xyz, _roof, _wire = _scene(2000)
    assert not backend.needs_ground
    backend.prepare_ground(xyz)
    assert backend.ground is None
    assert backend.ground_builder(xyz.min(axis=0), xyz.max(axis=0)) is None


def test_heights_above_ground_of_a_simple_scene():
    ground = load_plugin_module("core.ground")
    xyz, roof, wire = _scene()
    local = (xyz - np.floor(xyz.min(axis=0))).astype(np.float32)
    is_ground, heights, _model = ground.smrf(local)
    terrain = ~roof & ~wire
    assert is_ground[terrain].mean() > 0.98
    assert not is_ground[roof].any() and not is_ground[wire].any()
    assert np.abs(heights[terrain]).max() < 0.5
    # Away from the walls, where the surface under the roof is interpolated.
    assert np.abs(np.median(heights[roof]) - 8.0) < 0.5
    assert np.abs(np.median(heights[wire]) - 12.0) < 0.3


def test_a_ground_built_in_parts_is_the_ground_of_the_whole_cloud():
    ground = load_plugin_module("core.ground")
    xyz, _roof, _wire = _scene()
    origin = np.floor(xyz.min(axis=0))
    local = (xyz - origin).astype(np.float32)
    _is_ground, expected, _model = ground.smrf(local)
    builder = ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0))
    assert np.array_equal(builder.origin, origin)
    parts = np.array_split(np.random.default_rng(3).permutation(len(xyz)), 9)   # another order, nine parts
    for part in parts:
        builder.add_lowest(xyz[part])
    with pytest.raises(RuntimeError):
        ground.GroundBuilder(xyz.min(axis=0), xyz.max(axis=0)).add_ground(xyz[:10])   # rounds in order
    builder.close_lowest()
    for part in parts:
        builder.add_ground(xyz[part])
    heights = builder.finish().hag(local)
    assert np.abs(heights - expected).max() < 1e-4
    with pytest.raises(ValueError):
        ground.GroundBuilder([0, 0, 0], [30000, 30000, 10])        # more cells than one raster may hold
    with pytest.raises(ValueError):
        ground.GroundBuilder([0, 0, 0], [np.inf, 10, 10])


def test_crop_features_are_a_constant_and_the_clipped_height():
    module = load_plugin_module("core.backends.litept")
    coord = np.array([[0, 0, 3.0], [1, 0, 4.0], [0, 1, 9.0]], dtype=np.float32)
    heights = np.array([-20.0, 7.0, 500.0], dtype=np.float32)
    packed = module._prepare_crop(coord, 0.2, heights, (-5.0, 150.0))
    assert packed["feat"].shape == (3, 2)
    assert sorted(packed["feat"][:, 1].tolist()) == [-5.0, 7.0, 150.0]
    assert (packed["feat"][:, 0] == 1.0).all()
    # Without heights (the other models): the height above the lowest point of the crop.
    packed = module._prepare_crop(coord, 0.2)
    assert sorted(packed["feat"][:, 1].tolist()) == [0.0, 1.0, 6.0]


def test_tiles_of_a_file_read_their_heights_from_one_ground():
    backend = _backend()
    backend.model = (None, None)                 # loaded, as far as predict() is concerned
    backend._forward_crop = _by_height
    xyz, roof, wire = _scene()
    whole = backend.predict(xyz)
    assert set(np.unique(whole)) <= {1, 2, 3, 4}
    assert (whole[wire] == 4).mean() > 0.99      # the wires, 12 m above the ground
    assert (whole[~roof & ~wire] == 1).mean() > 0.99
    # The file in four tiles, each with a buffer, as the plugin cuts them.
    backend.set_reference_origin(xyz.min(axis=0))
    backend.prepare_ground(xyz)
    assert backend.ground is not None
    tiled = np.zeros(len(xyz), dtype=np.int32)
    low = xyz[:, :2].min(axis=0)
    for i in range(2):
        for j in range(2):
            x0, y0 = low[0] + 60.0 * i, low[1] + 60.0 * j
            core = (xyz[:, 0] >= x0) & (xyz[:, 0] < x0 + 60) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y0 + 60)
            inside = ((xyz[:, 0] >= x0 - 30) & (xyz[:, 0] < x0 + 90)
                      & (xyz[:, 1] >= y0 - 30) & (xyz[:, 1] < y0 + 90))
            index = np.flatnonzero(inside)
            labels = backend.predict(xyz[index])
            tiled[index[core[index]]] = labels[core[index]]
    assert np.array_equal(tiled, whole)
    # A tile cut through the building, classified alone, does not see the same ground:
    # that is why the ground is the file's, not the tile's.
    backend.clear_ground()
    assert backend.ground is None
    # A ground of another origin than the tiles' is a programming error, and says so.
    ground = load_plugin_module("core.ground")
    local = (xyz - np.floor(xyz.min(axis=0))).astype(np.float32)
    backend.set_ground(ground.smrf(local)[2], np.floor(xyz.min(axis=0)) + 1)
    backend.set_reference_origin(xyz.min(axis=0))
    with pytest.raises(RuntimeError, match="one origin"):
        backend.predict(xyz[:1000])


def test_a_cloud_without_ground_or_too_wide_is_refused_in_plain_words():
    backend = _backend()
    backend.model = (None, None)
    backend._forward_crop = _by_height
    wide = np.array([[0.0, 0.0, 1.0], [30000.0, 30000.0, 2.0]])
    with pytest.raises(RuntimeError, match="height above ground could not be computed"):
        backend.predict(wide)
    with pytest.raises(RuntimeError, match="height above ground could not be computed"):
        backend.prepare_ground(wide)
    with pytest.raises(RuntimeError, match="height above ground could not be computed"):
        backend.ground_builder(wide.min(axis=0), wide.max(axis=0))
