"""Wood and leaf separation: the steps that must reproduce the reference pipeline.

The labels of the tool are checked against the reference pipeline of the
model on real data outside these tests (GPU and CPU agreement, see the
tool's commit). Here: the voxels, the tiles and their buffers are the
reference's exactly (compared with a literal copy of the reference code on
data with points on the tile edges), a tile cut for lack of GPU memory
loses no voxel, the spacing estimate separates dense from sparse data, the
class codes do not clash with the other models, and the weights are
installed only from a local folder, checked by size and SHA-256.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

config = load_plugin_module("core.woodleaf_config")
woodleaf = load_plugin_module("core.woodleaf")

GRID, CORE, BUFFER = 0.05, 20.0, 5.0


def _reference(xyz):
    """The reference pipeline's voxels and tiles, as written in it."""
    pmin = xyz.min(0)
    g = np.floor((xyz - pmin) / GRID).astype(np.int64)
    key = (g[:, 0] * 2048 + g[:, 1]) * 2048 + g[:, 2]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    vox = xyz[first]
    gvox = g[first]
    rel = vox[:, :2] - pmin[:2]
    nt = int(np.ceil((xyz.max(0)[:2] - pmin[:2]).max() / CORE))
    core_ix = np.minimum((rel[:, 0] // CORE).astype(int), nt - 1)
    core_iy = np.minimum((rel[:, 1] // CORE).astype(int), nt - 1)
    tiles = {}
    for i in range(nt):
        for j in range(nt):
            x0, y0 = i * CORE - BUFFER, j * CORE - BUFFER
            m = (rel[:, 0] >= x0) & (rel[:, 0] < x0 + CORE + 2 * BUFFER) & \
                (rel[:, 1] >= y0) & (rel[:, 1] < y0 + CORE + 2 * BUFFER)
            idx = np.flatnonzero(m)
            core = (core_ix[idx] == i) & (core_iy[idx] == j)
            if len(idx) == 0:
                continue
            c = vox[idx].copy()
            c[:, :2] -= (c[:, :2].min(0) + c[:, :2].max(0)) / 2
            c[:, 2] -= c[:, 2].min()
            tiles[(i, j)] = (idx, core, c.astype(np.float32),
                             (gvox[idx] - gvox[idx].min(0)).astype(np.int32))
    return first, inverse.ravel(), vox, gvox, tiles


def _cloud(seed=1, n=60_000, extent=70.0):
    rng = np.random.default_rng(seed)
    xyz = np.column_stack([rng.uniform(0, extent, n), rng.uniform(0, extent, n),
                           rng.uniform(0, 30, n)]) + [651_234.5, 5_621_987.25, 120.0]
    # Points exactly on tile and buffer edges, and duplicates in one voxel.
    edges = np.array([[x, y, 5.0] for x in (0.0, 5.0, 15.0, 20.0, 25.0, 40.0, extent)
                      for y in (0.0, 15.0, 20.0, 45.0, 60.0, extent)])
    xyz = np.vstack([xyz, edges + [651_234.5, 5_621_987.25, 120.0], xyz[:50]])
    return xyz


def test_voxels_tiles_and_inputs_are_the_references():
    xyz = _cloud()
    first, inverse, vox, gvox, tiles = _reference(xyz)
    voxels = woodleaf.voxelize(xyz)
    assert np.array_equal(voxels.first, first)
    assert np.array_equal(voxels.inverse, inverse)
    assert np.array_equal(voxels.grid, gvox)
    points = xyz[voxels.first]
    rel = points[:, :2] - voxels.origin[:2]
    plan = woodleaf.TilePlan(rel, float(rel.max()))
    with_core = {key for key, (_idx, core, _c, _g) in tiles.items() if core.any()}
    assert set(plan.keys()) == with_core
    for key in plan.keys():
        tile = plan.tile(*key)
        idx, core, coord, cells = tiles[key]
        assert np.array_equal(tile.index, idx), key
        assert np.array_equal(tile.core, core), key
        mine_coord, mine_cells = woodleaf.tile_input(points, voxels.grid, tile.index)
        assert np.array_equal(mine_coord, coord) and np.array_equal(mine_cells, cells)
    # Every voxel is in exactly one core.
    owners = np.zeros(len(points), dtype=int)
    for key in plan.keys():
        tile = plan.tile(*key)
        owners[tile.index[tile.core]] += 1
    assert (owners == 1).all()


def test_voxels_beyond_the_reference_key_range_stay_distinct():
    """The reference key holds 2048 cells (102.4 m) per axis; the plugin's has no limit."""
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 102.4, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 300.0]])
    voxels = woodleaf.voxelize(xyz)
    assert len(voxels.first) == 4


def test_a_tile_cut_for_memory_keeps_every_voxel_once():
    xyz = _cloud(seed=2, n=40_000, extent=45.0)
    voxels = woodleaf.voxelize(xyz)
    points = xyz[voxels.first]
    rel = points[:, :2] - voxels.origin[:2]
    plan = woodleaf.TilePlan(rel, float(rel.max()))
    for key in plan.keys():
        tile = plan.tile(*key)
        parts = plan.split(tile, 2)
        assert all(part.size == tile.size / 2 for part in parts)
        cores = np.concatenate([part.index[part.core] for part in parts])
        assert np.array_equal(np.sort(cores), np.sort(tile.index[tile.core]))
        for part in parts:
            px = rel[part.index, 0]
            assert px.min() >= part.x - BUFFER - 1e-9


class _FakePredictor:
    """Labels from the voxel's height; 'out of memory' above a size."""

    def __init__(self, limit):
        self.limit, self.calls = limit, []

    def labels(self, coord, cells):
        self.calls.append(len(coord))
        if len(coord) > self.limit:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return (cells[:, 2] % 3).astype(np.int8)

    def release(self):
        pass


def test_run_tiles_splits_tiles_that_do_not_fit_and_labels_every_voxel():
    xyz = _cloud(seed=3, n=30_000, extent=40.0)
    voxels = woodleaf.voxelize(xyz)
    points = xyz[voxels.first]
    said = []
    labels, record = woodleaf.run_tiles(_FakePredictor(9_000), points, voxels, say=said.append)
    assert (labels >= 0).all() and record["split_tiles"] > 0 and said
    assert record["smallest_core_m"] < CORE
    whole, record_whole = woodleaf.run_tiles(_FakePredictor(10 ** 9), points, voxels)
    assert record_whole["split_tiles"] == 0 and record_whole["tiles"] >= 4


def test_run_tiles_stops_on_cancel_and_on_other_errors():
    xyz = _cloud(seed=4, n=5_000, extent=30.0)
    voxels = woodleaf.voxelize(xyz)
    with pytest.raises(InterruptedError):
        woodleaf.run_tiles(_FakePredictor(10 ** 9), xyz[voxels.first], voxels,
                           cancelled=lambda: True)

    class Broken(_FakePredictor):
        def labels(self, coord, cells):
            raise RuntimeError("an error that is not about memory")

    with pytest.raises(RuntimeError, match="not about memory"):
        woodleaf.run_tiles(Broken(0), xyz[voxels.first], voxels)


def test_typical_spacing_separates_dense_from_sparse_data():
    rng = np.random.default_rng(5)
    side = 20.0

    def surface(per_m2):
        n = int(per_m2 * side * side)
        return np.column_stack([rng.uniform(0, side, n), rng.uniform(0, side, n),
                                rng.uniform(0, 0.2, n)])

    dense = woodleaf.typical_spacing(woodleaf.voxelize(surface(4000)))
    sparse = woodleaf.typical_spacing(woodleaf.voxelize(surface(10)))
    assert dense < 0.03 < config.COARSE_SPACING_M < sparse


def test_codes_do_not_clash_with_the_other_models():
    registry = load_plugin_module("core.registry")
    taken = {info.asprs_code for spec in registry.MODELS
             for info in spec.class_mapping.values() if info.asprs_code >= 64}
    ground, wood, leaf = config.CODES
    assert ground == 2 and wood >= 64 and leaf >= 64 and wood != leaf
    assert not {wood, leaf} & taken
    assert list(woodleaf.codes_of(np.array([0, 1, 2, 2]))) == [ground, wood, leaf, leaf]


def test_weights_are_pinned_and_published_with_the_forest_files():
    assert len(config.WEIGHTS.sha256) == 64 and config.WEIGHTS.size > 1_000_000
    assert config.RELEASE_URL == (
        "https://github.com/akharroubi/AerialLidarClassifier/releases/download/v1.5/")
    assert "forpt" not in config.WEIGHTS.file.lower()


def test_the_download_is_checked_like_a_local_copy(model_module, monkeypatch):
    module, _folder, payload = model_module
    monkeypatch.delenv(config.LOCAL_ASSETS_VARIABLE, raising=False)
    calls = []

    def fake_download(asset, target, report, cancelled):
        calls.append(asset.file)
        target.write_bytes(payload[:-1] + b"X")

    monkeypatch.setattr(module, "_download", fake_download)
    with pytest.raises(module.WoodLeafModelUnavailable, match="not the expected one"):
        module.ensure()
    assert not module.weights_path().exists() and not list(module.root_dir().glob("*.part"))
    monkeypatch.setattr(module, "_download",
                        lambda asset, target, report, cancelled: target.write_bytes(payload))
    said = []
    assert module.ensure(said.append).read_bytes() == payload
    assert calls == ["weights_test.pth"] and any("non-commercial" in s for s in said)


@pytest.fixture
def model_module(tmp_path, monkeypatch):
    module = load_plugin_module("utils.woodleaf_model")
    monkeypatch.setattr(module, "root_dir", lambda: tmp_path / "data" / "woodleaf")
    payload = b"tensors" * 1000
    asset = config.Asset("weights_test.pth", len(payload), hashlib.sha256(payload).hexdigest(),
                         "wood and leaf model")
    monkeypatch.setattr(module.config, "WEIGHTS", asset)
    folder = tmp_path / "assets"
    folder.mkdir()
    return module, folder, payload


def test_without_any_source_nothing_is_installed(model_module, monkeypatch):
    module, _folder, _payload = model_module
    monkeypatch.delenv(config.LOCAL_ASSETS_VARIABLE, raising=False)
    monkeypatch.setattr(module.config, "RELEASE_URL", "")
    with pytest.raises(module.WoodLeafModelUnavailable, match="not published yet"):
        module.ensure()
    assert not module.is_installed()


def test_install_from_the_local_folder_checks_the_file(model_module, monkeypatch):
    module, folder, payload = model_module
    monkeypatch.setenv(config.LOCAL_ASSETS_VARIABLE, str(folder))
    (folder / "weights_test.pth").write_bytes(payload[:-1] + b"X")
    with pytest.raises(module.WoodLeafModelUnavailable, match="not the expected one"):
        module.ensure()
    assert not module.weights_path().exists()
    assert not list(module.root_dir().glob("*.part"))
    (folder / "weights_test.pth").write_bytes(payload)
    said = []
    path = module.ensure(said.append)
    assert path.read_bytes() == payload and module.is_installed() and said
    # Installed: the folder is no longer needed.
    monkeypatch.delenv(config.LOCAL_ASSETS_VARIABLE)
    assert module.ensure() == path
