"""Tree segmentation: the steps that must reproduce the reference inference.

The trees of the tool are checked against the reference implementation of
the model on its benchmark outside these tests (29 test plots, the same
scores, see the tool's commit). Here, against literal copies of the
reference code: the shift of the plot, the cylinder grid, the points of a
cylinder found through the grid index, the averages per cell, the matrix
NMS, the farthest point sampling of the tree proposals and the merge of
the trees across cylinders; then the class codes, the tree table, and the
installation of the weights, checked by size and SHA-256.
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

config = load_plugin_module("core.treeseg_config")
treeseg = load_plugin_module("core.treeseg")
woodleaf_config = load_plugin_module("core.woodleaf_config")

torch = pytest.importorskip("torch")
parts = treeseg._torch_parts()


def test_a_point_far_from_the_plot_is_named_before_the_memory_is_filled():
    """One point at 0, 0 in a survey in UTM: 700 km x 5,600 km of empty land."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "alc_treeseg_worker", Path(__file__).resolve().parents[1] / "tools" / "treeseg_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    rng = np.random.default_rng(1)
    plot = np.column_stack([rng.uniform(700000, 700040, 5000), rng.uniform(5600000, 5600040, 5000),
                            rng.uniform(200, 230, 5000)])
    cloud = np.vstack([plot[:2500], [[0.0, 0.0, 0.0]], plot[2500:]])
    span = cloud[:, :2].max(0) - cloud[:, :2].min(0)
    assert (span // 4 + 1).prod() > config.MAX_CYLINDERS > (np.array([15000, 15000]) // 4 + 1).prod()
    text = worker.far_points(cloud, cloud, span)
    assert "1 point(s) lie more than 1 km from the others, the first one at X 0.00, Y 0.00" in text
    assert "700 km x 5,600 km" in text
    wide = np.column_stack([rng.uniform(0, 90000, 5000), rng.uniform(0, 90000, 5000), np.zeros(5000)])
    assert "more than 1 km from the others" not in worker.far_points(wide, wide, np.array([90000.0, 90000.0]))


# ---- literal copies of the reference ------------------------------------------
def ref_cylinder_centers(coord, step):
    x_min, x_max = coord[:, 0].min().item(), coord[:, 0].max().item()
    y_min, y_max = coord[:, 1].min().item(), coord[:, 1].max().item()
    centers = []
    x = x_min
    while x <= x_max:
        y = y_min
        while y <= y_max:
            centers.append((x, y))
            y += step
        x += step
    return centers


def ref_merge(num_points, masks, overlap_thr):
    labels = np.full(num_points, -1, dtype=int)
    scores = np.full(num_points, -1.0, dtype=float)
    taken = np.zeros(num_points, dtype=bool)
    for points, instance_id, score in sorted(masks, key=lambda m: -m[2]):
        if taken[points].mean() > overlap_thr:
            continue
        labels[points] = instance_id
        scores[points] = score
        taken[points] = True
    return labels, scores


def ref_matrix_nms(masks, labels, scores, sigma=2.0):
    mask_area = masks.sum(1).float()
    scores, sort_inds = torch.sort(scores, descending=True)
    keep_inds = sort_inds
    masks = masks[sort_inds]
    mask_area = mask_area[sort_inds]
    labels = labels[sort_inds]
    num_masks = len(labels)
    flatten_masks = masks.reshape(num_masks, -1).float()
    inter_matrix = torch.mm(flatten_masks, flatten_masks.transpose(1, 0))
    expanded_mask_area = mask_area.expand(num_masks, num_masks)
    iou_matrix = (inter_matrix / (expanded_mask_area + expanded_mask_area.transpose(1, 0)
                                  - inter_matrix)).triu(diagonal=1)
    expanded_labels = labels.expand(num_masks, num_masks)
    label_matrix = (expanded_labels == expanded_labels.transpose(1, 0)).triu(diagonal=1)
    compensate_iou, _ = (iou_matrix * label_matrix).max(0)
    compensate_iou = compensate_iou.expand(num_masks, num_masks).transpose(1, 0)
    decay_iou = iou_matrix * label_matrix
    decay_matrix = (1 - decay_iou) / (1 - compensate_iou)
    decay_coefficient, _ = decay_matrix.min(0)
    scores = scores * decay_coefficient
    scores, sort_inds = torch.sort(scores, descending=True)
    keep_inds = keep_inds[sort_inds]
    return scores, labels[sort_inds], masks[sort_inds], keep_inds


def numpy_fps(x, ratio):
    n = len(x)
    k = int(math.ceil(ratio * n))
    chosen, dist, last = [], np.full(n, np.inf), 0
    for _ in range(k):
        chosen.append(last)
        dist = np.minimum(dist, ((x - x[last]) ** 2).sum(1))
        last = int(np.argmax(dist))
    return np.array(chosen)


def plot(seed=3, n=40_000, extent=(37.0, 23.0)):
    rng = np.random.default_rng(seed)
    xyz = np.column_stack([rng.uniform(0, extent[0], n), rng.uniform(0, extent[1], n),
                           rng.uniform(0, 25, n)])
    # Points exactly on the grid of the cylinders and on their edges.
    xyz[:50, 0] = np.round(xyz[:50, 0] / 4.0) * 4.0
    xyz[50:100, 1] = 16.0
    return xyz + [512_345.678, 5_601_234.5, 312.25]


# ---- geometry ----------------------------------------------------------------
def test_the_plot_is_shifted_as_the_reference_prepares_it():
    xyz = plot()
    coord, shift = treeseg.normalise(xyz)
    expected = xyz.astype(np.float64).copy()
    expected[:, 0] -= np.mean(expected[:, 0])
    expected[:, 1] -= np.mean(expected[:, 1])
    expected[:, 2] -= np.min(expected[:, 2])
    assert coord.dtype == np.float32
    assert np.array_equal(coord, expected.astype(np.float32))
    assert np.allclose(coord.astype(np.float64) + shift, xyz, atol=0.01)


@pytest.mark.parametrize("step", config.STEP_CHOICES_M)
def test_the_cylinders_are_those_of_the_reference(step):
    coord, _shift = treeseg.normalise(plot())
    t = torch.from_numpy(coord)
    expected = ref_cylinder_centers(t, step)
    got = treeseg.cylinder_centers(float(coord[:, 0].min()), float(coord[:, 0].max()),
                                   float(coord[:, 1].min()), float(coord[:, 1].max()), step)
    assert got == expected


def test_the_grid_index_finds_exactly_the_points_of_every_cylinder():
    coord, _shift = treeseg.normalise(plot(n=30_000, extent=(70.0, 45.0)))
    t = torch.from_numpy(coord)
    radius = config.TEST["radius"]
    index = treeseg.PlanIndex(coord[:, :2], radius / 2.0)
    centers = ref_cylinder_centers(t, 4.0)
    for cx, cy in centers[::3] + [(-200.0, -200.0)]:
        reference = torch.where((t[:, 0] - cx) ** 2 + (t[:, 1] - cy) ** 2 <= radius ** 2)[0]
        near = torch.from_numpy(index.candidates(cx, cy, radius))
        inside = (t[near, 0] - cx) ** 2 + (t[near, 1] - cy) ** 2 <= radius ** 2
        assert torch.equal(near[inside], reference), (cx, cy)


def test_the_merge_of_the_trees_is_the_reference():
    rng = np.random.default_rng(5)
    n = 2000
    candidates = [(np.unique(rng.integers(0, n, rng.integers(20, 300))), k,
                   float(rng.uniform(0.4, 1.0))) for k in range(60)]
    a = treeseg.merge_instances_by_score(n, candidates, 0.3)
    b = ref_merge(n, candidates, 0.3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# ---- torch parts -------------------------------------------------------------
def test_averages_per_cell_match_a_plain_group_mean():
    rng = np.random.default_rng(2)
    src = torch.from_numpy(rng.normal(size=(5000, 3)).astype(np.float32))
    index = torch.from_numpy(rng.integers(0, 700, 5000))
    got = parts["scatter_mean"](src, index, 720).numpy()
    for cell in (0, 13, 699, 710):
        members = src.numpy()[index.numpy() == cell]
        expected = members.mean(0) if len(members) else np.zeros(3)
        assert np.allclose(got[cell], expected, atol=1e-6)


def test_farthest_point_sampling_is_the_reference_rule():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(3000, 5)).astype(np.float64)
    for ratio in (0.1, 300 / 3000, 1.0):
        got = parts["farthest_point_sampling"](torch.from_numpy(x), ratio).numpy()
        assert len(got) == math.ceil(ratio * len(x))
        assert np.array_equal(got, numpy_fps(x, ratio))


def test_matrix_nms_is_the_reference():
    rng = np.random.default_rng(6)
    masks = torch.from_numpy(rng.uniform(size=(40, 900)).astype(np.float32))
    scores = torch.from_numpy(rng.uniform(size=40).astype(np.float32))
    labels = torch.zeros(40, dtype=torch.long)
    got = parts["mask_matrix_nms"](masks, labels, scores)
    expected = ref_matrix_nms(masks, labels, scores)
    for a, b in zip(got, expected):
        assert torch.equal(a, b)


def test_the_voxels_are_the_reference():
    coord, _shift = treeseg.normalise(plot(n=8000))
    t = torch.from_numpy(coord)
    grid, feat, inverse = parts["voxelize"](t, 0.2)
    expected_grid = torch.floor((t - t.min(0)[0]) / 0.2).int()
    unique, back = torch.unique(expected_grid, dim=0, return_inverse=True)
    assert torch.equal(grid, unique) and torch.equal(inverse, back)
    xy_center = (t[:, :2].min(0)[0] + t[:, :2].max(0)[0]) / 2
    point_feat = torch.cat([t[:, :2] - xy_center, t[:, 2:3]], 1).numpy()
    for v in (0, len(grid) // 2, len(grid) - 1):
        assert np.allclose(feat[v].numpy(), point_feat[back.numpy() == v].mean(0), atol=1e-5)


# ---- output ------------------------------------------------------------------
def test_codes_are_those_of_the_wood_and_leaf_tool_and_unseen_points_keep_theirs():
    assert config.CODES == woodleaf_config.CODES
    assert config.TREE_FIELD == "tree_id" and config.INPUT_CLASS_FIELD == "input_class"
    before = np.array([5, 5, 9, 1], dtype=np.uint8)
    got = treeseg.codes_of(np.array([0, 1, -1, 2]), before)
    assert got.tolist() == [2, 67, 9, 68]


def test_the_tree_table_measures_each_tree():
    xyz = np.array([[0, 0, 100], [2, 0, 101], [2, 2, 112], [0, 2, 105], [1, 1, 100.5],
                    [10, 10, 100], [11, 10, 104], [10, 11, 103]], dtype=float)
    instance = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    rows = treeseg.tree_table(xyz, instance, np.array([0.9, 0.7]))
    first, second = rows
    assert first["tree_id"] == 1 and (first["x"], first["y"], first["z_top"]) == (2, 2, 112)
    assert first["height_m"] == 12.0 and first["points"] == 5
    assert first["crown_area_m2"] == 4.0
    assert math.isclose(first["crown_diameter_m"], round(2 * math.sqrt(4 / math.pi), 2))
    assert len(first["hull"]) == 4 and second["crown_area_m2"] == 0.5
    assert "review" not in first        # no classes given
    feet = treeseg.tree_table(xyz, instance, np.array([0.9, 0.7]), xy_to_m=0.3048,
                              z_to_m=0.3048)
    assert math.isclose(feet[0]["crown_area_m2"], round(4 * 0.3048 ** 2, 2))
    assert math.isclose(feet[0]["height_m"], round(12 * 0.3048, 3))


def test_a_depth_twin_has_the_same_top_and_a_positive_height():
    """Z of a depth axis (pointing down): the top is the point of smallest Z,
    the height the same positive span (GEO-10, review A03)."""
    xyz = np.array([[0, 0, 100], [2, 0, 101], [2, 2, 112], [0, 2, 105], [1, 1, 100.5]],
                   dtype=float)
    instance = np.zeros(5, dtype=np.int64)
    up = treeseg.tree_table(xyz, instance, np.array([0.9]))[0]
    depth = xyz * [1, 1, -1]
    down = treeseg.tree_table(depth, instance, np.array([0.9]), z_to_m=-1.0)[0]
    assert (down["x"], down["y"]) == (up["x"], up["y"]) == (2, 2)
    assert down["z_top"] == -112 and down["height_m"] == up["height_m"] == 12.0
    # A depth in US survey feet: the height in metres, positive.
    foot = 1200 / 3937
    down_ft = treeseg.tree_table(depth / foot, instance, np.array([0.9]), xy_to_m=foot,
                                 z_to_m=-foot)[0]
    assert (down_ft["x"], down_ft["y"]) == (2 / foot, 2 / foot)
    assert math.isclose(down_ft["height_m"], 12.0, abs_tol=1e-3)


def test_the_tree_table_counts_the_classes_and_notes_trees_to_review():
    xyz = np.column_stack([np.arange(12.0), np.zeros(12), np.arange(12.0)])
    instance = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, -1])
    semantic = np.array([1, 2, 2, 0, 0, 0, 0, 2, 0, 2, -1, 0])
    rows = treeseg.tree_table(xyz, instance, np.array([0.8, 1.0231, 0.5]), semantic=semantic)
    counts = [(r["ground_points"], r["wood_points"], r["leaf_points"], r["review"])
              for r in rows]
    assert counts == [(1, 1, 2, ""), (3, 0, 1, "mostly ground, no wood"), (1, 0, 1, "no wood")]
    # The score as the model gives it, also above 1 (a ranking, not a probability).
    assert rows[1]["score"] == 1.0231


@pytest.mark.parametrize("rows, cols", [(3, 5), (7, 1000), (2048, 32768)])
def test_the_bounded_nearest_search_is_the_argmin_of_the_full_matrix(rows, cols):
    gen = torch.Generator().manual_seed(5)
    query = torch.rand(300, 3, generator=gen)
    reference = torch.rand(170, 3, generator=gen)
    # Ties: copies of reference points, the first copy must win as with argmin.
    reference = torch.cat([reference, reference[:40]])
    query = torch.cat([query, reference[:25]])
    expected = torch.cdist(query, reference).argmin(1)
    got = treeseg.nearest_index(query, reference, rows=rows, cols=cols)
    assert torch.equal(got, expected)


def test_results_replace_their_files_together_or_not_at_all(tmp_path, monkeypatch):
    import os
    safety = load_plugin_module("utils.output_safety")
    cloud, trees = tmp_path / "a_trees.laz", tmp_path / "a_trees_trees.gpkg"
    cloud.write_bytes(b"old cloud")
    trees.write_bytes(b"old trees")
    new_cloud, new_trees = tmp_path / ".a.partial-1.laz", tmp_path / ".b.partial-1.gpkg"
    new_cloud.write_bytes(b"new cloud")
    new_trees.write_bytes(b"new trees")
    real = os.replace

    def refuse_trees(source, target):
        if str(source) == str(new_trees):
            raise PermissionError(13, "in use", str(target))
        return real(source, target)

    monkeypatch.setattr(safety.os, "replace", refuse_trees)
    with pytest.raises(PermissionError):
        safety.publish_together([(new_cloud, cloud), (new_trees, trees)])
    assert cloud.read_bytes() == b"old cloud" and trees.read_bytes() == b"old trees"
    assert new_cloud.read_bytes() == b"new cloud" and new_trees.read_bytes() == b"new trees"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [cloud.name, trees.name, new_cloud.name, new_trees.name])
    monkeypatch.setattr(safety.os, "replace", real)
    safety.publish_together([(new_cloud, cloud), (new_trees, trees)])
    assert cloud.read_bytes() == b"new cloud" and trees.read_bytes() == b"new trees"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([cloud.name, trees.name])


# ---- weights -----------------------------------------------------------------
def test_weights_are_pinned_to_the_file_of_their_authors():
    assert len(config.WEIGHTS.sha256) == 64 and config.WEIGHTS.size == 90291332
    assert config.WEIGHTS.source.startswith("https://huggingface.co/prs-eth/ForPT/resolve/")
    assert config.WEIGHTS.source.endswith("/insseg-litepts-scratch-p100/model/model_last.pth")
    assert "forpt" not in config.WEIGHTS.file.lower() and "litept" not in config.WEIGHTS.file


@pytest.fixture
def model_module(tmp_path, monkeypatch):
    module = load_plugin_module("utils.treeseg_model")
    monkeypatch.setattr(module, "root_dir", lambda: tmp_path / "data" / "treeseg")
    payload = b"tensors" * 1000
    asset = config.Asset("weights_test.pth", len(payload), hashlib.sha256(payload).hexdigest(),
                         "tree model", "https://example.invalid/weights.pth")
    monkeypatch.setattr(module.config, "WEIGHTS", asset)
    folder = tmp_path / "assets"
    folder.mkdir()
    return module, folder, payload


def test_the_download_is_checked_like_a_local_copy(model_module, monkeypatch):
    module, _folder, payload = model_module
    monkeypatch.delenv(config.LOCAL_ASSETS_VARIABLE, raising=False)
    calls = []

    def fake_download(asset, target, report, cancelled):
        calls.append(asset.source)
        target.write_bytes(payload[:-1] + b"X")

    monkeypatch.setattr(module, "_download", fake_download)
    with pytest.raises(module.TreeModelUnavailable, match="not the expected one"):
        module.ensure()
    assert not module.weights_path().exists() and not list(module.root_dir().glob("*.part"))
    monkeypatch.setattr(module, "_download",
                        lambda asset, target, report, cancelled: target.write_bytes(payload))
    said = []
    assert module.ensure(said.append).read_bytes() == payload
    assert calls == ["https://example.invalid/weights.pth"]
    assert any("non-commercial" in s for s in said)
    assert any("Hugging Face" in s for s in said)


def test_install_from_the_local_folder_checks_the_file(model_module, monkeypatch):
    module, folder, payload = model_module
    monkeypatch.setenv(config.LOCAL_ASSETS_VARIABLE, str(folder))
    (folder / "weights_test.pth").write_bytes(payload[:-1] + b"X")
    with pytest.raises(module.TreeModelUnavailable, match="not the expected one"):
        module.ensure()
    assert not module.weights_path().exists()
    (folder / "weights_test.pth").write_bytes(payload)
    path = module.ensure()
    assert path.read_bytes() == payload and module.is_installed()
    monkeypatch.delenv(config.LOCAL_ASSETS_VARIABLE)
    assert module.ensure() == path
