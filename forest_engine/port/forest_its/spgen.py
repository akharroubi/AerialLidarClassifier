"""Stage 1: superpoint generation (upstream scatr_its/superpoint_generator.py,
``SuperpointGenerator.predict`` in test mode), inference only."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import spconv.pytorch as spconv
import torch
from torch import Tensor

from . import ops
from .common import Reporter, cylinder_regions_max_stride, empty_cache, region_mask
from .config import SpgenConfig
from .graph import merge_components_by_contour_prior
from .models import SuperpointGeneratorNet


def _grid_sample(points: Tensor, voxel_size: float, num_points: Optional[int],
                 np_rng: np.random.RandomState):
    """Upstream SuperpointGenerator._grid_sample: voxel mean at ``voxel_size``;
    random voxel subsample above ``num_points`` (np.random.choice, global numpy RNG
    upstream) with every dropped voxel mapped to its nearest kept voxel."""
    voxels = torch.floor(points[:, :3] / voxel_size).to(torch.int32)
    unique_voxels, inverse = torch.unique(voxels, return_inverse=True, dim=0)
    M = unique_voxels.size(0)
    ones = torch.ones_like(inverse, dtype=points.dtype)
    sum_xyz = torch.zeros((M, points.size(1)), device=points.device, dtype=points.dtype)
    count_xyz = torch.zeros(M, device=points.device, dtype=points.dtype)
    sum_xyz.index_add_(0, inverse, points)
    count_xyz.index_add_(0, inverse, ones)
    voxel_points = sum_xyz / count_xyz.unsqueeze(1)
    if num_points is not None and M > num_points:
        choices = np_rng.choice(M, num_points, replace=False)
        choices = torch.as_tensor(choices, device=points.device)
        kept_voxels = unique_voxels[choices]
        voxel_points = voxel_points[choices]
        nn_kept = ops.nearest_kept(unique_voxels, kept_voxels)
        inverse_map = nn_kept[inverse]
    else:
        inverse_map = inverse
    return voxel_points, inverse_map


def _generate_superpoints(points: Tensor, feats: Tensor, cfg: SpgenConfig, bg: bool,
                          gen: Optional[torch.Generator]) -> Tensor:
    edge_ind = ops.knn_graph(points, k=cfg.graph_k)
    edge_weight = torch.ones_like(edge_ind[0])  # edge_weight_mode 'unit' (int64, as upstream)
    s = torch.ones(feats.shape[0], device=feats.device)
    reg = cfg.reg_lambda_bg if bg else cfg.reg_lambda_fg
    labels, _ = merge_components_by_contour_prior(feats, s, edge_ind, edge_weight, reg,
                                                  cfg.min_size, gen,
                                                  max_iterations=cfg.max_iterations)
    return labels


def _generate_superpoints_bg_fg(points, embed_logits, bg_fg_pred, cfg, gen):
    fg_mask = bg_fg_pred == cfg.fg_semantic_class
    if (not torch.any(fg_mask)) or (not torch.any(~fg_mask)):
        labels = _generate_superpoints(points, embed_logits, cfg, False, gen)
    else:
        fg = _generate_superpoints(points[fg_mask], embed_logits[fg_mask], cfg, False, gen)
        fg_max = fg.max()
        bgl = _generate_superpoints(points[~fg_mask], points[~fg_mask], cfg, True, gen)
        bgl += fg_max
        labels = torch.zeros((points.shape[0],), dtype=fg.dtype, device=points.device)
        labels[fg_mask] = fg
        labels[~fg_mask] = bgl
    _, labels = torch.unique(labels, return_inverse=True)
    return labels


def _merge_order_first(idx_list: List[Tensor], lab_list: List[Tensor], n_points: int) -> Tensor:
    final = torch.full((n_points,), -1, dtype=lab_list[0].dtype, device=lab_list[0].device)
    for point_inds, labels in zip(idx_list, lab_list):
        valid = labels >= 0
        point_inds = point_inds[valid]
        labels = labels[valid]
        unassigned = final[point_inds] == -1
        final[point_inds[unassigned]] = labels[unassigned]
    return final


@torch.no_grad()
def generate_superpoints(net: SuperpointGeneratorNet, points: Tensor, cfg: SpgenConfig,
                         cpu_gen: torch.Generator, dev_gen: Optional[torch.Generator],
                         np_rng: np.random.RandomState, report: Reporter) -> Tensor:
    """points: (N, 3) float32 centred coordinates on the compute device.
    Returns superpoint labels (N,) int64, contiguous from 0."""
    n_points = points.shape[0]
    regions = cylinder_regions_max_stride(points, cfg.radius, cfg.voxel_size,
                                          cfg.max_object_size, cpu_gen)
    max_label = 0
    lab_list, idx_list = [], []
    for ri, region in enumerate(regions):
        report("superpoints", ri / len(regions), f"cylinder {ri + 1}/{len(regions)}")
        rmask = region_mask(points, region, cfg.radius)
        cyl = points[rmask]
        if len(cyl) == 0:
            continue
        cyl_idx = torch.where(rmask)[0]
        idx_list.append(cyl_idx)
        vox, vox_inv = _grid_sample(cyl, cfg.voxel_size, cfg.num_points, np_rng)
        coords, feats, cinv, shape = ops.me_quantize(vox, cfg.voxel_size, cfg.min_spatial_shape)
        x = spconv.SparseConvTensor(feats, coords, shape, 1)
        f = net.extract_feat(x)
        embed = net.embed(f)[cinv]
        bgfg = (net.bg_fg_semantic_head(f) > 0).long().squeeze(1)[cinv]
        del f, x
        labels = _generate_superpoints_bg_fg(vox, embed, bgfg, cfg, dev_gen)
        if len(regions) > 1:
            edge_th_sq = (cfg.radius - 2 * cfg.voxel_size) ** 2
            d_sq = (vox[:, 0] - region[0]) ** 2 + (vox[:, 1] - region[1]) ** 2
            invalid = labels[d_sq > edge_th_sq]
            if invalid.numel() > 0:
                valid = ~torch.isin(labels, torch.unique(invalid))
            else:
                valid = torch.ones_like(labels, dtype=torch.bool)
            labels[~valid] = -1
        else:
            valid = torch.ones_like(labels, dtype=torch.bool)
        _, inverse = torch.unique(labels[valid], return_inverse=True)
        labels[valid] = inverse + max_label
        labels = labels[vox_inv]
        lab_list.append(labels)
        max_label = int(labels.max().item()) + 1  # upstream: resets to 0 if all labels are -1
        empty_cache(points.device)
    report("superpoints", 1.0, "merging cylinders")
    final = _merge_order_first(idx_list, lab_list, n_points)
    _, final = torch.unique(final, return_inverse=True)
    return final
