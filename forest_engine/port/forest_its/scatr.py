"""Stage 2: SCATR-ITS instance prediction (upstream scatr_its/scatr_its.py,
``SCATR_ITS.predict`` -> ``_predict_sp`` with sp_processing=True,
sp_size_aware=True, dynamic_query_count=True), inference only."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import spconv.pytorch as spconv
import torch
from torch import Tensor

from . import ops
from .common import Reporter, cylinder_regions_max_stride, empty_cache, region_mask
from .config import ScatrConfig
from .models import ScatrNet

_MAX_INT = 1_800_000_000


def mask_matrix_nms(masks, labels, scores, kernel="linear", sigma=2.0, superpoint_sizes=None):
    """Upstream scatr_its/tools.py mask_matrix_nms (from mmdet matrix_nms, Apache-2.0),
    with filter_thr=-1, nms_pre=-1, max_num=-1 as called by SCATR-ITS."""
    if len(labels) == 0:
        return (scores.new_zeros(0), labels.new_zeros(0), masks.new_zeros(0, *masks.shape[-1:]),
                labels.new_zeros(0))
    if superpoint_sizes is not None:
        mask_area = (masks * superpoint_sizes).sum(1).float()
    else:
        mask_area = masks.sum(1).float()
    scores, sort_inds = torch.sort(scores, descending=True)
    keep_inds = sort_inds
    masks = masks[sort_inds]
    mask_area = mask_area[sort_inds]
    labels = labels[sort_inds]
    num_masks = len(labels)
    if superpoint_sizes is not None:
        inter_matrix = (masks * superpoint_sizes.float()).matmul(masks.T)
    else:
        flat = masks.reshape(num_masks, -1).float()
        inter_matrix = torch.mm(flat, flat.transpose(1, 0))
    expanded_mask_area = mask_area.expand(num_masks, num_masks)
    iou_matrix = (inter_matrix / (expanded_mask_area + expanded_mask_area.transpose(1, 0)
                                  - inter_matrix)).triu(diagonal=1)
    expanded_labels = labels.expand(num_masks, num_masks)
    label_matrix = (expanded_labels == expanded_labels.transpose(1, 0)).triu(diagonal=1)
    compensate_iou, _ = (iou_matrix * label_matrix).max(0)
    compensate_iou = compensate_iou.expand(num_masks, num_masks).transpose(1, 0)
    decay_iou = iou_matrix * label_matrix
    if kernel == "gaussian":
        decay_matrix = torch.exp(-1 * sigma * (decay_iou ** 2))
        compensate_matrix = torch.exp(-1 * sigma * (compensate_iou ** 2))
        decay_coefficient, _ = (decay_matrix / compensate_matrix).min(0)
    else:
        decay_matrix = (1 - decay_iou) / (1 - compensate_iou)
        decay_coefficient, _ = decay_matrix.min(0)
    scores = scores * decay_coefficient
    scores, sort_inds = torch.sort(scores, descending=True)
    keep_inds = keep_inds[sort_inds]
    masks = masks[sort_inds]
    labels = labels[sort_inds]
    return scores, labels, masks, keep_inds


def _grid_sample(points, superpoint_labels, voxel_size, rng, num_points):
    """Upstream SCATR_ITS._grid_sample with return_inverse=False."""
    voxels = torch.floor(points[:, :3] / voxel_size).to(torch.int32)
    unique_voxels, inverse = torch.unique(voxels, return_inverse=True, dim=0)
    M = unique_voxels.size(0)
    ones = torch.ones_like(inverse, dtype=points.dtype)
    sum_xyz = torch.zeros((M, points.size(1)), device=points.device, dtype=points.dtype)
    count_xyz = torch.zeros(M, device=points.device, dtype=points.dtype)
    sum_xyz.index_add_(0, inverse, points)
    count_xyz.index_add_(0, inverse, ones)
    voxel_points = sum_xyz / count_xyz.unsqueeze(1)
    sp = superpoint_labels.long()
    unique_sp, sp_remap = torch.unique(sp, return_inverse=True, sorted=True)
    n_sp = unique_sp.numel()
    composite = inverse * n_sp + sp_remap
    uniq_pairs, counts = torch.unique(composite, return_counts=True)
    voxel_of_pair = uniq_pairs // n_sp
    sp_of_pair = uniq_pairs % n_sp
    score = counts * (n_sp + 1) - sp_of_pair  # unique per voxel by construction
    _, argmax_ind = ops.scatter_argext(score, voxel_of_pair, M, "max")
    voxel_superpoints = unique_sp[sp_of_pair[argmax_ind]]
    if num_points is not None and M > num_points:
        choices = torch.randperm(M, generator=rng, device=points.device)[:num_points]
        voxel_points = voxel_points[choices]
        voxel_superpoints = voxel_superpoints[choices]
    return voxel_points, voxel_superpoints


class ScatrPredictor:
    def __init__(self, net: ScatrNet, cfg: ScatrConfig, upstream_xyz_quirk: bool = True):
        self.net = net
        self.cfg = cfg
        self.upstream_xyz_quirk = upstream_xyz_quirk

    # ------------------------------------------------------------------ queries
    def _queries(self, x_sp, bgfg_sp, embed_sp):
        cfg = self.cfg
        pred = (bgfg_sp > 0).long().squeeze(1)
        tree_indices = torch.where(pred == cfg.fg_semantic_class)[0]
        if tree_indices.numel() <= 0:
            return None
        emb = embed_sp[tree_indices]
        n_tree = emb.size(0)
        with torch.autocast(device_type=x_sp.device.type, enabled=False):
            logits = self.net.dynamic_query_head(x_sp)
            q = self.net.dynamic_query_head.get_query_counts(logits).item()
            ratio = min(q / n_tree, 1.0)
            if cfg.test_mode:
                emb = torch.round(emb * 1e4) / 1e4
            topk = ops.fps_cuda_semantics(emb.float(), ratio)
        return x_sp[tree_indices[topk]]

    # ------------------------------------------------------------------ masks
    def _collect(self, out, superpoint_sizes, coordinates):
        cfg = self.cfg
        pred_masks = out["masks"][0]
        pred_scores = out["scores"][0]
        nsc = cfg.num_semantic_classes
        masks_sem = pred_masks[-nsc:, :]
        masks_inst = pred_masks[:-nsc, :]
        scores_inst = pred_scores[:-nsc, :]
        sem = masks_sem.sigmoid().argmax(0)
        bg_points = coordinates[sem == cfg.bg_semantic_class]
        bg_z_max = bg_points[:, 2].max().item() if bg_points.size(0) > 0 else float("inf")
        sizes = superpoint_sizes.unsqueeze(0)
        n_preds = masks_inst.shape[0]
        labels = torch.full((n_preds,), cfg.fg_semantic_class, device=scores_inst.device)
        scores, topk_ind = scores_inst.flatten(0, 1).topk(min(cfg.topk_insts, n_preds), sorted=False)
        labels = labels[topk_ind]
        masks_sig = masks_inst[topk_ind].sigmoid()
        if cfg.obj_normalization:
            thr = masks_sig > cfg.obj_normalization_thr
            mask_scores = (masks_sig * thr * sizes).sum(1) / ((thr * sizes).sum(1) + 1e-6)
            scores = scores * mask_scores
        scores, labels, masks_sig, _ = mask_matrix_nms(masks_sig, labels, scores,
                                                       kernel=cfg.matrix_nms_kernel,
                                                       superpoint_sizes=sizes)
        masks = masks_sig > cfg.sp_score_thr
        is_bg = torch.isin(sem, torch.tensor([cfg.bg_semantic_class], device=sem.device)).float()
        n_bg = (masks * is_bg * sizes).sum(dim=1)
        n_in = (masks * sizes).sum(dim=1)
        scores[n_bg > (n_in / 2)] = 0
        z = coordinates[:, 2]
        min_z = torch.where(masks, z.unsqueeze(0), torch.inf).min(dim=1).values
        scores[min_z > (bg_z_max + cfg.z_diff_thr)] = 0
        n_in = (masks * sizes).sum(1)
        keep = n_in > cfg.npoint_thr
        return sem, masks[keep], scores[keep]

    # ------------------------------------------------------------------ main
    @torch.no_grad()
    def predict(self, points: Tensor, sp_labels: Tensor, cpu_gen: torch.Generator,
                dev_gen: torch.Generator, report: Reporter):
        cfg = self.cfg
        net = self.net
        device = points.device
        # upstream predict() lays out the cylinders once, _predict_sp() again: both
        # draws consume the seeded CPU stream, the second layout is the one used
        cylinder_regions_max_stride(points, cfg.radius, cfg.voxel_size, cfg.max_object_size, cpu_gen)
        _, sp, sp_sizes = torch.unique(sp_labels, return_inverse=True, return_counts=True, sorted=True)
        n_sp = torch.unique(sp).shape[0]
        regions = cylinder_regions_max_stride(points, cfg.radius, cfg.voxel_size,
                                              cfg.max_object_size, cpu_gen)
        multi = len(regions) > 1
        votes = torch.zeros((n_sp, cfg.num_semantic_classes), device=device, dtype=torch.int16)
        prelim = torch.full((n_sp,), -1, device=device)
        max_id = 0
        gscores = torch.zeros((n_sp,), device=device, dtype=torch.float32)
        best_instances = []
        for ri, region in enumerate(regions):
            report("instances", ri / len(regions), f"cylinder {ri + 1}/{len(regions)}")
            rmask = region_mask(points, region, cfg.radius)
            cyl = points[rmask]
            cyl_sp = sp[rmask]
            unq_cyl_sp, cyl_sp = torch.unique(cyl_sp, return_inverse=True, sorted=True)
            if len(cyl) == 0:
                continue
            vox, vox_sp = _grid_sample(cyl, cyl_sp, cfg.voxel_size, dev_gen, cfg.num_points)
            coords, feats, cinv, shape = ops.me_quantize(vox, cfg.voxel_size, cfg.min_spatial_shape)
            f = net.extract_feat(spconv.SparseConvTensor(feats, coords, shape, 1))
            embed = net.embed(f)
            bgfg = net.bg_fg_semantic_head(f)
            unq_vox_sp, vox_sp = torch.unique(vox_sp, return_inverse=True, sorted=True)
            # superpoint mean pooling (upstream _superpoint_mean_pooling)
            x_sp = ops.scatter_mean(f[cinv], vox_sp)
            bgfg_sp = ops.scatter_mean(bgfg[cinv], vox_sp)
            embed_sp = ops.scatter_mean(embed[cinv], vox_sp)
            # UPSTREAM QUIRK: the grid-sampled xyz (one row per grid point) is indexed
            # with the voxel inverse map (values = voxel ids), i.e. xyz_i = vox[cinv]
            # instead of vox. Only used for the background-height filter.
            xyz_rows = vox[cinv] if self.upstream_xyz_quirk else vox
            xyz_sp = ops.scatter_mean(xyz_rows, vox_sp)
            del f, embed
            q_feats = self._queries(x_sp, bgfg_sp, embed_sp)
            gsp = unq_cyl_sp[unq_vox_sp]
            cyl_sizes = sp_sizes[gsp] if cfg.sp_size_aware else None
            if q_feats is not None:
                out = net.decoder([x_sp], [q_feats])
                sem, inst_masks, inst_scores = self._collect(out, cyl_sizes, xyz_sp)
                valid1 = inst_scores > cfg.score_th
                if multi:
                    edge_th_sq = (cfg.radius - 2 * cfg.voxel_size) ** 2
                    d_sq = (vox[:, 0] - region[0]) ** 2 + (vox[:, 1] - region[1]) ** 2
                    d_sq_sp = ops.scatter_max_values(d_sq, vox_sp).unsqueeze(0)
                    viol = ((d_sq_sp > edge_th_sq) & inst_masks).any(dim=1)
                    valid2 = ~viol
                else:
                    valid2 = torch.ones_like(valid1, dtype=torch.bool)
                kept = torch.where(valid1 & valid2)[0]
                if kept.numel() > 0:
                    inst_masks = inst_masks[kept]
                    inst_scores = inst_scores[kept]
                    n_cyl_sp = xyz_sp.shape[0]
                    rows_l, cols_l = [], []
                    max_chunk = max(1, (_MAX_INT // inst_masks.shape[0]) - 1_000_000)
                    chunk = min(n_cyl_sp, max_chunk)
                    for s in range(0, n_cyl_sp, chunk):
                        e = min(s + chunk, n_cyl_sp)
                        r, c = inst_masks[:, s:e].nonzero(as_tuple=True)
                        rows_l.append(r)
                        cols_l.append(c + s)
                    rows = torch.cat(rows_l)
                    cols = torch.cat(cols_l)
                    spi = inst_scores[rows]
                    best = torch.full((n_cyl_sp,), -1.0, device=device)
                    best_id = torch.full((n_cyl_sp,), -1, dtype=torch.long, device=device)
                    best.index_reduce_(0, cols, spi, reduce="amax")
                    bm = spi == best[cols]
                    best_id.index_put_((cols[bm],), rows[bm], accumulate=False)
                    improved = best > gscores[gsp]
                    if improved.any():
                        gscores[gsp[improved]] = best[improved]
                        prelim[gsp[improved]] = max_id + best_id[improved]
                        for i in torch.unique(best_id[improved]):
                            m = cols[rows == i]
                            best_instances.append((gsp[m], max_id + int(i), float(inst_scores[int(i)])))
                    max_id += int(inst_masks.size(0))
                votes.index_put_((gsp, sem), torch.ones_like(gsp, dtype=votes.dtype), accumulate=True)
            else:
                sem = (bgfg_sp > 0).long().squeeze(1)
                votes.index_put_((gsp, sem), torch.ones_like(gsp, dtype=votes.dtype), accumulate=True)
            empty_cache(device)
        report("instances", 1.0, "merging instances")
        final_sem = torch.argmax(votes, dim=1)
        final_sem[votes.sum(1) == 0] = -1
        prelim[final_sem == cfg.bg_semantic_class] = -1
        unq_best = [(ix, iid, sc) for ix, iid, sc in best_instances if torch.any(prelim[ix] == iid)]
        labels, scores = _merge_overlapping(prelim.shape[0], unq_best, device, sp_sizes,
                                            cfg.overlap_th)
        nonbg = labels >= 0
        _, remap = torch.unique(labels[nonbg], return_inverse=True)
        labels = torch.full_like(labels, 0)
        labels[nonbg] = remap + 1
        scores[scores < 0] = 0
        spn = sp.cpu().numpy()
        return (final_sem.cpu().numpy()[spn], labels.cpu().numpy()[spn], scores.cpu().numpy()[spn])


def _merge_overlapping(n_points, best_instances, device, sizes, overlap_threshold):
    """Upstream _merge_overlapping_instances (allow_overwrite=False, size aware)."""
    labels = torch.full((n_points,), -1, dtype=int, device=device)
    scores = torch.full((n_points,), -1.0, dtype=float, device=device)
    if not best_instances:
        return labels, scores
    best_instances = sorted(best_instances, key=lambda x: -x[2])
    taken = torch.zeros((n_points,), dtype=bool, device=device)
    for idx, iid, score in best_instances:
        s = sizes[idx]
        ov = taken[idx]
        total = s.sum()
        overlap = (s[ov].sum() / total).item() if total > 0 else 0.0
        if overlap > overlap_threshold:
            continue
        idx = idx[~taken[idx]]
        if idx.numel() == 0:
            continue
        labels[idx] = iid
        scores[idx] = score
        taken[idx] = True
    return labels, scores
