"""Tree segmentation: the network and the whole-plot inference.

The computing part of the Tree segmentation tool, run by
tools/treeseg_worker.py in the Python environment of the classifiers
(numpy, torch, spconv). It is a port of the tree instance model of its
authors (the network and its inference, credited in About), reproducing
their inference step by step:

1. the plot is shifted by the mean of its plan coordinates and by its
   lowest height (``normalise``);
2. vertical cylinders of 16 m radius are placed every ``step`` metres from
   the minimum corner of the plot (``cylinder_centers``);
3. the points of a cylinder are averaged on a 20 cm grid, the network
   gives every cell a class (ground, wood, leaf) and proposes trees, each
   with a score (``TreeNet.predict_crop``);
4. every point takes the class most cylinders gave it, and the tree of the
   best score that claims it; trees are then merged across cylinders by
   their score (``TreeNet.inference``).

Two parts of the reference come from compiled packages that the plugin
does not install; they are written here in plain PyTorch with the same
results: the averages per cell (``scatter_mean``) and the farthest point
sampling of the tree proposals (``farthest_point_sampling``, started at
the first point where the reference starts at a random one, so that a run
always gives the same trees). The points of each cylinder are found with
a grid index instead of a test of every point of the plot, with the
reference's exact test on the candidates.

No QGIS imports. Loaded by file in the worker, as a module of the package
in the tests and in QGIS.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

try:
    from . import treeseg_config as config
except ImportError:          # loaded by file, outside the plugin's package
    import importlib.util as _util
    import sys as _sys
    from pathlib import Path as _Path

    _name = "alc_treeseg_config"
    if _name in _sys.modules:
        config = _sys.modules[_name]
    else:
        _spec = _util.spec_from_file_location(
            _name, str(_Path(__file__).resolve().parent / "treeseg_config.py"))
        config = _util.module_from_spec(_spec)
        _sys.modules[_name] = config
        _spec.loader.exec_module(config)


# Nearest-neighbour search of a crop above the model's point limit: blocks of
# at most NEAREST_ROWS x NEAREST_COLS distances (256 MB in float32).
NEAREST_ROWS = 2048
NEAREST_COLS = 32768


# ---------------------------------------------------------------------------
# geometry without the network (numpy)
# ---------------------------------------------------------------------------
def normalise(xyz: np.ndarray) -> tuple:
    """(float32 coordinates as the model sees them, shift). The plot is
    shifted by the mean of x and y and the minimum of z, in double
    precision, then stored in single precision, as the reference prepares
    its plots."""
    xyz = np.asarray(xyz, dtype=np.float64)
    shift = np.array([xyz[:, 0].mean(), xyz[:, 1].mean(), xyz[:, 2].min()])
    return (xyz - shift).astype(np.float32), shift


def cylinder_centers(x_min: float, x_max: float, y_min: float, y_max: float,
                     step: float) -> list:
    """Centres of the plan grid of overlapping cylinders, from the minimum
    corner, the reference's loop (repeated addition, both ends included)."""
    centers = []
    x = x_min
    while x <= x_max:
        y = y_min
        while y <= y_max:
            centers.append((x, y))
            y += step
        x += step
    return centers


def merge_instances_by_score(num_points: int, candidates: list, overlap_thr: float):
    """Greedy merge of the trees of all cylinders: visited by descending
    score, a tree is dropped when more than ``overlap_thr`` of its points
    are already taken by a kept one; a kept tree writes its number and
    score on all its points."""
    labels = np.full(num_points, -1, dtype=np.int64)
    scores = np.full(num_points, -1.0, dtype=float)
    taken = np.zeros(num_points, dtype=bool)
    for points, instance_id, score in sorted(candidates, key=lambda m: -m[2]):
        if taken[points].mean() > overlap_thr:
            continue
        labels[points] = instance_id
        scores[points] = score
        taken[points] = True
    return labels, scores


class PlanIndex:
    """Points of a plot bucketed by plan cells, to find the points of a
    cylinder without testing every point of the plot. ``members(cx, cy, r)``
    returns, in ascending order, the indices whose plan distance to the
    centre passes the reference's test (computed by ``exact``)."""

    def __init__(self, xy: np.ndarray, cell: float):
        self.cell = float(cell)
        self.low = xy.min(0).astype(np.float64)
        ij = np.floor((xy.astype(np.float64) - self.low) / self.cell).astype(np.int64)
        self.shape = ij.max(0) + 1
        key = ij[:, 0] * self.shape[1] + ij[:, 1]
        self.order = np.argsort(key, kind="stable")
        self.sorted = key[self.order]

    def candidates(self, cx: float, cy: float, radius: float) -> np.ndarray:
        """Indices of the points in the cells that the cylinder's square
        touches (with one cell of margin), ascending."""
        i0 = max(0, int(math.floor((cx - radius - self.low[0]) / self.cell)) - 1)
        i1 = min(int(self.shape[0]) - 1, int(math.floor((cx + radius - self.low[0]) / self.cell)) + 1)
        j0 = max(0, int(math.floor((cy - radius - self.low[1]) / self.cell)) - 1)
        j1 = min(int(self.shape[1]) - 1, int(math.floor((cy + radius - self.low[1]) / self.cell)) + 1)
        if i1 < i0 or j1 < j0:
            return np.zeros(0, dtype=np.int64)
        parts = []
        for i in range(i0, i1 + 1):
            a = np.searchsorted(self.sorted, i * self.shape[1] + j0, side="left")
            b = np.searchsorted(self.sorted, i * self.shape[1] + j1, side="right")
            if b > a:
                parts.append(self.order[a:b])
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.sort(np.concatenate(parts))


def out_of_memory(error) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return "out of memory" in text or "outofmemory" in text


def codes_of(semantic: np.ndarray, before: np.ndarray) -> np.ndarray:
    """LAS codes of the classes 0, 1, 2; a point no cylinder saw (-1) keeps
    its input code."""
    semantic = np.asarray(semantic)
    codes = np.asarray(before, dtype=np.uint8).copy()
    seen = semantic >= 0
    codes[seen] = np.asarray(config.CODES, dtype=np.uint8)[semantic[seen].astype(np.int64)]
    return codes


# ---------------------------------------------------------------------------
# the network (torch)
# ---------------------------------------------------------------------------
def _torch_parts():
    """The torch modules of the network, built on first use (torch is
    imported only where the network runs)."""
    import torch
    import torch.nn as nn

    def scatter_mean(src, index, dim_size):
        total = torch.zeros((dim_size,) + tuple(src.shape[1:]), dtype=src.dtype,
                            device=src.device)
        total.index_add_(0, index, src)
        count = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
        count.index_add_(0, index, torch.ones(len(index), dtype=src.dtype, device=src.device))
        return total / count.clamp(min=1).view((-1,) + (1,) * (src.dim() - 1))

    def farthest_point_sampling(x, ratio):
        """ceil(ratio * n) indices, the reference's rule (squared distance
        to the chosen set, next = its maximum), from the first point."""
        n = len(x)
        k = int(math.ceil(float(ratio) * n))
        chosen = torch.empty(k, dtype=torch.long, device=x.device)
        dist = torch.full((n,), float("inf"), dtype=x.dtype, device=x.device)
        last = 0
        for i in range(k):
            chosen[i] = last
            dist = torch.minimum(dist, ((x - x[last]) ** 2).sum(1))
            last = int(torch.argmax(dist))
        return chosen

    def voxelize(coord, voxel_size):
        grid_coord = torch.floor((coord - coord.min(0)[0]) / voxel_size).int()
        xy = coord[:, :2]
        xy_center = (xy.min(0)[0] + xy.max(0)[0]) / 2
        feat = torch.cat([xy - xy_center, coord[:, 2:3]], dim=1)
        grid_coord, inverse = torch.unique(grid_coord, dim=0, return_inverse=True)
        feat = scatter_mean(feat, inverse, grid_coord.shape[0])
        return grid_coord, feat, inverse

    def grid_sample_mean(coord, index, grid_size):
        grid = torch.floor(coord / grid_size).to(torch.int32)
        _, inverse = torch.unique(grid, return_inverse=True, dim=0)
        num_cells = int(inverse.max()) + 1
        mean_coord = scatter_mean(coord, inverse, num_cells)
        cell_index = torch.full((num_cells,), -1, device=index.device, dtype=index.dtype)
        cell_index.index_copy_(0, inverse, index)
        return mean_coord, cell_index, inverse

    def mask_matrix_nms(masks, labels, scores):
        """Matrix NMS with the linear kernel (the reference's setting)."""
        if len(labels) == 0:
            return (scores.new_zeros(0), labels.new_zeros(0),
                    masks.new_zeros(0, *masks.shape[-1:]), labels.new_zeros(0))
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

    class CrossAttentionLayer(nn.Module):
        def __init__(self, d_model, num_heads, dropout, fix=False):
            super().__init__()
            self.fix = fix
            self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                              batch_first=True)
            self.norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, sources, queries, attn_masks=None):
            outputs = []
            for i in range(len(sources)):
                attn_mask = attn_masks[i] if attn_masks is not None else None
                output, _ = self.attn(queries[i], sources[i], sources[i], attn_mask=attn_mask)
                if self.fix:
                    output = self.dropout(output)
                output = output + queries[i]
                if self.fix:
                    output = self.norm(output)
                outputs.append(output)
            return outputs

    class SelfAttentionLayer(nn.Module):
        def __init__(self, d_model, num_heads, dropout):
            super().__init__()
            self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                              batch_first=True)
            self.norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            out = []
            for y in x:
                z, _ = self.attn(y, y, y)
                out.append(self.norm(self.dropout(z) + y))
            return out

    class FFN(nn.Module):
        def __init__(self, d_model, hidden_dim, dropout, activation_fn):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU() if activation_fn == "relu" else nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.Dropout(dropout),
            )
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x):
            return [self.norm(self.net(y) + y) for y in x]

    class QueryDecoder(nn.Module):
        def __init__(self, num_layers=6, num_semantic_queries=3, in_channels=72, d_model=256,
                     num_heads=8, hidden_dim=1024, dropout=0.0, activation_fn="gelu",
                     iter_pred=True, attn_mask=True, fix_attention=True, objectness_flag=True):
            super().__init__()
            if not (iter_pred and attn_mask and objectness_flag):
                raise ValueError("This port runs the decoder of the published model only")
            self.input_proj = nn.Sequential(nn.Linear(in_channels, d_model),
                                            nn.LayerNorm(d_model), nn.ReLU())
            self.query_proj = nn.Sequential(nn.Linear(in_channels, d_model), nn.ReLU(),
                                            nn.Linear(d_model, d_model))
            self.semantic_queries = nn.Embedding(num_semantic_queries, in_channels)
            self.cross_attn_layers = nn.ModuleList(
                [CrossAttentionLayer(d_model, num_heads, dropout, fix_attention)
                 for _ in range(num_layers)])
            self.self_attn_layers = nn.ModuleList(
                [SelfAttentionLayer(d_model, num_heads, dropout) for _ in range(num_layers)])
            self.ffn_layers = nn.ModuleList(
                [FFN(d_model, hidden_dim, dropout, activation_fn) for _ in range(num_layers)])
            self.out_norm = nn.LayerNorm(d_model)
            self.out_score = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                           nn.Linear(d_model, 1))
            self.x_mask = nn.Sequential(nn.Linear(in_channels, d_model), nn.ReLU(),
                                        nn.Linear(d_model, d_model))

        def _head(self, query, mask_feat):
            norm_query = self.out_norm(query)
            score = self.out_score(norm_query)
            pred_mask = torch.einsum("nd,md->nm", norm_query, mask_feat)
            attn_mask = pred_mask.sigmoid() < 0.5
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            return score, pred_mask, attn_mask.detach()

        def forward(self, x, queries):
            """x (V, C) voxel features, queries (Q, C): masks (Q + S, V) and
            scores (Q + S, 1) of the last layer (S semantic queries last)."""
            inst_feat = self.input_proj(x)
            mask_feat = self.x_mask(x)
            query = self.query_proj(torch.cat([queries, self.semantic_queries.weight.to(
                queries.device)], dim=0))
            score, mask, attn = self._head(query, mask_feat)
            for i in range(len(self.cross_attn_layers)):
                query = self.cross_attn_layers[i]([inst_feat], [query], [attn])[0]
                query = self.self_attn_layers[i]([query])[0]
                query = self.ffn_layers[i]([query])[0]
                score, mask, attn = self._head(query, mask_feat)
            return mask, score

    def head(in_channels, hidden_channels, out_channels):
        return [nn.Linear(in_channels, hidden_channels, bias=False),
                nn.BatchNorm1d(hidden_channels), nn.LeakyReLU(0.2),
                nn.Linear(hidden_channels, out_channels)]

    class TreeNet(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.embed_head = nn.Sequential(*head(config.BACKBONE_OUT_CHANNELS,
                                                  config.HEAD_CHANNELS, config.EMBED_CHANNELS))
            self.binary_sem_head = nn.Sequential(
                *head(config.BACKBONE_OUT_CHANNELS, config.HEAD_CHANNELS, 2),
                nn.LogSoftmax(dim=-1))
            decoder = dict(config.DECODER)
            decoder.update(in_channels=config.BACKBONE_OUT_CHANNELS,
                           num_semantic_queries=config.NUM_CLASSES)
            self.decoder = QueryDecoder(**decoder)
            self.cfg = dict(config.TEST)

        def extract_feat(self, coord):
            grid_coord, feat, inverse = voxelize(coord, config.VOXEL_M)
            point = self.backbone(dict(
                feat=feat, grid_coord=grid_coord, coord=grid_coord.float(),
                batch=torch.zeros(len(grid_coord), dtype=torch.long, device=coord.device)))
            return point.feat, inverse

        def sample_queries(self, embed, binary_logits):
            tree = torch.where(binary_logits.argmax(1) == 1)[0]
            if tree.numel() == 0:
                return tree
            ratio = min(config.NUM_QUERIES / tree.numel(), 1.0)
            return tree[farthest_point_sampling(embed[tree].float(), ratio)]

        def predict_crop(self, coord):
            """(semantic per point, masks (K, N) bool, scores (K,)) of one crop."""
            cfg = self.cfg
            x, inverse = self.extract_feat(coord)
            embed = self.embed_head(x)
            binary_logits = self.binary_sem_head(x)
            tree = torch.where(binary_logits.argmax(1) == 1)[0]
            if tree.numel() <= 1:
                empty = torch.zeros(0, len(coord), dtype=torch.bool, device=coord.device)
                return binary_logits.argmax(1)[inverse], empty, coord.new_zeros(0)
            selected = self.sample_queries(embed, binary_logits)
            pred_masks, pred_scores = self.decoder(x, x[selected])
            n = config.NUM_CLASSES
            semantic = pred_masks[-n:].sigmoid()[:, inverse].argmax(0)
            ground = coord[semantic == 0]
            ground_z_max = ground[:, 2].max().item() if len(ground) else float("inf")
            num_queries = len(selected)
            scores, topk = pred_scores[:-n].flatten().topk(
                min(cfg["topk_insts"], num_queries), sorted=False)
            masks = pred_masks[:-n][topk].sigmoid()
            mask_thr = masks > cfg["obj_normalization_thr"]
            scores = scores * (masks * mask_thr).sum(1) / (mask_thr.sum(1) + 1e-6)
            labels = torch.zeros_like(topk)
            scores, _, masks, _ = mask_matrix_nms(masks, labels, scores)
            masks = (masks > cfg["sp_score_thr"])[:, inverse]
            stuff = torch.isin(semantic, torch.tensor(cfg["stuff_classes"], device=coord.device))
            num_mask_points = masks.sum(1)
            scores[(masks & stuff).sum(1) > num_mask_points / 2] = 0
            scores[num_mask_points == 0] = 0
            for i in torch.where(num_mask_points > 0)[0].tolist():
                if coord[masks[i], 2].min().item() > ground_z_max + 5:
                    scores[i] = 0
            keep = (scores > cfg["inst_score_thr"]) & (num_mask_points > cfg["npoint_thr"])
            return semantic, masks[keep], scores[keep]

    return dict(TreeNet=TreeNet, grid_sample_mean=grid_sample_mean,
                farthest_point_sampling=farthest_point_sampling, scatter_mean=scatter_mean,
                voxelize=voxelize, mask_matrix_nms=mask_matrix_nms)


def _add_cpu_bias(module, _inputs, output):
    return output.replace_feature(output.features + module.cpu_bias)


class Predictor:
    """The network, loaded once, run cylinder by cylinder."""

    def __init__(self, weights_path, device: str = "cuda"):
        import torch

        try:
            from .litept.model_v1m2 import LitePTV1M2
        except ImportError:      # loaded by file: the worker registers the package
            from alc_backbone.model_v1m2 import LitePTV1M2

        self.torch = torch
        self.device = torch.device(device)
        self.parts = _torch_parts()
        net = self.parts["TreeNet"](LitePTV1M2(**dict(config.ARCHITECTURE)))
        with open(weights_path, "rb") as stream:
            checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict):
            raise RuntimeError("The weights file of the tree model holds no tensors.")
        state = {(k[len("module."):] if k.startswith("module.") else k): v
                 for k, v in state.items()}
        wanted = set(net.state_dict())
        state = {k: v for k, v in state.items() if k in wanted}
        missing = wanted - set(state)
        if missing:
            raise RuntimeError("The weights file is not the one of the tree model "
                               f"({len(missing)} parts missing).")
        net.load_state_dict({k: v.float() if v.is_floating_point() else v
                             for k, v in state.items()}, strict=True)
        net.eval()
        for module in net.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
        if self.device.type != "cuda":
            # spconv's default convolutions are CUDA only; its native ones run
            # on the processor with the same weights, the bias added after.
            from spconv.pytorch import ConvAlgo
            from spconv.pytorch.conv import SparseConvolution
            for module in net.modules():
                if isinstance(module, SparseConvolution):
                    module.algo = ConvAlgo.Native
                    if module.bias is not None:
                        bias = module.bias.detach().clone()
                        module.bias = None
                        module.register_buffer("cpu_bias", bias)
                        module.register_forward_hook(_add_cpu_bias)
        self.net = net.to(self.device)

    def release(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def inference(self, coord: np.ndarray, step: float = config.STEP_M,
                  progress: Callable[[float], None] = lambda _f: None,
                  cancelled: Callable[[], bool] = lambda: False,
                  seed: int = 0) -> dict:
        """The reference's whole-plot inference on ``coord`` (float32 (N, 3),
        from ``normalise``). Returns ``semantic`` (N,) (-1 where no cylinder
        voted), ``instance`` (N,) (-1 for no tree, else 0..K-1),
        ``instance_scores`` (K,), ``point_scores`` (N,) and ``cylinders``."""
        torch = self.torch
        cfg = self.net.cfg
        device = self.device
        rng = np.random.RandomState(seed)
        grid_sample_mean = self.parts["grid_sample_mean"]
        radius = cfg["radius"]
        num_points = len(coord)
        coord_np = np.asarray(coord, dtype=np.float32)
        coord_t = torch.from_numpy(coord_np).to(device)
        votes = torch.zeros(num_points, config.NUM_CLASSES, dtype=torch.int32, device=device)
        instance = np.full(num_points, -1, dtype=np.int64)
        point_score = np.zeros(num_points, dtype=float)
        candidates = []
        num_instances = 0
        # The reference takes min and max of the float32 coordinates, as Python floats.
        x_min, x_max = float(coord_np[:, 0].min()), float(coord_np[:, 0].max())
        y_min, y_max = float(coord_np[:, 1].min()), float(coord_np[:, 1].max())
        centers = cylinder_centers(x_min, x_max, y_min, y_max, step)
        index = PlanIndex(coord_np[:, :2], max(radius / 2.0, 1.0))
        x_t, y_t = coord_t[:, 0], coord_t[:, 1]
        with torch.inference_mode():
            for number, (cx, cy) in enumerate(centers):
                if cancelled():
                    raise InterruptedError()
                near = index.candidates(cx, cy, radius)
                if len(near):
                    near_t = torch.from_numpy(near).to(device)
                    inside = (x_t[near_t] - cx) ** 2 + (y_t[near_t] - cy) ** 2 <= radius ** 2
                    pc1_index = near_t[inside]
                else:
                    pc1_index = torch.zeros(0, dtype=torch.long, device=device)
                if len(pc1_index) == 0:
                    progress((number + 1) / len(centers))
                    continue
                pc1 = coord_t[pc1_index]
                pc2, _, pc1_to_pc2 = grid_sample_mean(pc1, pc1_index, config.VOXEL_M)
                if len(pc2) <= cfg["max_points"]:
                    pc3, pc1_to_pc3 = pc2, pc1_to_pc2
                else:
                    choice = torch.from_numpy(
                        rng.choice(len(pc2), cfg["max_points"], replace=False)).to(device)
                    pc3 = pc2[choice]
                    pc2_to_pc3 = nearest_index(pc2, pc3)
                    pc1_to_pc3 = pc2_to_pc3[pc1_to_pc2]

                semantic, masks, scores = self.net.predict_crop(pc3)
                votes.index_put_((pc1_index, semantic[pc1_to_pc3]),
                                 torch.ones_like(pc1_index, dtype=torch.int32), accumulate=True)

                dist = torch.sqrt((pc3[:, 0] - cx) ** 2 + (pc3[:, 1] - cy) ** 2)
                near_edge = dist > radius - cfg["edge_margin"]
                keep = (scores > cfg["score_thr"]) & ~(masks & near_edge).any(1)
                if keep.any():
                    masks, scores = masks[keep], scores[keep]
                    chunk = max(1, torch.iinfo(torch.int32).max // len(masks) - 1_000_000)
                    rows, cols = [], []
                    for s in range(0, len(pc1), chunk):
                        r, c = masks[:, pc1_to_pc3[s:s + chunk]].nonzero(as_tuple=True)
                        rows.append(r)
                        cols.append(c + s)
                    rows, cols = torch.cat(rows), torch.cat(cols)
                    hit_score = scores[rows]
                    best_score = torch.full((len(pc1),), -1.0, device=device)
                    best_score.index_reduce_(0, cols, hit_score, reduce="amax")
                    best_mask = torch.full((len(pc1),), -1, dtype=torch.long, device=device)
                    is_best = hit_score == best_score[cols]
                    best_mask[cols[is_best]] = rows[is_best]
                    pc1_index_np = pc1_index.cpu().numpy()
                    best_score = best_score.cpu().numpy()
                    best_mask = best_mask.cpu().numpy()
                    better = best_score > point_score[pc1_index_np]
                    if better.any():
                        point_score[pc1_index_np[better]] = best_score[better]
                        instance[pc1_index_np[better]] = num_instances + best_mask[better]
                        rows_np, cols_np = rows.cpu().numpy(), cols.cpu().numpy()
                        scores_np = scores.cpu().numpy()
                        for m in np.unique(best_mask[better]):
                            candidates.append((pc1_index_np[cols_np[rows_np == m]],
                                               num_instances + int(m), float(scores_np[m])))
                    num_instances += len(masks)
                progress((number + 1) / len(centers))

        votes = votes.cpu().numpy()
        del coord_t
        self.release()
        semantic = votes.argmax(1)
        semantic[votes.sum(1) == 0] = -1
        instance[semantic == 0] = -1
        valid = instance >= 0
        if valid.any():
            small = np.bincount(instance[valid]) < cfg["min_instance_points"]
            remove = valid.copy()
            remove[valid] = small[instance[valid]]
            instance[remove] = -1
        candidates = [c for c in candidates if np.any(instance[c[0]] == c[1])]
        instance, point_score = merge_instances_by_score(num_points, candidates,
                                                         cfg["merge_overlap_thr"])
        ids = np.unique(instance)
        ids = ids[ids >= 0]
        lut = np.full(ids.max() + 1 if len(ids) else 1, -1, dtype=np.int64)
        lut[ids] = np.arange(len(ids))
        instance[instance >= 0] = lut[instance[instance >= 0]]
        instance_scores = np.zeros(len(ids), dtype=float)
        if len(ids):
            _, first = np.unique(instance, return_index=True)
            first = first[-len(ids):]
            instance_scores = point_score[first]
        return dict(semantic=semantic, instance=instance, instance_scores=instance_scores,
                    point_scores=point_score, cylinders=len(centers))


def nearest_index(query, reference, rows: int = NEAREST_ROWS, cols: int = NEAREST_COLS):
    """Index in ``reference`` of the nearest point of each ``query`` point,
    the first one on a tie, as ``torch.cdist(query, reference).argmin(1)``
    gives it, with at most ``rows`` x ``cols`` distances in memory at a time
    (the full matrix of a crop above the model's point limit would need tens
    of GB)."""
    import torch
    out = torch.empty(len(query), dtype=torch.long, device=query.device)
    for s in range(0, len(query), rows):
        part = query[s:s + rows]
        best = torch.full((len(part),), float("inf"), dtype=part.dtype, device=part.device)
        best_index = torch.zeros(len(part), dtype=torch.long, device=part.device)
        for t in range(0, len(reference), cols):
            distance = torch.cdist(part, reference[t:t + cols])
            index = distance.argmin(1)
            value = distance.gather(1, index[:, None])[:, 0]
            # Strictly smaller: on a tie the earlier block (lower index) stays.
            better = value < best
            best = torch.where(better, value, best)
            best_index = torch.where(better, index + t, best_index)
            del distance
        out[s:s + rows] = best_index
    return out


# Review notes of a tree (field "review" of the tree layers): the model's own
# result is kept, these trees are marked for a look.
MOSTLY_GROUND = "mostly ground"
NO_WOOD = "no wood"


def tree_table(xyz: np.ndarray, instance: np.ndarray, scores: np.ndarray,
               xy_to_m: float = 1.0, z_to_m: float = 1.0,
               semantic: Optional[np.ndarray] = None) -> list:
    """One row per tree (number = instance + 1): its top, height, points by
    class, score, and its outline in plan (convex hull, file coordinates),
    with crown area and diameter of the circle of that area (metres).

    ``xyz`` is in the file's coordinates; ``xy_to_m`` and ``z_to_m`` turn
    them into metres, ``z_to_m`` negative when the vertical axis of the CRS
    points down (a depth): the top is then the point of smallest Z. The top
    keeps the file's coordinates of that point (``z_top`` in the file's
    units and direction); the height is the vertical span of all the points
    of the tree, in metres, always positive. ``semantic`` (0 ground, 1 wood,
    2 leaf, -1 unseen) gives the points of each class and the review note:
    "mostly ground" when ground points outnumber wood and leaf together,
    "no wood" when the tree has no wood point. ``score`` is the model's
    ranking of the tree as it comes out of it (higher is surer; it is not a
    probability and can be a little above 1)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    order = np.argsort(instance, kind="stable")
    sorted_ids = instance[order]
    starts = np.searchsorted(sorted_ids, np.arange(len(scores)), side="left")
    ends = np.searchsorted(sorted_ids, np.arange(len(scores)), side="right")
    rows = []
    for k in range(len(scores)):
        members = order[starts[k]:ends[k]]
        if not len(members):
            continue
        pts = xyz[members]
        up = pts[:, 2] * z_to_m
        top = int(np.argmax(up))
        hull = convex_hull(pts[:, :2])
        area = polygon_area(hull) * xy_to_m ** 2
        row = dict(
            tree_id=k + 1, x=float(pts[top, 0]), y=float(pts[top, 1]), z_top=float(pts[top, 2]),
            height_m=round(float(up.max() - up.min()), 3),
            points=int(len(members)), score=round(float(scores[k]), 6),
            crown_area_m2=round(float(area), 2),
            crown_diameter_m=round(float(2.0 * math.sqrt(area / math.pi)), 2) if area > 0 else 0.0,
            hull=[(float(a), float(b)) for a, b in hull])
        if semantic is not None:
            counts = np.bincount(semantic[members][semantic[members] >= 0], minlength=3)
            ground, wood, leaf = (int(value) for value in counts[:3])
            notes = []
            if ground > wood + leaf:
                notes.append(MOSTLY_GROUND)
            if wood == 0:
                notes.append(NO_WOOD)
            row.update(ground_points=ground, wood_points=wood, leaf_points=leaf,
                       review=", ".join(notes))
        rows.append(row)
    return rows


def convex_hull(xy: np.ndarray) -> np.ndarray:
    """Convex hull of plan points (Andrew's monotone chain), counter-clockwise."""
    pts = np.unique(np.asarray(xy, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def polygon_area(ring: np.ndarray) -> float:
    if len(ring) < 3:
        return 0.0
    x, y = ring[:, 0], ring[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def typical_spacing(xyz: np.ndarray, cell_m: float = 0.5) -> float:
    """Typical distance between neighbouring points on the scanned surfaces:
    the points of each occupied ``cell_m`` cube taken as a surface across
    it, the median over the points (as the Wood and leaf separation tool)."""
    cells = np.floor((xyz - xyz.min(0)) / cell_m).astype(np.int64)
    size = cells.max(0) + 1
    key = (cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2]
    _keys, counts = np.unique(key, return_counts=True)
    order = np.argsort(counts, kind="stable")
    cumulative = np.cumsum(counts[order].astype(np.float64))
    middle = order[min(len(order) - 1, int(np.searchsorted(cumulative, cumulative[-1] / 2.0)))]
    return float(cell_m / math.sqrt(max(1.0, float(counts[middle]))))


def estimate_seconds(points: int, cylinders: int, device: str) -> Optional[float]:
    """Rough duration for the run's first message (measured on the tool's
    benchmark runs); None when unknown."""
    if device != "cuda":
        return None
    return 0.25 * cylinders + points / 4e6
