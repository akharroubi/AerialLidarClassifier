"""Network modules of SCATR-ITS (inference only), without mmengine / mmdet3d.

Module names, construction order and parameter shapes are kept identical to the
upstream code so that (1) the original checkpoints load with zero missing /
unexpected keys and (2) building the modules consumes the CPU random stream
exactly like upstream (needed to reproduce upstream's seeded ``torch.randint``
call in the cylinder layout).

Upstream sources: scatr_its/spconv_unet.py (adapted from SPFormer),
scatr_its/tools.py (MLP, FastBatchNorm1d, Seq), scatr_its/query_decoder.py,
scatr_its/dynamic_queries.py. Licence: see licenses/.
"""
from __future__ import annotations

import functools
from collections import OrderedDict
from typing import Callable, Dict, List, Optional

import spconv.pytorch as spconv
import torch
from spconv.pytorch import SparseConvTensor
from spconv.pytorch.modules import SparseModule
from torch import Tensor, nn

_BN = functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1)


# --------------------------------------------------------------------------- backbone
class ResidualBlock(SparseModule):
    def __init__(self, in_channels, out_channels, norm_fn: Callable = _BN, indice_key=None,
                 normalize_before=True):
        super().__init__()
        if in_channels == out_channels:
            self.i_branch = spconv.SparseSequential(nn.Identity())
        else:
            self.i_branch = spconv.SparseSequential(
                spconv.SubMConv3d(in_channels, out_channels, kernel_size=1, bias=False))
        assert normalize_before
        self.conv_branch = spconv.SparseSequential(
            norm_fn(in_channels), nn.ReLU(),
            spconv.SubMConv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False,
                              indice_key=indice_key),
            norm_fn(out_channels), nn.ReLU(),
            spconv.SubMConv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False,
                              indice_key=indice_key),
        )

    def forward(self, input: SparseConvTensor) -> SparseConvTensor:
        identity = SparseConvTensor(input.features, input.indices, input.spatial_shape,
                                    input.batch_size)
        output = self.conv_branch(input)
        return output.replace_feature(output.features + self.i_branch(identity).features)


class SpConvUNet(nn.Module):
    def __init__(self, num_planes: List[int], norm_fn: Callable = _BN, block_reps: int = 2,
                 indice_key_id: int = 1, return_blocks: bool = True):
        super().__init__()
        self.return_blocks = return_blocks
        self.num_planes = num_planes
        blocks = OrderedDict({f"block{i}": ResidualBlock(num_planes[0], num_planes[0], norm_fn,
                                                         indice_key=f"subm{indice_key_id}")
                              for i in range(block_reps)})
        self.blocks = spconv.SparseSequential(blocks)
        if len(num_planes) > 1:
            self.conv = spconv.SparseSequential(
                norm_fn(num_planes[0]), nn.ReLU(),
                spconv.SparseConv3d(num_planes[0], num_planes[1], kernel_size=2, stride=2,
                                    bias=False, indice_key=f"spconv{indice_key_id}"))
            self.u = SpConvUNet(num_planes[1:], norm_fn, block_reps, indice_key_id + 1,
                                return_blocks)
            self.deconv = spconv.SparseSequential(
                norm_fn(num_planes[1]), nn.ReLU(),
                spconv.SparseInverseConv3d(num_planes[1], num_planes[0], kernel_size=2,
                                           bias=False, indice_key=f"spconv{indice_key_id}"))
            tail = OrderedDict()
            for i in range(block_reps):
                tail[f"block{i}"] = ResidualBlock(num_planes[0] * (2 - i), num_planes[0], norm_fn,
                                                  indice_key=f"subm{indice_key_id}")
            self.blocks_tail = spconv.SparseSequential(tail)

    def forward(self, input, previous_outputs=None):
        output = self.blocks(input)
        identity = SparseConvTensor(output.features, output.indices, output.spatial_shape,
                                    output.batch_size)
        if len(self.num_planes) > 1:
            output_decoder = self.conv(output)
            output_decoder, previous_outputs = self.u(output_decoder, previous_outputs)
            output_decoder = self.deconv(output_decoder)
            output = output.replace_feature(torch.cat((identity.features, output_decoder.features), 1))
            output = self.blocks_tail(output)
        if previous_outputs is None:
            previous_outputs = []
        previous_outputs.append(output)
        return output, previous_outputs


# --------------------------------------------------------------------------- small MLPs
class FastBatchNorm1d(nn.Module):
    def __init__(self, num_features: int, momentum: float = 0.1, **kwargs):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(num_features, momentum=momentum, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        assert x.dim() == 2
        x = x.unsqueeze(2).transpose(0, 2)
        x = self.batch_norm(x)
        return x.transpose(0, 2).squeeze(dim=2)


_LEAKY = nn.LeakyReLU(0.2)  # upstream shares one default-argument instance


def MLP(channels: List[int], activation: nn.Module = _LEAKY, bn_momentum: float = 0.1,
        bias: bool = True) -> nn.Sequential:
    return nn.Sequential(*[nn.Sequential(nn.Linear(channels[i - 1], channels[i], bias=bias),
                                         FastBatchNorm1d(channels[i], momentum=bn_momentum),
                                         activation)
                           for i in range(1, len(channels))])


class Seq(nn.Sequential):
    def __init__(self):
        super().__init__()
        self._num_modules = 0

    def append(self, module: nn.Module):
        self.add_module(str(self._num_modules), module)
        self._num_modules += 1
        return self


def _head(num_channels: int, out: int) -> Seq:
    return Seq().append(MLP([num_channels, num_channels], bias=False)).append(
        nn.Linear(num_channels, out))


def _input_conv(in_channels: int, num_channels: int):
    return spconv.SparseSequential(spconv.SubMConv3d(in_channels, num_channels, kernel_size=3,
                                                     padding=1, bias=False, indice_key="subm1"))


def _output_layer(num_channels: int):
    return spconv.SparseSequential(nn.BatchNorm1d(num_channels, eps=1e-4, momentum=0.1),
                                   nn.ReLU(inplace=True))


class BackboneMixin:
    def extract_feat(self, x: SparseConvTensor) -> Tensor:
        """Features of batch item 0 in input-voxel order (upstream returns a list)."""
        x = self.input_conv(x)
        x, _ = self.unet(x)
        x = self.output_layer(x)
        return x.features


# --------------------------------------------------------------------------- decoder
class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout, fix=False):
        super().__init__()
        self.fix = fix
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        for p in self.parameters():  # upstream init_weights() called in __init__
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, queries, keys, values, attn_masks=None):
        outputs = []
        for i in range(len(keys)):
            attn_mask = attn_masks[i] if attn_masks is not None else None
            output, _ = self.attn(queries[i], keys[i], values[i], attn_mask=attn_mask)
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
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, values):
        out = []
        for i in range(len(queries)):
            z, _ = self.attn(queries[i], queries[i], values[i])
            z = self.dropout(z) + values[i]
            out.append(self.norm(z))
        return out


class FFN(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout, activation_fn):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden_dim),
                                 nn.ReLU() if activation_fn == "relu" else nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, d_model),
                                 nn.Dropout(dropout))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return [self.norm(self.net(y) + y) for y in x]


class QueryDecoder(nn.Module):
    """Upstream QueryDecoder with the configuration used by SCATR-ITS:
    num_layers=6, d_model=256, num_heads=8, hidden_dim=1024, dropout=0, gelu,
    iter_pred=True, attn_mask=True, fix_attention=True, objectness_flag=True."""

    def __init__(self, in_channels=32, num_semantic_queries=2, num_layers=6, d_model=256,
                 num_heads=8, hidden_dim=1024, dropout=0.0, activation_fn="gelu",
                 fix_attention=True):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_channels, d_model), nn.LayerNorm(d_model),
                                        nn.ReLU())
        self.query_proj = nn.Sequential(nn.Linear(in_channels, d_model), nn.ReLU(),
                                        nn.Linear(d_model, d_model))
        self.num_semantic_queries = num_semantic_queries
        self.semantic_queries = nn.Embedding(num_semantic_queries, in_channels)
        self.cross_attn_layers = nn.ModuleList([])
        self.self_attn_layers = nn.ModuleList([])
        self.ffn_layers = nn.ModuleList([])
        for _ in range(num_layers):
            self.cross_attn_layers.append(CrossAttentionLayer(d_model, num_heads, dropout, fix_attention))
            self.self_attn_layers.append(SelfAttentionLayer(d_model, num_heads, dropout))
            self.ffn_layers.append(FFN(d_model, hidden_dim, dropout, activation_fn))
        self.out_norm = nn.LayerNorm(d_model)
        self.out_score = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.x_mask = nn.Sequential(nn.Linear(in_channels, d_model), nn.ReLU(),
                                    nn.Linear(d_model, d_model))

    def _get_queries(self, queries):
        out = []
        for q in queries:
            sq = self.semantic_queries.weight
            out.append(self.query_proj(torch.cat((q, sq.to(q.device)), dim=0)))
        return out

    def _forward_head(self, queries, mask_feats):
        pred_scores, pred_masks, attn_masks = [], [], []
        for i in range(len(queries)):
            norm_query = self.out_norm(queries[i])
            pred_scores.append(self.out_score(norm_query))
            pred_mask = torch.einsum("nd,md->nm", norm_query, mask_feats[i])
            attn_mask = (pred_mask.sigmoid() < 0.5).bool()
            mask = attn_mask.sum(-1) == attn_mask.shape[-1]
            mask = mask.unsqueeze(-1).expand_as(attn_mask)
            attn_mask[mask] = False
            attn_masks.append(attn_mask.detach())
            pred_masks.append(pred_mask)
        return pred_scores, pred_masks, attn_masks

    def forward(self, feats: List[Tensor], queries: List[Tensor]) -> Dict:
        inst_feats = [self.input_proj(y) for y in feats]
        mask_feats = [self.x_mask(y) for y in feats]
        queries = self._get_queries(queries)
        pred_score, pred_mask, attn_mask = self._forward_head(queries, mask_feats)
        for i in range(len(self.cross_attn_layers)):
            queries = self.cross_attn_layers[i](queries, inst_feats, inst_feats, attn_mask)
            queries = self.self_attn_layers[i](queries, queries)
            queries = self.ffn_layers[i](queries)
            pred_score, pred_mask, attn_mask = self._forward_head(queries, mask_feats)
        return dict(masks=pred_mask, scores=pred_score)


class DynamicQueryModule(nn.Module):
    def __init__(self, bins: Dict[int, int], in_channels: int, hidden_channels: int = 128,
                 ordinal: bool = True):
        super().__init__()
        thr = torch.tensor(list(bins.keys()))
        val = torch.tensor(list(bins.values()))
        order = torch.argsort(thr)
        self.register_buffer("bin_thresholds", thr[order])
        self.register_buffer("bin_values", val[order])
        self.num_bins = len(bins)
        act = _LEAKY
        self.mlp = nn.Sequential(nn.Linear(in_channels, hidden_channels), act,
                                 nn.Linear(hidden_channels, hidden_channels), act)
        self._ordinal = ordinal
        self.out = nn.Linear(hidden_channels, self.num_bins - 1 if ordinal else self.num_bins)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        return self.out(self.mlp(x.mean(dim=1)))

    def get_query_counts(self, logits: Tensor) -> Tensor:
        if self._ordinal:
            pred_class = (torch.sigmoid(logits) > 0.5).sum(dim=1)
        else:
            pred_class = torch.softmax(logits, dim=-1).argmax(dim=1)
        return self.bin_values[pred_class]


# --------------------------------------------------------------------------- full nets
class SuperpointGeneratorNet(BackboneMixin, nn.Module):
    """Parameter container of upstream ``SuperpointGenerator`` (same construction order)."""

    def __init__(self, in_channels: int = 3, num_channels: int = 32):
        super().__init__()
        self.unet = SpConvUNet([num_channels * (i + 1) for i in range(5)], return_blocks=True)
        self.input_conv = _input_conv(in_channels, num_channels)
        self.output_layer = _output_layer(num_channels)
        self.embed = _head(num_channels, 5)
        self.bg_fg_semantic_head = _head(num_channels, 1)


class ScatrNet(BackboneMixin, nn.Module):
    """Parameter container of upstream ``SCATR_ITS`` (same construction order; the
    training criterion has no parameters and is omitted)."""

    def __init__(self, bins: Dict[int, int], in_channels: int = 3, num_channels: int = 32,
                 num_semantic_classes: int = 2):
        super().__init__()
        self.unet = SpConvUNet([num_channels * (i + 1) for i in range(5)], return_blocks=True)
        self.decoder = QueryDecoder(in_channels=num_channels,
                                    num_semantic_queries=num_semantic_classes)
        self.input_conv = _input_conv(in_channels, num_channels)
        self.output_layer = _output_layer(num_channels)
        self.embed = _head(num_channels, 5)
        self.bg_fg_semantic_head = _head(num_channels, 1)
        self.dynamic_query_head = DynamicQueryModule(bins, num_channels, ordinal=True)
