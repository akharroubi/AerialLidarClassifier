"""Test-time parameters of the two upstream weight sets, resolved from
configs/models/{superpoint_generator,scatr_its}.py + configs/datasets/{FIV2_las,ALS-XL-20-pts}.yaml
(upstream commit b58cd52). Values not listed in the dataset yaml come from the
model .py defaults. Nothing here is tuned for the port.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class SpgenConfig:
    radius: float
    num_points: int
    voxel_size: float = 0.2
    min_spatial_shape: int = 128
    fg_semantic_class: int = 1
    sp_merge_mode: str = "order"
    chunk_size: int = 20_000
    reg_lambda_fg: float = 0.003
    reg_lambda_bg: float = 0.3
    min_size: int = 1
    graph_k: int = 8
    separate_bg_fg: bool = True
    edge_weight_mode: str = "unit"
    cylinder_stride_mode: str = "max_stride"
    max_object_size: float = 4
    max_iterations: int = -1          # None upstream -> -1


@dataclass(frozen=True)
class ScatrConfig:
    radius: float
    bins: Dict[int, int]
    topk_insts: int
    npoint_thr: int
    z_diff_thr: float
    voxel_size: float = 0.2
    min_spatial_shape: int = 128
    num_points: int = 640_000
    score_th: float = 0.3
    overlap_th: float = 0.3
    cylinder_stride_mode: str = "max_stride"
    max_object_size: float = 6
    num_semantic_classes: int = 2
    fg_semantic_class: int = 1
    bg_semantic_class: int = 0
    sp_size_aware: bool = True
    test_mode: bool = True            # quantise embeddings before FPS
    obj_normalization: bool = True
    obj_normalization_thr: float = 0.01
    sp_score_thr: float = 0.15
    nms: bool = True
    matrix_nms_kernel: str = "linear"


@dataclass(frozen=True)
class Variant:
    name: str
    upstream_name: str
    spgen_ckpt: str
    model_ckpt: str
    spgen: SpgenConfig
    scatr: ScatrConfig
    seed: int = 33
    description: str = ""


VARIANTS = {
    "dense": Variant(
        name="dense", upstream_name="FIV2_las",
        spgen_ckpt="spgen_FIV2_las.pt", model_ckpt="model_FIV2_las.pt",
        spgen=SpgenConfig(radius=46, num_points=5_000_000),
        scatr=ScatrConfig(radius=16, bins={0: 100, 10: 250, 20: 300, 40: 400, 80: 500},
                          topk_insts=500, npoint_thr=10, z_diff_thr=5),
        description="FOR-instanceV2 weights: dense TLS / MLS / ULS",
    ),
    "als": Variant(
        name="als", upstream_name="ALS-XL-20-pts",
        spgen_ckpt="spgen_ALS-XL-20-pts.pt", model_ckpt="model_ALS-XL-20-pts.pt",
        spgen=SpgenConfig(radius=32, num_points=10_000_000),
        scatr=ScatrConfig(radius=24, bins={0: 150, 15: 300, 25: 900, 45: 1350, 75: 1800},
                          topk_insts=1800, npoint_thr=5, z_diff_thr=20),
        description="ALS-XL-20-pts weights: airborne laser scanning",
    ),
}
