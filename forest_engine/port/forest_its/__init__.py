"""forest_its: inference-only port of SCATR-ITS (Ruoppa et al. 2026) for individual
tree segmentation, with no MinkowskiEngine / mmcv / mmdet3d / torch_scatter /
torch_cluster dependency. Requires torch, spconv 2.x, numpy, scipy (+ laspy/lazrs for
files). Weights: tensor-only files converted once from the original upstream
checkpoints (bit-identical tensors), SHA-256 pinned; see checkpoint.py.

    from forest_its import segment
    tree_id, score = segment(xyz, weights="dense", device="cuda")

Licences: see forest_its/licenses (code derived from ForestFormer3D is CC BY-NC 4.0,
the rest MIT).
"""
from .common import Cancelled
from .pipeline import segment, segment_full, default_weights_dir

__version__ = "0.2.0"  # 1.5: tensor-only weights, kNN tie fix, RNG / empty-input fixes
__all__ = ["segment", "segment_full", "Cancelled", "default_weights_dir", "__version__"]
