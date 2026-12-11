"""Wood and leaf separation: voxels, tiles, network, labels.

The computing part of the Wood and leaf separation tool, run by
tools/woodleaf_worker.py in the Python environment of the classifiers
(numpy, torch, spconv). Every step reproduces the reference pipeline of the
model (core/woodleaf_config.py says what it is), so that the labels are
those of the reference:

1. ``voxelize``: one representative per 5 cm voxel, the first point of the
   voxel in file order, on a grid anchored at the minimum of the cloud, and
   for every point the index of its voxel;
2. ``TilePlan``: square core tiles of 20 m from the minimum of the cloud,
   each run with a 5 m buffer around it; a voxel belongs to the core of
   exactly one tile;
3. ``tile_input``: the tile centred in plan on its bounding box and floored
   at its lowest point, XYZ as the only feature;
4. ``Predictor`` and ``run_tiles``: the network on each tile; the core
   voxels keep their class, the buffer's are discarded;
5. every point takes the class of its voxel.

No QGIS imports. Loaded by file in the worker, as a module of the package
in the tests and in QGIS.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Optional

import numpy as np

try:
    from . import woodleaf_config as config
except ImportError:          # loaded by file, outside the plugin's package
    import importlib.util as _util
    import sys as _sys
    from pathlib import Path as _Path

    _name = "alc_woodleaf_config"
    if _name in _sys.modules:
        config = _sys.modules[_name]
    else:
        _spec = _util.spec_from_file_location(
            _name, str(_Path(__file__).resolve().parent / "woodleaf_config.py"))
        config = _util.module_from_spec(_spec)
        _sys.modules[_name] = config
        _spec.loader.exec_module(config)


class Voxels(NamedTuple):
    first: np.ndarray       # (V,) index of the representative point of each voxel
    inverse: np.ndarray     # (N,) voxel of each point
    grid: np.ndarray        # (V, 3) int64 grid cell of each voxel, from the minimum
    origin: np.ndarray      # (3,) minimum of the cloud (metres)


def voxelize(xyz: np.ndarray, grid_m: float = config.GRID_M) -> Voxels:
    """One representative per occupied ``grid_m`` voxel: the first point of
    the voxel in file order. The voxels are in the lexicographic order of
    their cell (x, then y, then z), as in the reference."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("voxelize needs a non-empty (N, 3) array")
    origin = xyz.min(0)
    cells = np.floor((xyz - origin) / grid_m).astype(np.int64)
    size = cells.max(0) + 1
    if float(size[0]) * float(size[1]) * float(size[2]) >= 2.0 ** 62:
        raise ValueError(
            "The point cloud is too large for one voxel grid "
            f"({size[0]} x {size[1]} x {size[2]} cells): split it into smaller files.")
    key = (cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2]
    _keys, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    del key, _keys
    inverse = np.asarray(inverse).ravel()
    return Voxels(first, inverse, cells[first], origin)


class Tile(NamedTuple):
    x: float                # corner of the core (metres from the minimum of the cloud)
    y: float
    size: float             # side of the core
    index: np.ndarray       # voxels of the core and its buffer, ascending
    core: np.ndarray        # bool per entry of ``index``: in the core


class TilePlan:
    """The core tiles of a cloud and the voxels each one runs on.

    ``rel`` is the plan position of each voxel from the minimum of the
    cloud. Tile (i, j) has its core at [i*core, (i+1)*core) x [j*core,
    (j+1)*core), the last row and column also holding the voxels at the far
    edge, and runs on the voxels within ``buffer`` of its core, with the
    reference's comparisons. The voxels are bucketed in cells of
    ``buffer`` so that a tile only looks at the voxels near it."""

    def __init__(self, rel: np.ndarray, extent: float, core: float = config.TILE_CORE_M,
                 buffer: float = config.TILE_BUFFER_M):
        self.rel = np.asarray(rel, dtype=np.float64)
        self.core_size = float(core)
        self.buffer = float(buffer)
        self.count = max(1, int(math.ceil(float(extent) / self.core_size)))
        n = self.count
        self.core_ix = np.minimum((self.rel[:, 0] // self.core_size).astype(np.int64), n - 1)
        self.core_iy = np.minimum((self.rel[:, 1] // self.core_size).astype(np.int64), n - 1)
        self._cell = max(self.buffer, 1.0)
        cx = np.floor(self.rel[:, 0] / self._cell).astype(np.int64)
        cy = np.floor(self.rel[:, 1] / self._cell).astype(np.int64)
        self._cx_max = int(cx.max()) if len(cx) else 0
        self._cy_max = int(cy.max()) if len(cy) else 0
        self._rows = self._cy_max + 3
        bucket = (cx + 1) * self._rows + (cy + 1)
        self._order = np.argsort(bucket, kind="stable")
        self._sorted = bucket[self._order]

    def keys(self) -> list:
        """(i, j) of the tiles whose core holds voxels, i then j."""
        pairs = np.unique(self.core_ix * self.count + self.core_iy)
        return [(int(p // self.count), int(p % self.count)) for p in pairs]

    def tile(self, i: int, j: int) -> Tile:
        x, y = i * self.core_size, j * self.core_size
        # The reference's x0 = i * core - buffer.
        index = self.window_exact(x - self.buffer, y - self.buffer, self.core_size)
        core = (self.core_ix[index] == i) & (self.core_iy[index] == j)
        return Tile(x, y, self.core_size, index, core)

    def window_exact(self, low_x: float, low_y: float, size: float) -> np.ndarray:
        """``window`` with the reference's upper bound, ``low + size + 2 *
        buffer`` computed as it does."""
        cell = self._cell
        high_x = low_x + size + 2 * self.buffer
        high_y = low_y + size + 2 * self.buffer
        x_low = max(-1, int(math.floor(low_x / cell)) - 1)
        x_high = min(self._cx_max, int(math.floor(high_x / cell)) + 1)
        y_low = max(-1, int(math.floor(low_y / cell)) - 1)
        y_high = min(self._cy_max, int(math.floor(high_y / cell)) + 1)
        parts = []
        for cx in range(x_low, x_high + 1):
            a = np.searchsorted(self._sorted, (cx + 1) * self._rows + (y_low + 1), side="left")
            b = np.searchsorted(self._sorted, (cx + 1) * self._rows + (y_high + 1), side="right")
            if b > a:
                parts.append(self._order[a:b])
        if not parts:
            return np.zeros(0, dtype=np.int64)
        candidates = np.sort(np.concatenate(parts))
        x = self.rel[candidates, 0]
        y = self.rel[candidates, 1]
        return candidates[(x >= low_x) & (x < high_x) & (y >= low_y) & (y < high_y)]

    def split(self, tile: Tile, parts: int = 2) -> list:
        """The core of ``tile`` cut into ``parts`` x ``parts`` cores, each run
        with the same buffer (for a tile that does not fit in memory). Every
        core voxel of ``tile`` is in the core of exactly one of them."""
        own = tile.index[tile.core]
        size = tile.size / parts
        rel = self.rel[own]
        a = np.clip(np.floor((rel[:, 0] - tile.x) / size).astype(np.int64), 0, parts - 1)
        b = np.clip(np.floor((rel[:, 1] - tile.y) / size).astype(np.int64), 0, parts - 1)
        result = []
        for ia in range(parts):
            for ib in range(parts):
                members = own[(a == ia) & (b == ib)]
                if not len(members):
                    continue
                x, y = tile.x + ia * size, tile.y + ib * size
                index = self.window_exact(x - self.buffer, y - self.buffer, size)
                # Members of the core reach the far edge of the parent tile.
                index = np.union1d(index, members)
                core = np.isin(index, members, assume_unique=True)
                result.append(Tile(x, y, size, index, core))
        return result


def tile_input(points: np.ndarray, grid: np.ndarray, index: np.ndarray):
    """(coord float32 (n, 3), grid_coord int32 (n, 3)) of the voxels
    ``index`` of a tile: centred in plan on the bounding box of the tile's
    voxels, floored at the lowest of them; grid cells from the tile's
    lowest cell."""
    c = points[index].copy()
    c[:, :2] -= (c[:, :2].min(0) + c[:, :2].max(0)) / 2
    c[:, 2] -= c[:, 2].min()
    cells = grid[index]
    return c.astype(np.float32), (cells - cells.min(0)).astype(np.int32)


def typical_spacing(voxels: Voxels, counts: Optional[np.ndarray] = None,
                    cell_m: float = 0.5, grid_m: float = config.GRID_M) -> float:
    """Typical distance between neighbouring points on the scanned surfaces,
    in metres. The points of each occupied ``cell_m`` cube are taken as a
    surface across the cube, so that ``n`` points there are about
    ``cell_m / sqrt(n)`` apart; the result is the median over the points of
    the cloud. Dense terrestrial or mobile scans give millimetres to a few
    centimetres, national airborne surveys several decimetres."""
    if counts is None:
        counts = np.bincount(voxels.inverse, minlength=len(voxels.first))
    ratio = max(1, int(round(cell_m / grid_m)))
    coarse = voxels.grid // ratio
    size = coarse.max(0) + 1
    key = (coarse[:, 0] * size[1] + coarse[:, 1]) * size[2] + coarse[:, 2]
    _cells, back = np.unique(key, return_inverse=True)
    per_cell = np.bincount(np.asarray(back).ravel(), weights=np.asarray(counts, np.float64))
    order = np.argsort(per_cell, kind="stable")
    cumulative = np.cumsum(per_cell[order])
    middle = order[min(len(order) - 1,
                       int(np.searchsorted(cumulative, cumulative[-1] / 2.0)))]
    return float(cell_m / math.sqrt(max(1.0, float(per_cell[middle]))))


def codes_of(labels: np.ndarray) -> np.ndarray:
    """LAS classification codes of network labels 0, 1, 2."""
    return np.asarray(config.CODES, dtype=np.uint8)[np.asarray(labels, dtype=np.int64)]


def out_of_memory(error) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return "out of memory" in text or "outofmemory" in text


def _add_cpu_bias(module, _inputs, output):
    return output.replace_feature(output.features + module.cpu_bias)


class Predictor:
    """The network, loaded once, run tile by tile."""

    def __init__(self, weights_path, device: str = "cuda"):
        import torch

        try:
            from .litept.model_v1m2 import LitePTV1M2
        except ImportError:      # loaded by file: the worker registers the package
            from alc_backbone.model_v1m2 import LitePTV1M2

        self.torch = torch
        self.device = torch.device(device)
        backbone = LitePTV1M2(**dict(config.ARCHITECTURE))
        head = torch.nn.Linear(config.HEAD_CHANNELS, config.NUM_CLASSES)
        with open(weights_path, "rb") as stream:
            state = torch.load(stream, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise RuntimeError("The weights file of the wood and leaf model holds no tensors.")
        backbone_state = {k[len("backbone."):]: v for k, v in state.items()
                          if k.startswith("backbone.")}
        head_state = {k[len("seg_head."):]: v for k, v in state.items()
                      if k.startswith("seg_head.")}
        if not backbone_state or not head_state:
            raise RuntimeError("The weights file is not the one of the wood and leaf model.")
        # Stored in float16, run in float32 (the attention casts to half itself).
        backbone.load_state_dict({k: v.float() if v.is_floating_point() else v
                                  for k, v in backbone_state.items()}, strict=True)
        head.load_state_dict({k: v.float() for k, v in head_state.items()}, strict=True)
        backbone.eval()
        head.eval()
        for module in backbone.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
        if self.device.type != "cuda":
            # spconv's default convolutions (implicit GEMM) are CUDA only; its
            # native ones run on the processor, with the same weights, but
            # without a bias: the bias is added after the convolution.
            from spconv.pytorch import ConvAlgo
            from spconv.pytorch.conv import SparseConvolution
            for module in backbone.modules():
                if isinstance(module, SparseConvolution):
                    module.algo = ConvAlgo.Native
                    if module.bias is not None:
                        bias = module.bias.detach().clone()
                        module.bias = None
                        module.register_buffer("cpu_bias", bias)
                        module.register_forward_hook(_add_cpu_bias)
        self.backbone = backbone.to(self.device)
        self.head = head.to(self.device)

    def labels(self, coord: np.ndarray, grid_coord: np.ndarray) -> np.ndarray:
        """Class 0, 1 or 2 of every voxel of one tile."""
        torch = self.torch
        coord_t = torch.from_numpy(coord).to(self.device)
        batch = dict(coord=coord_t, feat=coord_t,
                     grid_coord=torch.from_numpy(grid_coord).to(self.device),
                     offset=torch.tensor([len(coord)], dtype=torch.long, device=self.device))
        with torch.inference_mode():
            point = self.backbone(batch)
            labels = self.head(point.feat.float()).argmax(1).to(torch.int8).cpu().numpy()
        return labels

    def release(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()


def run_tiles(predictor, points: np.ndarray, voxels: Voxels,
              progress: Callable[[float], None] = lambda _f: None,
              cancelled: Callable[[], bool] = lambda: False,
              say: Callable[[str], None] = print) -> tuple:
    """(class 0, 1 or 2 of every voxel (int8), record) for the voxel
    representatives ``points`` (metres). ``record``: tiles run, tiles cut
    for lack of GPU memory and the smallest tile core used."""
    origin = voxels.origin
    rel = points[:, :2] - origin[:2]
    extent = float(rel.max()) if len(rel) else 0.0
    plan = TilePlan(rel, extent)
    keys = plan.keys()
    labels = np.full(len(points), -1, dtype=np.int8)
    record = {"tiles": len(keys), "split_tiles": 0, "smallest_core_m": plan.core_size}
    done = 0
    for i, j in keys:
        queue = [plan.tile(i, j)]
        while queue:
            if cancelled():
                raise InterruptedError()
            tile = queue.pop(0)
            try:
                coord, cells = tile_input(points, voxels.grid, tile.index)
                result = predictor.labels(coord, cells)
            except Exception as exc:  # noqa: BLE001 - only a lack of GPU memory is handled
                if not out_of_memory(exc) or tile.size / 2 < config.MIN_TILE_CORE_M:
                    raise
                del exc
                predictor.release()
                smaller = plan.split(tile, 2)
                record["split_tiles"] += 1
                record["smallest_core_m"] = min(record["smallest_core_m"], tile.size / 2)
                say(f"A tile of {tile.size:g} m did not fit in the GPU memory: it is run as "
                    f"{len(smaller)} tiles of {tile.size / 2:g} m.")
                queue = smaller + queue
                continue
            labels[tile.index[tile.core]] = result[tile.core]
            done += int(tile.core.sum())
            progress(min(1.0, done / max(1, len(points))))
        predictor.release()
    if (labels < 0).any():
        raise RuntimeError("Some voxels received no class; nothing is written.")
    return labels, record
