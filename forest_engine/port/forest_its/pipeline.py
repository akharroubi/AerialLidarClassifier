"""Python API: ``segment(xyz, weights='dense', device=None, ...) -> (tree_id, score)``.

Two stages, as the upstream ``preprocess.run -sp`` and ``test.py`` runs:
  1. superpoint generator  (spgen.py)
  2. SCATR-ITS             (scatr.py)
Every input point receives a label (no point is dropped). With ``work_grid`` the
networks see one point (the cell mean) per occupied cell and every input point
takes the labels of its cell.
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch

from .checkpoint import load_into
from .common import Cancelled, Reporter
from .config import VARIANTS, Variant
from .models import ScatrNet, SuperpointGeneratorNet
from .scatr import ScatrPredictor
from .spgen import generate_superpoints

__all__ = ["segment", "segment_full", "Cancelled", "default_weights_dir", "auto_work_grid",
           "AUTO_GRID_POINTS", "AUTO_GRID_SIZE"]

# Large-cloud default (see PORT_NOTES.md, "Large clouds"): above this many points the
# CLI / API use a working grid of AUTO_GRID_SIZE metres when work_grid='auto'.
AUTO_GRID_POINTS = 60_000_000
AUTO_GRID_SIZE = 0.02


def default_weights_dir() -> str:
    env = os.environ.get("FOREST_ITS_WEIGHTS")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "weights"), os.path.join(os.path.dirname(here), "weights")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "weights")


def auto_work_grid(n_points: int) -> Optional[float]:
    return AUTO_GRID_SIZE if n_points > AUTO_GRID_POINTS else None


# ------------------------------------------------------------------------ model cache
@dataclass
class _Loaded:
    net: torch.nn.Module
    rng_after_init: torch.Tensor  # CPU generator state right after module construction


_CACHE: Dict[Tuple[str, str, str, str], _Loaded] = {}
_LOCK = threading.Lock()


@contextlib.contextmanager
def _preserve_rng_states():
    """Save / restore the CPU RNG state and the RNG state of every CUDA device that is
    already initialised (CUDA is not initialised here just to save a state)."""
    cpu = torch.get_rng_state()
    cuda = {}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for i in range(torch.cuda.device_count()):
            cuda[i] = torch.cuda.get_rng_state(i)
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        for i, s in cuda.items():
            torch.cuda.set_rng_state(s, i)


def _build(kind: str, variant: Variant, path: str, device: torch.device) -> _Loaded:
    """Construct the modules exactly like upstream (after torch.manual_seed(seed)) so the
    CPU random stream is in the same state as in upstream's process when the first
    seeded call happens; the global RNG of the caller is left untouched.

    Only the CPU generator is seeded (modules are built on the CPU).
    ``torch.manual_seed`` would also seed every CUDA device — or, before CUDA is
    initialised, queue that seed for the first CUDA initialisation — so it is not
    used. The CPU state and the state of every already initialised CUDA device are
    saved and restored around construction and seeding regardless."""
    with _preserve_rng_states():
        torch.default_generator.manual_seed(variant.seed)
        if kind == "spgen":
            net = SuperpointGeneratorNet()
        else:
            net = ScatrNet(bins=variant.scatr.bins)
        state = torch.get_rng_state()
    load_into(net, path)
    if device.type == "cpu":
        # spconv's default implicit-GEMM kernels are CUDA-only; the native gather/scatter
        # algorithm also runs on CPU (same weights, same maths)
        from spconv.core import ConvAlgo
        from spconv.pytorch.conv import SparseConvolution
        for m in net.modules():
            if isinstance(m, SparseConvolution):
                m.algo = ConvAlgo.Native
    net.eval().to(device)
    return _Loaded(net, state)


def _get(kind: str, variant: Variant, weights_dir: str, device: torch.device) -> _Loaded:
    fname = variant.spgen_ckpt if kind == "spgen" else variant.model_ckpt
    path = os.path.join(weights_dir, fname)
    key = (kind, variant.name, os.path.abspath(path), str(device))
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = _build(kind, variant, path, device)
        return _CACHE[key]


def _cpu_generator(loaded: _Loaded) -> torch.Generator:
    """Generator positioned where upstream's global CPU generator is when the cylinder
    layout calls torch.randint: seed 33, module construction, then one int64 draw by
    the DataLoader iterator (torch.utils.data base_seed)."""
    g = torch.Generator()
    g.set_state(loaded.rng_after_init.clone())
    torch.empty((), dtype=torch.int64).random_(generator=g)
    return g


def _device_generator(device: torch.device, seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


# ------------------------------------------------------------------------ helpers
def _grid_reduce(xyz: np.ndarray, cell: float):
    """One point per occupied cell (the cell mean, float64) + inverse map."""
    mins = xyz.min(0)
    ijk = np.floor((xyz - mins) / cell).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")          # keep file order of first points
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    inv = rank[inv.ravel()]
    cnt = np.bincount(inv, minlength=len(order)).astype(np.float64)
    rep = np.empty((len(order), 3), np.float64)
    for d in range(3):
        rep[:, d] = np.bincount(inv, weights=xyz[:, d], minlength=len(order)) / cnt
    return rep, inv


def _resolve_device(device) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ------------------------------------------------------------------------ API
def segment_full(xyz: np.ndarray, weights: str = "dense", device: Union[str, torch.device, None] = None,
                 progress: Optional[Callable[[str, float, str], None]] = None,
                 cancel: Optional[Callable[[], bool]] = None,
                 work_grid: Union[float, str, None] = "auto", weights_dir: Optional[str] = None,
                 upstream_xyz_quirk: bool = True) -> Dict[str, np.ndarray]:
    """Full result: dict(tree_id uint32 (0 = not a tree), tree_score float32,
    semantic_pred int16 (0 other, 1 tree, -1 no vote), superpoint int64, info dict)."""
    if weights not in VARIANTS:
        raise ValueError(f"weights must be one of {list(VARIANTS)}")
    variant = VARIANTS[weights]
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError("xyz must be (N, 3)")
    xyz = xyz[:, :3]
    n_in = xyz.shape[0]
    dev = _resolve_device(device)
    wdir = weights_dir or default_weights_dir()
    rep = Reporter(progress, cancel, (("load", 0.0, 0.03), ("superpoints", 0.03, 0.45),
                                      ("instances", 0.45, 0.98), ("finish", 0.98, 1.0)))
    t0 = time.time()
    if isinstance(work_grid, str):
        wg = work_grid.strip().lower()
        work_grid = auto_work_grid(n_in) if wg == "auto" else (None if wg in ("none", "off", "0", "") else float(wg))
    if n_in == 0:
        # nothing to segment: empty results, no model load
        rep("finish", 1.0, "done (no points)")
        return {"tree_id": np.zeros(0, np.uint32), "tree_score": np.zeros(0, np.float32),
                "semantic_pred": np.zeros(0, np.int16), "superpoint": np.zeros(0, np.int64),
                "info": {"n_points": 0, "n_model_points": 0, "work_grid": work_grid,
                         "device": str(dev), "weights": weights, "n_superpoints": 0,
                         "seconds_total": time.time() - t0, "n_trees": 0}}
    inv = None
    pts64 = xyz
    if work_grid:
        pts64, inv = _grid_reduce(xyz, float(work_grid))
    # upstream preprocess/load_data.py: centre on mean x, mean y, min z; float32
    offsets = np.array([np.mean(pts64[:, 0]), np.mean(pts64[:, 1]), np.min(pts64[:, 2])])
    pts = (pts64 - offsets).astype(np.float32)
    rep("load", 0.0, "loading models")
    spg = _get("spgen", variant, wdir, dev)
    sct = _get("scatr", variant, wdir, dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    info = {"n_points": n_in, "n_model_points": int(pts.shape[0]), "work_grid": work_grid,
            "device": str(dev), "weights": weights}
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=False), warnings.catch_warnings():
        # upstream util.set_seed disables cuDNN; silence torch's "is in beta" notices
        warnings.filterwarnings("ignore", message=".*is in beta.*")
        points = torch.from_numpy(pts).to(dev)
        t1 = time.time()
        sp = generate_superpoints(spg.net, points, variant.spgen, _cpu_generator(spg),
                                  _device_generator(dev, variant.seed),
                                  _spgen_np_rng(variant.seed), rep)
        info["seconds_superpoints"] = time.time() - t1
        info["n_superpoints"] = int(sp.max().item()) + 1 if sp.numel() else 0
        t2 = time.time()
        pred = ScatrPredictor(sct.net, variant.scatr, upstream_xyz_quirk)
        sem, inst, score = pred.predict(points, sp, _cpu_generator(sct),
                                        _device_generator(dev, variant.seed), rep)
        info["seconds_instances"] = time.time() - t2
        sp = sp.cpu().numpy()
    if dev.type == "cuda":
        info["gpu_peak_allocated_mib"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        info["gpu_peak_reserved_mib"] = torch.cuda.max_memory_reserved(dev) / 2 ** 20
    rep("finish", 0.0, "assigning labels")
    if inv is not None:
        sem, inst, score, sp = sem[inv], inst[inv], score[inv], sp[inv]
    info["seconds_total"] = time.time() - t0
    from .common import RNG_TRACE
    if RNG_TRACE:
        info["rng_trace"] = list(RNG_TRACE)
        RNG_TRACE.clear()
    info["n_trees"] = int(len(np.unique(inst[inst > 0])))
    rep("finish", 1.0, "done")
    return {"tree_id": inst.astype(np.uint32), "tree_score": score.astype(np.float32),
            "semantic_pred": sem.astype(np.int16), "superpoint": sp.astype(np.int64), "info": info}


def _spgen_np_rng(seed: int) -> np.random.RandomState:
    """Upstream global numpy RNG at the superpoint stage: np.random.seed(33) (util.set_seed
    and mmengine's set_random_seed); mmengine's DefaultSampler receives seed=33 and does not
    draw. Only used if a cylinder has more voxels than num_points (5 M dense / 10 M ALS),
    a case in which upstream itself runs out of memory (20 000 x num_points cdist)."""
    return np.random.RandomState(seed)


def segment(xyz: np.ndarray, weights: str = "dense", device=None, progress=None, cancel=None,
            work_grid="auto", weights_dir=None) -> Tuple[np.ndarray, np.ndarray]:
    """Segment trees. Returns (tree_id uint32 [N], 0 = not a tree; score float32 [N]).

    progress(stage, fraction 0..1, message) is called during the run; cancel() is
    polled at every cylinder and raises ``forest_its.Cancelled`` when it returns True.
    """
    r = segment_full(xyz, weights, device, progress, cancel, work_grid, weights_dir)
    return r["tree_id"], r["tree_score"]
