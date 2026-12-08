"""Shared inference helpers: cylinder layout, progress / cancel plumbing."""
from __future__ import annotations

import hashlib
import os
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

# Debug trace of the seeded CPU stream at every cylinder-layout call
# (enabled with FOREST_ITS_TRACE=1; compared with upstream in Stage A).
RNG_TRACE: List[dict] = []


class Cancelled(RuntimeError):
    """Raised when the cancel hook returns True."""


class Reporter:
    """progress(stage: str, fraction: float, message: str) and cancel() -> bool."""

    def __init__(self, progress: Optional[Callable] = None, cancel: Optional[Callable] = None,
                 weights: Tuple[Tuple[str, float, float], ...] = ()):
        self.progress = progress
        self.cancel = cancel
        self.spans = {name: (a, b) for name, a, b in weights}

    def check(self):
        if self.cancel is not None and self.cancel():
            raise Cancelled("segmentation cancelled")

    def __call__(self, stage: str, frac: float, msg: str = ""):
        self.check()
        if self.progress is not None:
            a, b = self.spans.get(stage, (0.0, 1.0))
            self.progress(stage, a + (b - a) * float(frac), msg)


def cylinder_regions_max_stride(points: torch.Tensor, radius: float, voxel_size: float,
                                max_object_size: float, generator: Optional[torch.Generator],
                                stride_alpha: float = 0.9,
                                downsample_n_points: int = 500_000) -> List[Tuple[float, float]]:
    """Upstream ``generate_cylindrical_regions_max_stride`` (scatr_its/tools.py), unchanged.

    The 'does the plot fit one centred cylinder' test uses 500 000 random points
    drawn with ``torch.randint`` from upstream's seeded CPU generator; ``generator``
    reproduces that stream (see pipeline._cpu_generator).
    """
    border_th = 2 * voxel_size
    usable_radius = radius - border_th - max_object_size
    if usable_radius <= 0:
        raise ValueError("Usable radius <= 0")
    step_size = stride_alpha * np.sqrt(2) * usable_radius
    x_coords = points[:, 0].cpu()
    y_coords = points[:, 1].cpu()
    x_min, x_max = x_coords.min().item(), x_coords.max().item()
    y_min, y_max = y_coords.min().item(), y_coords.max().item()
    x_center = x_min + 0.5 * (x_max - x_min)
    y_center = y_min + 0.5 * (y_max - y_min)
    bb_fits_cylinder = True
    for x in [x_min, x_max]:
        for y in [y_min, y_max]:
            if np.sqrt((x_center - x) ** 2 + (y_center - y) ** 2) >= radius:
                bb_fits_cylinder = False
    n_points = len(x_coords)
    if os.environ.get("FOREST_ITS_TRACE") == "1" and generator is not None:
        RNG_TRACE.append({"cpu_rng_state_sha1": hashlib.sha1(
            generator.get_state().numpy().tobytes()).hexdigest()[:16]})
    k = min(downsample_n_points, n_points)
    ind = torch.randint(0, n_points, (k,), device=x_coords.device, generator=generator)
    max_dist_center = torch.sqrt((x_coords[ind] - x_center) ** 2 + (y_coords[ind] - y_center) ** 2).max().item()
    plot_fits_centered_cylinder = max_dist_center <= radius
    centers = []
    if bb_fits_cylinder or plot_fits_centered_cylinder:
        centers.append((x_center, y_center))
        return centers
    cx = x_min
    while cx <= x_max:
        cy = y_min
        while cy <= y_max:
            centers.append((cx, cy))
            cy += step_size
        if cy - step_size < y_max:
            extreme_point_x = cx + 0.5 * step_size
            d = np.sqrt((extreme_point_x - cx) ** 2 + (y_max - (cy - step_size)) ** 2)
            if d >= usable_radius:
                centers.append((cx, cy))
        cx += step_size
    if cx - step_size < x_max:
        cy = y_min
        extreme_point_y = cy + 0.5 * step_size
        d = np.sqrt((x_max - (cx - step_size)) ** 2 + (extreme_point_y - cy) ** 2)
        if d >= usable_radius:
            while cy <= y_max:
                centers.append((cx, cy))
                cy += step_size
            if cy - step_size < y_max:
                extreme_point_x = cx + 0.5 * step_size
                d = np.sqrt((extreme_point_x - cx) ** 2 + (y_max - (cy - step_size)) ** 2)
                if d >= usable_radius:
                    centers.append((cx, cy))
    return centers


def region_mask(points: torch.Tensor, region, radius: float) -> torch.Tensor:
    """Same float32 expression as upstream."""
    return ((points[:, 0] - region[0]) ** 2 + (points[:, 1] - region[1]) ** 2) <= radius ** 2


def empty_cache(device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
