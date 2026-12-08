"""Ground model of the forest inventory: TIN of the ground points, rasterised for fast bilinear reads.

The point cloud is never modified: height above ground is computed on the fly as ``z - ground(x, y)``.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree

MAX_NODES = 5_000_000      # ground nodes kept for the triangulation
MAX_CELLS = 25_000_000     # raster cells (about 200 MB of float64)


class GroundModel:
    """Elevation of the ground at any (x, y).

    Built from the ground points: lowest point per ``thin`` cell, Delaunay triangulation, linear
    interpolation evaluated on a ``raster`` grid of nodes (nearest node outside the hull), bilinear reads.
    ``GroundModel.flat()`` is the model of an already height-normalised cloud (ground at z = 0).
    """

    def __init__(self, x0: float, y0: float, raster: float, grid: np.ndarray, nodes: int = 0):
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.raster = float(raster)
        self.grid = grid            # shape (nx, ny): value at (x0 + i * raster, y0 + j * raster)
        self.nodes = int(nodes)

    @classmethod
    def flat(cls) -> "GroundModel":
        return cls(0.0, 0.0, 1.0, np.zeros((2, 2)), 0)

    @property
    def is_flat(self) -> bool:
        return self.grid.shape == (2, 2) and not self.grid.any() and self.nodes == 0

    @classmethod
    def from_points(cls, ground_xyz: np.ndarray, bounds: Tuple[float, float, float, float],
                    thin: float = 0.5, raster: float = 0.25) -> "GroundModel":
        """``ground_xyz``: (n, 3) ground points in metres; ``bounds``: (xmin, ymin, xmax, ymax) of every point
        the model will be asked about."""
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import Delaunay
        from scipy.spatial import QhullError

        if len(ground_xyz) == 0:
            raise ValueError("No ground points: the ground model needs the ground class")
        xmin, ymin, xmax, ymax = (float(v) for v in bounds)
        # grids anchored on whole metres: a tile and the whole file thin the ground into the same cells and
        # sample the same raster nodes, so their heights above ground agree
        xmin = math.floor(min(xmin, float(ground_xyz[:, 0].min())))
        ymin = math.floor(min(ymin, float(ground_xyz[:, 1].min())))
        xmax = max(xmax, float(ground_xyz[:, 0].max()))
        ymax = max(ymax, float(ground_xyz[:, 1].max()))
        area = max((xmax - xmin) * (ymax - ymin), 1.0)
        thin = max(thin, math.sqrt(area / MAX_NODES))
        raster = max(raster, math.sqrt(area / MAX_CELLS))

        # lowest ground point per thin cell
        gx, gy, gz = ground_xyz[:, 0], ground_xyz[:, 1], ground_xyz[:, 2]
        ix = np.floor((gx - xmin) / thin).astype(np.int64)
        iy = np.floor((gy - ymin) / thin).astype(np.int64)
        key = ix * (int((ymax - ymin) / thin) + 2) + iy
        order = np.lexsort((gz, key))
        key_s = key[order]
        first = np.r_[True, key_s[1:] != key_s[:-1]]
        nodes = order[first]
        nx_, ny_, nz_ = gx[nodes], gy[nodes], gz[nodes]

        nx = int((xmax - xmin) / raster) + 2
        ny = int((ymax - ymin) / raster) + 2
        grid = np.empty((nx, ny), dtype=np.float64)
        rx = xmin + np.arange(nx) * raster
        ry = ymin + np.arange(ny) * raster
        interp = None
        if len(nodes) >= 3:
            try:
                interp = LinearNDInterpolator(Delaunay(np.c_[nx_, ny_]), nz_)
            except (QhullError, ValueError):
                interp = None     # collinear or degenerate ground: nearest node only
        tree = cKDTree(np.c_[nx_, ny_])
        rows = max(1, 2_000_000 // ny)
        for i0 in range(0, nx, rows):
            i1 = min(nx, i0 + rows)
            gxx, gyy = np.meshgrid(rx[i0:i1], ry, indexing="ij")
            pts = np.c_[gxx.ravel(), gyy.ravel()]
            if interp is not None:
                vals = interp(pts)
                miss = np.isnan(vals)
                if miss.any():
                    _, nn = tree.query(pts[miss], workers=-1)
                    vals[miss] = nz_[nn]
            else:
                _, nn = tree.query(pts, workers=-1)
                vals = nz_[nn]
            grid[i0:i1] = vals.reshape(i1 - i0, ny)
        return cls(xmin, ymin, raster, grid, len(nodes))

    def z_at(self, x, y) -> np.ndarray:
        """Bilinear ground elevation at the given coordinates (arrays or scalars)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if self.is_flat:
            return np.zeros(np.broadcast(x, y).shape)
        nx, ny = self.grid.shape
        fx = (x - self.x0) / self.raster
        fy = (y - self.y0) / self.raster
        ix = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
        iy = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
        tx = np.clip(fx - ix, 0.0, 1.0)
        ty = np.clip(fy - iy, 0.0, 1.0)
        g = self.grid
        return (g[ix, iy] * (1 - tx) * (1 - ty) + g[ix + 1, iy] * tx * (1 - ty)
                + g[ix, iy + 1] * (1 - tx) * ty + g[ix + 1, iy + 1] * tx * ty)

    def hag(self, xyz: np.ndarray, chunk: int = 5_000_000) -> np.ndarray:
        """Height above ground of every point (float32), computed in chunks."""
        out = np.empty(len(xyz), dtype=np.float32)
        for i in range(0, len(xyz), chunk):
            p = xyz[i:i + chunk]
            out[i:i + chunk] = p[:, 2] - self.z_at(p[:, 0], p[:, 1])
        return out
