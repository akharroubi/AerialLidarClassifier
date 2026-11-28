"""Digital terrain model and height above ground (Stage 1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class DTM:
    x0: float
    y0: float
    cell: float
    z: np.ndarray            # (rows, cols), row 0 = y0
    support: np.ndarray      # bool, cell had ground points

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear interpolation at cell centres."""
        c = (np.asarray(x) - self.x0) / self.cell - 0.5
        r = (np.asarray(y) - self.y0) / self.cell - 0.5
        return ndimage.map_coordinates(self.z, [r, c], order=1, mode="nearest")

    def has_support(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c = np.clip(((x - self.x0) / self.cell).astype(int), 0, self.z.shape[1] - 1)
        r = np.clip(((y - self.y0) / self.cell).astype(int), 0, self.z.shape[0] - 1)
        return self.support[r, c]


def build_dtm(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray,
              bounds: tuple[float, float, float, float], cell: float = 1.0,
              fallback_z: float | None = None) -> DTM:
    """Grid ground points (cell median), fill gaps by nearest valid cell and
    smooth filled areas lightly. Gaps under buildings get the surrounding
    ground level, which is what HAG needs."""
    xmin, ymin, xmax, ymax = bounds
    ncol = max(1, int(np.ceil((xmax - xmin) / cell)) + 1)
    nrow = max(1, int(np.ceil((ymax - ymin) / cell)) + 1)
    z = np.full((nrow, ncol), np.nan)
    if len(gz) == 0:
        z[:] = fallback_z if fallback_z is not None else 0.0
        return DTM(xmin, ymin, cell, z, np.zeros_like(z, bool))
    c = np.clip(((gx - xmin) / cell).astype(np.int64), 0, ncol - 1)
    r = np.clip(((gy - ymin) / cell).astype(np.int64), 0, nrow - 1)
    key = r * ncol + c
    # median per cell (more robust to low noise than the mean). The points are sorted by cell
    # and, within a cell, by height: the median of a cell is then the mean of its two middle
    # values (the same value twice when their number is odd), for every cell at once. This is
    # what numpy.median returns for each cell; with one or two points it is their mean.
    by_height = np.argsort(gz)
    order = by_height[np.argsort(key[by_height], kind="stable")]
    ks, zs = key[order], gz[order]
    uniq, start = np.unique(ks, return_index=True)
    count = np.diff(np.append(start, len(ks)))
    med = (zs[start + (count - 1) // 2] + zs[start + count // 2]) / 2
    z.flat[uniq] = med
    support = ~np.isnan(z)
    if (~support).any():
        idx = ndimage.distance_transform_edt(~support, return_distances=False, return_indices=True)
        filled = z[tuple(idx)]
        sm = ndimage.uniform_filter(filled, size=3)
        z = np.where(support, z, sm)
    return DTM(xmin, ymin, cell, z, support)
