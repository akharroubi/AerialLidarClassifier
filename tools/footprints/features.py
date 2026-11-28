"""Local geometric features: normals, slope, planarity, spacing (Stage 1)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def pca_features(xyz: np.ndarray, k: int = 12, tree: cKDTree | None = None,
                 chunk: int = 200_000) -> dict[str, np.ndarray]:
    """Per-point PCA on k nearest neighbours (3D).

    Returns normal (n,3, upward oriented), slope_deg, planarity, linearity,
    curvature (l3 / sum)."""
    n = len(xyz)
    out = {
        "normal": np.zeros((n, 3)),
        "slope_deg": np.zeros(n),
        "planarity": np.zeros(n),
        "linearity": np.zeros(n),
        "curvature": np.zeros(n),
    }
    if n == 0:
        return out
    k = int(min(k, n))
    if k < 3:
        out["normal"][:, 2] = 1
        return out
    tree = tree or cKDTree(xyz)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        _, idx = tree.query(xyz[a:b], k=k, workers=-1)
        nb = xyz[idx]                                   # (m,k,3)
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", nb, nb) / k
        w, v = np.linalg.eigh(cov)                      # ascending
        w = np.clip(w, 0, None)
        l1, l2, l3 = w[:, 2], w[:, 1], w[:, 0]
        nrm = v[:, :, 0]
        nrm = nrm * np.where(nrm[:, 2:3] < 0, -1.0, 1.0)
        s = l1 + l2 + l3 + 1e-12
        out["normal"][a:b] = nrm
        out["slope_deg"][a:b] = np.degrees(np.arccos(np.clip(np.abs(nrm[:, 2]), 0, 1)))
        out["planarity"][a:b] = (l2 - l3) / (l1 + 1e-12)
        out["linearity"][a:b] = (l1 - l2) / (l1 + 1e-12)
        out["curvature"][a:b] = l3 / s
    return out


def spacing_stats(xy: np.ndarray, sample: int = 200_000, seed: int = 0) -> tuple[float, float]:
    """Return (median, P95) of 2D nearest-neighbour distances (duplicates ignored)."""
    if len(xy) < 3:
        return 1.0, 1.0
    tree = cKDTree(xy)
    rng = np.random.default_rng(seed)
    q = xy if len(xy) <= sample else xy[rng.choice(len(xy), sample, replace=False)]
    d, _ = tree.query(q, k=3, workers=-1)
    d = np.where(d[:, 1] > 1e-6, d[:, 1], d[:, 2])
    d = d[d > 1e-6]
    if len(d) == 0:
        return 1.0, 1.0
    return float(np.median(d)), float(np.percentile(d, 95))


def statistical_outliers(xyz: np.ndarray, k: int = 8, nsigma: float = 2.5, ratio: float = 3.0) -> np.ndarray:
    """Boolean mask of outliers, judged against each point's own neighbourhood.

    A point is an outlier when its mean kNN distance exceeds `ratio` times the median of its
    neighbours' mean kNN distances (a local, density-relative test). A global mean + nsigma*std
    test deletes whole sparse buildings when the tile also holds dense ones (review C01), so the
    global term only applies to points that are also locally abnormal."""
    n = len(xyz)
    if n <= k + 1:
        return np.zeros(n, bool)
    d, idx = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    md = d[:, 1:].mean(axis=1)
    local = np.median(md[idx[:, 1:]], axis=1)
    return (md > ratio * np.maximum(local, 1e-6)) & (md > md.mean() + nsigma * md.std())
