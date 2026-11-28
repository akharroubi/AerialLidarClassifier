"""Building instance segmentation and gap bridging (Stage 2).

Clustering is done on an occupancy grid: occupied cells are dilated by
eps/2 and labelled with 8-connectivity, which approximates Euclidean
clustering with distance eps at grid resolution but runs in O(n) on
multi-million point tiles.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _disk(radius_cells: int) -> np.ndarray:
    r = max(0, int(radius_cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r + 1e-9


class Grid:
    def __init__(self, xmin: float, ymin: float, xmax: float, ymax: float, cell: float, pad: int = 2):
        self.cell = cell
        self.x0 = xmin - pad * cell
        self.y0 = ymin - pad * cell
        self.ncol = int(np.ceil((xmax - self.x0) / cell)) + pad + 1
        self.nrow = int(np.ceil((ymax - self.y0) / cell)) + pad + 1

    def rc(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = np.clip(((x - self.x0) / self.cell).astype(np.int64), 0, self.ncol - 1)
        r = np.clip(((y - self.y0) / self.cell).astype(np.int64), 0, self.nrow - 1)
        return r, c

    def mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        m = np.zeros((self.nrow, self.ncol), bool)
        r, c = self.rc(x, y)
        m[r, c] = True
        return m


def grid_cluster(x: np.ndarray, y: np.ndarray, eps: float, grid: Grid) -> np.ndarray:
    """Label points into clusters whose members are within ~eps of each other."""
    occ = grid.mask(x, y)
    rad = int(np.ceil(0.5 * eps / grid.cell))
    dil = ndimage.binary_dilation(occ, structure=_disk(rad)) if rad > 0 else occ
    lab, _ = ndimage.label(dil, structure=np.ones((3, 3), bool))
    r, c = grid.rc(x, y)
    return lab[r, c].astype(np.int64)


def relabel(labels: np.ndarray) -> np.ndarray:
    """Make labels consecutive from 0, keep -1 as noise."""
    out = np.full(len(labels), -1, np.int64)
    ok = labels >= 0
    if ok.any():
        _, inv = np.unique(labels[ok], return_inverse=True)
        out[ok] = inv
    return out


def bridge_gaps(x: np.ndarray, y: np.ndarray, z_hag: np.ndarray, labels: np.ndarray,
                eps: float, bridge: float, dh_max: float, grid: Grid,
                ground_x: np.ndarray, ground_y: np.ndarray,
                ground_min_cells: int = 3) -> tuple[np.ndarray, set[int]]:
    """Merge clusters separated by a no-return gap (glass / dark roofs).

    Clusters within `bridge` of each other are merged when the gap holds fewer than
    `ground_min_cells` occupied ground cells (a real alley gives many; one stray ground
    return must not split a building, review V01) and their 70th-percentile heights
    differ by <= dh_max. The ground count is taken over the whole bridge zone of the component
    (between the clusters and in the thin ring around them): conservative, ground seen right at
    the roofs also keeps them apart.
    Returns new labels and the set of merged label ids (GAP_BRIDGED)."""
    if bridge <= eps or labels.max(initial=-1) < 1:
        return labels, set()
    occ = grid.mask(x, y)
    small = ndimage.binary_dilation(occ, structure=_disk(int(np.ceil(0.5 * eps / grid.cell))))
    big = ndimage.binary_dilation(occ, structure=_disk(int(np.ceil(0.5 * bridge / grid.cell))))
    blab, nb = ndimage.label(big, structure=np.ones((3, 3), bool))
    r, c = grid.rc(x, y)
    pblab = blab[r, c]
    gap = big & ~small
    gocc = np.zeros_like(occ)
    if len(ground_x):
        gr, gc = grid.rc(ground_x, ground_y)
        gocc[gr, gc] = True
    gap_ground = ndimage.sum_labels(gap & gocc, blab, index=np.arange(1, nb + 1))
    new = labels.copy()
    merged: set[int] = set()
    # group small clusters by big component
    order = np.argsort(pblab, kind="stable")
    bl_sorted = pblab[order]
    starts = np.flatnonzero(np.r_[True, bl_sorted[1:] != bl_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        comp = bl_sorted[a]
        if comp <= 0:
            continue
        idx = order[a:b]
        subs = np.unique(labels[idx])
        subs = subs[subs >= 0]
        if len(subs) < 2:
            continue
        if gap_ground[comp - 1] >= ground_min_cells:
            continue
        h70 = [np.percentile(z_hag[idx][labels[idx] == s], 70) for s in subs]
        if max(h70) - min(h70) > dh_max:
            continue
        tgt = subs[0]
        for s in subs[1:]:
            new[labels == s] = tgt
        merged.add(int(tgt))
    return new, merged


def split_by_ground(x: np.ndarray, y: np.ndarray, labels: np.ndarray, eps: float, grid: Grid,
                    ground_x: np.ndarray, ground_y: np.ndarray, min_pts: int,
                    max_see_through: float = 0.25, min_cover: float = 0.9) -> tuple[np.ndarray, int]:
    """Split clusters of a coarse (sparse-pass) clustering along ground-sampled corridors.

    Coarse clustering links points up to `eps` apart, which is wider than an alley. Connectivity
    is re-checked on the grid with every ground-occupied cell (that holds no roof point) removed:
    an opaque sparse roof has no ground returns under it and stays connected through its empty
    cells, an alley sampled by ground cuts it (review R2-07).

    Glass must not be cut: the floor is seen through it everywhere, so removing ground cells
    shatters a greenhouse into fragments (the first version of this rule turned 270 objects of
    a Westland tile into 371). A cluster is therefore split only if
      * it is opaque: ground occupies at most `max_see_through` of the cells inside its hull
        (the closing of its points at scale eps); an alley is a small share, glass is not;
      * the cut is clean: at least two parts of >= `min_pts` points, which together hold at
        least `min_cover` of the cluster's points (glass leaves most points in crumbs).
    Returns (labels, number of clusters split)."""
    if not len(x) or not len(ground_x) or labels.max(initial=-1) < 0:
        return labels, 0
    occ = grid.mask(x, y)
    rad = int(np.ceil(0.5 * eps / grid.cell))
    disk = _disk(rad)
    dil = ndimage.binary_dilation(occ, structure=disk) if rad > 0 else occ
    hull = ndimage.binary_erosion(dil, structure=disk) if rad > 0 else occ      # closing of occ
    comp, ncomp = ndimage.label(dil, structure=np.ones((3, 3), bool))
    gocc = grid.mask(ground_x, ground_y) & ~occ
    idx_c = np.arange(1, ncomp + 1)
    n_hull = ndimage.sum_labels(hull, comp, index=idx_c)
    n_gr = ndimage.sum_labels(hull & gocc, comp, index=idx_c)
    free, _ = ndimage.label(dil & ~gocc)                 # 4-connectivity: no diagonal leaks
    r, c = grid.rc(x, y)
    sub = free[r, c]
    pcomp = comp[r, c]
    out = labels.copy()
    nxt = int(labels.max()) + 1
    n_split = 0
    from scipy.spatial import cKDTree
    for l in np.unique(labels[labels >= 0]):
        idx = np.flatnonzero(labels == l)
        k = int(pcomp[idx[0]]) - 1
        if k < 0 or n_hull[k] <= 0 or n_gr[k] / n_hull[k] > max_see_through:
            continue                                     # see-through roof: glass, leave whole
        u, cnt = np.unique(sub[idx], return_counts=True)
        big = u[cnt >= min_pts]
        if len(big) < 2 or cnt[cnt >= min_pts].sum() < min_cover * len(idx):
            continue
        n_split += 1
        keep = np.isin(sub[idx], big)
        for j, b in enumerate(big):
            if j:
                out[idx[sub[idx] == b]] = nxt
                nxt += 1
        rest = idx[~keep]
        if len(rest):                                    # crumbs join the nearest part within eps
            t = cKDTree(np.column_stack([x[idx[keep]], y[idx[keep]]]))
            d, jn = t.query(np.column_stack([x[rest], y[rest]]), k=1)
            out[rest] = np.where(d <= eps, out[idx[keep]][jn], -1)
    return out, n_split
