"""Pure-torch / numpy / scipy replacements for the compiled ops used by SCATR-ITS.

Replaces: torch_scatter (scatter_sum/mean/max/min), torch_cluster (knn_graph, fps),
torch_geometric.utils (remove_self_loops, coalesce, consecutive_cluster) and the
MinkowskiEngine TensorField quantisation used in ``_collate``.

Each function documents which upstream call it replaces and how ties are broken.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor


# --------------------------------------------------------------------------- scatter
def scatter_sum(src: Tensor, index: Tensor, dim_size: Optional[int] = None) -> Tensor:
    """torch_scatter.scatter_sum(src, index, dim=0, dim_size)."""
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    out = torch.zeros((dim_size,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def scatter_mean(src: Tensor, index: Tensor, dim_size: Optional[int] = None) -> Tensor:
    """torch_scatter.scatter_mean(src, index, dim=0): sum / count, count clamped to >= 1."""
    out = scatter_sum(src, index, dim_size)
    ones = torch.ones(index.shape[0], dtype=src.dtype, device=src.device)
    count = torch.zeros(out.shape[0], dtype=src.dtype, device=src.device).index_add_(0, index, ones)
    count = count.clamp_(min=1)
    if src.dim() > 1:
        count = count.view(-1, *([1] * (src.dim() - 1)))
    return out / count


def scatter_max_values(src: Tensor, index: Tensor, dim_size: Optional[int] = None) -> Tensor:
    """Values of torch_scatter.scatter_max(src, index, dim=0) (empty segments -> 0)."""
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    out = torch.zeros((dim_size,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    idx = index if src.dim() == 1 else index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    return out.scatter_reduce_(0, idx, src, reduce="amax", include_self=False)


def scatter_argext(src: Tensor, index: Tensor, dim_size: int, mode: str) -> Tuple[Tensor, Tensor]:
    """torch_scatter.scatter_min / scatter_max (1-D) returning (values, arg).

    Empty segments: value 0, arg = len(src) (torch_scatter convention).
    Ties: the LOWEST source index wins. (torch_scatter's CUDA kernel resolves ties
    by an unordered write race, its CPU kernel takes the first index; we use the
    deterministic CPU rule.)
    """
    reduce = "amin" if mode == "min" else "amax"
    vals = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
    vals.scatter_reduce_(0, index, src, reduce=reduce, include_self=False)
    n = src.shape[0]
    hit = src == vals[index]
    pos = torch.arange(n, device=src.device)
    cand = torch.where(hit, pos, torch.full_like(pos, n))
    arg = torch.full((dim_size,), n, dtype=torch.long, device=src.device)
    arg.scatter_reduce_(0, index, cand, reduce="amin", include_self=True)
    return vals, arg


# --------------------------------------------------------------------------- graph utils
def remove_self_loops(edge_index: Tensor, edge_attr: Optional[Tensor] = None):
    """torch_geometric.utils.remove_self_loops."""
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    if edge_attr is None:
        return edge_index, None
    return edge_index, edge_attr[mask]


def coalesce(edge_index: Tensor, edge_attr: Optional[Tensor] = None):
    """torch_geometric.utils.coalesce(edge_index, edge_attr, reduce='add'):
    sort edges by (row, col) and sum the attributes of duplicates."""
    nnz = edge_index.shape[1]
    if nnz == 0:
        return edge_index, edge_attr
    num_nodes = int(edge_index.max()) + 1
    key = edge_index[0] * num_nodes + edge_index[1]
    if not bool((key[1:] >= key[:-1]).all()):
        key, perm = key.sort()
        edge_index = edge_index[:, perm]
        if edge_attr is not None:
            edge_attr = edge_attr[perm]
    first = torch.ones(nnz, dtype=torch.bool, device=key.device)
    first[1:] = key[1:] > key[:-1]
    if bool(first.all()):
        return edge_index, edge_attr
    edge_index = edge_index[:, first]
    if edge_attr is None:
        return edge_index, None
    grp = torch.cumsum(first.long(), 0) - 1
    out = torch.zeros((int(first.sum()),) + tuple(edge_attr.shape[1:]), dtype=edge_attr.dtype,
                      device=edge_attr.device)
    out.index_add_(0, grp, edge_attr)
    return edge_index, out


def consecutive_cluster(src: Tensor) -> Tensor:
    """torch_geometric.nn.pool.consecutive.consecutive_cluster(src)[0]."""
    _, inv = torch.unique(src, sorted=True, return_inverse=True)
    return inv


# --------------------------------------------------------------------------- kNN graph
# Candidate truncation must never drop a point that ties with (or, after float32
# rounding, is indistinguishable from) the last selected neighbour. Squared distances
# rounded to float32 differ from the exact value by a few ulp (< 1e-6 relative); every
# point whose EXACT squared distance is <= boundary * (1 + _TIE_RTOL) + _TIE_ATOL is
# therefore treated as a possible tie and re-ranked with the exact float32 rule.
_TIE_RTOL = 1e-5
_TIE_ATOL = 1e-30
_CHUNK_PAIRS = 20_000_000  # max (query, candidate) pairs held at once in the tie re-query
# running totals (diagnostics only): queries, and queries re-queried because of ties
TIE_STATS = {"knn_queries": 0, "knn_tie_queries": 0, "nearest_kept_rows": 0, "nearest_kept_tie_rows": 0}


def _fma_sqdist_f32(diff: np.ndarray) -> np.ndarray:
    """Squared distance accumulated like torch_cluster's CUDA kernel compiled with
    FMA contraction: d = fma(t_k, t_k, d) in float32 (emulated in float64)."""
    d = np.zeros(diff.shape[:-1], dtype=np.float32)
    for k in range(diff.shape[-1]):
        t = diff[..., k].astype(np.float64)
        d = (t * t + d.astype(np.float64)).astype(np.float32)
    return d


def _knn_ranked(tree, pts: np.ndarray, rows: np.ndarray, q: int, kk: int):
    """For query points ``rows``: the q nearest (cKDTree, exact float64), re-ranked by
    (float32 FMA squared distance, index), first kk kept. ``safe`` is False where a
    point outside the q candidates could still tie with the kk-th (within float32
    rounding), i.e. where the truncation at q is not provably harmless."""
    n = pts.shape[0]
    dk, cand = tree.query(pts[rows].astype(np.float64), k=q, workers=-1)
    cand = cand.reshape(len(rows), q)
    dk = dk.reshape(len(rows), q)
    d32 = _fma_sqdist_f32(pts[cand] - pts[rows][:, None, :])  # float32 subtraction, as the kernel
    # rank by (distance, index) -- the kernel keeps the earlier index on ties
    order = np.lexsort((cand, d32), axis=1)
    cand = np.take_along_axis(cand, order, 1)[:, :kk]
    d32 = np.take_along_axis(d32, order, 1)[:, :kk]
    if q >= n:
        return cand, d32, np.ones(len(rows), bool)
    # every point outside the candidates is at least dk[:, -1] away (exact distance)
    bound = d32[:, kk - 1].astype(np.float64) * (1.0 + _TIE_RTOL) + _TIE_ATOL
    return cand, d32, dk[:, q - 1] ** 2 > bound


def knn_graph(x: Tensor, k: int, extra: int = 4) -> Tensor:
    """torch_cluster.knn_graph(x, k, batch=None, loop=False, flow='source_to_target').

    Returns edge_index (2, E) with row = neighbour, col = query point.
    Emulates the CUDA kernel: the k+1 nearest points are picked by (float32 squared
    distance, index) with only distances < 5e4 eligible, then self loops are removed.

    Candidates: the k+1+extra nearest points of a scipy cKDTree (exact, float64),
    re-ranked by (float32 FMA distance, index). Where the farthest candidate is not
    clearly beyond the (k+1)-th float32 distance -- a tie or near tie crosses the cut,
    e.g. on lattices or equal-distance shells -- that query is repeated with twice as
    many candidates until the cut is clear (at worst all n points, i.e. exhaustive),
    then re-ranked with the same exact rule. So no tied point is lost to truncation.
    """
    from scipy.spatial import cKDTree

    device = x.device
    pts = x.detach().to("cpu", torch.float32).numpy()
    n = pts.shape[0]
    if n == 0:
        return torch.zeros((2, 0), dtype=torch.long, device=device)
    kk = min(k + 1, n)
    q = min(kk + extra, n)
    TIE_STATS["knn_queries"] += n
    tree = cKDTree(pts.astype(np.float64))
    cand, d32, safe = _knn_ranked(tree, pts, np.arange(n), q, kk)
    rows = np.nonzero(~safe)[0]
    TIE_STATS["knn_tie_queries"] += len(rows)
    while len(rows):
        q = min(2 * q, n)
        step = max(1, _CHUNK_PAIRS // q)
        still = []
        for s in range(0, len(rows), step):
            r = rows[s:s + step]
            c, d, ok = _knn_ranked(tree, pts, r, q, kk)
            cand[r[ok]] = c[ok]
            d32[r[ok]] = d[ok]
            still.append(r[~ok])
        rows = np.concatenate(still)
    query = np.repeat(np.arange(n), cand.shape[1]).reshape(n, -1)
    valid = d32 < np.float32(5e4)
    row = cand[valid]       # neighbour (source)
    col = query[valid]      # query (target)
    keep = row != col
    ei = np.vstack([row[keep], col[keep]]).astype(np.int64)
    return torch.from_numpy(ei).to(device)


# --------------------------------------------------------------------------- FPS
def fps_cuda_semantics(src: Tensor, ratio: float, threads: int = 256) -> Tensor:
    """torch_cluster.fps(src, batch=zeros, ratio, random_start=False) as computed by
    its CUDA kernel (single batch): start at index 0, then repeatedly take the point
    with the largest float32 min-distance (distances initialised to 5e4).
    Tie-breaking of the kernel's block reduction: lowest (index % 256), then lowest
    index. Squared distances use FMA accumulation in float32 (emulated in float64).
    Works on any device.
    """
    n = src.shape[0]
    device = src.device
    # sample count exactly as torch_cluster: ratio becomes a float32 tensor and
    # out = ceil(float32(n) * ratio) in float32
    r = torch.tensor(ratio, dtype=torch.float32)
    num = int(torch.ceil(torch.tensor([float(n)], dtype=torch.float32) * r).long().item())
    num = max(min(num, n), 1) if n > 0 else 0
    out = torch.empty(num, dtype=torch.long, device=device)
    if num == 0:
        return out
    s64 = src.to(torch.float32).to(torch.float64)
    dist = torch.full((n,), 5e4, dtype=torch.float32, device=device)
    idx = torch.arange(n, device=device)
    tie_key = (idx % threads) * n + idx  # smaller is preferred among equal maxima
    old = 0
    out[0] = 0
    for m in range(1, num):
        t = (s64 - s64[old]).to(torch.float32).to(torch.float64)  # float32 diff
        dd = torch.zeros(n, dtype=torch.float32, device=device)
        for d in range(src.shape[1]):
            dd = (t[:, d] * t[:, d] + dd.to(torch.float64)).to(torch.float32)
        dist = torch.minimum(dist, dd)
        best = dist.max()
        cand = torch.where(dist == best, tie_key, torch.full_like(tie_key, n * threads + n))
        old_t = torch.argmin(cand)
        out[m] = old_t
        old = int(old_t)
    return out


# --------------------------------------------------------------------------- voxelisation
def me_quantize(points: Tensor, voxel_size: float, min_spatial_shape: int = 128):
    """Replacement for the SCATR-ITS ``_collate`` built on MinkowskiEngine:

        coords = ME.utils.batch_sparse_collate([((p - p.min(0)) / voxel_size, p - p.mean(0))])
        field = ME.TensorField(features, coords); tensor = field.sparse()

    Verified in the scatr_its container (scripts/me_probe.py, tests/test_me_container.py):
    * sparse_collate floors the float coordinates before casting to int32;
    * TensorField's default quantisation is UNWEIGHTED_AVERAGE (voxel feature =
      mean of its points' features);
    * the voxel ORDER is the GPU hash-insertion order: approximately the order of
      first occurrence in the input and not reproducible between runs.
    We return voxels in exact first-occurrence order. The order matters for one
    upstream quirk only (``_superpoint_mean_pooling`` indexes the grid-sampled xyz
    with the voxel inverse map, see scatr.py), everything else is order-invariant.

    Returns (coordinates[M,4] int32 with batch 0 first, features[M,F],
    inverse_map[N], spatial_shape list).
    """
    p = points[:, :3]
    coords_f = (p - p.min(0)[0]) / voxel_size
    feats = torch.hstack((points[:, 3:], p - p.mean(0)))
    coords = coords_f.floor().to(torch.int32)
    spatial_shape = torch.clip(coords.max(0)[0] + 1, min_spatial_shape)
    uniq, inv_sorted = torch.unique(coords, dim=0, return_inverse=True)
    m = uniq.shape[0]
    n = coords.shape[0]
    first = torch.full((m,), n, dtype=torch.long, device=coords.device)
    first.scatter_reduce_(0, inv_sorted, torch.arange(n, device=coords.device), reduce="amin")
    order = torch.argsort(first)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(m, device=order.device)
    inv = rank[inv_sorted]
    fsum = torch.zeros((m, feats.shape[1]), dtype=feats.dtype, device=feats.device)
    fsum.index_add_(0, inv, feats)
    cnt = torch.zeros(m, dtype=feats.dtype, device=feats.device)
    cnt.index_add_(0, inv, torch.ones_like(inv, dtype=feats.dtype))
    vfeat = fsum / cnt.unsqueeze(1)
    bcoords = torch.cat([torch.zeros((m, 1), dtype=torch.int32, device=uniq.device), uniq[order]], 1)
    return bcoords, vfeat, inv, [int(v) for v in spatial_shape.tolist()]


def _nearest_kept_ranked(tree, a: np.ndarray, b: np.ndarray, rows: np.ndarray, kk: int):
    _, idx = tree.query(a[rows], k=kk, workers=-1)
    idx = idx.reshape(len(rows), kk)
    dsq = ((b[idx] - a[rows][:, None, :]) ** 2).sum(-1)  # exact for integer coordinates
    dmin = dsq.min(1)
    best = np.where(dsq == dmin[:, None], idx, np.iinfo(np.int64).max).min(1)
    # all kk candidates equidistant with the nearest: more ties may lie beyond the cut
    safe = np.ones(len(rows), bool) if kk >= b.shape[0] else dsq.max(1) > dmin
    return best, safe


def nearest_kept(all_vox: Tensor, kept_vox: Tensor, k: int = 8) -> Tensor:
    """Index of the nearest kept voxel for every voxel (integer grid coordinates).

    Upstream: ``torch.argmin(torch.cdist(all, kept), 1)`` in chunks of 20 000 rows:
    the nearest kept voxel, the FIRST (lowest) kept index among equidistant ones.
    (On integer coordinates cdist is exact while the squared norms stay below 2**24,
    i.e. |voxel coordinate| < ~2300; beyond that upstream's float32 matrix-product path
    can round, which is not emulated.) That upstream code needs 20 000 x len(kept)
    floats per chunk and runs out of memory when it is reached (more than 5 M / 10 M
    voxels in one superpoint cylinder).

    Here: cKDTree k nearest, exact integer squared distances, lowest index among the
    minimum. Rows whose k candidates are all equidistant (more ties may lie beyond the
    cut) are repeated with twice as many candidates until the cut is clear.
    """
    from scipy.spatial import cKDTree

    a = all_vox.detach().cpu().numpy().astype(np.float64)
    b = kept_vox.detach().cpu().numpy().astype(np.float64)
    kk = min(k, b.shape[0])
    TIE_STATS["nearest_kept_rows"] += len(a)
    tree = cKDTree(b)
    best, safe = _nearest_kept_ranked(tree, a, b, np.arange(len(a)), kk)
    rows = np.nonzero(~safe)[0]
    TIE_STATS["nearest_kept_tie_rows"] += len(rows)
    while len(rows):
        kk = min(2 * kk, b.shape[0])
        step = max(1, _CHUNK_PAIRS // kk)
        still = []
        for s in range(0, len(rows), step):
            r = rows[s:s + step]
            bst, ok = _nearest_kept_ranked(tree, a, b, r, kk)
            best[r[ok]] = bst[ok]
            still.append(r[~ok])
        rows = np.concatenate(still)
    return torch.from_numpy(best.astype(np.int64)).to(all_vox.device)
