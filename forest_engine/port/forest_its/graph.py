"""Greedy contour-prior merging of graph components (superpoint partition).

Line-by-line port of torch-graph-components (MIT, (c) 2026 Damien Robert,
Louis Geist, Loic Landrieu; see licenses/LICENSE-torch-graph-components):
``merge_components_by_contour_prior`` and ``wcc_by_max_propagation`` with the
torch_scatter / torch_geometric calls replaced by ``forest_its.ops``.
Only the code paths used by SCATR-ITS (k <= 0, no sharding, reduce='add',
merge_only_small=False, max_max=False) are kept.

``torch.randperm`` is drawn from the generator passed in (upstream: the default
generator of the device, seeded with 33), in the same order and sizes as upstream.
"""
from __future__ import annotations

from typing import Optional

import torch

from . import ops


def _component_graph(I, E, W):
    return ops.remove_self_loops(I[E], W)


def _merge_duplicate_edges(E, W):
    mask = E[0] > E[1]
    E = torch.cat((E[:, ~mask], E[:, mask].flip(0)), dim=1)
    W = torch.cat((W[~mask], W[mask]))
    return ops.coalesce(E, W)


def _edge_merge_energy(X, S, E, W, reg):
    X_source, X_target = X[E]
    S_source, S_target = S[E]
    return S_source * S_target / (S_source + S_target) * ((X_source - X_target) ** 2).sum(dim=1) - reg * W


def _find_lowest_energy_merge_candidate(E, delta_H):
    num_nodes = int(E.max()) + 1
    source = torch.cat((E[0], E[1]))
    target = torch.cat((E[1], E[0]))
    delta_H = torch.cat((delta_H, delta_H))
    _, argmin = ops.scatter_argext(delta_H, source, num_nodes, "min")
    argmin = argmin[argmin < source.shape[0]]
    E_merge = torch.vstack((source[argmin], target[argmin]))
    return E_merge, delta_H[argmin]


def _scatter_mean_weighted(x, idx, w):
    x = x.view(-1, 1) if x.dim() == 1 else x
    w = w.view(-1, 1).float()
    wx = torch.cat((w, x * w), dim=1)
    wx_segment = ops.scatter_sum(wx, idx)
    w_segment = wx_segment[:, 0]
    x_segment = wx_segment[:, 1:]
    w_segment[w_segment == 0] = 1
    return x_segment / w_segment.view(-1, 1)


# ----------------------------------------------------------------------- WCC
def _orient_edges_wrt_max(V, E):
    mask = torch.where(V[E[1]] > V[E[0]])[0]
    E[:, mask] = E[:, mask].flip(0)
    return E


def _max_propagation(V, E):
    # torch_scatter.scatter_max(V[E[0]], E[1], dim_size=N)[0] then keep V where larger
    V_max = ops.scatter_max_values(V[E[0]], E[1], V.shape[0])
    idx = torch.where(V_max < V)[0]
    V_max[idx] = V[idx]
    return V_max


def _connected_components_graph(E, V):
    N = V.shape[0]
    n_cc = int(V.max()) + 1
    min_idx = torch.zeros(n_cc, dtype=torch.long, device=V.device)
    min_idx.scatter_reduce_(0, V, torch.arange(N, device=V.device), reduce="amin", include_self=False)
    I_cc = ops.consecutive_cluster(min_idx)
    I = I_cc[V]
    E_cc = I[E]
    E_cc, _ = ops.remove_self_loops(E_cc)
    E_cc, _ = ops.coalesce(E_cc)
    return E_cc, I


def _wcc_without_isolated(N, E, gen, depth, max_iterations):
    max_iterations = max(E.shape[1], 1) if max_iterations < 1 else max_iterations
    V = torch.randperm(N, device=E.device, generator=gen)
    E = _orient_edges_wrt_max(V, E)
    V_max = _max_propagation(V, E)
    I = ops.consecutive_cluster(V_max)
    if depth >= max_iterations - 1 or (V != V_max).count_nonzero() == 0:
        return I, depth
    E_cc, I = _connected_components_graph(E, I)
    I_cc, depth = wcc_by_max_propagation(int(I.max()) + 1, E_cc, gen, depth=depth + 1,
                                         max_iterations=max_iterations)
    return I_cc[I], depth


def wcc_by_max_propagation(N: int, E: torch.Tensor, gen: Optional[torch.Generator],
                           depth: int = 0, max_iterations: int = -1):
    """Weakly connected components by randomised max propagation (upstream algorithm)."""
    max_iterations = max(E.shape[1], 1) if max_iterations < 1 else max_iterations
    device = E.device
    if depth == 0:
        E, _ = ops.remove_self_loops(E)
    mask_non_isolated = torch.zeros(N, dtype=torch.bool, device=device)
    mask_non_isolated[E.reshape(-1)] = True
    I_sub = mask_non_isolated.nonzero().view(-1)
    I_sub_inv = torch.full((N,), -1, dtype=torch.long, device=device)
    I_sub_inv[I_sub] = torch.arange(I_sub.shape[0], device=device)
    E_sub = I_sub_inv[E]
    N_sub = I_sub.shape[0]
    N_isolated = N - N_sub
    if N_isolated == N:
        return torch.arange(N, device=device), depth
    I_cc_sub, depth = _wcc_without_isolated(N_sub, E_sub, gen, depth, max_iterations)
    if N_isolated > 0:
        I_cc = torch.full((N,), -1, dtype=torch.long, device=device)
        I_cc[I_sub] = I_cc_sub + N_isolated
        I_cc[I_cc == -1] = torch.arange(N_isolated, device=device)
    else:
        I_cc = I_cc_sub
    return I_cc, depth


# ----------------------------------------------------------------------- merging
def merge_components_by_contour_prior(X, S, E, W, reg: float, min_size: int,
                                      gen: Optional[torch.Generator] = None,
                                      depth: int = 0, max_iterations: int = -1):
    """Returns (I_merged, depth). Same recursion and exits as upstream."""
    num_nodes = X.shape[0]
    device = X.device
    max_iterations = max(num_nodes, 1) if max_iterations < 1 else max_iterations
    if depth >= max_iterations or num_nodes < 2:
        return torch.arange(num_nodes, device=device), depth
    E, W = ops.remove_self_loops(E, W)
    if E.shape[1] == 0:
        return torch.arange(num_nodes, device=device), depth
    E, W = _merge_duplicate_edges(E, W)
    delta_H = _edge_merge_energy(X, S, E, W, reg)
    E_merge, delta_H_merge = _find_lowest_energy_merge_candidate(E, delta_H)
    mask = S[E_merge[0]] < min_size
    mask = torch.logical_or(mask, delta_H_merge <= 0)
    E_merge = E_merge[:, mask]
    if E_merge.shape[1] == 0:
        return torch.arange(num_nodes, device=device), depth
    I_merged, _ = wcc_by_max_propagation(num_nodes, E_merge, gen)
    S_merged = ops.scatter_sum(S, I_merged)
    X_merged = _scatter_mean_weighted(X, I_merged, S)
    E_cp, W_cp = _component_graph(I_merged, E, W)
    if int(I_merged.max() - I_merged.min()) == 0:
        return I_merged * 0, depth
    if int(I_merged.max()) + 1 == I_merged.shape[0]:
        return torch.arange(I_merged.shape[0], device=device), depth
    I_next, depth = merge_components_by_contour_prior(
        X_merged, S_merged, E_cp, W_cp, reg, min_size, gen,
        depth=depth + 1, max_iterations=max_iterations)
    return I_next[I_merged], depth
