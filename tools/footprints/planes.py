"""Roof plane detection, ridges and attached-building splitting (Stage 3)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@njit(cache=True)
def _fit_plane(pts):
    c = np.zeros(3)
    n = pts.shape[0]
    for i in range(n):
        c += pts[i]
    c /= n
    cov = np.zeros((3, 3))
    for i in range(n):
        d = pts[i] - c
        for a in range(3):
            for b in range(3):
                cov[a, b] += d[a] * d[b]
    w, v = np.linalg.eigh(cov)
    nrm = v[:, 0].copy()
    if nrm[2] < 0:
        nrm = -nrm
    return c, nrm


@njit(cache=True)
def _region_grow(xyz, normals, nbrs, order, eps, cos_thr, min_pts):
    n = xyz.shape[0]
    label = -np.ones(n, np.int64)
    tried = np.zeros(n, np.bool_)
    k = nbrs.shape[1]
    nlab = 0
    queue = np.empty(n, np.int64)
    members = np.empty(n, np.int64)
    for si in range(n):
        seed = order[si]
        if label[seed] >= 0 or tried[seed]:
            continue
        tried[seed] = True
        c = xyz[seed].copy()
        nrm = normals[seed].copy()
        label[seed] = nlab
        qh = 0
        qt = 0
        queue[qt] = seed
        qt += 1
        nm = 0
        members[nm] = seed
        nm += 1
        next_refit = 8
        while qh < qt:
            p = queue[qh]
            qh += 1
            for j in range(k):
                q = nbrs[p, j]
                if q < 0 or label[q] >= 0:
                    continue
                d = abs((xyz[q, 0] - c[0]) * nrm[0] + (xyz[q, 1] - c[1]) * nrm[1] + (xyz[q, 2] - c[2]) * nrm[2])
                if d > eps:
                    continue
                cs = abs(normals[q, 0] * nrm[0] + normals[q, 1] * nrm[1] + normals[q, 2] * nrm[2])
                if cs < cos_thr:
                    continue
                label[q] = nlab
                queue[qt] = q
                qt += 1
                members[nm] = q
                nm += 1
                if nm >= next_refit:
                    pts = np.empty((nm, 3))
                    for t in range(nm):
                        pts[t] = xyz[members[t]]
                    c, nrm = _fit_plane(pts)
                    next_refit = nm * 2
        if nm < min_pts:
            for t in range(nm):
                label[members[t]] = -1
                tried[members[t]] = True
        else:
            nlab += 1
    return label, nlab


@dataclass
class Plane:
    idx: np.ndarray            # point indices (into building arrays)
    centroid: np.ndarray
    normal: np.ndarray
    slope_deg: float
    area: float                # approx = n / rho
    rmse: float

    @property
    def aspect_vec(self) -> np.ndarray:
        """Horizontal unit vector of steepest descent (downhill)."""
        h = self.normal[:2].copy()
        nh = np.linalg.norm(h)
        return h / nh if nh > 1e-9 else np.zeros(2)


@dataclass
class Ridge:
    p0: np.ndarray
    p1: np.ndarray
    z: float
    azimuth_deg: float         # mod 180
    length: float
    planes: tuple[int, int]


@dataclass
class RoofModel:
    labels: np.ndarray                 # per-point plane id, -1 = none
    planes: list[Plane] = field(default_factory=list)
    ridges: list[Ridge] = field(default_factory=list)
    adjacency: dict = field(default_factory=dict)   # (i,j) -> dict(step=..., n=...)


def detect_planes(xyz: np.ndarray, normals: np.ndarray, planarity: np.ndarray, rho: float,
                  k: int = 15, eps: float = 0.3, normal_deg: float = 41.4,
                  min_pts: int = 15, max_density: float = 20.0, seed: int = 0) -> RoofModel:
    n = len(xyz)
    labels = -np.ones(n, np.int64)
    if n < min_pts:
        return RoofModel(labels)
    # thin for plane detection only (cap density); remaining points join afterwards
    sel = np.arange(n)
    if rho > max_density:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n, int(n * max_density / rho), replace=False))
    mp = int(round(min_pts * max(1.0, min(rho, max_density) / 8.0)))
    sub = xyz[sel]
    kk = min(k, len(sub) - 1)
    if kk < 3:
        return RoofModel(labels)
    tree = cKDTree(sub)
    _, nb = tree.query(sub, k=kk + 1, workers=-1)
    order = np.argsort(-planarity[sel], kind="stable").astype(np.int64)
    lab_sub, nlab = _region_grow(sub, normals[sel], nb[:, 1:].astype(np.int64), order,
                                 eps, np.cos(np.radians(normal_deg)), mp)
    # assign every point (incl. thinned) to nearest labelled point's plane if close to it
    planes: list[Plane] = []
    params = []
    for p in range(nlab):
        pts = sub[lab_sub == p]
        c, nrm = _fit_plane(pts)
        params.append((c, nrm))
    if nlab == 0:
        return RoofModel(labels)
    lab_tree = cKDTree(sub[lab_sub >= 0])
    lab_vals = lab_sub[lab_sub >= 0]
    d, j = lab_tree.query(xyz, k=1, workers=-1)
    cand = lab_vals[j]
    C = np.array([params[c][0] for c in range(nlab)])
    N = np.array([params[c][1] for c in range(nlab)])
    dist = np.abs(np.einsum("ij,ij->i", xyz - C[cand], N[cand]))
    ok = (dist <= eps) & (d <= 3.0 / max(rho, 1e-6) ** 0.5 + 0.5)
    labels[ok] = cand[ok]
    for p in range(nlab):
        idx = np.flatnonzero(labels == p)
        if len(idx) < 3:
            continue
        c, nrm = _fit_plane(xyz[idx])
        res = (xyz[idx] - c) @ nrm
        planes.append(Plane(idx, c, nrm, float(np.degrees(np.arccos(min(1.0, abs(nrm[2]))))),
                            len(idx) / max(rho, 1e-6), float(np.sqrt(np.mean(res ** 2)))))
    # re-index labels to the kept planes
    new = -np.ones(n, np.int64)
    for i, pl in enumerate(planes):
        new[pl.idx] = i
    return RoofModel(new, planes)


def plane_adjacency(xyz: np.ndarray, model: RoofModel, radius: float) -> dict:
    """Adjacent plane pairs with the vertical step across their boundary."""
    lab = model.labels
    m = lab >= 0
    if m.sum() < 2:
        return {}
    idx = np.flatnonzero(m)
    tree = cKDTree(xyz[idx, :2])
    pairs = tree.query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return {}
    a, b = idx[pairs[:, 0]], idx[pairs[:, 1]]
    la, lb = lab[a], lab[b]
    diff = la != lb
    a, b, la, lb = a[diff], b[diff], la[diff], lb[diff]
    out: dict = {}
    if len(a) == 0:
        return out
    lo, hi = np.minimum(la, lb), np.maximum(la, lb)
    key = lo * 100000 + hi
    for kv in np.unique(key):
        sel = key == kv
        i, j = int(kv // 100000), int(kv % 100000)
        aa, bb = a[sel], b[sel]
        # step: height difference of the two planes evaluated at the boundary midpoint
        mid = 0.5 * (xyz[aa, :2] + xyz[bb, :2])
        zi = _plane_z(model.planes[i], mid)
        zj = _plane_z(model.planes[j], mid)
        step = np.abs(zi - zj)
        out[(i, j)] = dict(n=int(sel.sum()), step_med=float(np.median(step)),
                           step_frac=0.0, mid=mid, step=step)
    return out


def _plane_z(pl: Plane, xy: np.ndarray) -> np.ndarray:
    nz = pl.normal[2] if abs(pl.normal[2]) > 1e-6 else 1e-6
    return pl.centroid[2] - ((xy[:, 0] - pl.centroid[0]) * pl.normal[0] +
                             (xy[:, 1] - pl.centroid[1]) * pl.normal[1]) / nz


def find_ridges(xyz: np.ndarray, model: RoofModel, flat_deg: float, radius: float) -> list[Ridge]:
    """Convex horizontal intersections of two sloped adjacent planes."""
    ridges: list[Ridge] = []
    for (i, j), info in model.adjacency.items():
        pi, pj = model.planes[i], model.planes[j]
        if pi.slope_deg < flat_deg or pj.slope_deg < flat_deg:
            continue
        if info["step_med"] > 0.5:
            continue
        d = np.cross(pi.normal, pj.normal)
        nd = np.linalg.norm(d)
        if nd < 1e-6 or abs(d[2]) / nd > 0.17:          # intersection not horizontal (> ~10 deg)
            continue
        # convex (ridge) if the planes slope away from each other
        ci, cj = pi.centroid[:2], pj.centroid[:2]
        if np.dot(pi.aspect_vec, ci - cj) <= 0 or np.dot(pj.aspect_vec, cj - ci) <= 0:
            continue
        u = d[:2] / max(np.linalg.norm(d[:2]), 1e-9)
        mid = info["mid"]
        t = mid @ u
        p0 = mid.mean(axis=0) + u * (t.min() - t.mean())
        p1 = mid.mean(axis=0) + u * (t.max() - t.mean())
        z = float(np.median(np.r_[_plane_z(pi, mid), _plane_z(pj, mid)]))
        az = float(np.degrees(np.arctan2(u[1], u[0])) % 180.0)
        ridges.append(Ridge(p0, p1, z, az, float(t.max() - t.min()), (i, j)))
    return ridges


def split_by_steps(n_points: int, model: RoofModel, rho: float, step_min: float,
                   step_frac: float, min_area: float, exterior_touch) -> tuple[np.ndarray, int, list]:
    """Partition planes into parts separated by consistent vertical steps.

    `exterior_touch(point_indices) -> bool` must tell whether a part reaches the
    exterior boundary of the whole cluster (enclosed parts = dormers etc.).
    Returns (part label per point or -1, number of parts, rejected step edges)."""
    np_ = len(model.planes)
    part = -np.ones(n_points, np.int64)
    if np_ < 2:
        part[model.labels >= 0] = 0
        return part, 1, []
    rows, cols, step_edges = [], [], []
    for (i, j), info in model.adjacency.items():
        frac = float(np.mean(info["step"] >= step_min))
        info["step_frac"] = frac
        if info["step_med"] >= step_min and frac >= step_frac:
            step_edges.append((i, j))
            continue
        rows += [i, j]
        cols += [j, i]
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(np_, np_))
    ncomp, comp = connected_components(g, directed=False)
    if ncomp < 2:
        part[model.labels >= 0] = 0
        return part, 1, step_edges
    # validate parts: area and exterior contact, else merge into the neighbour with smallest step
    areas = np.zeros(ncomp)
    for pi, pl in enumerate(model.planes):
        areas[comp[pi]] += pl.area
    ok = np.ones(ncomp, bool)
    for c in range(ncomp):
        idx = np.flatnonzero(np.isin(model.labels, np.flatnonzero(comp == c)))
        if areas[c] < min_area or not exterior_touch(idx):
            ok[c] = False
    if ok.sum() < 2:
        part[model.labels >= 0] = 0
        return part, 1, step_edges
    # merge invalid comps to their largest-contact valid neighbour
    contact = {}
    for (i, j) in step_edges:
        ci, cj = comp[i], comp[j]
        if ci != cj:
            n = model.adjacency[(i, j)]["n"]
            contact[(ci, cj)] = contact.get((ci, cj), 0) + n
            contact[(cj, ci)] = contact.get((cj, ci), 0) + n
    target = np.arange(ncomp)
    for c in np.flatnonzero(~ok):
        best, bn = -1, -1
        for (a, b), n in contact.items():
            if a == c and ok[b] and n > bn:
                best, bn = b, n
        target[c] = best if best >= 0 else int(np.flatnonzero(ok)[0])
    final = target[comp]
    uniq = {v: i for i, v in enumerate(np.unique(final))}
    for pi, pl in enumerate(model.planes):
        part[pl.idx] = uniq[final[pi]]
    used = [e for e in step_edges if final[e[0]] != final[e[1]]]
    rejected = [e for e in step_edges if final[e[0]] == final[e[1]]]
    return part, len(uniq), rejected if used else step_edges
