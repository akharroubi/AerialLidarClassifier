"""End-to-end tile pipeline (Stages 0-9)."""
from __future__ import annotations

import logging

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, asdict

import numpy as np
import shapely
import shapely.affinity
import shapely.errors
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from .config import Params, CLASS_SCHEMES
from .io_las import PointCloud
from .ground import build_dtm
from .features import pca_features, spacing_stats, statistical_outliers
from .segment import Grid, grid_cluster, bridge_gaps, relabel, split_by_ground
from .planes import detect_planes, plane_adjacency, find_ridges, split_by_steps
from .boundary import trace_boundary, handle_holes
from .regularize import regularize, keep_lost_parts, fit_stats
from .refine import compensate_edges, classify_and_measure_edges, regional_offsets, build_wall
from .geom import (polygons_of, largest_polygon, compactness, ring_edge_arrays, outward_normals,
                   drop_small_holes, close_slits)
from .provenance import provenance
from . import attributes as A

_LOG = logging.getLogger(__name__)


# =========================================================================
@dataclass
class GroupTask:
    gid: str
    roof_xyz: np.ndarray
    roof_normal: np.ndarray
    roof_planarity: np.ndarray
    roof_is_cand: np.ndarray
    ground_xyz: np.ndarray
    ext_xy: np.ndarray
    wall_xyz: np.ndarray
    veg_xy: np.ndarray
    s95_global: float
    dtm_level: float
    touches_buffer: bool
    gap_bridged: bool
    tile_density: float
    hole_xy: np.ndarray | None = None   # first-return ground/low points (courtyard evidence)
    open_xyz: np.ndarray | None = None
    sparse: bool = False                # from the second, sparse clustering pass  # first-return non-building points with z (deep-void evidence)


# ------------------------------------------------------------------ partition
def partition_envelope(env: Polygon, xy: np.ndarray, labels: np.ndarray, s: float,
                       min_area: float) -> list[Polygon] | None:
    """Split an envelope into children following point labels; the union of
    children equals the envelope. Shared cut lines are simplified jointly."""
    nparts = int(labels.max()) + 1
    if nparts < 2:
        return None
    cell = float(np.clip(s / 2, 0.1, 0.25))
    x0, y0, x1, y1 = env.bounds
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1
    if nx * ny > 3_000_000:
        cell = float(np.sqrt((x1 - x0) * (y1 - y0) / 3_000_000)) + 1e-3
        nx = int(np.ceil((x1 - x0) / cell)) + 1
        ny = int(np.ceil((y1 - y0) / cell)) + 1
    gx = x0 + (np.arange(nx) + 0.5) * cell
    gy = y0 + (np.arange(ny) + 0.5) * cell
    X, Y = np.meshgrid(gx, gy)
    ok = labels >= 0
    tree = cKDTree(xy[ok])
    _, j = tree.query(np.column_stack([X.ravel(), Y.ravel()]), k=1, workers=-1)
    lab = labels[ok][j].reshape(ny, nx)
    # majority smoothing
    votes = np.stack([ndimage.uniform_filter((lab == k).astype(float), size=5) for k in range(nparts)])
    lab = votes.argmax(0)
    children = []
    for k in range(nparts):
        rr, cc = np.nonzero(lab == k)
        if len(rr) == 0:
            continue
        boxes = shapely.box(x0 + cc * cell, y0 + rr * cell, x0 + (cc + 1) * cell, y0 + (rr + 1) * cell)
        try:
            u = shapely.coverage_union_all(boxes)
        except Exception:
            u = shapely.union_all(boxes)
        ch = u.intersection(env)
        ch = largest_polygon(ch) if ch.geom_type != "Polygon" else ch
        if ch is not None and not ch.is_empty:
            children.append(ch)
    if len(children) < 2:
        return None
    try:
        simp = list(shapely.coverage_simplify(np.array(children, dtype=object), max(0.3, 1.5 * s),
                                              simplify_boundary=False))
        if all(p.is_valid and not p.is_empty for p in simp):
            children = [largest_polygon(p) for p in simp]
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
    if any(c is None or c.area < min_area for c in children):
        return None
    tot = sum(c.area for c in children)
    if abs(tot - env.area) > 0.02 * env.area:
        return None
    return children


def straighten_cuts(children: list[Polygon], theta0: float, s: float, snap_deg: float = 12.0) -> list[Polygon]:
    """Replace each shared boundary between two children by a straight line
    (snapped to the dominant directions when close) if it is near-straight."""
    from shapely.ops import split
    from shapely.geometry import LineString
    ch = list(children)
    tol = max(1.0, 3 * s)
    for a in range(len(ch)):
        for b in range(a + 1, len(ch)):
            sh = ch[a].boundary.intersection(ch[b].boundary)
            if sh.is_empty or sh.length < 1.0:
                continue
            pts = shapely.get_coordinates(shapely.segmentize(sh, 0.25))
            c = pts.mean(0)
            w, v = np.linalg.eigh(np.cov((pts - c).T))
            u = v[:, 1]
            ang = np.degrees(np.arctan2(u[1], u[0])) % 180
            rel = (ang - theta0) % 90
            if min(rel, 90 - rel) <= snap_deg:
                t = np.radians(theta0 + 90 * np.round((ang - theta0) / 90))
                u = np.array([np.cos(t), np.sin(t)])
            nrm = np.array([-u[1], u[0]])
            off = float(np.median(pts @ nrm))
            if np.abs(pts @ nrm - off).max() > tol:
                continue
            region = shapely.union_all([ch[a], ch[b]])
            x0, y0, x1, y1 = region.bounds
            L = np.hypot(x1 - x0, y1 - y0) + 10
            p0 = nrm * off + u * ((c @ u) - L)
            p1 = nrm * off + u * ((c @ u) + L)
            try:
                pieces = list(split(region, LineString([p0, p1])).geoms)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
                continue
            side_a = np.sign(np.array(ch[a].representative_point().coords[0]) @ nrm - off)
            A_, B_ = [], []
            for pc in pieces:
                sd = np.sign(np.array(pc.representative_point().coords[0]) @ nrm - off)
                (A_ if sd == side_a else B_).append(pc)
            if not A_ or not B_:
                continue
            na, nb = largest_polygon(shapely.union_all(A_)), largest_polygon(shapely.union_all(B_))
            if na is None or nb is None:
                continue
            ia = na.intersection(ch[a]).area / max(na.union(ch[a]).area, 1e-9)
            ib = nb.intersection(ch[b]).area / max(nb.union(ch[b]).area, 1e-9)
            if ia > 0.85 and ib > 0.85 and abs(na.area + nb.area - region.area) < 0.01 * region.area:
                ch[a], ch[b] = orient(na, 1.0), orient(nb, 1.0)
    return ch


def _party_mask(child: Polygon, env: Polygon, tol: float) -> list[np.ndarray]:
    rings = ring_edge_arrays(child)
    eb = env.boundary
    out = []
    for ring, _ in rings:
        mids = 0.5 * (ring + np.roll(ring, -1, axis=0))
        d = shapely.distance(shapely.points(mids), eb)
        out.append(d > tol)
    return out


def _reject(rej, gid: str, reason: str, xy: np.ndarray, area: float | None = None):
    """Record a group / part that produced no building: nothing disappears silently (R2-05)."""
    if rej is None:
        return
    b = ([float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max())]
         if len(xy) else [0.0, 0.0, 0.0, 0.0])
    rec = dict(id=gid, reason=reason, n_pts=int(len(xy)), bounds=b,
               area=None if area is None else float(area))
    if len(xy):                                   # 1 m cells of its own points (see coverage_gaps)
        rec["_ij"] = np.unique(np.floor(np.asarray(xy)[:, :2]).astype(np.int64), axis=0)
    rej.append(rec)


# ------------------------------------------------------------------ one group
def process_group(task: GroupTask, P: Params, rej: list | None = None) -> list[dict]:
    xyz = task.roof_xyz
    xy = xyz[:, :2]
    n = len(xyz)
    s95 = task.s95_global
    if n >= 15:
        _, s95g = spacing_stats(xy)
        # a building's own spacing may differ a lot from the tile's (mixed density, review C01):
        # clearly sparser groups (or ones found by the sparse pass) use their own spacing
        if task.sparse or s95g > 4.0 * task.s95_global:
            s95 = float(np.clip(s95g, 0.5 * task.s95_global, 3.0))
        elif n >= 200:
            s95 = float(np.clip(s95g, 0.5 * task.s95_global, 2.0 * task.s95_global))
    geom, r, tmethod = trace_boundary(xy, s95, P.alpha_k, P.alpha_grow, P.alpha_max_k)
    parts = polygons_of(geom)
    if not parts:
        _reject(rej, task.gid, "no_outline", xy)
        return []
    results = []
    if len(parts) > 1:
        # genuinely separate components: process each with its own points
        owner = np.full(n, -1)
        for k, p in enumerate(parts):
            owner[shapely.contains_xy(p.buffer(r), xy[:, 0], xy[:, 1]) & (owner < 0)] = k
        for k, p in enumerate(parts):
            sel = owner == k
            if sel.sum() < P.min_pts:
                _reject(rej, f"{task.gid}{chr(97 + k)}", "part_too_few_points", xy[sel], p.area)
                continue
            sub = GroupTask(f"{task.gid}{chr(97 + k)}", xyz[sel], task.roof_normal[sel],
                            task.roof_planarity[sel], task.roof_is_cand[sel], task.ground_xyz,
                            task.ext_xy, task.wall_xyz, task.veg_xy, task.s95_global,
                            task.dtm_level, task.touches_buffer, task.gap_bridged, task.tile_density,
                            task.hole_xy, task.open_xyz, task.sparse)
            results += _process_envelope(sub, P, p, r, s95, tmethod, rej)
        return results
    return _process_envelope(task, P, parts[0], r, s95, tmethod, rej)


def _process_envelope(task: GroupTask, P: Params, alpha: Polygon, r: float, s95: float,
                      tmethod: str, rej: list | None = None) -> list[dict]:
    xyz = task.roof_xyz
    xy = xyz[:, :2]
    n = len(xyz)
    area_alpha = max(Polygon(alpha.exterior).area, 1e-6)
    rho = n / area_alpha
    s = 1.0 / np.sqrt(rho)
    min_pts = max(P.min_pts, int(np.ceil(P.min_pts_rho_k * rho)))
    if n < min_pts or alpha.area < P.min_area:
        _reject(rej, task.gid, "too_few_points" if n < min_pts else "below_min_area", xy, alpha.area)
        return []
    flags: set[str] = set()
    # ---- holes
    alpha, n_holes_kept, n_holes_filled = handle_holes(alpha, r, task.hole_xy if task.hole_xy is not None else task.ext_xy, P.nodata_cell,
                                                       P.hole_min_area, P.hole_ground_frac,
                                                       P.hole_min_width, task.open_xyz, xyz,
                                                       P.hole_low_drop, P.hole_low_share, P.hole_min_depth)
    if n_holes_filled:
        flags.add("NO_RETURN_HOLE")
    # ---- planes / ridges / split
    model = detect_planes(xyz, task.roof_normal, task.roof_planarity, rho, P.plane_k, P.plane_eps,
                          P.plane_normal_deg, P.plane_min_pts, P.max_density_planes)
    model.adjacency = plane_adjacency(xyz, model, radius=max(2.0 * s95, 0.6))
    model.ridges = find_ridges(xyz, model, P.flat_slope_deg, radius=2 * s95)
    part = np.zeros(n, np.int64)
    nparts, rejected = 1, []
    if P.enable_step_split and len(model.planes) >= 2:
        eb = alpha.exterior

        def exterior_touch(idx):
            if len(idx) == 0:
                return False
            d = shapely.distance(shapely.points(xy[idx]), eb)
            return int((d <= 1.5 * r).sum()) >= 5

        part, nparts, rejected = split_by_steps(n, model, rho, P.split_step, P.split_step_frac,
                                                P.split_min_area, exterior_touch)
        if nparts > 1:
            unl = part < 0
            if unl.any():
                t = cKDTree(xy[~unl])
                _, j = t.query(xy[unl], k=1)
                part[unl] = part[~unl][j]
        else:
            part[:] = 0
    # split candidates from ridge azimuth changes (reported, not applied)
    n_cand = len(rejected)
    if len(model.ridges) >= 2:
        az = np.array([rd.azimuth_deg for rd in model.ridges])
        d = np.abs((az[:, None] - az[None, :] + 90) % 180 - 90)
        if (d >= P.split_ridge_deg).any():
            n_cand += 1
    # ---- regularize envelope
    ridge_dirs = [(rd.azimuth_deg, rd.length) for rd in model.ridges]
    reg = regularize(alpha, s, s95, r, P, ridge_dirs)
    if reg.polygon is None:
        _reject(rej, task.gid, "regularization_failed", xy, alpha.area)
        return []
    env = reg.polygon
    if reg.status == 1:
        flags.add("REG_FALLBACK")
    elif getattr(P, "reg_part_min_area", 0) > 0:
        # roof sections the shape model left out are joined back with their traced outline
        env2, added, nadd = keep_lost_parts(env, alpha, max(1.0, 3 * s), P.reg_part_min_width,
                                            P.reg_part_min_area, max(0.5, s95))
        if nadd:
            env = env2
            reg.rms, reg.max_dev = fit_stats(env, alpha)
            flags.add("REG_PARTIAL")
    flags.update(getattr(reg, "notes", []))
    if np.isfinite(reg.max_dev) and reg.max_dev > max(1.0, 3 * s):
        flags.add("REG_DEVIATION")
    # ---- Stage 6 compensation
    env_c, bracket_frac, _ = compensate_edges(env, xy, task.ext_xy, s, r, P.bracket_k)
    env_c = orient(env_c, 1.0)
    # ---- partition
    children = None
    if nparts > 1:
        children = partition_envelope(env_c, xy, part, s, P.split_min_area)
        if children is not None:
            children = straighten_cuts(children, reg.orientation_deg, s)
        if children is None:
            nparts = 1
            n_cand += 1
    split_method = "step_edge" if children else "none"
    if children is None:
        children = [env_c]
        part[:] = 0
    # degenerate sliver holes (assembly / compensation artefacts) never reach the output
    children = [drop_small_holes(c, P.hole_min_area) for c in children]
    # assign points to children by location (robust after partition)
    if len(children) > 1:
        owner = np.full(n, -1)
        for k, ch in enumerate(children):
            owner[shapely.contains_xy(ch, xy[:, 0], xy[:, 1]) & (owner < 0)] = k
        miss = owner < 0
        if miss.any():
            cent = np.array([[c.centroid.x, c.centroid.y] for c in children])
            d = np.array([shapely.distance(shapely.points(xy[miss]), c) for c in children])
            owner[miss] = d.argmin(0)
    else:
        owner = np.zeros(n, np.int64)
    out = []
    for k, ch in enumerate(children):
        sel = owner == k
        cx = xyz[sel]
        cflags = set(flags)
        if len(children) > 1:
            cflags.add("SPLIT_EXPERIMENTAL")
            party = _party_mask(ch, env_c, tol=0.05)
        else:
            party = None
        edges = classify_and_measure_edges(ch, cx, model.labels[sel], model.planes, task.wall_xyz,
                                           party, s, r, P)
        # ---- attributes
        idx_planes = sorted(set(int(v) for v in np.unique(model.labels[sel]) if v >= 0))
        ridges_c = [rd for rd in model.ridges if rd.planes[0] in idx_planes or rd.planes[1] in idx_planes]
        gring = ch.buffer(P.ground_ring).difference(ch) if task.ground_xyz.size else None
        gz = (task.ground_xyz[shapely.contains_xy(gring, task.ground_xyz[:, 0], task.ground_xyz[:, 1]), 2]
              if gring is not None else np.zeros(0))
        H = A.height_attrs(cx[:, 2], gz, task.dtm_level)
        nd_frac, nd_rad = A.nodata_stats(ch, cx[:, :2], P.nodata_cell)
        bsup = A.boundary_support(ch, cx[:, :2], r)
        vfrac = A.veg_contact(ch, task.veg_xy)
        c_cand = float(task.roof_is_cand[sel].mean()) if sel.any() else 0.0
        rho_c = sel.sum() / max(ch.area, 1e-6)
        eave_edges = [e for ring in edges for e in ring if e.cls == "eave" and np.isfinite(e.eave_z)]
        h_eave = float(np.median([e.eave_z for e in eave_edges])) if eave_edges else None
        slopes = [model.planes[i].slope_deg for i in idx_planes]
        areas = [model.planes[i].area for i in idx_planes]
        largest = model.planes[idx_planes[int(np.argmax(areas))]] if idx_planes else None
        az_main = None
        if largest is not None and largest.slope_deg >= P.flat_slope_deg:
            a = largest.aspect_vec
            az_main = float((90 - np.degrees(np.arctan2(a[1], a[0]))) % 360)  # compass azimuth
        h_ridge = None
        if ridges_c:
            h_ridge = float(max(ridges_c, key=lambda rd: rd.length).z)
        if rho_c < 1:
            cflags.add("PC_INSUFFICIENT")
        if rho_c < 5:
            cflags.add("LOW_DENSITY")
        if nd_frac > 0.06 or nd_rad > 0.5:
            cflags.add("NODATA_GAP")
        if task.tile_density > 0 and rho_c < 0.3 * task.tile_density:
            cflags.add("GLASS_SUSPECT")
        if task.gap_bridged:
            cflags.add("GAP_BRIDGED")
        if vfrac > 0.10:
            cflags.add("VEG_CONTACT")
        if c_cand > 0.20:
            cflags.add("FROM_CANDIDATE")
        if H["h_roof_70p"] is not None and H["h_roof_70p"] - H["h_ground"] < P.low_structure_h:
            cflags.add("LOW_STRUCTURE")
        if ch.area > 150 and n_cand > 0 and len(children) == 1:
            cflags.add("UNDERSEG_SUSPECT")
        if ch.area > P.large_building_area:
            cflags.add("LARGE_BUILDING")
        if task.touches_buffer:
            cflags.add("TILE_EDGE")
        rt = A.roof_type(model.planes, idx_planes, ridges_c, P.flat_slope_deg)
        out.append(dict(
            group_id=task.gid, child=k, n_children=len(children), geom_roof=ch, edges=edges,
            env_area=env_c.area,
            attrs=dict(
                area_roof=ch.area, perim_roof=ch.length,
                n_vertices=len(ch.exterior.coords) - 1 + sum(len(h.coords) - 1 for h in ch.interiors),
                n_holes=len(ch.interiors), compactness=A.compactness(ch) if hasattr(A, "compactness") else compactness(ch),
                orientation=round(reg.orientation_deg % 90, 2),
                reg_model=reg.model, reg_assembly=reg.assembly, reg_rms=reg.rms, reg_max=reg.max_dev,
                reg_status=reg.status, trace_method=tmethod, edge_bracketed_frac=bracket_frac,
                **H, h_eave=h_eave, h_ridge=h_ridge, n_planes=len(idx_planes), n_ridges=len(ridges_c),
                roof_type=rt,
                slope_mean=float(np.average(slopes, weights=areas)) if areas else None,
                azimuth_main=az_main,
                floors_est=A.floors_estimate(H["h_roof_70p"], H["h_ground"], P.storey_height, P.max_floors),
                pt_density=rho_c, n_pts_roof=int(sel.sum()), s95=s95, alpha_r=r,
                nodata_frac=nd_frac, nodata_radius=nd_rad, veg_contact_frac=vfrac, cand_frac=c_cand,
                split_method=split_method, n_split_candidates=n_cand, bnd_support=bsup,
            ),
            flags=cflags,
        ))
    return out


def _localize(task: GroupTask) -> tuple[GroupTask, np.ndarray]:
    """Shift a task to a local origin (precision of overlay / predicates)."""
    o = np.floor(task.roof_xyz[:, :2].min(axis=0))
    o3 = np.r_[o, 0.0]

    def sh3(a):
        return a - o3 if len(a) else a

    def sh2(a):
        return a - o if len(a) else a
    t = GroupTask(task.gid, sh3(task.roof_xyz), task.roof_normal, task.roof_planarity, task.roof_is_cand,
                  sh3(task.ground_xyz), sh2(task.ext_xy), sh3(task.wall_xyz), sh2(task.veg_xy),
                  task.s95_global, task.dtm_level, task.touches_buffer, task.gap_bridged, task.tile_density,
                  sh2(task.hole_xy) if task.hole_xy is not None else None,
                  sh3(task.open_xyz) if task.open_xyz is not None else None, task.sparse)
    return t, o


def default_workers() -> int:
    """Worker processes when `workers` is 0: one per core but one, at most 8. Every worker holds
    its own copy of the libraries and of the groups it works on, so on a machine with many cores
    "all cores" exhausted the memory (35 workers on a 0.25 km2 crop committed 50 GB). The result
    does not depend on the number of workers; set `workers` to use more."""
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def _run_group(args):
    task, P = args
    rej: list = []
    try:
        local, o = _localize(task)
        out = process_group(local, P, rej)
        for b in out:
            b["geom_roof"] = shapely.affinity.translate(b["geom_roof"], o[0], o[1])
        for r in rej:
            bx = r["bounds"]
            r["bounds"] = [bx[0] + o[0], bx[1] + o[1], bx[2] + o[0], bx[3] + o[1]]
            if "_ij" in r:
                r["_cells"] = _ij_keys(r.pop("_ij") + o.astype(np.int64))
        return out, None, rej
    except Exception as e:  # never lose a building silently
        import traceback
        rej = []
        _reject(rej, task.gid, "error", task.roof_xyz[:, :2])
        for r in rej:
            if "_ij" in r:
                r["_cells"] = _ij_keys(r.pop("_ij"))
        return [], f"{task.gid}: {e!r}\n{traceback.format_exc()}", rej


# =========================================================================
@dataclass
class TileResult:
    buildings: list[dict]
    meta: dict
    errors: list[str] = field(default_factory=list)
    aux: dict = field(default_factory=dict)      # working arrays for extract_tile (never serialised)


_OFF = 1 << 27


def _cell_keys(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 m cell of each point as one integer (same key in every window and tile)."""
    return ((np.floor(x).astype(np.int64) + _OFF) << 28) | (np.floor(y).astype(np.int64) + _OFF)


def _ij_keys(ij: np.ndarray) -> np.ndarray:
    """Cell keys from integer cell indices (n, 2)."""
    return ((ij[:, 0].astype(np.int64) + _OFF) << 28) | (ij[:, 1].astype(np.int64) + _OFF)


def _public(records: list[dict]) -> list[dict]:
    """Rejection records as they are written out: without the private working keys. A record of
    a rejected group gets the outline of the 1 m cells its points occupy (`wkt`), so the layer
    shows where the points are, not only their bounding box."""
    out = []
    for r in records:
        q = {k: v for k, v in r.items() if not k.startswith("_")}
        c = r.get("_cells")
        if c is not None and len(c) and not q.get("wkt"):
            x, y = _cell_xy(np.asarray(c))
            q["wkt"] = _wkt(shapely.union_all(shapely.box(x - 0.5, y - 0.5, x + 0.5, y + 0.5)))
        out.append(q)
    return out


def _wkt(g) -> str:
    return shapely.to_wkt(g, rounding_precision=3)


def _cell_xy(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ((keys >> 28) - _OFF + 0.5).astype(float), ((keys & ((1 << 28) - 1)) - _OFF + 0.5).astype(float)


def _as_geom(parts: list[Polygon]):
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def coverage_gaps(keys: np.ndarray, counts: np.ndarray, buildings: list[dict], rejected: list[dict],
                  elsewhere: np.ndarray, tile_id: str, min_pts: int, tol: float = 1.5,
                  min_cells: int = 10, causes: dict | None = None) -> tuple[list[dict], dict]:
    """Conservation check on the output (review R3-01): every 1 m cell that holds building
    returns must be explained by an exported roof (within `tol`), by a located rejection or by a
    roof another tile owns (within 2 m of its cells). Connected patches of unexplained cells of
    at least `min_cells` cells and 2 x min_pts points are returned as rejection records, so that
    building points without output are located for the reviewer instead of vanishing.

    A rejection explains only what it is about (review R4): a rejected group explains the cells
    that hold its own points and their neighbours, a removed object the area of its own outline
    (+1 m). An earlier version used the bounding box, which could explain unrelated returns that
    happened to lie inside the box of a long or L-shaped group. A patch is returned with its own
    outline (`wkt`: the union of its cells), not only its box, so that a reviewer sees its shape.

    causes: name -> per-cell point counts (aligned with `keys`) of returns the engine sets aside
    on purpose. A patch made mostly of one of them carries that name as its reason
    (`below_min_height`: building-class returns under the minimum height above ground, a slab or
    a deck; `steep_points_only`: returns on steep surfaces with no roof returns, a free-standing
    wall or a facade under a roof that gave no returns). Any other patch is `unaccounted_points`.
    Returns (records, statistics)."""
    stats = dict(cells=int(len(keys)), unexplained_cells=0, patches=0, patch_cells=0, patch_points=0)
    if not len(keys):
        return [], stats
    cx, cy = _cell_xy(keys)
    un = np.ones(len(keys), bool)
    if len(elsewhere):
        ex, ey = _cell_xy(elsewhere)
        d, _ = cKDTree(np.column_stack([ex, ey])).query(np.column_stack([cx, cy]), k=1, distance_upper_bound=2.3)
        un &= ~np.isfinite(d)

    def explain(geoms):
        if not un.any() or not geoms:
            return
        idx = np.flatnonzero(un)
        hit = shapely.STRtree(geoms).query(shapely.points(cx[idx], cy[idx]), predicate="within")
        un[idx[np.unique(hit[0])]] = False

    explain([b["geom_roof"].buffer(tol) for b in buildings])
    own = [r["_cells"] for r in rejected if r.get("_cells") is not None and len(r["_cells"])]
    if own and un.any():
        own = np.unique(np.concatenate(own))
        near = np.unique(np.concatenate([own + (dx << 28) + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)]))
        un &= ~np.isin(keys, near)
    shapes = []
    for r in rejected:
        if r.get("_cells") is not None:
            continue
        if r.get("wkt"):
            shapes.append(shapely.from_wkt(r["wkt"]).buffer(1.0))
        elif r.get("bounds"):
            shapes.append(box(*r["bounds"]).buffer(1.0))
    explain(shapes)
    stats["unexplained_cells"] = int(un.sum())
    if not un.any():
        return [], stats
    ux, uy, cnt = cx[un], cy[un], counts[un]
    ix, iy = (ux - ux.min()).astype(np.int64), (uy - uy.min()).astype(np.int64)
    img = np.zeros((int(iy.max()) + 1, int(ix.max()) + 1), bool)
    img[iy, ix] = True
    lab, n = ndimage.label(img, structure=np.ones((3, 3), bool))
    l = lab[iy, ix]
    ncell = np.bincount(l, minlength=n + 1)
    npts = np.bincount(l, weights=cnt, minlength=n + 1)
    csum = {name: np.bincount(l, weights=np.asarray(arr, float)[un], minlength=n + 1)
            for name, arr in (causes or {}).items()}
    out = []
    for k in np.flatnonzero((ncell >= min_cells) & (npts >= 2 * min_pts)):
        m = l == k
        reason = "unaccounted_points"
        for name, tot in csum.items():
            if tot[k] >= 0.5 * npts[k]:
                reason = name
                break
        shape = shapely.union_all([box(x - 0.5, y - 0.5, x + 0.5, y + 0.5) for x, y in zip(ux[m], uy[m])])
        out.append(dict(id=f"{tile_id}_gap{len(out):03d}", reason=reason, n_pts=int(npts[k]),
                        bounds=[float(ux[m].min() - 0.5), float(uy[m].min() - 0.5),
                                float(ux[m].max() + 0.5), float(uy[m].max() + 0.5)],
                        area=float(ncell[k]), wkt=_wkt(shape)))
        stats[f"patches_{reason}"] = stats.get(f"patches_{reason}", 0) + 1
    stats.update(patches=len(out), patch_cells=int(sum(r["area"] for r in out)),
                 patch_points=int(sum(r["n_pts"] for r in out)))
    return out, stats


def drop_contained(buildings: list[dict], share: float = 0.5) -> tuple[list[dict], list[dict]]:
    """Remove objects whose roof lies more than `share` inside a larger object's roof (holes
    respected). Returns the kept buildings and the removed ones."""
    if len(buildings) < 2:
        return buildings, []
    roofs = [b["geom_roof"] for b in buildings]
    tree = shapely.STRtree(roofs)
    drop = set()
    for i in sorted(range(len(roofs)), key=lambda k: roofs[k].area):
        gi = roofs[i]
        for j in tree.query(gi, predicate="intersects"):
            j = int(j)
            # equal areas (the same roof extracted twice): the later one goes
            if j == i or j in drop or roofs[j].area < gi.area or (roofs[j].area == gi.area and j > i):
                continue
            if gi.intersection(roofs[j]).area > share * gi.area:
                drop.add(i)
                # how much of the removed roof lay outside the one that replaces it: the rule is
                # "mostly inside", so up to half of it may not be a duplicate (review R4)
                try:
                    buildings[i]["_area_out"] = float(gi.difference(roofs[j]).area)
                except shapely.errors.GEOSException:
                    buildings[i]["_area_out"] = float(gi.area)
                break
    return [b for k, b in enumerate(buildings) if k not in drop], [buildings[i] for i in sorted(drop)]


_WEAK = ("GLASS_SUSPECT", "PC_INSUFFICIENT", "LOW_DENSITY")


def resolve_overlaps(buildings: list[dict], min_area: float,
                     min_overlap: float = 0.05) -> tuple[list[dict], list[dict], dict]:
    """Make the output a planar partition: where two objects still overlap partially (regularised
    outlines of neighbours, sparse / glass objects against a greenhouse), the overlap is cut from
    the object with the weaker evidence (sparse or glass-suspect first, else the smaller roof).
    Applied to roof outlines and wall footprints.

    Nothing outside the overlap is deleted (review R3-02: an earlier version kept only the
    largest remaining piece of a roof crossed by a stronger one). Every remaining roof part of
    at least `min_area` stays: the largest keeps the object's id, the others become objects of
    their own (new child index, same attributes, which describe the object before clipping).
    Parts under `min_area` are removed and listed; slivers under 1 m2 are counted.
    Returns (kept, rejection records, statistics); clipped objects carry OVERLAP_CLIPPED."""
    stats = dict(clipped=0, parts_added=0, removed=0, removed_area=0.0, slivers=0, sliver_area=0.0)
    if len(buildings) < 2:
        return buildings, [], stats

    def rank(b):
        return (-sum(f in b["flags"] for f in _WEAK), b["geom_roof"].area)

    def ident(b):
        return b.get("bid") or f"{b['group_id']}_{b['child']:02d}"

    records: list[dict] = []
    dead: set[int] = set()
    clipped: set[int] = set()
    for key in ("geom_roof", "geom_wall"):
        geoms = [b.get(key) for b in buildings]
        if any(g is None for g in geoms):
            continue
        ii, jj = shapely.STRtree(geoms).query(geoms, predicate="intersects")
        for i, j in zip(ii.tolist(), jj.tolist()):
            if i >= j or i in dead or j in dead:
                continue
            try:
                if buildings[i][key].intersection(buildings[j][key]).area <= min_overlap:
                    continue
                lo, wi = (i, j) if rank(buildings[i]) < rank(buildings[j]) else (j, i)
                rest = buildings[lo][key].difference(buildings[wi][key])
                if not rest.is_valid:
                    rest = shapely.make_valid(rest)
            except shapely.errors.GEOSException:
                continue
            parts = sorted(polygons_of(rest), key=lambda q: -q.area)
            floor = min_area if key == "geom_roof" else 1.0
            keep = [q for q in parts if q.area >= floor]
            if not keep:                          # nothing of the weaker object is left
                dead.add(lo)
                records.append(_drop_record(buildings[lo], "overlap_removed", 0.0))
                stats["removed"] += 1
                stats["removed_area"] += float(buildings[lo]["geom_roof"].area)
                continue
            for q in parts:
                if q.area >= floor:
                    continue
                if q.area >= 1.0:
                    x0, y0, x1, y1 = q.bounds
                    records.append(dict(id=ident(buildings[lo]), reason="overlap_part_below_min_area", n_pts=0,
                                        bounds=[x0, y0, x1, y1], area=float(q.area), area_out=float(q.area),
                                        wkt=_wkt(q)))
                    stats["removed"] += 1
                    stats["removed_area"] += float(q.area)
                elif key == "geom_roof":
                    stats["slivers"] += 1
                    stats["sliver_area"] += float(q.area)
            buildings[lo][key] = _as_geom(keep)
            clipped.add(lo)
    nextc: dict[str, int] = {}
    for b in buildings:
        nextc[b["group_id"]] = max(nextc.get(b["group_id"], -1), int(b["child"]))
    out = []
    for k, b in enumerate(buildings):
        if k in dead:
            continue
        if k not in clipped:
            out.append(b)
            continue
        stats["clipped"] += 1
        b["flags"].add("OVERLAP_CLIPPED")
        wall = b.get("geom_wall")
        roofs = sorted(polygons_of(b["geom_roof"]), key=lambda q: -q.area)
        for n, q in enumerate(roofs):
            w = None
            if wall is not None:                  # a clipped roof bounds its own wall
                try:
                    ws = [x for x in polygons_of(wall.intersection(q.buffer(0.01, join_style="mitre")))
                          if x.area >= 1.0]
                    w = _as_geom(ws) if ws else None
                except shapely.errors.GEOSException:
                    w = None
            c = b if n == 0 else dict(b, attrs=dict(b["attrs"]), flags=set(b["flags"]))
            if n:
                nextc[b["group_id"]] += 1
                c["child"] = nextc[b["group_id"]]
                if "bid" in c:
                    c["bid"] = f"{c['group_id']}_{c['child']:02d}"
                stats["parts_added"] += 1
            c["geom_roof"] = q
            if wall is not None:
                if w is None:                     # no wall left under this part: the roof stands in
                    w = q
                    c["flags"].add("WALL_FALLBACK")
                c["geom_wall"] = w
            out.append(c)
    return out, records, stats


def _recount_children(buildings: list[dict]):
    """n_children = number of exported objects that come from the same point group, counted on
    the final list: pieces added by an overlap cut and objects removed since the split are
    taken into account (review R4-04: two pieces of one group both said 1)."""
    n: dict[str, int] = {}
    for b in buildings:
        n[b["group_id"]] = n.get(b["group_id"], 0) + 1
    for b in buildings:
        b["n_children"] = n[b["group_id"]]


def _final_geometry_attrs(b: dict):
    """Geometry attributes from the final (exported) geometries, after every mutation (R2-10)."""
    g, at = b["geom_roof"], b["attrs"]
    ps = polygons_of(g)
    at["area_roof"] = g.area
    at["perim_roof"] = g.length
    at["n_vertices"] = int(sum(len(q.exterior.coords) - 1 + sum(len(h.coords) - 1 for h in q.interiors)
                               for q in ps))
    at["n_holes"] = int(sum(len(q.interiors) for q in ps))
    at["compactness"] = compactness(g)
    at["area_wall"] = b["geom_wall"].area


def _drop_record(b: dict, reason: str, area_out: float | None = None) -> dict:
    """Record of a removed object: its outline (`wkt`) and `area_out`, the part of its area that
    lay outside the roof it was removed in favour of (0 = fully inside)."""
    x0, y0, x1, y1 = b["geom_roof"].bounds
    if area_out is None:
        area_out = b.get("_area_out")
    return dict(id=b.get("bid") or f"{b['group_id']}_{b['child']:02d}", reason=reason,
                n_pts=int(b["attrs"].get("n_pts_roof", 0)), bounds=[x0, y0, x1, y1],
                area=float(b["geom_roof"].area), area_out=None if area_out is None else float(area_out),
                wkt=_wkt(b["geom_roof"]))


def _grow_cells(mask: np.ndarray, steps: int) -> np.ndarray:
    """`mask` grown by `steps` cells: what ndimage.binary_dilation(mask, iterations=steps) gives
    with its default cross-shaped element, i.e. every cell at a city-block distance of `steps`
    or less from a cell of the mask. One distance transform instead of `steps` passes."""
    if steps <= 0 or not mask.any():
        return mask.copy()
    return ndimage.distance_transform_cdt(~mask, metric="taxicab") <= steps


class _NearPoints:
    """The points of a context pool (ground, vegetation, walls...) near each building group.

    A group asks for the points within a radius of the centre of its bounding box. Searching a
    whole tile for that means indexing tens of millions of points of which most are near no
    building. Here the cells any group can reach are marked first (`reach`), each pool is cut
    down to the points in those cells, and only they are indexed. The points come back in the
    order of the pool, so the result does not depend on how the index is built."""

    CELL = 2.0

    def __init__(self, groups, pad: float, bounds):
        self.x0, self.y0 = float(bounds[0]), float(bounds[1])
        self.ncol = max(1, int(np.ceil((bounds[2] - bounds[0]) / self.CELL)) + 1)
        self.nrow = max(1, int(np.ceil((bounds[3] - bounds[1]) / self.CELL)) + 1)
        self.reach = np.zeros((self.nrow, self.ncol), bool)
        for _gnum, _gi, bb, _touches in groups:
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            rad = np.hypot(bb[2] - bb[0], bb[3] - bb[1]) / 2 + pad
            c0, c1 = self._col(cx - rad), self._col(cx + rad)
            r0, r1 = self._row(cy - rad), self._row(cy + rad)
            self.reach[r0:r1 + 1, c0:c1 + 1] = True

    def _col(self, x) -> int:
        return int(min(self.ncol - 1, max(0, np.floor((x - self.x0) / self.CELL))))

    def _row(self, y) -> int:
        return int(min(self.nrow - 1, max(0, np.floor((y - self.y0) / self.CELL))))

    def index(self, arr):
        """(positions in `arr` of its points in reach, tree over them); None for an empty pool."""
        if not len(arr):
            return None
        c = np.clip(((arr[:, 0] - self.x0) / self.CELL).astype(np.int64), 0, self.ncol - 1)
        r = np.clip(((arr[:, 1] - self.y0) / self.CELL).astype(np.int64), 0, self.nrow - 1)
        keep = np.flatnonzero(self.reach[r, c])
        if not len(keep):
            return None
        return keep, cKDTree(arr[keep, :2], balanced_tree=False, compact_nodes=False)


def extract(pc: PointCloud, scheme: str = "asprs", params: Params | None = None,
            core: tuple[float, float, float, float] | None = None, tile_id: str = "T",
            log=print, window: tuple[float, float, float, float] | None = None,
            defer_open: bool = False, focus=None, regional=None,
            cluster_only: bool = False, coverage=None) -> TileResult:
    """Run the full pipeline on one point cloud (tile + buffer).

    core: buildings whose representative point falls inside are kept (ownership).
    window: the box the cloud was read with (default: its bounds). A group within one linking
        distance of a window edge is *open*: the roof may continue in data that was not read.
        The distance is the group's own clustering distance (at least 1 m), so a sparse roof
        whose last returns lie metres inside the window is open too (review R3-01).
    defer_open: open groups are not processed but listed in meta["open_groups"] (see extract_tile,
        which completes them in a grown window so that a mosaic holds every roof exactly once).
    focus: (n, 2) seed points; only the groups holding a seed are considered.
    regional: (table, source) of regional overhangs to use instead of this cloud's own.
    cluster_only: stop after clustering and return meta["groups"] for the focus groups.
    coverage: polygon of the area for which data exist (union of the source tiles). A roof
        within one linking distance of its boundary, or of the bounds of the cloud, is flagged
        TILE_EDGE: it may be cut by the end of the data."""
    P = params or Params()
    S = CLASS_SCHEMES[scheme]
    t0 = time.perf_counter()
    timings = {}
    cls = pc.cls
    xmin, ymin, xmax, ymax = pc.bounds()
    is_g = np.isin(cls, S["ground"])
    is_b = np.isin(cls, S["building"])
    is_c = np.isin(cls, S["candidate"]) if S["candidate"] else np.zeros(len(pc), bool)
    # ---- DTM / HAG
    ground_ok = int(is_g.sum()) >= getattr(P, "min_ground_pts", 100)
    dtm = build_dtm(pc.x[is_g], pc.y[is_g], pc.z[is_g], (xmin, ymin, xmax, ymax), P.dtm_cell,
                    fallback_z=float(np.percentile(pc.z, 2)))
    hag = pc.z - dtm.sample(pc.x, pc.y)
    if not ground_ok:
        # no usable ground (review C02): keep every building point, report heights as unknown
        log(f"[{tile_id}] WARNING: only {int(is_g.sum())} ground points -> heights unknown (GROUND_UNSUPPORTED)")
        hag = np.full(len(pc), np.inf)
    timings["dtm"] = time.perf_counter() - t0
    log(f"[{tile_id}] {len(pc):,} pts, ground {is_g.sum():,}, building {is_b.sum():,}, candidate {is_c.sum():,}")
    # ---- building pool + cleaning
    pool = (is_b | is_c) & (hag >= P.min_hag)
    pidx = np.flatnonzero(pool)
    pxyz = np.column_stack([pc.x[pidx], pc.y[pidx], pc.z[pidx]])
    out_mask = statistical_outliers(pxyz, P.sor_k, P.sor_nsigma, getattr(P, "sor_local_ratio", 3.0))
    pidx, pxyz = pidx[~out_mask], pxyz[~out_mask]
    F = pca_features(pxyz, P.normal_k)
    wall_role = F["slope_deg"] > P.wall_slope_deg
    is_cand = is_c[pidx]
    timings["features"] = time.perf_counter() - t0
    # vegetation contamination: low planarity + not last return
    # vegetation contamination: low planarity + not last return, and only where
    # real vegetation is adjacent (glass roofs also give non-last, noisy returns)
    last = pc.return_number[pidx] >= pc.number_of_returns[pidx]
    vegc = (F["planarity"] < P.veg_planarity) & (~last) & (~wall_role)
    vmask0 = np.isin(cls, S["vegetation"]) & (hag > 1.5)
    if S["unclassified"]:
        vmask0 |= np.isin(cls, S["unclassified"]) & (hag > 1.5) & (pc.number_of_returns > 1)
    if vegc.any():
        if vmask0.any():
            vt = cKDTree(np.column_stack([pc.x[vmask0], pc.y[vmask0]]))
            d, _ = vt.query(pxyz[vegc, :2], k=1, distance_upper_bound=1.5)
            vi = np.flatnonzero(vegc)
            vegc[vi[~np.isfinite(d)]] = False
        else:
            vegc[:] = False
    roof_role = ~wall_role & ~vegc
    _, s95 = spacing_stats(pxyz[roof_role & ~is_cand, :2] if (roof_role & ~is_cand).sum() > 10 else pxyz[:, :2])
    s95 = max(s95, 0.05)
    log(f"[{tile_id}] roof-role {roof_role.sum():,}, wall-role {wall_role.sum():,}, veg-contam {vegc.sum():,}, s95={s95:.3f} m")
    # ---- clustering (candidate-class promotion first)
    grid = Grid(xmin, ymin, xmax, ymax, cell=float(np.clip(s95 / 2, 0.1, 0.5)))
    eps = P.cluster_eps_k * s95
    rr = np.flatnonzero(roof_role)
    if is_cand[rr].any():
        c_cand = rr[is_cand[rr]]
        lab_cand = grid_cluster(pxyz[c_cand, 0], pxyz[c_cand, 1], eps, grid)
        keep_cand = np.zeros(len(c_cand), bool)
        for l in np.unique(lab_cand):
            m = lab_cand == l
            area = m.sum() * 1.0 / max(1.0 / s95 ** 2, 1e-6)
            if (m.sum() >= P.min_pts and
                    (F["planarity"][c_cand[m]] > 0.5).mean() >= P.cand_planar_frac and
                    m.sum() * s95 ** 2 >= P.cand_min_area and
                    np.percentile(hag[pidx[c_cand[m]]], 70) >= P.cand_min_h70):
                keep_cand[m] = True
        drop = c_cand[~keep_cand]
        roof_role[drop] = False
        rr = np.flatnonzero(roof_role)
    lab = grid_cluster(pxyz[rr, 0], pxyz[rr, 1], eps, grid)
    lab = relabel(lab)
    # ground for bridging test
    gxy = np.column_stack([pc.x[is_g], pc.y[is_g]])
    bridge = max(P.gap_bridge_min, P.gap_bridge_k / max(1.0 / s95 ** 2, 1e-6) ** 0.5)
    lab, merged = bridge_gaps(pxyz[rr, 0], pxyz[rr, 1], np.where(np.isfinite(hag[pidx[rr]]), hag[pidx[rr]], 0.0),
                              lab, eps, bridge, P.gap_bridge_dh, grid, gxy[:, 0], gxy[:, 1],
                              getattr(P, "gap_ground_min_cells", 3))
    was_bridged = np.isin(lab, list(merged)) if merged else np.zeros(len(lab), bool)
    lab = relabel(lab)
    merged = set(np.unique(lab[was_bridged]).tolist()) - {-1}     # ids after relabelling (R2-14)
    # second pass (review C01): building points left unclustered because their spacing is much
    # coarser than the tile's are clustered again with their own spacing
    sparse_px = np.zeros(len(pxyz), bool)
    n_sparse_split = 0
    link_sparse = 0.0                # linking distance of the sparse pass (0 = not run)
    if getattr(P, "sparse_second_pass", True) and len(lab):
        sizes = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.zeros(1, int)
        loose = (lab < 0) | (sizes[np.maximum(lab, 0)] < P.min_pts)
        li = np.flatnonzero(loose)
        if len(li) >= P.min_pts:
            _, s95s = spacing_stats(pxyz[rr[li], :2])
            if s95s > 1.5 * s95:
                g2 = Grid(xmin, ymin, xmax, ymax, cell=float(np.clip(s95s / 2, 0.1, 1.0)))
                eps2 = min(P.cluster_eps_k * s95s, 5.0)
                lab2 = grid_cluster(pxyz[rr[li], 0], pxyz[rr[li], 1], eps2, g2)
                # the coarse links must not cross a ground-sampled alley (R2-07)
                lab2, n_sparse_split = split_by_ground(pxyz[rr[li], 0], pxyz[rr[li], 1], lab2, eps2, g2,
                                                       gxy[:, 0], gxy[:, 1], P.min_pts)
                link_sparse = eps2 + g2.cell
                base = int(lab.max()) + 1 if (lab >= 0).any() else 0
                for l2 in np.unique(lab2[lab2 >= 0]):
                    m2 = lab2 == l2
                    if m2.sum() >= P.min_pts:
                        lab[li[m2]] = base + int(l2)
                        sparse_px[rr[li[m2]]] = True
    timings["cluster"] = time.perf_counter() - t0
    # ---- context pools
    low = (~is_b) & (hag < 0.5)
    ext_mask = is_g | low
    ext_xy = np.column_stack([pc.x[ext_mask], pc.y[ext_mask]])
    veg_mask = np.isin(cls, S["vegetation"]) & (hag > 1.5)
    if S["unclassified"]:
        veg_mask |= np.isin(cls, S["unclassified"]) & (hag > 1.5) & (pc.number_of_returns > 1)
    veg_xy = np.column_stack([pc.x[veg_mask], pc.y[veg_mask]])
    # courtyard evidence: open sky seen by a pulse's FIRST return -- ground / low points
    # or tree canopy. Under glass roofs the first return is the glass, so floor and
    # plants are only reached by later returns and do not count.
    hole_mask = (ext_mask | veg_mask) & (pc.return_number == 1)
    hole_xy = np.column_stack([pc.x[hole_mask], pc.y[hole_mask]])
    # deep-void evidence: any non-building first return, whatever its class (dense
    # centres leave courtyard floors unclassified) -- judged by depth below the roof rim
    open_mask = ~np.isin(cls, list(S["building"]) + list(S["candidate"])) & (pc.return_number == 1)
    open_xyz = np.column_stack([pc.x[open_mask], pc.y[open_mask], pc.z[open_mask]])
    # wall pool: steep building points + steep wall_extra points near buildings
    wall_xyz = pxyz[wall_role]
    if S["wall_extra"]:
        occ = grid.mask(pxyz[rr, 0], pxyz[rr, 1])
        near = _grow_cells(occ, int(np.ceil(2.0 / grid.cell)))
        cand = np.isin(cls, S["wall_extra"]) & (hag > 0.3)
        ci = np.flatnonzero(cand)
        if len(ci):
            r_, c_ = grid.rc(pc.x[ci], pc.y[ci])
            ci = ci[near[r_, c_]]
        if len(ci) >= 10:
            wx = np.column_stack([pc.x[ci], pc.y[ci], pc.z[ci]])
            Fw = pca_features(wx, P.normal_k)
            wall_xyz = np.vstack([wall_xyz, wx[Fw["slope_deg"] > P.wall_slope_deg]])
    gxyz = np.column_stack([pc.x[is_g], pc.y[is_g], pc.z[is_g]])
    timings["context"] = time.perf_counter() - t0
    # tile density (median over clusters) for GLASS_SUSPECT
    nlab = int(lab.max()) + 1 if len(lab) else 0
    occ_cells = {}
    tasks = []
    core_poly = box(*core) if core else None
    extent = box(xmin, ymin, xmax, ymax)
    order = np.argsort(lab, kind="stable")
    ls = lab[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]) if len(ls) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(ls)] if len(ls) else np.zeros(0, int)
    dens = []
    groups = []
    # every building point that does not reach a building is accounted for (review C01, R2-05):
    # clusters under min_pts are counted; every larger group that gives no building is listed
    # with its reason and bounds in rejected_groups
    rejected = {"unclustered_points": 0, "too_few_points": [0, 0], "too_small": [0, 0]}
    rejected_groups: list[dict] = []
    win = tuple(float(v) for v in window) if window is not None else (xmin, ymin, xmax, ymax)
    # a roof continues beyond a boundary if one of its points lies within one linking distance of
    # it: the clustering (or gap-bridging) distance of its own pass, plus one grid cell
    link_dense = max(1.0, eps, bridge) + grid.cell
    link_sparse = max(link_dense, link_sparse)
    cov_edge = coverage.boundary if coverage is not None and not coverage.is_empty else None
    wanted = None
    if focus is not None:
        wanted = {}
        okl = np.flatnonzero(lab >= 0)
        fxy = np.asarray(focus, float).reshape(-1, 2)
        if len(okl) and len(fxy):
            d_, j_ = cKDTree(pxyz[rr[okl], :2]).query(fxy, k=1)
            fl = np.where(d_ <= 2.0, lab[okl[j_]], -1)
            fo = np.argsort(fl, kind="stable")
            fs = fl[fo]
            cut = np.flatnonzero(np.r_[True, fs[1:] != fs[:-1]])
            for a_, b_ in zip(cut, np.r_[cut[1:], len(fs)]):
                if fs[a_] >= 0:
                    wanted[int(fs[a_])] = fo[a_:b_]
    open_groups, ginfo = [], []
    open_seeds, reopen, elsewhere, cell_parts = [], [], [], []
    in_box = (lambda x, y: (x >= core[0]) & (x < core[2]) & (y >= core[1]) & (y < core[3])) if core else None
    for a, b in zip(starts, ends):
        if ls[a] < 0:
            if wanted is None:
                rejected["unclustered_points"] += int(b - a)
            continue
        gi = rr[order[a:b]]
        if len(gi) < P.min_pts:
            if wanted is None:
                rejected["too_few_points"][0] += 1
                rejected["too_few_points"][1] += int(len(gi))
            continue
        gx, gy = pxyz[gi, 0], pxyz[gi, 1]
        bb = (gx.min(), gy.min(), gx.max(), gy.max())
        cells = len(np.unique(((gx - xmin) // 1).astype(np.int64) * 10_000_000 + ((gy - ymin) // 1).astype(np.int64)))
        dens.append(len(gi) / max(cells, 1))
        inc = in_box(gx, gy) if in_box is not None else np.ones(len(gi), bool)
        if wanted is None and inc.any():           # cells to be explained by the output (coverage check)
            cell_parts.append(_cell_keys(gx[inc], gy[inc]))
        if wanted is not None and int(ls[a]) not in wanted:
            continue
        # ownership by the point closest to the median (representative)
        cx, cy = np.median(gx), np.median(gy)
        j = np.argmin((gx - cx) ** 2 + (gy - cy) ** 2)
        link = link_sparse if sparse_px[gi].any() else link_dense
        is_open = (bb[0] - win[0] < link or bb[1] - win[1] < link or win[2] - bb[2] < link or win[3] - bb[3] < link)
        gseeds = wanted.get(int(ls[a])) if wanted is not None else None
        owned = core is None or (core[0] <= gx[j] < core[2] and core[1] <= gy[j] < core[3])
        if cluster_only:
            ginfo.append(dict(seeds=gseeds if gseeds is not None else np.zeros(0, np.int64),
                              bbox=[float(v) for v in bb], n=int(len(gi)), open=bool(is_open),
                              rep=[float(gx[j]), float(gy[j])],
                              cells=np.unique(_cell_keys(gx[inc], gy[inc]))))
            continue
        if defer_open and is_open:
            in_core = bool(inc.any())
            open_groups.append(dict(seed=[float(gx[j]), float(gy[j])], bbox=[float(v) for v in bb],
                                    n=int(len(gi)), in_core=in_core))
            if gseeds is not None:                 # a completed roof that is open again in its window
                reopen.append(dict(bbox=[float(v) for v in bb], seeds=gseeds))
            # every part of this roof inside the core is followed (review R3-01: with one seed per
            # roof, a part that clusters apart in another window was owned by nobody): one seed
            # per 0.5 m cell of its core points
            sx, sy = gx[inc], gy[inc]
            _, first = np.unique((np.floor(sx * 2).astype(np.int64) << 32) ^ (np.floor(sy * 2).astype(np.int64)
                                                                             & 0xFFFFFFFF), return_index=True)
            open_seeds.append(np.column_stack([sx[first], sy[first]]))
            continue
        # half-open ownership [x0, x1) x [y0, y1): a point on a shared tile edge belongs to
        # exactly one tile of a mosaic
        if not owned:
            if inc.any():
                elsewhere.append(np.unique(_cell_keys(gx[inc], gy[inc])))
            continue
        if (bb[2] - bb[0]) * (bb[3] - bb[1]) < P.min_area * 0.5:
            rejected["too_small"][0] += 1
            rejected["too_small"][1] += int(len(gi))
            rejected_groups.append(dict(id=f"{tile_id}_{int(ls[a]):05d}", reason="too_small", n_pts=int(len(gi)),
                                        bounds=[float(v) for v in bb], area=float((bb[2] - bb[0]) * (bb[3] - bb[1])),
                                        _cells=np.unique(_cell_keys(gx, gy))))
            continue
        # cut by the end of the data? (bounds of the cloud, or boundary of the declared coverage)
        at_edge = (bb[0] - xmin < link or bb[1] - ymin < link or xmax - bb[2] < link or ymax - bb[3] < link)
        if not at_edge and cov_edge is not None and box(*bb).distance(cov_edge) < link:
            at_edge = bool(shapely.dwithin(shapely.points(gx, gy), cov_edge, link).any())
        groups.append((int(ls[a]), gi, bb, at_edge))
    aux = dict(open_seeds=open_seeds, reopen=reopen,
               elsewhere=np.unique(np.concatenate(elsewhere)) if elsewhere else np.zeros(0, np.int64))
    if cluster_only:
        return TileResult([], dict(tile_id=tile_id, groups=ginfo, s95=s95, window=win, n_bridged=len(merged)), [],
                          aux)
    # cells to be explained by the output (conservation check): every building-class return in the
    # core, clustered or not, plus the points of every group (promoted candidates included).
    # Returns the engine sets aside on purpose are counted per cell, to name the cause of a patch.
    if wanted is None:
        bsel = is_b.copy()
        if in_box is not None:
            bsel &= in_box(pc.x, pc.y)
        bk = _cell_keys(pc.x[bsel], pc.y[bsel])
        keys_all = np.concatenate([bk] + cell_parts) if cell_parts else bk
        uk, inv = np.unique(keys_all, return_inverse=True)
        cnt_b = np.bincount(inv[:len(bk)], minlength=len(uk))
        steep_pt = np.zeros(len(pc), bool)
        steep_pt[pidx[wall_role]] = True
        aux["core_cells"] = uk
        aux["core_counts"] = np.maximum(cnt_b, np.bincount(inv[len(bk):], minlength=len(uk)))
        aux["causes"] = dict(
            below_min_height=np.bincount(inv[:len(bk)], weights=(hag[bsel] < P.min_hag), minlength=len(uk)),
            steep_points_only=np.bincount(inv[:len(bk)], weights=steep_pt[bsel], minlength=len(uk)))
    else:
        aux["core_cells"], aux["core_counts"], aux["causes"] = np.zeros(0, np.int64), np.zeros(0, np.int64), {}
    del cell_parts
    tile_density = float(np.median(dens)) if dens else 0.0

    # the pools are indexed now that the groups are known: only the points a group can ask for
    near = _NearPoints(groups, max(P.ground_ring + 2, 4.0), (xmin, ymin, xmax, ymax))
    # The wall pool keeps a plain tree over all its points, and its points keep the order that
    # tree returns them in: the offset of an edge is measured from a sample of its wall points
    # (refine.classify_and_measure_edges), and which points are sampled depends on their order.
    # The pool is small, so nothing is lost.
    trees = dict(ext=near.index(ext_xy), hole=near.index(hole_xy), open=near.index(open_xyz),
                 veg=near.index(veg_xy), ground=near.index(gxyz),
                 wall=(None, cKDTree(wall_xyz[:, :2])) if len(wall_xyz) else None)
    timings["context_index"] = time.perf_counter() - t0

    def near_pts(tree, arr, bb, pad):
        if tree is None:
            return arr[:0]
        keep, kd = tree
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        rad = np.hypot(bb[2] - bb[0], bb[3] - bb[1]) / 2 + pad
        idx = kd.query_ball_point([cx, cy], rad)
        return arr[idx] if keep is None else arr[np.sort(keep[idx])]

    for gnum, gi, bb, touches in groups:
        tasks.append(GroupTask(
            gid=f"{tile_id}_{gnum:05d}", roof_xyz=pxyz[gi], roof_normal=F["normal"][gi],
            roof_planarity=F["planarity"][gi], roof_is_cand=is_cand[gi],
            ground_xyz=near_pts(trees["ground"], gxyz, bb, P.ground_ring + 2),
            ext_xy=near_pts(trees["ext"], ext_xy, bb, 4.0),
            hole_xy=near_pts(trees["hole"], hole_xy, bb, 1.0),
            open_xyz=near_pts(trees["open"], open_xyz, bb, 1.0),
            wall_xyz=near_pts(trees["wall"], wall_xyz, bb, 3.0),
            veg_xy=near_pts(trees["veg"], veg_xy, bb, 2.0),
            s95_global=s95, dtm_level=float(np.median(dtm.sample(pxyz[gi, 0], pxyz[gi, 1]))),
            touches_buffer=bool(touches), gap_bridged=gnum in merged, tile_density=tile_density,
            sparse=bool(sparse_px[gi].any())))
    log(f"[{tile_id}] {len(tasks)} building groups -> regularization")
    # ---- per-group processing (parallel)
    buildings, errors = [], []
    workers = P.workers or default_workers()
    if workers > 1 and len(tasks) > 8:
        # big groups first for load balance
        tasks.sort(key=lambda t: -len(t.roof_xyz))
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for res, err, rj in ex.map(_run_group, [(t, P) for t in tasks], chunksize=1):
                buildings += res
                rejected_groups += rj
                if err:
                    errors.append(err)
    else:
        for t in tasks:
            res, err, rj = _run_group((t, P))
            buildings += res
            rejected_groups += rj
            if err:
                errors.append(err)
    timings["groups"] = time.perf_counter() - t0
    # ---- overlap resolution: an object whose roof lies mostly inside a larger object's roof is not
    # a building of its own (typically sparse leftover points on a large roof picked up by the
    # second clustering pass). Holes are respected, so a building standing in a courtyard stays.
    buildings, dropped = drop_contained(buildings)
    rejected["contained_in_larger"] = [len(dropped), float(sum(b["geom_roof"].area for b in dropped))]
    rejected_groups += [_drop_record(b, "contained_in_larger") for b in dropped]
    # ---- Stage 7 tile-level: regional overhangs + wall footprints
    table, source = regional if regional is not None else regional_offsets([b["edges"] for b in buildings], P)
    d0, d1 = pc.date_range()
    # heights are in the vertical datum of the input. It is not read from the file: the label is
    # the `z_datum` parameter, else "unknown"
    z_datum = getattr(P, "z_datum", "") or "unknown"
    for i, b in enumerate(buildings):
        try:
            wall, wflags, wstats = build_wall(b["geom_roof"], b["edges"], table, source, P)
        except Exception as ex:          # one building must never lose the tile: fall back, flag, log
            wall, wflags, wstats = b["geom_roof"], ["WALL_FALLBACK"], {}
            errors.append(f"wall {b['group_id']}_{b['child']:02d}: {type(ex).__name__}: {ex}"[:300])
        wall = drop_small_holes(wall, P.hole_min_area)
        b["geom_wall"] = wall
        # the roof outline is final once the wall is built from its edges: close slits now
        try:
            b["geom_roof"] = drop_small_holes(close_slits(b["geom_roof"], getattr(P, "min_notch_width", 0.0)),
                                              P.hole_min_area)
        except Exception as ex:          # keep the roof as regularised
            errors.append(f"roof slits {b['group_id']}_{b['child']:02d}: {type(ex).__name__}: {ex}"[:300])
        b["flags"] |= set(wflags)
        b["attrs"].update(wstats)
    # ---- planar partition: partial overlaps between neighbours are clipped (roofs and walls)
    buildings, recs, ostats = resolve_overlaps(buildings, P.min_area)
    rejected["overlap_removed"] = [ostats["removed"], ostats["removed_area"]]
    rejected["overlap_slivers"] = [ostats["slivers"], ostats["sliver_area"]]
    rejected_groups += recs
    _recount_children(buildings)
    for i, b in enumerate(buildings):
        at = b["attrs"]
        _final_geometry_attrs(b)
        at["n_pts_wall"] = int(sum(e.n_wall for ring in b["edges"] for e in ring))
        A.finalize_heights(at, ground_ok, z_datum, P)
        if not ground_ok:
            b["flags"].add("GROUND_UNSUPPORTED")
        A.finalize_confidence(at, b["flags"])
        at["pc_source"] = S["name"]
        at["class_scheme"] = scheme
        at["pc_date_min"], at["pc_date_max"] = d0, d1
        at["mode"] = "blind"
        b["bid"] = f"{b['group_id']}_{b['child']:02d}"
    timings["walls"] = time.perf_counter() - t0
    cov_stats = None
    if wanted is None and not defer_open:           # a tile of a mosaic is checked by extract_tile
        gaps, cov_stats = coverage_gaps(aux["core_cells"], aux["core_counts"], buildings, rejected_groups,
                                        aux["elsewhere"], tile_id, P.min_pts, causes=aux["causes"],
                                        min_cells=getattr(P, "gap_min_cells", 10))
        rejected_groups += gaps
    aux["rejected_private"] = rejected_groups
    meta = dict(tile_id=tile_id, n_points=len(pc), n_building_points=int(is_b.sum()),
                n_ground_points=int(is_g.sum()), s95=s95, scheme=scheme, timings=timings,
                n_groups=len(tasks), n_buildings=len(buildings), overhang_table=table,
                overhang_source=source, tile_density=tile_density, errors=len(errors),
                core=core, window=win, params=asdict(P), ground_supported=ground_ok, rejected=rejected,
                rejected_groups=_public(rejected_groups), open_groups=open_groups, n_sparse_split=n_sparse_split,
                z_datum=z_datum, z_datum_source="parameter" if getattr(P, "z_datum", "") else "not given",
                n_sparse_groups=int(sum(t.sparse for t in tasks)), provenance=provenance(P),
                focus_found=None if wanted is None else len(wanted), coverage=cov_stats)
    log(f"[{tile_id}] {len(buildings)} buildings in {timings['walls']:.1f}s; overhang table {table} ({source})")
    return TileResult(buildings, meta, errors, aux)


# ========================================================================= mosaics
def coverage_from_boxes(boxes, gap: float = 1.0):
    """Area for which data exist, from the bounds of the source tiles. Tiles that abut within
    `gap` are joined (file headers hold the bounds of the points, a few centimetres short of the
    nominal tile), so only the true end of the data is a boundary."""
    bs = [box(*b) for b in boxes]
    if not bs:
        return None
    return shapely.union_all([b.buffer(gap, join_style="mitre") for b in bs]).buffer(-gap, join_style="mitre")


def _snap_window(bb, pad: float, step: float = 5.0) -> tuple[float, float, float, float]:
    """bbox + pad, snapped outward to a `step` grid: the same roof gives the same window whichever
    tile asks for it, so both tiles compute exactly the same object."""
    return (float(np.floor((bb[0] - pad) / step) * step), float(np.floor((bb[1] - pad) / step) * step),
            float(np.ceil((bb[2] + pad) / step) * step), float(np.ceil((bb[3] + pad) / step) * step))


def _seam_job(args):
    """One completed seam roof in its canonical window (runs in a worker process)."""
    pc, scheme, P, core, tid, W, fxy, regional, coverage, force = args
    r = extract(pc, scheme, P, core=core, tile_id=tid, log=lambda s: None, window=W,
                focus=fxy, regional=regional, defer_open=not force, coverage=coverage)
    rj = r.aux["rejected_private"]
    if not r.meta["focus_found"]:                  # the roof was not found in its own window: report it
        rj = rj + [dict(id=tid, reason="seam_roof_not_found", n_pts=int(len(fxy)),
                        bounds=[float(fxy[:, 0].min()), float(fxy[:, 1].min()),
                                float(fxy[:, 0].max()), float(fxy[:, 1].max())], area=None,
                        _cells=np.unique(_cell_keys(fxy[:, 0], fxy[:, 1])))]
    return r.buildings, r.errors, rj, r.aux["elsewhere"], r.aux["reopen"]


def extract_tile(read, core: tuple[float, float, float, float], scheme: str = "asprs",
                 params: Params | None = None, halo: float = 30.0, tile_id: str = "T", log=print,
                 pad: float = 20.0, max_iter: int = 6, coverage=None) -> TileResult:
    """Extract one tile of a mosaic so that every roof is exported exactly once and complete.

    read(bbox) -> PointCloud returns all points of the dataset inside bbox (from any source tile).
    coverage: polygon of the area for which data exist (union of the source tiles), to tell a
        roof cut by the end of the data (TILE_EDGE) from one that continues in a neighbour.

    1. The tile is processed with a `halo`. Roofs that end inside the read window are complete
       and are owned by the tile holding their representative point (half-open core).
    2. A roof that reaches the window edge is *open*: the crop may hold only part of it, and the
       representative point of a crop is not that of the roof (review R2-03: with a fixed halo two
       tiles each exported a partial copy of a large roof). The open roofs with points in the core
       are completed together: one clustering-only pass over a grown window finds how far each
       reaches; the window grows again for those still cut by it, until none is or the data end.
       Clustering depends a little on the window (point spacing, outlier removal), so an open
       roof may come back as several roofs. Every one of them is followed (review R3-01: with a
       single seed per open roof, a wing that clustered apart was followed by neither tile and
       was lost): the roof is tracked by a seed in every 0.5 m cell of its core points.
    3. Each completed roof is extracted in its own canonical window (its extent + `pad`, snapped
       to a 5 m grid) and kept only if the representative point of the *complete* roof lies in
       this tile's core. The neighbouring tile derives the same window from the same roof, hence
       the same object and the same decision: one tile exports it, whole. A roof that is open
       again in its canonical window gets a larger one (twice at most, then it is extracted as it
       is and flagged SEAM_INCOMPLETE).
    4. Conservation check: every 1 m cell of the core that holds building-class returns must lie
       at an exported roof, in a located rejection or at a roof owned by another tile.
       Unexplained patches are listed as rejections (`unaccounted_points`, or `below_min_height` /
       `steep_points_only` when they consist of returns set aside on purpose) and counted in
       meta["coverage"]; the two tiles of a seam cannot both walk away from a roof unnoticed.
    Returns one TileResult; meta["seam"] reports the open roofs and how they were resolved."""
    from collections import deque
    from dataclasses import replace
    P = params or Params()
    core = tuple(float(v) for v in core)
    win = (core[0] - halo, core[1] - halo, core[2] + halo, core[3] + halo)
    res = extract(read(win), scheme, P, core=core, tile_id=tile_id, log=log, window=win, defer_open=True,
                  coverage=coverage)
    opens = [(g, sd) for g, sd in zip(res.meta.get("open_groups", []), res.aux["open_seeds"]) if g["in_core"]]
    seam = dict(open_in_core=len(opens), seeds=0, roofs=0, owned=0, owned_buildings=0, incomplete=0,
                seeds_unassigned=0, reopened=0, cluster_runs=0, extract_runs=0)
    buildings, errors = list(res.buildings), list(res.errors)
    rej_groups = list(res.aux["rejected_private"])
    elsewhere = [res.aux["elsewhere"]]
    quiet = lambda s: None       # noqa: E731
    if opens:
        regional = (res.meta["overhang_table"], res.meta["overhang_source"])
        seeds = np.vstack([sd for _, sd in opens])
        seam["seeds"] = int(len(seeds))
        # ---- 2. how far does each open roof reach? (clustering only)
        pend = np.arange(len(seeds))
        bbs = np.array([g["bbox"] for g, _ in opens], float)
        W = _snap_window((bbs[:, 0].min(), bbs[:, 1].min(), bbs[:, 2].max(), bbs[:, 3].max()), 100.0)
        roofs = []
        for it in range(max_iter):
            info = extract(read(W), scheme, P, core=core, tile_id=tile_id, log=quiet, window=W,
                           focus=seeds[pend], cluster_only=True, coverage=coverage).meta["groups"]
            seam["cluster_runs"] += 1
            found = np.zeros(len(pend), bool)
            still = []
            last = it == max_iter - 1
            for g in info:
                found[g["seeds"]] = True
                g["seeds"] = pend[g["seeds"]]
                if g["open"] and not last:
                    still.append(g)
                else:
                    roofs.append(g)
            # seeds whose points fell out of every group here (outliers, clusters under min_pts):
            # counted; the conservation check locates any patch of roof they leave behind
            seam["seeds_unassigned"] += int((~found).sum())
            if not still:
                break
            pend = np.concatenate([g["seeds"] for g in still])
            sb = np.array([g["bbox"] for g in still], float)
            W = _snap_window((sb[:, 0].min(), sb[:, 1].min(), sb[:, 2].max(), sb[:, 3].max()), 150.0 * 2 ** it)
        # ---- 3. extract each completed roof in its canonical window; keep it if this tile owns it
        seam["roofs"] = len(roofs)
        jobs = []
        for k, g in enumerate(roofs):
            seam["incomplete"] += int(g["open"])
            rp = g["rep"]
            # a representative point far outside the core cannot move into it in the canonical window
            if core[0] - halo <= rp[0] < core[2] + halo and core[1] - halo <= rp[1] < core[3] + halo:
                jobs.append(dict(tid=f"{tile_id}_s{k:03d}", W=_snap_window(g["bbox"], pad), fxy=seeds[g["seeds"]],
                                 incomplete=bool(g["open"]), rounds=0, force=bool(g["open"])))
            else:
                elsewhere.append(g["cells"])
        jobs.sort(key=lambda j: -(j["W"][2] - j["W"][0]) * (j["W"][3] - j["W"][1]))       # big roofs first
        queue = deque(jobs)

        def collect(job, out):
            blds, errs, rj, els, reop = out
            seam["extract_runs"] += 1
            if job["incomplete"]:
                for b in blds:
                    b["flags"].add("SEAM_INCOMPLETE")
            seam["owned"] += int(len(blds) > 0)
            seam["owned_buildings"] += len(blds)
            buildings.extend(blds)
            errors.extend(errs)
            rej_groups.extend(rj)
            elsewhere.append(els)
            for n, g in enumerate(reop):           # open again in its canonical window: larger window
                seam["reopened"] += 1
                r_ = job["rounds"] + 1
                queue.append(dict(tid=f"{job['tid']}r{n}", W=_snap_window(g["bbox"], pad + 100.0 * r_),
                                  fxy=job["fxy"][g["seeds"]], incomplete=r_ >= 2, rounds=r_, force=r_ >= 2))

        def arg(job):
            return (read(job["W"]), scheme, P1, core, job["tid"], job["W"], job["fxy"], regional, coverage,
                    job["force"])

        workers = P.workers or default_workers()
        P1 = replace(P, workers=1)                       # no nested pools
        if workers > 1 and len(jobs) > 1:
            from concurrent.futures import wait, FIRST_COMPLETED
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
                live = {}
                while queue or live:                     # at most `workers` windows in memory at once
                    while queue and len(live) < workers:
                        job = queue.popleft()
                        live[ex.submit(_seam_job, arg(job))] = job
                    done_, _ = wait(list(live), return_when=FIRST_COMPLETED)
                    for f in done_:
                        collect(live.pop(f), f.result())
        else:
            while queue:
                job = queue.popleft()
                collect(job, _seam_job(arg(job)))
        buildings.sort(key=lambda b: (b["group_id"], b["child"]))        # order independent of the pool
        # the completed roofs join the tile: keep the planar partition
        buildings, dropped = drop_contained(buildings)
        rej_groups += [_drop_record(b, "contained_in_larger") for b in dropped]
        buildings, recs, _ = resolve_overlaps(buildings, P.min_area)
        rej_groups += recs
        for b in buildings:
            if "OVERLAP_CLIPPED" in b["flags"] or "SEAM_INCOMPLETE" in b["flags"]:
                _final_geometry_attrs(b)
                A.finalize_confidence(b["attrs"], b["flags"])
    # ---- 4. conservation check over the core
    gaps, cov = coverage_gaps(res.aux["core_cells"], res.aux["core_counts"], buildings, rej_groups,
                              np.unique(np.concatenate(elsewhere)), tile_id, P.min_pts, causes=res.aux["causes"],
                              min_cells=getattr(P, "gap_min_cells", 10))
    rej_groups += gaps
    _recount_children(buildings)
    res.buildings, res.errors = buildings, errors
    res.meta.update(n_buildings=len(buildings), errors=len(errors), rejected_groups=_public(rej_groups), seam=seam,
                    halo=halo, coverage=cov)
    log(f"[{tile_id}] seams: {seam}; coverage: {cov}")
    return res
