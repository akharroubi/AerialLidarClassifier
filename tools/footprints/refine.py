"""Edge-placement compensation (Stage 6) and per-edge wall footprint (Stage 7)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .geom import ring_edge_arrays, outward_normals, offset_polygon_edges, largest_polygon


def _edge_frame(pts_xy: np.ndarray, p: np.ndarray, du: np.ndarray, nrm: np.ndarray):
    d = pts_xy - p
    return d @ du, d @ nrm


def compensate_edges(poly: Polygon, roof_xy: np.ndarray, ext_xy: np.ndarray, s: float, r: float,
                     bracket_k: float = 3.0) -> tuple[Polygon, float, list[np.ndarray]]:
    """Move each edge outward to the midpoint between the outermost roof returns
    and the nearest exterior (ground / low) returns; s/2 when not bracketed.
    Returns (polygon, bracketed perimeter fraction, per-ring shifts)."""
    poly = orient(poly, 1.0)
    rings = ring_edge_arrays(poly)
    shifts_all, bracketed, total = [], 0.0, 0.0
    max_shift = 1.5 * s
    for ring, _ in rings:
        du, nrm, L = outward_normals(ring)
        sh = np.full(len(ring), 0.5 * s)
        for i in range(len(ring)):
            if L[i] < 1e-6:
                sh[i] = 0.0
                continue
            total += L[i]
            tr, orr = _edge_frame(roof_xy, ring[i], du[i], nrm[i])
            mr = (tr >= 0) & (tr <= L[i]) & (np.abs(orr) <= r)
            if len(ext_xy):
                te, oe = _edge_frame(ext_xy, ring[i], du[i], nrm[i])
                me = (te >= 0) & (te <= L[i]) & (oe > 0) & (oe <= bracket_k * s)
            else:
                me = np.zeros(0, bool)
            need = max(3, int(L[i] / (2 * s)))
            if me.sum() >= need and mr.sum() >= 3:
                ext_line = np.percentile(oe[me], 10)
                roof_line = np.percentile(orr[mr], 90)
                sh[i] = float(np.clip(0.5 * (ext_line + roof_line), 0.0, max_shift))
                bracketed += L[i]
        shifts_all.append(sh)
    out = offset_polygon_edges(poly, shifts_all[0], shifts_all[1:])
    # the compensation is a small outward adjustment: it never splits an outline. If the offset
    # repair returns several parts (a pinched neck, mixed offsets), keep the outline as it was
    if out is None or out.is_empty or out.geom_type != "Polygon" or abs(out.area - poly.area) > 0.5 * poly.area:
        return poly, 0.0, [np.zeros(len(r_[0])) for r_ in rings]
    # nor may it make the outline messier (chords of a round wall with different shifts give a
    # saw-tooth): then every edge moves by the same, length-weighted mean shift
    from .geom import count_acute, count_vertices
    if count_acute(out) > count_acute(poly) or count_vertices(out) > 1.5 * count_vertices(poly) + 10:
        Ls = np.concatenate([outward_normals(r_[0])[2] for r_ in rings])
        sh = np.concatenate(shifts_all)
        mean = float(np.average(sh, weights=Ls)) if Ls.sum() > 0 else 0.0
        uni = poly.buffer(mean, join_style="mitre") if mean > 0 else poly
        if uni.geom_type != "Polygon" or not uni.is_valid or count_vertices(uni) > 1.5 * count_vertices(poly) + 10:
            uni = poly
        return orient(uni, 1.0), (bracketed / total if total > 0 else 0.0), shifts_all
    return out, (bracketed / total if total > 0 else 0.0), shifts_all


@dataclass
class EdgeInfo:
    length: float
    cls: str               # eave / gable / flat / other / party
    measured: bool
    offset: float          # o_e, positive = wall inside the roof edge
    eave_z: float
    n_wall: int


def classify_and_measure_edges(poly: Polygon, roof_xyz: np.ndarray, roof_plane: np.ndarray,
                               planes: list, wall_xyz: np.ndarray, party_mask: list[np.ndarray] | None,
                               s: float, r: float, P) -> list[list[EdgeInfo]]:
    """Per ring, per edge: edge class and measured overhang from façade points."""
    poly = orient(poly, 1.0)
    rings = ring_edge_arrays(poly)
    out = []
    roof_xy = roof_xyz[:, :2]
    wall_xy = wall_xyz[:, :2] if len(wall_xyz) else np.zeros((0, 2))
    cos15 = np.cos(np.radians(15))
    sin15 = np.sin(np.radians(15))
    for k, (ring, _) in enumerate(rings):
        du, nrm, L = outward_normals(ring)
        infos = []
        for i in range(len(ring)):
            if party_mask is not None and party_mask[k][i]:
                infos.append(EdgeInfo(L[i], "party", False, 0.0, np.nan, 0))
                continue
            tr, orr = _edge_frame(roof_xy, ring[i], du[i], nrm[i])
            band = (tr >= 0) & (tr <= L[i]) & (orr >= -2 * r) & (orr <= 0.2)
            near = (tr >= 0) & (tr <= L[i]) & (orr >= -r) & (orr <= 0.2)
            eave_z = float(np.median(roof_xyz[near, 2])) if near.any() else (
                float(np.median(roof_xyz[band, 2])) if band.any() else np.nan)
            # edge class from the dominant plane along the edge
            cls = "other"
            labs = roof_plane[band]
            labs = labs[labs >= 0]
            if len(labs):
                pl = planes[int(np.bincount(labs).argmax())]
                if pl.slope_deg < P.flat_slope_deg:
                    cls = "flat"
                else:
                    a = pl.aspect_vec
                    c = float(a @ nrm[i])
                    if c >= cos15:
                        cls = "eave"
                    elif abs(c) <= sin15:
                        cls = "gable"
            measured, off, nw = False, 0.0, 0
            if len(wall_xy) and np.isfinite(eave_z):
                tw, ow = _edge_frame(wall_xy, ring[i], du[i], nrm[i])
                mw = ((tw >= 0) & (tw <= L[i]) & (ow >= -P.wall_inside) & (ow <= P.wall_outside)
                      & (wall_xyz[:, 2] < eave_z - P.wall_below_eave))
                if mw.sum() >= P.wall_min_pts:
                    o = ow[mw]
                    cand = o if len(o) <= 300 else np.random.default_rng(0).choice(o, 300, replace=False)
                    counts = (np.abs(o[None, :] - cand[:, None]) <= P.wall_tol).sum(1)
                    c0 = cand[int(np.argmax(counts))]
                    inl = np.abs(o - c0) <= P.wall_tol
                    zin = wall_xyz[mw, 2][inl]
                    tin = tw[mw][inl]
                    cover = len(np.unique(np.floor(tin / 0.5))) * 0.5 / max(L[i], 1e-6)
                    need = max(P.wall_min_pts, int(P.wall_min_pts_per_m * L[i]))
                    if (inl.sum() >= need and zin.max() - zin.min() >= P.wall_min_zspan
                            and cover >= P.wall_min_cover):
                        measured = True
                        off = float(np.clip(-np.mean(o[inl]), P.overhang_clamp_min, P.overhang_clamp_max))
                        nw = int(inl.sum())
            infos.append(EdgeInfo(float(L[i]), cls, measured, off, eave_z, nw))
        out.append(infos)
    return out


def regional_offsets(all_edges: list[list[list[EdgeInfo]]], P) -> tuple[dict, dict]:
    """Median measured offset per edge class (>= regional_min_edges) else prior."""
    prior = {"eave": P.prior_eave, "gable": P.prior_gable, "flat": P.prior_flat,
             "other": P.prior_other, "party": 0.0}
    vals: dict[str, list] = {k: [] for k in prior}
    for b in all_edges:
        for ring in b:
            for e in ring:
                if e.measured and e.cls in vals:
                    vals[e.cls].append(e.offset)
    table, source = {}, {}
    for k, pv in prior.items():
        if k == "party":
            table[k], source[k] = 0.0, "party"
        elif len(vals[k]) >= P.regional_min_edges:
            table[k], source[k] = float(np.median(vals[k])), "regional"
        else:
            table[k], source[k] = pv, "prior"
    return table, source


def build_wall(poly: Polygon, edges: list[list[EdgeInfo]], table: dict, source: dict, P):
    """Construct the wall footprint by per-edge inward offsets.
    Returns (polygon, method, stats dict)."""
    poly = orient(poly, 1.0)
    offs, meth_len = [], {"measured": 0.0, "regional": 0.0, "prior": 0.0, "party": 0.0}
    eave_o, gable_o, all_o, all_w = [], [], [], []
    for ring in edges:
        o = []
        for e in ring:
            if e.cls == "party":
                v, m = 0.0, "party"
            elif e.measured:
                v, m = e.offset, "measured"
            else:
                v, m = table[e.cls], source[e.cls]
            o.append(-v)            # inward
            meth_len[m] += e.length
            all_o.append(v)
            all_w.append(e.length)
            if e.cls == "eave":
                eave_o.append(v)
            elif e.cls == "gable":
                gable_o.append(v)
        offs.append(np.asarray(o))
    oinfo: dict = {}
    wall = offset_polygon_edges(poly, offs[0], offs[1:], info=oinfo, jog_min=getattr(P, "wall_jog_min", None))
    if wall is not None and not wall.is_empty and getattr(P, "wall_step_merge", 0) > 0 \
            and wall.geom_type == "Polygon":
        from .regularize import cleanup as _cleanup
        w2 = _cleanup(wall, 1e-3, 0.0, max_jog=1.0 + 2 * P.wall_step_merge, max_step=P.wall_step_merge,
                      stair_step=0.0)          # no staircase removal without point evidence
        if w2 is not None and w2.is_valid and abs(w2.area - wall.area) <= 0.05 * wall.area:
            wall = w2
    if wall is not None and not wall.is_empty:
        from .geom import close_slits
        wall = close_slits(wall, getattr(P, "min_notch_width", 0.0))
    flags = []
    if wall is not None and not wall.is_empty and wall.is_valid:
        # a wall footprint must not be messier than the roof outline it was offset from. When the
        # per-edge offsets produce spikes the roof does not have, or far more vertices (stars on
        # round walls, slivers on very irregular outlines), the roof is offset uniformly by the
        # mean overhang instead: less specific, but a clean footprint
        from .geom import count_acute, count_vertices, polygons_of
        if count_acute(wall) > count_acute(poly) or count_vertices(wall) > 1.5 * count_vertices(poly) + 10:
            mean = float(np.average(all_o, weights=all_w)) if all_w and sum(all_w) > 0 else 0.0
            uni = poly.buffer(-mean, join_style="mitre") if mean > 0 else poly
            parts = [q for q in polygons_of(uni) if q.area >= 1.0]
            if parts and all(q.is_valid for q in parts):
                wall = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
                flags.append("WALL_UNIFORM")
    if wall is None or wall.is_empty or not wall.is_valid or wall.area < (1 - P.wall_max_area_loss) * poly.area:
        wall = poly
        flags.append("WALL_FALLBACK")
    elif "WALL_UNIFORM" not in flags and oinfo.get("repaired"):
        # the direct per-edge offset was invalid and was rebuilt. If the rebuilt wall falls short
        # of what the offsets allow by more than a metre (a thin wing, an acute corner or a
        # detached part was dropped), a person must look (review R3-04)
        lost = oinfo.get("lost_m", 0.0)
        if not (lost <= max(1.0, 3.0 * max(all_o, default=0.0))):
            flags.append("WALL_REPAIRED")
    per = sum(meth_len.values()) - meth_len["party"]
    wfrac = meth_len["measured"] / per if per > 0 else 0.0
    if per <= 0:
        method = "none"
    else:
        method = max(("measured", "regional", "prior"), key=lambda k: meth_len[k])
    stats = dict(
        overhang_eave_med=float(np.median(eave_o)) if eave_o else None,
        overhang_gable_med=float(np.median(gable_o)) if gable_o else None,
        overhang_mean=float(np.average(all_o, weights=all_w)) if all_w and sum(all_w) > 0 else None,
        wall_evidence_frac=wfrac,
        overhang_method=method,
    )
    if wfrac < 0.2:
        flags.append("WALL_PRIOR_ONLY")
    return wall, flags, stats
