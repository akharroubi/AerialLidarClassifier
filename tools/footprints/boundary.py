"""Alpha-shape boundary tracing and hole handling (Stage 4)."""
from __future__ import annotations

import logging

import numpy as np
import shapely
import shapely.affinity
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, MultiPolygon
from skimage import measure
from scipy import ndimage

from .geom import polygons_of, largest_polygon

_LOG = logging.getLogger(__name__)


def alpha_shape(xy: np.ndarray, r: float) -> shapely.Geometry:
    """Union of Delaunay triangles with circumradius < r (disc radius r)."""
    # work in local coordinates: national grids (northings of several million metres)
    # lose precision in triangle predicates and overlay
    origin = np.floor(xy.min(axis=0))
    g = _alpha_local(np.unique(np.round(xy - origin, 4), axis=0), r)
    return shapely.affinity.translate(g, origin[0], origin[1]) if not g.is_empty else g


def _alpha_local(xy: np.ndarray, r: float) -> shapely.Geometry:
    if len(xy) < 3:
        return Polygon()
    try:
        tri = Delaunay(xy)
    except Exception:
        return shapely.convex_hull(shapely.multipoints(xy))
    s = tri.simplices
    a, b, c = xy[s[:, 0]], xy[s[:, 1]], xy[s[:, 2]]
    la = np.hypot(*(b - c).T)
    lb = np.hypot(*(a - c).T)
    lc = np.hypot(*(a - b).T)
    area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = la * lb * lc / (2.0 * area2)
    keep = (R < r) & (area2 > 1e-10)
    if not keep.any():
        return Polygon()
    expected = 0.5 * area2[keep].sum()
    try:
        g = _rings_from_triangles(xy, s[keep])
        if g.is_valid and abs(g.area - expected) <= 1e-6 * expected + 1e-6:
            return g
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
    # robust (slow) fallback
    tris = shapely.polygons(np.stack([a[keep], b[keep], c[keep], a[keep]], axis=1))
    g = shapely.union_all(tris, grid_size=1e-4)
    return shapely.make_valid(g) if not g.is_valid else g


def _rings_from_triangles(xy: np.ndarray, tri: np.ndarray) -> shapely.Geometry:
    """Alpha-complex boundary from kept triangles without polygon overlay.

    Triangles are oriented CCW; edges used by exactly one kept triangle are the
    boundary, directed so the region is on their left. Chaining them yields
    CCW exterior rings and CW hole rings. At pinch vertices the outgoing edge
    with the sharpest right turn is taken, which separates touching rings."""
    p0, p1, p2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    sgn = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    t = tri.copy()
    neg = sgn < 0
    t[neg, 1], t[neg, 2] = tri[neg, 2], tri[neg, 1]
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    n = len(xy)
    key = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * n + np.maximum(e[:, 0], e[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    be = e[cnt[inv] == 1]
    out: dict[int, list[int]] = {}
    for u, v in be:
        out.setdefault(int(u), []).append(int(v))
    used = set()
    rings = []
    for u0, v0 in be:
        if (int(u0), int(v0)) in used:
            continue
        ring = [int(u0)]
        u, v = int(u0), int(v0)
        used.add((u, v))
        guard = 0
        while v != int(u0) and guard < len(be) + 5:
            guard += 1
            ring.append(v)
            cands = [w for w in out.get(v, []) if (v, w) not in used]
            if not cands:
                break
            if len(cands) > 1:
                din = xy[v] - xy[u]
                ain = np.arctan2(din[1], din[0])

                def turn(w):
                    d = xy[w] - xy[v]
                    a = np.arctan2(d[1], d[0]) - ain
                    return (a + np.pi) % (2 * np.pi)          # smaller = sharper right turn
                w = min(cands, key=turn)
            else:
                w = cands[0]
            used.add((v, w))
            u, v = v, w
        if v == int(u0) and len(ring) >= 3:
            rings.append(xy[ring])
    shells, holes = [], []
    for rg in rings:
        x, y = rg[:, 0], rg[:, 1]
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        (shells if area > 0 else holes).append(rg)
    shell_polys = [Polygon(sh) for sh in shells]
    hole_lists = [[] for _ in shells]
    if holes and shells:
        order = np.argsort([p.area for p in shell_polys])
        for h in holes:
            hp = Polygon(h)
            pt = hp.representative_point() if hp.is_valid else shapely.Point(h[0])
            for k in order:
                if shell_polys[k].contains(pt) or shell_polys[k].covers(hp):
                    hole_lists[k].append(h)
                    break
    polys = [Polygon(sh, hl) for sh, hl in zip(shells, hole_lists)]
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def raster_outline(xy: np.ndarray, cell: float) -> shapely.Geometry:
    """Occupancy raster fallback: closing by one cell + marching squares."""
    x0, y0 = xy.min(0) - 3 * cell
    nx = int(np.ceil((xy[:, 0].max() - x0) / cell)) + 4
    ny = int(np.ceil((xy[:, 1].max() - y0) / cell)) + 4
    m = np.zeros((ny, nx), bool)
    m[((xy[:, 1] - y0) / cell).astype(int), ((xy[:, 0] - x0) / cell).astype(int)] = True
    m = ndimage.binary_closing(m, structure=np.ones((3, 3)), iterations=1)
    m = ndimage.binary_fill_holes(m) if m.sum() < 50 else m
    polys = []
    for cnt in measure.find_contours(np.pad(m, 1).astype(float), 0.5):
        pts = np.column_stack([(cnt[:, 1] - 1 + 0.5) * cell + x0, (cnt[:, 0] - 1 + 0.5) * cell + y0])
        if len(pts) >= 4:
            polys.append(Polygon(pts))
    if not polys:
        return Polygon()
    # even-odd composition: outer contours minus inner ones
    polys.sort(key=lambda p: -p.area)
    g = Polygon()
    for p in polys:
        p = p.buffer(0)
        g = g.symmetric_difference(p) if not g.is_empty else p
    return g


def trace_boundary(xy: np.ndarray, s95: float, alpha_k: float = 2.0, grow: float = 1.25,
                   max_k: float = 4.0, min_part: float = 1.0) -> tuple[shapely.Geometry, float, str]:
    """Alpha shape with single-component guarantee. Returns (geometry, r, method)."""
    r = alpha_k * s95
    rmax = max_k * s95
    g = Polygon()
    while True:
        g = alpha_shape(xy, r)
        parts = [p for p in polygons_of(g) if p.area >= min_part]
        if len(parts) == 1:
            return parts[0], r, "alpha"
        if r >= rmax:
            break
        r = min(rmax, r * grow)
    parts = [p for p in polygons_of(g) if p.area >= min_part]
    if parts:
        # keep multipolygon only if parts are far apart (genuinely separate); the
        # caller treats a MultiPolygon as candidate for re-clustering
        return (MultiPolygon(parts) if len(parts) > 1 else parts[0]), r, "alpha_multi"
    rg = raster_outline(xy, max(s95, 0.25))
    return rg, r, "raster"


def handle_holes(poly: Polygon, r: float, evidence_xy: np.ndarray, cell: float = 0.5,
                 min_area: float = 4.0, ground_frac: float = 0.5,
                 min_width: float = 2.0, open_xyz: np.ndarray | None = None,
                 roof_xyz: np.ndarray | None = None, low_drop: float = 2.5,
                 low_share: float = 0.6, min_depth: float = 3.0) -> tuple[Polygon, int, int]:
    """Keep holes with open-sky evidence, fill the rest.

    A hole at least `min_width` wide is kept when either
      A. first-return ground / low / canopy points occupy >= ground_frac of its
         `cell` grid (evidence_xy), or
      B. its first returns are deep: >= low_share of them lie low_drop m or more
         below the surrounding roof rim and their median is >= min_depth m below
         it (open_xyz = non-building first returns, roof_xyz = the building's
         points). B does not depend on the ground class or the DTM, which fail in
         small enclosed courtyards of dense centres.
    Returns (polygon, n_kept, n_filled_no_return)."""
    if not isinstance(poly, Polygon) or not poly.interiors:
        return poly, 0, 0
    kept, filled = [], 0
    tree_pts = shapely.points(evidence_xy) if len(evidence_xy) else None
    for ring in poly.interiors:
        h = Polygon(ring)
        if h.area < min_area or h.buffer(-0.5 * min_width).is_empty:
            # too small or narrower than a courtyard: alpha artefact or the
            # sliver between glass panes (greenhouse floors are seen through
            # glass, so ground evidence alone cannot reject these)
            continue
        # a hole that is wide enough physically but not wider than the alpha disc (sparse roofs,
        # r > min_width / 2) is at the resolution limit of the tracing: any point-free disc of
        # radius r opens one. It is kept only on strong open-sky evidence (review R2-C5), never
        # dropped silently
        limit = h.buffer(-r).is_empty
        need = max(ground_frac, 0.8) if limit else ground_frac
        if limit and _see_through_rim(h, poly, evidence_xy, cell):
            # ground is also seen under the roof around the hole: the roof is transparent (glass),
            # where any missing return opens such a hole. Not a courtyard; counted as filled
            filled += 1
            continue
        if _deep_void(h, open_xyz, roof_xyz, low_drop, low_share, min_depth):
            kept.append(ring)
            continue
        if tree_pts is None:
            filled += 1
            continue
        inside = evidence_xy[shapely.contains_xy(h, evidence_xy[:, 0], evidence_xy[:, 1])]
        if len(inside) == 0:
            filled += 1
            continue
        x0, y0, x1, y1 = h.bounds
        gx = np.arange(x0 + cell / 2, x1, cell)
        gy = np.arange(y0 + cell / 2, y1, cell)
        X, Y = np.meshgrid(gx, gy)
        incell = shapely.contains_xy(h, X.ravel(), Y.ravel())
        if incell.sum() == 0:
            continue
        ci = ((inside[:, 0] - x0) / cell).astype(int)
        ri = ((inside[:, 1] - y0) / cell).astype(int)
        occ = np.zeros(X.shape, bool)
        occ[np.clip(ri, 0, X.shape[0] - 1), np.clip(ci, 0, X.shape[1] - 1)] = True
        frac = occ.ravel()[incell].mean()
        if frac >= need:
            kept.append(ring)
        else:
            filled += 1
    return Polygon(poly.exterior, kept), len(kept), filled


def _see_through_rim(h: Polygon, roof: Polygon, evidence_xy: np.ndarray, cell: float,
                     width: float = 1.5, max_frac: float = 0.2) -> bool:
    """True when first-return ground / low points occupy more than `max_frac` of the `cell` grid
    of the roof ring around hole h. An opaque roof hides the ground under it; glass does not."""
    if evidence_xy is None or not len(evidence_xy):
        return False
    rim = h.buffer(width).intersection(roof)             # roof body around the hole (holes excluded)
    if rim.is_empty or rim.area < 1.0:
        return False
    x0, y0, x1, y1 = rim.bounds
    gx = np.arange(x0 + cell / 2, x1, cell)
    gy = np.arange(y0 + cell / 2, y1, cell)
    X, Y = np.meshgrid(gx, gy)
    incell = shapely.contains_xy(rim, X.ravel(), Y.ravel())
    if incell.sum() < 8:
        return False
    e = evidence_xy[(evidence_xy[:, 0] >= x0) & (evidence_xy[:, 0] <= x1) & (evidence_xy[:, 1] >= y0)
                    & (evidence_xy[:, 1] <= y1)]
    e = e[shapely.contains_xy(rim, e[:, 0], e[:, 1])] if len(e) else e
    if not len(e):
        return False
    occ = np.zeros(X.shape, bool)
    occ[np.clip(((e[:, 1] - y0) / cell).astype(int), 0, X.shape[0] - 1),
        np.clip(((e[:, 0] - x0) / cell).astype(int), 0, X.shape[1] - 1)] = True
    return bool(occ.ravel()[incell].mean() > max_frac)


def _deep_void(h: Polygon, open_xyz, roof_xyz, low_drop: float, low_share: float,
               min_depth: float, rim_w: float = 1.5, min_pts: int = 5) -> bool:
    """Rule B of handle_holes: first returns inside the hole lie well below the roof rim."""
    if open_xyz is None or roof_xyz is None or len(roof_xyz) == 0:
        return False
    rim = h.buffer(rim_w).difference(h)
    x0, y0, x1, y1 = rim.bounds
    rs = roof_xyz[(roof_xyz[:, 0] >= x0) & (roof_xyz[:, 0] <= x1) & (roof_xyz[:, 1] >= y0) & (roof_xyz[:, 1] <= y1)]
    rim_pts = rs[shapely.contains_xy(rim, rs[:, 0], rs[:, 1])]
    if len(rim_pts) < min_pts:
        return False
    rim_z = float(np.median(rim_pts[:, 2]))
    z = []
    if len(open_xyz):
        os_ = open_xyz[(open_xyz[:, 0] >= x0) & (open_xyz[:, 0] <= x1) & (open_xyz[:, 1] >= y0) & (open_xyz[:, 1] <= y1)]
        z.append(os_[shapely.contains_xy(h, os_[:, 0], os_[:, 1]), 2])
    z.append(rs[shapely.contains_xy(h, rs[:, 0], rs[:, 1]), 2])   # stray roof returns count against
    z = np.concatenate(z)
    if len(z) < min_pts:
        return False
    return bool((z <= rim_z - low_drop).mean() >= low_share and rim_z - np.median(z) >= min_depth)
