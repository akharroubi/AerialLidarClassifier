"""Polygon helpers shared by regularization, compensation and walls."""
from __future__ import annotations

import numpy as np
import shapely
import shapely.affinity
import shapely.errors
from shapely.geometry import Polygon, MultiPolygon, LineString
from shapely.geometry.polygon import orient


def largest_polygon(g) -> Polygon | None:
    if g is None or g.is_empty:
        return None
    if isinstance(g, Polygon):
        return g
    polys = [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]
    if not polys:
        sub = [largest_polygon(x) for x in getattr(g, "geoms", [])]
        polys = [p for p in sub if p is not None]
    return max(polys, key=lambda p: p.area) if polys else None


def drop_small_holes(g, min_area: float):
    """Remove interior rings smaller than min_area (degenerate slivers left by
    assembly or offsetting); keeps the geometry type."""
    if g is None or g.is_empty:
        return g
    if isinstance(g, MultiPolygon):
        return MultiPolygon([drop_small_holes(p, min_area) for p in g.geoms])
    if not isinstance(g, Polygon) or not g.interiors:
        return g
    return Polygon(g.exterior, [r for r in g.interiors if Polygon(r).area >= min_area])


def polygons_of(g) -> list[Polygon]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    out = []
    for x in getattr(g, "geoms", []):
        out += polygons_of(x)
    return out


def clean_ring(coords: np.ndarray, min_edge: float = 0.0, collinear_deg: float = 1.0) -> np.ndarray:
    """Remove duplicate, too-short and collinear vertices of a closed ring (no repeat)."""
    pts = np.array(coords, float)          # a copy: the loop below edits vertices in place
    # closing repeat only if exactly equal: np.allclose's relative tolerance (1e-5) is tens of
    # metres at national-grid northings and deleted real corners of open rings in the (global) wall stage
    if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    changed = True
    it = 0
    while changed and len(pts) > 3 and it < 50:
        changed = False
        it += 1
        # duplicates / short edges: merge vertex with next
        e = np.roll(pts, -1, axis=0) - pts
        L = np.hypot(e[:, 0], e[:, 1])
        if min_edge > 0 and (L < min_edge).any():
            i = int(np.argmin(L))
            j = (i + 1) % len(pts)
            pts[i] = 0.5 * (pts[i] + pts[j])
            pts = np.delete(pts, j, axis=0)
            changed = True
            continue
        # collinear
        a = pts - np.roll(pts, 1, axis=0)
        b = np.roll(pts, -1, axis=0) - pts
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        dot = (a * b).sum(1)
        ang = np.degrees(np.abs(np.arctan2(cross, dot)))
        if (ang < collinear_deg).any():
            pts = np.delete(pts, int(np.argmin(ang)), axis=0)
            changed = True
    return pts


def ring_edges(ring: np.ndarray):
    """Yield (p, q) edge endpoints for a closed ring without repeat."""
    return ring, np.roll(ring, -1, axis=0)


def _line_intersection(p1, d1, p2, d2):
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


JOG_MIN = 0.30      # a connector shorter than this between two offset edges becomes one vertex
RUN_ANGLE = 0.02    # rad (about 1.15 degrees): edges of one straight wall line


def _prep_ring(ring: np.ndarray, offsets: np.ndarray, min_len: float = 0.05,
               jog_min: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Make a ring and its per-edge offsets fit for offsetting.

    * Edges under 5 cm (repeated or almost repeated vertices) are removed with their offsets:
      such an edge has no reliable direction, so its own offset line is arbitrary and makes a
      spike; its neighbours join directly instead (the outline moves by less than its length).
    * One straight wall, one offset: a run of consecutive edges on the same line whose offsets
      differ by less than `jog_min` gets their length-weighted mean. Two estimates of the
      overhang of one wall line are averaged instead of leaving a jog or a kink. Edges with
      offset exactly 0 (party walls) are never changed.
      The run is bounded as a whole, not pair by pair (review R4-05): the directions of all its
      edges lie within about 1 degree of each other and all its offsets within `jog_min`. With
      a pairwise test the tolerance accumulated along a curve: 90 one-degree chords of a round
      wall, each a little different from the next, became one run and their measured offsets
      (0.1 to 1.5 m) one mean. `jog_min` = 0 switches the rule off."""
    jog_min = JOG_MIN if jog_min is None else float(jog_min)
    ring, offsets = np.asarray(ring, float), np.asarray(offsets, float)
    L = np.hypot(*(np.roll(ring, -1, axis=0) - ring).T)
    keep = L >= min_len
    if not keep.all() and keep.sum() >= 3:
        ring, offsets = ring[keep], offsets[keep]
    n = len(ring)
    if n < 3 or jog_min <= 0:
        return ring, offsets
    d = np.roll(ring, -1, axis=0) - ring
    L = np.hypot(d[:, 0], d[:, 1])
    ang = np.arctan2(d[:, 1], d[:, 0])
    live = np.abs(offsets) > 1e-9

    def turn(i, j):                                   # signed angle from edge j to edge i
        return float((ang[i] - ang[j] + np.pi) % (2 * np.pi) - np.pi)

    prev = np.roll(np.arange(n), 1)
    link = np.array([abs(turn(i, prev[i])) < RUN_ANGLE and abs(offsets[i] - offsets[prev[i]]) < jog_min
                     and live[i] and live[prev[i]] for i in range(n)])     # edge i continues edge i - 1
    if link.any() and not link.all():
        offsets = offsets.copy()
        start = int(np.flatnonzero(~link)[0])                    # an edge that starts a run
        order = ((np.arange(n) + start) % n).tolist()
        run, lo, hi = [order[0]], 0.0, 0.0                       # lo, hi: direction spread of the run
        for i in order[1:] + [None]:
            if i is not None and link[i]:
                t = turn(i, run[0])
                o = offsets[run + [i]]
                if max(hi, t) - min(lo, t) < RUN_ANGLE and float(o.max() - o.min()) < jog_min:
                    run.append(i)
                    lo, hi = min(lo, t), max(hi, t)
                    continue
            if len(run) > 1:
                offsets[run] = float(np.average(offsets[run], weights=np.maximum(L[run], 1e-9)))
            run, lo, hi = [i], 0.0, 0.0
    return ring, offsets


def _ring_joins(ring: np.ndarray, offsets: np.ndarray, ccw: bool = True, jog_min: float | None = None):
    """How the offset lines of consecutive edges are joined at every vertex of a ring.

    Returns (d, nrm, ends, starts, bevel): unit directions and outward normals of the edges, and
    for vertex i (between edge h = i - 1 and edge i) the point where the offset line of h ends
    and the point where that of i starts.
      * normally both are the intersection of the two offset lines (a mitre);
      * mitre limit: neighbours that are nearly parallel but carry different offsets (chords of a
        round wall, vertices of an irregular outline) intersect metres away from the corner and
        turn the outline into a star. Beyond 4 x the larger offset, or when the edges are
        parallel, the corner is bevelled: each line ends at the foot of the vertex on it;
      * a bevel shorter than JOG_MIN is not a wall step anybody measured, it is two estimates of
        one wall line that differ by centimetres: both lines end at its midpoint, one vertex
        instead of a jog (review R3: these jogs were most of the new edges under 0.3 m).
    bevel[i] is True where two distinct points are kept."""
    jog_min = JOG_MIN if jog_min is None else float(jog_min)
    n = len(ring)
    p, q = ring, np.roll(ring, -1, axis=0)
    d = q - p
    L = np.hypot(d[:, 0], d[:, 1])
    L[L < 1e-12] = 1e-12
    d = d / L[:, None]
    # outward normal of a CCW exterior is to the right of the direction; hole rings stored CW
    # after shapely.orient(sign=1) follow the same convention, so callers pass ccw=True for both
    nrm = np.column_stack([d[:, 1], -d[:, 0]])
    if not ccw:
        nrm = -nrm
    p2 = p + nrm * offsets[:, None]
    ends, starts, bevel = np.empty((n, 2)), np.empty((n, 2)), np.zeros(n, bool)
    for i in range(n):
        h = (i - 1) % n
        x = _line_intersection(p2[h], d[h], p2[i], d[i])
        ang = abs(d[h, 0] * d[i, 1] - d[h, 1] * d[i, 0])
        far = (x is not None and
               np.hypot(*(x - p[i])) > 4.0 * max(abs(offsets[h]), abs(offsets[i]), 0.05))
        if x is None or ang < 0.02 or far:
            a = p[i] + nrm[h] * offsets[h]
            b = p[i] + nrm[i] * offsets[i]
            if np.hypot(*(a - b)) < jog_min:
                ends[i] = starts[i] = 0.5 * (a + b)
            else:
                ends[i], starts[i], bevel[i] = a, b, True
        else:
            ends[i] = starts[i] = x
    return d, nrm, ends, starts, bevel


def offset_ring_edges(ring: np.ndarray, offsets: np.ndarray, ccw: bool, jog_min: float | None = None) -> np.ndarray:
    """Move every edge of a ring along its outward normal by offsets[i]
    (positive = outward from the building) and re-join neighbours (see _ring_joins).
    ring: (n,2) without repeat; edge i runs ring[i] -> ring[i+1].
    ccw: True if the ring is counter-clockwise (exterior), False for holes (CW)."""
    ring, offsets = _prep_ring(ring, offsets, jog_min=jog_min)
    _, _, ends, starts, bevel = _ring_joins(ring, offsets, ccw, jog_min)
    out = []
    for i in range(len(ring)):
        out.append(ends[i])
        if bevel[i]:
            out.append(starts[i])
    return np.asarray(out)


def close_slits(g, width: float):
    """Morphological closing with mitred joins: fills inward notches / slits and holes narrower
    than `width` without moving straight walls or rounding right-angle corners.

    Only thin area is ever added: a piece of the closing that survives an erosion by a little
    more than width / 2 is not a slit. (A courtyard opened to the street through a pinch point
    by the wall offsets was filled whole by the buffer, 15 m2 at once, within the old area
    guard; found while tracing the round-3 short edges.)"""
    if g is None or g.is_empty or width <= 0:
        return g
    h = width / 2
    try:
        c = g.buffer(h, join_style="mitre", mitre_limit=5.0).buffer(-h, join_style="mitre", mitre_limit=5.0)
        if c.is_empty or not c.is_valid:
            return g
        thin = [q for q in polygons_of(c.difference(g))
                if q.area > 1e-4 and q.buffer(-(h + 0.05), join_style="mitre").is_empty]
        if not thin:
            return g
        if len(thin) == len([q for q in polygons_of(c.difference(g)) if q.area > 1e-4]):
            c = c.union(g)                                  # nothing fat: the plain closing
        else:
            # the thin pieces only, grown by 2 mm inside the closing so that they weld onto the
            # outline without hairline gaps; area is never removed
            c = g.union(shapely.union_all(thin).buffer(0.002, join_style="mitre").intersection(c))
    except shapely.errors.GEOSException:
        return g
    polys = [p for p in polygons_of(c) if p.area > 0]
    if not polys:
        return g
    out = polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)
    out = shapely.simplify(out, 1e-3)
    return out if out.is_valid and abs(out.area - g.area) <= 0.02 * g.area + 2.0 else g


def offset_polygon_edges(poly: Polygon, ext_offsets: np.ndarray,
                         hole_offsets: list[np.ndarray] | None = None,
                         info: dict | None = None, jog_min: float | None = None) -> Polygon | None:
    """Per-edge offset of an oriented polygon (exterior CCW, holes CW).
    Positive offset = edge moves away from the building interior.
    info (optional) receives `repaired` (the direct offset was invalid and was rebuilt) and
    `lost_m`: how far the rebuilt outline falls short of the region the offsets allow (the
    largest distance from that region to the result), so the caller can send a wall that lost a
    supported part to review."""
    poly = orient(poly, sign=1.0)
    ext = np.asarray(poly.exterior.coords)[:-1]
    new_ext = offset_ring_edges(ext, np.asarray(ext_offsets, float), ccw=True, jog_min=jog_min)
    holes = []
    for k, h in enumerate(poly.interiors):
        hc = np.asarray(h.coords)[:-1]
        ho = np.zeros(len(hc)) if hole_offsets is None else np.asarray(hole_offsets[k], float)
        # hole rings are CW after orient(sign=1); right-hand normal points into the hole,
        # i.e. away from the building -> same convention as the exterior
        holes.append(offset_ring_edges(hc, ho, ccw=True, jog_min=jog_min))
    try:
        cand = Polygon(new_ext, holes)
    except Exception:
        return None
    if not cand.is_valid:
        # invalid offset (a part collapsed: a neck, a fin, an edge shorter than its neighbours'
        # offsets): repair, then keep only what the offsets allow, so that a collapsed neck
        # cannot survive as a false bridge (reviews C04, R2-06). The allowed region is the band
        # decomposition of the offset itself (_offset_allowed): identical to the offset polygon
        # wherever it is well formed, so the repair changes nothing there.
        fixed = shapely.make_valid(cand)
        try:
            ero = _offset_allowed(poly, ext_offsets, hole_offsets, jog_min)
            try:
                fixed = fixed.intersection(ero)
            except shapely.errors.GEOSException:
                # overlay robustness failure at national coordinates: retry in local coordinates
                x0, y0 = np.floor(poly.bounds[0]), np.floor(poly.bounds[1])
                loc = shapely.affinity.translate(fixed, -x0, -y0).intersection(
                    shapely.affinity.translate(ero, -x0, -y0))
                fixed = shapely.affinity.translate(loc, x0, y0)
        except shapely.errors.GEOSException:
            return None                                     # the caller falls back and flags
        # coincident boundaries leave hairline slivers: a 1 cm mitred opening removes them.
        # (An earlier version opened by half the largest offset to remove stubs; that also cut
        # metres off a real acute corner narrower than the offset, review R3-04.)
        try:
            opened = fixed.buffer(-0.01, join_style="mitre", mitre_limit=5.0).buffer(
                0.01, join_style="mitre", mitre_limit=5.0)
            if not opened.is_empty and opened.is_valid:
                fixed = shapely.simplify(opened.intersection(fixed), 1e-3)
        except shapely.errors.GEOSException:
            pass
        parts = [p for p in polygons_of(fixed) if p.area >= 1.0]
        if info is not None:
            info["repaired"] = True
            try:
                res = shapely.MultiPolygon(parts) if parts else None
                # what counts as lost: parts of the allowed region at least 4 cm wide (a 2 cm
                # sliver between an outline and its slightly outward offset is not a wall)
                big = [q for q in polygons_of(ero.buffer(-0.02, join_style="mitre")) if q.area >= 0.05]
                info["lost_m"] = (float("inf") if res is None else
                                  max((float(shapely.hausdorff_distance(q, q.intersection(res))) if
                                       not q.intersection(res).is_empty else float(np.sqrt(q.area))
                                       for q in big), default=0.0))
            except shapely.errors.GEOSException:
                info["lost_m"] = float("nan")
        if not parts:
            return None
        cand = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
    return _clamp_offset(cand, poly, ext_offsets, hole_offsets)


def _clamp_offset(cand, poly: Polygon, ext_offsets, hole_offsets, eps: float = 0.01):
    """Bound a per-edge offset polygon by the two uniform offsets it must lie between.

    Neighbouring edges with different offsets meet where their offset lines intersect; when the
    edges are nearly parallel (the chords of a round or curved wall) that point shoots metres
    away and the outline becomes a star, valid or not. Whatever the edges do, an all-inward
    result contains the roof eroded by the largest offset and lies inside the roof eroded by the
    smallest; an all-outward result lies between the roof and the roof grown by the largest.
    The bounds are taken 1 cm wide of the exact values, so a well-formed result is returned
    untouched."""
    allo = np.concatenate([np.asarray(ext_offsets, float)] + [np.asarray(h, float) for h in (hole_offsets or [])])
    if not len(allo) or cand is None or cand.is_empty:
        return cand
    lo, hi = float(allo.min()), float(allo.max())
    try:
        if hi <= 0:                                   # walls: every edge moves inward (or stays)
            outer = poly.buffer(min(0.0, hi + eps) if hi < -eps else eps, join_style="mitre")
            inner = poly.buffer(lo - eps, join_style="mitre")
        elif lo >= 0:                                 # compensation: every edge moves outward
            outer = poly.buffer(hi + eps, join_style="mitre")
            inner = poly.buffer(-eps, join_style="mitre")
        else:
            return cand
        if outer.contains(cand) and (inner.is_empty or cand.contains(inner)):
            return cand
        fixed = cand.intersection(outer)
        if not inner.is_empty:
            fixed = fixed.union(inner)
        fixed = shapely.simplify(fixed, 1e-3)
    except shapely.errors.GEOSException:
        return cand
    parts = [p for p in polygons_of(fixed) if p.area >= 1.0]
    if not parts or not all(p.is_valid for p in parts):
        return cand
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def _offset_allowed(poly: Polygon, ext_offsets, hole_offsets, jog_min: float | None = None):
    """Region a per-edge offset polygon may occupy: `poly` minus the band swept by every edge
    moved inward (o < 0), plus the band swept by every edge moved outward (o > 0).

    The band of an edge is the quadrilateral between the edge and its offset segment, whose ends
    are the same join points the offset ring uses (_ring_joins: mitre, bevel or merged jog). The
    bands therefore tile exactly the strip between the outline and its offset ring wherever the
    offset is well formed, and `poly` minus the bands IS the offset polygon there. (An earlier
    version used rectangles with flat ends: where two consecutive walls had different overhangs
    the deeper rectangle ran on to the vertex and left a perpendicular step of their difference,
    dozens of 5-30 cm jogs on a large irregular block; review R3, edges under 0.3 m.)
    Where an edge collapses (its offset segment is reversed: the neighbours' offsets are larger
    than the edge is long) its band is the plain rectangle on the edge; so is the band end at a
    vertex whose two edges move in opposite directions."""
    poly = orient(poly, sign=1.0)
    rings = [(np.asarray(poly.exterior.coords)[:-1], np.asarray(ext_offsets, float))]
    for k, h in enumerate(poly.interiors):
        hc = np.asarray(h.coords)[:-1]
        rings.append((hc, np.zeros(len(hc)) if hole_offsets is None else np.asarray(hole_offsets[k], float)))
    cut, add = [], []

    def put(pts, inward):
        try:
            g = Polygon(pts)
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty and g.area > 1e-10:
                (cut if inward else add).append(g)
                return True
        except (ValueError, shapely.errors.GEOSException):
            pass
        return False

    for ring, offs in rings:
        ring, offs = _prep_ring(ring, offs, jog_min=jog_min)
        n = len(ring)
        if n < 3:
            continue
        d, nrm, ends, starts, bevel = _ring_joins(ring, offs, True, jog_min)
        q = np.roll(ring, -1, axis=0)
        flat_s = ring + nrm * offs[:, None]                # foot of each edge's own start vertex
        flat_e = q + nrm * offs[:, None]                   # and of its end vertex
        for i in range(n):
            o = offs[i]
            if abs(o) < 1e-9 or np.hypot(*(q[i] - ring[i])) < 1e-9:
                continue
            j, h = (i + 1) % n, (i - 1) % n
            s_ = flat_s[i] if offs[h] * o < 0 else starts[i]
            e_ = flat_e[i] if offs[j] * o < 0 else ends[j]
            ok = (e_ - s_) @ d[i] > 1e-9 and Polygon([ring[i], q[i], e_, s_]).is_valid
            if not ok or not put([ring[i], q[i], e_, s_], o < 0):
                put([ring[i], q[i], flat_e[i], flat_s[i]], o < 0)      # collapsed edge: plain rectangle
        for i in range(n):                                  # bevelled corners: the triangle under the bevel
            h = (i - 1) % n
            if bevel[i] and offs[h] * offs[i] >= 0 and (abs(offs[h]) > 1e-9 or abs(offs[i]) > 1e-9):
                put([ring[i], ends[i], starts[i]], min(offs[h], offs[i]) < 0)
    out = poly
    if cut:
        out = out.difference(shapely.union_all(cut))
    if add:
        out = out.union(shapely.union_all(add))
    return out


def ring_edge_arrays(poly: Polygon):
    """Return list of (ring_coords(n,2), is_exterior) for an oriented polygon."""
    poly = orient(poly, sign=1.0)
    out = [(np.asarray(poly.exterior.coords)[:-1], True)]
    for h in poly.interiors:
        out.append((np.asarray(h.coords)[:-1], False))
    return out


def outward_normals(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit direction, outward normal and length of each edge of an oriented ring
    (exterior CCW / hole CW => right-hand normal points out of the building)."""
    d = np.roll(ring, -1, axis=0) - ring
    L = np.hypot(d[:, 0], d[:, 1])
    du = d / np.maximum(L, 1e-12)[:, None]
    nrm = np.column_stack([du[:, 1], -du[:, 0]])
    return du, nrm, L


def compactness(p) -> float:
    if p is None or p.is_empty or p.length == 0:
        return 0.0
    return float(4 * np.pi * p.area / p.length ** 2)


def densify_boundary(g, step: float) -> np.ndarray:
    """Sample points along all rings every `step` metres."""
    pts = []
    for p in polygons_of(g):
        for ring in [p.exterior, *p.interiors]:
            L = ring.length
            if L == 0:
                continue
            t = np.arange(0, L, step)
            pts.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, t)))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def boundary_distances(points: np.ndarray, g) -> np.ndarray:
    """Distance from points to the boundary of geometry g."""
    if len(points) == 0:
        return np.zeros(0)
    b = g.boundary
    return shapely.distance(shapely.points(points), b)


def count_acute(g, max_deg: float = 15.0) -> int:
    """Vertices whose two edges enclose less than max_deg (spikes and knife-edge notches)."""
    k = 0
    for p in polygons_of(g):
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)[:-1]
            if len(c) < 3:
                continue
            a = np.roll(c, 1, axis=0) - c
            b = np.roll(c, -1, axis=0) - c
            den = np.maximum(np.hypot(a[:, 0], a[:, 1]) * np.hypot(b[:, 0], b[:, 1]), 1e-12)
            ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / den, -1, 1)))
            k += int((ang < max_deg).sum())
    return k


def count_vertices(g) -> int:
    return int(sum(len(p.exterior.coords) - 1 + sum(len(h.coords) - 1 for h in p.interiors) for p in polygons_of(g)))
