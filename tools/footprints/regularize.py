"""Boundary regularization with per-building model selection (Stage 5).

Candidates: {orthogonal, orthogonal+45, hybrid} x {sequential assembly,
graph-cut arrangement} + circle. Selection by BIC (MDL proxy) among
candidates whose robust Hausdorff distance to the traced boundary is
admissible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import networkx as nx
import shapely
import shapely.affinity
import shapely.errors
from shapely.geometry import Polygon, LineString, MultiLineString
from shapely.geometry.polygon import orient

from .geom import clean_ring, polygons_of, largest_polygon, densify_boundary, compactness


@dataclass
class Line:
    pts: np.ndarray            # boundary points supporting the line
    u: np.ndarray              # unit direction
    off: float                 # offset along normal n = (-u_y, u_x)
    kind: str = "free"         # ortho / diag / free
    i0: int = 0                # first/last ring index (for junctions)
    i1: int = 0

    @property
    def n(self) -> np.ndarray:
        return np.array([-self.u[1], self.u[0]])

    @property
    def p(self) -> np.ndarray:
        return self.n * self.off

    def extent(self) -> tuple[float, float]:
        t = self.pts @ self.u
        return float(t.min()), float(t.max())

    @property
    def length(self) -> float:
        a, b = self.extent()
        return b - a


@dataclass
class RegResult:
    polygon: Polygon | None
    model: str
    assembly: str
    rms: float
    max_dev: float
    status: int                      # 0 ok, 1 fallback
    orientation_deg: float
    candidates: list = field(default_factory=list)
    notes: list = field(default_factory=list)      # e.g. COURT_IRREGULAR (see _regularize)


# ------------------------------------------------------------------ lines
def _tls(pts: np.ndarray):
    c = pts.mean(0)
    if len(pts) < 2:
        return c, np.array([1.0, 0.0]), 0.0
    cov = np.cov((pts - c).T) if len(pts) > 2 else np.outer(pts[1] - pts[0], pts[1] - pts[0])
    w, v = np.linalg.eigh(cov)
    u = v[:, 1]
    n = np.array([-u[1], u[0]])
    res = np.abs((pts - c) @ n)
    return c, u, float(res.max(initial=0.0))


def _split(pts: np.ndarray, tol: float) -> list[tuple[int, int]]:
    """Iterative end-point split on an open polyline; returns index ranges [a,b]."""
    stack = [(0, len(pts) - 1)]
    out = []
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            out.append((a, b))
            continue
        p, q = pts[a], pts[b]
        d = q - p
        L = np.hypot(*d)
        seg = pts[a:b + 1]
        if L < 1e-9:
            dist = np.hypot(*(seg - p).T)
        else:
            dist = np.abs((seg[:, 0] - p[0]) * d[1] - (seg[:, 1] - p[1]) * d[0]) / L
        i = int(np.argmax(dist))
        if dist[i] > tol:
            stack.append((a, a + i))
            stack.append((a + i, b))
        else:
            out.append((a, b))
    return sorted(out)


def extract_lines(ring: np.ndarray, tol: float, min_pts: int, min_len: float,
                  return_segments: bool = False):
    """Split-and-merge line extraction on a closed ring of boundary points."""
    n = len(ring)
    if n < 4:
        return ([], ring, []) if return_segments else []
    c = ring.mean(0)
    start = int(np.argmax(np.hypot(*(ring - c).T)))
    order = np.r_[np.arange(start, n), np.arange(0, start), start]
    pts = ring[order]
    segs = _split(pts, tol)
    # merge pass: linear greedy sweeps (O(n) each) instead of best-pair search
    for _ in range(4):
        out_segs = [segs[0]]
        changed = False
        for sg in segs[1:]:
            a = out_segs[-1][0]
            b = sg[1]
            _, _, r = _tls(pts[a:b + 1])
            if r <= tol:
                out_segs[-1] = (a, b)
                changed = True
            else:
                out_segs.append(sg)
        segs = out_segs
        if not changed or len(segs) < 2:
            break
    # exact best-pair merging once the problem is small
    merged = len(segs) <= 300
    while merged and len(segs) > 1:
        merged = False
        best, bi = None, -1
        for i in range(len(segs) - 1):
            a, _ = segs[i]
            _, b = segs[i + 1]
            _, _, r = _tls(pts[a:b + 1])
            if r <= tol and (best is None or r < best):
                best, bi = r, i
        if bi >= 0:
            segs[bi] = (segs[bi][0], segs[bi + 1][1])
            del segs[bi + 1]
            merged = True
    lines = []
    for a, b in segs:
        sp = pts[a:b + 1]
        if len(sp) < 2:
            continue
        cc, u, _ = _tls(sp)
        if (sp[-1] - sp[0]) @ u < 0:      # follow ring traversal order
            u = -u
        ln = Line(sp, u, float(cc @ np.array([-u[1], u[0]])), "free", a, b)
        if len(sp) >= min_pts and ln.length >= min_len:
            lines.append(ln)
    return (lines, pts, segs) if return_segments else lines


# ------------------------------------------------------------------ directions
def dominant_direction(lines_all: list[Line], ridge_dirs: list[tuple[float, float]] | None = None) -> float:
    """Length-weighted 1-degree histogram of directions modulo 90 (+ ridges x2)."""
    ang, w = [], []
    for ln in lines_all:
        ang.append(np.degrees(np.arctan2(ln.u[1], ln.u[0])) % 90.0)
        w.append(ln.length)
    for az, L in (ridge_dirs or []):
        ang.append(az % 90.0)
        w.append(2.0 * L)
    if not ang:
        return 0.0
    ang, w = np.asarray(ang), np.asarray(w)
    hist = np.zeros(90)
    np.add.at(hist, np.floor(ang).astype(int) % 90, w)
    k = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
    sm = np.zeros(90)
    for i, kv in enumerate(k):
        sm += kv * np.roll(hist, i - 2)
    peak = float(np.argmax(sm)) + 0.5
    diff = (ang - peak + 45) % 90 - 45
    sel = np.abs(diff) <= 5
    if sel.any():
        peak = peak + float(np.average(diff[sel], weights=w[sel]))
    return peak % 90.0


def _snap_ok(ln: Line, dev_deg: float, max_deg: float, max_shift: float) -> bool:
    """A snap is allowed if it rotates the line by <= max_deg AND moves its ends by <= max_shift."""
    return dev_deg <= max_deg and 0.5 * ln.length * np.sin(np.radians(dev_deg)) <= max_shift


def _forced(lines: list[Line], theta0: float, model: str, P, max_shift: float, free_min_len: float,
            s95: float = 0.0) -> bool:
    """True if the model would have to rotate a long, point-supported line beyond the snapping
    rule (ortho: to 0/90 deg; ortho45: to the nearest 45 deg direction). Lines whose boundary
    vertices are far apart span a no-return gap (glass, dark roof): they are not evidence of a
    slanted wall and never force a model out."""
    for ln in lines:
        if ln.length < free_min_len:
            continue
        if s95 > 0 and len(ln.pts) >= 2 and ln.length / (len(ln.pts) - 1) > 1.5 * s95:
            continue
        a = np.degrees(np.arctan2(ln.u[1], ln.u[0])) % 180.0
        rel = (a - theta0) % 90.0
        dev_o = min(rel, 90 - rel)
        # only walls moderately off the grid are "forced": steeper lines (corner chamfers of the
        # alpha shape, real diagonal walls) are left to the fit / admissibility test
        if model == "ortho" and dev_o < 22.5 and not _snap_ok(ln, dev_o, P.snap_ortho_deg, max_shift):
            return True
        if model == "ortho45":
            rel45 = (a - theta0) % 45.0
            dev_d = min(rel45, 45 - rel45)
            if dev_d < 15.0 and not (_snap_ok(ln, dev_o, P.snap_ortho_deg, max_shift)
                                     or _snap_ok(ln, dev_d, P.snap_diag_deg, max_shift)):
                return True
    return False


def _snap(lines: list[Line], theta0: float, model: str, ortho_deg: float, diag_deg: float,
          diag_min_len: float, free_min_len: float = 2.5, max_shift: float = np.inf,
          short_axis: bool = True, diag_short_len: float | None = None,
          long_diag_len: float = 4.0) -> list[Line]:
    if diag_short_len is not None and diag_short_len < diag_min_len and model in ("ortho45", "hybrid"):
        for ln in lines:                      # a real diagonal wall in this ring?
            if ln.length < long_diag_len:
                continue
            a = np.degrees(np.arctan2(ln.u[1], ln.u[0])) % 180.0
            rel, rel45 = (a - theta0) % 90.0, (a - theta0) % 45.0
            dev_o, dev_d = min(rel, 90 - rel), min(rel45, 45 - rel45)
            if dev_d < dev_o and _snap_ok(ln, dev_d, diag_deg, max_shift):
                diag_min_len = diag_short_len
                break
    out = []
    for ln in lines:
        a = np.degrees(np.arctan2(ln.u[1], ln.u[0])) % 180.0
        rel = (a - theta0) % 90.0
        dev_o = min(rel, 90 - rel)
        rel45 = (a - theta0) % 45.0
        dev_d = min(rel45, 45 - rel45)
        tgt, kind = None, "free"
        if model == "ortho":
            tgt, kind = theta0 + 90.0 * np.round((a - theta0) / 90.0), "ortho"
        elif model == "ortho45":
            tgt = theta0 + 45.0 * np.round((a - theta0) / 45.0)
            kind = "ortho" if dev_o <= dev_d + 1e-9 and dev_o < 22.5 else "diag"
            if kind == "diag" and ln.length < diag_min_len:
                continue          # short diagonal = rounded (reflex) corner of the alpha shape
        elif model == "hybrid":
            # a short line's direction is dominated by noise: it snaps to the nearest main axis
            # when it is closer to an axis than to a diagonal; only long lines (precise
            # directions) keep a measured off-grid angle. Dropping short noisy step lines made
            # sequential assembly bridge them with false diagonals.
            # This short-line rule is a generalisation policy (Params.snap_short_axis): it is not
            # bound by snap_max_shift; a line under free_min_len moves its ends by < 0.5 m.
            if _snap_ok(ln, dev_o, ortho_deg, max_shift) or (short_axis and ln.length < free_min_len
                                                              and dev_o < 22.5
                                                              and not _snap_ok(ln, dev_d, diag_deg, max_shift)):
                tgt, kind = theta0 + 90.0 * np.round((a - theta0) / 90.0), "ortho"
            elif _snap_ok(ln, dev_d, diag_deg, max_shift) and ln.length >= diag_min_len:
                tgt, kind = theta0 + 45.0 * np.round((a - theta0) / 45.0), "diag"
        if tgt is None:
            # short unsnapped lines are corner rounding of the alpha shape: drop them
            # so that the neighbouring lines intersect at a proper corner
            if ln.length >= free_min_len:
                out.append(Line(ln.pts, ln.u.copy(), ln.off, "free", ln.i0, ln.i1))
            continue
        t = np.radians(tgt)
        u = np.array([np.cos(t), np.sin(t)])
        if u @ ln.u < 0:
            u = -u
        nrm = np.array([-u[1], u[0]])
        out.append(Line(ln.pts, u, float(np.median(ln.pts @ nrm)), kind, ln.i0, ln.i1))
    return out


def _parallel(a: Line, b: Line, deg: float = 1.0) -> bool:
    return abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]) < np.sin(np.radians(deg))


def _merge_collinear(lines: list[Line], tol: float, cyclic: bool = True) -> list[Line]:
    if len(lines) < 2:
        return lines
    out = list(lines)
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i in range(len(out) if cyclic else len(out) - 1):
            j = (i + 1) % len(out)
            if i == j:
                break
            a, b = out[i], out[j]
            if _parallel(a, b) and a.u @ b.u > 0:
                offb = float(np.median(b.pts @ a.n))
                if abs(offb - a.off) <= tol:
                    pts = np.vstack([a.pts, b.pts])
                    if a.kind == "free":
                        cc, u, _ = _tls(pts)
                        if u @ a.u < 0:
                            u = -u
                        m = Line(pts, u, float(cc @ np.array([-u[1], u[0]])), "free", a.i0, b.i1)
                    else:
                        m = Line(pts, a.u, float(np.median(pts @ a.n)), a.kind, a.i0, b.i1)
                    out[i] = m
                    del out[j]
                    changed = True
                    break
    return out


# ------------------------------------------------------------------ assembly
def _intersect(a: Line, b: Line):
    d1, d2 = a.u, b.u
    p1, p2 = a.p, b.p
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def _foot(line: Line, pt: np.ndarray) -> np.ndarray:
    return line.p + line.u * (pt @ line.u)


def assemble_sequential(lines: list[Line], min_angle_deg: float = 15.0) -> Polygon | None:
    m = len(lines)
    if m < 3:
        return None
    verts = []
    for i in range(m):
        a, b = lines[i], lines[(i + 1) % m]
        J = 0.5 * (a.pts[-1] + b.pts[0])
        ang = np.degrees(np.arcsin(min(1.0, abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]))))
        x = _intersect(a, b) if ang >= min_angle_deg else None
        span = max(3.0, 0.5 * (a.length + b.length))
        if x is not None and np.hypot(*(x - J)) <= span:
            verts.append(x)
        else:
            # perpendicular connector through the junction
            fa = _foot(a, J)
            conn = Line(np.vstack([J, J]), a.n.copy(), float(J @ np.array([-a.n[1], a.n[0]])))
            xb = _intersect(conn, b)
            verts.append(fa)
            verts.append(xb if xb is not None else _foot(b, J))
    ring = clean_ring(np.asarray(verts), min_edge=1e-3)
    if len(ring) < 3:
        return None
    p = Polygon(ring)
    if not p.is_valid:
        p = largest_polygon(shapely.make_valid(p))
    return p


def assemble_graphcut(lines: list[Line], alpha: shapely.Geometry, extra: list[Polygon],
                      extend: float, r: float, c: float) -> Polygon | None:
    """Label faces of the line arrangement building/outside with a min-cut."""
    if len(lines) < 3:
        return None
    domain = alpha.buffer(2 * r, join_style="mitre")
    segs = []
    for ln in lines:
        t0, t1 = ln.extent()
        a = ln.p + ln.u * (t0 - extend)
        b = ln.p + ln.u * (t1 + extend)
        segs.append(LineString([a, b]))
    for p in extra:
        if p is not None and not p.is_empty:
            segs.append(p.boundary)
    segs.append(domain.boundary)
    net = shapely.union_all(segs + [], grid_size=1e-4)
    faces = [f for f in polygons_of(shapely.polygonize(shapely.get_parts(net)))
             if f.area > 1e-4 and domain.contains(f.representative_point())]
    if len(faces) < 1 or len(faces) > 6000:
        return None
    F = np.array(faces, dtype=object)
    A = shapely.area(F)
    cov = shapely.area(shapely.intersection(F, alpha)) / np.maximum(A, 1e-12)
    A_tot = max(alpha.area, 1e-6)
    P_tot = max(alpha.length, 1e-6)
    D_b = c * A * (1 - cov) / A_tot
    D_o = c * A * cov / A_tot
    # faces touching the domain boundary pay boundary cost when labelled building
    bnd = shapely.boundary(F)
    on_dom = shapely.length(shapely.intersection(bnd, domain.boundary))
    D_b = D_b + (1 - c) * on_dom / P_tot
    G = nx.DiGraph()
    G.add_node("S")
    G.add_node("T")
    for i in range(len(F)):
        G.add_edge("S", i, capacity=float(D_o[i]))     # cut => outside
        G.add_edge(i, "T", capacity=float(D_b[i]))     # cut => building
    tree = shapely.STRtree(F)
    pa, pb = tree.query(F, predicate="touches")
    sel = pa < pb
    pa, pb = pa[sel], pb[sel]
    if len(pa):
        shared = shapely.length(shapely.intersection(bnd[pa], bnd[pb]))
        for i, j, L in zip(pa, pb, shared):
            if L > 1e-6:
                w = float((1 - c) * L / P_tot)
                G.add_edge(int(i), int(j), capacity=w)
                G.add_edge(int(j), int(i), capacity=w)
    _, (S, _) = nx.minimum_cut(G, "S", "T")
    bld = [F[i] for i in S if i != "S"]
    if not bld:
        return None
    g = shapely.union_all(bld, grid_size=1e-4)
    return largest_polygon(g)


# ------------------------------------------------------------------ circle
def fit_circle(pts: np.ndarray):
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    R = np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-12))
    return cx, cy, R


def circle_polygon(cx, cy, R, seg_len: float = 1.0) -> Polygon:
    n = max(24, int(np.ceil(2 * np.pi * R / seg_len)))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return Polygon(np.column_stack([cx + R * np.cos(t), cy + R * np.sin(t)]))


# ------------------------------------------------------------------ arcs
@dataclass
class Arc:
    """Circular boundary section between straight walls (bay, stair tower, rounded corner)."""
    cx: float
    cy: float
    R: float
    sweep: float               # signed radians, + = counter-clockwise around the centre
    i0: int                    # ring-index range of the supporting boundary points
    i1: int
    pts: np.ndarray

    @property
    def c(self) -> np.ndarray:
        return np.array([self.cx, self.cy])

    def angle(self, p: np.ndarray) -> float:
        return float(np.arctan2(p[1] - self.cy, p[0] - self.cx))

    def at(self, a: float) -> np.ndarray:
        return self.c + self.R * np.array([np.cos(a), np.sin(a)])


def _corner_rms(rp: np.ndarray) -> float:
    """RMS of the best two-line (sharp corner) fit, split at the point farthest from the chord."""
    p, q = rp[0], rp[-1]
    d = q - p
    L = max(np.hypot(*d), 1e-9)
    k = int(np.argmax(np.abs((rp[:, 0] - p[0]) * d[1] - (rp[:, 1] - p[1]) * d[0]) / L))
    k = min(max(k, 2), len(rp) - 3)
    res = []
    for part in (rp[:k + 1], rp[k:]):
        c, u, _ = _tls(part)
        n = np.array([-u[1], u[0]])
        res.append((part - c) @ n)
    r = np.concatenate(res)
    return float(np.sqrt(np.mean(r ** 2)))


def detect_arcs(pts: np.ndarray, segs: list[tuple[int, int]], tol: float, s: float,
                r_min: float = 1.2, r_max: float = 30.0, min_sweep_deg: float = 60.0,
                min_len: float = 3.0, allow_concave: bool = False) -> list[Arc]:
    """Arcs = runs of >= 3 short split-and-merge chords turning consistently one way
    whose points fit a circle far better than a sharp corner."""
    if len(segs) < 3:
        return []
    a_idx = np.array([a for a, _ in segs])
    b_idx = np.array([b for _, b in segs])
    d = pts[b_idx] - pts[a_idx]
    L = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(d[:, 1], d[:, 0])
    turn = np.degrees((th[1:] - th[:-1] + np.pi) % (2 * np.pi) - np.pi)
    seg_max = max(4.0, 8 * s)
    ok = (np.abs(turn) >= 3.0) & (np.abs(turn) <= 65.0) & (L[:-1] <= seg_max) & (L[1:] <= seg_max)
    arcs, i = [], 0
    while i < len(turn):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(turn) and ok[j + 1] and np.sign(turn[j + 1]) == np.sign(turn[i]):
            j += 1
        s0, s1 = i, j + 1                       # segments s0..s1 form the run
        i = j + 1
        # the run's end chords often bridge into the neighbouring wall: try trimmed runs too
        for a0, a1 in ((s0, s1), (s0 + 1, s1), (s0, s1 - 1), (s0 + 1, s1 - 1)):
            if a1 - a0 < 2:
                continue
            arc = _fit_arc(pts, int(a_idx[a0]), int(b_idx[a1]), tol, s, r_min, r_max, min_sweep_deg, min_len)
            if arc is not None:
                # the exterior ring is CCW: an outward bulge (bay, tower) sweeps positively
                if arc.sweep > 0 or allow_concave:
                    arcs.append(arc)
                break
    return arcs


def _fit_arc(pts, ia, ib, tol, s, r_min, r_max, min_sweep_deg, min_len):
    rp = pts[ia:ib + 1]
    if len(rp) < 6:
        return None
    cx, cy, R = fit_circle(rp)
    if not (r_min <= R <= r_max):
        return None
    res = np.abs(np.hypot(rp[:, 0] - cx, rp[:, 1] - cy) - R)
    rms = float(np.sqrt(np.mean(res ** 2)))
    if res.max() > tol or rms > 0.5 * tol:
        return None
    ang = np.unwrap(np.arctan2(rp[:, 1] - cy, rp[:, 0] - cx))
    sweep = float(ang[-1] - ang[0])
    if abs(np.degrees(sweep)) < min_sweep_deg or abs(sweep) * R < max(min_len, 6 * s):
        return None
    if np.any(np.diff(ang) * np.sign(sweep) < -0.1):   # must progress around the centre
        return None
    if rms > 0.7 * _corner_rms(rp):                     # clearly better than a sharp corner
        return None
    return Arc(float(cx), float(cy), float(R), sweep, ia, ib, rp)


def _line_circle(line: Line, arc: Arc, near: np.ndarray):
    """Intersection of a line with the arc's circle closest to `near` (or None)."""
    p, u = line.p, line.u
    w = p - arc.c
    b = w @ u
    disc = b * b - (w @ w - arc.R ** 2)
    if disc < 0:
        return None
    sq = np.sqrt(disc)
    cand = [p + (-b - sq) * u, p + (-b + sq) * u]
    return min(cand, key=lambda q: np.hypot(*(q - near)))


def _junction(a, b, min_angle_deg: float) -> list[np.ndarray]:
    """Vertices joining element a to element b (Line or Arc), in ring order."""
    if isinstance(a, Line) and isinstance(b, Line):
        J = 0.5 * (a.pts[-1] + b.pts[0])
        ang = np.degrees(np.arcsin(min(1.0, abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]))))
        x = _intersect(a, b) if ang >= min_angle_deg else None
        span = max(3.0, 0.5 * (a.length + b.length))
        if x is not None and np.hypot(*(x - J)) <= span:
            return [x]
        fa = _foot(a, J)
        conn = Line(np.vstack([J, J]), a.n.copy(), float(J @ np.array([-a.n[1], a.n[0]])))
        xb = _intersect(conn, b)
        return [fa, xb if xb is not None else _foot(b, J)]
    if isinstance(a, Line) and isinstance(b, Arc):
        start = b.at(b.angle(b.pts[0]))
        x = _line_circle(a, b, start)
        if x is not None and np.hypot(*(x - start)) <= max(1.5, 0.5 * b.R):
            return [x]
        return [_foot(a, start), start]
    if isinstance(a, Arc) and isinstance(b, Line):
        end = a.at(a.angle(a.pts[-1]))
        x = _line_circle(b, a, end)
        if x is not None and np.hypot(*(x - end)) <= max(1.5, 0.5 * a.R):
            return [x]
        return [end, _foot(b, end)]
    return [a.at(a.angle(a.pts[-1])), b.at(b.angle(b.pts[0]))]


def _arc_samples(arc: Arc, p_start: np.ndarray, p_end: np.ndarray) -> list[np.ndarray]:
    """Interior points of the arc between two junction points, following its sweep."""
    a0, a1 = arc.angle(p_start), arc.angle(p_end)
    if arc.sweep > 0:
        delta = (a1 - a0) % (2 * np.pi)
    else:
        delta = -((a0 - a1) % (2 * np.pi))
    if abs(delta) > abs(arc.sweep) + np.pi / 2:      # junctions inconsistent: keep fitted span
        a0 = arc.angle(arc.pts[0])
        delta = arc.sweep
    step = max(0.5, min(1.0, 0.2 * arc.R))
    n = max(2, int(np.ceil(abs(delta) * arc.R / step)))
    return [arc.at(a0 + delta * k / n) for k in range(1, n)]


def assemble_with_arcs(elems: list, min_angle_deg: float = 15.0):
    """Sequential assembly over an ordered ring of Lines and Arcs.

    Returns (chord polygon, runs): each arc is collapsed to the chord between its two
    junction vertices so the polygon can go through the normal cleanup (spikes, jogs,
    short edges) without flattening the arc; `runs` = [(arc, start_vertex, end_vertex)]
    re-inserted afterwards by _insert_arcs."""
    m = len(elems)
    if m < 3 or sum(isinstance(e, Line) for e in elems) < 2:
        return None, []
    J = [_junction(elems[i], elems[(i + 1) % m], min_angle_deg) for i in range(m)]
    verts, runs = [], []
    for i in range(m):
        e = elems[i]
        if isinstance(e, Arc):
            runs.append((e, np.asarray(J[i - 1][-1]), np.asarray(J[i][0])))
        verts += J[i]
    ring = clean_ring(np.asarray(verts), min_edge=1e-3)
    if len(ring) < 3:
        return None, []
    p = Polygon(ring)
    if not p.is_valid:
        p = largest_polygon(shapely.make_valid(p))
    return p, runs


def _insert_arcs(poly: Polygon, runs: list, tol: float,
                 min_angle_deg: float = 0.0) -> tuple[Polygon | None, int]:
    """Put the arcs back between their (cleaned) chord end vertices.
    Returns (polygon, number of arc edges) or (None, 0) if a chord did not survive."""
    if poly is None or poly.is_empty:
        return None, 0
    poly = orient(poly, 1.0)
    ring = np.asarray(poly.exterior.coords)[:-1]
    n_edges = 0
    for arc, ps, pe in runs:
        di = np.hypot(*(ring - ps).T)
        dj = np.hypot(*(ring - pe).T)
        i, j = int(np.argmin(di)), int(np.argmin(dj))
        if di[i] > tol or dj[j] > tol or j != (i + 1) % len(ring):
            return None, 0
        smp = _arc_samples(arc, ring[i], ring[j])
        ring = np.insert(ring, i + 1, np.asarray(smp), axis=0)
        n_edges += len(smp) + 1
    if min_angle_deg > 0:
        # the chord polygon is already spike-free: a sharp angle now means the arc
        # meets its wall badly -> reject the arc candidate
        a = np.roll(ring, 1, axis=0) - ring
        b = np.roll(ring, -1, axis=0) - ring
        cosang = (a * b).sum(1) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-12)
        if np.degrees(np.arccos(np.clip(cosang, -1, 1))).min() < min_angle_deg:
            return None, 0
    out = Polygon(ring, [h.coords for h in poly.interiors])
    if not out.is_valid:
        out = largest_polygon(shapely.make_valid(out))
    if out is None or out.is_empty or out.area <= 0:
        return None, 0
    return out, n_edges


# ------------------------------------------------------------------ scoring
def _dir_params(v: np.ndarray, theta0: float, model: str) -> int:
    """Parameters of one edge direction: 1 if it lies on the model's grid, else 2."""
    allowed = 90.0 if model in ("ortho", "hybrid") else 45.0
    a = np.degrees(np.arctan2(v[1], v[0])) % 180.0
    rel = (a - theta0) % allowed
    snapped = min(rel, allowed - rel) < 0.5
    if model == "hybrid":
        r45 = (a - theta0) % 45.0
        snapped |= min(r45, 45 - r45) < 0.5
    return 1 if snapped else 2


def _edge_params(poly: Polygon, theta0: float, model: str) -> int:
    k = 1
    allowed = 90.0 if model in ("ortho", "hybrid") else 45.0
    for ring in [poly.exterior, *poly.interiors]:
        c = np.asarray(ring.coords)
        d = np.diff(c, axis=0)
        a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.0
        rel = (a - theta0) % allowed
        dev = np.minimum(rel, allowed - rel)
        snapped = dev < 0.5
        if model == "hybrid":
            rel45 = (a - theta0) % 45.0
            snapped |= np.minimum(rel45, 45 - rel45) < 0.5
        k += int(snapped.sum()) + 2 * int((~snapped).sum())
    return k


def score_candidate(poly: Polygon, bpts: np.ndarray, alpha: shapely.Geometry, sigma0: float,
                    step: float) -> dict:
    d = shapely.distance(shapely.points(bpts), poly.boundary)
    n = len(d)
    rss = float(np.sum(d ** 2) + n * sigma0 ** 2)
    back = densify_boundary(poly, step)
    db = shapely.distance(shapely.points(back), alpha.boundary) if len(back) else np.zeros(1)
    h95 = float(max(np.percentile(d, 95), np.percentile(db, 95)))
    inter = poly.intersection(alpha).area
    uni = poly.union(alpha).area
    return dict(rss=rss, n=n, rms=float(np.sqrt(np.mean(d ** 2))), max=float(d.max(initial=0.0)),
                h95=h95, iou=inter / uni if uni > 0 else 0.0)


def _isect(p1, d1, p2, d2):
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def remove_jogs(ring: np.ndarray, max_jog: float, max_step: float) -> np.ndarray:
    """Collapse small steps: a short edge between two parallel, same-sense edges
    whose offset differs by < max_step is removed and the two edges are merged
    onto their length-weighted line; the neighbouring corners are re-intersected."""
    for _ in range(len(ring)):
        n = len(ring)
        if n < 6:
            break
        e = np.roll(ring, -1, axis=0) - ring
        L = np.hypot(e[:, 0], e[:, 1])
        d = e / np.maximum(L, 1e-12)[:, None]
        done = False
        for i in np.argsort(L):
            if L[i] >= max_jog:
                break
            a, b = (i - 1) % n, (i + 1) % n
            if d[a] @ d[b] < np.cos(np.radians(5)):
                continue
            # merged line: length-weighted direction (a short edge must not rotate a long wall)
            # through the length-weighted offset of the two edges' midpoints
            u = d[a] * L[a] + d[b] * L[b]
            u = u / max(np.hypot(*u), 1e-12)
            nrm = np.array([-u[1], u[0]])
            ma, mb = ring[a] + 0.5 * e[a], ring[b] + 0.5 * e[b]
            oa, ob = ma @ nrm, mb @ nrm
            if abs(oa - ob) > max_step:
                continue
            off = (oa * L[a] + ob * L[b]) / (L[a] + L[b])
            base = nrm * off
            # fidelity: no vertex of the two merged edges may move more than max_step
            ends = np.array([ring[a], ring[i], ring[b], ring[(b + 1) % n]])
            if np.abs(ends @ nrm - off).max() > max_step + 1e-9:
                continue
            pa, pb = (a - 1) % n, (b + 1) % n
            # new corners with the edges before a and after b
            c1 = _isect(base, u, ring[pa], d[pa])
            c2 = _isect(base, u, ring[pb], d[pb])
            if c1 is None or c2 is None:
                continue
            if (np.hypot(*(c1 - ring[a])) > max_jog + max_step
                    or np.hypot(*(c2 - ring[pb])) > max_jog + max_step):
                continue                                  # a corner would slide along its wall
            keep = [k for k in range(n) if k not in (a, i, b, (b + 1) % n)]
            # vertices: ... pa -> a(start of edge a) ... ; rebuild in order
            new = []
            for k in range(n):
                if k == a:
                    new.append(c1)
                elif k in (i, b):
                    continue
                elif k == (b + 1) % n:
                    new.append(c2)
                else:
                    new.append(ring[k])
            cand = np.asarray(new)
            if len(cand) >= 3 and Polygon(cand).is_valid:
                ring = cand
                done = True
                break
        if not done:
            break
    return ring


def _line_isect(p, d, q, e):
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-9:
        return None
    t_ = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t_ * d


def destair(ring: np.ndarray, max_step: float, tol: float, min_edges: int = 3,
            evidence: np.ndarray | None = None, noise: float = 0.1) -> np.ndarray:
    """Replace staircases by one straight edge.

    A staircase is a run of >= min_edges consecutive short edges (< max_step) that turn
    alternately left and right by roughly 90 deg, whose corners all lie within
    max(tol, 0.6 * longest step) of one straight line that is oblique (> 10 deg) to the steps.
    It is what snapping an oblique wall to a rectilinear grid produces. The fitted line is
    intersected with the edges before and after the run.

    With `evidence` (the traced boundary points), each staircase is judged locally: it is only
    replaced if the boundary points around it lie as close to the straight line as to the steps
    (median distance, within `noise`; a stretch with fewer than five boundary points has no
    evidence for its steps and is straightened). Real stepped facades are followed by the points and
    are kept, whatever the size of the building."""
    for _ in range(len(ring)):
        n = len(ring)
        if n < min_edges + 3:
            break
        e = np.roll(ring, -1, axis=0) - ring              # edge k: v_k -> v_k+1
        L = np.hypot(e[:, 0], e[:, 1])
        if (L < max_step).all():
            break
        ang = np.arctan2(e[:, 1], e[:, 0])
        turn = np.degrees((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi)   # at v_k+1
        s0 = int(np.flatnonzero(L >= max_step)[0])       # start the scan on a long edge
        order = [(s0 + k) % n for k in range(n)]
        done = False
        k = 0
        while k < n and not done:
            i = order[k]
            if L[i] >= max_step:
                k += 1
                continue
            m = k
            while (m + 1 < n and L[order[m + 1]] < max_step and 60 <= abs(turn[order[m]]) <= 120
                   and (m == k or np.sign(turn[order[m]]) == -np.sign(turn[order[m - 1]]))):
                m += 1
            run = [order[x] for x in range(k, m + 1)]
            k = m + 1
            if len(run) < min_edges:
                continue
            vid = [run[0]] + [(r + 1) % n for r in run]   # corners v_i .. v_j+1
            pts = ring[vid]
            c = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - c)
            u = vt[0]
            nrm = np.array([-u[1], u[0]])
            if np.abs((pts - c) @ nrm).max() > max(tol, 0.6 * L[run].max()):
                continue
            step_dir = np.degrees(ang[run[0]]) % 90.0
            line_dir = np.degrees(np.arctan2(u[1], u[0])) % 90.0
            if min(abs(step_dir - line_dir), 90 - abs(step_dir - line_dir)) <= 10.0:
                continue                                  # a jog along the axis, not a stair
            if evidence is not None and len(evidence):
                # only boundary points along the staircase itself: projecting inside its span
                # (ends excluded) and within one step of the fitted line -- points of the
                # adjoining walls are close to both shapes and would dilute the test
                lmax = float(L[run].max())
                tq = (evidence - c) @ u
                nq = (evidence - c) @ nrm
                t0, t1 = sorted(((pts[0] - c) @ u, (pts[-1] - c) @ u))
                sel = (tq > t0 + 0.25 * lmax) & (tq < t1 - 0.25 * lmax) & (np.abs(nq) <= lmax)
                near = evidence[sel]
                if len(near) >= 5:
                    stair = LineString(pts)
                    ln = LineString([c + t0 * u, c + t1 * u])
                    d_st = shapely.distance(shapely.points(near), stair)
                    d_ln = shapely.distance(shapely.points(near), ln)
                    if np.median(d_ln) > np.median(d_st) + noise:
                        continue                          # the points follow the steps: real
            prev_e, next_e = (run[0] - 1) % n, (run[-1] + 1) % n
            A = _line_isect(c, u, ring[prev_e], e[prev_e])
            B = _line_isect(c, u, ring[next_e], e[next_e])
            if A is None or np.hypot(*(A - pts[0])) > 2 * max_step:
                A = c + ((pts[0] - c) @ u) * u
            if B is None or np.hypot(*(B - pts[-1])) > 2 * max_step:
                B = c + ((pts[-1] - c) @ u) * u
            drop = set(vid)
            new = []
            for x in range(n):
                if x == vid[0]:
                    new += [A, B]
                elif x not in drop:
                    new.append(ring[x])
            cand = np.asarray(new)
            if len(cand) >= 3 and Polygon(cand).is_valid:
                ring = cand
                done = True
        if not done:
            break
    return ring


def cleanup(poly: Polygon, min_edge: float, min_angle_deg: float, max_jog: float = 0.0,
            max_step: float = 0.0, min_hole_area: float = 0.0, stair_step: float = 0.0,
            stair_tol: float = 0.5, stair_min_edges: int = 3, evidence: np.ndarray | None = None,
            noise: float = 0.1) -> Polygon | None:
    if poly is None or poly.is_empty:
        return None
    poly = orient(poly, 1.0)

    def fix(coords):
        ring = clean_ring(np.asarray(coords), min_edge=min_edge)
        if stair_step > 0 and 6 <= len(ring) <= 400:
            ring = clean_ring(destair(ring, stair_step, stair_tol, stair_min_edges, evidence, noise), min_edge=1e-3)
        if max_jog > 0 and 6 <= len(ring) <= 400:
            ring = clean_ring(remove_jogs(ring, max_jog, max_step), min_edge=1e-3)
        # spike removal: interior angle below threshold
        for _ in range(len(ring)):
            if len(ring) <= 3:
                break
            a = np.roll(ring, 1, axis=0) - ring
            b = np.roll(ring, -1, axis=0) - ring
            cosang = (a * b).sum(1) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-12)
            ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            i = int(np.argmin(ang))
            if ang[i] >= min_angle_deg:
                break
            ring = np.delete(ring, i, axis=0)
        return ring
    ext = fix(poly.exterior.coords)
    if len(ext) < 3:
        return None
    holes = [h for h in (fix(r.coords) for r in poly.interiors)
             if len(h) >= 3 and Polygon(h).area >= max(min_hole_area, 1e-6)]
    p = Polygon(ext, holes)
    if not p.is_valid:
        p = largest_polygon(shapely.make_valid(p))
    return p


# ------------------------------------------------------------------ main
def keep_lost_parts(reg: Polygon, alpha: shapely.Geometry, tol: float, min_width: float,
                    min_area: float, simplify: float) -> tuple[Polygon, float, int]:
    """Add back the parts of the traced outline that a shape model left out.

    A model is accepted on the 95th percentile of the boundary distance and on the overlap
    ratio. Both are relative: on a large roof a section of tens of m2 can be left out and the
    fit still passes (review R4: 28 m2 of a 1,300 m2 roof with 800 roof returns in it, 85 m2 of
    a glasshouse). The traced outline only covers where roof returns are, so a part of it that
    lies outside the model outline, is at least `min_width` wide and `min_area` large and reaches
    more than `tol` beyond the model outline is roof that the model dropped. It is joined to
    the model outline with its own traced outline, simplified by `simplify`; the rest of the
    outline keeps its model. Thin strips and small bumps (the ordinary difference between a
    traced and a regular outline) are below the width and area and stay out, also where they
    hang on to a part that is kept.
    Returns (outline, area added, number of parts)."""
    a = largest_polygon(alpha)
    if reg is None or a is None or min_area <= 0:
        return reg, 0.0, 0
    try:
        outside = a.difference(reg)
        comps = polygons_of(outside)
        w = 0.5 * min_width
        add = []
        far = reg.buffer(tol)
        # parts at least min_width wide (mitred, so that a square corner comes back square)
        for c in polygons_of(outside.buffer(-w, join_style="mitre").buffer(w, join_style="mitre")):
            if c.area < min_area or c.difference(far).area < 1.0:      # small, or within the fit tolerance
                continue
            # the left-out part this core belongs to. The core alone can stand apart from the
            # model outline (a section joined to the roof by a neck narrower than min_width), so
            # the part is taken back to the outline: everything of it within the gap of the core.
            # Thin strips further along the outline are within the tolerance and stay out
            q = max(comps, key=lambda g: g.intersection(c).area)
            gap = float(c.distance(reg))
            if gap <= 0.05:                        # the core itself reaches the model outline
                near = polygons_of(c.intersection(q))
            else:
                near = [g for g in polygons_of(q.intersection(c.buffer(gap + 0.5))) if g.intersects(c)]
            if not near:
                continue
            g = max(near, key=lambda x: x.area).simplify(simplify, preserve_topology=True)
            if g.is_valid and not g.is_empty and g.area >= min_area:
                add.append(g)
        if not add:
            return reg, 0.0, 0
        e = 0.05                                   # weld hairline gaps along the junction
        out = shapely.union_all([reg] + add).buffer(e, join_style="mitre").buffer(-e, join_style="mitre")
        out = largest_polygon(out)
        # a part that does not join the outline, or adds next to nothing, is left to the
        # conservation check (it is listed there as building points without output)
        if out is None or out.is_empty or not out.is_valid or out.area - reg.area < 0.5 * min_area:
            return reg, 0.0, 0
        return orient(out, 1.0), float(out.area - reg.area), len(add)
    except shapely.errors.GEOSException:
        return reg, 0.0, 0


def fit_stats(poly: Polygon, alpha: shapely.Geometry) -> tuple[float, float]:
    """RMS and largest distance of the traced boundary vertices to an outline."""
    a = largest_polygon(alpha)
    pts = np.vstack([np.asarray(a.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in a.interiors])
    d = shapely.distance(shapely.points(pts), poly.boundary)
    return float(np.sqrt(np.mean(d ** 2))), float(d.max(initial=0.0))


def regularize(alpha: shapely.Geometry, s: float, s95: float, r: float, params,
               ridge_dirs: list[tuple[float, float]] | None = None,
               theta_hint: float | None = None) -> RegResult:
    """Choose the best regularised outline for a traced boundary (see module docstring).
    Works in local coordinates internally: overlay predicates and line intersections lose
    precision at national coordinates (northings of several million metres)."""
    if alpha is None or alpha.is_empty:
        return RegResult(None, "none", "none", np.nan, np.nan, 1, 0.0)
    x0, y0 = np.floor(alpha.bounds[0]), np.floor(alpha.bounds[1])
    if abs(x0) > 1e4 or abs(y0) > 1e4:
        res = _regularize(shapely.affinity.translate(alpha, -x0, -y0), s, s95, r, params, ridge_dirs, theta_hint)
        if res.polygon is not None:
            res.polygon = shapely.affinity.translate(res.polygon, x0, y0)
        return res
    return _regularize(alpha, s, s95, r, params, ridge_dirs, theta_hint)


def _regularize(alpha: shapely.Geometry, s: float, s95: float, r: float, params,
                ridge_dirs: list[tuple[float, float]] | None = None,
                theta_hint: float | None = None) -> RegResult:
    P = params
    poly = largest_polygon(alpha)
    if poly is None:
        return RegResult(None, "none", "none", np.nan, np.nan, 1, 0.0)
    poly = orient(poly, 1.0)
    tol = P.line_tol_k * s95
    min_len = max(P.line_min_len, P.line_min_len_k * s)
    rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
    ext_lines, ext_pts, ext_segs = extract_lines(rings[0], tol, P.line_min_pts, min_len, return_segments=True)
    ring_lines = [ext_lines] + [extract_lines(rg, tol, P.line_min_pts, min_len) for rg in rings[1:]]
    arcs = (detect_arcs(ext_pts, ext_segs, tol, s, allow_concave=getattr(P, "arc_allow_concave", False))
            if getattr(P, "enable_arcs", True) else [])
    all_lines = [ln for rl in ring_lines for ln in rl]
    theta0 = dominant_direction(all_lines, ridge_dirs) if theta_hint is None else theta_hint
    bpts = np.vstack(rings)
    sigma0 = 0.25 * s
    step = max(0.25, s / 2)
    merge_tol = max(P.merge_offset, P.merge_offset_k * s)
    adm_h = max(P.hausdorff_admissible, P.hausdorff_admissible_k * s)
    cands = []
    max_shift = max(getattr(P, "snap_max_shift", np.inf), getattr(P, "snap_max_shift_k", 0.0) * s95)
    models = [m.strip() for m in getattr(P, "reg_models", "ortho,ortho45,hybrid").split(",") if m.strip()]
    free_min = max(2.5, 6 * s)
    forced = {m: m != "hybrid" and _forced(all_lines, theta0, m, P, max_shift, free_min, s95) for m in models}
    # A short 45 deg line is normally the rounding of a reflex corner by the alpha disc and is
    # dropped (snap_diag_min_len). Along a real diagonal wall it is part of that wall: where the
    # ring has a long diagonal, diagonals down to max(1 m, 4 r) are kept (the disc's chords are
    # shorter than ~2 r). Dropping them made the 45 deg family lose to an axis staircase of
    # 4-5 m steps on a toothed diagonal facade (Lyon H33, round-2 review).
    diag_short = min(P.snap_diag_min_len, max(1.0, 4.0 * r))

    for model in ("ortho", "ortho45", "hybrid"):
        if model not in models or forced[model]:
            continue
        rl = [_merge_collinear(_snap(l, theta0, model, P.snap_ortho_deg, P.snap_diag_deg,
                                     P.snap_diag_min_len, free_min, max_shift,
                                     getattr(P, "snap_short_axis", True), diag_short), merge_tol) for l in ring_lines]
        # sequential assembly per ring
        ext = assemble_sequential(rl[0]) if len(rl[0]) >= 3 else None
        seq = None
        if ext is not None:
            holes = []
            for hl in rl[1:]:
                hp = assemble_sequential(hl) if len(hl) >= 3 else None
                if hp is not None and ext.contains(hp):
                    holes.append(hp.exterior.coords)
            try:
                seq = Polygon(ext.exterior.coords, holes)
                if not seq.is_valid:
                    seq = largest_polygon(shapely.make_valid(seq))
            except Exception:
                seq = ext
        if seq is not None:
            cands.append((model, "sequential", seq))
        flat = [ln for l in rl for ln in l]
        gc = assemble_graphcut(flat, poly, [seq] if seq is not None else [], P.extend_lines, r,
                               P.complexity_c)
        if gc is not None:
            cands.append((model, "graphcut", gc))
        if arcs:
            # walls between arcs: lines not consumed by an arc, merged only within a stretch
            free = [ln for ln in ext_lines
                    if not any(ln.i0 >= a.i0 - 1 and ln.i1 <= a.i1 + 1 for a in arcs)]
            snapped = _snap(free, theta0, model, P.snap_ortho_deg, P.snap_diag_deg,
                            P.snap_diag_min_len, free_min, max_shift, getattr(P, "snap_short_axis", True),
                            diag_short)
            elems, chunk = [], []
            for e in sorted(snapped + arcs, key=lambda e: e.i0):
                if isinstance(e, Arc):
                    elems += _merge_collinear(chunk, merge_tol, cyclic=False) + [e]
                    chunk = []
                else:
                    chunk.append(e)
            elems += _merge_collinear(chunk, merge_tol, cyclic=False)
            ap, runs = assemble_with_arcs(elems)
            if ap is not None and runs:
                if seq is not None and seq.interiors:
                    holes = [h for h in seq.interiors if ap.contains(Polygon(h))]
                    ap = Polygon(ap.exterior.coords, [h.coords for h in holes])
                cands.append((f"{model}+arc", "sequential", ap, runs))

    # rectangle fallback model (always available)
    t = np.radians(theta0)
    u = np.array([np.cos(t), np.sin(t)])
    v = np.array([-u[1], u[0]])
    pu, pv = bpts @ u, bpts @ v
    rect = Polygon([u * a + v * b for a, b in ((pu.min(), pv.min()), (pu.max(), pv.min()),
                                               (pu.max(), pv.max()), (pu.min(), pv.max()))])
    if "ortho" in models and not forced["ortho"]:
        cands.append(("ortho", "rectangle", rect))

    # circle
    if compactness(Polygon(poly.exterior)) >= P.circle_compactness - 0.1:
        cx, cy, R = fit_circle(rings[0])
        circ = circle_polygon(cx, cy, R)
        ci = circ.intersection(Polygon(poly.exterior)).area / max(circ.union(Polygon(poly.exterior)).area, 1e-9)
        if ci >= P.circle_iou:
            cands.append(("circle", "circle", circ))

    min_edge = max(P.min_edge, 1.5 * s)
    stair_step = max(P.stair_max_step, 6 * s) if getattr(P, "destair", True) else 0.0
    # accepted courtyards, regularised on their own (same orientation) so that a candidate that
    # lost one gets back a clean courtyard, not the raw traced ring
    courts = []
    for h in poly.interiors:
        hp = Polygon(h)
        if hp.area < P.hole_min_area:
            continue
        sub = _regularize(hp, s, s95, r, P, None, theta0)
        g = sub.polygon if sub.status == 0 and sub.polygon is not None else None
        if g is None or g.is_empty or not g.is_valid or \
                g.intersection(hp).area / max(g.union(hp).area, 1e-9) < 0.7:
            # no regular shape fits this courtyard (trees, occlusion): a simplified ring, flagged
            g = hp.simplify(max(0.5, 2 * s95), preserve_topology=True)
            courts.append((hp, g, True))
            continue
        courts.append((hp, g, False))
    scored = []
    for cand in cands:
        model, asm, cp = cand[:3]
        arcinfo = cand[3] if len(cand) > 3 else None
        # arc candidates are cleaned as chord polygons, then their arcs are re-inserted.
        # Staircase removal is NOT applied blindly: a candidate is offered both as cleaned and
        # with staircases replaced by straight edges, and the fit to the boundary points (BIC)
        # decides. Real stepped facades (staggered terraced houses) are followed by the points and
        # keep their steps; snapping artefacts on oblique walls are not, and become straight.
        if asm == "circle":
            variants = [(cp, asm)]
        else:
            base = cleanup(cp, min_edge, P.min_angle_deg, max_jog=max(1.0, 4 * s), max_step=merge_tol,
                           min_hole_area=P.hole_min_area)
            variants = [(base, asm)]
            if stair_step > 0 and base is not None and not base.is_empty:
                ds = cleanup(cp, min_edge, P.min_angle_deg, max_jog=max(1.0, 4 * s), max_step=merge_tol,
                             min_hole_area=P.hole_min_area, stair_step=stair_step, stair_tol=P.stair_line_tol,
                             stair_min_edges=P.stair_min_edges, evidence=bpts, noise=max(0.1, 0.5 * s95))
                if ds is not None and not ds.is_empty and ds.is_valid and                         ds.symmetric_difference(base).area > 1e-3:
                    variants.append((ds, asm + "+destair"))
        for cp, asm_v in variants:
            court_fb = False
            n_arc_edges = 0
            k_chords = None
            if arcinfo is not None and cp is not None and not cp.is_empty:
                k_lines = _edge_params(cp, theta0, model.split("+")[0])      # chord polygon, before arcs
                chords = [(ps, pe) for _, ps, pe in arcinfo]
                k_chords = (k_lines, sum(_dir_params(pe - ps, theta0, model.split("+")[0]) for ps, pe in chords))
                cp, n_arc_edges = _insert_arcs(cp, arcinfo, tol=max(0.5, 2 * min_edge),
                                               min_angle_deg=max(P.min_angle_deg, 25.0))
            if cp is None or cp.is_empty or not cp.is_valid or cp.area <= 0:
                continue
            if courts:
                # accepted courtyards are evidence: a candidate may reshape them, never drop them
                have = [Polygon(h) for h in cp.interiors] if cp.geom_type == "Polygon" else []
                lost = [(g, fb) for hp, g, fb in courts
                        if not any(hp.intersection(x).area > 0.5 * hp.area for x in have)]
                miss = [g for g, _ in lost]
                court_fb = any(fb for _, fb in lost)
                if miss:
                    cp = largest_polygon(cp.difference(shapely.union_all(miss)))
                    if cp is None or cp.is_empty or not cp.is_valid:
                        continue
            sc = score_candidate(cp, bpts, poly, sigma0, step)
            sc["court_fb"] = bool(courts) and court_fb
            if model == "circle":
                k = 3
            elif arcinfo is not None:
                # an arc costs centre + radius; its edges are not free polygon edges
                n_arcs = len(arcinfo)
                # line primitives of the chord polygon, minus the chords, plus centre + radius + span
                k = max(1 + 3 * n_arcs, k_chords[0] - k_chords[1] + 3 * n_arcs)
            else:
                k = _edge_params(cp, theta0, model)
            n = sc["n"]
            sc["bic"] = n * np.log(sc["rss"] / n) + k * np.log(max(n, 2))
            sc["k"] = k
            sc["admissible"] = sc["h95"] <= adm_h and sc["iou"] >= 0.8
            scored.append((model, asm_v, cp, sc))

    # a straightened (destair) variant must not lose fidelity: it is admissible only if it fits
    # the boundary as well as the best unstraightened candidate, within noise. Real steps are
    # followed by the points (flattening them raises the deviation); snapping artefacts are not.
    plain = [c[3]["h95"] for c in scored if c[3]["admissible"] and not c[1].endswith("+destair")]
    if plain:
        lim = min(plain) + max(0.1, 0.5 * s95)
        for c in scored:
            if c[1].endswith("+destair") and c[3]["h95"] > lim:
                c[3]["admissible"] = False
    adm = [c for c in scored if c[3]["admissible"]]
    if adm:
        # within 2 BIC units the simpler model family wins (Occam tie-break)
        rank = {"circle": 0, "ortho": 1, "ortho+arc": 1.5, "ortho45": 2, "ortho45+arc": 2.5,
                "hybrid": 3, "hybrid+arc": 3.5}
        best = min(c[3]["bic"] for c in adm)
        near = [c for c in adm if c[3]["bic"] <= best + getattr(P, "occam_bic_margin", 2.0)]
        model, asm, cp, sc = min(near, key=lambda c: (rank.get(c[0], 9), c[3]["k"], c[3]["bic"]))
        status = 0
    else:
        fb = poly.simplify(s95, preserve_topology=True)
        sc = score_candidate(fb, bpts, poly, sigma0, step)
        model, asm, cp, status = "none", "simplified_alpha", fb, 1
    return RegResult(cp, model, asm, sc["rms"], sc["max"], status, theta0,
                     [(m, a, round(s_["bic"], 2), round(s_["h95"], 3), s_["admissible"]) for m, a, _, s_ in scored],
                     ["COURT_IRREGULAR"] if sc.get("court_fb") else [])
