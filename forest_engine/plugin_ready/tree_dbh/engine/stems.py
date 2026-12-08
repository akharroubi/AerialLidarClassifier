"""Tree stems and DBH from wood points.

1. horizontal sections of the wood points (``section`` m thick between ``h_min`` and ``h_max`` above
   ground); per section: 2 cm cells, 2D clustering, RANSAC circle with a Taubin refit, accepted on
   radius, inliers, hollow-ring test and arc coverage;
2. stems = chains of circles through consecutive sections (``gap`` missing sections allowed) with
   consistent centre and radius; tilt and length checks;
3. per stem, in true elevation: 3D axis through the circle centres; breast height measured from the
   uphill side of the stem (highest ground around it); thin slices perpendicular to the axis fitted on
   the raw points: DBH = median of the slices around breast height; diameters at extra heights; taper
   table and a joint diameter-height fit used when breast height is one-sided or missing; ellipse when
   the circle residual is high;
4. tree height = robust top of the vegetation points along the extended axis, above the same ground.

Coordinates are metres. Heights above ground (``hag``) are only used to find the sections; every
measurement uses the true elevation, so sloping ground does not tilt the cuts.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .ground import GroundModel


EPS = 1e-6   # section heights are sums of 0.2 m steps: compare them with a tolerance


@dataclass
class Params:
    h_min: float = 0.3            # m above ground, start of the stem search
    h_max: float = 6.0            # m above ground, end of the stem search
    section: float = 0.2          # section thickness and step, m
    cell: float = 0.02            # 2D cell used to thin a section, m
    link: float = 0.08            # clustering distance inside a section, m
    d_min: float = 0.08           # smallest accepted diameter, m
    d_max: float = 1.50           # largest accepted diameter, m
    min_cells: int = 15           # smallest cluster / inlier count
    tol: float = 0.03             # RANSAC inlier distance to the circle, m
    sectors: int = 16
    min_sectors: int = 6          # arc coverage: occupied sectors out of ``sectors``
    min_sections: int = 4         # shortest chain accepted as a stem
    max_tilt_deg: float = 25.0
    dbh_height: float = 1.3       # breast height above the uphill ground, m
    dbh_window: float = 0.3       # sections within +- this of breast height vote for the section DBH
    extra_heights: tuple = ()     # extra diameter heights above ground, m
    ransac_iters: int = 1000       # three-point samples per circle search
    ransac_refine: int = 10        # best samples refined on their inliers (local optimisation)
    slice_thickness: float = 0.05  # slices perpendicular to the axis for DBH, m
    dbh_half_window: float = 0.10  # DBH = median of the slices within +- this along the axis
    taper_step: float = 0.5       # taper table step, m
    taper_fit_range: tuple = (1.0, 3.0)  # heights used for the joint diameter-height fit, m (above the butt flare)
    hidden_base_max: float = 3.5   # a chain may start this high above ground when its base is hidden, m
    min_sections_hidden: int = 6   # sections a hidden-base chain needs
    taper_rate_range: tuple = (-0.06, 0.015)  # plausible diameter change per metre of height, m/m
    typical_taper: float = 0.01   # narrowing per metre used to carry diameters above breast height down, m/m
    max_spread: float = 0.15      # diameters around one height agree: robust SD within this share (>= 2 cm)
    one_sided_gap_deg: float = 180.0  # largest angular gap above this at breast height = one-sided arc
    ellipse_max_gap_deg: float = 90.0  # an ellipse is only tried on well covered slices
    ellipse_rmse: float = 0.025   # circle residual above which an ellipse is tried, m
    max_inner: float = 0.30       # hollow ring: share of cells well inside the ring allowed
    min_length: float = 0.8       # shortest vertical extent of a stem chain, m
    min_length_above: float = 1.2  # shortest chain when it starts above breast height (base hidden), m
    chain_taper_range: tuple = (-0.25, 0.20)  # diameter change per metre along a chain: outside = shrub / crown
    gap: int = 1                  # missing sections tolerated inside a chain
    height_radius: float = 1.5    # tree height: vegetation within this distance of the axis, m
    tree_heights: bool = False    # measure tree heights (experimental; off in this version)
    sparse_search: bool = True    # also search in 0.5 m sections: stems with few returns per 0.2 m section
    seed: int = 0


@dataclass
class Circle:
    section: int
    z: float          # section mid height above ground, m
    x: float
    y: float
    r: float
    n: int
    rmse: float
    occupied: int
    stem: int = -1
    elev: Optional[float] = None   # true elevation of the section's middle (ground + z), set by detect


@dataclass
class Stem:
    id: int
    circles: list = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    dbh: float = 0.0          # from the horizontal sections (detection value)
    dbh_n: int = 0
    tilt_deg: float = 0.0
    h_bottom: float = 0.0
    h_top: float = 0.0
    extra: dict = field(default_factory=dict)
    dbh_axis: float = 0.0     # DBH from slices perpendicular to the axis (final value)
    dbh_axis_n: int = 0
    dbh_axis_rmse: float = 0.0
    taper: list = field(default_factory=list)  # (height above ground, diameter)
    axis: tuple = ()          # (x, y, z at breast height, dx, dy, dz): true elevation, unit direction
    ground_z: float = 0.0     # uphill ground elevation of the stem, m
    dbh_source: str = ""      # slices | taper | sections
    dbh_sd: float = 0.0       # spread of the breast-height slice diameters (1.4826 MAD), m
    dbh_arc: float = 0.0      # mean occupied share of sectors in the breast-height slices
    dbh_points: int = 0       # points used by the breast-height slices
    dbh_slice_m: float = 0.0  # thickness of the breast-height slices (0.05, 0.10 or a 0.20 slab)
    max_gap_deg: float = 0.0  # largest angular gap without points at breast height
    taper_rate: float = 0.0   # diameter change per metre of height from the joint fit, m/m
    taper_dbh: float = 0.0    # diameter at breast height from the joint fit, m
    ellipse: bool = False     # breast-height diameter from an ellipse fit
    weak: bool = False        # DBH from a fallback (one-sided or disagreeing slices, typical taper): grade C
    hidden_base: bool = False  # the chain starts above the breast-height band: DBH predicted from above
    height: float = 0.0       # tree height above the uphill ground, m (0: not measured)
    height_note: str = ""     # why the height left columns out or is missing (replaced at every computation)
    scale: float = 0.2        # section thickness the stem was found with, m
    flags: list = field(default_factory=list)
    coverage: float = 0.0     # mean occupied share of sectors over the detection sections
    rmse: float = 0.0         # mean circle residual of the detection sections, m
    quality: str = ""         # A (strong) / B / C (weak)
    confidence: float = 0.0   # 0-1, that the chain is a tree stem (uncalibrated: for sorting and review)
    valid: bool = True
    reason: str = ""

    @property
    def diameter(self) -> float:
        return self.dbh_axis if self.dbh_axis > 0 else self.dbh


# ----------------------------------------------------------------------------- circle fitting

def fit_circle_taubin(p: np.ndarray):
    """Taubin algebraic circle fit (Chernov), accurate on partial arcs. Returns (cx, cy, r) or None."""
    if len(p) < 3:
        return None
    m = p.mean(0)
    x = p[:, 0] - m[0]
    y = p[:, 1] - m[1]
    z = x * x + y * y
    mxx, myy, mxy = (x * x).mean(), (y * y).mean(), (x * y).mean()
    mxz, myz, mzz = (x * z).mean(), (y * z).mean(), (z * z).mean()
    mz = mxx + myy
    cov = mxx * myy - mxy * mxy
    var = mzz - mz * mz
    a3 = 4 * mz
    a2 = -3 * mz * mz - mzz
    a1 = var * mz + 4 * cov * mz - mxz * mxz - myz * myz
    a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var * cov
    xn = 0.0
    yn = a0
    for _ in range(99):
        dy = a1 + xn * (2 * a2 + xn * 3 * a3)
        if dy == 0:
            break
        xnew = xn - yn / dy
        if xnew == xn or not np.isfinite(xnew):
            break
        ynew = a0 + xnew * (a1 + xnew * (a2 + xnew * a3))
        if abs(ynew) >= abs(yn):
            break
        xn, yn = xnew, ynew
    det = xn * xn - xn * mz + cov
    if abs(det) < 1e-12:
        return None
    cx = (mxz * (myy - xn) - myz * mxy) / det / 2
    cy = (myz * (mxx - xn) - mxz * mxy) / det / 2
    r = np.sqrt(max(cx * cx + cy * cy + mz, 0))
    if not np.isfinite(r):
        return None
    return float(cx + m[0]), float(cy + m[1]), float(r)


def _data_seed(p: np.ndarray, seed: int) -> int:
    """Random seed from the points themselves: the same points give the same circle whatever the processing
    order (whole file or tiles)."""
    m = np.round(p.mean(0) * 1000.0).astype(np.int64)
    return int((seed * 1_000_003 + len(p) * 7_919 + int(m[0]) * 104_729 + int(m[1])) % (2 ** 63 - 1))


def _local_fit(p: np.ndarray, inl: np.ndarray, prm: Params, r_lo: float, r_hi: float):
    """Refit on the inliers until they stop changing (at most 6 rounds): (cx, cy, r, inliers) or None."""
    out = None
    for _ in range(6):
        fit = fit_circle_taubin(p[inl])
        if fit is None:
            return out
        cx, cy, r = fit
        if not (r_lo <= r <= r_hi):
            return out
        new = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r) < prm.tol
        if new.sum() < 3:
            return out
        out = (cx, cy, r, new)
        if np.array_equal(new, inl):
            break
        inl = new
    return out


def ransac_circle(p: np.ndarray, prm: Params, rng=None, r_range=None):
    """Circle that fits the most points most tightly (MSAC: sum of squared residuals capped at ``tol``):
    three-point samples, then the best samples refined on their inliers. ``r_range`` narrows the accepted
    radii (a slice is guarded by the radius of its stem). ``rng`` is not used: the seed comes from the points
    (reproducible in any order).

    Returns (cx, cy, r, inliers, rmse, occupied sectors) or None. Rejected: radius outside the range,
    fewer than ``min_cells`` inliers, or a filled disc rather than a ring (``max_inner``)."""
    n = len(p)
    if n < 3:
        return None
    p = p[np.lexsort((p[:, 1], p[:, 0]))]       # canonical order: the same points give the same circle
    gen = np.random.default_rng(_data_seed(p, prm.seed))
    centre = p.mean(0)
    p = p - centre        # local coordinates: the three-point circle loses centimetres in UTM coordinates
    idx = gen.integers(0, n, size=(prm.ransac_iters, 3))
    idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
    if len(idx) == 0:
        return None
    a, b, c = p[idx[:, 0]], p[idx[:, 1]], p[idx[:, 2]]
    det = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = np.abs(det) > 1e-12
    if not ok.any():
        return None
    a, b, c, det = a[ok], b[ok], c[ok], det[ok]
    sa, sb, sc = (a * a).sum(1), (b * b).sum(1), (c * c).sum(1)
    ux = (sa * (b[:, 1] - c[:, 1]) + sb * (c[:, 1] - a[:, 1]) + sc * (a[:, 1] - b[:, 1])) / det
    uy = (sa * (c[:, 0] - b[:, 0]) + sb * (a[:, 0] - c[:, 0]) + sc * (b[:, 0] - a[:, 0])) / det
    rr = np.hypot(a[:, 0] - ux, a[:, 1] - uy)
    r_lo, r_hi = prm.d_min / 2, prm.d_max / 2
    if r_range is not None:
        r_lo, r_hi = max(r_lo, r_range[0]), min(r_hi, r_range[1])
    ok = (rr >= r_lo) & (rr <= r_hi)
    if not ok.any():
        return None
    ux, uy, rr = ux[ok], uy[ok], rr[ok]
    tol2 = prm.tol * prm.tol
    cost = np.empty(len(rr), dtype=np.float64)
    step = max(1, 2_000_000 // n)
    for k0 in range(0, len(rr), step):
        k1 = k0 + step
        dist = np.hypot(p[None, :, 0] - ux[k0:k1, None], p[None, :, 1] - uy[k0:k1, None])
        cost[k0:k1] = np.minimum((dist - rr[k0:k1, None]) ** 2, tol2).sum(1)
    best = None
    for q in np.argsort(cost, kind="stable")[:prm.ransac_refine]:
        inl = np.abs(np.hypot(p[:, 0] - ux[q], p[:, 1] - uy[q]) - rr[q]) < prm.tol
        if inl.sum() < 3:
            continue
        lo = _local_fit(p, inl, prm, r_lo, r_hi)
        if lo is None:
            continue
        k = int(lo[3].sum())
        dist_q = np.hypot(p[:, 0] - lo[0], p[:, 1] - lo[1])
        if (dist_q < max(lo[2] - 2.5 * prm.tol, 0.3 * lo[2])).sum() > prm.max_inner * k:
            continue                                # a filled disc, not a ring
        c_q = float(np.minimum((dist_q - lo[2]) ** 2, tol2).sum())
        if best is None or c_q < best[0]:
            best = (c_q, lo)
    if best is None or int(best[1][3].sum()) < prm.min_cells:
        return None
    cx, cy, r, _ = best[1]
    dist = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
    dev = np.abs(dist - r)
    inl = dev < prm.tol
    if inl.sum() < prm.min_cells:
        return None
    rmse = float(np.sqrt((dev[inl] ** 2).mean()))
    inside = dist < max(r - 2.5 * prm.tol, 0.3 * r)
    if inside.sum() > prm.max_inner * inl.sum():
        return None
    ang = np.arctan2(p[inl, 1] - cy, p[inl, 0] - cx)
    occupied = int(np.unique(np.floor((ang + np.pi) / (2 * np.pi / prm.sectors)).astype(int) % prm.sectors).size)
    return cx + centre[0], cy + centre[1], r, int(inl.sum()), rmse, occupied


def largest_gap_deg(p: np.ndarray, cx: float, cy: float, sectors: int = 72) -> float:
    """Largest angular gap (degrees) without points around the centre: the largest difference between
    successive point angles, wrap-around included (exact, not binned)."""
    if len(p) == 0:
        return 360.0
    ang = np.sort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    return float(np.degrees(gaps.max()))


def fit_ellipse(p: np.ndarray):
    """Direct least squares ellipse fit (Halir & Flusser). Returns (cx, cy, a, b) semi-axes, a >= b, or None."""
    if len(p) < 6:
        return None
    m = p.mean(0)
    x = p[:, 0] - m[0]
    y = p[:, 1] - m[1]
    d1 = np.c_[x * x, x * y, y * y]
    d2 = np.c_[x, y, np.ones_like(x)]
    s1 = d1.T @ d1
    s2 = d1.T @ d2
    s3 = d2.T @ d2
    try:
        t = -np.linalg.solve(s3, s2.T)
    except np.linalg.LinAlgError:
        return None
    mm = s1 + s2 @ t
    mm = np.array([mm[2] / 2, -mm[1], mm[0] / 2])
    try:
        _, v = np.linalg.eig(mm)
    except np.linalg.LinAlgError:
        return None
    v = np.real(v)
    cond = 4 * v[0] * v[2] - v[1] ** 2
    ok = np.where(cond > 0)[0]
    if len(ok) == 0:
        return None
    a1 = v[:, ok[0]]
    A, B, C, D, E, F = np.r_[a1, t @ a1]
    den = B * B - 4 * A * C
    if den >= 0:
        return None
    cx = (2 * C * D - B * E) / den
    cy = (2 * A * E - B * D) / den
    num = 2 * (A * E * E + C * D * D - B * D * E + den * F)
    root = np.sqrt((A - C) ** 2 + B * B)
    with np.errstate(invalid="ignore"):
        aa = -np.sqrt(num * (A + C + root)) / den
        bb = -np.sqrt(num * (A + C - root)) / den
    if not (np.isfinite(aa) and np.isfinite(bb)) or aa <= 0 or bb <= 0:
        return None
    return float(cx + m[0]), float(cy + m[1]), float(max(aa, bb)), float(min(aa, bb))


# ----------------------------------------------------------------------------- detection

def section_circles(xy: np.ndarray, hag: np.ndarray, prm: Params, log=print, cancel=None,
                    progress=None) -> List[Circle]:
    """Accepted circles of every horizontal section of the wood points."""
    circles = []
    n_sections = int(np.ceil((prm.h_max - prm.h_min) / prm.section))
    sec_idx = np.floor((hag - prm.h_min) / prm.section).astype(np.int64)
    order = np.argsort(sec_idx, kind="stable")
    bounds = np.searchsorted(sec_idx[order], np.arange(n_sections + 1))
    for s in range(n_sections):
        if cancel is not None and cancel():
            raise InterruptedError("inventory cancelled")
        if progress is not None:
            progress(s / max(n_sections, 1))
        pts = xy[order[bounds[s]:bounds[s + 1]]]
        if len(pts) < prm.min_cells:
            continue
        cells = np.unique(np.floor(pts / prm.cell).astype(np.int64), axis=0) * prm.cell + prm.cell / 2
        pairs = cKDTree(cells).query_pairs(prm.link, output_type="ndarray")
        if len(pairs) == 0:
            continue
        g = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(cells), len(cells)))
        _, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab)
        z_mid = prm.h_min + (s + 0.5) * prm.section
        big = np.where(sizes >= prm.min_cells)[0]
        if len(big) == 0:
            continue
        # group the cells of the large clusters without one boolean mask per cluster
        sel = np.isin(lab, big)
        lab_sel = lab[sel]
        cells_sel = cells[sel]
        o = np.argsort(lab_sel, kind="stable")
        lab_sorted = lab_sel[o]
        starts = np.searchsorted(lab_sorted, big)
        ends = np.searchsorted(lab_sorted, big, side="right")
        for a, b in zip(starts, ends):
            res = ransac_circle(cells_sel[o[a:b]], prm)
            if res is None:
                continue
            cx, cy, r, n, rmse, occ = res
            if occ < prm.min_sectors:
                continue
            circles.append(Circle(s, z_mid, cx, cy, r, n, rmse, occ))
    log(f"Sections: {n_sections}, accepted circles: {len(circles):,d}")
    return circles


def chain_circles(circles: List[Circle], prm: Params, log=print) -> List[Stem]:
    """Stems = connected chains of circles in consecutive sections (radius ratio 0.5-2, close centres)."""
    if not circles:
        log("Stem chains: none")
        return []
    sec = np.array([c.section for c in circles])
    xy = np.array([[c.x, c.y] for c in circles])
    r = np.array([c.r for c in circles])
    # links are symmetric (the larger radius sets the reach), so chains do not depend on the order of the
    # circles (a tile lists them in another order than the whole file)
    pairs = cKDTree(xy).query_pairs(max(float(r.max()), 0.1) + 0.15, output_type="ndarray")
    rows = cols = np.zeros(0, dtype=np.int64)
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        dsec = np.abs(sec[j] - sec[i])
        ratio = r[j] / r[i]
        dist = np.hypot(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1])
        ok = ((dsec >= 1) & (dsec <= 1 + prm.gap) & (ratio >= 0.5) & (ratio <= 2.0)
              & (dist <= np.maximum(np.maximum(r[i], r[j]), 0.1) + 0.15))
        rows, cols = i[ok], j[ok]
    g = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(circles), len(circles)))
    n, lab = connected_components(g, directed=False)
    stems = []
    for k in range(n):
        idx = np.where(lab == k)[0]
        if len(idx) < prm.min_sections:
            continue
        st = Stem(id=len(stems), circles=[circles[i] for i in idx])
        for c in st.circles:
            c.stem = st.id
        _finish_stem(st, prm)
        stems.append(st)
    log(f"Stem chains with at least {prm.min_sections} sections: {len(stems):,d}; "
        f"measurable: {sum(s.valid for s in stems):,d}")
    return stems


def _chain_grade(st: Stem, prm: Params) -> str:
    n_sec = len(st.circles)
    if n_sec >= 10 and st.coverage >= 0.75 and st.rmse <= 0.02:
        return "A"
    if n_sec >= 6 and st.coverage >= 0.6:
        return "B"
    return "C"


def _chain_taper(z: np.ndarray, d: np.ndarray) -> float:
    """Robust (Theil-Sen) change of diameter per metre of height along a chain of sections."""
    i, j = np.triu_indices(len(z), 1)
    dz = z[j] - z[i]
    ok = np.abs(dz) > EPS
    return float(np.median((d[j] - d[i])[ok] / dz[ok])) if ok.any() else 0.0


def _finish_stem(st: Stem, prm: Params) -> None:
    cs = sorted(st.circles, key=lambda c: c.z)
    z = np.array([c.z for c in cs])
    x = np.array([c.x for c in cs])
    y = np.array([c.y for c in cs])
    r = np.array([c.r for c in cs])
    st.h_bottom, st.h_top = float(z.min()), float(z.max())
    st.coverage = float(np.mean([c.occupied for c in cs]) / prm.sectors)
    st.rmse = float(np.mean([c.rmse for c in cs]))
    st.quality = _chain_grade(st, prm)
    if len(cs) >= 2 and np.ptp(z) > 0:
        ax = np.polyfit(z, x, 1)[0]
        ay = np.polyfit(z, y, 1)[0]
        st.tilt_deg = float(np.degrees(np.arctan(np.hypot(ax, ay))))
    med = np.median(r)
    mad = np.median(np.abs(r - med)) + 1e-6
    good = np.abs(r - med) <= 3 * 1.4826 * mad + 0.01
    sel = good & (np.abs(z - prm.dbh_height) <= prm.dbh_window + EPS)
    st.dbh = float(2 * np.median(r[sel])) if sel.any() else 0.0
    st.dbh_n = int(sel.sum())
    if len(cs) >= 2 and np.ptp(z) > 0:
        st.x = float(np.interp(prm.dbh_height, z, x))
        st.y = float(np.interp(prm.dbh_height, z, y))
    else:
        st.x, st.y = float(x[0]), float(y[0])
    band_top = prm.dbh_height + prm.dbh_window
    reaches = st.h_bottom - EPS <= band_top <= st.h_top + EPS
    # a stem whose lower bole is hidden (understorey, a log pile, occlusion) shows as a long consistent chain
    # that starts above the breast-height band: kept, its DBH predicted from the diameters above
    st.hidden_base = (not reaches and st.h_bottom > band_top and st.h_bottom <= prm.hidden_base_max + EPS
                      and len(cs) >= prm.min_sections_hidden
                      and st.h_top - st.h_bottom >= prm.min_length_above - EPS)
    above = z >= 1.0 - EPS                     # the chain taper is read above the butt flare when it can be
    taper = _chain_taper(z[above], 2 * r[above]) if above.sum() >= 3 else _chain_taper(z, 2 * r)
    if len(np.unique(np.round(z, 3))) < len(cs):
        st.flags.append("fork or touching stems in the chain")
    if not reaches and not st.hidden_base:
        # the diameter is measured on the axis (slices, then the taper fit): the chain must start at or
        # below the top of the breast-height band and continue above it (a stem goes on upward; a log
        # or a low structure does not), not hold two horizontal sections inside the band
        st.valid, st.reason = False, (f"chain {st.h_bottom:.1f}-{st.h_top:.1f} m does not reach breast height "
                                      f"({prm.dbh_height:g} m)" + (" and is too short or too high for a hidden base"
                                                                   if st.h_bottom > band_top else ""))
    elif not prm.chain_taper_range[0] <= taper <= prm.chain_taper_range[1]:
        # a shrub (or a crown down to the ground) is a dome whose rings shrink fast with height; a stem keeps
        # its diameter within a few cm per metre
        st.valid, st.reason = False, (f"diameter changes by {100 * taper:+.0f} cm per metre along "
                                      "the chain: a shrub or a crown, not a stem")
    elif st.h_top - st.h_bottom < prm.min_length - EPS:
        st.valid, st.reason = False, f"chain {st.h_bottom:.1f}-{st.h_top:.1f} m shorter than {prm.min_length:g} m"


# ----------------------------------------------------------------------------- measurement along the axis

def _robust_sd(v) -> float:
    v = np.asarray(v, float)
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else 0.0


def _agree(v, prm: Params) -> bool:
    """Diameters measured around one height agree: robust SD within max(2 cm, max_spread x median)."""
    v = np.asarray(v, float)
    return len(v) < 2 or _robust_sd(v) <= max(0.02, prm.max_spread * float(np.median(v)))


def _taper_fit(fh: np.ndarray, fd: np.ndarray, fw: np.ndarray, prm: Params):
    """Weighted straight-line diameter-height fit with outlier removal: (rate m/m, diameter at breast height m),
    or (0, 0) when it is not plausible. A stem narrows upward by at most a few cm per metre: widening,
    steeper or scattered fits come from branches or partial arcs and are not used."""
    if len(fh) < 3 or np.ptp(fh) <= 0.4:
        return 0.0, 0.0
    keep = np.ones(len(fh), bool)
    used = None
    a = b = 0.0
    for _ in range(2):
        if keep.sum() < 3 or np.ptp(fh[keep]) <= 0.4:
            break
        used = keep
        b, a = np.polyfit(fh[used], fd[used], 1, w=fw[used])
        res = fd - (a + b * fh)
        mad = np.median(np.abs(res - np.median(res))) + 1e-6
        keep = np.abs(res - np.median(res)) <= 3 * 1.4826 * mad + 0.01
    if used is None:
        return 0.0, 0.0
    d_bh = float(a + b * prm.dbh_height)
    spread = _robust_sd(fd[used] - (a + b * fh[used]))
    lo, hi = prm.taper_rate_range
    if (lo <= b <= hi and spread <= max(0.015, 0.10 * d_bh) and prm.d_min <= d_bh <= prm.d_max
            and np.min(np.abs(fh[used] - prm.dbh_height)) <= 1.0):
        return float(b), d_bh
    return 0.0, 0.0


def _taper_level(th: np.ndarray, td: np.ndarray, prm: Params):
    """Diameter at breast height from the diameters measured along the stem, each carried to breast height
    with the typical taper: (median, at least two that agree), or (0, False) without any."""
    if len(th) == 0:
        return 0.0, False
    v = td + prm.typical_taper * (th - prm.dbh_height)
    d_bh = float(np.median(v))
    if not prm.d_min <= d_bh <= prm.d_max:
        return 0.0, False
    return d_bh, bool(len(v) >= 2 and _agree(v, prm))


def _uphill_ground(ground: GroundModel, x: float, y: float, r: float) -> float:
    """Ground elevation on the uphill side of a stem: highest ground on a ring just outside it."""
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rr = r + 0.05
    zs = ground.z_at(np.r_[x, x + rr * np.cos(ang)], np.r_[y, y + rr * np.sin(ang)])
    return float(np.max(zs))


def refine_stems(stems: List[Stem], xyz: np.ndarray, hag: np.ndarray, wood: np.ndarray, prm: Params,
                 ground: GroundModel, log=print, cancel=None, progress=None) -> None:
    """Axis, DBH, extra diameters and taper of every measurable stem, in true elevation."""
    sel = np.where(wood & (hag >= prm.h_min - 0.2) & (hag < prm.h_max + 0.2))[0]
    if len(sel) == 0:
        return
    tree = cKDTree(xyz[sel, :2])
    n_ok = 0
    for k, st in enumerate(stems):
        if cancel is not None and cancel():
            raise InterruptedError("inventory cancelled")
        if progress is not None:
            progress(k / max(len(stems), 1))
        if not st.valid:
            continue
        cs = sorted(st.circles, key=lambda c: c.z)
        cx = np.array([c.x for c in cs])
        cy = np.array([c.y for c in cs])
        r_med = float(np.median([c.r for c in cs]))
        # centres in true elevation: section height + ground under each centre
        cz = np.array([c.z for c in cs]) + ground.z_at(cx, cy)
        if len(cz) < 2 or np.ptp(cz) == 0:
            if st.dbh > 0:
                st.dbh_source = "sections"
            else:
                st.valid, st.reason = False, "no diameter could be measured near breast height"
            continue
        keep = np.ones(len(cz), bool)
        ax = ay = 0.0
        bx, by = float(cx[0]), float(cy[0])
        for _ in range(2):
            if keep.sum() < 2 or np.ptp(cz[keep]) == 0:
                break
            ax, bx = np.polyfit(cz[keep], cx[keep], 1)
            ay, by = np.polyfit(cz[keep], cy[keep], 1)
            res = np.hypot(cx - (ax * cz + bx), cy - (ay * cz + by))
            mad = np.median(np.abs(res - np.median(res))) + 1e-6
            keep = res <= np.median(res) + 3 * 1.4826 * mad + 0.02
        d = np.array([ax, ay, 1.0])
        d /= np.linalg.norm(d)
        st.tilt_deg = float(np.degrees(np.arccos(d[2])))
        if st.tilt_deg > prm.max_tilt_deg:
            st.valid, st.reason = False, f"tilt {st.tilt_deg:.0f} deg above {prm.max_tilt_deg:.0f}"
            continue
        # breast height from the uphill side of the stem
        g_up = _uphill_ground(ground, st.x, st.y, r_med)
        z_bh = g_up + prm.dbh_height
        o = np.array([ax * z_bh + bx, ay * z_bh + by, z_bh])
        st.ground_z = g_up
        st.x, st.y = float(o[0]), float(o[1])
        st.axis = (float(o[0]), float(o[1]), float(z_bh), float(d[0]), float(d[1]), float(d[2]))
        # wood points near the axis over the chain's elevation range: one query around the axis mid point,
        # wide enough for the lean (a query per height returned the whole column every time)
        z_mid = 0.5 * (cz.min() + cz.max())
        half = 0.5 * (cz.max() - cz.min()) + 0.3
        reach = r_med + 0.25 + np.hypot(ax, ay) * half
        cand = np.asarray(tree.query_ball_point([ax * z_mid + bx, ay * z_mid + by], reach), dtype=np.int64)
        if len(cand):
            zc = xyz[sel[cand], 2]
            cand = cand[(zc >= cz.min() - 0.3) & (zc <= cz.max() + 0.3)]
        if len(cand) < prm.min_cells:
            if st.dbh > 0:
                st.dbh_source = "sections"
            else:
                st.valid, st.reason = False, "no diameter could be measured near breast height"
            continue
        idx = sel[cand]
        q = xyz[idx] - o
        t = q @ d                                  # distance along the axis from breast height
        u_axis = np.cross(d, [0.0, 0.0, 1.0])
        if np.linalg.norm(u_axis) < 1e-9:
            u_axis = np.array([1.0, 0.0, 0.0])
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(d, u_axis)
        uv = np.c_[q @ u_axis, q @ v_axis]

        def slice_fit(t0, thick):
            """(diameter, rmse, occupied sectors, points, ellipse used, largest gap) of one slice, or None."""
            m = np.abs(t - t0) < thick / 2
            if m.sum() < prm.min_cells:
                return None
            pts = uv[m]
            if len(pts) > 20000:
                pts = np.unique(np.floor(pts / prm.cell).astype(np.int64), axis=0) * prm.cell + prm.cell / 2
            res = ransac_circle(pts, prm, r_range=(0.6 * r_med, 1.6 * r_med))
            if res is None or res[5] < prm.min_sectors:
                return None
            ccx, ccy, r, n, rmse, occ = res
            gap = largest_gap_deg(pts[np.abs(np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy) - r) < prm.tol], ccx, ccy)
            if rmse > prm.ellipse_rmse and gap <= prm.ellipse_max_gap_deg:
                near = np.abs(np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy) - r) < 2 * prm.tol
                e = fit_ellipse(pts[near])
                if e and e[3] / e[2] > 0.6 and prm.d_min / 2 <= e[3] <= e[2] <= prm.d_max / 2:
                    return e[2] + e[3], rmse, occ, int(near.sum()), True, gap
            return 2 * r, rmse, occ, n, False, gap

        def diameter_around(h):
            """Slices perpendicular to the axis around height h (above the uphill ground): 5 cm slices every 5 cm
            within +- dbh_half_window; on sparse stems 10 cm slices, then one 20 cm slab. Returns (fits, thickness)."""
            t_c = (h - prm.dbh_height) / d[2]
            w = prm.dbh_half_window
            ladder = ((prm.slice_thickness, np.arange(-w, w + 1e-9, prm.slice_thickness), 2),
                      (2 * prm.slice_thickness, (-w, 0.0, w), 2),
                      (2 * w, (0.0,), 1))
            partial = None
            for thick, offsets, need in ladder:
                out = [f for f in (slice_fit(t_c + dt, thick) for dt in offsets) if f]
                if len(out) >= need:
                    return out, float(thick)
                if out and partial is None:
                    partial = (out, float(thick))      # thinnest level with at least one good slice
            return partial if partial is not None else ([], 0.0)

        vals, st.dbh_slice_m = diameter_around(prm.dbh_height)
        gap_max = prm.one_sided_gap_deg
        for h in prm.extra_heights:
            ext, _ = diameter_around(h)
            ext = [v for v in ext if v[5] <= gap_max]      # a one-sided arc gives no diameter
            if ext:
                st.extra[f"d_{h:.2f}m"] = float(np.median([v[0] for v in ext]))
        # taper table and diameter-height fit: only slices that see more than half of the stem
        h_lo = cz.min() - g_up
        h_hi = cz.max() - g_up
        taper, th, td, tw = [], [], [], []
        for h in np.arange(max(np.ceil(h_lo / prm.taper_step) * prm.taper_step, prm.taper_step), h_hi + 1e-9,
                           prm.taper_step):
            t_h = (h - prm.dbh_height) / d[2]
            fit = slice_fit(t_h, 0.10)
            if fit is None or fit[5] > gap_max:
                fit = slice_fit(t_h, 0.20)
            if fit is None or fit[5] > gap_max:
                continue
            taper.append((round(float(h), 2), round(float(fit[0]), 3)))
            if prm.taper_fit_range[0] <= h <= prm.taper_fit_range[1]:
                th.append(h)
                td.append(fit[0])
                tw.append(fit[2] / prm.sectors * np.sqrt(fit[3]))
        st.taper = taper
        good = [v for v in vals if v[5] <= gap_max]
        th, td, tw = np.array(th, float), np.array(td, float), np.array(tw, float)
        fh = np.r_[th, np.full(len(good), prm.dbh_height)]
        fd = np.r_[td, [v[0] for v in good]]
        fw = np.r_[tw, [v[2] / prm.sectors * np.sqrt(v[3]) for v in good]]
        st.taper_rate, st.taper_dbh = _taper_fit(fh, fd, fw, prm)
        level, level_ok = (0.0, False) if st.taper_dbh > 0 else _taper_level(th, td, prm)

        def record(use):
            """Breast-height slice statistics; returns their median diameter."""
            dia = np.array([v[0] for v in use])
            st.dbh_axis_n = len(use)
            st.dbh_axis_rmse = float(np.mean([v[1] for v in use]))
            st.dbh_sd = _robust_sd(dia)
            st.dbh_arc = float(np.mean([v[2] for v in use]) / prm.sectors)
            st.dbh_points = int(sum(v[3] for v in use))
            st.max_gap_deg = float(np.median([v[5] for v in use]))
            return float(np.median(dia))

        why = ("no slice at breast height" if not vals else
               "one-sided arc at breast height" if not good else "breast-height slices disagree")
        along = (f"DBH from the diameters along the stem ({prm.typical_taper * 100:g} cm/m taper)" if level_ok else
                 f"DBH from {'one diameter' if len(th) == 1 else 'disagreeing diameters'} along the stem "
                 f"({prm.typical_taper * 100:g} cm/m taper)")
        if good and _agree([v[0] for v in good], prm):
            st.dbh_axis = record(good)
            st.dbh_source = "slices"
            st.ellipse = any(v[4] for v in good)
            if st.ellipse:
                st.flags.append("ellipse")
            if st.dbh_axis_n == 1:
                st.flags.append(f"single {st.dbh_slice_m:g} m slice at breast height")
            if st.dbh_arc < 0.6:
                st.flags.append("partial arc at breast height")
        elif st.taper_dbh > 0:
            if vals:
                record(vals)                       # what the breast-height slices saw, for the record
            st.dbh_axis = st.taper_dbh
            st.dbh_source = "taper"
            st.flags.append(f"{why}: DBH from the taper fit")
        elif level > 0 and level_ok:
            if vals:
                record(vals)
            st.dbh_axis = level
            st.dbh_source = "taper"
            st.weak = True
            st.flags.append(f"{why}: {along}")
        elif good:
            st.dbh_axis = record(good)
            st.dbh_source = "slices"
            st.weak = True
            st.flags.append(why)
        elif level > 0:
            if vals:
                record(vals)
            st.dbh_axis = level
            st.dbh_source = "taper"
            st.weak = True
            st.flags.append(f"{why}: {along}")
        elif vals:
            st.dbh_axis = record(vals)
            st.dbh_source = "slices"
            st.weak = True
            st.flags.append(why)
            if not _agree([v[0] for v in vals], prm):
                st.flags.append("breast-height slices disagree")
        elif st.dbh > 0:
            st.dbh_source = "sections"
            st.weak = True
            st.flags.append("DBH from the horizontal sections only")
        else:
            st.valid, st.reason = False, "no diameter could be measured near breast height"
        if st.valid and st.hidden_base:
            if st.dbh_source == "taper":
                st.dbh_source = "predicted"
                st.weak = True
                st.flags.append(f"base hidden below {st.h_bottom:.1f} m: DBH predicted from the diameters above")
            else:
                st.valid, st.reason = False, (f"base hidden below {st.h_bottom:.1f} m and no diameter above it "
                                              "to predict the DBH from")
        if st.valid and st.dbh_source in ("slices", "taper", "predicted"):
            n_ok += 1
    log(f"Axis measurement: DBH from slices or taper for {n_ok:,d} of {sum(s.valid for s in stems):,d} stems")


def detection_confidence(st: Stem, prm: Params) -> float:
    """0-1: how surely the chain is a tree stem, from the evidence that separated stems from branches and
    shrubs in the benchmarks: sections in the chain, their circle coverage, the chain's vertical span and how
    the DBH was obtained. Uncalibrated (no field truth yet): use it to sort and review, not as a probability."""
    sections = min(len(st.circles) * prm.section / 0.2 / 12.0, 1.0)      # as 0.2 m sections of chain
    coverage = max(0.0, min(st.coverage, 1.0))
    span = min((st.h_top - st.h_bottom) / 3.0, 1.0)
    # DBH evidence: agreeing slices > one slice or a partial arc > taper fit > a fallback (disagreeing or
    # one-sided slices, typical taper, prediction from above, sections only)
    if st.dbh_source == "slices" and not st.weak:
        dbh = 1.0 if (st.dbh_axis_n >= 2 and st.dbh_arc >= 0.6) else 0.8
    elif st.dbh_source == "taper" and not st.weak:
        dbh = 0.65
    elif st.dbh_source in ("taper", "predicted"):
        dbh = 0.45
    else:
        dbh = 0.3
    return round(0.3 * sections + 0.25 * coverage + 0.2 * span + 0.25 * dbh, 2)


def link_fragments(stems: List[Stem]) -> int:
    """A predicted stem (hidden base) whose breast-height circle overlaps an accepted stem whose chain ends
    below it, and whose chain meets that stem's (``_junction``), is the upper part of that stem, not a second
    tree: it is rejected, naming the stem it continues (the closest junction when several qualify). Other
    overlapping accepted stems are kept and flagged with the neighbour's position. Returns the number rejected."""
    acc = [st for st in stems if st.valid and st.diameter > 0]
    if len(acc) < 2:
        return 0
    from scipy.spatial import cKDTree
    acc.sort(key=lambda st: (round(st.x, 3), round(st.y, 3), st.h_bottom))
    xy = np.array([[st.x, st.y] for st in acc])
    reach = max(st.diameter for st in acc)
    pairs = [(acc[i], acc[j]) for i, j in sorted(cKDTree(xy).query_pairs(reach))
             if np.hypot(acc[i].x - acc[j].x, acc[i].y - acc[j].y) < 0.5 * (acc[i].diameter + acc[j].diameter)]
    dropped = 0
    for up in acc:
        if up.dbh_source != "predicted":
            continue
        best = None
        for a, b in pairs:
            low = b if a is up else a if b is up else None
            if (low is None or not low.valid or low.dbh_source == "predicted"
                    or up.h_bottom < low.h_top - 0.5):
                continue
            miss = _junction(low, up)
            if miss is not None and (best is None or (miss, low.x, low.y) < (best[0], best[1].x, best[1].y)):
                best = (miss, low)
        if best is not None:
            low = best[1]
            up.valid = False
            up.reason = (f"upper part of the stem at {low.x:.2f}, {low.y:.2f} (chain {low.h_bottom:.1f}-"
                         f"{low.h_top:.1f} m below it), not a second tree")
            dropped += 1
    # overlap flags only between the stems that stay, with the neighbour's position
    for a, b in pairs:
        if a.valid and b.valid:
            for st, other in ((a, b), (b, a)):
                text = f"overlaps the stem at {other.x:.2f}, {other.y:.2f} at breast height"
                if text not in st.flags:
                    st.flags.append(text)
    return dropped


def _junction(low: Stem, up: Stem) -> Optional[float]:
    """How far the upper chain's lowest circle misses the lower chain's top circle (directly, or carried across
    the gap along the lower stem's lean, in true elevation), when the two chains meet: within the larger of
    10 cm and 3/4 of the smaller radius, radii agreeing within a factor 1.6. None: a neighbour or a fork."""
    if not low.circles or not up.circles:
        return None
    top = max(low.circles, key=lambda c: c.z)
    bot = min(up.circles, key=lambda c: c.z)
    if not 1 / 1.6 <= bot.r / max(top.r, 1e-6) <= 1.6:
        return None
    tol = max(0.10, 0.75 * min(top.r, bot.r))
    miss = float(np.hypot(bot.x - top.x, bot.y - top.y))
    if low.axis:
        _x0, _y0, _z0, dx, dy, dz = low.axis
        rise = (bot.elev - top.elev) if (bot.elev is not None and top.elev is not None) else (bot.z - top.z)
        rise = max(rise, 0.0)
        miss = min(miss, float(np.hypot(bot.x - (top.x + dx / dz * rise), bot.y - (top.y + dy / dz * rise))))
    return miss if miss <= tol else None


def final_grade(st: Stem) -> str:
    """Grade combining detection (chain) and measurement quality."""
    chain = st.quality or "C"
    if st.weak:
        return "C"
    if (st.dbh_source == "slices" and chain == "A" and st.dbh_arc >= 0.75 and st.dbh_sd <= 0.01
            and st.dbh_axis_n >= 3):
        return "A"
    if st.dbh_source == "slices" and st.dbh_axis_n < 2:
        return "C"                      # one slice: no second measurement to check it against
    if st.dbh_source in ("slices", "taper") and chain in ("A", "B") and (st.dbh_arc >= 0.5 or st.dbh_source == "taper"):
        return "B"
    return "C"


OCC_BINS = 64          # 1 m layers recorded below each canopy column's top
HEIGHT_GAP_M = 5.0     # a gap between canopy column tops worth checking
FILL_GAP_M = 2.0       # the returns below the tops must fill the gap to within this


def canopy_points(xyz: np.ndarray, hag: np.ndarray, vegetation: np.ndarray, cell: float = 0.25):
    """Highest vegetation point of every ``cell`` x ``cell`` column (above 0.5 m), and the column's vertical
    occupancy: bit ``b`` set when the column holds a return between ``b`` and ``b + 1`` m below its top (64 m
    recorded). A light canopy surface for tree heights that still tells a continuous leader or bole from a
    detached return. Returns (tops (m, 3), occupancy (m,) uint64)."""
    idx = np.where(vegetation & (hag > 0.5))[0]
    if len(idx) == 0:
        return np.zeros((0, 3)), np.zeros(0, np.uint64)
    p = xyz[idx]
    del idx
    # cells anchored at multiples of ``cell`` in absolute coordinates: the same columns whatever the extent
    ix = np.floor(p[:, 0] / cell).astype(np.int64)
    iy = np.floor(p[:, 1] / cell).astype(np.int64)
    iy -= iy.min()
    key = (ix - ix.min()) * (int(iy.max()) + 1) + iy
    del ix, iy
    order = np.lexsort((-p[:, 2], key))
    key = key[order]
    first = np.r_[True, key[1:] != key[:-1]]
    del key
    starts = np.flatnonzero(first)
    z = p[order, 2]
    group = np.cumsum(first) - 1
    depth = np.floor(z[starts][group] - z)
    del group, z
    bits = np.where(depth < OCC_BINS, np.left_shift(np.uint64(1), np.minimum(depth, OCC_BINS - 1).astype(np.uint64)),
                    np.uint64(0))
    del depth
    occ = np.bitwise_or.reduceat(bits, starts)
    return p[order[starts]], occ


def _filled(lo: float, hi: float, cols: np.ndarray, top_pts: np.ndarray, occ: np.ndarray, axis, radius: float) -> bool:
    """The returns of the columns near the axis fill the height gap (lo, hi): no empty stretch longer than
    ``FILL_GAP_M``. A column's layer counts where the column lies within ``radius`` of the axis at that layer's
    height (a leaning bole crosses columns)."""
    x0, y0, z0, dx, dy, dz = axis
    found = [lo, hi]
    for c in cols:
        bits = int(occ[c])
        if not bits:
            continue
        zt = float(top_pts[c, 2])
        for b in range(OCC_BINS):
            if bits >> b & 1:
                zl = zt - b - 0.5
                if lo < zl < hi:
                    t = (zl - z0) / dz
                    if np.hypot(top_pts[c, 0] - (x0 + dx * t), top_pts[c, 1] - (y0 + dy * t)) <= radius:
                        found.append(zl)
    return float(np.diff(np.sort(found)).max()) <= FILL_GAP_M


def stem_heights(stems: List[Stem], xyz: np.ndarray, hag: np.ndarray, vegetation: np.ndarray, prm: Params,
                 cancel=None) -> None:
    """Tree height = 5th highest canopy column within ``height_radius`` of the axis (followed upward at each
    column's own height), at least 0.5 m above the stem's own uphill ground, minus that ground. Columns above
    a gap of more than 5 m between column tops that the returns near the axis do not fill (a taller
    neighbour's crown, stray returns) are left out, and ``height_note`` says so. No column: no height."""
    top_pts, occ = canopy_points(xyz, hag, vegetation)
    tree = cKDTree(top_pts[:, :2]) if len(top_pts) else None
    zs = top_pts[:, 2] if len(top_pts) else np.zeros(0)
    z_top = float(zs.max()) if len(zs) else 0.0
    reach = prm.height_radius + 0.25
    for st in stems:
        if cancel is not None and cancel():
            raise InterruptedError("inventory cancelled")
        if not st.valid or not st.axis:
            continue
        st.height, st.height_note = 0.0, ""
        x0, y0, z0, dx, dy, dz = st.axis
        cand = np.zeros(0, np.int64)
        if tree is not None:
            zz = np.arange(st.ground_z + 0.5, z_top + 2.0, 1.0)
            t = (zz - z0) / dz
            hits = tree.query_ball_point(np.c_[x0 + dx * t, y0 + dy * t], reach)
            near = np.unique(np.fromiter((i for h in hits for i in h), dtype=np.int64))
            if len(near):
                # a column counts when it lies within the radius of the axis at its own height (a neighbour's
                # crown above a short tree does not become its height) and above this stem's own ground
                tc = (zs[near] - z0) / dz
                dist = np.hypot(top_pts[near, 0] - (x0 + dx * tc), top_pts[near, 1] - (y0 + dy * tc))
                cand = near[(dist <= prm.height_radius) & (zs[near] > st.ground_z + 0.5)]
        if not len(cand):
            st.height_note = "no canopy within 1.5 m of the axis above the stem: height not measured"
            continue
        top = np.sort(zs[cand])
        # from the visible stem upward, the crown ends at the first gap between column tops that the returns
        # near the axis do not fill
        base = st.ground_z + max(st.h_top, 2.0)
        for g in np.flatnonzero(np.diff(top) > HEIGHT_GAP_M):
            lo_z, hi_z = top[g], top[g + 1]
            if hi_z <= base:
                continue
            if not _filled(max(lo_z, base), hi_z, near, top_pts, occ, st.axis, prm.height_radius):
                cut = int(g) + 1
                st.height_note = (f"{len(top) - cut} canopy column(s) above an empty gap of more than "
                                  f"{HEIGHT_GAP_M:g} m (a taller neighbour's crown or stray returns) left out of the height")
                top = top[:cut]
                break
        k = min(4, max(0, len(top) - 1) // 2)       # 5th highest column; with few columns not the lowest one
        st.height = float(top[len(top) - 1 - k] - st.ground_z)
        if st.height <= 0:
            st.height = 0.0
            st.height_note = "no canopy above the stem's ground: height not measured"


def detect(xyz: np.ndarray, hag: np.ndarray, wood: np.ndarray, prm: Params, ground: GroundModel, log=print,
           vegetation: Optional[np.ndarray] = None, cancel=None, progress=None):
    """Stems of a cloud: ``xyz`` metres (true elevation), ``hag`` height above ground, ``wood`` mask of the
    points searched for stems, ``vegetation`` mask used for tree heights (default: ``wood``)."""
    sel = wood & (hag >= prm.h_min) & (hag < prm.h_max)
    log(f"Stem search: {int(sel.sum()):,d} points between {prm.h_min:g} and {prm.h_max:g} m above ground")
    def part(a, b):
        return None if progress is None else (lambda f: progress(a + (b - a) * f))

    circles, stems = _search(xyz, hag, wood, sel, prm, ground, log, cancel, part(0.0, 0.45), part(0.45, 0.7))
    sparse = dataclasses.replace(prm, **SPARSE_SECTIONS)
    if prm.sparse_search:
        # a stem visible in the wood points but with too few returns per 0.2 m section is found in 0.5 m
        # sections; stems of the 0.2 m search are kept as they are, the new ones only added
        _, coarse = _search(xyz, hag, wood, sel, sparse, ground, log, cancel, part(0.7, 0.78), part(0.78, 0.85))
        kept = [st for st in stems if st.valid]
        tree = cKDTree(np.array([[st.x, st.y] for st in kept])) if kept else None
        veg = wood if vegetation is None else vegetation
        bh = np.flatnonzero(veg & (hag > 1.0) & (hag < 1.6))
        bh_tree = cKDTree(xyz[bh, :2]) if len(bh) else None
        added = filled = 0
        for st in coarse:
            if not st.valid:
                continue                  # the 0.2 m search reports the rejected chains
            if st.diameter > SPARSE_MAX_DIAMETER or (bh_tree is not None and _filled_disc(st, xyz[bh, :2], bh_tree)):
                filled += 1               # a thinly scanned candidate this wide is a shrub or joined structures
                continue
            if tree is not None:
                near = tree.query_ball_point([st.x, st.y], 0.3 + 0.5 * (st.diameter + max(k.diameter for k in kept)))
                if any(np.hypot(kept[j].x - st.x, kept[j].y - st.y) < max(0.3, 0.5 * (kept[j].diameter + st.diameter))
                       for j in near):
                    continue
            st.scale = sparse.section
            st.flags.append(f"found in {sparse.section:g} m sections (few returns on the stem)")
            stems.append(st)
            added += 1
        log(f"Stem search in {sparse.section:g} m sections: {added:,d} more stems (too few returns for "
            f"{prm.section:g} m sections)" + (f"; {filled:,d} filled or too wide left out" if filled else ""))
    if progress is not None:
        progress(0.85)
    if prm.tree_heights:
        stem_heights(stems, xyz, hag, wood if vegetation is None else vegetation, prm, cancel)
    if progress is not None:
        progress(1.0)
    for st in stems:
        if st.valid:
            st.quality = final_grade(st)
            st.confidence = detection_confidence(st, sparse if st.scale > prm.section else prm)
    return circles, stems


def _filled_disc(st: Stem, xy: np.ndarray, tree) -> bool:
    """A circle densely filled with returns at breast height (more within 0.6 r than on the ring, and at least 30)
    is not a bole cross-section (scans see the bark): seen where thick sections join separate structures."""
    r = st.diameter / 2
    idx = tree.query_ball_point([st.x, st.y], r + 0.1)
    if not idx:
        return False
    d = np.hypot(xy[idx, 0] - st.x, xy[idx, 1] - st.y)
    inner = int((d < 0.6 * r).sum())
    return inner >= 30 and inner > int((np.abs(d - r) < max(0.03, 0.15 * r)).sum())


# stem search for stems with few returns: sections and DBH slices that pool more of them
SPARSE_SECTIONS = dict(section=0.5, min_cells=8, min_sectors=4, link=0.12, slice_thickness=0.20,
                       dbh_half_window=0.30)
SPARSE_MAX_DIAMETER = 1.0     # m: stems found only in 0.5 m sections (the 0.2 m search accepts up to d_max)


def _search(xyz, hag, wood, sel, prm, ground, log, cancel, progress_sections, progress_refine):
    """Sections, chains and axis measurement at the section thickness of ``prm``."""
    circles = section_circles(xyz[sel, :2], hag[sel], prm, log, cancel, progress_sections)
    if circles:
        ground_at = ground.z_at(np.array([c.x for c in circles]), np.array([c.y for c in circles]))
        for c, g in zip(circles, np.atleast_1d(ground_at)):
            c.elev = float(g) + c.z
    stems = chain_circles(circles, prm, log)
    refine_stems(stems, xyz, hag, wood, prm, ground, log, cancel, progress_refine)
    return circles, stems
