"""Per-building attributes, QA flags and confidence score (Stage 8)."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy import ndimage

from .geom import compactness, densify_boundary


def nodata_stats(poly: Polygon, xy: np.ndarray, cell: float = 0.5) -> tuple[float, float]:
    """Share of cells inside poly without returns; radius of largest empty disc."""
    x0, y0, x1, y1 = poly.bounds
    nx = max(1, int(np.ceil((x1 - x0) / cell)))
    ny = max(1, int(np.ceil((y1 - y0) / cell)))
    if nx * ny > 4_000_000:
        cell *= np.sqrt(nx * ny / 4_000_000)
        nx = max(1, int(np.ceil((x1 - x0) / cell)))
        ny = max(1, int(np.ceil((y1 - y0) / cell)))
    gx = x0 + (np.arange(nx) + 0.5) * cell
    gy = y0 + (np.arange(ny) + 0.5) * cell
    X, Y = np.meshgrid(gx, gy)
    inside = shapely.contains_xy(poly, X, Y)
    if inside.sum() == 0:
        return 0.0, 0.0
    occ = np.zeros((ny, nx), bool)
    c = np.clip(((xy[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    r = np.clip(((xy[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    occ[r, c] = True
    empty = inside & ~occ
    frac = float(empty.sum() / inside.sum())
    # distance from empty cells to nearest occupied cell (outside counts as occupied)
    dist = ndimage.distance_transform_edt(empty) * cell
    return frac, float(dist.max()) if empty.any() else 0.0


def roof_type(planes: list, idx_planes: list[int], ridges: list, flat_deg: float) -> str:
    if not idx_planes:
        return "unknown"
    areas = np.array([planes[i].area for i in idx_planes])
    slopes = np.array([planes[i].slope_deg for i in idx_planes])
    tot = areas.sum()
    if tot <= 0:
        return "unknown"
    flat_share = areas[slopes < flat_deg].sum() / tot
    if flat_share >= 0.8:
        flat_planes = [planes[i] for i, s in zip(idx_planes, slopes) if s < flat_deg]
        zs = [p.centroid[2] for p in flat_planes if p.area >= 5]
        return "multi-flat" if len(zs) > 1 and (max(zs) - min(zs)) > 1.0 else "flat"
    big = [i for i, a in zip(idx_planes, areas) if a >= 0.05 * tot and planes[i].slope_deg >= flat_deg]
    if len(big) == 1:
        return "single"
    if len(big) == 2:
        a0, a1 = planes[big[0]].aspect_vec, planes[big[1]].aspect_vec
        return "gable" if a0 @ a1 < -0.85 else "complex"
    if len(big) == 4:
        asp = np.array([planes[i].aspect_vec for i in big])
        ang = np.sort(np.degrees(np.arctan2(asp[:, 1], asp[:, 0])) % 360)
        gaps = np.diff(np.r_[ang, ang[0] + 360])
        if np.all(np.abs(gaps - 90) < 25):
            return "hip"
    return "complex"


def confidence(rho: float, nodata_frac: float, bnd_support: float, reg_rms: float, s: float,
               cand_frac: float, veg_frac: float, split_experimental: bool) -> tuple[float, str]:
    c_rho = min(1.0, rho / 10.0) ** 0.5
    c_cov = max(0.0, 1.0 - nodata_frac / 0.20)
    c_bnd = float(np.clip(bnd_support, 0, 1))
    # boundary points of a perfect fit scatter by ~0.2-0.5 s (sampling), so only
    # the residual above 0.5 s is penalised
    rms = reg_rms if np.isfinite(reg_rms) else 3 * s
    c_fit = float(np.exp(-max(0.0, rms - 0.5 * s) / max(s, 1e-6)))
    c_sem = float(np.clip(1 - 0.5 * cand_frac - veg_frac, 0, 1))
    if split_experimental:
        c_sem *= 0.8
    score = 100.0 * c_rho * c_cov * c_bnd * c_fit * c_sem
    grade = "A" if score >= 80 else ("B" if score >= 60 else "C")
    return round(score, 1), grade


def boundary_support(poly: Polygon, roof_xy: np.ndarray, r: float, step: float = 0.5) -> float:
    """Share of perimeter with at least one roof point within r."""
    from scipy.spatial import cKDTree
    samples = densify_boundary(poly, step)
    if len(samples) == 0 or len(roof_xy) == 0:
        return 0.0
    d, _ = cKDTree(roof_xy).query(samples, k=1, distance_upper_bound=r + 1e-9)
    return float(np.mean(np.isfinite(d)))


def veg_contact(poly: Polygon, veg_xy: np.ndarray, dist: float = 1.0, step: float = 0.5) -> float:
    from scipy.spatial import cKDTree
    samples = densify_boundary(poly, step)
    if len(samples) == 0 or len(veg_xy) == 0:
        return 0.0
    d, _ = cKDTree(veg_xy).query(samples, k=1, distance_upper_bound=dist)
    return float(np.mean(np.isfinite(d)))


def height_attrs(roof_z: np.ndarray, ground_z_ring: np.ndarray, dtm_fallback: float) -> dict:
    if len(ground_z_ring) >= 5:
        hg = float(np.percentile(ground_z_ring, 5))
        src = "ground_ring"
    else:
        hg = float(dtm_fallback)
        src = "dtm"
    if len(roof_z) == 0:
        return dict(h_ground=hg, h_ground_src=src, h_roof_min=None, h_roof_50p=None,
                    h_roof_70p=None, h_roof_max=None)
    p = np.percentile(roof_z, [0, 50, 70, 100])
    return dict(h_ground=hg, h_ground_src=src, h_roof_min=float(p[0]), h_roof_50p=float(p[1]),
                h_roof_70p=float(p[2]), h_roof_max=float(p[3]))


def floors_estimate(h70: float | None, hg: float, storey: float, max_floors: int):
    if h70 is None:
        return None
    f = int(round((h70 - hg) / storey))
    if f < 1:
        f = 1
    return None if f > max_floors else f


# fields whose values are absolute elevations (vertical datum of the point cloud)
_Z_RENAME = {"h_ground": "z_ground", "h_ground_src": "z_ground_src", "h_roof_min": "z_roof_min",
             "h_roof_50p": "z_roof_50p", "h_roof_70p": "z_roof_70p", "h_roof_max": "z_roof_max",
             "h_eave": "z_eave", "h_ridge": "z_ridge"}


def finalize_heights(at: dict, ground_ok: bool, z_datum: str, P) -> None:
    """Absolute elevations become z_* (with their datum); heights above ground are height_*
    (review A01: H_* fields holding elevations were easy to misread as building heights)."""
    for k, v in _Z_RENAME.items():
        if k in at:
            at[v] = at.pop(k)
    at["z_datum"] = z_datum
    zg = at.get("z_ground") if ground_ok else None
    if not ground_ok:
        at["z_ground"] = None
        at["z_ground_src"] = "unsupported"

    def rel(z):
        return None if (z is None or zg is None) else float(z - zg)
    at["height_70p"] = rel(at.get("z_roof_70p"))
    at["height_max"] = rel(at.get("z_roof_max"))
    at["height_eave"] = rel(at.get("z_eave"))
    at["floors_est"] = (floors_estimate(at.get("z_roof_70p"), zg, P.storey_height, P.max_floors)
                        if zg is not None else None)


# Flags that send an object to a reviewer, most serious first, each with what to check
# (review R3-03: clipping, data-edge truncation and wall fallbacks did not reach the queue).
# Priority 1 = the geometry may be incomplete or is not from the full model; 2 = the shape or the
# unit may be wrong; 3 = the evidence is weak.
REVIEW_HINTS: dict[str, tuple[int, str]] = {
    "SEAM_INCOMPLETE": (1, "roof still cut by the read window after completion: check its full extent"),
    "TILE_EDGE": (1, "roof reaches the end of the data: it may be cut, check against the neighbouring data"),
    "OVERLAP_CLIPPED": (1, "outline cut where it overlapped a neighbour: check the shared boundary; heights, "
                           "point counts and support values describe the object before the cut"),
    "GROUND_UNSUPPORTED": (1, "no ground returns: heights unknown"),
    "REG_FALLBACK": (1, "no shape model fitted: outline is the simplified point boundary"),
    "WALL_FALLBACK": (1, "wall footprint could not be built: it equals the roof outline"),
    "WALL_REPAIRED": (1, "wall offsets collapsed part of the outline: check thin parts and acute corners"),
    "WALL_UNIFORM": (2, "per-edge wall model replaced by one mean overhang: check the wall line"),
    "REG_DEVIATION": (2, "outline departs from the roof points: check the shape"),
    "REG_PARTIAL": (2, "a roof section the shape model left out was joined back with its traced outline: "
                       "check that part"),
    "UNDERSEG_SUSPECT": (2, "probably several buildings under one roof: split if needed"),
    "SPLIT_EXPERIMENTAL": (2, "split along a height step: check the dividing line"),
    "COURT_IRREGULAR": (2, "courtyard with weak evidence: check that it exists"),
    "GLASS_SUSPECT": (3, "sparse returns (glass or dark roof): outline uncertain"),
    "NODATA_GAP": (3, "large area without returns inside the outline"),
    "PC_INSUFFICIENT": (3, "under 1 point per m2: outline uncertain"),
    "FROM_CANDIDATE": (3, "built from unclassified candidate points: check it is a building"),
    "LOW_CONF": (3, "weak support for the outline (grade C)"),
}
REVIEW_FLAGS = tuple(k for k in REVIEW_HINTS if k != "LOW_CONF")
HINT_MAX = 254          # longest text a Shapefile field holds


def join_hints(parts: list[str], limit: int = HINT_MAX) -> str:
    """Join review hints, most serious first, without ever cutting one in the middle (review R4:
    133 hints ended mid-sentence at 250 characters). Hints that do not fit are counted at the
    end; the full list of reasons is always in review_why."""
    out, used = [], 0
    for k, t in enumerate(parts):
        rest = len(parts) - k - 1
        tail = f" (+{rest} more: see review_why)" if rest else ""
        add = len(t) + (2 if out else 0)
        if used + add + len(tail) > limit:
            left = len(parts) - k
            return "; ".join(out) + f" (+{left} more: see review_why)" if out else t[:limit]
        out.append(t)
        used += add
    return "; ".join(out)


def finalize_confidence(at: dict, flags: set) -> None:
    """Three separate statements instead of one score (review A01):
    conf_roof   how well the roof outline is supported by the points (0-100, uncalibrated)
    conf_wall   the wall footprint: roof confidence capped by how much of the perimeter had
                measured facade evidence (regional / prior overhangs cap the grade at B / C; a
                wall that is not the per-edge model -- uniform or fallback -- is grade C)
    id_status   whether the polygon is likely one building or a group of registry units
    review      1 = a person should look; review_why lists the reasons, most serious first
                (LOW_CONF when the only reason is a grade C outline), review_prio the most
                serious priority (1-3, 0 = no known issue), review_hint what to check"""
    s, g = confidence(at["pt_density"], at["nodata_frac"], at["bnd_support"], at["reg_rms"],
                      1 / np.sqrt(max(at["pt_density"], 1e-6)), at["cand_frac"], at["veg_contact_frac"],
                      "SPLIT_EXPERIMENTAL" in flags)
    at["conf_roof"], at["conf_roof_grade"] = s, g
    ev = at.get("wall_evidence_frac") or 0.0
    cap = 100.0 if ev >= 0.5 else (79.9 if ev >= 0.2 else 59.9)
    if flags & {"WALL_UNIFORM", "WALL_FALLBACK", "WALL_REPAIRED"}:
        cap = 59.9                     # the facade evidence was measured but is not what the wall uses
    sw = round(min(s, cap), 1)
    at["conf_wall"], at["conf_wall_grade"] = sw, ("A" if sw >= 80 else ("B" if sw >= 60 else "C"))
    if "WALL_FALLBACK" in flags:
        at["overhang_method"] = "none"
    elif "WALL_UNIFORM" in flags:
        at["overhang_method"] = "uniform_mean"
    multi = "UNDERSEG_SUSPECT" in flags or (at.get("n_split_candidates") or 0) > 0
    at["id_status"] = "multi_unit_suspect" if multi else "single"
    why = [f for f in REVIEW_FLAGS if f in flags]
    if not why and g == "C":
        why = ["LOW_CONF"]
    at["review_why"] = ";".join(why)
    at["review"] = int(bool(why))
    at["review_prio"] = min((REVIEW_HINTS[f][0] for f in why), default=0)
    at["review_hint"] = join_hints([REVIEW_HINTS[f][1] for f in why])
    # what the attributes that are not recomputed from the final geometry describe (review R4-04)
    at["attr_scope"] = "before_cut" if "OVERLAP_CLIPPED" in flags else "object"
