"""DBH (and stem position, tree height) of every segmented tree, without wood/leaf separation.

Default (``measure_cloud``): one stem search over the whole cloud (every non-ground point is a possible stem point)
with the stem engine of Aerial LiDAR Classifier Pro 3.0.0 (``engine/stems.py`` and ``engine/ground.py``, copied
unchanged; see ``PROVENANCE.md``), then each stem is linked to the segmented tree that owns most points around it.
Alternative (``measure_trees`` + ``measure_unassigned``): each segment searched on its own.

Every row says what it is (``role``) and whether it enters the stand figures (``counted``):

    stem      a stem with a DBH                                   counted unless doubtful
    branch    a second circle chain that overlaps a stem at breast height (fork above breast height, duplicate)
    no stem   a segmented tree without a visible stem: height and crown, no DBH   counted apart (no DBH)
    fragment  a segment without a stem that is part of a tree with a stem (the segmentation split the tree)

Pure CPU: numpy + scipy. Coordinates in metres.

    from tree_dbh import measure_cloud, ground_from_class
    gm = ground_from_class(xyz, classification == 2)          # or the plugin's own SMRF ground
    rows = measure_cloud(xyz, tree_id, gm, exclude=classification == 2)   # one dict per row (see FIELDS)
"""
from __future__ import annotations

import csv
import dataclasses
from typing import Callable, Dict, List, Optional

import numpy as np

from .engine import stems as S
from .engine.ground import GroundModel

__all__ = ["measure_cloud", "measure_trees", "measure_unassigned", "ground_from_class", "write_csv", "FIELDS",
           "Settings", "GroundModel", "STATUS"]
__version__ = "0.2.1"

FIELDS = ["tree_id", "stem", "role", "counted", "x", "y", "dbh_cm", "dbh_status", "quality", "confidence", "doubtful",
          "dbh_height_m", "arc_coverage", "fit_rmse_cm", "dbh_slices", "tree_height_m", "height_source", "tree_points",
          "stem_bottom_m", "stem_top_m", "tilt_deg", "flags"]
# height_source: "segment" (highest point of the segmented tree: the tree's main stem and trees without a stem),
# "stem column" (the engine's height from the points above the stem: second stems in a segment, stems outside every
# tree), empty when neither is available. Diameter and height come from different steps (review, V6/V13).

# engine source -> status shown to users. "sections": DBH voted by the 0.2 m horizontal circle fits within +-0.3 m of
# breast height, a direct local measurement like "slices" (review finding F10).
STATUS = {"slices": "measured", "sections": "measured", "taper": "extrapolated", "predicted": "predicted"}

LEAN_FLAG = "stem leans more than {:.0f} deg: outside the DBH method's range"
FORK_FLAG = "fork above breast height: DBH from the bole sections below the fork"
BRANCH_FLAG = "overlaps stem {} at breast height (branch above a fork, or duplicate): not counted as a tree"
FRAGMENT_FLAG = "part of tree {} (the segmentation split the tree): not counted"


@dataclasses.dataclass
class Settings:
    dbh_height: float = 1.3        # breast height above the uphill ground, m (FIA: 1.3716)
    d_min: float = 0.05            # smallest diameter reported, m
    d_max: float = 1.50            # largest diameter accepted, m
    min_points: int = 200          # smaller segments are reported without a DBH (per-tree mode)
    forks: bool = True             # per-tree mode: also report a second stem that starts below breast height
    fork_below: float = 1.0        # m above ground: a second stem must start below this to count as a tree

    def params(self) -> S.Params:
        return S.Params(dbh_height=self.dbh_height, d_min=self.d_min, d_max=self.d_max)


def ground_from_class(xyz: np.ndarray, ground_mask: np.ndarray) -> GroundModel:
    """Ground model (TIN rasterised at 0.25 m) from the ground points (class 2, or the plugin's SMRF)."""
    if int(np.count_nonzero(ground_mask)) < 3:
        raise ValueError("fewer than 3 ground points: pass class 2 or the plugin's SMRF ground")
    b = (float(xyz[:, 0].min()), float(xyz[:, 1].min()), float(xyz[:, 0].max()), float(xyz[:, 1].max()))
    return GroundModel.from_points(np.asarray(xyz[ground_mask], dtype=np.float64), b)


def _status(st: "S.Stem") -> str:
    return STATUS.get(st.dbh_source, "measured")


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("cancelled")


def _base_xy(xyz: np.ndarray, hag: np.ndarray):
    """Stem position of a tree without a measured stem: median XY of its points 0.5-2 m above ground,
    else of its lowest metre of points."""
    m = (hag > 0.5) & (hag < 2.0)
    if m.sum() < 5:
        m = hag < hag.min() + 1.0
    return float(np.median(xyz[m, 0])), float(np.median(xyz[m, 1]))


def _fix_forks(stems: List["S.Stem"], cfg: Settings) -> None:
    """Review finding F3, handled here without changing the engine: when a chain's DBH comes from the taper above
    (no slice at breast height) but the chain holds at least three consistent circles around breast height whose
    diameter differs by more than 25 % from that DBH, the stem forks above breast height and the engine took the
    branch diameter. The bole sections at breast height are measured directly: use them."""
    for st in stems:
        if not st.valid or st.dbh_source not in ("taper", "predicted") or not st.circles:
            continue
        near = [c for c in st.circles if abs(c.z - cfg.dbh_height) <= 0.35]
        if len(near) < 3:
            continue
        d = np.array([2 * c.r for c in near])
        dm = float(np.median(d))
        if dm <= 0 or np.median(np.abs(d - dm)) * 1.4826 / dm > 0.08 or abs(st.diameter - dm) / dm <= 0.25:
            continue
        st.dbh_axis, st.dbh_axis_n, st.dbh_source = dm, len(near), "sections"
        # 0.2.1: the fit figures of the row are those of these sections, not of the replaced estimate.
        # Quality, confidence and counting were decided before and do not change.
        st.dbh_axis_rmse = float(np.mean([c.rmse for c in near]))
        st.dbh_arc = float(np.mean([c.occupied for c in near])) / cfg.params().sectors
        st.dbh_sd = float(np.median(np.abs(d - dm)) * 1.4826)
        st.dbh_points = int(sum(c.n for c in near))
        st.x, st.y = float(np.median([c.x for c in near])), float(np.median([c.y for c in near]))
        st.hidden_base = False
        st.flags = [f for f in st.flags if "breast height" not in f and "base hidden" not in f] + [FORK_FLAG]


def _overlaps(a: Dict, b: Dict) -> bool:
    """Two stems whose breast-height circles overlap cannot both be trees."""
    return np.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 0.5 * (a["dbh_cm"] + b["dbh_cm"]) / 100


def _stem_row(st: "S.Stem", cfg: Settings, tree: int, stem_no: int, flags: List[str]) -> Dict:
    return {"tree_id": tree, "stem": stem_no, "role": "stem", "x": st.x, "y": st.y,
            "dbh_cm": round(100 * st.diameter, 2), "dbh_status": _status(st), "quality": st.quality,
            "confidence": round(st.confidence, 2), "dbh_height_m": cfg.dbh_height, "arc_coverage": round(st.dbh_arc, 2),
            "fit_rmse_cm": round(100 * st.dbh_axis_rmse, 2), "dbh_slices": int(st.dbh_axis_n),
            "tree_height_m": None, "tree_points": 0, "ground_z": st.ground_z, "stem_bottom_m": round(st.h_bottom, 2),
            "stem_top_m": round(st.h_top, 2), "tilt_deg": round(st.tilt_deg, 1), "flags": "; ".join(flags + st.flags),
            "_rank": (st.hidden_base, _status(st) != "measured", -st.confidence, -st.diameter),
            "height_source": "stem column" if st.height > 0 else None,
            "_col_height": round(st.height, 2) if st.height > 0 else None}


def _set_height(r: Dict, seg_height: Optional[float]) -> None:
    """Main stem (stem 0 of a tree): the segmented tree's height. Other stems: the engine's own column height."""
    if r["stem"] == 0 and r["tree_id"] > 0 and seg_height is not None:
        r["tree_height_m"], r["height_source"] = seg_height, "segment"
    else:
        r["tree_height_m"] = r.get("_col_height")
        r["height_source"] = "stem column" if r["tree_height_m"] is not None else None


def _segments(xyz: np.ndarray, tid: np.ndarray) -> Dict[int, np.ndarray]:
    sel = np.flatnonzero(tid > 0)
    order = sel[np.argsort(tid[sel], kind="stable")]
    ids, starts = np.unique(tid[order], return_index=True)
    bounds = np.r_[starts, len(order)]
    return {int(t): order[bounds[k]:bounds[k + 1]] for k, t in enumerate(ids)}


def _reconcile(rows: List[Dict], seg: Dict[int, np.ndarray], xyz: np.ndarray, ground: GroundModel,
               cancel=None) -> None:
    """One physical stem, one counted tree (review findings F3/F4/F9):
    1. stems overlapping at breast height: the first by (base visible, confidence, diameter) stays a stem, the
       others become ``branch``;
    2. a segment without a stem whose base sits on a counted stem, or which starts more than 2 m above the ground
       with a counted stem under its crown, is a ``fragment`` of that stem's tree (its height then counts for it)."""
    from scipy.spatial import Delaunay
    stems = sorted((r for r in rows if r.get("dbh_cm")), key=lambda r: r["_rank"])
    kept: List[Dict] = []
    for r in stems:
        hit = next((k for k in kept if _overlaps(r, k)), None)
        if hit is None:
            kept.append(r)
        else:
            r["role"] = "branch"
            r["flags"] = "; ".join(f for f in [BRANCH_FLAG.format(f"{hit['tree_id']}.{hit['stem']}"), r.get("flags")] if f)
            if (hit["tree_id"] != r["tree_id"] and r["tree_id"] > 0 and r.get("height_source") == "segment"
                    and hit.get("height_source") == "segment"):   # two segments of one tree: the taller counts
                hit["tree_height_m"] = max(hit["tree_height_m"], r["tree_height_m"])
    if not kept:
        return
    kx = np.array([[k["x"], k["y"]] for k in kept])
    kd = np.array([k["dbh_cm"] / 100 for k in kept])
    by_tree: Dict[int, List[Dict]] = {}
    for r in rows:
        by_tree.setdefault(r["tree_id"], []).append(r)
    for r in rows:
        if r["role"] != "no stem" or r["tree_id"] not in seg:
            continue
        _check(cancel)
        p = xyz[seg[r["tree_id"]]]
        dist = np.hypot(kx[:, 0] - r["x"], kx[:, 1] - r["y"])
        j = int(np.argmin(dist))
        host = None
        if dist[j] < max(0.5, kd[j]):
            host = kept[j]
        else:
            low = float(ground.hag(p).min())
            if low > 2.0 and len(p) >= 4:
                try:
                    inside = Delaunay(p[:, :2]).find_simplex(kx) >= 0
                except Exception:
                    inside = np.zeros(len(kx), bool)
                if inside.any():
                    host = kept[int(np.flatnonzero(inside)[np.argmin(dist[inside])])]
        if host is None or host["tree_id"] == r["tree_id"]:
            continue
        r["role"] = "fragment"
        r["flags"] = FRAGMENT_FLAG.format(host["tree_id"])
        top = r.get("_top_z")
        for h in by_tree.get(host["tree_id"], []):
            if h.get("dbh_cm") and h["stem"] == 0 and top is not None and h.get("_ground_z") is not None:
                h["tree_height_m"] = round(max(h["tree_height_m"] or 0.0, top - h["_ground_z"]), 2)


def _finish(rows: List[Dict]) -> List[Dict]:
    for r in rows:
        r["doubtful"] = _doubtful(r)
        r["counted"] = r["role"] == "stem" and not r["doubtful"]
        for k in ("_rank", "_top_z", "_ground_z", "ground_z", "_col_height"):
            r.pop(k, None)
    return rows


def _lean_flags(found: List["S.Stem"]) -> List["S.Stem"]:
    return [s for s in found if not s.valid and s.reason.startswith("tilt")]


def measure_cloud(xyz: np.ndarray, tree_id: np.ndarray, ground: GroundModel, exclude: Optional[np.ndarray] = None,
                  settings: Optional[Settings] = None, link_share: float = 0.5,
                  progress: Optional[Callable[[float], None]] = None, cancel: Optional[Callable[[], bool]] = None,
                  log: Callable[[str], None] = lambda m: None) -> List[Dict]:
    """Stems first, then trees: one stem search over the whole cloud (all points except ``exclude``, i.e. the
    ground; no wood/leaf), the engine's geometry-only search; each stem goes to the tree that owns at least
    ``link_share`` of the points around it at 0.5-2 m above ground, otherwise it stands alone with a negative id.
    A tree without a stem gets one row without DBH. Rows: ``FIELDS``."""
    from scipy.spatial import cKDTree
    cfg = settings or Settings()
    prm = cfg.params()
    xyz = np.asarray(xyz, dtype=np.float64)
    tid = np.asarray(tree_id).astype(np.int64)
    keep = np.ones(len(xyz), bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    idx = np.flatnonzero(keep)
    hag_all = ground.hag(xyz[idx]) if len(idx) else np.zeros(0)
    band = (hag_all >= prm.h_min - 0.05) & (hag_all < prm.h_max + 0.05)
    sidx, shag = idx[band], hag_all[band]
    if progress is not None:
        progress(0.05)
    found: List[S.Stem] = []
    if len(sidx) >= 50:
        _, found = S.detect(xyz[sidx], shag, np.ones(len(sidx), bool), prm, ground, log=log, cancel=cancel,
                            progress=None if progress is None else (lambda f: progress(0.05 + 0.8 * f)))
        S.link_fragments(found)
        _fix_forks(found, cfg)
    _check(cancel)
    stems = sorted((s for s in found if s.valid and s.diameter >= cfg.d_min), key=lambda s: -s.diameter)
    low = (shag > 0.5) & (shag < 2.0)
    lidx = sidx[low]
    kd = cKDTree(xyz[lidx, :2]) if len(lidx) else None

    def owner_of(x, y, r):
        if kd is None:
            return 0
        ids = tid[lidx[kd.query_ball_point([x, y], r)]]
        if not len(ids):
            return 0
        vals, cnt = np.unique(ids, return_counts=True)
        k = int(np.argmax(cnt))
        return int(vals[k]) if vals[k] > 0 and cnt[k] >= link_share * len(ids) else 0

    owner: Dict[int, int] = {}
    lone = 0
    plan = []
    for st in stems:
        t = owner_of(st.x, st.y, st.diameter / 2 + 0.05)
        if t == 0:
            lone += 1
            plan.append((st, -lone, 0))
        else:
            n = owner.get(t, 0)
            owner[t] = n + 1
            plan.append((st, t, n))
    own = [st for st, t, n in plan if t < 0 or n > 0]      # stems that do not take their segment's height
    if own and len(idx):
        S.stem_heights(own, xyz[idx], hag_all, np.ones(len(idx), bool), prm, cancel)
    rows: List[Dict] = []
    for st, t, n in plan:
        flags = (["stem in points without a tree (tree not segmented)"] if t < 0 else
                 ["second stem in the segment (fork below breast height or merged neighbour)"] if n else [])
        rows.append(_stem_row(st, cfg, t, n, flags))
    leaning = {owner_of(s.x, s.y, max(s.diameter, 0.1) / 2 + 0.05): s for s in _lean_flags(found)}
    seg = _segments(xyz, tid)
    if progress is not None:
        progress(0.9)
    tops = {}
    for t, ix in seg.items():
        _check(cancel)
        p = xyz[ix]
        tops[t] = (float(p[:, 2].max()), len(p))
        if t in owner:
            continue
        x, y = _base_xy(p, ground.hag(p))
        flags = ["no stem found"]
        if t in leaning:
            flags.append(LEAN_FLAG.format(prm.max_tilt_deg))
        rows.append({"tree_id": t, "stem": 0, "role": "no stem", "x": x, "y": y, "dbh_cm": None, "dbh_status": "none",
                     "dbh_height_m": cfg.dbh_height, "tree_points": len(p),
                     "tree_height_m": round(tops[t][0] - float(ground.z_at(x, y)), 2), "flags": "; ".join(flags),
                     "_top_z": tops[t][0]})
    for r in rows:
        if r.get("dbh_cm"):
            seg_h = None
            if r["tree_id"] > 0:
                zt, n = tops[r["tree_id"]]
                seg_h, r["tree_points"] = round(zt - r["ground_z"], 2), n
            _set_height(r, seg_h)
            r["_ground_z"] = r["ground_z"]
        elif r["role"] == "no stem":
            r["height_source"] = "segment"
    _reconcile(rows, seg, xyz, ground, cancel)
    if progress is not None:
        progress(1.0)
    return _finish(rows)


def _doubtful(r: Dict) -> bool:
    """A grade C stem outside every segmented tree: on LAUT TLS only about half of them were real trees, and the
    false ones are often wide. Kept in the tree table, flagged, and reported apart in the stand figures. A
    heuristic chosen on LAUT (development data), not a tree classifier (review finding F15)."""
    return bool(r.get("dbh_cm") and r.get("tree_id", 0) < 0 and r.get("quality") == "C")


def _pick(stems: List["S.Stem"], cfg: Settings) -> List["S.Stem"]:
    """Per-tree mode: main stem of the segment, plus stems starting below ``fork_below`` that stand apart from it."""
    ok = [st for st in stems if st.valid and st.diameter >= cfg.d_min]
    if not ok:
        return []
    ok.sort(key=lambda st: (st.hidden_base, -st.confidence, -st.diameter))
    keep = [ok[0]]
    if cfg.forks:
        for st in ok[1:]:
            if st.hidden_base or st.h_bottom > cfg.fork_below or st.quality == "C":
                continue
            if all(np.hypot(st.x - k.x, st.y - k.y) > max(0.3, 0.5 * (st.diameter + k.diameter)) for k in keep):
                st.flags.append("second stem in the segment (fork below breast height or merged neighbour)")
                keep.append(st)
    return keep


def measure_trees(xyz: np.ndarray, tree_id: np.ndarray, ground: GroundModel, settings: Optional[Settings] = None,
                  progress: Optional[Callable[[float], None]] = None, cancel: Optional[Callable[[], bool]] = None,
                  log: Callable[[str], None] = lambda m: None) -> List[Dict]:
    """Per-tree mode: each segment searched on its own. One row per stem and one row (no DBH) per segment without
    a stem; stems duplicated across segments are reconciled as in ``measure_cloud``."""
    cfg = settings or Settings()
    prm = cfg.params()
    xyz = np.asarray(xyz, dtype=np.float64)
    tid = np.asarray(tree_id).astype(np.int64)
    seg = _segments(xyz, tid)
    rows: List[Dict] = []
    quiet = lambda m: None
    for k, (t, idx) in enumerate(seg.items()):
        _check(cancel)
        p = xyz[idx]
        hag = ground.hag(p)
        top = float(p[:, 2].max())
        stems: List[S.Stem] = []
        leaning = False
        if len(idx) >= cfg.min_points and (hag < prm.h_max).any():
            try:
                _, found = S.detect(p, hag, np.ones(len(idx), bool), prm, ground, log=quiet, cancel=cancel)
                S.link_fragments(found)
                _fix_forks(found, cfg)
                stems = _pick(found, cfg)
                leaning = bool(_lean_flags(found))
            except InterruptedError:
                raise
            except Exception as exc:      # one bad segment must not stop the run
                log(f"tree {t}: stem search failed ({exc})")
        if not stems:
            x, y = _base_xy(p, hag)
            flags = ["no stem found"] + ([LEAN_FLAG.format(prm.max_tilt_deg)] if leaning else [])
            rows.append({"tree_id": t, "stem": 0, "role": "no stem", "x": x, "y": y, "dbh_cm": None,
                         "dbh_status": "none", "dbh_height_m": cfg.dbh_height, "tree_points": len(idx),
                         "tree_height_m": round(top - float(ground.z_at(x, y)), 2), "height_source": "segment",
                         "flags": "; ".join(flags), "_top_z": top})
        for j, st in enumerate(stems):
            r = _stem_row(st, cfg, t, j, [])
            r.update(tree_points=len(idx), _ground_z=st.ground_z)
            _set_height(r, round(top - st.ground_z, 2))
            rows.append(r)
        if progress is not None:
            progress((k + 1) / max(1, len(seg)))
    _reconcile(rows, seg, xyz, ground, cancel)
    return _finish(rows)


def measure_unassigned(xyz: np.ndarray, tree_id: np.ndarray, ground: GroundModel, exclude: Optional[np.ndarray] = None,
                       known: Optional[List[Dict]] = None, settings: Optional[Settings] = None,
                       progress: Optional[Callable[[float], None]] = None, cancel: Optional[Callable[[], bool]] = None,
                       log: Callable[[str], None] = lambda m: None) -> List[Dict]:
    """Per-tree mode: stems among the points the segmentation left without a tree (``tree_id <= 0``, not
    ``exclude``) that reach breast height from below; a stem overlapping one in ``known`` is left out. Rows get
    ``tree_id`` -1, -2, ... and a flag."""
    cfg = settings or Settings()
    prm = cfg.params()
    sel = np.asarray(tree_id) <= 0
    if exclude is not None:
        sel &= ~np.asarray(exclude, dtype=bool)
    idx = np.flatnonzero(sel)
    p = np.asarray(xyz, dtype=np.float64)[idx]
    hag = ground.hag(p) if len(p) else np.zeros(0)
    band = (hag >= prm.h_min - 0.05) & (hag < prm.h_max + 0.05)
    p, hag = p[band], hag[band]
    if len(p) < 50:
        return []
    _, found = S.detect(p, hag, np.ones(len(p), bool), prm, ground, log=log, cancel=cancel, progress=progress)
    S.link_fragments(found)
    _fix_forks(found, cfg)
    have = [(r["x"], r["y"], (r["dbh_cm"] or 0) / 100) for r in (known or []) if r.get("dbh_cm")]
    rows: List[Dict] = []
    for st in sorted((s for s in found if s.valid and not s.hidden_base and s.diameter >= cfg.d_min),
                     key=lambda s: -s.confidence):
        if any(np.hypot(st.x - h[0], st.y - h[1]) < max(0.3, 0.5 * (st.diameter + h[2])) for h in have):
            continue
        have.append((st.x, st.y, st.diameter))
        rows.append(_stem_row(st, cfg, -(len(rows) + 1), 0, ["stem in points without a tree (tree not segmented)"]))
        _set_height(rows[-1], None)
    return _finish(rows)


def write_csv(rows: List[Dict], path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (int(r[k]) if isinstance(r.get(k), (bool, np.bool_)) else r[k]))
                        for k in FIELDS})
