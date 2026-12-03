"""Build the reviewer's worklist: one ordered layer of everything a person should look at.

The footprint output is meant to be reviewed. This tool turns the flags of a delivered GeoPackage
into a single `review_queue` layer, in this order, so that a reviewer steps through it instead
of searching the map:

  1. kind `possible_miss`, priority 1: possibly MISSING buildings, i.e. located groups of building
     points that gave no polygon for a reason a person should check (unaccounted points, a seam
     roof not found again, a processing error, no outline, or a reason this tool does not know);
  2. kind `building`: every object with review = 1 or a reason in review_why, by priority and,
     within a priority, by `conf_roof` (lowest first; objects without a score first):
       priority 1  geometry may be incomplete or is not the full model (cut by the end of the
                   data, cut where it overlapped a neighbour, wall or shape fallback);
       priority 2  shape or unit may be wrong (outline departs from the points, several
                   buildings under one roof, uniform wall, weak courtyard; REGISTRY_CHILD: a unit
                   cut by split_by_registry.py, every such child is queued; NO_REVIEW_STATE: the
                   review fields of the object are empty);
       priority 3  weak evidence only (sparse returns, large gaps, grade C);
  3. kind `removed_by_rule`, priority 4: candidates the engine removed or did not draw by a rule,
     largest first: every `below_min_height` record (check it against your minimum-height
     specification), and `contained_in_larger`, `overlap_removed`,
     `overlap_part_below_min_area` when the removal is material: `area_out` (the removed area
     outside the roof that replaced it) >= 2.5 m2 when the bundle has that value, else the
     record's `area` >= 10 m2 (a record with neither is queued). The small-cluster reasons
     (too_few_points, part_too_few_points, too_small, below_min_area) stay in `rejected_groups`
     only, unless --all-rejections is given;
  4. kind `sample`, priority 5 (only with --sample-unflagged): a reproducible random sample of
     the objects that are not in the queue, as a quality check of the unflagged output.

Columns: rank (1 = first), task_id, priority, kind, id (object id, or id of the rejected group),
why (all reasons), hint (what to check, in words; never cut inside a word), score, area, status,
note, and the geometry (wall footprint, or the outline / box of the rejected group).
`task_id` is stable: it is made from the kind and the id, not from the rank. `status` (new tasks:
"open") and `note` are the reviewer's: when BUNDLE.gpkg, a delivery given with --carry-from or
an existing OUT.gpkg already holds a `review_queue`, status and note of the tasks with the same
task_id are carried over, and tasks that no longer exist go to the layer `review_queue_closed`
with the reason in `closed_why`, so a reviewer's notes are never deleted. A state is carried to
the task of the same id at the same place only: when the points changed and another object,
somewhere else, has the id now, its task starts open and the earlier state goes to
`review_queue_closed` (its task_id followed by @ and the place it was written for). The queue is
written even when it is empty. --carry-from PREVIOUS.gpkg is for a delivery that is built somewhere else
before it replaces the earlier one (a set of tiles): PREVIOUS.gpkg is the earlier delivery; it
is only read, and it must be in the CRS of the bundle.

What goes in: a footprint delivery (tile or assembled mosaic;
run this tool last, and again after anything changed). Its layers must carry the same projected
CRS in metres or in feet; `area` is in square metres in both cases. What comes out: OUT.gpkg = the bundle plus `review_queue` (and
`review_queue_closed`); every other layer is copied unchanged. OUT.gpkg must not be BUNDLE.gpkg
and is replaced only when the run succeeds. Before finishing the tool checks that every object
with review = 1, a reason, or a registry cut is in the written queue, and fails otherwise.

Usage: python scripts/review_queue.py BUNDLE.gpkg OUT.gpkg [--all-rejections]
                                      [--sample-unflagged FRACTION] [--seed N]
                                      [--carry-from PREVIOUS.gpkg]
Prints a summary: objects per priority, how many need no review, and for every rejection reason
how many records were queued and how many were left in `rejected_groups` only.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/: the footprints package
sys.path.insert(0, str(Path(__file__).parent))

# rejections that may hide a real building: a person should look
MISSING = ("unaccounted_points", "steep_points_only", "seam_roof_not_found", "error", "regularization_failed",
           "no_outline")
# removed or not drawn by a rule (review R4, section 7): queued after the buildings
RULE_ALWAYS = ("below_min_height",)
RULE_MATERIAL = ("contained_in_larger", "overlap_removed", "overlap_part_below_min_area")
# small clusters: counted and located in rejected_groups, queued only with --all-rejections
SMALL = ("too_few_points", "part_too_few_points", "too_small", "below_min_area")
MATERIAL_AREA_OUT, MATERIAL_AREA = 2.5, 10.0      # m2: removed area outside the larger roof / area of the record
K_MISS, K_BLD, K_RULE, K_SAMPLE = "possible_miss", "building", "removed_by_rule", "sample"
ORDER = {K_MISS: 0, K_BLD: 1, K_RULE: 2, K_SAMPLE: 3}
PREFIX = {K_MISS: "miss", K_BLD: "bld", K_RULE: "rem", K_SAMPLE: "smp"}
P_MISS, P_RULE, P_SAMPLE = 1, 4, 5
COLUMNS = ["rank", "task_id", "priority", "kind", "id", "why", "hint", "score", "area", "status", "note", "geometry"]
TYPES = dict(rank="int64", priority="int64", score="float64", area="float64", _score="float64", _size="float64")
# the queue's own words; a record's own `hint` is preferred when it has one
RULE_HINTS = {
    "below_min_height": "low structure not drawn; check it against your minimum-height specification",
    "contained_in_larger": "removed by the majority-containment rule (more than half inside a larger roof); "
                           "check that nothing real lay outside it",
    "overlap_removed": "removed: nothing was left after cutting its overlap with a stronger neighbour; "
                       "check that nothing real was lost",
    "overlap_part_below_min_area": "piece under the minimum area left by an overlap cut, not drawn; "
                                   "check that it is not part of a building",
}
# hints of earlier engine versions that state more than the rule knows (review R4, section 7)
SUPERSEDED = ("object lying mostly inside a larger roof: removed as a duplicate",
              "building-class returns under the minimum height above ground (slab, deck, platform): not extracted")
HINT_SAMPLE = ("Quality sample of the objects without a known issue (not a suspected defect): check the outline "
               "against the points and note what you find.")
HINT_NO_STATE = "The review fields of this object are empty, so its state is unknown: check it."
GONE, UNQUEUED = "object no longer in bundle", "no longer in the queue (object still in bundle)"
# the id of an object is its tile and the number of its group of points: when the points change,
# another object can get the id an earlier one had
MOVED = "another object has this id now (the data changed): this state was written for an object elsewhere"


def _txt(v) -> str:
    return "" if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))) else str(v)


def _clip(h: str, more: str = " (more: see why)") -> str:
    """At most 254 characters, cut between two words, never inside one."""
    from _bundle import HINT_MAX
    if len(h) <= HINT_MAX:
        return h
    return h[:HINT_MAX - len(more) + 1].rsplit(" ", 1)[0].rstrip(" ;,:") + more


def building_hint(why: str, hint: str) -> str:
    """The object's hint. The engine wrote the first three reasons only, cut at 250 characters:
    when the stored hint is such a cut, it is rebuilt from the full reason list, whole clauses only."""
    from footprints.attributes import REVIEW_HINTS
    from _bundle import fit_hint
    reasons = [f for f in why.split(";") if f]
    if reasons and all(f in REVIEW_HINTS for f in reasons):
        clauses = [REVIEW_HINTS[f][1] for f in reasons]
        full = "; ".join(clauses)
        if not hint or (hint != full and full.startswith(hint.rstrip())):
            return fit_hint("", clauses, more=" (more: see why)")
    return _clip(hint)


def _num(g: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(g[col], errors="coerce") if col in g else pd.Series(np.nan, index=g.index)


def _str(g: pd.DataFrame, col: str) -> pd.Series:
    return g[col].map(_txt) if col in g else pd.Series("", index=g.index)


def needs_review(g: pd.DataFrame) -> pd.Series:
    """Objects that must be in the queue: review = 1, any reason, or a unit cut by the registry
    (also one written by an earlier split_by_registry.py, which emptied its review fields)."""
    return (_num(g, "review") > 0) | (_str(g, "review_why") != "") | (_str(g, "prior_use") == "split")


def with_roof_flags(wall: gpd.GeoDataFrame, roof: pd.DataFrame) -> tuple[gpd.GeoDataFrame, int]:
    """The queue is drawn on the wall footprints. If the two layers disagree and only the roof
    layer sends an object to review, the object is queued with the roof layer's reasons: a known
    reason in either layer reaches the queue. Returns (wall rows to queue from, how many differ)."""
    if "bid" not in wall or "bid" not in roof:
        return wall, 0
    r = roof[needs_review(roof)].drop_duplicates("bid").set_index("bid")
    idx = [i for i in wall.index[~needs_review(wall)] if wall.at[i, "bid"] in r.index]
    if not idx:
        return wall, 0
    wall = wall.copy()
    for c in ("review", "review_why", "review_prio", "review_hint", "prior_use", "parent_bid"):
        if c in r:
            col = (wall[c] if c in wall else pd.Series(None, index=wall.index)).astype(object)
            col.loc[idx] = [r.at[wall.at[i, "bid"], c] for i in idx]
            wall[c] = col
    return wall, len(idx)


def material(x) -> tuple[bool, float]:
    """(is the removal material, the area that decides it)."""
    ao, ar = pd.to_numeric(x.get("area_out"), errors="coerce"), pd.to_numeric(x.get("area"), errors="coerce")
    if pd.notna(ao):
        return bool(ao >= MATERIAL_AREA_OUT), float(ao)
    if pd.notna(ar):
        return bool(ar >= MATERIAL_AREA), float(ar)
    return True, float("inf")                             # size unknown: not shown to be small


def task_ids(q: pd.DataFrame) -> list[str]:
    """Stable ids from the kind and the object id (and the reason, for a rejected group): the
    same task has the same id whatever its rank. Records that share kind, reason and id are told
    apart by where they are (metre), then by their geometry."""
    base = []
    for kind, ident, why in zip(q["kind"], q["id"], q["why"]):
        p = PREFIX.get(_txt(kind), _txt(kind) or "task")
        base.append(f"{p}:{_txt(ident)}" if kind in (K_BLD, K_SAMPLE) else f"{p}:{_txt(why)}:{_txt(ident)}")
    out = list(base)
    for level in (1, 2):
        groups: dict[str, list[int]] = {}
        for i, t in enumerate(out):
            groups.setdefault(t, []).append(i)
        for t, idx in groups.items():
            if len(idx) < 2:
                continue
            if level == 1:
                for i in idx:
                    g = q.geometry.iloc[i]
                    b = (0, 0, 0, 0) if g is None or g.is_empty else g.bounds
                    out[i] = f"{t}@{(b[0] + b[2]) / 2:.0f}_{(b[1] + b[3]) / 2:.0f}"
            else:
                key = lambda i: b"" if q.geometry.iloc[i] is None else q.geometry.iloc[i].wkb    # noqa: E731
                for n, i in enumerate(sorted(idx, key=key), 1):
                    out[i] = f"{t}#{n}"
    return out


def _frame(rows: list[dict], crs, columns=COLUMNS) -> gpd.GeoDataFrame:
    """Rows as a layer with fixed column types, also when there are no rows."""
    df = pd.DataFrame(rows, columns=columns)
    for c in columns:
        if c in TYPES:
            v = pd.to_numeric(df[c], errors="coerce")
            df[c] = v.astype(TYPES[c]) if (TYPES[c] != "int64" or v.notna().all()) else v
        elif c != "geometry":
            df[c] = df[c].astype(object)
    return gpd.GeoDataFrame(df.drop(columns="geometry"), geometry=list(df["geometry"]), crs=crs)[columns]


def build_queue(wall: gpd.GeoDataFrame, rejected: gpd.GeoDataFrame | None, all_rejections: bool = False,
                sample_fraction: float = 0.0, seed: int = 0, unit: float = 1.0) -> gpd.GeoDataFrame:
    """unit: the length in metres of the unit of the CRS of the layers; `area` is in square metres."""
    from footprints.io_out import REJECT_HINTS
    rows = []
    sq = float(unit) * float(unit)
    if rejected is not None and len(rejected):
        for _, x in rejected.iterrows():
            reason, own = _txt(x.get("reason")), _txt(x.get("hint")).strip()
            own = "" if own in SUPERSEDED else own
            g = x.geometry                                # any polygon: a box, cells, an outline
            row = dict(id=_txt(x.get("id")), why=reason, score=np.nan, _score=-1.0, _size=0.0,
                       area=float(g.area) * sq if g is not None else np.nan, geometry=g)
            if reason in RULE_ALWAYS + RULE_MATERIAL + SMALL:
                big, size = material(x)
                if not (all_rejections or reason in RULE_ALWAYS or (reason in RULE_MATERIAL and big)):
                    continue                              # stays in rejected_groups only, and is counted
                hint = own or RULE_HINTS.get(reason) or REJECT_HINTS.get(reason, "") or \
                    f"not drawn by the rule '{reason}': check that it is not a building"
                rows.append(dict(row, priority=P_RULE, kind=K_RULE, hint=_clip(hint), _size=-size))
            else:                                         # a possible miss; so is a reason nobody listed
                hint = own or REJECT_HINTS.get(reason, "") or \
                    f"building points without a polygon, reason '{reason}': check for a missed building"
                rows.append(dict(row, priority=P_MISS, kind=K_MISS, hint=_clip(hint)))
    rev, why, child = _num(wall, "review"), _str(wall, "review_why"), _str(wall, "prior_use") == "split"
    hints, parent, bid = _str(wall, "review_hint"), _str(wall, "parent_bid"), _str(wall, "bid")
    score = _num(wall, "conf_roof") / 100.0
    prio = _num(wall, "review_prio").fillna(3).clip(1, 3).astype(int)
    known = needs_review(wall)
    unknown = rev.isna() & ~known                         # review fields empty: the state is not "no review"
    queued = set()
    for i in wall.index[known | unknown]:
        g = wall.geometry[i]
        if known[i]:
            w, p, h = why[i], int(prio[i]), hints[i]
            if not w and child[i]:                        # cut by an earlier split_by_registry.py (review R4-01)
                w, p = "REGISTRY_CHILD", 2
                h = f"Unit cut from block {parent[i]} along the registry: check the cut lines."
            h = building_hint(w, h)
        else:
            w, p, h = "NO_REVIEW_STATE", 2, HINT_NO_STATE
        s = float(score[i]) if np.isfinite(score[i]) else np.nan
        rows.append(dict(priority=p, kind=K_BLD, id=bid[i], why=w, hint=h, score=s, _size=0.0,
                         _score=-1.0 if np.isnan(s) else s, area=float(g.area) * sq, geometry=g))
        queued.add(i)
    if sample_fraction > 0:
        # review R4 (section 7): a risk sample of what no flag points at. Chosen by a hash of the
        # seed and the object id, so it does not depend on row order or on library versions.
        rest = sorted((bid[i], i) for i in wall.index if i not in queued)
        n = min(len(rest), math.ceil(sample_fraction * len(rest)))
        pick = sorted(rest, key=lambda t: (hashlib.sha256(f"{seed}:{t[0]}".encode()).hexdigest(), t[0]))[:n]
        for b, i in pick:
            s = float(score[i]) if np.isfinite(score[i]) else np.nan
            g = wall.geometry[i]
            rows.append(dict(priority=P_SAMPLE, kind=K_SAMPLE, id=b, why="QUALITY_SAMPLE", hint=HINT_SAMPLE, score=s,
                             _size=0.0, _score=-1.0 if np.isnan(s) else s, area=float(g.area) * sq, geometry=g))
    q = _frame(rows, wall.crs, [c for c in COLUMNS if c not in ("rank", "task_id")] + ["_score", "_size"])
    q["status"], q["note"] = "open", ""
    q["task_id"] = task_ids(q)
    q["_kind"] = q["kind"].map(ORDER)
    q = q.sort_values(["_kind", "priority", "_score", "_size", "id", "task_id"], kind="stable").reset_index(drop=True)
    q["rank"] = np.arange(1, len(q) + 1)
    return q[COLUMNS]


def _has_state(status: str, note: str) -> bool:
    return (status not in ("", "open")) or note != ""


def carry_state(q: gpd.GeoDataFrame, old_queues: list, old_closed: list, present: set) -> tuple:
    """Review R4 (section 7): a regenerated queue keeps what the reviewer wrote. `old_queues` /
    `old_closed`: earlier `review_queue` / `review_queue_closed` layers, the input bundle's first,
    then the existing output's (the later one wins where both hold a state; two different notes
    are joined). Returns (queue with status and note carried over, closed tasks, how many
    carried). `present`: ids of the objects and rejected groups in the bundle now."""
    state: dict[str, tuple[str, str]] = {}
    rows: dict[str, dict] = {}
    n_old = 0
    for frames, closed in ((old_closed, True), (old_queues, False)):
        for f in frames:
            f = f.copy()
            if "task_id" not in f:                        # a queue written before tasks had ids
                ok = all(c in f for c in ("kind", "id"))
                f["task_id"] = task_ids(f.assign(why=_str(f, "why"))) if ok else \
                    [f"legacy:{n_old + k + 1}" for k in range(len(f))]
            n_old += len(f)
            for (_, x), t in zip(f.iterrows(), f["task_id"].map(_txt)):
                st, note = _txt(x.get("status")) or "open", _txt(x.get("note"))
                if t in state:
                    st0, note0 = state[t]
                    st = st if st != "open" else st0
                    note = note if (not note0 or note0 == note) else (note0 if not note else f"{note0} | {note}")
                state[t] = (st, note)
                r = {k: v for k, v in x.items()}
                if not closed or not _txt(r.get("closed_why")):
                    r["closed_why"] = "" if not closed else "closed earlier"
                rows[t] = r
    q = q.copy()
    carried = 0
    moved = {}
    for i, t in enumerate(q["task_id"]):
        if t in state:
            # A state is carried to the task of the same id at the same place only. A task of
            # that id somewhere else is about another object (the ids were given again after
            # the data changed): it starts open, and the earlier state is kept, closed.
            was, now = rows[t].get("geometry"), q.geometry.iloc[i]
            if (was is not None and now is not None and not was.is_empty and not now.is_empty
                    and not was.intersects(now)):
                if _has_state(*state[t]):
                    b = was.bounds
                    moved[f"{t}@{(b[0] + b[2]) / 2:.0f}_{(b[1] + b[3]) / 2:.0f}"] = t
                continue
            q.loc[q.index[i], ["status", "note"]] = state[t]
            carried += _has_state(*state[t])
    live = set(q["task_id"])
    out = []
    for t in sorted(rows):
        if t in live:
            continue
        r = dict(rows[t], task_id=t, status=state[t][0], note=state[t][1])
        if not r["closed_why"]:
            r["closed_why"] = UNQUEUED if _txt(r.get("id")) in present else GONE
        out.append(r)
    for new_id in sorted(moved):
        t = moved[new_id]
        out.append(dict(rows[t], task_id=new_id, status=state[t][0], note=state[t][1], closed_why=MOVED))
    cols = COLUMNS[:-1] + ["closed_why"]
    cols += sorted({k for r in out for k in r} - set(cols) - {"geometry"}) + ["geometry"]
    closed = _frame([{c: r.get(c) for c in cols} for r in out], q.crs, cols)
    return q, closed, carried


def check_queue(q: pd.DataFrame, layers: dict) -> None:
    """Self-check (review R4-01): no object with a known reason may be missing from the queue."""
    have = set(q.loc[q["kind"] == K_BLD, "id"].map(_txt))
    for name, g in layers.items():
        need = set(_str(g, "bid")[needs_review(g)])
        lost = sorted(need - have)
        if lost:
            raise RuntimeError(f"review queue incomplete: {len(lost)} object(s) of layer {name} with review = 1 "
                               f"or a reason are not in the queue, e.g. {', '.join(lost[:5])}")


def _write(g: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    kinds = set(g.geom_type.dropna()) if len(g) else set()
    if kinds <= {"Polygon", "MultiPolygon"}:              # one geometry type, also for an empty queue
        g.to_file(path, layer=layer, driver="GPKG", engine="pyogrio", geometry_type="MultiPolygon", promote_to_multi=True)
    else:
        g.to_file(path, layer=layer, driver="GPKG", engine="pyogrio")


def main(argv=None):
    from _bundle import (BundleError, fail, safe_bundle, copy_other_layers, verify_bundle, layer_names,
                         check_bundle_crs, check_crs, layer_crs, metre_factor, _same)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", metavar="BUNDLE.gpkg", help="the bundle to build the worklist for")
    ap.add_argument("out", metavar="OUT.gpkg", help="the bundle plus review_queue (must not be the input)")
    ap.add_argument("--all-rejections", action="store_true",
                    help="queue every record of rejected_groups, also small clusters and immaterial removals")
    ap.add_argument("--sample-unflagged", type=float, default=0.0, metavar="FRACTION",
                    help="add this fraction (0-1) of the objects that are not in the queue as a quality sample (default 0)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the quality sample (default 0)")
    ap.add_argument("--carry-from", metavar="PREVIOUS.gpkg",
                    help="the earlier delivery this one replaces, when OUT.gpkg is written somewhere else first: "
                         "status and note of its review_queue and review_queue_closed are carried over (read only)")
    a = ap.parse_args(argv)
    if not 0 <= a.sample_unflagged <= 1:
        ap.error("--sample-unflagged takes a fraction between 0 and 1")
    src, dst = Path(a.bundle), Path(a.out)
    previous = Path(a.carry_from) if a.carry_from else None
    try:
        crs = check_bundle_crs(src)                       # roof, wall, rejected, old queue: one CRS (review R4-03)
        names = layer_names(src)
        old_q, old_c = [], []
        if previous is not None:
            if not previous.is_file():
                raise BundleError(f"the earlier delivery {previous} (--carry-from) is not a file")
            if _same(previous, src):
                raise BundleError(f"--carry-from must be another file than the bundle ({src})")
        # the bundle first, then the earlier delivery, then the existing output: the later one
        # wins where both hold a state (carry_state)
        sources = [(src, "")]
        if previous is not None and not _same(previous, dst):
            sources.append((previous, "earlier delivery"))
        sources.append((dst, "existing output"))
        for p, what in sources:
            if not p.exists():
                continue
            try:
                have = layer_names(p)
            except Exception as e:                        # only an earlier file can get here
                raise BundleError(f"the {what} {p} cannot be read as a GeoPackage, so a review state in it "
                                  f"could not be carried over; move it away or choose another output ({e})")
            for lay, into in (("review_queue", old_q), ("review_queue_closed", old_c)):
                if lay in have:
                    if what:                              # the file to be replaced must be about the same data
                        check_crs([(f"{src}", crs), (f"{p} [{lay}] ({what}, its review state is carried "
                                                     f"over)", layer_crs(p, lay))])
                    into.append(gpd.read_file(p, layer=lay))
    except BundleError as e:
        fail(e)
    wall = gpd.read_file(src, layer="wall_footprint")
    rej = gpd.read_file(src, layer="rejected_groups") if "rejected_groups" in names else None
    flagged, n_roof = with_roof_flags(wall, gpd.read_file(src, layer="roof_outline", ignore_geometry=True))
    if n_roof:
        print(f"NOTE: {n_roof} objects are sent to review by roof_outline only (the layers disagree): queued with "
              f"the roof layer's reasons")
    q = build_queue(flagged, rej, a.all_rejections, a.sample_unflagged, a.seed, unit=metre_factor(crs))
    present = set(_str(wall, "bid")) | (set(_str(rej, "id")) if rej is not None else set())
    q, closed, carried = carry_state(q, old_q, old_c, present)
    with safe_bundle(dst, [src]) as tmp:
        copied = copy_other_layers(src, tmp, ("review_queue", "review_queue_closed"))
        sizes = dict(copied)
        _write(q, tmp, "review_queue")                    # always, also when empty (review R4-08)
        sizes["review_queue"] = len(q)
        if len(closed) or "review_queue_closed" in names:
            _write(closed, tmp, "review_queue_closed")
            sizes["review_queue_closed"] = len(closed)
        verify_bundle(src, tmp, sizes, copied=copied)
        # self-check on what was written (review R4-01)
        check_queue(gpd.read_file(tmp, layer="review_queue"),
                    {lay: gpd.read_file(tmp, layer=lay, ignore_geometry=True) for lay in ("wall_footprint", "roof_outline")})
    n = len(wall)
    b = q[q["kind"] == K_BLD]
    nb = len(b)
    print(f"{n} buildings: {n - nb} need no review ({(n - nb) / max(n, 1):.0%}), {nb} in the queue")
    for p_, name in ((1, "geometry may be missing / incomplete"), (2, "shape or unit"), (3, "weak evidence")):
        g = q[q["priority"] == p_]
        print(f"  priority {p_} ({name}): {int((g['kind'] == K_BLD).sum())} buildings"
              + (f", {int((g['kind'] == K_MISS).sum())} possible misses" if p_ == 1 else ""))
    print(f"  priority {P_RULE} (removed or not drawn by a rule): {int((q['kind'] == K_RULE).sum())} records")
    if a.sample_unflagged > 0:
        print(f"  priority {P_SAMPLE} (quality sample, fraction {a.sample_unflagged:g}, seed {a.seed}): "
              f"{int((q['kind'] == K_SAMPLE).sum())} of {n - nb} unflagged buildings")
    if rej is not None and len(rej):
        tot = rej["reason"].map(_txt).value_counts()
        got = q[q["kind"].isin([K_MISS, K_RULE])]["why"].value_counts()
        print("rejected groups, by reason: queued / left in rejected_groups only")
        for reason in sorted(tot.index):
            print(f"  {reason}: {int(got.get(reason, 0))} / {int(tot[reason] - got.get(reason, 0))}")
    if old_q or old_c:
        print(f"earlier queue found: status / note carried over for {carried} tasks; "
              f"{len(closed)} tasks in review_queue_closed")
    print("written", dst)


if __name__ == "__main__":
    main()
