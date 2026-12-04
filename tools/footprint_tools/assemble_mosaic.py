"""Assemble the tiles of a mosaic into one deliverable GeoPackage.

Each tile is extracted on its own and is planar on its own. Two neighbouring tiles see the
same roof in different windows and can cluster its points slightly differently: one tile exports
the whole roof, the other a small fragment of it that fell apart in its window (seen on real
data: a 4 m2 fragment inside a 947 m2 roof of the neighbouring tile). Only a step that sees all
tiles can resolve that. This tool

  * puts the roof outlines, wall footprints, rejected groups and split candidates of all tiles
    together;
  * removes objects lying mostly inside a larger roof of another tile (`contained_in_larger`);
  * cuts remaining partial overlaps from the object with the weaker evidence, with the
    extraction's own rule (`OVERLAP_CLIPPED`, review priority 1; every piece outside the overlap
    is kept);
  * recomputes the geometry attributes of every object whose roof or wall is not the geometry it
    came in with, the review fields of every object whose geometry or flags changed, and
    `n_children` of every object (the number of objects of its group in the mosaic);
  * lists everything it removed in `rejected_groups` (outline of the removed object, `area_out`
    = its area outside the roof that replaced it).

It uses the extraction's functions (`drop_contained`, `resolve_overlaps`), so the mosaic follows
the same planarity rule as a single tile: no two objects overlap by more than 0.05 m2.

What goes in: per-tile GeoPackages as the extraction wrote them (layers `roof_outline`,
`wall_footprint` and, when present, `rejected_groups`, `split_candidates`), all in the same
projected CRS in metres or in feet. The rules are in metres and square metres: geometry in feet
is brought to metres for the assembly and written back in the unit of its CRS. Run this tool before the audit and the worklist (finish.py) and before
anybody annotates the tiles. It refuses, and writes nothing, when
  * an input lacks a CRS, has a CRS that is not projected with a unit of length, or the inputs
    (or the layers of one input) are in different CRSs (nothing is relabelled or reprojected);
  * an input holds a layer or a column the extraction did not write (it would be lost).
    `--drop-extra-layers` leaves such layers out on purpose and prints them;
  * two inputs hold the same object id (the same tile given twice).
What comes out: OUT.gpkg with `roof_outline`, `wall_footprint` (same ids, same order),
`rejected_groups` and `split_candidates` when there is something in them. The result does not
depend on the order of the inputs. An existing OUT.gpkg is replaced only when the run succeeds.

Usage: python assemble_mosaic.py OUT.gpkg TILE1.gpkg [TILE2.gpkg ...] [--drop-extra-layers] [--min-area 2.5]
       python assemble_mosaic.py OUTDIR TILE1.gpkg [TILE2.gpkg ...] --delivery NAME [--formats gpkg,shp]
                                 [--record SET.json]
The list of tiles may be given in a file, one argument per line: @tiles.txt.
With --delivery the mosaic is written as a verified delivery in the folder OUTDIR, the same files
a single run of the extraction writes: NAME.gpkg, NAME_run.json (the record of the set: SET.json,
the summary of every tile's run record, the statistics of the assembly), NAME_verification.json
and, with --formats gpkg,shp, the two building layers as Shapefiles.
Prints the statistics (objects in and out, removed, clipped, pieces added, attributes updated);
with --delivery the last line is  ASSEMBLY {statistics}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/: the footprints package
sys.path.insert(0, str(Path(__file__).parent))

SKIP = ("geometry", "bid", "group_id", "n_children", "qa_flags")
KNOWN = ("roof_outline", "wall_footprint", "rejected_groups", "split_candidates")   # what the extraction writes
REJ_COLS = ("id", "reason", "hint", "n_pts", "area", "area_out")


def _clean(v):
    return None if isinstance(v, float) and np.isnan(v) else v


def _wkb(b: dict) -> tuple:
    return shapely.to_wkb(b["geom_roof"]), shapely.to_wkb(b["geom_wall"])


def _geometry_fields(b: dict) -> dict:
    """The geometry attributes of an object as the extraction defines them, from its geometry now."""
    from footprints.pipeline import _final_geometry_attrs
    t = dict(geom_roof=b["geom_roof"], geom_wall=b["geom_wall"], attrs={})
    _final_geometry_attrs(t)
    return t["attrs"]


def _differs(a, b) -> bool:
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)):
        return not (a is None and b is None)
    return abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b)))


def _recount(blds: list[dict]) -> None:
    """n_children = number of objects of the same group in the final list."""
    from footprints.pipeline import _recount_children
    _recount_children(blds)


def _preflight(tiles: list[Path], drop_extra: bool):
    """Refuse before reading anything: missing or unknown layers, missing or mixed CRS. Returns
    the common CRS and the extra layers that will be left out."""
    from _bundle import BundleError, layer_names, bundle_crs_items, check_crs
    if not tiles:
        raise BundleError("no input tile given")
    items, extra = [], []
    for t in tiles:
        if not t.exists():
            raise BundleError(f"input not found: {t}")
        names = layer_names(t)
        for need in ("roof_outline", "wall_footprint"):
            if need not in names:
                raise BundleError(f"{t} is not a tile of the footprint extraction: layer {need} is missing")
        extra += [(lay, str(t)) for lay in names if lay not in KNOWN]
        items += bundle_crs_items(t, KNOWN)
    if extra and not drop_extra:
        raise BundleError("assemble before annotating; " + "; ".join(f"unknown layer {a} in file {b}" for a, b in extra)
                          + ". These layers would be lost. Assemble the tiles as the extraction wrote them, or "
                            "give --drop-extra-layers to leave them out on purpose.")
    return check_crs(items), extra


def _sorted(g: gpd.GeoDataFrame, keys: list[str]) -> gpd.GeoDataFrame:
    """Row order that does not depend on the order of the inputs."""
    k = [g[c].astype(str) for c in keys] + [g.geometry.to_wkb().map(lambda v: b"" if v is None else v)]
    rest = [g[c].astype(str) for c in g.columns if c not in keys and c != "geometry"]
    order = sorted(range(len(g)), key=lambda i: tuple(s.iloc[i] for s in k) + tuple(s.iloc[i] for s in rest))
    return g.iloc[order].reset_index(drop=True)


def _concat(frames: list[gpd.GeoDataFrame], crs, columns: tuple[str, ...] = ()) -> gpd.GeoDataFrame:
    """One frame in the common CRS (the inputs were checked to be in it)."""
    frames = [f.set_crs(crs, allow_override=True) for f in frames if len(f)]
    if not frames:                                        # an explicit, typed, empty layer
        kind = {"n_pts": "int64", "area": "float64", "area_out": "float64"}
        return gpd.GeoDataFrame({c: pd.Series([], dtype=kind.get(c, "object")) for c in columns}, geometry=[], crs=crs)
    df = pd.concat([pd.DataFrame(f).assign(geometry=list(f.geometry)) for f in frames], ignore_index=True)
    for c in columns:
        if c not in df:
            df[c] = np.nan
    df = df[[c for c in df.columns if c != "geometry"] + ["geometry"]]
    return gpd.GeoDataFrame(df, geometry="geometry", crs=crs)


def _assemble(tiles: list[Path], min_area: float = 2.5, drop_extra: bool = False) -> dict:
    from footprints import attributes as A
    from footprints.io_out import to_frames, REJECT_HINTS, FIELDS
    from footprints.pipeline import drop_contained, resolve_overlaps, _drop_record
    from _bundle import BundleError, layer_names, metre_factor, scaled
    tiles = [Path(t) for t in tiles]
    crs, extra = _preflight(tiles, drop_extra)
    unit = metre_factor(crs)                              # 1 for metres: nothing is converted then
    blds, rej, cand, origin = [], [], [], {}
    for t in tiles:
        roof = scaled(gpd.read_file(t, layer="roof_outline"), unit)
        wall = scaled(gpd.read_file(t, layer="wall_footprint"), unit)
        for lay, g in (("roof_outline", roof), ("wall_footprint", wall)):
            alien = [c for c in g.columns if c not in FIELDS and c != "geometry"]
            if alien:                                     # to_frames keeps the extraction's fields only
                raise BundleError(f"assemble before annotating; column(s) {', '.join(alien)} of layer {lay} in file "
                                  f"{t} are not fields of this extraction version and would be lost")
        if sorted(roof["bid"]) != sorted(wall["bid"]) or not roof["bid"].is_unique:
            raise BundleError(f"{t}: roof_outline and wall_footprint do not hold the same, unique object ids")
        wg = dict(zip(wall["bid"], wall.geometry))
        for _, r in roof.iterrows():
            bid = r["bid"]
            if bid in origin:
                raise BundleError(f"object id {bid} is in {origin[bid]} and in {t}: the same tile given twice, or two "
                                  f"tiles with the same name")
            origin[bid] = t
            gid = r["group_id"]
            tail = bid[len(gid) + 1:] if bid.startswith(gid + "_") else "0"
            blds.append(dict(bid=bid, group_id=gid, child=int(tail) if tail.isdigit() else 0,
                             n_children=r.get("n_children", 1), geom_roof=r.geometry, geom_wall=wg[bid],
                             flags={f for f in str(_clean(r.get("qa_flags")) or "").split(";") if f},
                             attrs={k: _clean(v) for k, v in r.items() if k not in SKIP}, edges=[]))
        names = layer_names(t)
        if "rejected_groups" in names:
            rej.append(scaled(gpd.read_file(t, layer="rejected_groups"), unit))
        if "split_candidates" in names:                   # merged, not dropped
            cand.append(scaled(gpd.read_file(t, layer="split_candidates"), unit))
    before = {b["bid"]: (_wkb(b), frozenset(b["flags"]), b["n_children"]) for b in blds}
    n0 = len(blds)
    blds.sort(key=lambda b: b["bid"])
    kept, dropped = drop_contained(blds)
    recs = [_drop_record(b, "contained_in_larger") for b in dropped]
    kept, r2, st = resolve_overlaps(kept, min_area)
    recs += r2
    changed = stale = 0
    for b in kept:
        wkb0, flags0, _ = before.get(b["bid"], (None, None, None))      # None: a new piece
        moved = wkb0 != _wkb(b)
        # the test is the geometry itself, not the flags (an object that came in already
        # OVERLAP_CLIPPED and is cut again kept its old area)
        fresh = _geometry_fields(b)
        wrong = any(_differs(b["attrs"].get(k), v) for k, v in fresh.items())
        if moved or wrong:
            b["attrs"].update(fresh)
            changed += moved
            stale += wrong and not moved                  # came in with fields that did not fit its geometry
        if moved or flags0 != frozenset(b["flags"]):
            A.finalize_confidence(b["attrs"], b["flags"])
    _recount(kept)
    recount = sum(1 for b in kept if b["bid"] in before and before[b["bid"]][2] != b["n_children"])
    roof, wall = to_frames(kept, crs)
    if recs:
        rej.append(gpd.GeoDataFrame(
            {"id": [r["id"] for r in recs], "reason": [r["reason"] for r in recs],
             "hint": [REJECT_HINTS.get(r["reason"], "") for r in recs], "n_pts": [r["n_pts"] for r in recs],
             "area": [np.nan if r.get("area") is None else r["area"] for r in recs],
             "area_out": [np.nan if r.get("area_out") is None else r["area_out"] for r in recs]},
            # the outline of what was removed when the extraction gives it, else its box
            geometry=[shapely.from_wkt(r["wkt"]) if r.get("wkt") else shapely.box(*r["bounds"]) for r in recs],
            crs=crs))
    rj = _sorted(_concat(rej, crs, REJ_COLS), ["id", "reason"]) if rej else None
    sc = _sorted(_concat(cand, crs), []) if cand else None
    if unit != 1.0:                                       # back to the unit of the CRS
        roof, wall, rj, sc = (scaled(g, 1.0 / unit) for g in (roof, wall, rj, sc))
    stats = dict(tiles=len(tiles), objects_in=n0, objects_out=len(kept), removed_contained=len(dropped),
                 clipped=st["clipped"], parts_added=st["parts_added"], removed_by_overlap=st["removed"],
                 changed=int(changed), stale_fields_fixed=int(stale), n_children_updated=int(recount),
                 split_candidates=0 if sc is None else len(sc), crs=crs.to_string(),
                 dropped_extra_layers=[f"{a} ({b})" for a, b in extra])
    return dict(roof=roof, wall=wall, rejected=rj, split_candidates=sc, stats=stats)


def assemble(tiles: list[Path], min_area: float = 2.5, drop_extra: bool = False):
    """Returns (roof frame, wall frame, rejected frame or None, statistics)."""
    r = _assemble(tiles, min_area, drop_extra)
    return r["roof"], r["wall"], r["rejected"], r["stats"]


def write(out: Path, tiles: list[Path], min_area: float = 2.5, drop_extra: bool = False) -> dict:
    import pyogrio
    from _bundle import safe_bundle
    tiles = [Path(t) for t in tiles]
    r = _assemble(tiles, min_area, drop_extra)
    layers = {"roof_outline": r["roof"], "wall_footprint": r["wall"]}
    if r["rejected"] is not None:
        layers["rejected_groups"] = r["rejected"]
    if r["split_candidates"] is not None:
        layers["split_candidates"] = r["split_candidates"]
    with safe_bundle(out, tiles) as tmp:
        for lay, g in layers.items():
            g.to_file(tmp, layer=lay, driver="GPKG")
        for lay, g in layers.items():                     # what was written is what was assembled
            n = int(pyogrio.read_info(tmp, layer=lay)["features"])
            if n != len(g):
                raise RuntimeError(f"layer {lay}: {n} features written, {len(g)} expected")
    return r["stats"]


# ---------------------------------------------------------------------------- delivery of a tile set
def _tile_record(tile: Path) -> dict:
    """The run record the extraction wrote next to a tile ({} when there is none)."""
    try:
        return json.loads(tile.with_name(tile.stem + "_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def set_record(tiles: list[Path], extra: dict | None = None) -> dict:
    """The run record of an assembled set: the totals the plugin reports (as a single run gives
    them) and a summary of every tile's record."""
    runs = [(t, _tile_record(t)) for t in tiles]
    grounds = [r.get("ground_supported") for _, r in runs if r]
    summary = []
    for t, r in runs:
        # n_points_read: the points of the tile's first window (its core and the halo around it)
        summary.append(dict(tile=t.stem, n_points_read=r.get("n_points"),
                            n_building_points_read=r.get("n_building_points"), n_buildings=r.get("n_buildings"),
                            errors=r.get("errors"), ground_supported=r.get("ground_supported"), core=r.get("core"),
                            seam=r.get("seam"), coverage=r.get("coverage"), tile_set=r.get("tile_set"),
                            inputs=r.get("inputs"), note=r.get("note")))
    first = next((r for _, r in runs if r), {})
    rec = dict(extra or {})
    rec.update(tiles=summary, errors=int(sum(int(r.get("errors") or 0) for _, r in runs)),
               ground_supported=(False if any(g is False for g in grounds) else
                                 (True if grounds and all(g is True for g in grounds) else None)),
               scheme=first.get("scheme"), crs=first.get("crs"), provenance=first.get("provenance"),
               params=first.get("params"), z_datum=first.get("z_datum"))
    notes = [f"{s['tile']}: {s['note']}" for s in summary if s.get("note")]
    if notes:
        rec["note"] = "; ".join(notes)
    return rec


def _rejected_records(rj: gpd.GeoDataFrame | None) -> list[dict]:
    """The assembled rejected_groups as the records io_out.write_outputs writes, outline kept."""
    if rj is None:
        return []
    out = []
    for _, r in rj.iterrows():
        g = r.geometry
        n = _clean(r.get("n_pts"))
        out.append(dict(id=str(r["id"]), reason=str(r["reason"]), n_pts=0 if n is None else int(n),
                        area=_clean(r.get("area")), area_out=_clean(r.get("area_out")),
                        bounds=list(g.bounds) if g is not None and not g.is_empty else [0.0, 0.0, 0.0, 0.0],
                        wkt=shapely.to_wkt(g, rounding_precision=-1) if g is not None and not g.is_empty else None))
    return out


def deliver(out_dir: Path, name: str, tiles: list[Path], formats=("gpkg",), record: dict | None = None,
            min_area: float = 2.5) -> dict:
    """Assemble `tiles` and write the mosaic as a verified delivery NAME.* in `out_dir` (the files
    of a single run: GeoPackage, run record, verification record, Shapefiles on request)."""
    from footprints.io_out import write_outputs
    from _bundle import BundleError, _same
    tiles = [Path(t) for t in tiles]
    target = Path(out_dir) / f"{name}.gpkg"
    for t in tiles:
        if _same(target, t):
            raise BundleError(f"the output must be a different file from the input ({t})")
    r = _assemble(tiles, min_area)
    meta = set_record(tiles, record)
    meta.update(n_buildings=len(r["roof"]), assembly=r["stats"], rejected_groups=_rejected_records(r["rejected"]))
    w = write_outputs(r["roof"], r["wall"], out_dir, name, tuple(formats), meta, split_candidates=r["split_candidates"])
    if not w["verification"]["ok"]:
        raise RuntimeError(f"the assembled delivery {name} did not pass its verification")
    return r["stats"]


def main(argv=None):
    from _bundle import BundleError, fail
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 fromfile_prefix_chars="@")
    ap.add_argument("out", metavar="OUT.gpkg", help="the assembled mosaic to write (must not be an input); with "
                                                   "--delivery, the folder of the delivery")
    ap.add_argument("tiles", metavar="TILE.gpkg", nargs="+", help="per-tile GeoPackages as the extraction wrote them")
    ap.add_argument("--drop-extra-layers", action="store_true",
                    help="leave layers the extraction did not write out of the mosaic instead of refusing; they are "
                         "printed")
    ap.add_argument("--min-area", type=float, default=2.5,
                    help="smallest roof piece kept after an overlap cut [m2] (default 2.5, the extraction's minimum)")
    ap.add_argument("--delivery", metavar="NAME", help="write a verified delivery NAME.gpkg (+ records) in the folder OUT")
    ap.add_argument("--formats", default="gpkg", help="with --delivery: gpkg or gpkg,shp")
    ap.add_argument("--record", help="with --delivery: JSON file of facts about the set for NAME_run.json")
    a = ap.parse_args(argv)
    try:
        if a.delivery:
            if a.drop_extra_layers:
                raise BundleError("--drop-extra-layers is not available with --delivery")
            extra = json.loads(Path(a.record).read_text(encoding="utf-8")) if a.record else None
            stats = deliver(Path(a.out), a.delivery, [Path(p) for p in a.tiles], a.formats.split(","), extra,
                            a.min_area)
            print("ASSEMBLY " + json.dumps(stats))
            return 0
        stats = write(Path(a.out), [Path(p) for p in a.tiles], a.min_area, a.drop_extra_layers)
    except BundleError as e:
        fail(e)
    for lay in stats["dropped_extra_layers"]:
        print("left out (--drop-extra-layers):", lay)
    print(stats, "->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
