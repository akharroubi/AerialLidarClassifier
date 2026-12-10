"""Conservation audit of a delivery: are there building points without output?

All building-class returns of the point clouds are binned into 1 m cells. A cell is explained
when it lies within 1.5 m of a roof outline of the delivery or at a located rejection (the
outline of the record, + 1 m). Connected patches of unexplained cells are listed: a roof that
two neighbouring tiles each left to the other shows up here, whatever each tile's own accounting
says, and so does anything a post-processing step removed without a record.

This reads the raw classification, not the engine's internal point roles, and it is run on the
ASSEMBLED delivery, so it is independent of the engine's per-tile check (which trusts that a
roof "owned elsewhere" was exported by the other tile). It cannot see buildings whose points
are not in a building class, and it does not judge whether an outline is right.

  python coverage_audit.py --bundle DELIVERY.gpkg --points TILE1.laz TILE2.laz ...
                           [--scheme asprs] [--out-bundle AUDITED.gpkg] [--out PATCHES.gpkg]
                           [--min-cells 10] [--min-pts 30]

  Prints the totals and exits with code 1 when a patch was found. Default patch size: 10 cells
  and 30 returns, the extraction's own.
  --out-bundle writes a copy of the delivery in which every patch is a record of
  `rejected_groups` (reason `audit_unexplained`, with its outline), so that the patches reach the
  reviewer's worklist as possible misses (review_queue.py). It is written whether or not there
  are patches, so the next step of the workflow always has its input.
  --out (default DELIVERY_coverage_patches.gpkg) holds the patches alone, only when there are any.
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
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/: the footprints package
sys.path.insert(0, str(Path(__file__).parent))


def _layers(p):
    import pyogrio
    return {str(r[0]) for r in pyogrio.list_layers(p)}


def audit_delivery(name: str, bundles: list, clouds: list, scheme: str, min_cells: int = 10, min_pts: int = 30,
                   xy_to_metre: float = 1.0):
    """bundles: GeoPackages of the delivery (one mosaic, or its tiles). clouds: (path, bounds or
    None); with bounds only the points in the half-open box count (every point counted once).
    min_pts: returns a patch must hold. xy_to_metre: the length in metres of the unit of the
    CRS of the delivery (and of the clouds and the bounds): the cells are 1 m, so everything is
    brought to metres. Returns (statistics, patch records); the records are in metres."""
    from footprints.config import CLASS_SCHEMES
    from footprints.io_las import read_las, EmptySelection
    from footprints.pipeline import coverage_gaps, _cell_keys
    from _bundle import scaled
    cls = list(CLASS_SCHEMES[scheme]["building"])
    f = float(xy_to_metre)
    roofs, rej, keys = [], [], []
    for b in bundles:
        roofs += [dict(geom_roof=g) for g in scaled(gpd.read_file(b, layer="roof_outline"), f).geometry
                  if g is not None and not g.is_empty]
        if "rejected_groups" in _layers(b):
            # the record's own outline (a box in outputs before v13), not its bounding box
            rej += [dict(bounds=list(g.bounds), wkt=g.wkt)
                    for g in scaled(gpd.read_file(b, layer="rejected_groups"), f).geometry
                    if g is not None and not g.is_empty]
    for path, bounds in clouds:
        try:
            # only x and y are used here: Z is read as it is stored
            pc = read_las(path, classes=cls, z_to_metre=1.0, xy_to_metre=f)
        except EmptySelection:                            # a file without any building return; a file
            continue                                      # that is damaged or incomplete stops the audit
        x, y = pc.x, pc.y
        if bounds is not None:
            if f != 1.0:
                bounds = [v * f for v in bounds]
            m_ = (x >= bounds[0]) & (x < bounds[2]) & (y >= bounds[1]) & (y < bounds[3])
            x, y = x[m_], y[m_]
        keys.append(_cell_keys(x, y))
        del pc
    k, c = np.unique(np.concatenate(keys) if keys else np.zeros(0, np.int64), return_counts=True)
    # coverage_gaps asks for 2 x min_pts returns per patch
    recs, st = coverage_gaps(k, c, roofs, rej, np.zeros(0, np.int64), name, min_pts=max(1, min_pts // 2), tol=1.5,
                             min_cells=min_cells)
    return dict(n_roofs=len(roofs), n_rejected=len(rej), **st,
                largest_cells=max((r["area"] for r in recs), default=0)), recs


def patches_frame(name, recs, crs):
    return gpd.GeoDataFrame(
        dict(aoi=name, n_pts=[q["n_pts"] for q in recs], cells=[q["area"] for q in recs]),
        geometry=[shapely.from_wkt(q["wkt"]) if q.get("wkt") else box(*q["bounds"]) for q in recs], crs=crs)


AUDIT_REASON = "audit_unexplained"
AUDIT_HINT = ("building-class returns without output, found by the audit of the delivery: check for a missed roof "
              "or a low structure")


def write_audited(bundle: Path, out: Path, recs: list, crs) -> int:
    """A copy of `bundle` whose `rejected_groups` layer also holds the audit patches."""
    from _bundle import safe_bundle, copy_other_layers, verify_bundle, layer_names
    new = gpd.GeoDataFrame(
        dict(id=[q["id"].replace("_gap", "_audit") for q in recs], reason=AUDIT_REASON, hint=AUDIT_HINT,
             n_pts=[int(q["n_pts"]) for q in recs], area=[float(q["area"]) for q in recs], area_out=np.nan),
        geometry=[shapely.from_wkt(q["wkt"]) if q.get("wkt") else box(*q["bounds"]) for q in recs], crs=crs)
    with safe_bundle(out, [bundle]) as tmp:
        had = "rejected_groups" in layer_names(bundle)
        if had:
            old = gpd.read_file(bundle, layer="rejected_groups")
            if "reason" in old:
                old = old[old["reason"] != AUDIT_REASON]              # an earlier audit is replaced
            rej = gpd.GeoDataFrame(pd.concat([old, new], ignore_index=True), geometry="geometry", crs=old.crs)                 if len(new) else old
        else:
            rej = new
        copied = copy_other_layers(bundle, tmp, ("rejected_groups",))
        sizes = dict(copied)
        if had or len(rej):
            rej.to_file(tmp, layer="rejected_groups", driver="GPKG")
            sizes["rejected_groups"] = len(rej)
        verify_bundle(bundle, tmp, sizes, copied=copied)
    return len(rej)


def main_bundle(a):
    from _bundle import check_bundle_crs, metre_factor, scaled, _same
    # clouds: (path, core or None); with a core only the points inside it count (a tile set)
    clouds = getattr(a, "clouds", None) or [(p, None) for p in a.points]
    out = Path(a.out) if a.out else Path(a.bundle).with_name(Path(a.bundle).stem + "_coverage_patches.gpkg")
    outputs = [out] + ([Path(a.out_bundle)] if a.out_bundle else [])
    inputs = [Path(a.bundle)] + [Path(path) for path, _bounds in clouds]
    for destination in outputs:
        for source in inputs:
            if _same(destination, source):
                raise SystemExit(f"REFUSED: an audit output is an input file ({source})")
    if len(outputs) == 2 and _same(*outputs):
        raise SystemExit("REFUSED: --out and --out-bundle must be different files")
    crs = check_bundle_crs(a.bundle)
    unit = metre_factor(crs)
    st, recs = audit_delivery(Path(a.bundle).stem, [Path(a.bundle)], clouds, a.scheme,
                              a.min_cells or 10, a.min_pts or 30, xy_to_metre=unit)
    if unit != 1.0:
        # the patches go into the delivery: their outlines in the unit of its CRS (their
        # area stays the number of 1 m cells)
        for q in recs:
            q["bounds"] = [float(v) / unit for v in q["bounds"]]
            if q.get("wkt"):
                q["wkt"] = shapely.to_wkt(scaled(shapely.from_wkt(q["wkt"]), 1.0 / unit), rounding_precision=-1)
    print(json.dumps(st, indent=1))
    out.unlink(missing_ok=True)
    if a.out_bundle:
        n = write_audited(Path(a.bundle), Path(a.out_bundle), recs, crs)
        print(f"written {a.out_bundle}: rejected_groups now holds {n} records, {len(recs)} of them from this audit")
    if recs:
        patches_frame(Path(a.bundle).stem, recs, crs).to_file(out, layer="coverage_patches", driver="GPKG")
        print(f"{len(recs)} patches of building-class returns without output: {out}")
        raise SystemExit(1)
    print("no patch of building-class returns without output")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="a delivered GeoPackage")
    ap.add_argument("--points", nargs="+", required=True,
                    help="the LAS/LAZ files the delivery was made from")
    ap.add_argument("--scheme", default="asprs")
    ap.add_argument("--out")
    ap.add_argument("--out-bundle", help="copy of the delivery with the patches added to rejected_groups")
    ap.add_argument("--min-cells", type=int)
    ap.add_argument("--min-pts", type=int)
    return main_bundle(ap.parse_args())


if __name__ == "__main__":
    main()
