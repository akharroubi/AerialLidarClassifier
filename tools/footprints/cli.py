"""Command line interface.

python -m footprints.cli extract  INPUT.laz [INPUT2.laz ...] -o OUTDIR [--scheme asprs]
python -m footprints.cli validate PRED.gpkg REF.gpkg [--pred-layer wall_footprint] [--ref-layer ...]
python -m footprints.cli synth    OUTDIR [--rho 15]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


class InputError(SystemExit):
    """An input the tool refuses, with a message for the user (exit code 2)."""

    def __init__(self, msg: str):
        super().__init__(2)
        self.msg = msg

    def __str__(self):
        return self.msg


def _horizontal(crs):
    """Horizontal part of a pyproj CRS (a LAS header often holds a compound CRS with heights)."""
    if crs.is_compound:
        for c in crs.sub_crs_list:
            if c.is_projected or c.is_geographic:
                return c
    return crs


def _vertical_name(crs) -> str | None:
    if crs is not None and crs.is_compound:
        for c in crs.sub_crs_list:
            if c.is_vertical:
                return c.name
    return None


def _same_crs(a, b) -> bool:
    if a.equals(b, ignore_axis_order=True):
        return True
    ea, eb = a.to_epsg(), b.to_epsg()
    return ea is not None and ea == eb


def resolve_crs(inputs, epsg: int | None, bounds, override: bool = False) -> tuple[str, dict]:
    """The CRS the output is labelled with, checked against the input (review R4-03).

    The engine never transforms coordinates: the output is in the coordinates of the input, so
    the label must be the CRS those coordinates are in. Refused, with a message:
      * no CRS in the file headers and no --epsg;
      * input files in different CRSs;
      * --epsg different from the CRS in the headers (unless --crs-override: the headers are
        declared wrong);
      * a CRS that is not projected in metres (every distance parameter is in metres);
      * coordinates outside the area the CRS is defined for (unless --crs-override).
    Returns (WKT of the horizontal CRS, a record for the run JSON)."""
    from pyproj import CRS, Transformer
    from .io_las import las_crs
    heads = []
    for f in inputs:
        w = las_crs(f)
        heads.append(None if w is None else CRS.from_wkt(w))
    present = [(f, _horizontal(c)) for f, c in zip(inputs, heads) if c is not None]
    for f, c in present[1:]:
        if not _same_crs(present[0][1], c):
            raise InputError(f"input files are in different CRSs: {present[0][0]} is {present[0][1].name}, "
                             f"{f} is {c.name}. Reproject them to one CRS first.")
    rec = {"header": present[0][1].name if present else None,
           "header_vertical": next((v for v in (_vertical_name(c) for c in heads) if v), None),
           "files_without_crs": [str(f) for f, c in zip(inputs, heads) if c is None]}
    if epsg:
        target = _horizontal(CRS.from_epsg(epsg))
        rec["source"] = "--epsg"
        if present and not _same_crs(present[0][1], target):
            if not override:
                raise InputError(f"--epsg {epsg} ({target.name}) is not the CRS of the input ({present[0][1].name}). "
                                 "The tool does not reproject: the output would be mislabelled. Reproject the "
                                 "point cloud, or pass --crs-override if the file header is wrong.")
            rec["source"] = "--epsg, overriding the file header"
    elif present:
        if rec["files_without_crs"]:
            raise InputError("some input files have no CRS in their header: " + ", ".join(rec["files_without_crs"])
                             + ". Give --epsg.")
        target = present[0][1]
        rec["source"] = "file header"
    else:
        raise InputError("the input has no CRS in its header: give --epsg (the CRS the coordinates are in).")
    unit = target.axis_info[0].unit_name.lower() if target.axis_info else ""
    if not target.is_projected or unit not in ("metre", "meter"):
        raise InputError(f"{target.name} is not a projected CRS in metres (unit: {unit or 'unknown'}). The tool "
                         "works in metres: reproject the point cloud to a projected metric CRS.")
    aou = target.area_of_use
    if aou is not None and bounds is not None and not override:
        cx, cy = 0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3])
        try:
            lon, lat = Transformer.from_crs(target, CRS.from_epsg(4326), always_xy=True).transform(cx, cy)
        except Exception:
            lon = lat = float("nan")
        m = 2.0
        if not (aou.west - m <= lon <= aou.east + m and aou.south - m <= lat <= aou.north + m):
            raise InputError(f"the coordinates of the input (centre {cx:.0f}, {cy:.0f}) lie outside the area "
                             f"{target.name} is defined for. The CRS is probably wrong. Pass --crs-override "
                             "only if you are sure.")
    rec["output"] = target.to_string()
    rec["z_note"] = "heights are in the vertical datum of the input; it is not transformed or verified"
    return target.to_wkt(), rec


def cmd_extract(a):
    import traceback
    from .config import Params
    from .io_las import read_las, PointCloud, EmptySelection, las_bounds, las_count
    from .pipeline import extract, extract_tile, coverage_from_boxes, TileResult
    from .io_out import to_frames, write_outputs
    from .provenance import file_hash, provenance
    from dataclasses import asdict
    P = Params.from_json(Path(a.params).read_text()) if a.params else Params()
    if a.workers is not None:
        P.workers = a.workers
    if a.z_datum:
        P.z_datum = a.z_datum
    bbox = tuple(a.bbox) if a.bbox else None
    core = tuple(a.core) if a.core else None
    name = a.name or Path(a.inputs[0]).stem
    out = Path(a.out)
    failed = out / f"{name}_run_failed.json"

    def read(bb):
        # an input that has no points in the box (a neighbour that does not reach it, an empty
        # tile) is skipped; only when no input has any is the selection empty (review R4-06)
        pcs = []
        for f in a.inputs:
            try:
                pcs.append(read_las(f, bbox=bb))
            except EmptySelection:
                continue
        if not pcs:
            raise EmptySelection("no points in the selection in any input file")
        return PointCloud.concat(pcs) if len(pcs) > 1 else pcs[0]

    try:
        filled = [f for f in a.inputs if las_count(f) > 0]
        boxes = [las_bounds(f) for f in filled]
        allb = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None
        crs, crs_rec = resolve_crs(a.inputs, a.epsg, core or bbox or allb, a.crs_override)
        try:
            if not boxes:
                raise EmptySelection("the input files hold no points")
            if core is not None:
                # mosaic mode: the inputs are the tile and its neighbours; roofs crossing the halo are
                # completed from them so that every roof is exported once, by one tile. The union of
                # the input tiles is where data exist: a roof at its boundary is flagged TILE_EDGE
                # (it may be cut by the end of the data) and sent to review
                res = extract_tile(read, core, a.scheme, P, halo=a.halo, tile_id=name,
                                   coverage=coverage_from_boxes(boxes))
            else:
                res = extract(read(bbox), a.scheme, P, tile_id=name)
        except EmptySelection as ex:
            # no points: an empty, valid delivery with a run record that says why, so that a batch
            # over many tiles (water, tiles outside the survey) does not stop
            res = TileResult([], dict(tile_id=name, n_points=0, n_buildings=0, errors=0, scheme=a.scheme,
                                      core=core, rejected_groups=[], params=asdict(P), provenance=provenance(P),
                                      note=f"no points: {ex}"), [], {})
        roof, wall = to_frames(res.buildings, crs)
        meta = dict(res.meta, crs=crs_rec, inputs=[{"path": str(f), "sha256": file_hash(f)} for f in a.inputs],
                    errors_detail=res.errors)
        w = write_outputs(roof, wall, out, name, tuple(a.formats.split(",")), meta)
    except InputError as ex:
        print(f"footprints: {ex}", file=sys.stderr)
        raise
    except BaseException as ex:
        # a failed run leaves a record that says so, next to whatever an earlier run delivered
        # (which is untouched: see io_out.write_outputs)
        if not isinstance(ex, KeyboardInterrupt):
            try:
                out.mkdir(parents=True, exist_ok=True)
                failed.write_text(json.dumps(dict(ok=False, tile_id=name, error=f"{type(ex).__name__}: {ex}"[:2000],
                                                  traceback=traceback.format_exc()[-6000:],
                                                  inputs=[str(f) for f in a.inputs]), indent=2), encoding="utf-8")
            except OSError:
                pass
        raise
    if failed.exists():
        failed.unlink()
    print(json.dumps({k: v for k, v in w.items() if k != "verification"}, indent=2))
    print("export verification ok:", w["verification"]["ok"])
    if res.errors:
        print(f"{len(res.errors)} building groups failed; see {name}_run.json", file=sys.stderr)


def cmd_validate(a):
    import geopandas as gpd
    from shapely.geometry import box
    from .validate import validate, to_markdown, dump_json
    pred = gpd.read_file(a.pred, layer=a.pred_layer) if a.pred_layer else gpd.read_file(a.pred)
    ref = gpd.read_file(a.ref, layer=a.ref_layer) if a.ref_layer else gpd.read_file(a.ref)
    if ref.crs is not None and pred.crs is not None and ref.crs != pred.crs:
        ref = ref.to_crs(pred.crs)
    area = box(*a.core) if a.core else None
    r = validate(pred, ref, label=a.label or Path(a.pred).stem, eval_area=area, min_area=a.min_area)
    print(to_markdown([r]))
    if a.json:
        dump_json([r], a.json)


def cmd_synth(a):
    from .synth import make_scene
    from .io_las import write_las
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc, truth = make_scene(rho=a.rho, scheme=a.scheme, seed=a.seed)
    write_las(pc, out / f"synthetic_{a.scheme}.laz", epsg=32631)
    t = truth.copy()
    t.drop(columns=["roof"]).to_file(out / "truth.gpkg", layer="wall_footprint", driver="GPKG")
    t.set_geometry(t["roof"]).drop(columns=["geometry"]).rename_geometry("geometry").to_file(
        out / "truth.gpkg", layer="roof_outline", driver="GPKG")
    print(f"wrote {len(pc):,} points and {len(truth)} truth buildings to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="footprints", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="extract footprints from classified LAS/LAZ")
    e.add_argument("inputs", nargs="+")
    e.add_argument("-o", "--out", required=True)
    e.add_argument("--scheme", default="asprs", choices=["asprs"])
    e.add_argument("--formats", default="gpkg,shp")
    e.add_argument("--name")
    e.add_argument("--epsg", type=int,
                   help="EPSG code of the CRS the input coordinates are in. Needed when the file header has "
                        "no CRS. The tool does not reproject; a code that contradicts the header is refused")
    e.add_argument("--crs-override", action="store_true",
                   help="trust --epsg over the CRS in the file header and skip the plausibility check")
    e.add_argument("--z-datum", help="label of the vertical datum of the input heights (default: unknown; "
                                     "the file is not checked)")
    e.add_argument("--bbox", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    e.add_argument("--core", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="mosaic mode: keep only buildings owned by this core box (tile without buffer); "
                        "give the neighbouring tiles as inputs too, roofs crossing the halo are completed")
    e.add_argument("--halo", type=float, default=30.0, help="buffer read around --core [m]")
    e.add_argument("--params", help="JSON file overriding Params")
    e.add_argument("--workers", type=int)
    e.set_defaults(func=cmd_extract)
    v = sub.add_parser("validate", help="compare with reference footprints")
    v.add_argument("pred")
    v.add_argument("ref")
    v.add_argument("--pred-layer", default="wall_footprint")
    v.add_argument("--ref-layer")
    v.add_argument("--core", nargs=4, type=float)
    v.add_argument("--min-area", type=float, default=2.5)
    v.add_argument("--label")
    v.add_argument("--json")
    v.set_defaults(func=cmd_validate)
    s = sub.add_parser("synth", help="write a synthetic test scene with truth")
    s.add_argument("out")
    s.add_argument("--scheme", default="asprs")
    s.add_argument("--rho", type=float, default=15.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synth)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
