"""Command line interface.

python -m footprints.cli extract  INPUT.laz [INPUT2.laz ...] -o OUTDIR [--scheme asprs]
python -m footprints.cli extract  TILE.laz --core XMIN YMIN XMAX YMAX --tile-set INDEX.json -o OUTDIR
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


def _same_file(a, b) -> bool:
    import os
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class SetReader:
    """Points of a set of tiles inside a box: the reader of mosaic mode over a tile set.

    The index (written by footprint_tools/tile_set.py) lists every tile of the set with the
    bounds of its header, its core (what it owns) and its claim (where its points are read; the
    claims of overlapping tiles meet in the middle of their overlap). A tile is opened only when
    its bounds meet the box asked for, and only its points inside its claim (half-open) are
    taken, so tiles that overlap give every point once and every tile that asks for the same box
    gets the same points in the same order. The
    completion of a roof can ask for windows far beyond the tile, so no list of neighbours fixed
    in advance would do.

    The points of each tile inside `keep` (the window this run is expected to read) are kept
    after the first read, so the tile and its neighbours are decompressed once and not for every
    window; a box that leaves `keep` is read from the file. Both give the same points."""

    def __init__(self, index: dict, keep, crs_wkt):
        self.tiles = index["tiles"]
        self.keep = tuple(float(v) for v in keep)
        self.crs_wkt = crs_wkt
        self.cache: dict[str, object] = {}
        self.read_paths: list[str] = []
        self.checked: set[str] = set()

    @staticmethod
    def _meets(b, bb) -> bool:
        return not (b[0] > bb[2] or b[2] < bb[0] or b[1] > bb[3] or b[3] < bb[1])

    @staticmethod
    def _inside(bb, k) -> bool:
        return bb[0] >= k[0] and bb[1] >= k[1] and bb[2] <= k[2] and bb[3] <= k[3]

    @staticmethod
    def _crop(pc, bb, claim=None):
        """The points of `pc` inside `bb` (closed, as read_las selects) and inside `claim`
        (half-open), always as a copy: the kept points are never handed out themselves."""
        m = (pc.x >= bb[0]) & (pc.y >= bb[1]) & (pc.x <= bb[2]) & (pc.y <= bb[3])
        if claim is not None:
            m &= (pc.x >= claim[0]) & (pc.x < claim[2]) & (pc.y >= claim[1]) & (pc.y < claim[3])
        return pc.subset(m)

    def _check_crs(self, path, pc):
        if path in self.checked:
            return
        self.checked.add(path)
        if pc.crs_wkt and self.crs_wkt and pc.crs_wkt != self.crs_wkt:
            from pyproj import CRS
            a, b = _horizontal(CRS.from_wkt(pc.crs_wkt)), _horizontal(CRS.from_wkt(self.crs_wkt))
            if not _same_crs(a, b):
                raise InputError(f"the tiles of the set are in different CRSs: {path} is {a.name}, "
                                 f"the tile extracted is {b.name}")

    def _points(self, t, bb):
        from .io_las import read_las, EmptySelection
        path, claim = t["path"], tuple(t["claim"])
        if self._inside(bb, self.keep):
            if path not in self.cache:
                try:
                    pc = read_las(path, bbox=self.keep)
                    self._check_crs(path, pc)
                    self.cache[path] = self._crop(pc, self.keep, claim)
                except EmptySelection:
                    self.cache[path] = None
                if not any(_same_file(path, p) for p in self.read_paths):
                    self.read_paths.append(path)
            pc = self.cache[path]
            return None if pc is None else self._crop(pc, bb)
        try:
            pc = read_las(path, bbox=bb)
        except EmptySelection:
            return None
        self._check_crs(path, pc)
        if not any(_same_file(path, p) for p in self.read_paths):
            self.read_paths.append(path)
        return self._crop(pc, bb, claim)

    def __call__(self, bb):
        from .io_las import PointCloud, EmptySelection
        bb = tuple(float(v) for v in bb)
        pcs = []
        for t in self.tiles:
            if not self._meets(t["bounds"], bb):
                continue
            pc = self._points(t, bb)
            if pc is not None and len(pc):
                pcs.append(pc)
        if not pcs:
            raise EmptySelection("no points in the selection in any tile of the set")
        return PointCloud.concat(pcs) if len(pcs) > 1 else pcs[0]


def read_set_index(path, tile) -> dict:
    """The index of a tile set, checked: every entry has a path, bounds, a core and a claim, and
    the tile extracted is one of them."""
    try:
        index = json.loads(Path(path).read_text(encoding="utf-8"))
        tiles = index["tiles"]
        for t in tiles:
            for key in ("bounds", "core", "claim"):
                t[key] = [float(v) for v in t[key]]
                if len(t[key]) != 4:
                    raise ValueError(f"an entry has no valid {key}")
            if not t["path"]:
                raise ValueError("an entry has no path")
    except (OSError, ValueError, KeyError, TypeError) as ex:
        raise InputError(f"the tile set index {path} cannot be read: {ex}") from None
    if not any(_same_file(t["path"], tile) for t in tiles):
        raise InputError(f"{tile} is not a tile of the set index {path}")
    return index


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
    index = None
    if a.tile_set:
        if core is None or len(a.inputs) != 1:
            raise InputError("--tile-set needs --core and exactly one input, the tile to extract")
        index = read_set_index(a.tile_set, a.inputs[0])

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

    set_reader = None
    try:
        if index is not None:
            # the coverage (where data exist, for TILE_EDGE) is the union of every tile of the set
            boxes = [tuple(t["bounds"]) for t in index["tiles"]]
            allb = core
        else:
            filled = [f for f in a.inputs if las_count(f) > 0]
            boxes = [las_bounds(f) for f in filled]
            allb = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None
        crs, crs_rec = resolve_crs(a.inputs, a.epsg, core or bbox or allb, a.crs_override)
        reader = read
        if index is not None:
            from .io_las import las_crs
            reach = a.halo + float(index.get("keep_margin", 130.0))
            set_reader = SetReader(index, (core[0] - reach, core[1] - reach, core[2] + reach, core[3] + reach),
                                   las_crs(a.inputs[0]))
            reader = set_reader
        try:
            if not boxes:
                raise EmptySelection("the input files hold no points")
            if core is not None:
                # mosaic mode: the inputs are the tile and its neighbours (or, with --tile-set, the
                # tiles of the set); roofs crossing the halo are completed from them so that every
                # roof is exported once, by one tile. The union of the tiles is where data exist: a
                # roof at its boundary is flagged TILE_EDGE (it may be cut by the end of the data)
                # and sent to review
                res = extract_tile(reader, core, a.scheme, P, halo=a.halo, tile_id=name,
                                   coverage=coverage_from_boxes(boxes))
            else:
                res = extract(reader(bbox), a.scheme, P, tile_id=name)
        except EmptySelection as ex:
            # no points: an empty, valid delivery with a run record that says why, so that a batch
            # over many tiles (water, tiles outside the survey) does not stop
            res = TileResult([], dict(tile_id=name, n_points=0, n_buildings=0, errors=0, scheme=a.scheme,
                                      core=core, rejected_groups=[], params=asdict(P), provenance=provenance(P),
                                      note=f"no points: {ex}"), [], {})
        roof, wall = to_frames(res.buildings, crs)
        meta = dict(res.meta, crs=crs_rec, inputs=[{"path": str(f), "sha256": file_hash(f)} for f in a.inputs],
                    errors_detail=res.errors)
        if set_reader is not None:
            # which tiles of the set this run read points from (their own records hold their hashes)
            meta["tile_set"] = dict(index=str(a.tile_set), tiles=len(index["tiles"]),
                                    read=[str(p) for p in set_reader.read_paths])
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
    e.add_argument("--tile-set", help="mosaic mode over a set of tiles: JSON index of every tile of the set "
                                      "(path, header bounds, core; footprint_tools/tile_set.py writes it). "
                                      "Give the tile to extract as the only input and its core as --core; "
                                      "points are read from the tiles whose bounds meet the window asked for, "
                                      "each tile only inside its own core")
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
