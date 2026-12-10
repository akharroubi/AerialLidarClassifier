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
      * a CRS that is not projected, or whose unit is not a known length (the engine works in
        metres: coordinates in feet are converted when they are read, and the output goes back
        to the unit of the CRS; degrees cannot be converted);
      * coordinates outside the area the CRS is defined for (unless --crs-override).
    Returns (WKT of the horizontal CRS, a record for the run JSON); the record holds the unit
    of X and Y and its length in metres (xy_unit, xy_to_metre)."""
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
    from .io_las import horizontal_unit
    unit, factor = horizontal_unit(target)
    if factor is None:
        raise InputError(f"{target.name} is not a projected CRS in metres or in feet (unit: {unit or 'unknown'}). "
                         "The tool measures in metres and converts lengths only: reproject the point cloud to "
                         "a projected CRS.")
    rec["xy_unit"], rec["xy_to_metre"] = unit, factor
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


Z_DATUM_NOTE = "in the vertical datum of the input, which is not transformed or verified"


def given_vertical(epsg: int | None):
    """The vertical CRS of --epsg when it is a compound CRS; no declaration otherwise."""
    from .io_las import Vertical, crs_vertical, LasFileError
    if not epsg:
        return Vertical()
    from pyproj import CRS
    try:
        return crs_vertical(CRS.from_epsg(epsg), f"--epsg {epsg}", "CRS given (--epsg)")
    except LasFileError as ex:
        raise InputError(str(ex)) from None


def file_vertical(path, given, override: bool = False):
    """The unit of Z one file is read with (io_las.Vertical).

    The header of the file decides: its vertical CRS, the third axis of its CRS, or its GeoTIFF
    vertical keys. A header that declares none leaves it to --epsg (a compound CRS), else Z is
    in the unit of X and Y (resolve_vertical). With --crs-override the header is declared wrong
    and not used.
    Refused (InputError): a unit that is declared but cannot be determined, and a header that
    contradicts --epsg."""
    from .io_las import las_vertical, LasFileError
    if override:
        return given
    try:
        head = las_vertical(path)
    except LasFileError as ex:
        raise InputError(str(ex)) from None
    if not head.declared:
        return given
    if given.declared and not head.same(given):
        raise InputError(f"--epsg gives the heights as {given.label()}, but the header of {Path(path).name} "
                         f"says {head.label()}. Pass --crs-override if the file header is wrong.")
    return head


class Heights:
    """The unit of Z of every input file, as resolve_vertical found it. `first`: the
    io_las.Vertical of the first file (the only one, for one file); `of`: the Vertical of every
    file by its path. A file that declares no unit for Z carries the unit of X and Y."""

    def __init__(self, found: list):
        self.found = list(found)
        self.first = self.found[0][1]
        self.of = {_file_key(f): v for f, v in self.found}

    def factor(self, path) -> float:
        """The factor that turns the Z of this file into a height in metres pointing up: the
        length in metres of its unit of Z, negative when its vertical axis points down."""
        return self.of[_file_key(path)].factor


def _file_key(path) -> str:
    import os
    return os.path.normcase(os.path.abspath(str(path)))


DATUM_ADVICE = ("Heights cannot be brought from one vertical datum to another here: give files with one vertical "
                "datum (convert the others first). When the vertical CRS written in a file is wrong, declare the "
                "CRS of the files wrong and give the right one (--crs-override with --epsg; in QGIS: 'The CRS in "
                "the file is wrong' with the CRS).")


def resolve_vertical(inputs, epsg: int | None, override: bool = False, what: str = "the input files",
                     xy: tuple[str, float] = ("metre", 1.0)):
    """The unit of Z of the input files, checked: (Heights, a record for the run JSON).

    Every height the tool computes and writes is in metres (heights above ground, the minimum
    height of a building, the Z_* elevations), so the Z of each file is converted to metres
    when it is read, with the unit that file declares. Files of one survey may differ in that
    unit (heights in metres in one file, in feet in another): each is read with its own.

      * Files whose vertical CRSs name different vertical datums are refused with their names:
        nothing here brings heights from one datum to another. The datums are compared, not the
        CRSs: two vertical CRSs on one datum that differ in their unit go together.
      * A file that declares no unit for Z has Z in the unit of its X and Y (`xy`: that unit and
        its length in metres, from resolve_crs). When other files do name a vertical CRS, the
        files without one are taken to be on the same datum, and the record carries a warning
        that names them (`without_vertical_crs`, `warning`).
      * A unit that is declared but cannot be determined is refused (file_vertical)."""
    from .io_las import las_vertical, LasFileError, Vertical
    noun = "tiles" if "tile" in what.lower() else "files"
    given = given_vertical(epsg)
    found = []
    for f in inputs:
        v = file_vertical(f, given, override)
        if not v.declared:
            v = Vertical(False, xy[0], float(xy[1]), None, None,
                         "no unit for Z in the header: the unit of X and Y is used")
        found.append((f, v))
    # one vertical datum for the files that name one
    groups: list[tuple[object, list[str]]] = []
    for f, v in found:
        if v.datum is None:
            continue
        for v0, names in groups:
            if v0.same_datum(v):
                names.append(Path(f).name)
                break
        else:
            groups.append((v, [Path(f).name]))
    if len(groups) > 1:
        raise InputError(f"{what} do not have the same vertical datum: "
                         + "; ".join(f"{v.datum_label()}: {', '.join(names)}" for v, names in groups)
                         + f". {DATUM_ADVICE}")
    heights = Heights(found)
    used = heights.first
    # the files by unit of Z and direction of the vertical axis, in the order given
    units: list[tuple[object, list[str]]] = []
    for f, v in found:
        for v0, names in units:
            if abs(v0.to_metre - v.to_metre) <= 1e-12 * max(v0.to_metre, v.to_metre) and v0.down == v.down:
                names.append(Path(f).name)
                break
        else:
            units.append((v, [Path(f).name]))
    mixed = len(units) > 1
    down = [Path(f).name for f, v in found if v.down]
    rec = dict(used.record(), converted=any(not v.metric or v.down for _f, v in found), mixed_units=mixed)
    rec["files"] = [dict(file=Path(f).name, **v.record()) for f, v in found]
    rec["down"] = bool(down)
    if down:
        rec["files_pointing_down"] = down
    if groups:
        rec["vertical_datum"], rec["vertical_datum_epsg"] = groups[0][0].datum, groups[0][0].datum_code
    ignored = None
    if override:
        rec["source"] = (f"{used.source}; the file header is overridden" if used.declared
                         else "the file header is overridden (--crs-override) and --epsg has no vertical CRS: "
                              "the unit of X and Y is used")
        for f in inputs:
            try:
                head = las_vertical(f)
            except LasFileError:
                ignored = f"{Path(f).name}: a vertical CRS whose unit cannot be determined"
                break
            if head.declared and not head.same(used):
                ignored = f"{Path(f).name}: {head.label()}"
                break

    def said(v) -> str:
        return (f"{v.unit}, 1 {v.unit} = {v.to_metre!r} m" if not v.metric else "metre") + (
            f", {v.name}" if v.name else "") + (
            ", vertical axis pointing down (depth): heights are -Z" if v.down else "")

    if mixed:
        rec["unit"], rec["to_metre"] = None, None
        first = units[0][0]
        one_unit = all(abs(v.to_metre - first.to_metre) <= 1e-12 * max(v.to_metre, first.to_metre)
                       for v, _names in units)
        one_axis = all(v.down == first.down for v, _names in units)
        rec["axis"] = first.axis if one_axis else None
        if one_unit:
            rec["unit"], rec["to_metre"] = first.unit, first.to_metre
        what = ("in one unit" if one_axis else "on one vertical axis direction" if one_unit
                else "in one unit and on one vertical axis direction")
        how = ("its own unit" if one_axis else "its own direction of the vertical axis (a depth is "
               "read as -Z)" if one_unit else "its own unit and direction of the vertical axis (a depth is read "
               "as -Z)")
        note = (f"the {noun} do not have their heights {what}: "
                + "; ".join(f"{', '.join(names)}: {said(v)}" for v, names in units)
                + f". The Z of each of the {noun} was converted to metres with {how}. Every height and Z "
                  "value of the output is in metres" + (", pointing up" if down else "") + ", "
                + Z_DATUM_NOTE)
    elif not used.declared and used.metric:
        note = "the input declares no unit for Z: Z is taken to be in metres. Heights are " + Z_DATUM_NOTE
    elif not used.declared:
        note = (f"the input declares no unit for Z: Z is taken to be in the unit of X and Y, {used.unit}, and "
                f"was converted to metres (1 {used.unit} = {used.to_metre!r} m). Every height and Z value of "
                "the output is in metres, " + Z_DATUM_NOTE)
    elif used.down:
        conversion = ("" if used.metric else f", converted from {used.unit} to metres (1 {used.unit} = "
                                             f"{used.to_metre!r} m)")
        note = (f"the vertical axis of the input points down ({used.label()}; {used.source}): Z is a depth, "
                f"so the heights were read as -Z{conversion}. Every height and Z value of the output is in "
                "metres, pointing up, " + Z_DATUM_NOTE)
    elif used.metric:
        note = f"Z of the input is in metres ({used.label()}; {used.source}). Heights are " + Z_DATUM_NOTE
    else:
        note = (f"Z of the input is in {used.unit} ({used.label()}; {used.source}): it was converted to metres "
                f"(1 {used.unit} = {used.to_metre!r} m). Every height and Z value of the output is in metres, "
                + Z_DATUM_NOTE)
    rec["summary"] = "; ".join(f"{', '.join(names)}: {said(v)}" for v, names in units)
    without = [Path(f).name for f, v in found if v.datum is None]
    if groups and without:
        # a vertical CRS in some files only
        plain = [Path(f).name for f, v in found if v.datum is None and not v.declared]
        unit_only = [f"{Path(f).name} ({v.unit})" for f, v in found if v.datum is None and v.declared]
        how = []
        if plain:
            how.append(f"The Z of {', '.join(plain)} is read in the unit of X and Y, {xy[0]}.")
        if unit_only:
            how.append(f"The Z of {', '.join(unit_only)} is read in the unit its header gives.")
        rec["without_vertical_crs"] = without
        rec["warning"] = (
            f"These {noun} name no vertical CRS: {', '.join(without)}. {' '.join(how)} Their heights are "
            f"taken to be on the vertical datum of the other {noun}, {groups[0][0].datum_label()}. Check "
            "that this is so: heights are not brought from one vertical datum to another.")
        note += ". " + rec["warning"]
    if ignored:
        rec["header_not_used"] = ignored
        note += (f". The CRS in the file header is declared wrong (--crs-override), so its vertical CRS is "
                 f"not used ({ignored})")
    rec["note"] = note
    return heights, rec


def units_record(xy_unit: str, xy: float, z_rec: dict) -> dict:
    """What the run record says about units: those of the input, the factors, those of the output."""
    metric = xy == 1.0
    note = ("X and Y of the input are in metres." if metric else
            f"X and Y of the input are in {xy_unit} (1 {xy_unit} = {xy!r} m): they were converted to metres for "
            f"the extraction, and the geometry of every layer written is in {xy_unit}, the unit of its CRS.")
    return dict(
        xy_unit=xy_unit, xy_to_metre=xy,
        z_unit=z_rec.get("unit") or ("one per file: see z_unit.files" if z_rec.get("mixed_units") else xy_unit),
        z_to_metre=z_rec.get("to_metre"),
        z_axis=z_rec.get("axis") or ("one per file: see z_unit.files" if z_rec.get("mixed_units") else "up"),
        heights=("Z of a file whose vertical axis points down (a depth) is read as -Z: every height and "
                 "Z_* elevation of the output points up" if z_rec.get("down") else
                 "Z of the input points up, as the heights of the output"),
        geometry_of_the_layers=f"in the CRS of the input ({xy_unit})",
        attributes=("areas in square metres, lengths and heights in metres, Z_* elevations in metres above "
                    "the vertical datum of the input, whatever the unit of the input"),
        coordinates_in_this_record=("in the CRS of the input" if metric else
                                    f"core, window and seam coordinates in metres (input coordinates times "
                                    f"{xy!r}); rejected_groups in the CRS of the input ({xy_unit})"),
        note=note)


def to_file_units(res, xy: float) -> None:
    """Bring the geometry of a result from metres back to the unit of the CRS of the input
    (coordinates divided by `xy`, the length of that unit in metres): the roof and the wall of
    every building, and the outline and the box of every rejection record. The attributes are
    not touched: they are defined in metres and square metres."""
    import shapely
    k = 1.0 / xy

    def back(g):
        return None if g is None else shapely.transform(g, lambda c: c * k)

    for b in res.buildings:
        b["geom_roof"], b["geom_wall"] = back(b["geom_roof"]), back(b["geom_wall"])
    for r in res.meta.get("rejected_groups") or []:
        if r.get("bounds"):
            r["bounds"] = [float(v) * k for v in r["bounds"]]
        if r.get("wkt"):
            r["wkt"] = shapely.to_wkt(back(shapely.from_wkt(r["wkt"])), rounding_precision=-1)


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

    def __init__(self, index: dict, keep, crs_wkt, vertical=None, given=None, override: bool = False,
                 xy_to_metre: float = 1.0):
        """keep and every box asked for are in metres. xy_to_metre: the length of the unit of X
        and Y of the tiles (and of the rectangles of the index) in metres.
        vertical: the vertical declaration of the tile extracted (io_las.Vertical); every tile is
        read with its own unit of Z and must not be on another vertical datum. None: each tile is
        read with the unit its own header declares, unchecked. given, override: the vertical CRS
        of --epsg and --crs-override, as file_vertical takes them."""
        # the index is in the unit of the files; the reader works in metres, as the engine does
        self.xy = float(xy_to_metre)
        self.tiles = index["tiles"] if self.xy == 1.0 else [
            dict(t, bounds=[v * self.xy for v in t["bounds"]], claim=[v * self.xy for v in t["claim"]])
            for t in index["tiles"]]
        self.keep = tuple(float(v) for v in keep)
        self.crs_wkt = crs_wkt
        self.vertical, self.given, self.override = vertical, given, override
        self.cache: dict[str, object] = {}
        self.read_paths: list[str] = []
        self.checked: set[str] = set()
        self.factors: dict[str, float | None] = {}

    def _z(self, path):
        """The factor that brings the Z of a tile to heights in metres; None: from its header
        (read_las). Each tile is read with the unit and the axis direction its own header
        declares (the unit of X and Y, pointing up, when it declares none), so a tile whose
        vertical axis points down sits with tiles whose axis points up on the same datum; a
        tile on another vertical datum than the tile extracted is refused."""
        if self.vertical is None:
            return None
        if path not in self.factors:
            from .io_las import Vertical
            v = file_vertical(path, self.given or Vertical(), self.override)
            if not v.same_datum(self.vertical):
                raise InputError(f"the tiles of the set do not have the same vertical datum: {path} has "
                                 f"{v.datum_label()}, the tile extracted has {self.vertical.datum_label()}. "
                                 f"{DATUM_ADVICE}")
            self.factors[path] = v.factor if v.declared else self.xy
        return self.factors[path]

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
                    pc = read_las(path, bbox=self.keep, z_to_metre=self._z(path), xy_to_metre=self.xy)
                    self._check_crs(path, pc)
                    self.cache[path] = self._crop(pc, self.keep, claim)
                except EmptySelection:
                    self.cache[path] = None
                if not any(_same_file(path, p) for p in self.read_paths):
                    self.read_paths.append(path)
            pc = self.cache[path]
            return None if pc is None else self._crop(pc, bb)
        try:
            pc = read_las(path, bbox=bb, z_to_metre=self._z(path), xy_to_metre=self.xy)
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
    from .io_las import read_las, PointCloud, EmptySelection, LasFileError, las_bounds, las_check, las_count
    from .pipeline import extract, extract_tile, coverage_from_boxes, TileResult
    from .io_out import to_frames, write_outputs
    from .provenance import file_hash, provenance
    from dataclasses import asdict
    P = Params.from_json(Path(a.params).read_text()) if a.params else Params()
    if a.workers is not None:
        P.workers = a.workers
    if a.z_datum:
        P.z_datum = a.z_datum
    # --bbox and --core are given in the unit of the CRS of the input; the engine gets metres
    bbox_in = tuple(a.bbox) if a.bbox else None
    core_in = tuple(a.core) if a.core else None
    bbox = core = None
    xy = 1.0
    name = a.name or Path(a.inputs[0]).stem
    out = Path(a.out)
    failed = out / f"{name}_run_failed.json"
    index = None
    if a.tile_set:
        if core_in is None or len(a.inputs) != 1:
            raise InputError("--tile-set needs --core and exactly one input, the tile to extract")
        index = read_set_index(a.tile_set, a.inputs[0])

    def read(bb):
        # an input that has no points in the box (a neighbour that does not reach it, an empty
        # tile) is skipped; only when no input has any is the selection empty (review R4-06)
        pcs = []
        for f in a.inputs:
            try:
                pcs.append(read_las(f, bbox=bb, z_to_metre=heights.factor(f), xy_to_metre=xy))
            except EmptySelection:
                continue
        if not pcs:
            raise EmptySelection("no points in the selection in any input file")
        return PointCloud.concat(pcs) if len(pcs) > 1 else pcs[0]

    set_reader = None
    heights = None
    try:
        # a file that cannot hold the points its header declares is refused before anything runs
        for f in a.inputs:
            las_check(f)
        if index is not None:
            # the coverage (where data exist, for TILE_EDGE) is the union of every tile of the set
            boxes = [tuple(t["bounds"]) for t in index["tiles"]]
            allb = core_in
        else:
            filled = [f for f in a.inputs if las_count(f) > 0]
            boxes = [las_bounds(f) for f in filled]
            allb = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None
        crs, crs_rec = resolve_crs(a.inputs, a.epsg, core_in or bbox_in or allb, a.crs_override)
        # The engine works in metres. Coordinates in another unit of length (feet) are converted
        # when they are read, and the geometry of the output is brought back to the unit of the
        # CRS at the end; with metres nothing is converted.
        xy = float(crs_rec["xy_to_metre"])
        if xy != 1.0:
            boxes = [tuple(v * xy for v in b) for b in boxes]
        bbox = None if bbox_in is None else tuple(v * xy for v in bbox_in)
        core = None if core_in is None else tuple(v * xy for v in core_in)
        # the unit of Z: every height is computed and written in metres
        heights, z_rec = resolve_vertical(a.inputs, a.epsg, a.crs_override,
                                          xy=(crs_rec["xy_unit"], xy))
        crs_rec["z_unit"] = z_rec
        crs_rec["z_note"] = z_rec["note"]
        crs_rec["units"] = units_record(crs_rec["xy_unit"], xy, z_rec)
        if xy != 1.0:
            print(f"[{name}] {crs_rec['units']['note']}")
        if z_rec["converted"] or z_rec.get("header_not_used") or z_rec.get("warning"):
            print(f"[{name}] {z_rec['note']}")
        reader = read
        if index is not None:
            from .io_las import las_crs
            reach = a.halo + float(index.get("keep_margin", 130.0))
            set_reader = SetReader(index, (core[0] - reach, core[1] - reach, core[2] + reach, core[3] + reach),
                                   las_crs(a.inputs[0]), heights.first, given_vertical(a.epsg), a.crs_override,
                                   xy_to_metre=xy)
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
        if xy != 1.0:
            to_file_units(res, xy)
        roof, wall = to_frames(res.buildings, crs)
        meta = dict(res.meta, crs=crs_rec, inputs=[{"path": str(f), "sha256": file_hash(f)} for f in a.inputs],
                    errors_detail=res.errors)
        if set_reader is not None:
            # which tiles of the set this run read points from (their own records hold their hashes)
            meta["tile_set"] = dict(index=str(a.tile_set), tiles=len(index["tiles"]),
                                    read=[str(p) for p in set_reader.read_paths])
        w = write_outputs(roof, wall, out, name, tuple(a.formats.split(",")), meta)
    except LasFileError as ex:
        # a point cloud that is damaged or incomplete, or whose unit of Z cannot be known: refused
        print(f"footprints: {ex}", file=sys.stderr)
        raise InputError(str(ex)) from None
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
    try:
        r = validate(pred, ref, label=a.label or Path(a.pred).stem, eval_area=area,
                     min_area=a.min_area)
    except ValueError as exc:
        raise SystemExit(f"REFUSED: {exc}") from None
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
