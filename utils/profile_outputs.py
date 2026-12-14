"""Files of the "Profiles and cross-sections" tool: GeoPackage and DXF.

Written with GDAL/OGR, which every QGIS ships and uses itself, so the
tool needs no package of its own for them. Nothing of QGIS is imported
here: the functions take plain values (the results of the profile engine
as read from its sections.jsonl) and can be tested with the Python of
QGIS alone.

profiles.gpkg holds up to three layers:
    section_lines   one line per requested profile, with what became of it
    terrain_lines   the delivered terrain line of each supported part (3D)
    gaps            the stretches of a profile without ground (when any)
"""
import math
import re
from pathlib import Path

from . import profile_drawing

KIND_NAMES = {"cross": "cross-section", "long": "long profile", "line": "line"}
# $INSUNITS of a DXF header: what one drawing unit is.
INSUNITS_METRES, INSUNITS_FEET, INSUNITS_NONE = 6, 2, 0
_ANCHORS = {profile_drawing.LEFT: 1, profile_drawing.CENTRE: 5, profile_drawing.RIGHT: 6}
# Layers of the drawing in survey coordinates.
WORLD_TERRAIN, WORLD_SECTIONS, WORLD_NAMES = "TERRAIN_3D", "SECTION_LINES", "SECTION_NAMES"


class OutputError(Exception):
    """A file could not be written or does not read back as written."""


def _ogr():
    from osgeo import gdal, ogr, osr
    gdal.UseExceptions()
    return gdal, ogr, osr


def sub_path(path, start, end):
    """The vertices of ``path`` ([[x, y], ...]) between the distances
    ``start`` and ``end`` along it, both ends included."""
    points = []
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length <= 0:
            continue
        low, high = travelled, travelled + length
        if high >= start and low <= end:
            a = max(start, low)
            b = min(end, high)
            for place in (a, b):
                t = (place - low) / length
                point = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                if not points or math.hypot(point[0] - points[-1][0],
                                            point[1] - points[-1][1]) > 1e-12:
                    points.append(point)
        travelled = high
    return points


def abscissa(result, distance):
    """A distance along a profile as its tables show it: the offset from
    the axis for a cross-section, the station along a long profile, the
    distance from the start otherwise."""
    if result["kind"] == "cross":
        return distance - float(result.get("origin") or 0.0)
    if result["kind"] == "long" and result.get("base") is not None:
        return distance + float(result["base"])
    return distance


def profile_note(result, max_points=0):
    """What a user should know about one profile, in a few words."""
    notes = list(result.get("notes") or [])
    if result.get("over_limit"):
        notes.append(f"needs {result['vertices']} points (limit {max_points})")
    return "; ".join(notes)


# ---------------------------------------------------------------------------
# GeoPackage
# ---------------------------------------------------------------------------

def _line_wkb(ogr, points, with_z):
    geometry = ogr.Geometry(ogr.wkbLineString25D if with_z else ogr.wkbLineString)
    for point in points:
        if with_z:
            geometry.AddPoint(float(point[0]), float(point[1]), float(point[2]))
        else:
            geometry.AddPoint_2D(float(point[0]), float(point[1]))
    return geometry


def write_geopackage(path, wkt, profiles, results=None, max_points=0, cancelled=None,
                     decimals=3):
    """Write profiles.gpkg. ``profiles``: the profiles of the job (their
    paths are the section lines). ``results``: an iterable of the engine's
    results in the same order, or None for a plan alone (every profile
    then has the status "planned"). Distances in the tables are rounded to
    ``decimals`` (the geometries are not). Returns {layer: features written}."""
    _gdal, ogr, osr = _ogr()
    cancelled = cancelled or (lambda: False)
    path = Path(path)
    srs = None
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(str(wkt))
        try:
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except AttributeError:
            pass
    driver = ogr.GetDriverByName("GPKG")
    if driver is None:
        raise OutputError("This QGIS has no GeoPackage driver.")
    source = driver.CreateDataSource(str(path))
    if source is None:
        raise OutputError(f"{path.name} could not be created.")
    counts = {"section_lines": 0, "terrain_lines": 0, "gaps": 0}
    try:
        sections = source.CreateLayer("section_lines", srs, ogr.wkbLineString)
        for name, kind in (("profile", ogr.OFTString), ("axis", ogr.OFTString),
                           ("type", ogr.OFTString), ("station", ogr.OFTReal),
                           ("label", ogr.OFTString), ("status", ogr.OFTString),
                           ("coverage", ogr.OFTReal), ("longest_gap", ogr.OFTReal),
                           ("points", ogr.OFTInteger), ("note", ogr.OFTString)):
            sections.CreateField(ogr.FieldDefn(name, kind))
        terrain = gaps = None
        if results is not None:
            terrain = source.CreateLayer("terrain_lines", srs, ogr.wkbLineString25D)
            for name, kind in (("profile", ogr.OFTString), ("axis", ogr.OFTString),
                               ("type", ogr.OFTString), ("station", ogr.OFTReal),
                               ("part", ogr.OFTInteger), ("points", ogr.OFTInteger)):
                terrain.CreateField(ogr.FieldDefn(name, kind))
        pending_gaps = []
        source.StartTransaction()
        iterator = iter(results) if results is not None else None
        for profile in profiles:
            if cancelled():
                raise OutputError("Cancelled")
            result = next(iterator) if iterator is not None else None
            if result is not None and result["id"] != profile["id"]:
                raise OutputError("The results are not in the order of the profiles.")
            feature = ogr.Feature(sections.GetLayerDefn())
            feature.SetGeometry(_line_wkb(ogr, profile["path"], False))
            feature.SetField("profile", str(profile["id"]))
            if profile.get("axis") is not None:
                feature.SetField("axis", str(profile["axis"]))
            feature.SetField("type", KIND_NAMES[profile["kind"]])
            if profile.get("station") is not None:
                feature.SetField("station", round(float(profile["station"]), decimals))
            if profile.get("label"):
                feature.SetField("label", str(profile["label"]))
            notes = dict(result or {}, notes=profile.get("notes") or [])
            if result is None:
                feature.SetField("status", "planned")
            else:
                feature.SetField("status", str(result["status"]))
                feature.SetField("coverage", round(100.0 * float(result["coverage"]), 1))
                feature.SetField("longest_gap", round(float(result["longest_gap"]), decimals))
                feature.SetField("points", int(result["vertices"]))
            note = profile_note(notes, max_points)
            if note:
                feature.SetField("note", note)
            sections.CreateFeature(feature)
            counts["section_lines"] += 1
            if result is None:
                continue
            for part, line in zip(result["parts"], result["lines"]):
                feature = ogr.Feature(terrain.GetLayerDefn())
                feature.SetGeometry(_line_wkb(ogr, line, True))
                feature.SetField("profile", str(profile["id"]))
                if profile.get("axis") is not None:
                    feature.SetField("axis", str(profile["axis"]))
                feature.SetField("type", KIND_NAMES[profile["kind"]])
                if profile.get("station") is not None:
                    feature.SetField("station", round(float(profile["station"]), decimals))
                feature.SetField("part", int(part["part"]))
                feature.SetField("points", len(part["d"]))
                terrain.CreateFeature(feature)
                counts["terrain_lines"] += 1
            for start, end in result["gaps"]:
                pending_gaps.append((profile, result, float(start), float(end)))
        source.CommitTransaction()
        if pending_gaps:
            gaps = source.CreateLayer("gaps", srs, ogr.wkbLineString)
            for name, kind in (("profile", ogr.OFTString), ("type", ogr.OFTString),
                               ("gap_from", ogr.OFTReal), ("gap_to", ogr.OFTReal),
                               ("length", ogr.OFTReal), ("reason", ogr.OFTString)):
                gaps.CreateField(ogr.FieldDefn(name, kind))
            source.StartTransaction()
            for profile, result, start, end in pending_gaps:
                points = sub_path(profile["path"], start, end)
                if len(points) < 2:
                    continue
                feature = ogr.Feature(gaps.GetLayerDefn())
                feature.SetGeometry(_line_wkb(ogr, points, False))
                feature.SetField("profile", str(profile["id"]))
                feature.SetField("type", KIND_NAMES[profile["kind"]])
                feature.SetField("gap_from", round(abscissa(result, start), decimals))
                feature.SetField("gap_to", round(abscissa(result, end), decimals))
                feature.SetField("length", round(end - start, decimals))
                feature.SetField("reason", "no ground point close enough")
                gaps.CreateFeature(feature)
                counts["gaps"] += 1
            source.CommitTransaction()
    finally:
        sections = terrain = gaps = None
        source = None
    return counts


def geopackage_counts(path):
    """{layer: number of features} of a GeoPackage, read back from the file."""
    _gdal, ogr, _osr = _ogr()
    source = ogr.Open(str(path))
    if source is None:
        raise OutputError(f"{Path(path).name} does not open.")
    try:
        return {source.GetLayer(index).GetName(): int(source.GetLayer(index).GetFeatureCount())
                for index in range(source.GetLayerCount())}
    finally:
        source = None


# ---------------------------------------------------------------------------
# DXF
# ---------------------------------------------------------------------------

def _label_style(text, height, angle, anchor):
    escaped = str(text).replace("\\", "\\\\").replace('"', '\\"')
    style = f'LABEL(f:"Arial",t:"{escaped}",s:{height:.6g}g,p:{_ANCHORS[anchor]}'
    if angle:
        style += f",a:{angle:.6g}"
    return style + ")"


def _set_header_number(path, variable, value):
    """Give the header variable ``variable`` (a whole number, group code 70)
    the value ``value``. GDAL writes its own template header, whose units
    are not those of the survey."""
    pattern = re.compile(rb"(\$" + variable.encode("ascii") + rb"\r?\n\s*70\r?\n\s*)(\d+)")
    with open(path, "r+b") as handle:
        head = handle.read(1 << 18)
        match = pattern.search(head)
        if match is None:
            return False
        new = str(int(value)).encode("ascii")
        old = match.group(2)
        if len(new) == len(old):
            handle.seek(match.start(2))
            handle.write(new)
            return True
        rest = handle.read()
        handle.seek(0)
        handle.write(head[:match.start(2)] + new + head[match.end(2):] + rest)
        handle.truncate()
    return True


def write_dxf(path, lines, texts, insunits=INSUNITS_METRES, cancelled=None):
    """Write a DXF of ``lines`` ([(layer, [(x, y) or (x, y, z), ...])]) and
    ``texts`` ([(layer, x, y, text, height, angle, anchor)]). A line with
    heights is written as a 3D polyline. Returns the number of entities."""
    _gdal, ogr, _osr = _ogr()
    cancelled = cancelled or (lambda: False)
    path = Path(path)
    driver = ogr.GetDriverByName("DXF")
    if driver is None:
        raise OutputError("This QGIS has no DXF driver.")
    source = driver.CreateDataSource(str(path))
    if source is None:
        raise OutputError(f"{path.name} could not be created.")
    written = 0
    try:
        layer = source.CreateLayer("entities")
        definition = layer.GetLayerDefn()
        for name, points in lines:
            if cancelled():
                raise OutputError("Cancelled")
            if len(points) < 2:
                continue
            feature = ogr.Feature(definition)
            feature.SetGeometry(_line_wkb(ogr, points, len(points[0]) > 2))
            feature.SetField("Layer", name)
            layer.CreateFeature(feature)
            written += 1
        for name, x, y, text, height, angle, anchor in texts:
            if cancelled():
                raise OutputError("Cancelled")
            feature = ogr.Feature(definition)
            point = ogr.Geometry(ogr.wkbPoint)
            point.AddPoint_2D(float(x), float(y))
            feature.SetGeometry(point)
            feature.SetField("Layer", name)
            feature.SetStyleString(_label_style(text, height, angle, anchor))
            layer.CreateFeature(feature)
            written += 1
    finally:
        layer = None
        source = None
    _set_header_number(path, "INSUNITS", insunits)
    _set_header_number(path, "MEASUREMENT", 0 if insunits == INSUNITS_FEET else 1)
    return written


def dxf_entities(path):
    """Number of entities of a DXF, read back from the file."""
    _gdal, ogr, _osr = _ogr()
    source = ogr.Open(str(path))
    if source is None:
        raise OutputError(f"{Path(path).name} does not open.")
    try:
        return int(source.GetLayer(0).GetFeatureCount())
    finally:
        source = None


def world_drawing(profiles, results, text_height):
    """(lines, texts) of the drawing in survey coordinates: the terrain
    lines as 3D polylines, the section lines in plan, and the name of
    each profile at its start."""
    lines, texts = [], []
    for profile, result in zip(profiles, results):
        path = profile["path"]
        lines.append((WORLD_SECTIONS, [(x, y) for x, y in path]))
        angle = math.degrees(math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0]))
        texts.append((WORLD_NAMES, path[0][0], path[0][1], str(profile["id"]), text_height,
                      angle, profile_drawing.LEFT))
        for line in result["lines"]:
            lines.append((WORLD_TERRAIN, [tuple(vertex) for vertex in line]))
    return lines, texts
