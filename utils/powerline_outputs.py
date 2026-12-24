"""Files of the "Power line clearance" tool: GeoPackage, tables and drawing.

Written with GDAL/OGR, which every QGIS ships. Nothing of QGIS is imported
here: the functions take the state written by tools/powerline_worker.py
(powerline_state.json, in metres from an origin) and can be tested alone.

powerlines.gpkg holds:
    spans           one line per span, with its status and closest distances
    supports        poles and towers (3D points at their top)
    conductors      one 3D line per cable and span, with the quality of its fit
    close_places    outlines of what is closer than the distances set
    distance_lines  from the closest point of each place to the conductor (3D)
    tall_trees      vegetation that could reach a conductor by falling
"""
import csv
import math
from pathlib import Path

from ..core.conductor import Conductor
from .profile_outputs import OutputError, _ogr, write_dxf

FEET = 0.3048
UNIT_NAMES = {"m": "metres", "ft": "feet"}
STEP = 1.0                      # metres between the vertices of a conductor
STATUS_TEXT = {"ok": "ok", "to check": "to check", "approved": "approved", "rejected": "rejected"}


class Places:
    """Metres of the state to the coordinates of the files, and lengths to
    the unit of the tables."""

    def __init__(self, state, unit="m"):
        self.origin = [float(v) for v in state["origin"]]
        self.xy_m, self.z_m = float(state["xy_to_m"]), float(state["z_to_m"])
        self.unit = unit
        self.factor = 1.0 / FEET if unit == "ft" else 1.0

    def back(self, point):
        return (point[0] / self.xy_m + self.origin[0], point[1] / self.xy_m + self.origin[1],
                point[2] / self.z_m + self.origin[2])

    @property
    def base(self):
        """What added to the heights of the state gives elevations, in metres."""
        return self.origin[2] * self.z_m

    def length(self, metres, digits=2):
        if metres is None or not math.isfinite(metres):
            return None
        return round(metres * self.factor, digits)


def conductor_path(record, step=STEP):
    """The 3D line of a conductor record, in the metres of the state."""
    import numpy as np
    line = Conductor.from_record(record["curve"])
    low, high = record["drawn"]
    u = np.linspace(low, high, max(int(math.ceil((high - low) / step)), 1) + 1)
    return line.world(u).tolist()


def span_ends(state, index):
    """The two plan ends of a span: its supports, or the ends of its cables."""
    span = state["spans"][index]
    supports = [state["supports"][s] if s >= 0 else None for s in span["supports"]]
    if supports[0] and supports[1]:
        return [(s["x"], s["y"]) for s in supports]
    paths = [conductor_path(c, 1e9) for c in state["conductors"]
             if c["span"] == index and c["kind"] == "conductor"]
    if not paths:
        return [(s["x"], s["y"]) for s in supports if s]
    anchor = supports[0] or supports[1]
    first, last = [], []
    for path in paths:
        a, b = path[0], path[-1]
        origin = (anchor["x"], anchor["y"]) if anchor else (paths[0][0][0], paths[0][0][1])
        if math.hypot(a[0] - origin[0], a[1] - origin[1]) > math.hypot(b[0] - origin[0], b[1] - origin[1]):
            a, b = b, a
        first.append(a)
        last.append(b)

    def middle(points):
        return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))

    start = (anchor["x"], anchor["y"]) if anchor else middle(first)
    return [start, middle(last)]


def level_text(settings, level, places):
    """What a level means, in the words of the user's own distances."""
    if level == 3:
        return f"ground lower than {places.length(settings['ground_limit']):g} {places.unit}"
    value = settings["near"] if level == 1 else settings["far"]
    return f"closer than {places.length(value):g} {places.unit}"


def position_text(state) -> str:
    """The positions of the conductors the distances stand for."""
    return state["settings"].get("assumed") or "as surveyed"


# ---------------------------------------------------------------------------
# Tables: one definition for the GeoPackage and the CSV files
# ---------------------------------------------------------------------------

def span_rows(state, places):
    for i, span in enumerate(state["spans"]):
        names = [state["supports"][s]["name"] if s >= 0 else "open" for s in span["supports"]]
        yield i, {
            "span": span["name"], "line": span["line"], "from_support": names[0],
            "to_support": names[1], "status": span["status"], "length": places.length(span["length"], 1),
            "conductors": span["conductors"], "lowest_height": places.length(span["lowest"]),
            "closest_vegetation": places.length(span["closest_vegetation"]),
            "closest_building": places.length(span["closest_building"]),
            "closest_ground": places.length(span["closest_ground"]),
            "closest_other": places.length(span["closest_other"]),
            "places": span["places"], "places_nearer": span["nearer"], "low_ground": span.get("ground_places", 0),
            "tall_trees": span["trees"], "conductor_position": position_text(state),
            "note": "; ".join(span["reasons"]), "unit": places.unit}


def conductor_rows(state, places):
    for i, c in enumerate(state["conductors"]):
        yield i, {
            "conductor": c["name"], "span": state["spans"][c["span"]]["name"] if c["span"] >= 0 else "",
            "kind": c["kind"], "status": STATUS_TEXT.get(c["status"], c["status"]),
            "measured": "yes" if c["measured"] else "no", "fit": c["fit"],
            "length": places.length(c["length"]), "sag": places.length(c["sag"]),
            "catenary_constant": places.length(c["constant"], 0), "swing_degrees": round(c["swing"] or 0.0, 1),
            "scatter_height": places.length(c["scatter_z"], 3), "scatter_side": places.length(c["scatter_v"], 3),
            "points": c["points"], "seen_percent": round(100.0 * c["seen"]), "longest_gap": places.length(c["gap"], 1),
            "without_points": places.length(c["beyond"], 1), "height_uncertainty": places.length(c["unsure"]),
            "note": "; ".join(c["reasons"]), "unit": places.unit}


def place_rows(state, places):
    for i, p in enumerate(state["places"]):
        c = state["conductors"][p["conductor"]]
        yield i, {
            "place": p["id"], "level": p["level"],
            "distance_set": level_text(state["settings"], p["level"], places),
            "object": p["kind"], "distance": places.length(p["distance"]),
            "horizontal": places.length(p["horizontal"]), "vertical": places.length(p["vertical"]),
            "position": f"{p['where']} the conductor", "object_height": places.length(p["height"], 1),
            "area": None if p["area"] is None else round(p["area"] * places.factor ** 2, 1),
            "span": state["spans"][p["span"]]["name"] if p["span"] >= 0 else "", "conductor": c["name"],
            "station": places.length(p["station"], 1), "station_from": places.length(p["station_from"], 1),
            "station_to": places.length(p["station_to"], 1),
            "conductor_seen": "yes" if p["seen"] else "no", "height_uncertainty": places.length(p["unsure"]),
            "conductor_position": position_text(state), "points": p["points"], "unit": places.unit}


def tree_rows(state, places):
    for i, t in enumerate(state["trees"]):
        yield i, {
            "tree": i + 1, "height": places.length(t["height"], 1), "foot_to_conductor": places.length(t["foot"], 1),
            "reaches_beyond": places.length(t["over"], 1),
            "span": state["spans"][t["span"]]["name"] if t["span"] >= 0 else "",
            "conductor": state["conductors"][t["conductor"]]["name"], "station": places.length(t["station"], 1),
            "ground_seen": "yes" if t["ground_seen"] else "no",
            "conductor_position": position_text(state), "unit": places.unit}


def support_rows(state, places):
    for i, s in enumerate(state["supports"]):
        yield i, {"support": s["name"], "height": None if s["base"] is None else places.length(s["top"] - s["base"], 1),
                  "source": s["source"], "points": s["points"], "unit": places.unit}


INTEGERS = {"conductors", "places", "places_nearer", "low_ground", "tall_trees", "points", "seen_percent",
            "place", "level", "tree"}
TEXTS = {"span", "line", "from_support", "to_support", "status", "note", "unit", "conductor", "kind", "measured",
         "fit", "distance_set", "conductor_position", "object", "position", "conductor_seen", "ground_seen", "support",
         "source"}


def _fields(ogr, layer, names):
    for name in names:
        kind = ogr.OFTInteger if name in INTEGERS else ogr.OFTString if name in TEXTS else ogr.OFTReal
        layer.CreateField(ogr.FieldDefn(name, kind))


def write_geopackage(path, wkt, state, unit="m", cancelled=None):
    """Write powerlines.gpkg; returns {layer: number of features}."""
    _gdal, ogr, osr = _ogr()
    cancelled = cancelled or (lambda: False)
    places = Places(state, unit)
    srs = None
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(str(wkt))
        try:
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except AttributeError:
            pass
    driver = ogr.GetDriverByName("GPKG")
    source = driver.CreateDataSource(str(path)) if driver is not None else None
    if source is None:
        raise OutputError(f"{Path(path).name} could not be created.")

    def line(points, flat=False):
        geometry = ogr.Geometry(ogr.wkbLineString if flat else ogr.wkbLineString25D)
        for point in points:
            x, y, z = places.back(point if len(point) > 2 else (point[0], point[1], 0.0))
            geometry.AddPoint_2D(x, y) if flat else geometry.AddPoint(x, y, z)
        return geometry

    def point(p):
        geometry = ogr.Geometry(ogr.wkbPoint25D)
        geometry.AddPoint(*places.back(p))
        return geometry

    def outline(rings_of):
        geometry = ogr.Geometry(ogr.wkbMultiPolygon)
        for rings in rings_of:
            polygon = ogr.Geometry(ogr.wkbPolygon)
            for ring in rings:
                shape = ogr.Geometry(ogr.wkbLinearRing)
                for x, y in ring:
                    shape.AddPoint_2D(*places.back((x, y, 0.0))[:2])
                polygon.AddGeometry(shape)
            geometry.AddGeometry(polygon)
        return geometry

    layers = (
        ("spans", ogr.wkbLineString, span_rows, lambda i: line(span_ends(state, i), flat=True)),
        ("supports", ogr.wkbPoint25D, support_rows,
         lambda i: point((state["supports"][i]["x"], state["supports"][i]["y"], state["supports"][i]["top"]))),
        ("conductors", ogr.wkbLineString25D, conductor_rows, lambda i: line(conductor_path(state["conductors"][i]))),
        ("close_places", ogr.wkbMultiPolygon, place_rows, lambda i: outline(state["places"][i]["outline"])),
        ("distance_lines", ogr.wkbLineString25D, place_rows,
         lambda i: line([state["places"][i]["point"], state["places"][i]["place"]])),
        ("tall_trees", ogr.wkbPoint25D, tree_rows,
         lambda i: point((state["trees"][i]["x"], state["trees"][i]["y"], state["trees"][i]["z"]))),
    )
    empty = {"spans": span_rows, "supports": support_rows, "conductors": conductor_rows}
    counts = {}
    try:
        for name, kind, rows, geometry in layers:
            rows = list(rows(state, places))
            if not rows and name not in empty:
                counts[name] = 0
                continue
            layer = source.CreateLayer(name, srs, kind)
            _fields(ogr, layer, rows[0][1] if rows else ())
            source.StartTransaction()
            for number, (i, values) in enumerate(rows):
                if number % 200 == 0 and cancelled():
                    raise OutputError("Cancelled")
                feature = ogr.Feature(layer.GetLayerDefn())
                feature.SetGeometry(geometry(i))
                for field, value in values.items():
                    if value is not None and value != "":
                        feature.SetField(field, value)
                layer.CreateFeature(feature)
            source.CommitTransaction()
            counts[name] = len(rows)
            layer = None
    finally:
        layer = None
        source = None
    return counts


def write_csv(path, rows):
    """A table for a spreadsheet. The byte order mark lets one read accents."""
    rows = [values for _i, values in rows]
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def write_drawing(path, state, insunits):
    """The conductors, the supports and the closest distances as a 3D DXF, in
    the coordinates of the survey."""
    places = Places(state)
    lines, texts = [], []
    for c in state["conductors"]:
        if c["measured"]:
            lines.append(("CONDUCTORS", [places.back(p) for p in conductor_path(c)]))
    for s in state["supports"]:
        if s["base"] is not None:
            lines.append(("SUPPORTS", [places.back((s["x"], s["y"], z)) for z in (s["base"], s["top"])]))
        x, y, _z = places.back((s["x"], s["y"], s["top"]))
        texts.append(("SUPPORT_NAMES", x, y, s["name"], 1.5 / places.xy_m, 0.0, "left"))
    for p in state["places"]:
        lines.append((f"DISTANCES_{p['level']}", [places.back(p["point"]), places.back(p["place"])]))
    return write_dxf(path, lines, texts, insunits)
