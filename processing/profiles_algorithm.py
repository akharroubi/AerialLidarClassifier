"""Processing algorithm: long profiles and cross-sections of the terrain.

``aeriallidar:profiles`` cuts the ground of a classified point cloud along
lines: a long profile along each axis and cross-sections at a regular
interval, or the lines of a layer as they are drawn. It delivers the
terrain lines as vector layers, a table and CAD drawings.

This file is the QGIS side. It reads the parameters, brings the lines into
the coordinates of the point cloud, plans the sections (stations, sides,
names), and writes and loads the results. The terrain lines themselves are
computed by tools/profile_sections.py in the plugin's tools environment
(see utils/tool_process.py for why), from the ground points alone.

Conventions (utils/profile_plan.py). Stations grow from the first vertex
of an axis. Looking that way, the left side has negative offsets and the
right side positive ones; a cross-section goes from its left end to its
right end, at a right angle to the axis (at a corner: to the bisector of
the two directions).
"""
import json
import logging
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsFeatureRequest,
    QgsGeometry,
    QgsLineSymbol,
    QgsPalLayerSettings,
    QgsPointCloudLayer,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingOutputFile,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsRendererCategory,
    QgsCategorizedSymbolRenderer,
    QgsSingleSymbolRenderer,
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
    QgsWkbTypes,
)

from ..config import PLUGIN_NAME, PLUGIN_VERSION
from ..utils import profile_drawing, profile_outputs, profile_plan
from ..utils.compat import scoped_enum
from .footprints_algorithm import _entries, file_stem, same_file_key, tile_file
from .forest_algorithm import _Layers, replaceable
from ..utils.output_safety import new_folder
from .tool_common import (
    POINT_CLOUD_FILTER, force_layer_name, full_path, geopackage_layers, las_header_crs, place_in_group,
    point_cloud_file, prepare_tools, refuse_unwritable, tool_output_lock, units_of_crs,
)

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _NUMBER_INTEGER = _Qgis.ProcessingNumberParameterType.Integer
    _NUMBER_DOUBLE = _Qgis.ProcessingNumberParameterType.Double
    _FIELD_ANY = _Qgis.ProcessingFieldParameterDataType.Any
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
    _POINT_CLOUD = _Qgis.ProcessingSourceType.PointCloud
    _VECTOR_LINE = _Qgis.ProcessingSourceType.VectorLine
    _LINE_GEOMETRY = _Qgis.GeometryType.Line
    _METERS = _Qgis.DistanceUnit.Meters
    _MAXIMUM_ANGLE = _Qgis.SegmentationToleranceType.MaximumAngle \
        if hasattr(_Qgis, "SegmentationToleranceType") else None
except AttributeError:
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _NUMBER_INTEGER = scoped_enum(QgsProcessingParameterNumber, "Type", "Integer")
    _NUMBER_DOUBLE = scoped_enum(QgsProcessingParameterNumber, "Type", "Double")
    _FIELD_ANY = scoped_enum(QgsProcessingParameterField, "DataType", "Any")
    _POINT_CLOUD = QgsProcessing.TypePointCloud
    _VECTOR_LINE = QgsProcessing.TypeVectorLine
    _LINE_GEOMETRY = scoped_enum(QgsWkbTypes, "GeometryType", "LineGeometry")
    _METERS = scoped_enum(QgsUnitTypes, "DistanceUnit", "DistanceMeters")
    _MAXIMUM_ANGLE = None
if _MAXIMUM_ANGLE is None:
    from qgis.core import QgsAbstractGeometry
    _MAXIMUM_ANGLE = scoped_enum(QgsAbstractGeometry, "SegmentationToleranceType", "MaximumAngle")

ENGINE = Path(__file__).resolve().parent.parent / "tools" / "profile_sections.py"
TOOL = "Profiles and cross-sections"
# What the engine needs beyond the base packages of the tools environment.
PACKAGES = (("scipy", "scipy>=1.10"),)

# What the lines are, and what is made along them.
MODE_BOTH, MODE_CROSS, MODE_LONG, MODE_LINES = range(4)
MODES = ("Axes: a long profile and cross-sections along each",
         "Axes: cross-sections only",
         "Axes: a long profile only",
         "Section lines: one profile along each line, as drawn")
# (value given to the engine, label)
UNITS = ((None, "From the CRS of the point cloud"), ("metre", "Metres"),
         ("foot", "International feet"), ("us_foot", "US survey feet"))
# The files of a delivery, and the plan written alone by a preview.
GEOPACKAGE = "profiles.gpkg"
POINTS_CSV = "profile_points.csv"
TABLE_CSV = "profile_table.csv"
DRAWING = "profiles.dxf"
DRAWING_3D = "profiles_3d.dxf"
RECORD = "run.json"
PREVIEW = "profiles_preview.gpkg"
DELIVERY = (GEOPACKAGE, POINTS_CSV, TABLE_CSV, DRAWING, DRAWING_3D, RECORD)
# A curve is followed by straight pieces that turn by at most this angle:
# 0.01 degree puts the pieces within 4 billionths of the radius of the curve.
_CURVE_STEP = math.radians(0.01)
# Before a reprojection, a line is cut into pieces of this length: a
# straight line in one CRS is a curve in another.
_DENSIFY_METRES = 10.0
_DENSIFY_DEGREES = 0.0001
# Above this many ground points per square metre the run says that the
# ground can be thinned (measured on a mobile mapping scan of 1,120 points
# per square metre: one point per 5 cm cell brought the difference to
# returns kept aside from 2.0 cm to 1.2 cm and the points per section from
# 35 to 20; airborne data, 12 per square metre, is far below).
DENSE_GROUND_PER_M2 = 200.0
# A corner sharper than this has no usable direction for a cross-section.
_SHARP_TURN = math.radians(170.0)
_PROFILE_FIELD = "profile"

NO_LINE = ("The line layer (or its selection) holds no line. Draw or choose the axes or the "
           "section lines. Nothing was run.")


def _name(crs):
    return crs.authid() or crs.description() or "an unnamed CRS"


class GeoKeyDirectoryVlr:
    """The GeoTIFF keys of a LAS header as utils/las_units.py reads them
    (it goes by the name of this class, which is laspy's)."""

    class _Key:
        def __init__(self, key, value):
            self.id, self.value_offset, self.tiff_tag_location = int(key), int(value), 0

    def __init__(self, keys):
        self.geo_keys = [self._Key(key, value) for key, value in keys.items()]


class _WktRecord:
    user_id, record_id = "LASF_Projection", 2112

    def __init__(self, text):
        self.string = text


def cloud_units(info, override):
    """The units of a file from what the engine read in its header (``info``
    of its probe), as the engine itself resolves them: a
    utils.las_units.LinearUnits. Raises ValueError when they cannot be read."""
    from types import SimpleNamespace
    from ..utils import las_units
    records = []
    if info.get("wkt"):
        records.append(_WktRecord(str(info["wkt"])))
    if info.get("geokeys"):
        records.append(GeoKeyDirectoryVlr(info["geokeys"]))
    return las_units.resolve_units(SimpleNamespace(vlrs=records, evlrs=[]), override)


# ---------------------------------------------------------------------------
# The plan: lines of the layer -> profiles in the coordinates of the cloud
# ---------------------------------------------------------------------------

def straight(geometry):
    """``geometry`` as a line made of straight pieces only (a copy)."""
    curve = geometry.constGet()
    if curve is not None and curve.hasCurvedSegments():
        return QgsGeometry(curve.segmentize(_CURVE_STEP, _MAXIMUM_ANGLE))
    return QgsGeometry(geometry)


def single_lines(geometry):
    """The lines of a geometry, one geometry per connected line."""
    if geometry is None or geometry.isNull() or geometry.isEmpty():
        return []
    if geometry.type() != _LINE_GEOMETRY:
        return []
    if not geometry.isMultipart():
        return [QgsGeometry(geometry)]
    return [QgsGeometry(part.clone()) for part in geometry.constParts()]


def vertices_of(geometry):
    """[[x, y], ...] of a line of straight pieces, repeated vertices once."""
    points = []
    for point in geometry.vertices():
        vertex = [float(point.x()), float(point.y())]
        if not points or vertex != points[-1]:
            points.append(vertex)
    return points


def _turns(points):
    """{distance along the line: angle between the two directions} at the
    inner vertices of a line of straight pieces."""
    turns = {}
    travelled = 0.0
    for before, here, after in zip(points[:-2], points[1:-1], points[2:]):
        ax, ay = here[0] - before[0], here[1] - before[1]
        bx, by = after[0] - here[0], after[1] - here[1]
        travelled += math.hypot(ax, ay)
        angle = abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))
        turns[travelled] = angle
    return turns


def _segments_cross(a, b, c, d):
    """Whether the segments a-b and c-d cross (properly)."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (side(a, b, c) * side(a, b, d) < 0) and (side(c, d, a) * side(c, d, b) < 0)


def plan_axis(geometry, axis, interval, left, right, start, feet, long_profile, cross_sections):
    """The profiles along one axis (a single line, curves allowed, in the
    coordinates of the point cloud): its long profile, then its
    cross-sections in the order of the stations."""
    length = float(geometry.length())
    places = profile_plan.stations_along(length, interval)
    decimals = profile_plan.label_decimals([start + place for place in places] + [start])
    path = vertices_of(straight(geometry))
    profiles = []
    if long_profile:
        profiles.append({
            "id": f"{axis} long profile", "kind": "long", "axis": axis, "station": None,
            "label": None, "path": path, "origin": 0.0, "base": start,
            "marks": [[place, "station"] for place in places], "notes": []})
    if not cross_sections:
        return profiles
    turns = _turns(path) if not geometry.constGet().hasCurvedSegments() else {}
    previous = None
    for place in places:
        place = min(place, length)
        point = geometry.interpolate(place)
        if point is None or point.isNull():
            point = geometry.interpolate(max(0.0, length - 1e-9))
        centre = point.asPoint()
        angle = geometry.interpolateAngle(place)          # clockwise from north
        tangent = (math.sin(angle), math.cos(angle))
        normal = (tangent[1], -tangent[0])                # to the right of the axis
        label = profile_plan.station_label(start + place, feet, decimals)
        first = [centre.x() - left * normal[0], centre.y() - left * normal[1]]
        last = [centre.x() + right * normal[0], centre.y() + right * normal[1]]
        notes = []
        for distance, turn in turns.items():
            if abs(distance - place) <= profile_plan.STATION_TOLERANCE and turn > _SHARP_TURN:
                notes.append("at a sharp turn of the axis: check its direction")
        profile = {
            "id": f"{axis} {label}", "kind": "cross", "axis": axis,
            "station": start + place, "label": label, "path": [first, last], "origin": left,
            "base": None, "marks": [[left, "axis"]], "notes": notes}
        if previous is not None and _segments_cross(previous["path"][0], previous["path"][1],
                                                    first, last):
            previous["notes"].append("crosses the next section")
            notes.append("crosses the section before")
        profiles.append(profile)
        previous = profile
    return profiles


# ---------------------------------------------------------------------------
# Styles of the loaded layers
# ---------------------------------------------------------------------------

_KEPT_POST_PROCESSORS = []


class _Style(QgsProcessingLayerPostProcessorInterface):
    """Section lines by what became of them, terrain lines, gaps."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        del _KEPT_POST_PROCESSORS[:-32]
        _KEPT_POST_PROCESSORS.append(self)

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        if not isinstance(layer, QgsVectorLayer):
            return
        try:
            if self.kind == "terrain":
                layer.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple(
                    {"line_color": "26,115,232,255", "line_width": "0.5"})))
            elif self.kind == "gaps":
                layer.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple(
                    {"line_color": "215,48,31,255", "line_width": "1.0"})))
            else:
                categories = []
                for value, label, colour, style in (
                        ("complete", "Complete", "55,65,81,255", "solid"),
                        ("partial", "Ground missing on part of it", "230,126,0,255", "solid"),
                        ("empty", "No ground", "215,48,31,255", "dash"),
                        ("planned", "Planned (not computed)", "55,65,81,255", "dash")):
                    symbol = QgsLineSymbol.createSimple(
                        {"line_color": colour, "line_width": "0.4", "line_style": style})
                    categories.append(QgsRendererCategory(value, symbol, label))
                layer.setRenderer(QgsCategorizedSymbolRenderer("status", categories))
                settings = QgsPalLayerSettings()
                settings.fieldName = "label"
                try:
                    settings.placement = _Qgis.LabelPlacement.Line
                except AttributeError:
                    settings.placement = scoped_enum(QgsPalLayerSettings, "Placement", "Line")
                layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
                layer.setLabelsEnabled(True)
            layer.triggerRepaint()
        except Exception:
            _LOG.debug("The style of a result layer could not be set", exc_info=True)


# ---------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------

class ProfilesAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    TILES = "TILES"
    LINES = "LINES"
    MODE = "MODE"
    INTERVAL = "INTERVAL"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    GROUND_CLASSES = "GROUND_CLASSES"
    TOLERANCE = "TOLERANCE"
    WRITE_CSV = "WRITE_CSV"
    WRITE_DXF = "WRITE_DXF"
    WRITE_DXF_3D = "WRITE_DXF_3D"
    PLAN_ONLY = "PLAN_ONLY"
    OUTPUT = "OUTPUT"
    LOAD = "LOAD_RESULTS"
    START_STATION = "START_STATION"
    ID_FIELD = "ID_FIELD"
    MAX_POINTS = "MAX_POINTS"
    MAX_EDGE = "MAX_EDGE"
    MAX_CIRCLE = "MAX_CIRCLE"
    GROUND_SPACING = "GROUND_SPACING"
    TABLE_STEP = "TABLE_STEP"
    SCALE_CROSS = "SCALE_CROSS"
    SCALE_CROSS_HEIGHTS = "SCALE_CROSS_HEIGHTS"
    SCALE_LONG = "SCALE_LONG"
    SCALE_LONG_HEIGHTS = "SCALE_LONG_HEIGHTS"
    UNITS = "UNITS"
    CRS = "CRS"
    GEOPACKAGE_FILE = "GEOPACKAGE"
    PROFILES = "PROFILES"
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    EMPTY = "EMPTY"
    engine_file = ENGINE

    def __init__(self):
        super().__init__()
        self._layers = None
        self._drawn = False         # the lines were drawn with the button of the panel
        self._shown = None          # the CRS of the layer that shows the point cloud

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "profiles"

    def displayName(self) -> str:  # noqa: N802
        return TOOL

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("profiles")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("profiles")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Draws the ground along axes and at cross-sections from a classified point "
                "cloud, as vector lines, a table and CAD drawings.")

    def shortHelpString(self) -> str:  # noqa: N802
        return (
            "<p>Cuts the ground of a classified LAS / LAZ point cloud along lines and "
            "delivers the terrain lines: a long profile along each axis and cross-sections "
            "at a regular interval, or one profile along each line of a layer as it is "
            "drawn. It runs on the processor, from the points of the ground class only; "
            "the point cloud is never modified.</p>"
            "<p><b>Lines.</b> A line layer, or its selection (tick <i>Selected features "
            "only</i>). In the tool panel, <i>Draw on the map</i> makes a line with a few "
            "clicks. Lines in another CRS are reprojected to the point cloud.</p>"
            "<p><b>Stations and sides.</b> Stations are distances along the axis, in plan, "
            "from its first vertex. A cross-section is cut at station 0, at every interval "
            "and at the end of the axis, at a right angle to it. Looking towards increasing "
            "stations, the left side has negative offsets and the right side positive ones; "
            "a cross-section is drawn and listed from left to right. Reverse the line to "
            "swap the sides.</p>"
            "<p><b>Distances.</b> The interval, the widths, the tolerance and the other "
            "distances are in the units of the point cloud: metres for a file in metres, "
            "feet for a file in feet. Point clouds in degrees are refused: reproject them "
            "first.</p>"
            "<p><b>How the terrain line is made.</b> The points of the ground classes are "
            "joined into triangles, and the line is the exact cut of that surface: it "
            "follows the measured points and keeps sharp breaks such as kerbs and ditch "
            "edges. Where the ground points are farther apart than the longest triangle "
            "side (2 m unless changed), under a building or on water for example, the line "
            "stops. Such a gap is never bridged: it is counted in a warning, marked in the "
            "section lines and drawn in the gaps layer.</p>"
            "<p><b>Thin triangles at the edge of a gap.</b> At the rim of a wide gap three "
            "ground points can lie almost on one line: a thin triangle with nothing "
            "measured beside it. A triangle carries the line only when the circle through "
            "its three points has a radius of at most twice the longest triangle side "
            "(4 m unless changed), which leaves these out. Surface software for surveys "
            "has a setting of this kind next to the longest side (a largest angle at the "
            "edge of the surface): with the values as they are, a triangle whose longest "
            "side is 2 m has no angle over about 165 degrees. With the two limits every "
            "line cuts "
            "exactly the same surface, whichever lines are run together and however the "
            "survey is cut into tiles.</p>"
            "<p><b>Very dense ground</b> (mobile mapping, a close drone flight). With "
            "hundreds of ground points per square metre the line also follows the noise of "
            "single points. <i>Thin dense ground</i> keeps one ground point per cell of the "
            "size you give, the one of median height; 0.05 m suits such data, and the run "
            "says when the ground is that dense.</p>"
            "<p><b>Vertical tolerance.</b> The full line has a vertex at every triangle "
            "side it crosses. The delivered line keeps the fewest of them such that it "
            "stays within the tolerance of the full line, above and below. 0 keeps every "
            "vertex. The ends of every part, the axis point of a cross-section and the "
            "stations of a long profile are always kept.</p>"
            "<p><b>Results</b>, in the output folder:</p><ul>"
            f"<li><code>{GEOPACKAGE}</code>: the layers <i>section_lines</i> (one line per "
            "profile asked for, with its status complete, partial or empty, the share of "
            "its length that has ground, its longest gap and its number of points), "
            "<i>terrain_lines</i> (the delivered lines in 3D, one per stretch of ground) "
            "and <i>gaps</i> (only when there are some);</li>"
            f"<li><code>{POINTS_CSV}</code>: the points of the delivered lines with their "
            "station, distance, offset, X, Y and Z (and, with a table step, "
            f"<code>{TABLE_CSV}</code>: the height at regular distances, empty where there "
            "is no ground);</li>"
            f"<li><code>{DRAWING}</code>: the profiles drawn for CAD, each with its "
            "reference level, heights and offsets or stations. One drawing unit is one "
            "unit of the survey along the profile; heights are enlarged by the ratio of "
            "the two scales, so the sheet has both scales when plotted at the scale of the "
            "lengths;</li>"
            f"<li><code>{DRAWING_3D}</code> (when ticked): the terrain lines as 3D "
            "polylines in the coordinates of the survey;</li>"
            f"<li><code>{RECORD}</code>: the settings, units, counts and the position of "
            "every profile in the drawing.</li></ul>"
            "<p>A new run replaces these files; nothing else in the folder is touched. "
            f"<i>Only make the section lines</i> writes <code>{PREVIEW}</code> alone, in "
            "seconds, to check where the sections fall before a long run.</p>"
            "<p><b>Checking a section.</b> Open the Elevation Profile of QGIS (View menu), "
            "pick a section line with <i>Capture curve from feature</i>: the points of the "
            "cloud appear behind the terrain line.</p>"
            "<p><b>What it does not do.</b> It does not classify: the file needs a ground "
            "class (the classifiers of this plugin give class 2 to the ground). It draws "
            "one height per place, so not the ground under a bridge deck or an overhang. "
            "It computes no volumes, slopes or design lines.</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        # Optional since tiles can be given in TILES alone; checkParameterValues
        # asks for at least one point cloud.
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ, with a ground class)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER, optional=True))
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.TILES, "More tiles of the same survey", layerType=_POINT_CLOUD,
            optional=True))
        lines = QgsProcessingParameterFeatureSource(
            self.LINES, "Lines (axes or section lines)", [_VECTOR_LINE])
        # The tool panel adds a button that draws a line on the map.
        lines.setMetadata({"alc_draw_line": {"layer": "Profile line (drawn)"}})
        self.addParameter(lines)
        self.addParameter(QgsProcessingParameterEnum(
            self.MODE, "What the lines are", options=list(MODES), defaultValue=MODE_BOTH))
        for name, text, default, least in (
                (self.INTERVAL, "Interval between cross-sections (units of the point cloud)",
                 10.0, 0.001),
                (self.LEFT, "Width to the left of the axis", 15.0, 0.0),
                (self.RIGHT, "Width to the right of the axis", 15.0, 0.0)):
            number = QgsProcessingParameterNumber(
                name, text, type=_NUMBER_DOUBLE, defaultValue=default, minValue=least,
                maxValue=100000.0)
            number.setMetadata({"widget_wrapper": {"decimals": 3}})
            self.addParameter(number)
        self.addParameter(QgsProcessingParameterString(
            self.GROUND_CLASSES, "Ground classes (2 = ground; several: 2, 9)",
            defaultValue="2"))
        tolerance = QgsProcessingParameterNumber(
            self.TOLERANCE, "Vertical tolerance of the delivered lines (0 keeps every vertex)",
            type=_NUMBER_DOUBLE, defaultValue=0.03, minValue=0.0, maxValue=1000.0)
        tolerance.setMetadata({"widget_wrapper": {"decimals": 3}})
        self.addParameter(tolerance)
        self.addParameter(QgsProcessingParameterBoolean(
            self.WRITE_CSV, f"Write the table of points ({POINTS_CSV})", defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.WRITE_DXF, f"Write the drawing of the profiles for CAD ({DRAWING})",
            defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.WRITE_DXF_3D,
            f"Write the terrain lines as 3D polylines for CAD ({DRAWING_3D})",
            defaultValue=False))
        self.addParameter(QgsProcessingParameterBoolean(
            self.PLAN_ONLY, "Only make the section lines (a quick check of where they fall)",
            defaultValue=False))
        self.addParameter(QgsProcessingParameterFolderDestination(self.OUTPUT, "Output folder"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD, "Load the results in QGIS when finished", defaultValue=True))

        def decimal(name, text, default, least=0.0, most=1000000.0, decimals=3):
            number = QgsProcessingParameterNumber(
                name, text, type=_NUMBER_DOUBLE, defaultValue=default, minValue=least,
                maxValue=most)
            number.setMetadata({"widget_wrapper": {"decimals": decimals}})
            return number

        advanced = [
            decimal(self.START_STATION, "Station at the start of each axis", 0.0,
                    least=-10000000.0, most=10000000.0),
            QgsProcessingParameterField(
                self.ID_FIELD, "Field that names the lines (empty: A1, A2... or S1, S2...)",
                parentLayerParameterName=self.LINES, type=_FIELD_ANY, optional=True),
            QgsProcessingParameterNumber(
                self.MAX_POINTS,
                "Most points per cross-section (0 = no limit; one that needs more is marked)",
                type=_NUMBER_INTEGER, defaultValue=0, minValue=0, maxValue=1000000),
            decimal(self.MAX_EDGE,
                    "Longest triangle side that carries the line (0 = 2 m, in the units of "
                    "the point cloud)", 0.0),
            decimal(self.MAX_CIRCLE,
                    "Thin triangles at the edge of a gap: largest circle through the three "
                    "points of a triangle, as a radius (0 = twice the longest side)", 0.0),
            decimal(self.GROUND_SPACING,
                    "Thin dense ground: one ground point per cell of this size, the one of "
                    "median height (0 = every point)", 0.0, most=1000.0),
            decimal(self.TABLE_STEP,
                    f"Also write the height at a regular step ({TABLE_CSV}; 0 = no)", 0.0),
            decimal(self.SCALE_CROSS, "Drawing of the cross-sections: scale of the lengths, 1:",
                    100.0, least=1.0, decimals=0),
            decimal(self.SCALE_CROSS_HEIGHTS,
                    "Drawing of the cross-sections: scale of the heights, 1:", 100.0, least=1.0,
                    decimals=0),
            decimal(self.SCALE_LONG, "Drawing of the long profiles: scale of the lengths, 1:",
                    1000.0, least=1.0, decimals=0),
            decimal(self.SCALE_LONG_HEIGHTS,
                    "Drawing of the long profiles: scale of the heights, 1:", 100.0, least=1.0,
                    decimals=0),
            QgsProcessingParameterEnum(
                self.UNITS, "Units of the point cloud",
                options=[label for _value, label in UNITS], defaultValue=0),
            QgsProcessingParameterCrs(
                self.CRS, "CRS of the point cloud (only if it has none)", optional=True),
        ]
        for parameter in advanced:
            parameter.setFlags(parameter.flags() | _FLAG_ADVANCED)
            self.addParameter(parameter)
        self.addOutput(QgsProcessingOutputFile(self.GEOPACKAGE_FILE,
                                               "Section lines, terrain lines and gaps"))
        self.addOutput(QgsProcessingOutputNumber(self.PROFILES, "Profiles"))
        self.addOutput(QgsProcessingOutputNumber(self.COMPLETE, "Complete"))
        self.addOutput(QgsProcessingOutputNumber(self.PARTIAL, "With ground missing"))
        self.addOutput(QgsProcessingOutputNumber(self.EMPTY, "Without ground"))

    # ------------------------------------------------------------------
    _NO_INPUT = ("Choose a point cloud: fill 'Point cloud', or add the tiles to 'More tiles "
                 "of the same survey'.")

    def _tile_entries(self, parameters, context) -> list:
        return _entries(parameters.get(self.TILES))

    def _input_text(self, parameters, context) -> str:
        if parameters.get(self.INPUT) is None:
            return ""
        text = self.parameterAsFile(parameters, self.INPUT, context)
        if not text:
            text = self.parameterAsString(parameters, self.INPUT, context)
        return (text or "").strip()

    def checkParameterValues(self, parameters, context):  # noqa: N802
        entries = self._tile_entries(parameters, context)
        if not self._input_text(parameters, context) and not entries:
            return False, self._NO_INPUT
        # The tiles are checked as files: QGIS's own check would open every
        # file given by its path as a layer.
        others = {key: value for key, value in parameters.items() if key != self.TILES}
        ok, message = super().checkParameterValues(others, context)
        if not ok:
            return ok, message
        try:
            for entry in entries:
                tile_file(entry, context)
            profile_plan.parse_classes(
                self.parameterAsString(parameters, self.GROUND_CLASSES, context))
        except QgsProcessingException as exc:
            return False, str(exc)
        except ValueError as exc:
            return False, (f"Ground classes: {exc}. Write the class numbers of the ground "
                           "separated by commas, for example 2.")
        mode = self.parameterAsEnum(parameters, self.MODE, context)
        if mode in (MODE_BOTH, MODE_CROSS):
            left = self.parameterAsDouble(parameters, self.LEFT, context)
            right = self.parameterAsDouble(parameters, self.RIGHT, context)
            if left + right <= 0:
                return False, ("The widths to the left and to the right of the axis are both "
                               "0: a cross-section needs a width on one side at least.")
        return True, ""

    def point_clouds(self, parameters, context, feedback=None) -> list:
        """The files to read: 'Point cloud' first, then the tiles, each once."""
        files = []
        if self._input_text(parameters, context):
            files.append(point_cloud_file(self, parameters, self.INPUT, context)[0])
        files += [tile_file(entry, context) for entry in self._tile_entries(parameters, context)]
        if not files:
            raise QgsProcessingException(self._NO_INPUT)
        unique, seen = [], set()
        for path in files:
            key = same_file_key(path)
            if key in seen:
                if feedback is not None:
                    feedback.pushInfo(f"{path.name} is given twice: it is used once.")
                continue
            seen.add(key)
            unique.append(path)
        return unique

    def prepareAlgorithm(self, parameters, context, feedback):  # noqa: N802
        """In the thread of the QGIS window, before the run: what will take
        the layers of a previous result out of the project so that its
        files can be replaced."""
        project = context.project()
        if project is not None:
            try:
                self._layers = _Layers(project)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            look = getattr(self, "_look_at_the_map", None)      # (the power line tool has no lines)
            if look is not None:
                look(parameters, context, project)
        return True

    def _look_at_the_map(self, parameters, context, project) -> None:
        """Whether the lines were drawn on the map with the button of the
        panel, and the CRS in which the map shows the point cloud: that of
        its layer (not valid when the layer has none: QGIS then shows the
        coordinates of the file as they are), None when no layer shows it."""
        from ..gui.line_draw_tool import DRAWN_PROPERTY
        self._drawn, self._shown = False, None
        try:
            lines = self.parameterAsVectorLayer(parameters, self.LINES, context)
            self._drawn = lines is not None and bool(lines.customProperty(DRAWN_PROPERTY))
            wanted = {same_file_key(path) for path in self.point_clouds(parameters, context)}
        except Exception:
            _LOG.debug("The lines and the point cloud are looked at by the run", exc_info=True)
            return
        for layer in project.mapLayers().values():
            if not isinstance(layer, QgsPointCloudLayer):
                continue
            try:
                if same_file_key(tile_file(layer, context)) in wanted:
                    self._shown = QgsCoordinateReferenceSystem(layer.crs())
                    return
            except QgsProcessingException:
                continue                                # (not a LAS / LAZ file of this computer)

    # ------------------------------------------------------------------
    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
        try:
            with tool_output_lock(output_folder, TOOL, "into this output folder", feedback):
                results = self._process(parameters, context, feedback, output_folder)
        except BaseException:
            # The previous results are still there: their layers come back.
            layers, self._layers = self._layers, None
            if layers is not None:
                layers.restore()
            raise
        layers, self._layers = self._layers, None
        if layers is not None:
            if self.parameterAsBoolean(parameters, self.LOAD, context):
                # The layers of the GeoPackage are loaded anew. A table or a
                # drawing the user had loaded comes back, on the new file.
                layers.removed = [state for state in layers.removed
                                  if not str(state.get("source") or "").split("|")[0]
                                  .lower().endswith(".gpkg")]
            layers.restore()
        return results

    def _engine(self, python, mode, job, work, feedback, share=(0.0, 100.0)):
        """Run the engine; returns its result. Raises QgsProcessingException
        with the engine's reason, or "Cancelled"."""
        from ..utils.tool_process import ToolCancelled, run_tool

        job_path = Path(work) / f"{mode}.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        state = {"result": None, "error": ""}

        def on_line(line):
            line = line.strip()
            if not line:
                return
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            if not isinstance(message, dict):
                feedback.pushConsoleInfo(line)
            elif "progress" in message:
                feedback.setProgress(share[0] + (share[1] - share[0])
                                     * float(message["progress"]) / 100.0)
            elif "info" in message:
                feedback.pushInfo(str(message["info"]))
            elif "warning" in message:
                feedback.pushWarning(str(message["warning"]))
            elif "error" in message:
                state["error"] = str(message["error"])
            elif "result" in message:
                state["result"] = message["result"]

        try:
            code = run_tool([python, str(self.engine_file), mode, str(job_path)], on_line,
                            feedback.isCanceled, cwd=str(work), warn=feedback.pushWarning)
        except ToolCancelled:
            raise QgsProcessingException("Cancelled: no output was written.") from None
        except FileNotFoundError as exc:
            raise QgsProcessingException(
                f"The tools environment could not be started ({exc}).") from exc
        if code != 0 or state["result"] is None:
            reason = state["error"] or f"the engine stopped with code {code}"
            raise QgsProcessingException(f"{reason}\nNo output was written.")
        return state["result"]

    def _cloud_crs(self, parameters, context, feedback, files):
        """The CRS of the coordinates of the files (invalid when none is known)."""
        declared = self.parameterAsCrs(parameters, self.CRS, context)
        declared_valid = declared is not None and declared.isValid()
        found = []
        for info in files:
            crs = las_header_crs(info)
            if crs.isValid():
                found.append((crs, Path(info["path"]).name))
        for crs, name in found[1:]:
            if crs != found[0][0]:
                raise QgsProcessingException(
                    f"{name} is in {_name(crs)} and {found[0][1]} in {_name(found[0][0])}. "
                    "Give tiles of one survey, in one CRS. Nothing was run.")
        if found:
            crs = found[0][0]
            if declared_valid and declared != crs:
                raise QgsProcessingException(
                    f"The point cloud is in {_name(crs)} (from its file header), but the CRS "
                    f"parameter says {_name(declared)}. Leave the CRS parameter empty: it is "
                    "only for a point cloud that has no CRS. If the file's CRS is wrong, write "
                    "the right one into the file first (Processing > Point cloud data "
                    "management > Assign projection).")
            feedback.pushInfo(f"Point cloud CRS: {_name(crs)} (from the file header).")
            return crs
        if declared_valid:
            feedback.pushInfo(f"The file has no CRS: using {_name(declared)} (from the CRS "
                              "parameter).")
            return declared
        return QgsCoordinateReferenceSystem()

    def _lines(self, parameters, context, feedback, cloud_crs, in_file=True):
        """[(name or None, single line in the coordinates of the point cloud)]
        of the line layer, and whether the lines were reprojected.
        ``in_file``: the CRS of the point cloud is written in its file."""
        source = self.parameterAsSource(parameters, self.LINES, context)
        if source is None:
            raise QgsProcessingException("The line layer could not be read.")
        line_crs = source.sourceCrs()
        transform = None
        densify = 0.0
        over_raw = False
        if self._drawn and not in_file:
            # A line drawn on the map lies where the map shows the point
            # cloud: in the CRS of its layer, or, without one, at the
            # coordinates of the file as they are.
            if self._shown is not None:
                over_raw = not self._shown.isValid()
                cloud_crs = self._shown if self._shown.isValid() else cloud_crs
            else:
                over_raw = not cloud_crs.isValid()
        if over_raw and self._shown is not None:
            feedback.pushInfo(
                "The line was drawn on the map, which shows this point cloud without a CRS, at "
                "the coordinates of its file: the coordinates of the line are used as they are.")
        elif over_raw:
            feedback.pushWarning(
                "The point cloud has no CRS, and the line was drawn on the map: its coordinates "
                "are used as they are. That is right when it was drawn over this point cloud.")
        elif cloud_crs.isValid() and line_crs.isValid() and line_crs != cloud_crs:
            transform = QgsCoordinateTransform(line_crs, cloud_crs, context.transformContext())
            if line_crs.isGeographic():
                densify = _DENSIFY_DEGREES
            else:
                densify = _DENSIFY_METRES * QgsUnitTypes.fromUnitToUnitFactor(
                    _METERS, line_crs.mapUnits())
            feedback.pushInfo(
                f"The lines are in {_name(line_crs)} and the point cloud in "
                f"{_name(cloud_crs)}: the lines are reprojected to the point cloud (the points "
                "are not moved).")
        elif cloud_crs.isValid() and not line_crs.isValid():
            feedback.pushWarning(
                "The line layer has no CRS: its coordinates are used as they are, assumed to "
                f"be in {_name(cloud_crs)} like the point cloud. Assign its CRS in QGIS if "
                "that is not the case.")
        elif not cloud_crs.isValid() and line_crs.isValid():
            raise QgsProcessingException(
                "The point cloud has no coordinate reference system, so the lines cannot be "
                "placed on it reliably. Set 'CRS of the point cloud' (advanced parameters) to "
                "the CRS its coordinates are in. Nothing was run.")
        elif not cloud_crs.isValid():
            feedback.pushWarning(
                "Neither the point cloud nor the line layer has a CRS: their coordinates are "
                "used as they are. The result is only right if both are in the same system.")
        field = self.parameterAsString(parameters, self.ID_FIELD, context)
        fields = source.fields()
        index = fields.lookupField(field) if field else -1
        if field and index < 0:
            raise QgsProcessingException(f"The line layer has no field '{field}'.")
        mode = self.parameterAsEnum(parameters, self.MODE, context)
        if index < 0 and mode == MODE_LINES and fields.lookupField(_PROFILE_FIELD) >= 0:
            # Section lines made by this tool (and edited since): their names.
            index = fields.lookupField(_PROFILE_FIELD)
            feedback.pushInfo(f"The lines are named by their field '{_PROFILE_FIELD}'.")
        found = []
        skipped = 0
        for feature in source.getFeatures(QgsFeatureRequest()):
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled: no output was written.")
            name = None
            if index >= 0:
                value = feature.attribute(index)
                try:
                    null = value is None or (hasattr(value, "isNull") and value.isNull())
                except Exception:
                    null = False
                name = None if null else str(value).strip() or None
            parts = single_lines(feature.geometry())
            if not parts:
                skipped += 1
                continue
            for number, part in enumerate(parts, start=1):
                if transform is not None:
                    part = straight(part)
                    if densify > 0:
                        part = part.densifyByDistance(densify)
                    try:
                        part.transform(transform)
                    except Exception as exc:
                        raise QgsProcessingException(
                            f"A line (feature {feature.id()}) could not be reprojected to the "
                            f"CRS of the point cloud ({exc}). Check the CRS of the line "
                            "layer.") from exc
                if part.length() <= 0:
                    skipped += 1
                    continue
                label = name if name is None or len(parts) == 1 else f"{name}-{number}"
                found.append((label, part))
        if skipped:
            feedback.pushWarning(f"{skipped} feature(s) of the line layer have no line (empty "
                                 "or of zero length) and are not used.")
        if not found:
            raise QgsProcessingException(NO_LINE)
        return found, transform is not None

    def _plan(self, parameters, context, lines, feet, feedback):
        """The profiles of the run, in the coordinates of the point cloud."""
        mode = self.parameterAsEnum(parameters, self.MODE, context)
        names = [name for name, _line in lines]
        given = [name for name in names if name]
        twice = sorted({name for name in given if given.count(name) > 1})
        if twice:
            raise QgsProcessingException(
                f"Several lines have the name '{twice[0]}'. Every line needs its own name: "
                "correct the field, or empty 'Field that names the lines' to number them. "
                "Nothing was run.")
        prefix = "S" if mode == MODE_LINES else "A"
        taken = set(given)
        named = []
        number = 0
        for name in names:
            if not name:
                number += 1
                while f"{prefix}{number}" in taken:
                    number += 1
                name = f"{prefix}{number}"
                taken.add(name)
            named.append(name)
        profiles = []
        if mode == MODE_LINES:
            for name, (_given, line) in zip(named, lines):
                path = vertices_of(straight(line))
                profiles.append({"id": name, "kind": "line", "axis": None, "station": None,
                                 "label": name, "path": path, "origin": 0.0, "base": None,
                                 "marks": [], "notes": []})
            return profiles
        interval = self.parameterAsDouble(parameters, self.INTERVAL, context)
        left = self.parameterAsDouble(parameters, self.LEFT, context)
        right = self.parameterAsDouble(parameters, self.RIGHT, context)
        start = self.parameterAsDouble(parameters, self.START_STATION, context)
        for name, (_given, line) in zip(named, lines):
            try:
                profiles.extend(plan_axis(
                    line, name, interval, left, right, start, feet,
                    long_profile=mode in (MODE_BOTH, MODE_LONG),
                    cross_sections=mode in (MODE_BOTH, MODE_CROSS)))
            except ValueError as exc:
                raise QgsProcessingException(f"Axis {name}: {exc}. Nothing was run.") from exc
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled: no output was written.")
        identifiers = [profile["id"] for profile in profiles]
        if len(set(identifiers)) != len(identifiers):
            repeated = next(name for name in identifiers if identifiers.count(name) > 1)
            raise QgsProcessingException(
                f"Two profiles would have the name '{repeated}'. Give the axes different "
                "names. Nothing was run.")
        return profiles

    @staticmethod
    def _over_the_cloud(profiles, files):
        """How many profiles have their box over the box of a file."""
        boxes = [info["bounds"] for info in files]
        count = 0
        for profile in profiles:
            xs = [vertex[0] for vertex in profile["path"]]
            ys = [vertex[1] for vertex in profile["path"]]
            if any(max(xs) >= box[0] and min(xs) <= box[3] and max(ys) >= box[1]
                   and min(ys) <= box[4] for box in boxes):
                count += 1
        return count

    def _process(self, parameters, context, feedback, output_folder):
        started = time.monotonic()
        sources = self.point_clouds(parameters, context, feedback)
        try:
            classes = profile_plan.parse_classes(
                self.parameterAsString(parameters, self.GROUND_CLASSES, context))
        except ValueError as exc:
            raise QgsProcessingException(
                f"Ground classes: {exc}. Write the class numbers of the ground separated by "
                "commas, for example 2.") from exc
        plan_only = self.parameterAsBoolean(parameters, self.PLAN_ONLY, context)
        mode = self.parameterAsEnum(parameters, self.MODE, context)
        python = prepare_tools(feedback, self._packages(), "the packages of the profile tool")
        if feedback.isCanceled():
            raise QgsProcessingException("Cancelled: no output was written.")

        from ..utils import las_units
        units_value, _units_label = UNITS[self.parameterAsEnum(parameters, self.UNITS, context)]
        with tempfile.TemporaryDirectory(prefix="alc_profiles_") as scratch:
            probe = self._engine(python, "probe", {"inputs": [str(path) for path in sources]},
                                 scratch, feedback, share=(0.0, 1.0))
        files = probe["files"]
        cloud_crs = self._cloud_crs(parameters, context, feedback, files)
        in_file = any(las_header_crs(info).isValid() for info in files)
        origin = "from the CRS parameter"
        if (not cloud_crs.isValid() and self._shown is not None and self._shown.isValid()
                and not self._shown.isGeographic()):
            cloud_crs, origin = self._shown, "from the CRS of its layer"
            feedback.pushWarning(
                f"The file has no CRS: the one of its layer in the project is used, "
                f"{_name(cloud_crs)}. If the coordinates are in another one, set 'CRS of the "
                "point cloud' (advanced parameters).")
        if cloud_crs.isValid() and cloud_crs.isGeographic():
            raise QgsProcessingException(
                f"The point cloud is in geographic coordinates ({_name(cloud_crs)}, degrees). "
                "An interval or a width in degrees has no length: reproject the point cloud "
                "to a projected CRS in metres or feet (Processing > Point cloud data "
                "management > Reproject), then run the tool again. Nothing was run.")
        epsg_units = {str(code): list(las_units.epsg_units(int(code)))
                      for info in files for code in info.get("epsg_codes") or []}
        crs_units = None
        try:
            units = cloud_units(files[0], units_value)
            if units_value is None and not units.detected and cloud_crs.isValid() and not in_file:
                # The file states none: those of the CRS that was given.
                units = units_of_crs(cloud_crs)
                if units is None:
                    raise ValueError(f"the unit of {_name(cloud_crs)} is not known")
                crs_units = [units.xy_to_m, units.z_to_m]
                feedback.pushInfo(
                    "The file does not state its units: lengths in "
                    f"{las_units.unit_plural(units.xy_to_m)}, heights in "
                    f"{las_units.unit_plural(units.z_unit_m)} ({origin}).")
        except ValueError as exc:
            raise QgsProcessingException(
                f"The units of the point cloud could not be read ({exc}). Choose them in "
                "'Units of the point cloud' (advanced parameters) and run again. Nothing was "
                "run.") from exc
        if units.angular:
            raise QgsProcessingException(
                f"{Path(files[0]['path']).name} is in geographic coordinates (degrees). An "
                "interval or a width in degrees has no length: reproject the point cloud to a "
                "projected CRS in metres or feet (Processing > Point cloud data management > "
                "Reproject), then run the tool again. Nothing was run.")
        # Stations are written the way of the unit: 1+050 in metres, 10+50 in feet.
        feet = abs(units.xy_to_m - 1.0) > 1e-9 and abs(units.xy_to_m - 0.3048) < 0.001
        output_folder = Path(output_folder)
        targets = [PREVIEW] if plan_only else list(DELIVERY)
        self._refuse_own_input(parameters, context, output_folder, targets)
        lines, _reprojected = self._lines(parameters, context, feedback, cloud_crs, in_file)
        profiles = self._plan(parameters, context, lines, feet, feedback)
        over = self._over_the_cloud(profiles, files)
        crosses = sum(1 for profile in profiles if profile["kind"] == "cross")
        feedback.pushInfo(
            f"{len(profiles)} profile(s) planned along {len(lines)} line(s)"
            + (f", {crosses} of them cross-sections" if crosses else "") + ".")
        if over == 0:
            raise QgsProcessingException(
                "None of the profiles lies over the point cloud: the lines and the point "
                "cloud do not overlap. Check that the lines are drawn on this point cloud and "
                "that both layers have the right CRS. Nothing was written.")
        noted = sum(1 for profile in profiles if profile["notes"])
        if noted:
            feedback.pushWarning(
                f"{noted} cross-section(s) cross a neighbour or stand at a sharp turn of the "
                "axis (see the field note of the section lines). On the inside of a tight "
                "bend, neighbouring sections overlap: shorten the width on that side or "
                "check these sections.")

        existed = output_folder.is_dir()
        try:
            output_folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise QgsProcessingException(
                f"The output folder {output_folder} cannot be written ({exc}). Choose another "
                "output folder. Nothing was written.") from exc
        name = file_stem(sources[0])
        if ".qgis-view" in name:
            name = name.split(".")[0]
        staging = None
        try:
            refuse_unwritable(output_folder)
            self._refuse_other_files(output_folder, targets)
            self._release(feedback, output_folder, targets)
            staging = new_folder(output_folder, ".profiles_staging_")
            if plan_only:
                counts = profile_outputs.write_geopackage(
                    staging / PREVIEW, self._wkt(cloud_crs), profiles, None,
                    cancelled=feedback.isCanceled)
                self._check_cancel(feedback)
                self._publish(staging, output_folder, [PREVIEW], [], feedback)
                feedback.pushInfo(f"Written: {output_folder / PREVIEW} "
                                  f"({counts['section_lines']} section lines, not computed).")
                if self.parameterAsBoolean(parameters, self.LOAD, context):
                    self._load(context, output_folder / PREVIEW, name, preview=True)
                feedback.setProgress(100)
                return {self.OUTPUT: str(output_folder),
                        self.GEOPACKAGE_FILE: str(output_folder / PREVIEW),
                        self.PROFILES: len(profiles), self.COMPLETE: 0, self.PARTIAL: 0,
                        self.EMPTY: 0}
            return self._deliver(parameters, context, feedback, python, sources, classes,
                                 units_value, epsg_units, crs_units, cloud_crs, profiles,
                                 staging, output_folder, name, mode, started)
        except profile_outputs.OutputError as exc:
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled: no output was written.") from None
            raise QgsProcessingException(
                f"A result file could not be written ({exc}). No output was written; the "
                "results of an earlier run are unchanged.") from exc
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            if not existed:
                # A folder this run made and left empty does not stay.
                try:
                    output_folder.rmdir()
                except OSError:
                    _LOG.debug("The output folder is kept (it holds files)", exc_info=True)

    def _refuse_own_input(self, parameters, context, output_folder, targets) -> None:
        """The lines must not come from a file this run replaces."""
        try:
            layer = self.parameterAsVectorLayer(parameters, self.LINES, context)
        except Exception:
            layer = None
        if layer is None:
            return
        source = (layer.source() or "").split("|")[0]
        if not source:
            return
        for name in targets:
            if same_file_key(source) == same_file_key(output_folder / name):
                raise QgsProcessingException(
                    f"The lines come from {name} in the output folder, which this run would "
                    "replace. Choose another output folder, or save the lines to another "
                    "file first (right-click the layer > Export > Save Features As). Nothing "
                    "was run.")

    @staticmethod
    def _packages():
        from ..utils import tools_env
        return tuple(tools_env.BASE_PACKAGES) + PACKAGES

    @staticmethod
    def _wkt(crs) -> str:
        if not crs.isValid():
            return ""
        try:
            return crs.toWkt(_Qgis.CrsWktVariant.Wkt2_2019)
        except AttributeError:
            return crs.toWkt(QgsCoordinateReferenceSystem.WKT2_2019)

    @staticmethod
    def _check_cancel(feedback):
        if feedback.isCanceled():
            raise QgsProcessingException("Cancelled: no output was written.")

    @staticmethod
    def _own_files(output_folder) -> set:
        """The files of the output folder that this tool made, as its record lists them. (The
        preview has a name of its own and no record.)"""
        try:
            record = json.loads((Path(output_folder) / RECORD).read_text(encoding="utf-8"))
            listed = record.get("files") if record.get("tool") == TOOL else None
        except (OSError, ValueError, AttributeError):
            listed = None
        return {str(name) for name in listed} | {RECORD, PREVIEW} if isinstance(listed, list) else {PREVIEW}

    def _refuse_other_files(self, output_folder, names) -> None:
        """Files with the names of this tool's results that it did not make are never
        replaced."""
        own = self._own_files(output_folder)
        there = [name for name in names if name not in own and (output_folder / name).exists()]
        if there:
            raise QgsProcessingException(
                "The output folder holds files with the names of this tool's results that it did "
                f"not make: {', '.join(there)}. Choose another output folder, so that they are not "
                "replaced. Nothing was run.")

    def _release(self, feedback, output_folder, names) -> None:
        """Take the layers of the previous results out of the project, and
        refuse when a file to replace is open in a program."""
        paths = [output_folder / name for name in names]
        if self._layers is not None:
            count = self._layers.release(paths)
            if count:
                limit = time.monotonic() + 10.0
                while time.monotonic() < limit and not all(replaceable(p) for p in paths):
                    if feedback.isCanceled():
                        break
                    time.sleep(0.1)
                feedback.pushInfo(
                    f"{count} layer(s) of the previous results in {output_folder} were taken "
                    "out of the project so that their files can be replaced. They come back "
                    "with the new results, or as they were if the run does not finish.")
        locked = [path.name for path in paths if not replaceable(path)]
        if locked:
            raise QgsProcessingException(
                "These results of a previous run are open in a program and cannot be "
                f"replaced: {', '.join(locked)}. Close them (in QGIS, a spreadsheet or a CAD "
                "program), or choose another output folder, then run again. Nothing was run.")

    @staticmethod
    def _publish(staging, output_folder, written, stale, feedback) -> None:
        """Move the files of ``written`` from the staging folder into the
        output folder, and remove the files of ``stale`` (results of an
        earlier run that this run does not make). All or nothing: when a
        file cannot be moved, what was there before is put back."""
        backup = new_folder(output_folder, ".previous_")
        moved_old, moved_new = [], []
        try:
            try:
                for name in list(written) + list(stale):
                    if (output_folder / name).exists():
                        os.replace(output_folder / name, backup / name)
                        moved_old.append(name)
                for name in written:
                    os.replace(staging / name, output_folder / name)
                    moved_new.append(name)
            except OSError as exc:
                for name in moved_new:
                    try:
                        os.replace(output_folder / name, staging / name)
                    except OSError:
                        _LOG.warning("A new result could not be taken back: %s", name)
                kept = []
                for name in moved_old:
                    try:
                        os.replace(backup / name, output_folder / name)
                    except OSError:
                        kept.append(name)
                if kept:
                    # The only copy left: the backup folder is not removed.
                    backup = None
                    raise QgsProcessingException(
                        f"The results could not be put in place ({exc}), and "
                        f"{', '.join(kept)} of the previous run could not be put back: they "
                        f"are in a folder whose name starts with .previous_ in "
                        f"{output_folder}. Move them back by hand.") from exc
                raise QgsProcessingException(
                    f"The results could not be put in place ({exc}): a file of the output "
                    "folder is in use. Close the program that holds it and run again. The "
                    "results of the previous run are unchanged.") from exc
        finally:
            if backup is not None:
                for name in moved_old:
                    try:
                        (backup / name).chmod(0o666)            # a read-only file cannot be removed on Windows
                    except OSError:
                        _LOG.debug("Ignored non-fatal error", exc_info=True)
                shutil.rmtree(backup, ignore_errors=True)
        removed = [name for name in stale if name in moved_old]
        if removed:
            feedback.pushInfo("Removed from the output folder, as this run does not make "
                              f"them: {', '.join(removed)} (of an earlier run).")

    def _deliver(self, parameters, context, feedback, python, sources, classes, units_value,
                 epsg_units, crs_units, cloud_crs, profiles, staging, output_folder, name,
                 mode, started):
        write_csv = self.parameterAsBoolean(parameters, self.WRITE_CSV, context)
        write_dxf = self.parameterAsBoolean(parameters, self.WRITE_DXF, context)
        write_3d = self.parameterAsBoolean(parameters, self.WRITE_DXF_3D, context)
        tolerance = self.parameterAsDouble(parameters, self.TOLERANCE, context)
        max_points = self.parameterAsInt(parameters, self.MAX_POINTS, context)
        max_edge = self.parameterAsDouble(parameters, self.MAX_EDGE, context)
        max_circle = self.parameterAsDouble(parameters, self.MAX_CIRCLE, context)
        table_step = self.parameterAsDouble(parameters, self.TABLE_STEP, context)
        spacing = self.parameterAsDouble(parameters, self.GROUND_SPACING, context)
        job = {
            "inputs": [str(path) for path in sources], "work": str(staging),
            "ground_classes": classes, "max_edge": max_edge if max_edge > 0 else None,
            "max_circle": max_circle if max_circle > 0 else None,
            "ground_spacing": spacing,
            "tolerance": tolerance, "max_points": max_points, "table_step": table_step,
            "write_csv": write_csv, "units": units_value, "epsg_units": epsg_units,
            "crs_units": crs_units,
            "profiles": [{key: profile[key] for key in
                          ("id", "kind", "axis", "station", "label", "path", "origin", "base",
                           "marks")} for profile in profiles],
        }
        feedback.pushInfo(f"Reading the ground points (classes "
                          f"{', '.join(str(value) for value in classes)}) along the profiles...")
        with tempfile.TemporaryDirectory(prefix="alc_profiles_") as scratch:
            summary = self._engine(python, "run", job, scratch, feedback, share=(1.0, 90.0))
        self._check_cancel(feedback)
        units = summary["units"]
        xy_unit = float(units["xy_to_m"])
        self._say_units(feedback, units, summary)
        if summary["files_skipped"]:
            feedback.pushInfo(f"Not read, as no profile comes near them: "
                              f"{', '.join(summary['files_skipped'])}.")
        if summary["withheld_ground_points"]:
            feedback.pushInfo(f"{summary['withheld_ground_points']:,} ground points flagged "
                              "'withheld' in the file were not used.")
        if summary["complete"] + summary["partial"] == 0:
            raise QgsProcessingException(self._no_ground_text(summary, classes))
        density = float(summary["ground_density_per_m2"])
        if spacing <= 0 and density > DENSE_GROUND_PER_M2:
            feedback.pushWarning(
                f"The ground along the profiles is very dense ({density:,.0f} points per "
                "square metre). Every point is used, so the lines also follow the measurement "
                "noise of single points and need more points. For smoother lines, set 'Thin "
                f"dense ground' (advanced parameters) to {0.05 / xy_unit:.2f} "
                f"({'5 cm' if xy_unit == 1.0 else '5 cm in the units of the file'}) and run "
                "again.")

        sections = staging / "sections.jsonl"

        def results():
            with open(sections, encoding="utf-8") as handle:
                for text in handle:
                    yield json.loads(text)

        written = [GEOPACKAGE]
        counts = profile_outputs.write_geopackage(
            staging / GEOPACKAGE, self._wkt(cloud_crs), profiles, results(), max_points,
            cancelled=feedback.isCanceled, decimals=int(summary["decimals"]["xy"]))
        read_back = profile_outputs.geopackage_counts(staging / GEOPACKAGE)
        if any(read_back.get(layer, 0) != number for layer, number in counts.items() if number):
            raise profile_outputs.OutputError(f"{GEOPACKAGE} does not read back as written")
        feedback.setProgress(93)
        self._check_cancel(feedback)
        if write_csv:
            written.append(POINTS_CSV)
            if summary["csv"]["table"]:
                written.append(TABLE_CSV)
        placements = []
        scales = {}
        xy_to_m = float(units["xy_to_m"])
        insunits = (profile_outputs.INSUNITS_METRES if abs(xy_to_m - 1.0) < 1e-9
                    else profile_outputs.INSUNITS_FEET if abs(xy_to_m - 0.3048) < 0.001
                    else profile_outputs.INSUNITS_NONE)
        if write_dxf:
            factor = float(units["z_to_m"]) / xy_to_m
            cross = profile_drawing.Scales(
                self.parameterAsDouble(parameters, self.SCALE_CROSS, context),
                self.parameterAsDouble(parameters, self.SCALE_CROSS_HEIGHTS, context),
                xy_to_m, factor)
            long = profile_drawing.Scales(
                self.parameterAsDouble(parameters, self.SCALE_LONG, context),
                self.parameterAsDouble(parameters, self.SCALE_LONG_HEIGHTS, context),
                xy_to_m, factor)
            scales = {"cross_sections": [cross.lengths, cross.heights],
                      "long_profiles_and_lines": [long.lengths, long.heights]}
            note = (f"{name}. Lengths in {units['xy']}, heights in {units['z']}. "
                    + (f"Cross-sections 1:{cross.lengths:g} (heights 1:{cross.heights:g}). "
                       if mode in (MODE_BOTH, MODE_CROSS) else "")
                    + (f"Long profiles 1:{long.lengths:g} (heights 1:{long.heights:g})."
                       if mode != MODE_CROSS else ""))
            sheet, placements = profile_drawing.layout(list(results()), cross, long, note=note)
            expected = profile_outputs.write_dxf(staging / DRAWING, sheet.lines, sheet.texts,
                                                 insunits, cancelled=feedback.isCanceled)
            if profile_outputs.dxf_entities(staging / DRAWING) != expected:
                raise profile_outputs.OutputError(f"{DRAWING} does not read back as written")
            written.append(DRAWING)
        feedback.setProgress(96)
        self._check_cancel(feedback)
        if write_3d:
            lines, texts = profile_outputs.world_drawing(profiles, results(), 1.0 / xy_to_m)
            expected = profile_outputs.write_dxf(staging / DRAWING_3D, lines, texts, insunits,
                                                 cancelled=feedback.isCanceled)
            if profile_outputs.dxf_entities(staging / DRAWING_3D) != expected:
                raise profile_outputs.OutputError(f"{DRAWING_3D} does not read back as written")
            written.append(DRAWING_3D)
        feedback.setProgress(98)
        record = {
            "tool": TOOL, "plugin": PLUGIN_NAME, "version": PLUGIN_VERSION,
            "inputs": [path.name for path in sources],
            "crs": cloud_crs.authid() or cloud_crs.description() or None,
            "what_the_lines_are": MODES[mode],
            "settings": {
                "interval": self.parameterAsDouble(parameters, self.INTERVAL, context),
                "width_left": self.parameterAsDouble(parameters, self.LEFT, context),
                "width_right": self.parameterAsDouble(parameters, self.RIGHT, context),
                "station_at_start": self.parameterAsDouble(parameters, self.START_STATION,
                                                           context),
                "ground_classes": classes, "vertical_tolerance": tolerance,
                "most_points_per_cross_section": max_points,
                "longest_triangle_side": summary["max_edge"],
                "largest_circle_radius_of_a_triangle": summary["max_circle"],
                "ground_point_per_cell_of": spacing, "table_step": table_step},
            "sides": "left of the axis negative, right positive, looking to increasing stations",
            "units": units, "counts": {key: summary[key] for key in (
                "profiles", "complete", "partial", "empty", "vertices", "source_vertices",
                "over_limit", "ground_points", "ground_points_loaded", "points_read")},
            "ground_points_per_square_metre": round(density, 1),
            "largest_distance_between_delivered_and_full_line": summary["largest_deviation"],
            "length_of_profiles": summary["profile_length"],
            "length_without_ground": summary["gap_length"],
            "classes_of_the_points_along_the_profiles": summary["corridor_classes"],
            "files": written + [RECORD],
            "drawing": {
                "scales": scales,
                "rule": "x = x0 + distance along the profile; y = y0 + (height - "
                        "reference_level) * scale of lengths / scale of heights",
                "profiles": placements},
            "seconds": round(time.monotonic() - started, 1),
        }
        (staging / RECORD).write_text(json.dumps(record, indent=1), encoding="utf-8")
        written.append(RECORD)
        try:
            sections.unlink()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._check_cancel(feedback)
        own = self._own_files(output_folder)
        stale = [name for name in DELIVERY if name not in written and name in own]
        self._publish(staging, output_folder, written, stale, feedback)
        self._say_result(feedback, summary, tolerance, max_points)
        feedback.pushInfo(f"Written in {output_folder}: {', '.join(written)}.")
        if self.parameterAsBoolean(parameters, self.LOAD, context):
            self._load(context, output_folder / GEOPACKAGE, name)
        feedback.setProgress(100)
        return {self.OUTPUT: str(output_folder),
                self.GEOPACKAGE_FILE: str(output_folder / GEOPACKAGE),
                self.PROFILES: int(summary["profiles"]), self.COMPLETE: int(summary["complete"]),
                self.PARTIAL: int(summary["partial"]), self.EMPTY: int(summary["empty"])}

    # ------------------------------------------------------------------
    @staticmethod
    def _say_units(feedback, units, summary) -> None:
        feedback.pushInfo(
            f"Units of the point cloud: lengths in {units['xy']}, heights in {units['z']} "
            f"({units['source']}). Longest triangle side: {summary['max_edge']:.3f}. "
            f"Largest circle of a triangle: radius {summary['max_circle']:.3f}.")
        if units.get("conflict"):
            feedback.pushWarning(f"Units of the point cloud: {units['conflict']}")
        if not units.get("detected"):
            feedback.pushWarning(
                "The point cloud does not state its units: metres are assumed. If its "
                "coordinates are in feet, set 'Units of the point cloud' (advanced "
                "parameters) and run again: the longest triangle side (2 m) and the labels "
                "depend on it.")
        if abs(float(units["xy_to_m"]) - abs(float(units["z_to_m"]))) > 1e-9:
            feedback.pushWarning(
                f"The lengths of this point cloud are in {units['xy']} and its heights in "
                f"{units['z']}. The tables keep both as they are in the file; the drawing "
                "converts the heights so that slopes are true before the scale of the "
                "heights is applied.")
        if float(units["z_to_m"]) < 0:
            feedback.pushWarning(
                "The heights of this point cloud are depths (its vertical axis points "
                "down). The tables keep them as they are in the file; the drawing shows "
                "deeper points lower.")

    @staticmethod
    def _no_ground_text(summary, classes) -> str:
        wanted = ", ".join(str(value) for value in classes)
        present = summary.get("corridor_classes") or {}
        if not present:
            return ("No point of the point cloud lies along the profiles: the lines and the "
                    "points do not overlap. Check that the lines are drawn on this point "
                    "cloud and that both have the right CRS. Nothing was written.")
        listed = ", ".join(f"{code} ({int(number):,} points)" for code, number in
                           sorted(present.items(), key=lambda item: int(item[0])))
        if int(summary.get("ground_points") or 0) == 0:
            return (f"No point of class {wanted} lies along the profiles, so there is no "
                    f"ground to draw. Classes found there: {listed}. Classify the point "
                    "cloud first (the classifiers of this plugin give class 2 to the ground), "
                    "or set 'Ground classes' to the class that holds the ground. Nothing was "
                    "written.")
        return (f"The points of class {wanted} along the profiles are too far apart to carry "
                f"a line: no triangle has all its sides under {summary['max_edge']:.2f} and "
                f"a circle of radius {summary['max_circle']:.2f} at most. Raise 'Longest "
                "triangle side' (advanced parameters) for sparse ground, or check 'Ground "
                "classes'. Nothing was written.")

    @staticmethod
    def _say_result(feedback, summary, tolerance, max_points) -> None:
        total = int(summary["profiles"])
        feedback.pushInfo(
            f"{total} profile(s): {summary['complete']} complete, {summary['partial']} with "
            f"ground missing on part of their length, {summary['empty']} without ground. "
            f"{summary['vertices']:,} points delivered of {summary['source_vertices']:,} on "
            f"the full lines (largest distance between the two: "
            f"{summary['largest_deviation']:.3f}).")
        if summary["partial"] or summary["empty"]:
            share = 100.0 * summary["gap_length"] / max(summary["profile_length"], 1e-9)
            feedback.pushWarning(
                f"Ground is missing on {summary['partial'] + summary['empty']} of {total} "
                f"profile(s), {share:.1f} % of their length in all ({summary['partial']} in "
                f"part, {summary['empty']} entirely). The lines stop there and nothing is "
                "drawn across: see the status of the section lines and the gaps layer.")
        if summary["over_limit"]:
            feedback.pushWarning(
                f"{summary['over_limit']} cross-section(s) need more than {max_points} points to "
                f"stay within {tolerance:g} of the terrain. They keep all their points and "
                "say so in the field note of the section lines. Raise the tolerance or the "
                "limit to have fewer points.")

    def _load(self, context, geopackage, name, preview=False) -> None:
        project = context.project()
        if project is None:
            return
        present = set(geopackage_layers(geopackage))
        group = f"{name}: profiles"

        def add(layer, title, kind, order):
            if layer not in present:
                return
            details = QgsProcessingContext.LayerDetails(title, project, self.GEOPACKAGE_FILE)
            details.setPostProcessor(_Style(kind))
            force_layer_name(details)
            place_in_group(details, group, order)
            context.addLayerToLoadOnCompletion(f"{geopackage}|layername={layer}", details)

        if preview:
            add("section_lines", f"{name}: section lines (preview)", "sections", 1)
            return
        add("section_lines", f"{name}: section lines", "sections", 1)
        add("terrain_lines", f"{name}: terrain lines", "terrain", 2)
        add("gaps", f"{name}: gaps (no ground)", "gaps", 3)
