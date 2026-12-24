"""Processing algorithm: conductors of overhead lines and what is close to them.

``aeriallidar:powerlineclearance`` finds the conductors, supports and spans
of a classified point cloud, measures the distance from the vegetation, the
buildings and the ground to the curve of every conductor, and delivers the
places closer than the distances of the user, with the quality of each fit.

This file is the QGIS side: parameters, units, CRS, classification of a
file without wire class, writing and loading of the results. The work is
done by tools/powerline_worker.py in the plugin's tools environment. The
review panel (gui/line_review.py) opens the same results, and runs this
algorithm again with REVIEW to measure with the corrected conductors.
"""
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

from qgis.core import (
    QgsCategorizedSymbolRenderer,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingOutputFile,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsRendererCategory,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)

from ..config import PLUGIN_NAME, PLUGIN_VERSION
from ..utils import powerline_outputs as outputs
from ..utils import powerline_report
from ..utils import profile_plan
from ..utils.compat import scoped_enum
from ..utils.powerline_review import ASIDE, Review, ReviewError, corrected, digest, kept_folder
from ..utils.profile_outputs import (
    INSUNITS_FEET, INSUNITS_METRES, INSUNITS_NONE, OutputError, geopackage_counts,
)
from .footprints_algorithm import file_stem
from .profiles_algorithm import (
    _FILE, _FLAG_ADVANCED, _NUMBER_DOUBLE, _POINT_CLOUD, UNITS, ProfilesAlgorithm, _name,
    cloud_units,
)
from .tool_common import (
    POINT_CLOUD_FILTER, force_layer_name, geopackage_layers, place_in_group, prepare_tools,
    tool_output_lock,
)

_LOG = logging.getLogger(__name__)
_FOLDER = scoped_enum(QgsProcessingParameterFile, "Behavior", "Folder")

ENGINE = Path(__file__).resolve().parent.parent / "tools" / "powerline_worker.py"
TOOL = "Power line clearance"
PACKAGES = (("scipy", "scipy>=1.10"),)

GEOPACKAGE = "powerlines.gpkg"
SPANS_CSV = "spans.csv"
PLACES_CSV = "close_places.csv"
REPORT = "report.html"
DRAWING = "powerlines_3d.dxf"
NEAR_POINTS = "near_points.laz"
STATE = "powerline_state.json"
POINTS = "powerline_points.npz"
RECORD = "run.json"
DELIVERY = (GEOPACKAGE, REPORT, SPANS_CSV, PLACES_CSV, DRAWING, NEAR_POINTS, STATE, POINTS, RECORD)

CLASSIFY_AUTO, CLASSIFY_NEVER, CLASSIFY_FIRST = range(3)
CLASSIFY = ("Automatic: classify first with the Power lines classifier if the file has no wire class",
            "Use the classes of the file",
            "Classify first with the Power lines classifier")
DISTANCE_UNITS = (("m", "Metres", 1.0), ("ft", "Feet", 0.3048))
START_NEAR, START_FAR = 3.0, 5.0
NOT_A_RULE = (
    "The distances used, {near:g} and {far:g} {unit}{also}, are the starting values of this tool. They "
    "are not a rule of any operator or country: set 'Closest distance' and 'Second distance' to "
    "the ones that apply to your line.")
AS_SURVEYED = (
    "Distances are measured to the conductors as they hung when the point cloud was recorded. "
    "Other temperatures, loads, ice and wind are not modelled, and the real distances can be "
    "smaller. This is a screening result, not evidence that a rule is met.")

# Red, yellow, blue and grey, on the plugin's ink.
_INK, _RED, _YELLOW, _BLUE, _GREY = "55,65,81,255", "200,30,30,255", "240,200,20,255", "26,115,232,255", "150,155,165,255"
_KEPT = []


def update_parameters(folder) -> dict:
    """The parameters that measure the result in ``folder`` again, with the
    conductors checked there and the settings of its run."""
    folder = Path(folder)
    out = {}
    try:
        out = dict(json.loads((folder / RECORD).read_text(encoding="utf-8")).get("parameters") or {})
    except (OSError, ValueError):
        _LOG.debug("No record of the settings of this result", exc_info=True)
    if not out.get(PowerLineClearanceAlgorithm.CRS):
        out[PowerLineClearanceAlgorithm.CRS] = None
    out.update({PowerLineClearanceAlgorithm.INPUT: None, PowerLineClearanceAlgorithm.TILES: [],
                PowerLineClearanceAlgorithm.REVIEW: str(folder), PowerLineClearanceAlgorithm.OUTPUT: str(folder),
                PowerLineClearanceAlgorithm.CLASSIFY: CLASSIFY_NEVER})
    return out


def as_first_measured(parameters, folder) -> dict:
    """``parameters`` with the units and the CRS that were chosen by hand for
    the result in ``folder``, unless others are given now."""
    try:
        first = json.loads((Path(folder) / RECORD).read_text(encoding="utf-8")).get("parameters") or {}
    except (OSError, ValueError):
        return parameters
    out = dict(parameters)
    if not out.get(PowerLineClearanceAlgorithm.UNITS) and first.get(PowerLineClearanceAlgorithm.UNITS):
        out[PowerLineClearanceAlgorithm.UNITS] = first[PowerLineClearanceAlgorithm.UNITS]
    if not out.get(PowerLineClearanceAlgorithm.CRS) and first.get(PowerLineClearanceAlgorithm.CRS):
        out[PowerLineClearanceAlgorithm.CRS] = first[PowerLineClearanceAlgorithm.CRS]
    return out


def same_folder(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def result_unit(folder) -> str:
    """"m" or "ft": the unit the tables of a result are in."""
    try:
        record = json.loads((Path(folder) / RECORD).read_text(encoding="utf-8"))
        return "ft" if record.get("unit") == "feet" else "m"
    except (OSError, ValueError):
        return "m"


def starting_values(job, shown) -> bool:
    """Whether the numbers of the form were left as they are, in either
    unit. ``shown``: units of the form per metre."""
    return abs(job["near"] * shown - START_NEAR) < 1e-6 and abs(job["far"] * shown - START_FAR) < 1e-6


class _Style(QgsProcessingLayerPostProcessorInterface):
    """The look of each result layer."""

    def __init__(self, kind, near="", far=""):
        super().__init__()
        self.kind, self.near, self.far = kind, near, far
        del _KEPT[:-48]
        _KEPT.append(self)

    def _by(self, layer, field, entries, symbol):
        layer.setRenderer(QgsCategorizedSymbolRenderer(field, [
            QgsRendererCategory(value, symbol(options), label) for value, label, options in entries]))

    @staticmethod
    def _labels(layer, expression, along=False):
        settings = QgsPalLayerSettings()
        settings.fieldName = expression
        settings.isExpression = True
        name = "Line" if along else "AroundPoint"
        try:
            from qgis.core import Qgis
            settings.placement = getattr(Qgis.LabelPlacement, name)
        except AttributeError:
            settings.placement = scoped_enum(QgsPalLayerSettings, "Placement", name)
        layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
        layer.setLabelsEnabled(True)

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        if not isinstance(layer, QgsVectorLayer):
            return
        try:
            line, marker, fill = (QgsLineSymbol.createSimple, QgsMarkerSymbol.createSimple,
                                  QgsFillSymbol.createSimple)
            if self.kind == "spans":
                self._by(layer, "status", (
                    ("measured", "Measured", {"line_color": _INK, "line_width": "0.3", "line_style": "dash"}),
                    ("partly measured", "Partly measured (the cable goes on unseen)",
                     {"line_color": _BLUE, "line_width": "0.5", "line_style": "dash"}),
                    ("to check", "To check", {"line_color": _RED, "line_width": "0.5", "line_style": "dash"}),
                    ("not assessed", "Not assessed", {"line_color": _GREY, "line_width": "0.8"})), line)
                self._labels(layer, '"span"', along=True)
            elif self.kind == "conductors":
                self._by(layer, "status", (
                    ("ok", "Fitted", {"line_color": _INK, "line_width": "0.3"}),
                    ("approved", "Approved", {"line_color": _BLUE, "line_width": "0.3"}),
                    ("to check", "To check", {"line_color": _RED, "line_width": "0.5"}),
                    ("rejected", "Rejected (not measured)",
                     {"line_color": _GREY, "line_width": "0.3", "line_style": "dot"})), line)
            elif self.kind == "supports":
                self._by(layer, "source", (
                    ("pole class", "From the pole class",
                     {"name": "triangle", "color": _INK, "outline_style": "no", "size": "3"}),
                    ("conductors", "From the conductors",
                     {"name": "triangle", "color": "255,255,255,255", "outline_color": _INK, "size": "3"})), marker)
                self._labels(layer, '"support"')
            elif self.kind == "places":
                self._by(layer, "level", (
                    (1, f"Closer than {self.near}", {"color": "200,30,30,110", "outline_color": _RED,
                                                     "outline_width": "0.4"}),
                    (2, f"Closer than {self.far}", {"color": "240,200,20,110", "outline_color": "170,140,0,255",
                                                    "outline_width": "0.4"}),
                    (3, "Ground lower than asked for", {"color": "125,106,85,90", "outline_color": "125,106,85,255",
                                                        "outline_width": "0.4"})), fill)
                self._labels(layer, 'format_number("distance", 1) || \' \' || "unit"')
            elif self.kind == "distances":
                self._by(layer, "level", (
                    (1, f"Closer than {self.near}", {"line_color": _RED, "line_width": "0.6"}),
                    (2, f"Closer than {self.far}", {"line_color": "170,140,0,255", "line_width": "0.6"}),
                    (3, "Ground lower than asked for", {"line_color": "125,106,85,255", "line_width": "0.4"})), line)
            elif self.kind == "trees":
                # 3 m on the ground, so that a forest does not cover a small-scale map.
                layer.setRenderer(QgsSingleSymbolRenderer(marker(
                    {"name": "circle", "color": "255,255,255,0", "outline_color": "18,129,58,255",
                     "outline_width": "0.3", "size": "3", "size_unit": "RenderMetersInMapUnits"})))
            layer.triggerRepaint()
        except Exception:
            _LOG.debug("The style of a result layer could not be set", exc_info=True)


class PowerLineClearanceAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    TILES = "TILES"
    NEAR = "NEAR"
    FAR = "FAR"
    DISTANCE_UNIT = "DISTANCE_UNIT"
    TREES = "TREES"
    OUTPUT = "OUTPUT"
    LOAD = "LOAD_RESULTS"
    CLASSIFY = "CLASSIFICATION"
    WIRE_CLASSES = "WIRE_CLASSES"
    POLE_CLASSES = "POLE_CLASSES"
    VEGETATION_CLASSES = "VEGETATION_CLASSES"
    BUILDING_CLASSES = "BUILDING_CLASSES"
    GROUND_CLASSES = "GROUND_CLASSES"
    OTHER_CLASSES = "OTHER_CLASSES"
    GROUND_LIMIT = "GROUND_LIMIT"
    SEARCH = "SEARCH"
    TREE_MARGIN = "TREE_MARGIN"
    EXTRA_SAG = "EXTRA_SAG"
    SWING = "SWING"
    PLACE_LENGTH = "PLACE_LENGTH"
    WRITE_REPORT = "WRITE_REPORT"
    SURVEY_NOTE = "SURVEY_NOTE"
    WRITE_POINTS = "WRITE_POINTS"
    WRITE_DXF = "WRITE_DXF"
    REVIEW = "REVIEW"
    UNITS = "UNITS"
    CRS = "CRS"
    GEOPACKAGE_FILE = "GEOPACKAGE"
    SPANS = "SPANS"
    CONDUCTORS = "CONDUCTORS"
    PLACES = "PLACES"
    NEARER = "PLACES_NEARER"
    TO_CHECK = "TO_CHECK"

    # What this tool shares with the profile tool: the list of tiles, the
    # CRS of the files, and results that replace those of an earlier run
    # together or not at all.
    _NO_INPUT = ProfilesAlgorithm._NO_INPUT
    _tile_entries = ProfilesAlgorithm._tile_entries
    _input_text = ProfilesAlgorithm._input_text
    point_clouds = ProfilesAlgorithm.point_clouds
    prepareAlgorithm = ProfilesAlgorithm.prepareAlgorithm  # noqa: N815
    _cloud_crs = ProfilesAlgorithm._cloud_crs
    _wkt = staticmethod(ProfilesAlgorithm._wkt)
    _check_cancel = staticmethod(ProfilesAlgorithm._check_cancel)
    _release = ProfilesAlgorithm._release
    _publish = staticmethod(ProfilesAlgorithm._publish)
    _engine = ProfilesAlgorithm._engine
    engine_file = ENGINE

    CLASS_PARAMETERS = (
        ("wire", WIRE_CLASSES, "Wire classes (conductors)", "14"),
        ("pole", POLE_CLASSES, "Pole and tower classes", "15"),
        ("vegetation", VEGETATION_CLASSES, "Vegetation classes", "3, 4, 5"),
        ("building", BUILDING_CLASSES, "Building classes", "6"),
        ("ground", GROUND_CLASSES, "Ground classes", "2"),
        ("other", OTHER_CLASSES, "Other objects to measure (class numbers, empty: none)", ""),
    )

    def __init__(self):
        super().__init__()
        self._layers = None

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "powerlineclearance"

    def displayName(self) -> str:  # noqa: N802
        return TOOL

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("powerlines")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("powerlines")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Finds the conductors, supports and spans of overhead lines in a classified point "
                "cloud and measures how close trees, buildings and the ground are to them.")

    def shortHelpString(self) -> str:  # noqa: N802
        return (
            "<p>Turns the wire points of a classified LAS / LAZ point cloud into conductors (one 3D "
            "line per cable and span), finds the supports and the spans, and measures the distance "
            "from the vegetation, the buildings and the ground to the curve of every conductor. Every span has "
            "distances of its own: a tree at a support, or between two lines, is listed for each span it is close to. "
            "It runs on the processor; the point cloud is never modified.</p>"
            f"<p><b>What the result means.</b> {AS_SURVEYED}</p>"
            "<p><b>Distances.</b> <i>Closest distance</i> and <i>Second distance</i> make the two "
            "levels of the result. They start at 3 m and 5 m, which is not a rule of anyone: type "
            "the ones of your operator, for the voltage and the type of your line. Rules differ in "
            "what they include: some distances are flashover minimums and are far too small for "
            "trimming, some already contain the sag and the swing of the cable and others ask to "
            "add them.</p>"
            "<p><b>Classes.</b> The file needs a wire class; pole, vegetation, building and ground "
            "classes make the result complete. A file without wire points is classified first with "
            "the Power lines classifier of this plugin, when it is unlocked on this computer. The "
            "class numbers are in the advanced parameters.</p>"
            "<p><b>Conductors.</b> Each is a catenary fitted to its points, in a plane that may "
            "lean with the wind. Cables of a stack or a bundle are separated when the points show "
            "a gap between them. A conductor says how good it is: scatter of its points, share of "
            "its length with points, longest gap, uncertainty of its height. One that needs a look "
            "is marked <i>to check</i>, with the reason. Supports come from the pole class, and "
            "where there is none from the places where the cables change spans.</p>"
            "<p><b>Check the conductors.</b> The button <i>Check conductors</i> of the panel opens "
            "the result span by span, in profile and in cross-section. There you approve or reject "
            "a conductor, move its attachments, fit it again without the points that do not belong "
            "to it, or draw a missing one with three clicks, then measure again.</p>"
            "<p><b>Status of a span.</b> <i>Measured</i>: conductors and ground were seen. <i>Partly "
            "measured</i>: the cables stop inside the point cloud, or one is drawn over a part of the span only; "
            "what is close to the rest was not measured. <i>To "
            "check</i>: a conductor needs a look, one may be missing (the span next to it has more, or "
            "wire points are left over), or the ground is missing under a part of it. "
            "<i>Not assessed</i>: too little was seen. An empty result on such a span says "
            "nothing.</p>"
            "<p><b>Trees that could reach the line.</b> Every treetop is taken with its foot on the "
            "ground below it. It is listed when its height, plus the margin you give, is at least "
            "the distance from its foot to the conductor (feet up to 60 m from a line are looked at). This "
            "is geometry only: it says nothing "
            "about the health or the lean of a tree.</p>"
            "<p><b>Assumed positions</b> (advanced). An extra sag at mid-span and a swing to both "
            "sides can be typed in. Distances and heights are then the smallest over the surveyed position "
            "and all positions up to the assumed ones, and the tables and the report say so. The tool does "
            "not compute them: that takes the data of the cable, its load and the weather of the survey.</p>"
            "<p><b>Results</b>, in the output folder:</p><ul>"
            f"<li><code>{GEOPACKAGE}</code>: <i>spans</i> (status, lowest height above ground, "
            "closest vegetation and building), <i>supports</i>, <i>conductors</i>, "
            "<i>close_places</i> (outlines of what is closer than your distances), "
            "<i>distance_lines</i> (from the closest point of each place to the conductor) and "
            "<i>tall_trees</i>;</li>"
            f"<li><code>{REPORT}</code>: a page to read or print, with the table of the spans and the "
            "profile of every span where something is close or that needs a look;</li>"
            f"<li><code>{SPANS_CSV}</code> and <code>{PLACES_CSV}</code>: the same tables for a "
            "spreadsheet;</li>"
            f"<li><code>{NEAR_POINTS}</code> (when ticked): the points near the lines with their "
            "distance, horizontal and vertical parts as fields;</li>"
            f"<li><code>{DRAWING}</code> (when ticked): conductors, supports and distances in 3D "
            "for CAD;</li>"
            f"<li><code>{STATE}</code>, <code>{POINTS}</code>: what <i>Check conductors</i> opens; "
            f"<code>{RECORD}</code>: settings and counts.</li></ul>"
            "<p>A new run replaces these files; nothing else in the folder is touched.</p>"
            "<p><b>What it needs.</b> Cables seen by the scanner: a few points per metre of cable "
            "are enough, national surveys with one or two points per square metre are not. "
            "Coordinates in metres or feet; a file in degrees must be reprojected first.</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ)", behavior=_FILE, fileFilter=POINT_CLOUD_FILTER,
            optional=True))
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.TILES, "More tiles of the same survey", layerType=_POINT_CLOUD, optional=True))

        def decimal(name, text, default, least=0.0, most=1000.0, decimals=2):
            number = QgsProcessingParameterNumber(name, text, type=_NUMBER_DOUBLE, defaultValue=default,
                                                  minValue=least, maxValue=most)
            number.setMetadata({"widget_wrapper": {"decimals": decimals}})
            return number

        self.addParameter(decimal(self.NEAR, "Closest distance (set the one of your operator)",
                                  START_NEAR, 0.01))
        self.addParameter(decimal(self.FAR, "Second distance (for example with the growth until the "
                                            "next cut)", START_FAR, 0.01))
        self.addParameter(QgsProcessingParameterEnum(
            self.DISTANCE_UNIT, "Unit of the distances typed here and of the tables",
            options=[label for _key, label, _m in DISTANCE_UNITS], defaultValue=0))
        self.addParameter(QgsProcessingParameterBoolean(
            self.TREES, "Look for trees that could reach a conductor by falling", defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.WRITE_REPORT, f"Write a report with the profile of the spans ({REPORT})", defaultValue=True))
        self.addParameter(QgsProcessingParameterFolderDestination(self.OUTPUT, "Output folder"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD, "Load the results in QGIS when finished", defaultValue=True))
        advanced = [
            QgsProcessingParameterEnum(self.CLASSIFY, "Classification of the point cloud",
                                       options=list(CLASSIFY), defaultValue=CLASSIFY_AUTO)]
        for _key, name, text, default in self.CLASS_PARAMETERS:
            advanced.append(QgsProcessingParameterString(name, text, defaultValue=default,
                                                         optional=name != self.WIRE_CLASSES))
        advanced += [
            decimal(self.GROUND_LIMIT, "Lowest height above ground asked for (0: only report the height)", 0.0),
            decimal(self.SEARCH, "Measure objects up to this distance (0: 10 m, or the second distance)", 0.0),
            decimal(self.TREE_MARGIN, "Margin added to the height of the trees", 0.0),
            decimal(self.EXTRA_SAG, "Assumed extra sag at mid-span (0: as surveyed)", 0.0, most=100.0),
            decimal(self.SWING, "Assumed swing to both sides, in degrees (0: as surveyed)", 0.0, most=80.0,
                    decimals=1),
            QgsProcessingParameterString(
                self.SURVEY_NOTE, "Date and conditions of the survey, for the report (free text)", optional=True),
            decimal(self.PLACE_LENGTH, "Longest place along the line (longer ones are divided; 0: no limit)",
                    0.0, most=10000.0),
            QgsProcessingParameterBoolean(
                self.WRITE_POINTS, f"Write the points near the lines with their distance ({NEAR_POINTS})",
                defaultValue=False),
            QgsProcessingParameterBoolean(
                self.WRITE_DXF, f"Write conductors, supports and distances for CAD ({DRAWING})",
                defaultValue=False),
            QgsProcessingParameterFile(
                self.REVIEW, "Measure again with the conductors checked in this result folder",
                behavior=_FOLDER, optional=True),
            QgsProcessingParameterEnum(self.UNITS, "Units of the point cloud",
                                       options=[label for _value, label in UNITS], defaultValue=0),
            QgsProcessingParameterCrs(self.CRS, "CRS of the point cloud (only if it has none)", optional=True),
        ]
        for parameter in advanced:
            parameter.setFlags(parameter.flags() | _FLAG_ADVANCED)
            self.addParameter(parameter)
        self.addOutput(QgsProcessingOutputFile(self.GEOPACKAGE_FILE, "Spans, conductors, supports and places"))
        for name, text in ((self.SPANS, "Spans"), (self.CONDUCTORS, "Conductors"),
                           (self.PLACES, "Places closer than the second distance"),
                           (self.NEARER, "Places closer than the closest distance"),
                           (self.TO_CHECK, "Conductors to check")):
            self.addOutput(QgsProcessingOutputNumber(name, text))

    # ------------------------------------------------------------------
    def _classes(self, parameters, context) -> dict:
        """The class numbers of each kind of object. Raises ValueError."""
        found, owner = {}, {}
        for key, name, text, _default in self.CLASS_PARAMETERS:
            value = (self.parameterAsString(parameters, name, context) or "").strip()
            title = text.split(" (")[0]
            if not value:
                found[key] = []
                continue
            try:
                found[key] = profile_plan.parse_classes(value)
            except ValueError as exc:
                raise ValueError(f"{title}: {exc}. Write class numbers separated by commas, for "
                                 "example 3, 4, 5.") from exc
            for code in found[key]:
                if code in owner:
                    raise ValueError(f"Class {code} is given twice, for '{owner[code]}' and '{title}'. "
                                     "A class is one kind of object.")
                owner[code] = title
        if not found["wire"]:
            raise ValueError("Wire classes: give the class number of the conductors (14 in the standard).")
        return found

    def _review_folder(self, parameters, context):
        text = (self.parameterAsString(parameters, self.REVIEW, context) or "").strip()
        return Path(text) if text else None

    def checkParameterValues(self, parameters, context):  # noqa: N802
        review = self._review_folder(parameters, context)
        if review is not None and not ((review / STATE).is_file() and (review / POINTS).is_file()):
            return False, (f"{review} is not a result folder of this tool: {STATE} and {POINTS} are "
                           "not in it.")
        if not self._input_text(parameters, context) and not self._tile_entries(parameters, context):
            if review is None:
                return False, self._NO_INPUT
        others = {key: value for key, value in parameters.items() if key != self.TILES}
        ok, message = super().checkParameterValues(others, context)
        if not ok:
            return ok, message
        try:
            self._classes(parameters, context)
        except ValueError as exc:
            return False, str(exc)
        near = self.parameterAsDouble(parameters, self.NEAR, context)
        far = self.parameterAsDouble(parameters, self.FAR, context)
        if far < near:
            return False, (f"The second distance ({far:g}) is smaller than the closest distance "
                           f"({near:g}). It is the wider one of the two.")
        return True, ""

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        output_folder = Path(self.parameterAsString(parameters, self.OUTPUT, context))
        try:
            with tool_output_lock(output_folder, TOOL, "into this output folder", feedback):
                results = self._process(parameters, context, feedback, output_folder)
        except BaseException:
            layers, self._layers = self._layers, None
            if layers is not None:
                layers.restore()
            raise
        layers, self._layers = self._layers, None
        if layers is not None:
            if self.parameterAsBoolean(parameters, self.LOAD, context):
                layers.removed = [state for state in layers.removed
                                  if not str(state.get("source") or "").split("|")[0].lower().endswith(".gpkg")]
            layers.restore()
        return results

    @staticmethod
    def _packages():
        from ..utils import tools_env
        return tuple(tools_env.BASE_PACKAGES) + PACKAGES

    # ------------------------------------------------------------------
    @staticmethod
    def _power_lines():
        """(number of the Power lines classifier, whether it can run here)."""
        from ..core import registry
        index = registry.CLASSIFIERS.index(registry.POWER_LINES)
        return index, not registry.POWER_LINES.locked

    def _classify_first(self, sources, output_folder, context, feedback) -> list:
        """The files classified with the Power lines classifier of the plugin."""
        import processing
        index, open_here = self._power_lines()
        if not open_here:
            raise QgsProcessingException(
                "The Power lines classifier is locked on this computer. Unlock it with its licence "
                "key (plugin menu, \"Licence of the members' models\"), or classify the point cloud "
                "with another classifier that has a wire class, then run this tool again. Nothing "
                "was written.")
        target = output_folder / "classified"
        out, taken = [], set()
        for number, source in enumerate(sources, 1):
            # Two tiles of one name, from two folders, make two files.
            suffix, repeat = "_powerlines", 2
            while (file_stem(source).lower(), suffix) in taken:
                suffix, repeat = f"_powerlines_{repeat}", repeat + 1
            taken.add((file_stem(source).lower(), suffix))
            self._check_cancel(feedback)
            feedback.pushInfo(f"Classifying {source.name} with the Power lines classifier first "
                              f"({number} of {len(sources)}; result in {target})...")
            try:
                result = processing.run(
                    "aeriallidar:classify_point_cloud",
                    {"INPUT": str(source), "CLASSIFIER": index, "OUTPUT_FOLDER": str(target),
                     "SUFFIX": suffix, "LOAD_AS_LAYER": False},
                    context=context, feedback=feedback, is_child_algorithm=True)
            except QgsProcessingException as exc:
                if feedback.isCanceled():
                    raise QgsProcessingException("Cancelled: no output was written.") from None
                raise QgsProcessingException(
                    f"{source.name} could not be classified first: {exc}\nClassify it with the Power "
                    "lines classifier, then run this tool on the classified file.") from exc
            path = Path(str(result.get("OUTPUT_FILE") or ""))
            if not path.is_file():
                raise QgsProcessingException(f"The Power lines classifier returned no file for {source.name}. "
                                             "Nothing was measured.")
            out.append(path)
        return out

    def _sources(self, parameters, context, feedback, review):
        if self._input_text(parameters, context) or self._tile_entries(parameters, context):
            return self.point_clouds(parameters, context, feedback)
        state = json.loads((review / STATE).read_text(encoding="utf-8"))
        files = [Path(name) for name in state.get("inputs") or []]
        missing = [path.name for path in files if not path.is_file()]
        if missing or not files:
            raise QgsProcessingException(
                f"The point cloud of the checked result is not where it was ({', '.join(missing) or 'none'}). "
                "Choose it in 'Point cloud', choose the result folder in 'Measure again with the conductors "
                f"checked in this result folder' (advanced parameters: {review}) and run again: your corrections "
                "are kept. Nothing was written.")
        return files

    def _process(self, parameters, context, feedback, output_folder):
        started = time.monotonic()
        review = self._review_folder(parameters, context)
        if review is not None:
            parameters = as_first_measured(parameters, review)
        before = digest(review) if review is not None else None
        sources = self._sources(parameters, context, feedback, review)
        try:
            classes = self._classes(parameters, context)
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        unit, _label, to_m = DISTANCE_UNITS[self.parameterAsEnum(parameters, self.DISTANCE_UNIT, context)]

        def metres(name):
            return self.parameterAsDouble(parameters, name, context) * to_m

        near, far = metres(self.NEAR), metres(self.FAR)
        python = prepare_tools(feedback, self._packages(), "the packages of the power line tool")
        self._check_cancel(feedback)
        existed = output_folder.is_dir()
        try:
            output_folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise QgsProcessingException(
                f"The output folder {output_folder} cannot be written ({exc}). Choose another output "
                "folder. Nothing was written.") from exc
        staging = None
        try:
            self._release(feedback, output_folder, DELIVERY)
            classify = self.parameterAsEnum(parameters, self.CLASSIFY, context)
            if classify == CLASSIFY_FIRST and review is None:
                sources = self._classify_first(sources, output_folder, context, feedback)
            staging = Path(tempfile.mkdtemp(prefix=".powerlines_staging_", dir=str(output_folder)))
            job = {
                "work": str(staging), "classes": classes, "near": near, "far": far,
                "ground_limit": metres(self.GROUND_LIMIT), "search": metres(self.SEARCH) or max(10.0, far),
                "trees": self.parameterAsBoolean(parameters, self.TREES, context),
                "tree_margin": metres(self.TREE_MARGIN), "extra_sag": metres(self.EXTRA_SAG),
                "swing": self.parameterAsDouble(parameters, self.SWING, context),
                "place_length": metres(self.PLACE_LENGTH) or 0.0,
                "near_points": self.parameterAsBoolean(parameters, self.WRITE_POINTS, context),
                "review": str(review) if review is not None else None,
                "units": UNITS[self.parameterAsEnum(parameters, self.UNITS, context)][0],
            }
            crs, summary = self._run_engine(parameters, context, feedback, python, sources, job, classify,
                                            output_folder)
            return self._deliver(parameters, context, feedback, sources, job, unit, crs, summary, staging,
                                 output_folder, started, before)
        except OutputError as exc:
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled: no output was written.") from None
            raise QgsProcessingException(
                f"A result file could not be written ({exc}). No output was written; the results of an "
                "earlier run are unchanged.") from exc
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            if not existed:
                try:
                    output_folder.rmdir()
                except OSError:
                    _LOG.debug("The output folder is kept (it holds files)", exc_info=True)

    @staticmethod
    def _keep_corrections(output_folder, feedback) -> None:
        """This run replaces a result that was corrected by hand and does not
        use its corrections: they are copied to a folder of their own first."""
        try:
            state = json.loads((output_folder / STATE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        unsaved = (output_folder / ASIDE).is_file()
        touched = corrected(state)
        if not touched and not unsaved:
            return
        kept = None
        try:
            kept = kept_folder(output_folder)
            for name in (STATE, POINTS, RECORD, ASIDE):
                if (output_folder / name).is_file():
                    shutil.copy2(output_folder / name, kept / name)
        except OSError as exc:
            if kept is not None:
                shutil.rmtree(kept, ignore_errors=True)
            raise QgsProcessingException(
                f"The output folder holds corrections made by hand ({touched}), and they could not be copied to "
                f"a safe place first ({exc}). Choose another output folder. Nothing was replaced.") from exc
        if unsaved:
            try:
                (output_folder / ASIDE).unlink()
            except OSError:
                _LOG.debug("The unsaved corrections stay in the folder too", exc_info=True)
        feedback.pushWarning(
            f"The output folder held corrections made by hand ({touched}"
            + (", and some that were not saved" if unsaved else "") + "). This run "
            f"does not use them; they are kept in {kept}. To measure with them, choose that folder in "
            "'Measure again with the conductors checked in this result folder' (advanced parameters).")

    def _run_engine(self, parameters, context, feedback, python, sources, job, classify, output_folder):
        """Probe and run; a file without wire points is classified first when allowed."""
        from ..utils import las_units
        for attempt in range(2):
            job["inputs"] = [str(path) for path in sources]
            with tempfile.TemporaryDirectory(prefix="alc_powerlines_") as scratch:
                files = self._engine(python, "probe", {"inputs": job["inputs"]}, scratch, feedback,
                                     share=(0.0, 1.0))["files"]
                crs = self._cloud_crs(parameters, context, feedback, files)
                if crs.isValid() and crs.isGeographic():
                    raise QgsProcessingException(
                        f"The point cloud is in geographic coordinates ({_name(crs)}, degrees), where a "
                        "distance has no meaning: reproject it to a projected CRS in metres or feet "
                        "(Processing > Point cloud data management > Reproject), then run the tool again. "
                        "Nothing was written.")
                job["epsg_units"] = {str(code): list(las_units.epsg_units(int(code)))
                                     for info in files for code in info.get("epsg_codes") or []}
                try:
                    cloud_units(files[0], job["units"])
                except ValueError as exc:
                    raise QgsProcessingException(
                        f"The units of the point cloud could not be read ({exc}). Choose them in 'Units of "
                        "the point cloud' (advanced parameters) and run again. Nothing was written.") from exc
                try:
                    return crs, self._engine(python, "run", job, scratch, feedback, share=(1.0, 92.0))
                except QgsProcessingException as exc:
                    text = str(exc)
                    if "NO_WIRE " not in text:
                        raise
                    reason = text.split("NO_WIRE ", 1)[1].split("\n")[0]
            if attempt or classify != CLASSIFY_AUTO:
                raise QgsProcessingException(
                    f"{reason} Without wire points there is no conductor to find. Set 'Wire classes' "
                    "(advanced parameters) to the class of the conductors, or classify the point cloud "
                    "first with a classifier that has a wire class. Nothing was written.")
            _index, open_here = self._power_lines()
            if not open_here:
                raise QgsProcessingException(
                    f"{reason} Set 'Wire classes' (advanced parameters) to the class of the conductors, or "
                    "classify the point cloud first. The Power lines classifier of this plugin finds "
                    "conductors, poles, vegetation, buildings and ground in one run; it is locked on this "
                    "computer (plugin menu, \"Licence of the members' models\"). Nothing was written.")
            feedback.pushWarning(f"{reason} The point cloud is classified first with the Power lines classifier.")
            sources[:] = self._classify_first(sources, output_folder, context, feedback)
        raise QgsProcessingException("The point cloud could not be read. Nothing was written.")

    # ------------------------------------------------------------------
    def _deliver(self, parameters, context, feedback, sources, job, unit, crs, summary, staging,
                 output_folder, started, before=None):
        self._check_cancel(feedback)
        self._say(feedback, summary, job, unit, crs)
        state = json.loads((staging / STATE).read_text(encoding="utf-8"))
        places = outputs.Places(state, unit)
        written = [GEOPACKAGE, SPANS_CSV, PLACES_CSV, STATE, POINTS]
        counts = outputs.write_geopackage(staging / GEOPACKAGE, self._wkt(crs), state, unit, feedback.isCanceled)
        read_back = geopackage_counts(staging / GEOPACKAGE)
        if any(read_back.get(layer, 0) != number for layer, number in counts.items() if number):
            raise OutputError(f"{GEOPACKAGE} does not read back as written")
        outputs.write_csv(staging / SPANS_CSV, outputs.span_rows(state, places))
        outputs.write_csv(staging / PLACES_CSV, outputs.place_rows(state, places))
        feedback.setProgress(95)
        if self.parameterAsBoolean(parameters, self.WRITE_DXF, context):
            xy = abs(float(state["xy_to_m"]))
            insunits = (INSUNITS_METRES if abs(xy - 1.0) < 1e-9 else INSUNITS_FEET if abs(xy - 0.3048) < 0.001
                        else INSUNITS_NONE)
            outputs.write_drawing(staging / DRAWING, state, insunits)
            written.append(DRAWING)
        if job["near_points"]:
            written.append(NEAR_POINTS)
        name = file_stem(sources[0]).split(".")[0]
        note = (self.parameterAsString(parameters, self.SURVEY_NOTE, context) or "").strip()
        if self.parameterAsBoolean(parameters, self.WRITE_REPORT, context):
            try:
                powerline_report.write_report(
                    staging / REPORT, Review(staging), unit, f"{name}: power line clearance", AS_SURVEYED,
                    self._facts(summary, job, places, sources, crs), note, feedback.isCanceled)
            except ReviewError as exc:
                raise OutputError(str(exc)) from exc
            written.append(REPORT)
        record = {
            "tool": TOOL, "plugin": PLUGIN_NAME, "version": PLUGIN_VERSION,
            "inputs": [path.name for path in sources], "crs": crs.authid() or crs.description() or None,
            "meaning": AS_SURVEYED, "survey": note, "unit": outputs.UNIT_NAMES[unit],
            "settings": {
                "closest_distance": places.length(job["near"], 3), "second_distance": places.length(job["far"], 3),
                "lowest_height_above_ground": places.length(job["ground_limit"], 3),
                "measured_up_to": places.length(job["search"], 3), "trees_that_could_reach": job["trees"],
                "tree_margin": places.length(job["tree_margin"], 3),
                "assumed_extra_sag": places.length(job["extra_sag"], 3), "assumed_swing_degrees": job["swing"],
                "longest_place": places.length(job["place_length"], 3), "classes": job["classes"],
                "conductors_from_a_review": bool(job["review"])},
            "counts": {key: summary[key] for key in (
                "spans", "spans_checked", "spans_part", "spans_to_check", "spans_missing", "spans_not", "spans_empty",
                "trees_lost", "trees_guessed", "supports",
                "conductors", "loose", "to_check", "wire_points", "wire_used", "places", "nearer", "ground_places",
                "trees", "own_returns", "kinds", "unlisted")},
            "length_of_conductors": places.length(summary["length"], 1), "units_of_the_point_cloud": summary["units"],
            "parameters": self._parameters_to_repeat(parameters, context),
            "files": written + [RECORD], "seconds": round(time.monotonic() - started, 1)}
        (staging / RECORD).write_text(json.dumps(record, indent=1), encoding="utf-8")
        written.append(RECORD)
        self._check_cancel(feedback)
        if job["review"] and same_folder(job["review"], output_folder):
            if digest(output_folder) != before:
                raise QgsProcessingException(
                    "The conductors of this result were corrected while it was measured. Nothing was replaced and the "
                    "corrections are kept: run it again to measure with them.")
            if (output_folder / ASIDE).is_file():
                self._keep_corrections(output_folder, feedback)
        else:
            self._keep_corrections(output_folder, feedback)
        self._publish(staging, output_folder, written, [n for n in DELIVERY if n not in written], feedback)
        feedback.pushInfo(f"Written in {output_folder}: {', '.join(written)}.")
        if self.parameterAsBoolean(parameters, self.LOAD, context):
            self._load(context, output_folder / GEOPACKAGE, name, state, places)
        feedback.setProgress(100)
        return {self.OUTPUT: str(output_folder), self.GEOPACKAGE_FILE: str(output_folder / GEOPACKAGE),
                self.SPANS: int(summary["spans"]), self.CONDUCTORS: int(summary["conductors"]),
                self.PLACES: int(summary["places"]), self.NEARER: int(summary["nearer"]),
                self.TO_CHECK: int(summary["to_check"])}

    @staticmethod
    def _facts(summary, job, places, sources, crs) -> list:
        """The first table of the report: (name, value)."""
        unit = places.unit

        def text(metres, digits=2):
            return f"{places.length(metres, digits):g} {unit}"

        facts = [("Point cloud", ", ".join(path.name for path in sources[:6]) + (", ..." if len(sources) > 6 else "")),
                 ("CRS", crs.authid() or crs.description() or "none"),
                 ("Distances set", f"{text(job['near'])} and {text(job['far'])}"
                  + (", the starting values of the tool, not a rule" if starting_values(job, places.factor) else "")),
                 ("Found", f"{summary['conductors']} conductors ({text(summary['length'], 0)}) in {summary['spans']} "
                           f"spans, {summary['supports']} supports"),
                 ("Close places", f"{summary['places']}, of which {summary['nearer']} closer than {text(job['near'])}"),
                 ("Spans", f"{summary['spans_checked']} measured, {summary['spans_part']} partly measured, "
                           f"{summary['spans_to_check']} to check, {summary['spans_not']} not assessed"),
                 ("Position of the conductors", summary["assumed"])]
        if job["trees"]:
            facts.append(("Trees that could reach a conductor by falling", str(summary["trees"])))
        if job["ground_limit"]:
            facts.append(("Lowest height above ground asked for",
                          f"{text(job['ground_limit'])}, lower in {summary['ground_places']} place(s)"))
        return facts

    def _parameters_to_repeat(self, parameters, context) -> dict:
        """The settings of this run as plain values, for "Update distances"."""
        out = {}
        for name in (self.NEAR, self.FAR, self.GROUND_LIMIT, self.SEARCH, self.TREE_MARGIN, self.EXTRA_SAG,
                     self.SWING, self.PLACE_LENGTH):
            out[name] = self.parameterAsDouble(parameters, name, context)
        for name in (self.DISTANCE_UNIT, self.UNITS):
            out[name] = self.parameterAsEnum(parameters, name, context)
        out[self.SURVEY_NOTE] = self.parameterAsString(parameters, self.SURVEY_NOTE, context) or ""
        for name in (self.TREES, self.WRITE_POINTS, self.WRITE_DXF, self.WRITE_REPORT):
            out[name] = self.parameterAsBoolean(parameters, name, context)
        for _key, name, _text, _default in self.CLASS_PARAMETERS:
            out[name] = self.parameterAsString(parameters, name, context) or ""
        crs = self.parameterAsCrs(parameters, self.CRS, context)
        out[self.CRS] = self._wkt(crs) if crs is not None and crs.isValid() else ""
        return out

    def _say(self, feedback, summary, job, unit, crs) -> None:
        """What the user must know, in the log and in the warning bar."""
        shown = 1.0 / 0.3048 if unit == "ft" else 1.0

        def text(metres, digits=1):
            return f"{metres * shown:,.{digits}f} {unit}"

        units = summary["units"]
        feedback.pushInfo(
            f"{summary['conductors']} conductors ({text(summary['length'], 0)}) in {summary['spans']} spans, "
            f"{summary['supports']} supports. {100.0 * summary['wire_used'] / max(summary['wire_points'], 1):.1f} % "
            f"of the {summary['wire_points']:,} wire points are on a conductor.")
        feedback.pushInfo(
            f"{summary['places']} places closer than {text(job['far'])}, {summary['nearer']} of them closer than "
            f"{text(job['near'])}. " + (f"{summary['trees']} trees could reach a conductor by falling."
                                        if job["trees"] else ""))
        if job["ground_limit"]:
            feedback.pushInfo(f"The ground is lower than {text(job['ground_limit'])} below a conductor in "
                              f"{summary['ground_places']} more place(s).")
        feedback.pushInfo(AS_SURVEYED)
        if summary["own_returns"]:
            feedback.pushInfo(f"Points that lie on a conductor but have another class: {summary['own_returns']:,}. They "
                              "are returns from the cable and were not counted as objects.")
        if units.get("conflict"):
            feedback.pushWarning(f"Units of the point cloud: {units['conflict']}")
        if not units.get("detected"):
            feedback.pushWarning(
                "The point cloud does not state its units: metres are assumed. If its coordinates are in feet, "
                "every distance is wrong: set 'Units of the point cloud' (advanced parameters) and run again.")
        if not crs.isValid():
            feedback.pushWarning("The point cloud has no CRS, so the result layers have none: they will not "
                                 "line up with other maps. Set 'CRS of the point cloud' (advanced parameters).")
        if starting_values(job, shown):
            feedback.pushWarning(NOT_A_RULE.format(
                near=START_NEAR, far=START_FAR, unit=unit,
                also=f" ({job['near']:.2f} and {job['far']:.2f} m)" if unit != "m" else ""))
        if summary["spans_not"]:
            feedback.pushWarning(
                f"Spans not assessed: {summary['spans_not']} of {summary['spans']}. Too little of the conductor "
                "or of the ground was seen there. Nothing listed on such a span does not mean that nothing is close "
                "(field 'note' of the spans).")
        if summary["spans_empty"]:
            feedback.pushWarning(
                f"Spans without any conductor: {summary['spans_empty']}. Cables end at both supports and no wire point "
                "lies between them: look at the wire class there. Nothing was measured on these spans.")
        if summary["spans_part"]:
            feedback.pushWarning(
                f"Spans measured in part only: {summary['spans_part']}. A cable stops inside the point cloud or is drawn "
                "over a part of the span; what is close to the rest is not in the result (field 'note' of the spans).")
        self._say_unlisted(feedback, summary["unlisted"], text(job["far"]), text)
        if summary["spans_missing"]:
            feedback.pushWarning(
                f"Spans where a conductor may be missing: {summary['spans_missing']} (field 'note' of the spans). What is "
                "close to a missing conductor is not in the result. Look at them in 'Check conductors' and add the "
                "conductor with 'Add conductor'.")
        if summary["to_check"]:
            feedback.pushWarning(
                f"Conductors to check: {summary['to_check']} of {summary['conductors']} (few points, a gap or "
                "scattered points). 'Check conductors' in the tool's panel shows them in profile and in "
                "cross-section.")
        if summary["loose"]:
            feedback.pushWarning(
                f"Short pieces of wire that belong to no span and were not measured: {summary['loose']}. They are in "
                "the layer 'conductors' (measured: no); approve one in 'Check conductors' to have it measured.")
        if summary["no_ground"]:
            feedback.pushWarning("No ground point lies under the lines: heights above ground and trees that could "
                                 "fall are not known. Check 'Ground classes' (advanced parameters).")
        if not summary["kinds"]["vegetation"]:
            feedback.pushWarning("No point of the vegetation classes lies near the lines. Check 'Vegetation classes' "
                                 "(advanced parameters): with wrong numbers, trees are missing from the result.")
        if summary["trees_lost"]:
            feedback.pushWarning(
                f"Treetops whose height is not known, because no ground was seen within 30 m of them: "
                f"{summary['trees_lost']:,}. Whether they could reach a conductor was not measured.")
        if summary["trees_guessed"]:
            feedback.pushInfo(
                f"Of the trees that could reach a conductor, {summary['trees_guessed']:,} have no ground point within "
                "6 m: their height is taken from the nearest ground (field 'ground_seen': no).")
        if not summary["kinds"]["building"]:
            feedback.pushInfo("No point of the building classes lies near the lines.")
        if job["extra_sag"] or job["swing"]:
            feedback.pushWarning(
                "Assumed positions are included: "
                + " and ".join(([f"{text(job['extra_sag'], 2)} of extra sag"] if job["extra_sag"] else [])
                               + ([f"{job['swing']:g} degrees of swing to both sides"] if job["swing"] else []))
                + ". Distances and heights are the smallest over the surveyed position and all positions up to these; "
                  "the tool did not compute these values.")

    @staticmethod
    def _say_unlisted(feedback, unlisted, far, text) -> None:
        """Points near the conductors that were not measured, for their class."""
        noise = {"7", "18"}
        listed = sorted(((code, found) for code, found in unlisted.items() if found["points"] and code not in noise),
                        key=lambda item: item[1]["closest"])
        total = sum(found["points"] for _code, found in listed)
        words = ", ".join(f"class {code} ({found['points']:,}, the closest at {text(found['closest'], 2)})"
                          for code, found in listed[:6])
        if total >= 10:
            feedback.pushWarning(
                f"Points closer than {far} to a conductor whose class is in none of the lists were not measured: {words}. "
                "If they are vegetation, buildings or other objects, add their class numbers in the advanced "
                "parameters and run again.")
        elif total:
            feedback.pushInfo(f"A few points close to a conductor were not measured, because their class is in none of "
                              f"the lists: {words}.")
        held = sum(found["at_support"] for found in unlisted.values())
        if held:
            feedback.pushInfo(f"{held:,} points of such classes lie within 5 m of a support, where insulators and arms "
                              "often have no class of their own.")
        noisy = sum(unlisted[code]["points"] for code in noise if code in unlisted)
        if noisy:
            feedback.pushInfo(f"{noisy:,} points close to a conductor are in the noise classes (7, 18) and were not "
                              "measured.")

    def _load(self, context, geopackage, name, state, places) -> None:
        project = context.project()
        if project is None:
            return
        present = set(geopackage_layers(geopackage))
        group = f"{name}: power lines"
        near, far = (f"{places.length(state['settings'][key]):g} {places.unit}" for key in ("near", "far"))
        for order, (layer, title, kind) in enumerate((
                ("spans", "spans", "spans"), ("tall_trees", "trees that could reach the line", "trees"),
                ("close_places", "places close to a conductor", "places"),
                ("distance_lines", "closest distances", "distances"), ("conductors", "conductors", "conductors"),
                ("supports", "supports", "supports")), 1):
            if layer not in present:
                continue
            details = QgsProcessingContext.LayerDetails(f"{name}: {title}", project, self.GEOPACKAGE_FILE)
            details.setPostProcessor(_Style(kind, near, far))
            force_layer_name(details)
            place_in_group(details, group, order)
            context.addLayerToLoadOnCompletion(f"{geopackage}|layername={layer}", details)
