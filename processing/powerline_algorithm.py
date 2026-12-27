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
import re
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
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)

from ..config import PLUGIN_NAME, PLUGIN_VERSION
from ..core.powerline_rules import assumed_text, classes_in_words, in_unit
from ..utils import powerline_outputs as outputs
from ..utils import powerline_report
from ..utils import profile_plan
from ..utils.compat import scoped_enum
from ..utils.powerline_review import ASIDE, Review, ReviewError, corrected, digest, kept_folder
from ..utils.profile_outputs import (
    INSUNITS_FEET, INSUNITS_METRES, INSUNITS_NONE, OutputError, geopackage_counts,
)
from .footprints_algorithm import file_stem, same_file_key
from .profiles_algorithm import (
    _FILE, _FLAG_ADVANCED, _NUMBER_DOUBLE, _POINT_CLOUD, UNITS, ProfilesAlgorithm, _name,
    cloud_units,
)
from ..utils.output_safety import new_folder
from .tool_common import (
    POINT_CLOUD_FILTER, classifier_units, force_layer_name, full_path, geopackage_layers, las_header_crs, las_info,
    place_in_group, prepare_tools, refuse_unwritable, tool_output_lock,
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
IN_THE_AIR = "hang in the air"          # what the engine says about conductors with the building class


def repair_of(classes) -> str:
    """How such points get the wire class, with the settings that leave everything else as it is."""
    return (f"The free tool 'Class from polygons' can give these points the wire class: a polygon around the line, without "
            f"the houses near it, 'Class to give' {classes['wire'][0]} and 'Classes that may change' "
            f"{', '.join(map(str, classes['building']))}.")


NOT_A_RULE = (
    "The distances used, {near:g} and {far:g} {unit}{also}, are the starting values of this tool. They "
    "are not a rule of any operator or country: set 'Closest distance' and 'Second distance' to "
    "the ones that apply to your line.")
ONE_NOT_A_RULE = (
    "The {which} distance used, {value:g} {unit}{also}, is the starting value of this tool. It is not a rule "
    "of any operator or country: set '{name}' to the one that applies to your line.")
AS_SURVEYED = (
    "Distances are measured to the conductors as they hung when the point cloud was recorded. "
    "Other temperatures, loads, ice and wind are not modelled, and the real distances can be "
    "smaller. This is a screening result, not evidence that a rule is met.")
AS_ASSUMED = (
    "Distances are the smallest to the conductors as they hung when the point cloud was recorded "
    "and to all the positions you assumed ({assumed}). The tool did not compute these positions, "
    "and in others the real distances can be smaller. This is a screening result, not evidence "
    "that a rule is met.")

try:
    from qgis.core import Qgis as _Qgis
    _METRES = _Qgis.DistanceUnit.Meters
except AttributeError:
    _METRES = scoped_enum(QgsUnitTypes, "DistanceUnit", "DistanceMeters")

# Red, yellow, blue and grey, on the plugin's ink.
_INK, _RED, _YELLOW, _BLUE, _GREY = "55,65,81,255", "200,30,30,255", "240,200,20,255", "26,115,232,255", "150,155,165,255"
_KEPT = []


def units_text(described) -> str:
    """The units of a point cloud (LinearUnits.describe) without what a classifier's model is given."""
    return re.split(r"; (?:converting to metres for|the model is given)", described)[0]


def meaning(job, unit) -> str:
    """What the distances of a run are, and are not."""
    assumed = assumed_text(job, unit)
    return AS_SURVEYED if assumed == "as surveyed" else AS_ASSUMED.format(assumed=assumed)


def _read(path) -> dict:
    """A JSON object of a result ({}: there is none that can be read)."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def settings_of(folder) -> dict:
    """The parameters a result was measured with: from its run.json, or from
    its state when that file is gone or is of another tool."""
    folder = Path(folder)
    record = _read(folder / RECORD)
    if record.get("tool") == TOOL and isinstance(record.get("parameters"), dict):
        return dict(record["parameters"])
    state = _read(folder / STATE)
    known = state.get("settings") or {}
    tool, out = PowerLineClearanceAlgorithm, {}
    for name, key in ((tool.NEAR, "near"), (tool.FAR, "far"), (tool.GROUND_LIMIT, "ground_limit"),
                      (tool.SEARCH, "search"), (tool.TREE_MARGIN, "tree_margin"), (tool.EXTRA_SAG, "extra_sag"),
                      (tool.SWING, "swing"), (tool.PLACE_LENGTH, "place_length"), (tool.TREES, "trees")):
        if key in known:
            out[name] = known[key]
    if out:
        # (The state is in metres, whatever the unit of the tables.)
        out[tool.DISTANCE_UNIT] = 1 if state.get("table_unit") == "ft" else 0
        if state.get("table_unit") == "ft":
            out.update({name: round(out[name] / 0.3048, 6) for name in (
                tool.NEAR, tool.FAR, tool.GROUND_LIMIT, tool.SEARCH, tool.TREE_MARGIN, tool.EXTRA_SAG,
                tool.PLACE_LENGTH) if name in out})
    for key, name, _text, _default in tool.CLASS_PARAMETERS:
        if key in (known.get("classes") or {}):
            out[name] = ", ".join(str(code) for code in known["classes"][key])
    return out


KEPT_CLASSES = ("wire classes", "pole and tower classes")     # of the result, when it is measured again from a review


def in_words(values) -> dict:
    """{what: how much} of the settings that decide which places are listed."""
    tool = PowerLineClearanceAlgorithm
    unit, _label, to_m = DISTANCE_UNITS[int(values.get(tool.DISTANCE_UNIT) or 0)]
    out = {}
    for name, text in ((tool.NEAR, "closest distance"), (tool.FAR, "second distance"),
                       (tool.GROUND_LIMIT, "lowest height above ground"), (tool.TREE_MARGIN, "margin of the trees"),
                       (tool.EXTRA_SAG, "extra sag"), (tool.PLACE_LENGTH, "longest place")):
        value = float(values.get(name) or 0.0)
        out[text] = (round(value * to_m, 4), f"{value:g} {unit}" if value else "none")
    # (0: 10 m, or the second distance.)
    search = float(values.get(tool.SEARCH) or 0.0) * to_m or max(10.0, float(values.get(tool.FAR) or 0.0) * to_m)
    out["distance up to which objects are measured"] = (round(search, 4), f"{search / to_m:.4g} {unit}")
    trees = values.get(tool.TREES)
    out["trees that could reach"] = (trees is None or bool(trees), "looked for" if trees is None or trees else "not looked for")
    swing = float(values.get(tool.SWING) or 0.0)
    out["swing"] = (swing, f"{swing:g} degrees" if swing else "none")
    for _key, name, text, default in tool.CLASS_PARAMETERS:
        text = text.split(" (")[0].lower()
        value = str(default if values.get(name) is None else values[name]).strip()
        try:
            codes = sorted(profile_plan.parse_classes(value)) if value else []
        except ValueError:
            codes = [str(value)]
        out[text] = (codes, ", ".join(str(code) for code in codes) or "none")
    return out


def differences(now, then) -> list:
    """What differs between two sets of parameters: [(what, now, then)]."""
    a, b = in_words(now), in_words(then)
    return [(what, a[what][1], b[what][1]) for what in a
            if (abs(a[what][0] - b[what][0]) > 1e-3 if isinstance(a[what][0], float) else a[what][0] != b[what][0])]


def typed_in_form(form, folder, before=None) -> list:
    """The settings typed in the form of the tool that are not those of the
    result: [(what, form, result)]. ``before``: what the form held at the
    last run that succeeded, and its output folder (None: there was none).
    Nothing was typed when the form is as it was at the run of this result,
    or as it starts."""
    tool = PowerLineClearanceAlgorithm
    start = {tool.NEAR: START_NEAR, tool.FAR: START_FAR}
    held, where = before or (start, folder)
    if not same_folder(where or folder, folder):
        # The last run was of another result. Starting values that are back
        # in the form after it were typed as well.
        held = start if not differences(held, start) else None
    if held is not None and not differences(form, held):
        return []
    return differences(form, settings_of(folder))


def update_parameters(folder, form=None) -> dict:
    """The parameters that measure the result in ``folder`` again, with the
    conductors checked there and the settings of its run (``form``: with
    those of these settings that the user typed since)."""
    folder = Path(folder)
    out = settings_of(folder)
    if form:
        tool = PowerLineClearanceAlgorithm
        for name in (tool.NEAR, tool.FAR, tool.DISTANCE_UNIT, tool.GROUND_LIMIT, tool.TREE_MARGIN, tool.EXTRA_SAG,
                     tool.SWING, tool.SEARCH, tool.PLACE_LENGTH, tool.TREES,
                     *(name for key, name, _text, _default in tool.CLASS_PARAMETERS if key not in ("wire", "pole"))):
            if form.get(name) is not None:
                out[name] = form[name]
    if not out.get(PowerLineClearanceAlgorithm.CRS):
        out[PowerLineClearanceAlgorithm.CRS] = None
    out.update({PowerLineClearanceAlgorithm.INPUT: None, PowerLineClearanceAlgorithm.TILES: [],
                PowerLineClearanceAlgorithm.REVIEW: str(folder), PowerLineClearanceAlgorithm.OUTPUT: str(folder),
                PowerLineClearanceAlgorithm.CLASSIFY: CLASSIFY_NEVER})
    return out


def as_first_measured(parameters, folder) -> dict:
    """``parameters`` with the units and the CRS that were chosen by hand for
    the result in ``folder``, unless others are given now, and with its wire
    and pole classes: its conductors were made from them."""
    first = settings_of(folder)
    out = dict(parameters)
    for key, name, _text, _default in PowerLineClearanceAlgorithm.CLASS_PARAMETERS:
        if key in ("wire", "pole") and first.get(name) is not None:
            out[name] = first[name]
    if not out.get(PowerLineClearanceAlgorithm.UNITS) and first.get(PowerLineClearanceAlgorithm.UNITS):
        out[PowerLineClearanceAlgorithm.UNITS] = first[PowerLineClearanceAlgorithm.UNITS]
    if not out.get(PowerLineClearanceAlgorithm.CRS) and first.get(PowerLineClearanceAlgorithm.CRS):
        out[PowerLineClearanceAlgorithm.CRS] = first[PowerLineClearanceAlgorithm.CRS]
    return out


def units_of_crs(crs) -> str:
    """The unit of the coordinates of a CRS, as the engine names it."""
    metres = QgsUnitTypes.fromUnitToUnitFactor(crs.mapUnits(), _METRES)
    if abs(metres - 1.0) < 1e-9:
        return "metre"
    if abs(metres - 0.3048) < 1e-5:
        return "us_foot" if "us-ft" in crs.toProj() or abs(metres - 1200.0 / 3937.0) < 1e-9 else "foot"
    raise ValueError(f"the unit of {_name(crs)} is neither metres nor feet")


def same_folder(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def result_unit(folder) -> str:
    """"m" or "ft": the unit the tables of a result are in."""
    record = _read(Path(folder) / RECORD)
    if record.get("tool") == TOOL and record.get("unit"):
        return "ft" if record["unit"] == "feet" else "m"
    return "ft" if _read(Path(folder) / STATE).get("table_unit") == "ft" else "m"


def starting_values(job, shown) -> list:
    """Which numbers of the form were left as they are, in either unit:
    "near", "far". ``shown``: units of the form per metre."""
    return [name for name, start in (("near", START_NEAR), ("far", START_FAR)) if abs(job[name] * shown - start) < 1e-6]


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
                    ("partly measured", "Partly measured (see its note)",
                     {"line_color": _BLUE, "line_width": "0.5", "line_style": "dash"}),
                    ("to check", "To check", {"line_color": _RED, "line_width": "0.5", "line_style": "dash"}),
                    ("not assessed", "Not assessed", {"line_color": _GREY, "line_width": "0.8"})), line)
                self._labels(layer, '"span"', along=True)
            elif self.kind == "conductors":
                self._by(layer, "status", (
                    ("fitted", "Fitted, not checked by anyone", {"line_color": _INK, "line_width": "0.3"}),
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
                    (3, "Ground closer than the height asked for",
                     {"color": "125,106,85,90", "outline_color": "125,106,85,255", "outline_width": "0.4"})), fill)
                self._labels(layer, 'format_number("distance", 1) || \' \' || "unit"')
            elif self.kind == "distances":
                self._by(layer, "level", (
                    (1, f"Closer than {self.near}", {"line_color": _RED, "line_width": "0.6"}),
                    (2, f"Closer than {self.far}", {"line_color": "170,140,0,255", "line_width": "0.6"}),
                    (3, "Ground closer than the height asked for", {"line_color": "125,106,85,255", "line_width": "0.4"})), line)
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
    LOW_GROUND = "LOW_GROUND"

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
        self._classified, self._to_classify = [], 0  # files made by _classify_first, and how many it was given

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
            "<p><b>Classes.</b> The file needs a wire class (14; earth wires are sometimes in class 13: "
            "write 13, 14 then); pole, vegetation, building and ground "
            "classes make the result complete. The class numbers are in the advanced parameters.</p>"
            "<p><b>Free, without a licence key.</b> The tool works on a point cloud that any program has "
            "classified, as long as it has a wire class. The free Airborne and Mobile mapping "
            "classifiers of this plugin have one. The Airborne classifier was not made for high lines: it "
            "can take many of their conductors for buildings. The run warns when it sees that, and <i>Class "
            "from polygons</i> can give these points the wire class. Only the "
            "Power lines classifier, the model made for line corridors, is a members' model and needs its "
            "licence: when it is unlocked on this computer, a file without wire points is classified with it "
            "first.</p>"
            "<p><b>Conductors.</b> Each is a catenary fitted to its points, in a plane that may "
            "lean with the wind. Cables of a stack or a bundle are separated when the points show "
            "a gap between them. A conductor says how good it is: scatter of its points, share of "
            "its length with points, longest gap, uncertainty of its height. One that needs a look "
            "is marked <i>to check</i>, with the reason. Supports come from the pole class, and "
            "where there is none from the places where the cables change spans.</p>"
            "<p><b>Check the conductors.</b> The button <i>Check conductors</i> of the panel opens "
            "the result span by span, in profile and in cross-section. There you approve or reject "
            "a conductor, move its attachments, fit it again without the points that do not belong "
            "to it, or draw a missing one with three clicks, then measure again. <i>Approve</i> says that you looked "
            "and accept the fit or the remark: the span is not marked <i>to check</i> any more, and the remark stays in the "
            "tables and the report.</p>"
            "<p><b>Status of a span.</b> <i>Measured</i>: the cables were seen, and so was what lies below and beside "
            "them. "
            "<i>Partly measured</i>: something is not known, and the note says what: the cables stop inside the point "
            "cloud, one is drawn over a part of the span only, no ground (or no point at all) was seen under more "
            "than a tenth of the span or 10 m of it, nothing was scanned beside the cables, a tree or a "
            "roof with the wire class lies close to them, or objects of a class that is in none of the lists, or of the "
            "pole class away from the supports, do. <i>To "
            "check</i>: a conductor needs a look, or one may be missing (the span next to it has more, or "
            "wire points are left over). "
            "<i>Not assessed</i>: too little was seen, or no conductor was found between two supports where a line seems "
            "to go on (the tool finds these from the poles and the direction of the line: one can be missed, and one can "
            "be false). An empty result on such a span says nothing.</p>"
            "<p><b>Trees that could reach the line.</b> Every highest point of the vegetation within 3 m, "
            "from 3 m of height, is taken as a treetop with its foot on the "
            "ground below it: a broad crown can give several. It is listed when its height, plus the margin you give, "
            "is at least the distance from its foot to the conductor (feet up to 60 m from a line are looked at). This "
            "is geometry only: it says nothing "
            "about the health or the lean of a tree. Only the vegetation classes are looked at.</p>"
            "<p>The distance between two conductors, of one line or of two lines that cross, is not measured.</p>"
            "<p><b>Assumed positions</b> (advanced). An extra sag at mid-span and a swing to both "
            "sides can be typed in. Distances and heights are then the smallest over the surveyed position "
            "and all positions up to the assumed ones, and the tables and the report say so. The tool does "
            "not compute them: that takes the data of the cable, its load and the weather of the survey.</p>"
            "<p><b>Results</b>, in the output folder:</p><ul>"
            f"<li><code>{GEOPACKAGE}</code>: <i>spans</i> (status, lowest height above ground, "
            "closest vegetation and building), <i>supports</i>, <i>conductors</i>, "
            "<i>close_places</i> (outlines of what is closer than your distances), "
            "<i>distance_lines</i> (from the closest point of each place to the conductor) and "
            "<i>treetops</i>;</li>"
            f"<li><code>{REPORT}</code>: a page to read or print, with the table of the spans and the "
            "profile of the spans where something is close or that need a look (150 at most, those with the closest "
            "places);</li>"
            f"<li><code>{SPANS_CSV}</code> and <code>{PLACES_CSV}</code>: the same tables for a "
            "spreadsheet;</li>"
            f"<li><code>{NEAR_POINTS}</code> (when ticked): the points near the lines with their "
            "distance, horizontal and vertical parts as fields, in the unit of the tables;</li>"
            f"<li><code>{DRAWING}</code> (when ticked): conductors, supports and distances in 3D "
            "for CAD, heights in the unit of the plan coordinates;</li>"
            "<li><code>classified</code>: a folder with the classified point cloud, when the tool classified it "
            "first;</li>"
            f"<li><code>{STATE}</code>, <code>{POINTS}</code>: what <i>Check conductors</i> opens; "
            f"<code>{RECORD}</code>: settings and counts.</li></ul>"
            "<p>In the tables, <i>vertical</i> is how much higher the conductor is than the object (negative: the "
            "object is higher), <i>station</i> is counted along the span from its first support, and "
            "<i>height_uncertainty</i> is one standard deviation of the fit.</p>"
            "<p>A new run replaces these files; nothing else in the folder is touched. Conductors checked by hand are "
            "first copied to a folder <code>checked_</code> with the date.</p>"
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
            self.TREES, "Look for treetops that could reach a conductor by falling", defaultValue=True))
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
                           (self.LOW_GROUND, "Places where the ground is closer than the height asked for"),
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
        return Path(full_path(text)) if text else None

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
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
        self._classified = []
        try:
            with tool_output_lock(output_folder, TOOL, "into this output folder", feedback):
                try:
                    results = self._process(parameters, context, feedback, output_folder)
                except QgsProcessingException as exc:
                    if not self._classified:
                        raise
                    raise QgsProcessingException(f"{exc}\n{self._kept_files(str(exc))}") from exc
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

    def _kept_files(self, reason) -> str:
        """What to do with the files classified before a run was refused."""
        files = ", ".join(str(path) for path in self._classified)
        if len(self._classified) < self._to_classify:
            return (f"{len(self._classified)} of {self._to_classify} tiles were classified before that, and are kept: "
                    f"{files}.")
        if "wire class" in reason:
            return f"The Power lines classifier found no wire in it. The classified point cloud is kept: {files}."
        return (f"The point cloud was classified before that, and the result is kept: {files}. Choose it as 'Point cloud' "
                "to go on without classifying again.")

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

    def _input_units(self, parameters, context, feedback, sources) -> int:
        """The classifier's choice of input units for ``sources``: the units set in this tool, else
        those of the CRS that is given for a point cloud without one."""
        from ..utils import las_units
        chosen = UNITS[self.parameterAsEnum(parameters, self.UNITS, context)][0]
        if chosen is not None:
            return [key for key, _label in las_units.UNIT_OVERRIDES].index(chosen)
        crs = self.parameterAsCrs(parameters, self.CRS, context)
        if crs is None or not crs.isValid():
            return 0
        return classifier_units(sources[0].name, las_info(sources[0], feedback), crs)

    def _classify_first(self, sources, output_folder, context, feedback, units=0) -> list:
        """The files classified with the Power lines classifier of the plugin. ``units``: its choice of
        input units."""
        import processing
        index, open_here = self._power_lines()
        if not open_here:
            raise QgsProcessingException(
                "This tool is free, but the Power lines classifier is a members' model, and it is locked on this "
                "computer. Unlock it with its licence key (plugin menu, \"Licence of the members' models\"), or "
                "classify the point cloud with a classifier that has a wire class, such as the free Airborne and "
                "Mobile mapping classifiers, then run this tool again. Nothing was written.")
        target = output_folder / "classified"
        out, taken = [], set()
        self._to_classify = len(sources)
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
                     "SUFFIX": suffix, "UNITS": units, "LOAD_AS_LAYER": False},
                    context=context, feedback=feedback, is_child_algorithm=True)
            except QgsProcessingException as exc:
                try:
                    target.rmdir()                          # only when it is empty
                except OSError:
                    _LOG.debug("The folder of the classified files is kept", exc_info=True)
                if feedback.isCanceled():
                    raise QgsProcessingException("Cancelled: no output was written.") from None
                raise QgsProcessingException(
                    f"{source.name} could not be classified first: {exc}\nThe Power lines classifier needs a computer "
                    "with an NVIDIA GPU. A point cloud classified on another computer, or by another program, works "
                    "here as well: it needs a class for the wires.") from exc
            path = Path(str(result.get("OUTPUT_FILE") or ""))
            if not path.is_file():
                raise QgsProcessingException(f"The Power lines classifier returned no file for {source.name}. "
                                             "Nothing was measured.")
            out.append(path)
            self._classified.append(path)
        return out

    def _sources(self, parameters, context, feedback, review):
        if self._input_text(parameters, context) or self._tile_entries(parameters, context):
            return self.point_clouds(parameters, context, feedback)
        state = _read(review / STATE)
        if not state.get("conductors"):
            raise QgsProcessingException(
                f"The checked result in {review} could not be read: {STATE} is damaged. Run the tool on the point cloud "
                "again. Nothing was written.")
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
            given, parameters = parameters, as_first_measured(parameters, review)
            for what, asked, kept in differences(self._parameters_to_repeat(given, context),
                                                 self._parameters_to_repeat(parameters, context)):
                if what in KEPT_CLASSES:
                    feedback.pushWarning(
                        f"The {what} stay those of the checked result ({kept}): its conductors were made from them. To use "
                        f"{asked}, run the tool on the point cloud without a checked result.")
        before = digest(review) if review is not None else None
        sources = self._sources(parameters, context, feedback, review)
        try:
            classes = self._classes(parameters, context)
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        unit, _label, to_m = DISTANCE_UNITS[self.parameterAsEnum(parameters, self.DISTANCE_UNIT, context)]

        def metres(name):
            return self.parameterAsDouble(parameters, name, context) * to_m

        if review is not None:
            changed = differences(self._parameters_to_repeat(parameters, context), settings_of(review))
            if (review / ASIDE).is_file():
                feedback.pushWarning(
                    f"The checked result in {review} has corrections that were not saved when QGIS closed: they are not "
                    "used"
                    + (". They are kept in a folder of their own, named at the end of this log. To use them, open that folder "
                       if same_folder(review, output_folder) else ". To use them, open that folder ")
                    + "with 'Open result...' in Check conductors, take them back, then click Update distances.")
            if changed:
                feedback.pushWarning(
                    "This run uses other settings than the checked result: "
                    + "; ".join(f"{what} {now} (it was {then})" for what, now, then in changed) + ".")
        self._refuse_own_files(sources, output_folder)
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
            refuse_unwritable(output_folder)
            self._refuse_other_files(output_folder, review)
            self._release(feedback, output_folder, DELIVERY)
            classify = self.parameterAsEnum(parameters, self.CLASSIFY, context)
            if classify == CLASSIFY_FIRST and review is None:
                sources = self._classify_first(sources, output_folder, context, feedback,
                                               units=self._input_units(parameters, context, feedback, sources))
            staging = new_folder(output_folder, ".powerlines_staging_")
            job = {
                "work": str(staging), "classes": classes, "near": near, "far": far,
                "ground_limit": metres(self.GROUND_LIMIT), "search": metres(self.SEARCH) or max(10.0, far),
                "trees": self.parameterAsBoolean(parameters, self.TREES, context) and bool(classes["vegetation"]),
                "tree_margin": metres(self.TREE_MARGIN), "extra_sag": metres(self.EXTRA_SAG),
                "swing": self.parameterAsDouble(parameters, self.SWING, context),
                "place_length": metres(self.PLACE_LENGTH) or 0.0,
                "near_points": self.parameterAsBoolean(parameters, self.WRITE_POINTS, context),
                "table_unit": unit,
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
    def _refuse_own_files(sources, output_folder) -> None:
        """The point cloud must not be a file this run replaces or removes."""
        own = {same_file_key(output_folder / name): name for name in DELIVERY}
        for source in sources:
            name = own.get(same_file_key(source))
            if name:
                raise QgsProcessingException(
                    f"The point cloud is {name} of the output folder, which this run would replace. Choose another output "
                    "folder, or the point cloud of the survey itself. Nothing was run.")

    @staticmethod
    def _refuse_other_files(output_folder, review=None) -> None:
        """Files with the names of this tool's results that it did not make
        are never replaced."""
        record, own = _read(output_folder / RECORD), set()
        if record.get("tool") == TOOL:
            own = set(record.get("files") or DELIVERY) | {RECORD}
        elif (output_folder / STATE).is_file():
            # Its record is gone or cannot be read, or another tool wrote its own.
            own = set(DELIVERY) - ({RECORD} if record else set())
        there = [name for name in DELIVERY if name not in own and (output_folder / name).exists()]
        if there:
            raise QgsProcessingException(
                f"The output folder holds files with the names of this tool's results that it did not make: "
                f"{', '.join(there)}. Choose another output folder, so that they are not replaced. Nothing was run."
                + ("" if review is None or not same_folder(review, output_folder) else
                   f" The corrections saved in {review} are used all the same when you choose that folder in 'Measure again "
                   "with the conductors checked in this result folder' (advanced parameters) and another output folder."))

    @staticmethod
    def _keep_corrections(output_folder, feedback, review=None, told=False) -> bool:
        """This run replaces a result that was corrected by hand and does not
        use its corrections: they are copied to a folder of their own first.
        (Not when they are those of ``review``, which it uses. ``told``: the
        user knows already that there are unsaved ones.) Returns
        whether there were unsaved ones, to be removed once the new files
        are in place."""
        state = _read(output_folder / STATE)
        unsaved = (output_folder / ASIDE).is_file()
        touched = corrected(state)
        if touched and review is not None and same_folder(review, output_folder):
            touched = 0
        if touched and review is not None:
            def answers(state):
                return ([(c.get("name"), c.get("status"), c.get("fit"), c.get("drawn"), c.get("curve"))
                         for c in state.get("conductors") or []],
                        [(s.get("name"), s.get("accepted") or []) for s in state.get("spans") or []])

            if answers(state) == answers(_read(Path(review) / STATE)):
                touched = 0
        if not touched and not unsaved:
            return False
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
        if unsaved and told:
            feedback.pushInfo(f"The corrections that were not saved when QGIS closed are kept in {kept}.")
        elif unsaved:
            feedback.pushWarning(
                "The output folder held corrections that were not saved when QGIS closed"
                + (f", and {touched} that were" if touched else "") + f". This run does not use them; they are kept in {kept}. "
                "To use them, open that folder with 'Open result...' in Check conductors, take them back, then click Update "
                "distances.")
        else:
            feedback.pushWarning(
                f"The output folder held corrections made by hand ({touched}). This run does not use them; they are kept in "
                f"{kept}. To measure with them, choose that folder in 'Measure again with the conductors checked in this "
                "result folder' (advanced parameters).")
        return unsaved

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
                    units = cloud_units(files[0], job["units"])
                    if job["units"] is None and not units.detected and crs.isValid() and not any(
                            las_header_crs(info).isValid() for info in files):
                        # The heights can have a unit of their own (a compound CRS).
                        found = las_units.units_from_wkt(self._wkt(crs))
                        if found is not None and not found.angular:
                            job["crs_units"] = [found.xy_to_m, found.z_to_m]
                            said = units_text(found.describe())
                        else:
                            job["units"] = units_of_crs(crs)
                            said = job["units"].replace("_", " ")
                        feedback.pushInfo(f"Units of the point cloud: {said} (from the CRS parameter; the file does not "
                                          "state them).")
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
                    reason = in_unit(text.split("NO_WIRE ", 1)[1].split("\n")[0], job["table_unit"])
            if attempt or classify != CLASSIFY_AUTO:
                raise QgsProcessingException(
                    f"{reason} Without wire points there is no conductor to find. Set 'Wire classes' "
                    "(advanced parameters) to the class of the conductors, or classify the point cloud "
                    "first with a classifier that has a wire class. Nothing was written.")
            _index, open_here = self._power_lines()
            if not open_here:
                locked = ("It is a members' model with a licence, and it is locked on this computer (plugin menu, \"Licence "
                          "of the members' models\"). Nothing was written.")
                if IN_THE_AIR in reason:
                    raise QgsProcessingException(
                        f"{reason} {repair_of(job['classes'])} Or classify the point cloud with a classifier made for power "
                        f"lines, such as the Power lines classifier of this plugin. {locked}")
                raise QgsProcessingException(
                    f"{reason} Set 'Wire classes' (advanced parameters) to the class of the conductors, or classify the "
                    "point cloud first. The free Airborne and Mobile mapping classifiers of this plugin have a wire class; "
                    "the Airborne classifier can take conductors, above all those of high lines, for buildings. The "
                    "Power lines classifier is made for power lines, and finds conductors, poles, "
                    f"vegetation, buildings and ground in one run. {locked}")
            feedback.pushWarning(f"{reason} The point cloud is classified first with the Power lines classifier.")
            sources[:] = self._classify_first(sources, output_folder, context, feedback,
                                              units=self._input_units(parameters, context, feedback, sources))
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
        outputs.write_csv(staging / SPANS_CSV, outputs.span_rows, state, places)
        outputs.write_csv(staging / PLACES_CSV, outputs.place_rows, state, places)
        feedback.setProgress(95)
        if self.parameterAsBoolean(parameters, self.WRITE_DXF, context):
            xy = abs(float(state["xy_to_m"]))
            insunits = (INSUNITS_METRES if abs(xy - 1.0) < 1e-9 else INSUNITS_FEET if abs(xy - 0.3048) < 0.001
                        else INSUNITS_NONE)
            outputs.write_drawing(staging / DRAWING, state, insunits)
            written.append(DRAWING)
        if job["near_points"]:
            written.append(NEAR_POINTS)
        name = file_stem(sources[0])
        if ".qgis-view" in name:
            name = name.split(".")[0]
        note = (self.parameterAsString(parameters, self.SURVEY_NOTE, context) or "").strip()
        if self.parameterAsBoolean(parameters, self.WRITE_REPORT, context):
            try:
                powerline_report.write_report(
                    staging / REPORT, Review(staging), unit, f"{name}: power line clearance", meaning(job, unit),
                    self._facts(summary, job, places, sources, crs), note, feedback.isCanceled)
            except ReviewError as exc:
                raise OutputError(str(exc)) from exc
            written.append(REPORT)
        record = {
            "tool": TOOL, "plugin": PLUGIN_NAME, "version": PLUGIN_VERSION,
            "inputs": [path.name for path in sources], "crs": crs.authid() or crs.description() or None,
            "crs_wkt": self._wkt(crs), "meaning": meaning(job, unit), "survey": note, "unit": outputs.UNIT_NAMES[unit],
            "settings": {
                "closest_distance": places.length(job["near"], 3), "second_distance": places.length(job["far"], 3),
                "lowest_height_above_ground": places.length(job["ground_limit"], 3),
                "measured_up_to": places.length(state["settings"]["search"], 3), "trees_that_could_reach": job["trees"],
                "tree_margin": places.length(job["tree_margin"], 3),
                "assumed_extra_sag": places.length(job["extra_sag"], 3), "assumed_swing_degrees": job["swing"],
                "longest_place": places.length(job["place_length"], 3), "classes": job["classes"],
                "conductors_from_a_review": bool(job["review"])},
            "counts": {key: summary[key] for key in (
                "spans", "spans_checked", "spans_part", "spans_to_check", "spans_missing", "spans_not", "spans_empty",
                "spans_part_cables", "spans_part_below", "spans_rejected", "trees_lost", "trees_guessed", "supports",
                "conductors", "rejected", "loose", "to_check", "wire_points", "wire_used",
                "wire_apart", "wire_objects", "air", "spans_air", "spans_side", "spans_assumed", "spans_unlisted", "spans_posts",
                "spans_goes_on", "places", "nearer", "ground_places",
                "trees", "own_returns", "own_returns_spans", "kinds", "unlisted")},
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
            unsaved = self._keep_corrections(output_folder, feedback, job["review"], told=True)
        else:
            unsaved = self._keep_corrections(output_folder, feedback, job["review"])
        self._publish(staging, output_folder, written, [n for n in DELIVERY if n not in written], feedback)
        if unsaved:
            # They are in the kept folder, and belong to the result that is gone.
            try:
                (output_folder / ASIDE).unlink()
            except OSError:
                _LOG.debug("The unsaved corrections stay in the folder too", exc_info=True)
        feedback.pushInfo(f"Written in {output_folder}: {', '.join(written)}.")
        self._classified = []
        if self.parameterAsBoolean(parameters, self.LOAD, context):
            self._load(context, output_folder / GEOPACKAGE, name, state, places)
        else:
            self._relabel(state, places)
        feedback.setProgress(100)
        return {self.OUTPUT: str(output_folder), self.GEOPACKAGE_FILE: str(output_folder / GEOPACKAGE),
                self.SPANS: int(summary["spans"]), self.CONDUCTORS: int(summary["conductors"]),
                self.PLACES: int(summary["places"]), self.NEARER: int(summary["nearer"]),
                self.LOW_GROUND: int(summary["ground_places"]),
                self.TO_CHECK: int(summary["to_check"])}

    def _relabel(self, state, places) -> None:
        """The layers of the run before come back with the new results: their
        legend names the distances of this run."""
        if self._layers is None:
            return
        words = {str(level): f"Closer than {places.length(state['settings'][key]):g} {places.unit}"
                 for level, key in ((1, "near"), (2, "far"))}
        for kept in self._layers.removed:
            if kept.get("xml") is None or not str(kept.get("source") or "").split("layername=")[-1].startswith(
                    ("close_places", "distance_lines")):
                continue
            entries = kept["xml"].elementsByTagName("category")
            for i in range(entries.count()):
                entry = entries.at(i).toElement()
                if entry.attribute("value") in words and entry.attribute("label").startswith("Closer than "):
                    entry.setAttribute("label", words[entry.attribute("value")])

    @staticmethod
    def _facts(summary, job, places, sources, crs) -> list:
        """The first table of the report: (name, value)."""
        unit = places.unit

        def text(metres, digits=2):
            return f"{places.length(metres, digits):g} {unit}"

        facts = [("Point cloud", ", ".join(path.name for path in sources[:6]) + (", ..." if len(sources) > 6 else "")),
                 ("CRS", crs.authid() or crs.description() or "none"),
                 ("Units of the point cloud", units_text(summary["units"].get("text") or "")
                  if summary["units"].get("detected") else
                  "not stated by the file: metres are assumed, and every distance is wrong when they are not"),
                 ("Distances set", f"{text(job['near'])} and {text(job['far'])}"
                  + {0: "", 1: " (one of them is the starting value of the tool, not a rule)",
                     2: ", the starting values of the tool, not a rule"}[len(starting_values(job, places.factor))]),
                 ("Found", f"{summary['conductors']} conductors ({text(summary['length'], 0)}) in {summary['spans']} "
                           f"spans, {summary['supports']} supports"),
                 ("Close places", f"{summary['places']}, of which {summary['nearer']} closer than {text(job['near'])}"),
                 ("Spans", f"{summary['spans_checked']} measured, {summary['spans_part']} partly measured, "
                           f"{summary['spans_to_check']} to check, {summary['spans_not']} not assessed"),
                 ("Position of the conductors", assumed_text(job, unit))]
        others = {code: found for code, found in summary["unlisted"].items() if found["points"] + found["at_support"]}
        if others:
            facts.append(("Close to a conductor and not measured, for their class", "; ".join(
                f"class {code}: {found['points'] + found['at_support']:,} points, the closest at "
                + text(min(value for value in (found["closest"], found["held"]) if value is not None))
                for code, found in sorted(others.items(), key=lambda item: int(item[0])))))
        if summary["loose"]:
            facts.append(("Short pieces of wire in no span, not measured",
                          f"{summary['loose']}: what is close to them is not in the result"))
        if summary["air"]["length"]:
            found = summary["air"]
            facts.append(("Rows of building points in the air, without a conductor",
                          f"{text(found['length'], 0)} in all, the longest ({text(found['longest'], 0)}) around x "
                          f"{found['x']:.0f}, y {found['y']:.0f}: conductors that a classifier took for a building look like "
                          "that, and a line or some of its cables can be missing in this result. A footbridge, a narrow "
                          "roof or a row of trees with the building class looks the same"))
        if summary["wire_apart"] >= max(50, 0.005 * summary["wire_points"]):
            facts.append(("Wire points on no conductor and along no span",
                          f"{summary['wire_apart']:,}: a line of which too little was seen may be missing"))
        facts.append(("Treetops that could reach a conductor by falling",
                      f"{summary['trees']}, looked for in {classes_in_words(job['classes']['vegetation'])}" if job["trees"]
                      else "not looked for in this run"))
        if job["ground_limit"]:
            facts.append(("Lowest height above ground asked for",
                          f"{text(job['ground_limit'])}; the ground is closer than that in "
                          f"{summary['ground_places']} place(s)"))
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

        def typed(metres):
            """A distance of the user, as it was typed."""
            return f"{round(metres * shown, 2):g} {unit}"

        def some(names, most=12):
            return ", ".join(names[:most]) + (", ..." if len(names) > most else "")

        units = summary["units"]
        feedback.pushInfo(
            f"{summary['conductors']} conductors ({text(summary['length'], 0)}) in {summary['spans']} spans, "
            f"{summary['supports']} supports. {100.0 * summary['wire_used'] / max(summary['wire_points'], 1):.1f} % "
            f"of the {summary['wire_points']:,} wire points are on a conductor.")
        if summary["wire_apart"] >= 50:
            share = 100.0 * summary["wire_apart"] / max(summary["wire_points"], 1)
            (feedback.pushWarning if share >= 0.5 else feedback.pushInfo)(
                f"Wire points that lie on no conductor and along no span: {summary['wire_apart']:,} ({share:.1f} %). "
                "Look at them in a 3D view: a line of which too little was seen is not in the result.")
        feedback.pushInfo(
            f"{summary['places']} places closer than {typed(job['far'])}, {summary['nearer']} of them closer than "
            f"{typed(job['near'])}. "
            + (f"{summary['trees']:,} treetops could reach a conductor by falling (a broad crown can give several). They were "
               f"looked for in {classes_in_words(job['classes']['vegetation'])}." if job["trees"]
               else "Treetops that could reach a conductor were not looked for."))
        if summary["ground_places"]:
            feedback.pushWarning(f"The ground is closer than {typed(job['ground_limit'])} to a conductor, the lowest height "
                                 f"you asked for, in {summary['ground_places']} place(s).")
        elif job["ground_limit"]:
            feedback.pushInfo(f"No ground point is closer than {typed(job['ground_limit'])} to a conductor.")
        feedback.pushInfo(meaning(job, unit))
        if summary["own_returns"]:
            named = summary["own_returns_spans"]
            feedback.pushInfo(
                f"Points that lie on a conductor but have another class: {summary['own_returns']:,}. They were taken for "
                "returns from the cable, because no other points of their class stand around them, and were not counted as "
                "objects." + (f" Those of vegetation or building classes are on: {', '.join(named[:12])}"
                              f"{', ...' if len(named) > 12 else ''}." if named else ""))
        if units.get("conflict"):
            feedback.pushWarning(f"Units of the point cloud: {units['conflict']}")
        if not units.get("detected"):
            feedback.pushWarning(
                "The point cloud does not state its units: metres are assumed. If its coordinates are in feet, "
                "every distance is wrong: set 'Units of the point cloud' (advanced parameters) and run again.")
        if not crs.isValid():
            feedback.pushWarning("The point cloud has no CRS, so the result layers have none: they will not "
                                 "line up with other maps. Set 'CRS of the point cloud' (advanced parameters).")
        kept = starting_values(job, shown)
        if len(kept) == 2:
            feedback.pushWarning(NOT_A_RULE.format(
                near=START_NEAR, far=START_FAR, unit=unit,
                also=f" ({job['near']:.2f} and {job['far']:.2f} m)" if unit != "m" else ""))
        elif kept:
            near = kept == ["near"]
            feedback.pushWarning(ONE_NOT_A_RULE.format(
                which="closest" if near else "second", value=START_NEAR if near else START_FAR, unit=unit,
                name="Closest distance" if near else "Second distance",
                also=f" ({job[kept[0]]:.2f} m)" if unit != "m" else ""))
        if summary["spans_not"]:
            feedback.pushWarning(
                f"Spans not assessed: {summary['spans_not']} of {summary['spans']}. Too little was seen there of the "
                "conductors, or of what is below them. Nothing listed on such a span does not mean that nothing is close "
                "(field 'note' of the spans).")
        if summary["spans_empty"]:
            feedback.pushWarning(
                f"Spans without any conductor: {summary['spans_empty']}. Two supports where a line seems to go on, and no "
                "conductor between them: look at the wire class there. Nothing was measured on these spans. Where no line "
                "hangs (a lamp or another pole behind the end of a line), choose the span in 'Check conductors' and click "
                "Reject.")
        if summary["spans_rejected"]:
            feedback.pushInfo(f"Spans whose conductors were all rejected in the review: {summary['spans_rejected']}. "
                              "Nothing was measured there.")
        if summary["rejected"]:
            feedback.pushInfo(f"Conductors rejected in the review and not measured: {summary['rejected']}.")
        if summary["spans_part_cables"]:
            feedback.pushWarning(
                f"Spans where a cable was measured in part only: {summary['spans_part_cables']}. It stops inside the point "
                "cloud or is drawn over a part of the span; what is close to the rest is not in the result (field 'note' "
                "of the spans).")
        if summary["spans_part_below"]:
            feedback.pushWarning(
                f"Spans where the ground, or anything at all, was not seen under a part of the cables: "
                f"{summary['spans_part_below']}. Their lowest height above ground is not known there (field 'note' of the "
                "spans).")
        if summary["spans_assumed"]:
            feedback.pushWarning(
                f"Spans whose support at the open end was not seen: {summary['spans_assumed']}. The assumed sag and swing are "
                "estimated there: distances and heights can be too small or too large (field 'note' of the spans).")
        if summary["spans_side"]:
            feedback.pushWarning(
                f"Spans with nothing scanned {typed(job['far'])} beside the cables, on one or both sides: "
                f"{summary['spans_side']}. The line runs along the edge of the point cloud there, or beside a hole in it: "
                "what is close there is not known (field 'note' of the spans). Add the other tiles of the survey if there "
                "are any.")
        if summary["air"]["length"]:
            found = summary["air"]
            feedback.pushWarning(
                f"Points of the building class hang in the air in long rows, {text(found['length'], 0)} in all, with nothing "
                f"for {text(4.0, 0)} or more below them. Conductors that a classifier took for a building look like that. No conductor was "
                "drawn there: a line, or some of its cables, can be missing from this result. (A footbridge, a narrow roof "
                "or a row of trees with the building class looks the same.) The longest row, "
                f"{text(found['longest'], 0)}, is around x {found['x']:.0f}, y {found['y']:.0f}: look at the building class "
                "there in a 3D view. " + repair_of(job["classes"])
                + (f" Spans beside such rows: {some(summary['spans_air'])}." if summary["spans_air"] else ""))
        if summary["spans_objects"]:
            names = summary["spans_objects"]
            feedback.pushWarning(
                f"Wire points that are not on a cable, closer than {typed(job['far'])} to a conductor: "
                f"{summary['wire_objects']:,}, on {', '.join(names[:12])}{', ...' if len(names) > 12 else ''}. A tree or a "
                "roof with the wire class looks like that: their distance was not measured.")
        if summary["spans_posts"]:
            feedback.pushWarning(
                f"Points of the pole class closer than {typed(job['far'])} to a conductor, away from its supports, on "
                f"{some(summary['spans_posts'])}. A lamp, another pole (also one of the line itself, where the cable does not "
                "bend) or a tree with the pole class looks like that. The field 'note' of the spans gives the place of the "
                "closest.")
        if summary["spans_goes_on"]:
            feedback.pushInfo(
                "Points of the pole class that go on from a support without a gap were taken for the support, up to about "
                f"{text(10.0, 0)} from it (stays, long arms), on {some(summary['spans_goes_on'])}. The crown of a tree with "
                "the pole class looks the same there.")
        if summary["class_13"]:
            feedback.pushInfo(
                f"The point cloud has {summary['class_13']:,} points of class 13, the shield or earth wire of the "
                "standard, which is in none of the lists. To have it measured as a cable, add 13 to 'Wire classes'.")
        self._say_unlisted(feedback, summary["unlisted"], summary["spans_unlisted"], typed(job["far"]), text)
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
        if not summary["conductors"]:
            return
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
                f"{text(2.0, 0)}: their height is taken from the nearest ground (field 'ground_seen': no).")
        if not summary["kinds"]["building"]:
            feedback.pushInfo("No point of the building classes lies near the lines.")
        if job["extra_sag"] or job["swing"]:
            feedback.pushWarning(
                "Assumed positions are included: "
                + " and ".join(([f"{typed(job['extra_sag'])} of extra sag"] if job["extra_sag"] else [])
                               + ([f"{job['swing']:g} degrees of swing to both sides"] if job["swing"] else []))
                + ". Distances and heights are the smallest over the surveyed position and all positions up to these; "
                  "the tool did not compute these values.")

    @staticmethod
    def _say_unlisted(feedback, unlisted, spans, far, text) -> None:
        """Points near the conductors that were not measured, for their class.
        ``spans``: the names of those where enough lie together for an object."""
        noise, insulators = {"7", "18"}, "16"
        known = noise | {insulators}

        def in_words(found, count, closest):
            most = 6
            return (", ".join(f"class {code} ({one[count]:,}, the closest at {text(one[closest], 2)})"
                              for code, one in found[:most])
                    + (f" and {len(found) - most} more classes" if len(found) > most else ""))

        listed = sorted(((code, found) for code, found in unlisted.items() if found["points"] and code not in known),
                        key=lambda item: item[1]["closest"])
        total = sum(found["points"] for _code, found in listed)
        words = in_words(listed, "points", "closest")
        if total >= 10:
            feedback.pushWarning(
                f"Points closer than {far} to a conductor whose class is in none of the lists were not measured: {words}"
                + (f". Enough of them for an object lie on {', '.join(spans[:12])}{', ...' if len(spans) > 12 else ''}"
                   if spans else "") + ". "
                "If they are vegetation, buildings or other objects, add their class numbers in the advanced "
                "parameters and run again; if they are cables, such as earth wires in class 13, add it to 'Wire classes'.")
        elif total:
            feedback.pushInfo(f"A few points close to a conductor were not measured, because their class is in none of "
                              f"the lists: {words}.")
        held = [(code, found) for code, found in unlisted.items() if found["at_support"] and code not in known]
        if held:
            words = in_words(sorted(held, key=lambda item: item[1]["held"]), "at_support", "held")
            feedback.pushWarning(
                f"Points of classes in none of the lists lie at a support (within {text(5.0, 0)} of it along the cable, or "
                f"where its insulators end) and close to a conductor: {words}. Insulators and arms often have no class of "
                "their own; vegetation there was not measured.")
        if insulators in unlisted:
            many = unlisted[insulators]["points"] + unlisted[insulators]["at_support"]
            feedback.pushInfo(f"{many:,} points close to a conductor are in class 16, the insulators of the standard, and "
                              "were not measured.")
        noisy = sum(unlisted[code]["points"] + unlisted[code]["at_support"] for code in noise if code in unlisted)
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
                ("spans", "spans", "spans"), ("treetops", "treetops that could reach the line", "trees"),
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
