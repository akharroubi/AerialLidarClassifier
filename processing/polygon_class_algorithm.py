"""Processing algorithm: give a class to the points inside polygons.

``aeriallidar:classfrompolygons`` writes a copy of a LAS / LAZ point cloud
in which the points inside (or outside) the polygons of a vector layer
have a chosen class: water from a hydrography layer, buildings from
footprints, any class from a land-cover layer with a class field.

This file is the QGIS side: it reads the parameters, brings the polygons
into the coordinates of the point cloud, and reports. The points are
processed by tools/polygon_classify.py in the plugin's own Python
environment (see utils/tool_process.py for why), which also holds the
guarantees on the output file.
"""
import json
import logging
import os
import tempfile
from pathlib import Path

from qgis.core import (
    QgsCoordinateTransform,
    QgsFeatureRequest,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterFile,
    QgsProcessingParameterString,
    QgsUnitTypes,
    QgsWkbTypes,
)

from ..utils.compat import scoped_enum
from .tool_common import (
    POINT_CLOUD_FILTER, check_output_folder, full_path, las_info, point_cloud_crs, point_cloud_file, prepare_tools,
    register_point_cloud_output, tool_output_lock,
)

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _NUMBER_INTEGER = _Qgis.ProcessingNumberParameterType.Integer
    _NUMBER_DOUBLE = _Qgis.ProcessingNumberParameterType.Double
    _FIELD_NUMERIC = _Qgis.ProcessingFieldParameterDataType.Numeric
    _METERS = _Qgis.DistanceUnit.Meters
    _POLYGON_GEOMETRY = _Qgis.GeometryType.Polygon
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
except AttributeError:
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _NUMBER_INTEGER = scoped_enum(QgsProcessingParameterNumber, "Type", "Integer")
    _NUMBER_DOUBLE = scoped_enum(QgsProcessingParameterNumber, "Type", "Double")
    _FIELD_NUMERIC = scoped_enum(QgsProcessingParameterField, "DataType", "Numeric")
    _METERS = scoped_enum(QgsUnitTypes, "DistanceUnit", "DistanceMeters")
    _POLYGON_GEOMETRY = scoped_enum(QgsWkbTypes, "GeometryType", "PolygonGeometry")

ENGINE = Path(__file__).resolve().parent.parent / "tools" / "polygon_classify.py"
MODES = ("inside", "outside")
# Before a reprojection, polygon edges are cut into pieces of this length:
# a straight edge in one CRS is a curve in another, and a long edge moved
# only by its two ends can be decimetres off in the middle.
_DENSIFY_METRES = 10.0
_DENSIFY_DEGREES = 0.0001


def parse_class_list(text):
    """[int] from "2, 1" or "2 1 8-10"; None for an empty text (all classes).
    Raises ValueError with what is wrong."""
    text = (text or "").strip()
    if not text:
        return None
    classes = set()
    for token in text.replace(";", ",").replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            first, _, last = token.partition("-")
            if not (first.strip().isdigit() and last.strip().isdigit()):
                raise ValueError(f"'{token}' is not a class or a range of classes")
            low, high = int(first), int(last)
            if low > high:
                raise ValueError(f"'{token}': the range goes down")
            classes.update(range(low, high + 1))
        elif token.isdigit():
            classes.add(int(token))
        else:
            raise ValueError(f"'{token}' is not a class number")
    bad = [value for value in classes if not 0 <= value <= 255]
    if bad:
        raise ValueError(f"class {bad[0]} is outside 0 to 255")
    return sorted(classes)


def feature_class(value):
    """The class (0..255) stored in an attribute; None for NULL.
    Raises ValueError for anything that is not a whole number in range."""
    if value is None:
        return None
    try:
        if hasattr(value, "isNull") and value.isNull():
            return None
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
    if isinstance(value, bool):
        raise ValueError(f"{value!r} is not a class number")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"'{value}' is not a class number") from None
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{value!r} is not a class number") from None
    if number != int(number):
        raise ValueError(f"{value} is not a whole number")
    number = int(number)
    if not 0 <= number <= 255:
        raise ValueError(f"class {number} is outside 0 to 255")
    return number


class ClassFromPolygonsAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    POLYGONS = "POLYGONS"
    TARGET_CLASS = "TARGET_CLASS"
    CLASS_FIELD = "CLASS_FIELD"
    SOURCE_CLASSES = "SOURCE_CLASSES"
    MODE = "MODE"
    BUFFER = "BUFFER"
    CRS = "CRS"
    OUTPUT = "OUTPUT"
    LOAD_AS_LAYER = "LOAD_AS_LAYER"
    CHANGED = "CHANGED"
    POINTS = "POINTS"

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "classfrompolygons"

    def displayName(self) -> str:  # noqa: N802
        return "Class from polygons"

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("polygon_class")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("polygon_class")

    def shortDescription(self) -> str:  # noqa: N802
        return "Gives a class to the points inside (or outside) the polygons of a vector layer."

    def shortHelpString(self) -> str:  # noqa: N802
        return (
            "<p>Writes a copy of a LAS / LAZ point cloud in which the points inside the "
            "polygons of a vector layer have a class you choose: water (9) from a "
            "hydrography layer, buildings (6) from footprints, or the classes of a "
            "land-cover layer read from one of its fields.</p>"
            "<p><b>What is tested.</b> The position of each point in plan (X, Y) against "
            "the polygons; heights are not used. A point exactly on an edge is inside. "
            "Holes are respected: an island drawn as a hole in a lake keeps its classes. "
            "With <i>Selected features only</i> ticked on the polygon layer, only the "
            "selection is used.</p>"
            "<p><b>Classes that may change.</b> Empty means every class. For water, "
            "consider <code>2</code> (ground) or <code>1, 2</code>: with every class, the "
            "points of a bridge, of trees hanging over the water or of a power line above "
            "it also become water, because the test is in plan only.</p>"
            "<p><b>Class from a field.</b> Each polygon gives the class stored in that "
            "field (a whole number from 0 to 255). Polygons with an empty value change "
            "nothing. Where polygons with different classes overlap, a point takes the "
            "class of the first of them in the layer order; the log lists such overlaps.</p>"
            "<p><b>Buffer.</b> Grows every polygon by this distance, in the units of the "
            "point cloud's CRS; a negative value shrinks them.</p>"
            "<p><b>Coordinate reference systems.</b> The polygons are reprojected to the "
            "CRS of the point cloud when the two differ; the point cloud is never "
            "reprojected. The CRS of the point cloud is read from the file. Fill "
            "<i>CRS of the point cloud</i> only for a file that has none.</p>"
            "<p><b>Output.</b> A new file with exactly the points of the input, in the "
            "same order, every other field unchanged. The input is never modified, and "
            "the output cannot be the input. Classes above 31 need a LAS 1.4 file (point "
            "format 6 or later).</p>"
            "<p>The log gives the number of points inside the polygons and the number "
            "that changed class, by former class. Check it: a count of zero usually "
            "means the polygons do not cover the file.</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER))
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.POLYGONS, "Polygons", [QgsProcessing.TypeVectorPolygon]))
        self.addParameter(QgsProcessingParameterNumber(
            self.TARGET_CLASS, "Class to give (9 = water, 6 = building)",
            type=_NUMBER_INTEGER, defaultValue=9, minValue=0, maxValue=255))
        self.addParameter(QgsProcessingParameterField(
            self.CLASS_FIELD, "Or the class of each polygon, from this field",
            parentLayerParameterName=self.POLYGONS, type=_FIELD_NUMERIC, optional=True))
        self.addParameter(QgsProcessingParameterString(
            self.SOURCE_CLASSES, "Classes that may change (empty = all; e.g. 2 or 1, 2)",
            defaultValue="", optional=True))
        self.addParameter(QgsProcessingParameterEnum(
            self.MODE, "Points to classify",
            options=["Inside the polygons", "Outside the polygons"], defaultValue=0))
        buffer_distance = QgsProcessingParameterNumber(
            self.BUFFER, "Buffer around the polygons (CRS units; negative shrinks)",
            type=_NUMBER_DOUBLE, defaultValue=0.0, minValue=-10000.0, maxValue=10000.0)
        buffer_distance.setMetadata({"widget_wrapper": {"decimals": 2}})
        self.addParameter(buffer_distance)
        crs = QgsProcessingParameterCrs(
            self.CRS, "CRS of the point cloud (only if it has none)", optional=True)
        crs.setFlags(crs.flags() | _FLAG_ADVANCED)
        self.addParameter(crs)
        self.addParameter(QgsProcessingParameterFileDestination(
            self.OUTPUT, "Output point cloud", "LAZ (*.laz);;LAS (*.las)"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD_AS_LAYER, "Load the result in QGIS when finished", defaultValue=True))
        self.addOutput(QgsProcessingOutputNumber(self.POINTS, "Points in the file"))
        self.addOutput(QgsProcessingOutputNumber(self.CHANGED, "Points that changed class"))

    # ------------------------------------------------------------------
    def _polygons(self, parameters, context, feedback, cloud_crs, target_class, field):
        """[{"wkb", "class", "label"}] in the coordinates of the point cloud."""
        source = self.parameterAsSource(parameters, self.POLYGONS, context)
        if source is None:
            raise QgsProcessingException("The polygon layer could not be read.")
        polygon_crs = source.sourceCrs()
        transform = None
        densify = 0.0
        if cloud_crs.isValid() and polygon_crs.isValid() and polygon_crs != cloud_crs:
            transform = QgsCoordinateTransform(polygon_crs, cloud_crs, context.transformContext())
            if polygon_crs.isGeographic():
                densify = _DENSIFY_DEGREES
            else:
                densify = _DENSIFY_METRES * QgsUnitTypes.fromUnitToUnitFactor(
                    _METERS, polygon_crs.mapUnits())
            feedback.pushInfo(
                f"Polygons are in {polygon_crs.authid() or polygon_crs.description()} and the "
                f"point cloud in {cloud_crs.authid() or cloud_crs.description()}: the polygons "
                "are reprojected to the point cloud (the points are not moved).")
        elif not polygon_crs.isValid() and cloud_crs.isValid():
            feedback.pushWarning(
                "The polygon layer has no CRS: its coordinates are used as they are, "
                f"assumed to be in {cloud_crs.authid() or cloud_crs.description()} like "
                "the point cloud. Assign its CRS in QGIS if that is not the case.")

        index = source.fields().lookupField(field) if field else -1
        if field and index < 0:
            raise QgsProcessingException(f"The polygon layer has no field '{field}'.")
        items, without_class, without_geometry = [], 0, 0
        total = max(1, source.featureCount())
        for position, feature in enumerate(source.getFeatures(QgsFeatureRequest())):
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled.")
            label = f"feature {feature.id()}"
            if index >= 0:
                try:
                    value = feature_class(feature.attribute(index))
                except ValueError as exc:
                    raise QgsProcessingException(
                        f"{label}: the field '{field}' holds {exc}. Every polygon needs a "
                        "whole class number from 0 to 255 there (or an empty value to "
                        "change nothing).") from exc
                if value is None:
                    without_class += 1
                    continue
            else:
                value = target_class
            geometry = feature.geometry()
            if geometry is None or geometry.isNull() or geometry.isEmpty():
                without_geometry += 1
                continue
            if geometry.type() != _POLYGON_GEOMETRY:
                without_geometry += 1
                continue
            # Curved geometries (CurvePolygon, MultiSurface) as straight segments:
            # the engine reads plain polygons.
            geometry.convertToStraightSegment()
            if transform is not None:
                if densify > 0:
                    geometry = geometry.densifyByDistance(densify)
                try:
                    geometry.transform(transform)
                except Exception as exc:
                    raise QgsProcessingException(
                        f"{label} could not be reprojected to the CRS of the point cloud "
                        f"({exc}). Check the CRS of the polygon layer.") from exc
            items.append({"wkb": bytes(geometry.asWkb()).hex(), "class": int(value),
                          "label": label})
            feedback.setProgress(2.0 * (position + 1) / total)
        if without_class:
            feedback.pushWarning(
                f"{without_class} polygon(s) have an empty value in '{field}': they change "
                "no point.")
        if without_geometry:
            feedback.pushWarning(f"{without_geometry} feature(s) have no polygon geometry "
                                 "and are not used.")
        if not items:
            raise QgsProcessingException(
                "No polygon to use: the layer (or its selection) has no polygon"
                + (f" with a class in '{field}'." if field else "."))
        return items

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        # The temporary files of a run are named after its output file: two
        # runs on one output file would clean up each other's.
        output = Path(full_path(self.parameterAsFileOutput(parameters, self.OUTPUT, context)))
        if output.suffix.lower() not in (".las", ".laz"):
            output = output.with_name(output.name + ".laz")
        check_output_folder(output)
        with tool_output_lock(output, "Class from polygons", "this output file", feedback):
            return self._process(parameters, context, feedback)

    @staticmethod
    def _stamp(path):
        """(size, modification time, file id) of ``path``; None when there is
        no such file, "unreadable" when the system does not say."""
        try:
            status = os.stat(path)
        except FileNotFoundError:
            return None
        except OSError:
            return "unreadable"
        return status.st_size, status.st_mtime_ns, status.st_ino

    @staticmethod
    def _outcome(name, before, after) -> str:
        """What became of the output file ``name``: the engine replaces it in
        one step with a complete file whose points it has checked, so it is
        either as before the run or the complete new result."""
        if "unreadable" in (before, after):
            return (f"The state of the output file {name} could not be read. It is either as "
                    "it was before the run or the complete new result: check it before you "
                    "use it. The input file is unchanged.")
        if after == before:
            return ("No output was written; " + ("the existing output file is unchanged"
                                                 if before is not None else
                                                 "there is no output file")
                    + ". The input file is unchanged.")
        if after is None:
            return f"The output file {name} is no longer in its folder. The input file is unchanged."
        return (f"The complete result had already replaced {name} (its points were checked "
                "before) when the run stopped. The input file is unchanged.")

    def _process(self, parameters, context, feedback):
        from ..utils.tool_process import ToolCancelled, run_tool

        source_path, layer = point_cloud_file(self, parameters, self.INPUT, context)
        python = prepare_tools(feedback)
        info = las_info(source_path, feedback)
        declared = self.parameterAsCrs(parameters, self.CRS, context)
        cloud_crs, origin = point_cloud_crs(source_path, layer, declared, info)
        target_class = self.parameterAsInt(parameters, self.TARGET_CLASS, context)
        field = self.parameterAsString(parameters, self.CLASS_FIELD, context)
        mode = MODES[self.parameterAsEnum(parameters, self.MODE, context)]
        buffer_distance = float(self.parameterAsDouble(parameters, self.BUFFER, context))
        try:
            source_classes = parse_class_list(
                self.parameterAsString(parameters, self.SOURCE_CLASSES, context))
        except ValueError as exc:
            raise QgsProcessingException(f"Classes that may change: {exc}. Write class "
                                         "numbers separated by commas, for example 1, 2.") from exc
        if mode == "outside" and field:
            raise QgsProcessingException(
                "'Outside the polygons' gives one class to every point outside, so the "
                "class field cannot be used with it. Empty the field or choose 'Inside "
                "the polygons'.")

        polygon_source = self.parameterAsSource(parameters, self.POLYGONS, context)
        polygon_crs = polygon_source.sourceCrs() if polygon_source is not None else None
        if not cloud_crs.isValid():
            if polygon_crs is not None and polygon_crs.isValid():
                raise QgsProcessingException(
                    f"'{source_path.name}' has no coordinate reference system, so the "
                    "polygons cannot be placed on it reliably. Set 'CRS of the point "
                    "cloud' (advanced parameters) to the CRS its coordinates are in.")
            feedback.pushWarning(
                "Neither the point cloud nor the polygon layer has a CRS: their "
                "coordinates are compared as they are. The result is only right if both "
                "are in the same system.")
        else:
            feedback.pushInfo(f"Point cloud CRS: {cloud_crs.authid() or cloud_crs.description()} "
                              f"(from the {origin}).")
            if buffer_distance and cloud_crs.isGeographic():
                raise QgsProcessingException(
                    "The point cloud is in geographic coordinates (degrees), so a buffer "
                    "distance has no fixed length. Set the buffer to 0, or buffer the "
                    "polygons in a projected CRS before running the tool.")
        if buffer_distance:
            unit = (QgsUnitTypes.toString(cloud_crs.mapUnits()) if cloud_crs.isValid()
                    else "units of the file")
            feedback.pushInfo(f"Buffer: {buffer_distance:g} {unit} around every polygon.")

        output = Path(full_path(self.parameterAsFileOutput(parameters, self.OUTPUT, context)))
        if output.suffix.lower() not in (".las", ".laz"):
            output = output.with_name(output.name + ".laz")

        items = self._polygons(parameters, context, feedback, cloud_crs, target_class, field)
        job = {
            "input": str(source_path), "output": str(output), "polygons": items,
            "mode": mode, "outside_class": target_class, "source_classes": source_classes,
            "buffer": buffer_distance,
        }
        if source_classes is not None:
            feedback.pushInfo("Classes that may change: "
                              + ", ".join(str(value) for value in source_classes) + ".")
        feedback.pushInfo(f"{len(items)} polygon(s); reading {source_path.name}...")

        state = {"result": None, "error": None, "warnings": 0}

        def on_line(line):
            line = line.strip()
            if not line:
                return
            try:
                message = json.loads(line)
            except ValueError:
                feedback.pushConsoleInfo(line)
                return
            if not isinstance(message, dict):
                feedback.pushConsoleInfo(line)
            elif "progress" in message:
                feedback.setProgress(2.0 + 0.98 * float(message["progress"]))
            elif "info" in message:
                feedback.pushInfo(str(message["info"]))
            elif "warning" in message:
                state["warnings"] += 1
                feedback.pushWarning(str(message["warning"]))
            elif "error" in message:
                state["error"] = str(message["error"])
            elif "result" in message:
                state["result"] = message["result"]

        before = self._stamp(output)
        with tempfile.TemporaryDirectory(prefix="alc_polygons_") as work:
            job_path = Path(work) / "job.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")
            try:
                code = run_tool([python, str(ENGINE), str(job_path)],
                                on_line, feedback.isCanceled, cwd=work,
                                warn=feedback.pushWarning)
            except ToolCancelled:
                if state["result"] is None:
                    self._remove_partial(output)
                    raise QgsProcessingException(
                        "Cancelled. " + self._outcome(output.name, before,
                                                      self._stamp(output))) from None
                # The engine had already finished and published its output
                # when Cancel arrived: report what exists.
                code = 0
                feedback.pushInfo("Cancel arrived after the output was complete: it is kept.")
            except FileNotFoundError as exc:
                raise QgsProcessingException(
                    f"The tools environment could not be started ({exc}).") from exc
        if code != 0 or state["result"] is None:
            self._remove_partial(output)
            reason = state["error"] or f"the engine stopped with code {code}"
            raise QgsProcessingException(
                f"{reason}\n" + self._outcome(output.name, before, self._stamp(output)))

        result = state["result"]
        points, changed = int(result["points"]), int(result["changed"])
        feedback.pushInfo(
            f"{points:,} points read; {int(result['inside_polygons']):,} inside the polygons; "
            f"{changed:,} changed class; {int(result['already_in_class']):,} already had the "
            f"class. {int(result['polygons_with_points'])} of {int(result['polygons_used'])} "
            f"polygon(s) contain points. {result['seconds']} s.")
        former = result.get("changed_by_source_class") or {}
        if former:
            feedback.pushInfo("Changed, by former class: " + ", ".join(
                f"class {key}: {int(value):,}" for key, value in former.items()) + ".")
        if changed == 0:
            feedback.pushWarning(
                "No point changed class. The output is a copy of the input. Check that "
                "the polygons cover the file and that 'Classes that may change' includes "
                "the classes present there.")
        feedback.pushInfo(f"Written: {output}")
        if self.parameterAsBoolean(parameters, self.LOAD_AS_LAYER, context):
            register_point_cloud_output(self, output, self.OUTPUT, context, feedback, info)
        return {self.OUTPUT: str(output), self.POINTS: points, self.CHANGED: changed}

    @staticmethod
    def _remove_partial(output: Path) -> None:
        """Temporary files of a stopped engine (it could not remove them itself)."""
        import glob
        pattern = f".{glob.escape(output.stem)}.partial-*{glob.escape(output.suffix)}"
        try:
            leftovers = list(output.parent.glob(pattern))
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
            return
        for leftover in leftovers:
            # One file that cannot be removed does not keep the others.
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
