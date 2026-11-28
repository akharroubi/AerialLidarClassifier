"""Processing algorithm: 3D building models (LoD2) from a point cloud.

``aeriallidar:buildings3d`` reconstructs a 3D model of every building
from a classified airborne LAS / LAZ file and a layer of building
footprints, and writes one CityJSON file and one GeoPackage.

The reconstruction itself is done by roofer, the program of the 3DBAG
project (3DGI and TU Delft, GNU GPL version 3). It is not part of the
plugin: its official release is downloaded at the first run, checked and
kept next to the plugin's environments (utils/roofer_program.py), and it
runs as a separate program. This file prepares what it reads, runs it,
and turns what it writes into the delivery (tools/buildings3d.py).

What is kept, as in the other tools:

  1. nothing runs inside QGIS's own Python but QGIS code;
  2. no input is modified, and nothing in the output folder is replaced
     unless this tool wrote it;
  3. the CRS comes from the point cloud; footprints in another CRS are
     reprojected to it, the points are never moved;
  4. every building gets a review flag with its reason, and buildings
     without a model are kept in the result and counted;
  5. Cancel stops roofer at once.
"""
import json
import logging
import os
import shutil
import time
from pathlib import Path

from qgis.core import (
    QgsCoordinateTransform,
    QgsFeatureRequest,
    QgsFillSymbol,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingOutputFile,
    QgsProcessingOutputNumber,
    QgsProcessingOutputVectorLayer,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsRuleBasedRenderer,
    QgsVectorLayer,
)

from ..core import roofer_config
from .polygon_class_algorithm import (
    _FILE, _FLAG_ADVANCED, _METERS, _NUMBER_DOUBLE, _NUMBER_INTEGER, _POLYGON_GEOMETRY,
)
from .tool_common import (
    POINT_CLOUD_FILTER, TOOLS_DIR, force_layer_name, las_info, point_cloud_crs,
    point_cloud_file, prepare_tools,
)

_LOG = logging.getLogger(__name__)

ENGINE = TOOLS_DIR / "buildings3d.py"
# (label, the levels of detail roofer writes)
LODS = (
    ("LoD 2.2: detailed roofs (sloped planes)", ("2.2",)),
    ("LoD 1.3: flat blocks at several heights", ("1.3",)),
    ("LoD 1.2: one flat block per building", ("1.2",)),
    ("LoD 1.2, 1.3 and 2.2 together", ("1.2", "1.3", "2.2")),
)
_MAX_JOBS = 8


def default_jobs(cores) -> int:
    """Jobs given to roofer: the cores of the computer, 8 at most, 2 at least."""
    return max(2, min(_MAX_JOBS, int(cores or 2)))


def replaceable(path) -> bool:
    """False when ``path`` exists and cannot be replaced now (open in a program)."""
    path = Path(path)
    if not path.exists():
        return True
    try:
        os.rename(path, path)
    except OSError:
        return False
    return True


def roofer_command(program, cloud, footprints, raw, lods, jobs, options) -> list:
    """The roofer command line of one run (every option explicit)."""
    cmd = [str(program), "--jobs", str(int(jobs)),
           "--bld-class", str(roofer_config.BUILDING_CLASS),
           "--grnd-class", str(roofer_config.GROUND_CLASS)]
    for lod in ("1.2", "1.3", "2.2"):
        flag = "lod" + lod.replace(".", "")
        cmd.append(f"--{flag}" if lod in lods else f"--no-{flag}")
    cmd += ["--id-attribute", "bid", "--polygon-source-layer", "footprints"]
    if options.get("srs"):
        cmd += ["--srs", str(options["srs"])]
    cmd += ["--complexity-factor", repr(float(options["complexity"])),
            "--plane-detect-epsilon", repr(float(options["plane_epsilon"])),
            "--plane-detect-min-points", str(int(options["plane_min_points"])),
            "--ceil-point-density", repr(float(options["density_cap"])),
            "--clip-terrain" if options["clip_terrain"] else "--no-clip-terrain",
            "--no-tiling"]
    return cmd + [str(cloud), str(footprints), str(raw)]


class _BuildingStyle(QgsProcessingLayerPostProcessorInterface):
    """Buildings: blue, the ones to review in orange, the ones without a
    model hatched in red."""

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        if not isinstance(layer, QgsVectorLayer):
            return
        root = QgsRuleBasedRenderer.Rule(None)
        root.appendChild(QgsRuleBasedRenderer.Rule(
            QgsFillSymbol.createSimple({"color": "201,215,240,180",
                                        "outline_color": "11,61,145,255",
                                        "outline_width": "0.4"}),
            filterExp='"modelled" = 1 AND coalesce("review", 0) = 0',
            label="Modelled, no automatic flag (not verified)"))
        root.appendChild(QgsRuleBasedRenderer.Rule(
            QgsFillSymbol.createSimple({"color": "253,174,97,190",
                                        "outline_color": "215,48,31,255",
                                        "outline_width": "0.7"}),
            filterExp='"modelled" = 1 AND coalesce("review", 0) = 1',
            label="Modelled, to review (see review_why)"))
        root.appendChild(QgsRuleBasedRenderer.Rule(
            QgsFillSymbol.createSimple({"color": "215,48,31,255", "style": "b_diagonal",
                                        "outline_color": "215,48,31,255",
                                        "outline_width": "0.7"}),
            filterExp='"modelled" = 0',
            label="No 3D model (see roof_type)"))
        layer.setRenderer(QgsRuleBasedRenderer(root))
        layer.triggerRepaint()


class _SurfaceStyle(QgsProcessingLayerPostProcessorInterface):
    """3D surfaces: roofs red, walls light grey, ground surfaces not drawn."""

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        if not isinstance(layer, QgsVectorLayer):
            return
        root = QgsRuleBasedRenderer.Rule(None)
        for kind, colour, outline, label in (
                ("WallSurface", "225,225,225,255", "150,150,150,255", "Wall"),
                ("RoofSurface", "214,69,65,255", "140,30,30,255", "Roof")):
            root.appendChild(QgsRuleBasedRenderer.Rule(
                QgsFillSymbol.createSimple({"color": colour, "outline_color": outline,
                                            "outline_width": "0.15"}),
                filterExp=f"\"type\" = '{kind}'", label=label))
        layer.setRenderer(QgsRuleBasedRenderer(root))
        layer.triggerRepaint()


class Buildings3DAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    FOOTPRINTS = "FOOTPRINTS"
    ID_FIELD = "ID_FIELD"
    LOD = "LOD"
    OUTPUT = "OUTPUT"
    LOAD_AS_LAYER = "LOAD_AS_LAYER"
    JOBS = "JOBS"
    COMPLEXITY = "COMPLEXITY"
    PLANE_EPSILON = "PLANE_EPSILON"
    PLANE_MIN_POINTS = "PLANE_MIN_POINTS"
    DENSITY_CAP = "DENSITY_CAP"
    CLIP_TERRAIN = "CLIP_TERRAIN"
    CRS = "CRS"
    ROOFER = "ROOFER"
    KEEP_RAW = "KEEP_RAW"
    BUILDINGS = "BUILDINGS"
    SURFACES = "SURFACES"
    CITYJSON = "CITYJSON"
    GEOPACKAGE = "GEOPACKAGE"
    MODELLED = "MODELLED"
    NOT_MODELLED = "NOT_MODELLED"
    TO_REVIEW = "TO_REVIEW"

    def __init__(self):
        super().__init__()
        self._post_processors = []      # Processing keeps weak references only

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "buildings3d"

    def displayName(self) -> str:  # noqa: N802
        return "3D buildings (LoD2)"

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("buildings3d")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("buildings3d")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Reconstructs a 3D model of every building (LoD 1.2, 1.3 or 2.2) from a "
                "classified airborne point cloud and building footprints, with roofer.")

    def shortHelpString(self) -> str:  # noqa: N802
        return (
            "<p>Builds a 3D model of each building from an airborne LiDAR point cloud and a "
            "layer of building footprints. The result is a <b>draft for expert review</b>: "
            "every building carries a review flag and the reason for it.</p>"
            "<p><b>What you need.</b> A LAS / LAZ file whose ground points are in class 2 "
            "and building points in class 6 (ASPRS codes; classify it first with the "
            "Airborne classifier if it is not), in a projected CRS in metres. And a polygon "
            "layer with one outline per building: the <i>wall footprint</i> or <i>roof "
            "outline</i> of the Building footprints tool, a cadastre or any other source. "
            "Footprints in another CRS are reprojected to the point cloud.</p>"
            "<p><b>Files written</b> in the output folder:</p><ul>"
            "<li><b>*_buildings.city.json</b>: every building as CityJSON 2.0;</li>"
            "<li><b>*_buildings.gpkg</b>, layer <b>buildings</b>: the outline used for each "
            "building with its heights, roof type, volume, fit to the points (<code>rmse</code>) "
            "and the review flag; layer <b>surfaces_3d</b>: each roof, wall and ground "
            "surface as a 3D polygon, with the slope and aspect of the roof planes.</li></ul>"
            "<p><b>Reading the result.</b> <code>modelled = 0</code>: no 3D model could be "
            "built (<code>roof_type</code> says why). <code>review = 1</code>: check the "
            "model; <code>review_why</code> and <code>review_hint</code> say what. The other "
            "buildings have <b>no automatic flag; they are not verified</b>. The model can be "
            "no better than the classification and the footprints it is given.</p>"
            f"<p><b>The reconstruction program.</b> This tool runs {roofer_config.CREDIT} "
            f"(<a href=\"{roofer_config.HOMEPAGE}\">{roofer_config.HOMEPAGE}</a>). It is "
            "not part of the plugin: its official release for your system (Windows 64-bit, "
            "Linux x86_64 or macOS on Apple silicon; 13 to 20 MB) is downloaded once at the "
            "first run and its checksum verified.</p>"
            "<p>No input is modified. The first run also adds one package to the plugin's "
            "tools environment.</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ, airborne, classified)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER))
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.FOOTPRINTS, "Building footprints", [QgsProcessing.TypeVectorPolygon]))
        self.addParameter(QgsProcessingParameterField(
            self.ID_FIELD, "Building identifier, from this field",
            parentLayerParameterName=self.FOOTPRINTS, optional=True))
        self.addParameter(QgsProcessingParameterEnum(
            self.LOD, "Level of detail", options=[label for label, _lods in LODS],
            defaultValue=0))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT, "Output folder"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD_AS_LAYER, "Load the result in QGIS when finished", defaultValue=True))
        advanced = [
            QgsProcessingParameterNumber(
                self.JOBS, "Parallel jobs (0 = automatic)", type=_NUMBER_INTEGER,
                defaultValue=0, minValue=0, maxValue=64),
            QgsProcessingParameterNumber(
                self.COMPLEXITY, "Roof complexity (0 = simple, 1 = detailed)",
                type=_NUMBER_DOUBLE, defaultValue=0.888, minValue=0.0, maxValue=1.0),
            QgsProcessingParameterNumber(
                self.PLANE_EPSILON, "Plane detection tolerance (m)", type=_NUMBER_DOUBLE,
                defaultValue=0.3, minValue=0.05, maxValue=2.0),
            QgsProcessingParameterNumber(
                self.PLANE_MIN_POINTS, "Minimum points per roof plane", type=_NUMBER_INTEGER,
                defaultValue=15, minValue=5, maxValue=1000),
            QgsProcessingParameterNumber(
                self.DENSITY_CAP, "Point density ceiling per building (points per m2)",
                type=_NUMBER_DOUBLE, defaultValue=20.0, minValue=1.0, maxValue=500.0),
            QgsProcessingParameterBoolean(
                self.CLIP_TERRAIN, "Cut the footprint where the points show ground "
                                   "(courtyards, passages)", defaultValue=True),
            QgsProcessingParameterCrs(
                self.CRS, "CRS of the point cloud (only if it has none)", optional=True),
            QgsProcessingParameterFile(
                self.ROOFER, "roofer program (empty = the version of the plugin)",
                behavior=_FILE, optional=True),
            QgsProcessingParameterBoolean(
                self.KEEP_RAW, "Keep the raw output of roofer (CityJSONSeq)",
                defaultValue=False),
        ]
        for parameter in advanced:
            parameter.setFlags(parameter.flags() | _FLAG_ADVANCED)
            self.addParameter(parameter)
        self.addOutput(QgsProcessingOutputVectorLayer(
            self.BUILDINGS, "Buildings", QgsProcessing.TypeVectorPolygon))
        self.addOutput(QgsProcessingOutputVectorLayer(
            self.SURFACES, "3D surfaces", QgsProcessing.TypeVectorPolygon))
        self.addOutput(QgsProcessingOutputFile(self.CITYJSON, "CityJSON file"))
        self.addOutput(QgsProcessingOutputFile(self.GEOPACKAGE, "GeoPackage"))
        self.addOutput(QgsProcessingOutputNumber(self.MODELLED, "Buildings with a 3D model"))
        self.addOutput(QgsProcessingOutputNumber(self.NOT_MODELLED, "Buildings without a 3D model"))
        self.addOutput(QgsProcessingOutputNumber(self.TO_REVIEW, "Buildings flagged for review"))

    # ------------------------------------------------------------------
    def _footprint_items(self, parameters, context, feedback, cloud_crs):
        """[{"wkb", "id"}] of the footprints, in the coordinates of the point cloud."""
        source = self.parameterAsSource(parameters, self.FOOTPRINTS, context)
        if source is None:
            raise QgsProcessingException("The footprint layer could not be read.")
        footprint_crs = source.sourceCrs()
        transform = None
        if footprint_crs.isValid() and footprint_crs != cloud_crs:
            transform = QgsCoordinateTransform(footprint_crs, cloud_crs, context.transformContext())
            feedback.pushInfo(
                f"Footprints are in {footprint_crs.authid() or footprint_crs.description()} and "
                f"the point cloud in {cloud_crs.authid() or cloud_crs.description()}: the "
                "footprints are reprojected to the point cloud (the points are not moved).")
        elif not footprint_crs.isValid():
            feedback.pushWarning(
                "The footprint layer has no CRS: its coordinates are used as they are, assumed "
                f"to be in {cloud_crs.authid() or cloud_crs.description()} like the point "
                "cloud. Assign its CRS in QGIS if that is not the case.")
        field = self.parameterAsString(parameters, self.ID_FIELD, context)
        index = source.fields().lookupField(field) if field else -1
        if field and index < 0:
            raise QgsProcessingException(f"The footprint layer has no field '{field}'.")
        items, skipped, empty_ids = [], 0, 0
        for feature in source.getFeatures(QgsFeatureRequest()):
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled.")
            geometry = feature.geometry()
            if (geometry is None or geometry.isNull() or geometry.isEmpty()
                    or geometry.type() != _POLYGON_GEOMETRY):
                skipped += 1
                continue
            geometry.convertToStraightSegment()
            if transform is not None:
                try:
                    geometry.transform(transform)
                except Exception as exc:
                    raise QgsProcessingException(
                        f"Footprint {feature.id()} could not be reprojected to the CRS of the "
                        f"point cloud ({exc}). Check the CRS of the footprint layer.") from exc
            identifier = ""
            if index >= 0:
                value = feature.attribute(index)
                identifier = "" if value is None else str(value).strip()
                if identifier in ("", "NULL"):
                    identifier = ""
                    empty_ids += 1
            items.append({"wkb": bytes(geometry.asWkb()).hex(),
                          "id": identifier or f"b{feature.id()}"})
        if skipped:
            feedback.pushWarning(f"{skipped} feature(s) of the footprint layer have no polygon "
                                 "geometry and are not used.")
        if empty_ids:
            feedback.pushWarning(f"{empty_ids} footprint(s) have an empty '{field}': they are "
                                 "numbered from their feature id.")
        if not items:
            raise QgsProcessingException(
                "No footprint to use: the layer (or its selection) has no polygon.")
        return items

    def _tool(self, python, mode, job, folder, feedback, what):
        """Run one step of tools/buildings3d.py; returns its RESULT object."""
        from ..utils.tool_process import ToolCancelled, run_tool, tool_environment

        job_file = Path(folder) / f"{mode}_job.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        lines = []

        def on_line(line):
            lines.append(line)
            if line.strip() and not line.startswith(("RESULT ", "ERROR ")):
                feedback.pushInfo(line)

        try:
            code = run_tool([python, str(ENGINE), mode, str(job_file)], on_line,
                            feedback.isCanceled, env=tool_environment(), cwd=str(folder))
        except ToolCancelled:
            raise QgsProcessingException("Cancelled.") from None
        except FileNotFoundError as exc:
            raise QgsProcessingException(
                f"The tools environment could not be started ({exc}).") from exc
        finally:
            try:
                job_file.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        result = None
        for line in reversed(lines):
            if line.startswith("RESULT "):
                try:
                    result = json.loads(line[len("RESULT "):])
                except ValueError:
                    result = None
                break
        if code != 0 or not isinstance(result, dict):
            reason = next((line[len("ERROR "):] for line in reversed(lines)
                           if line.startswith("ERROR ")), "")
            reason = reason.split(": ", 1)[-1] if reason else (
                " | ".join(line for line in lines[-6:] if line.strip()) or f"exit code {code}")
            raise QgsProcessingException(f"{what} failed: {reason}")
        return result

    def _run_roofer(self, cmd, program, raw, feedback):
        """Run roofer to its end; its messages go to the log. Returns the seconds."""
        import re
        from ..utils import roofer_program
        from ..utils.tool_process import ToolCancelled, run_tool

        ansi = re.compile(r"\x1b\[[0-9;]*m")
        prefix = re.compile(r"^\[[^\]]*\]\s*(\[stdout\]|\[stderr\])?\s*(\[\w+\])?\s*")
        tail, state = [], {"submitted": 0}

        def on_line(line):
            text = prefix.sub("", ansi.sub("", line)).strip()
            if not text:
                return
            tail.append(text)
            del tail[:-15]
            feedback.pushConsoleInfo("roofer: " + text)
            low = text.lower()
            if "cropping pointcloud" in low:
                feedback.setProgress(20)
            elif "analysing pointcloud" in low:
                feedback.setProgress(40)
            elif "submitted" in low and "for reconstruction" in low:
                found = re.search(r"submitted (\d+)", low)
                state["submitted"] = int(found.group(1)) if found else 0
                feedback.setProgress(45)
            elif state["submitted"] and "processed" in low and "buildings" in low:
                found = re.search(r"processed (\d+)", low)
                if found:
                    feedback.setProgress(45 + 35 * min(1.0, int(found.group(1)) / state["submitted"]))
            elif "finished reconstruction" in low:
                feedback.setProgress(80)

        started = time.monotonic()
        try:
            code = run_tool(cmd, on_line, feedback.isCanceled,
                            env=roofer_program.program_environment(program), cwd=str(raw))
        except ToolCancelled:
            raise QgsProcessingException("Cancelled: roofer was stopped.") from None
        except FileNotFoundError as exc:
            raise QgsProcessingException(f"roofer could not be started ({exc}).") from exc
        if code != 0:
            raise QgsProcessingException(
                f"roofer stopped with exit code {code}:\n" + "\n".join(tail[-8:]))
        return round(time.monotonic() - started, 1)

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from ..utils import roofer_program, tools_env

        source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
        output_folder = Path(self.parameterAsString(parameters, self.OUTPUT, context))
        output_folder.mkdir(parents=True, exist_ok=True)
        name = source_path.name
        for ending in (".copc.laz", ".laz", ".las"):
            if name.lower().endswith(ending):
                name = name[: -len(ending)]
                break
        record = output_folder / f"{name}_buildings_run.json"
        for existing in (f"{name}_buildings.city.json", f"{name}_buildings.gpkg"):
            if (output_folder / existing).exists() and not record.exists():
                raise QgsProcessingException(
                    f"The output folder already holds {existing}, which this tool did not "
                    "write (there is no run record next to it). Choose another output "
                    "folder: no file of yours is replaced.")
        # An earlier result of this tool is replaced. On Windows a file that is
        # open (its layers loaded in QGIS) cannot be: say so before the run.
        for existing in (f"{name}_buildings.city.json", f"{name}_buildings.gpkg"):
            if not replaceable(output_folder / existing):
                raise QgsProcessingException(
                    f"{existing} in the output folder is in use, probably by the layers of "
                    "an earlier run loaded in QGIS. Remove those layers from the project, or "
                    "choose another output folder.")
        lod_label, lods = LODS[self.parameterAsEnum(parameters, self.LOD, context)]

        # ---- the program, before any long step: a missing build is said at once
        feedback.setProgress(1)
        custom = self.parameterAsFile(parameters, self.ROOFER, context)
        try:
            if custom:
                program = Path(custom)
                if not program.is_file():
                    raise QgsProcessingException(f"The roofer program '{custom}' is not a file.")
                feedback.pushWarning(
                    f"Using the roofer given in the parameters ({program}), not the version "
                    f"the plugin was tested with ({roofer_config.VERSION}).")
            else:
                program = roofer_program.ensure(feedback.pushInfo, feedback.isCanceled)
            version = roofer_program.reported_version(program, feedback.isCanceled)
        except roofer_program.RooferUnavailable as exc:
            raise QgsProcessingException(str(exc)) from exc
        feedback.pushInfo(f"Reconstruction program: {version}.")
        if not custom and roofer_config.VERSION not in version:
            raise QgsProcessingException(
                f"The installed roofer reports '{version}', not version "
                f"{roofer_config.VERSION}. Delete the folder {roofer_program.install_dir()} "
                "and run the tool again.")
        feedback.setProgress(4)

        python = prepare_tools(
            feedback, packages=tuple(tools_env.BASE_PACKAGES) + tuple(roofer_config.PACKAGES),
            label="the package that writes the result (pyogrio)")
        feedback.setProgress(6)

        # ---- the point cloud: classes and CRS
        feedback.pushInfo("Reading the classes of the file...")
        info = las_info(source_path, feedback, classes=True)
        classes = {int(code): int(number) for code, number in (info.get("classes") or {}).items()}
        listed = ", ".join(f"{code}: {number:,}" for code, number in sorted(classes.items()))
        feedback.pushInfo(f"{int(info['points']):,} points; classes present: {listed or 'none'}.")
        if not classes.get(roofer_config.BUILDING_CLASS):
            raise QgsProcessingException(
                f"The file has no point in class {roofer_config.BUILDING_CLASS} (building), so "
                "no roof can be reconstructed. Classify it first with the Airborne classifier "
                "of the plugin, then run this tool on the classified file.")
        if not classes.get(roofer_config.GROUND_CLASS):
            feedback.pushWarning(
                f"The file has no point in class {roofer_config.GROUND_CLASS} (ground): the "
                "floor level of the buildings, and so their heights and volumes, will be "
                "unreliable.")
        declared = self.parameterAsCrs(parameters, self.CRS, context)
        cloud_crs, origin = point_cloud_crs(source_path, None, declared, info)
        if not cloud_crs.isValid():
            raise QgsProcessingException(
                "The point cloud has no coordinate reference system, so the footprints cannot "
                "be placed on it. Give its CRS in the advanced parameters.")
        if cloud_crs.isGeographic() or cloud_crs.mapUnits() != _METERS:
            raise QgsProcessingException(
                f"The point cloud is in {cloud_crs.authid() or cloud_crs.description()}, which "
                "is not a projected CRS in metres. Reproject the file first (Processing > "
                "Point cloud data management > Reproject).")
        feedback.pushInfo(f"Point cloud CRS: {cloud_crs.authid() or cloud_crs.description()} "
                          f"(from the {origin}).")
        bounds = info.get("bounds") or []
        if len(bounds) < 6:
            raise QgsProcessingException("The extent of the point cloud could not be read.")
        feedback.setProgress(10)

        # ---- footprints, written for roofer in the CRS of the point cloud
        items = self._footprint_items(parameters, context, feedback, cloud_crs)
        raw = output_folder / f"{name}_roofer_raw"
        if raw.exists():
            if not record.exists() and any(raw.iterdir()):
                raise QgsProcessingException(
                    f"The output folder already holds {raw.name}, which this tool did not "
                    "write. Choose another output folder.")
            shutil.rmtree(raw, ignore_errors=True)
        raw.mkdir(parents=True, exist_ok=True)
        keep_raw = self.parameterAsBoolean(parameters, self.KEEP_RAW, context)
        finished = False
        try:
            footprints = raw / "footprints.gpkg"
            wkt = cloud_crs.toWkt()
            prepared = self._tool(python, "footprints", {
                "items": items, "bounds": [bounds[0], bounds[1], bounds[3], bounds[4]],
                "crs_wkt": wkt, "epsg": None, "out": str(footprints)},
                raw, feedback, "The preparation of the footprints")
            feedback.pushInfo(f"Footprints given to roofer: {prepared['written']:,}.")
            if prepared.get("outside"):
                feedback.pushWarning(
                    f"{prepared['outside']:,} footprint(s) lie outside the point cloud and are "
                    "not modelled.")
            if prepared.get("invalid"):
                feedback.pushWarning(
                    f"{prepared['invalid']:,} footprint(s) have a geometry that could not be "
                    "repaired and are not modelled.")
            if prepared.get("split"):
                feedback.pushInfo(
                    f"{prepared['split']:,} multi-part footprint(s) were split: each part is "
                    "one building (identifier with a suffix _2, _3...).")
            feedback.setProgress(14)

            # ---- roofer
            jobs = self.parameterAsInt(parameters, self.JOBS, context)
            if jobs <= 0:
                jobs = default_jobs(os.cpu_count())
            options = {
                "complexity": self.parameterAsDouble(parameters, self.COMPLEXITY, context),
                "plane_epsilon": self.parameterAsDouble(parameters, self.PLANE_EPSILON, context),
                "plane_min_points": self.parameterAsInt(parameters, self.PLANE_MIN_POINTS, context),
                "density_cap": self.parameterAsDouble(parameters, self.DENSITY_CAP, context),
                "clip_terrain": self.parameterAsBoolean(parameters, self.CLIP_TERRAIN, context),
                # Only a point cloud without CRS needs it: roofer reads the others itself.
                "srs": (cloud_crs.authid() or wkt) if origin == "CRS parameter" else "",
            }
            results = raw / "out"
            results.mkdir(exist_ok=True)
            cmd = roofer_command(program, source_path, footprints, results, lods, jobs, options)
            feedback.pushInfo(f"Running roofer ({lod_label}, {jobs} jobs) on "
                              f"{prepared['written']:,} footprints...")
            seconds = self._run_roofer(cmd, program, raw, feedback)
            feedback.pushInfo(f"roofer finished in {seconds:.0f} s.")
            feedback.setProgress(82)

            # ---- delivery
            outcome = self._tool(python, "finish", {
                "raw": str(results), "out_dir": str(output_folder), "name": name,
                "id_field": "bid", "crs_wkt": wkt, "epsg": None, "source": source_path.name,
                "lods": " + ".join(lods), "roofer": version, "seconds": seconds,
                "parameters": {key: value for key, value in options.items() if key != "srs"}},
                raw, feedback, "The writing of the result")
            finished = True
        finally:
            if not (keep_raw and finished):
                shutil.rmtree(raw, ignore_errors=True)
        feedback.setProgress(96)

        geopackage = Path(outcome["geopackage"])
        cityjson = Path(outcome["cityjson"])
        if not geopackage.is_file() or not cityjson.is_file():
            raise QgsProcessingException(
                "The result files are missing after the run. Nothing is loaded; run the tool "
                "again.")
        modelled, missing = int(outcome["modelled"]), int(outcome["not_modelled"])
        to_review = int(outcome["review"])
        feedback.pushInfo(
            f"Buildings: {int(outcome['buildings']):,}; with a 3D model: {modelled:,}; roof "
            f"surfaces: {int(outcome['roof_surfaces']):,}.")
        if missing:
            feedback.pushWarning(
                f"{missing:,} building(s) have no 3D model (hatched in red in the layer "
                "'buildings'; the field roof_type says why).")
        if to_review:
            reasons = ", ".join(f"{code}: {count}" for code, count in
                                sorted((outcome.get("reasons") or {}).items()))
            feedback.pushWarning(
                f"{to_review:,} building(s) are flagged for review ({reasons}). The others "
                "have no automatic flag; they are not verified.")
        if modelled == 0:
            feedback.pushWarning(
                "No building was modelled. Check the building class of the point cloud, that "
                "the footprints lie on it, and its CRS.")
        feedback.pushInfo(f"CityJSON: {cityjson}")
        feedback.pushInfo(f"GeoPackage: {geopackage}")

        buildings_uri = f"{geopackage}|layername=buildings"
        surfaces_uri = f"{geopackage}|layername=surfaces_3d"
        if self.parameterAsBoolean(parameters, self.LOAD_AS_LAYER, context):
            self._load(geopackage, name, context)
        feedback.setProgress(100)
        return {self.BUILDINGS: buildings_uri, self.SURFACES: surfaces_uri,
                self.CITYJSON: str(cityjson), self.GEOPACKAGE: str(geopackage),
                self.OUTPUT: str(output_folder), self.MODELLED: modelled,
                self.NOT_MODELLED: missing, self.TO_REVIEW: to_review}

    def _load(self, geopackage, name, context):
        project = context.project()
        if project is None:
            return
        # The 2D layer with the review colours goes above the 3D surfaces.
        for layer, title, output, post, order in (
                ("surfaces_3d", f"{name}: 3D surfaces", self.SURFACES, _SurfaceStyle(), 1),
                ("buildings", f"{name}: buildings", self.BUILDINGS, _BuildingStyle(), 2)):
            self._post_processors.append(post)
            details = QgsProcessingContext.LayerDetails(title, project, output)
            details.setPostProcessor(post)
            force_layer_name(details)
            try:
                details.layerSortKey = order
            except AttributeError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            context.addLayerToLoadOnCompletion(f"{geopackage}|layername={layer}", details)
