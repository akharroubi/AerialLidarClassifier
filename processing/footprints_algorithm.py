"""Processing algorithm: building footprints from a point cloud.

``aeriallidar:buildingfootprints`` extracts building polygons from a LAS /
LAZ file and loads the delivery: the wall footprint, the roof outline,
the building points that gave no building, and the ordered review
worklist. A point cloud that is not classified is classified first with
the Airborne classifier of the plugin.

The extraction is the plugin's own code (tools/footprints, and its audit,
score and worklist tools in tools/footprint_tools). It needs packages
QGIS must not load into its own Python (geopandas, numba...), so it runs
as a separate program in the tools environment. This file prepares the
inputs, runs the steps one after the other, checks what they wrote, and
reports. Seven properties are kept:

  1. the extraction runs in its own interpreter (utils/tool_process.py);
  2. no input file is overwritten or deleted, and an output equal to an
     input is refused before anything runs;
  3. the CRS comes from the point cloud; the CRS parameter is only for a
     file without one, a contradicting CRS is refused and the reason is
     shown; nothing is reprojected;
  4. objects without a flag are labelled "No automatic flag (not
     verified)";
  5. the worklist and the rejected groups are loaded, not only the two
     building layers;
  6. Cancel stops the extraction and its worker processes;
  7. a delivery is used only when its verification record says ok.
"""
import json
import logging
import os
import sys
from pathlib import Path

from qgis.core import (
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
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsRuleBasedRenderer,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
)

from ..core import footprints_config as fp_config
from ..utils.compat import scoped_enum
from .tool_common import (
    POINT_CLOUD_FILTER, TOOLS_DIR, force_layer_name, las_header_crs, las_info,
    point_cloud_file, prepare_tools,
)

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _NUMBER_INTEGER = _Qgis.ProcessingNumberParameterType.Integer
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
except AttributeError:
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _NUMBER_INTEGER = scoped_enum(QgsProcessingParameterNumber, "Type", "Integer")
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")

CLASSIFICATION_AUTO, CLASSIFICATION_USE, CLASSIFICATION_FIRST = 0, 1, 2
# Memory one worker may commit on a dense tile (measured: a tile process
# with six workers committed 10 to 33 GB).
_GB_PER_WORKER = 5.0
_MAX_WORKERS = 8


def default_workers(available_bytes, cores) -> int:
    """Worker processes: one per 5 GB of free memory, at most one
    per core but one, at most 8, at least 1. The result does not depend
    on the number of workers; only the time and the memory do."""
    by_cores = max(1, min(_MAX_WORKERS, int(cores or 2) - 1))
    if not available_bytes:
        return min(by_cores, 2)
    by_memory = int((available_bytes / 1e9) // _GB_PER_WORKER)
    return max(1, min(by_cores, by_memory))


def is_unclassified(classes: dict) -> bool:
    """True when every point is in class 0 or 1 (never classified /
    unclassified): the file carries no classification to use."""
    return bool(classes) and all(int(code) in (0, 1) for code in classes)


# ---------------------------------------------------------------------------
# Styling of the loaded layers (main thread, after the run)
# ---------------------------------------------------------------------------

class _BuildingStyle(QgsProcessingLayerPostProcessorInterface):
    """Wall footprint: blue fill, objects to review in orange with a red
    outline. Roof outline: dashed blue outline, no fill."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        if not isinstance(layer, QgsVectorLayer):
            return
        if self.kind == "roof":
            symbol = QgsFillSymbol.createSimple({
                "color": "0,0,0,0", "outline_color": "26,115,232,255",
                "outline_width": "0.35", "outline_style": "dash"})
            # A new renderer, not a new symbol in the old one: the layer
            # then tells the legend that its style changed.
            layer.setRenderer(QgsSingleSymbolRenderer(symbol))
        else:
            root = QgsRuleBasedRenderer.Rule(None)
            root.appendChild(QgsRuleBasedRenderer.Rule(
                QgsFillSymbol.createSimple({"color": "201,215,240,180",
                                            "outline_color": "11,61,145,255",
                                            "outline_width": "0.4"}),
                filterExp='coalesce("review", 0) = 0',
                label="No automatic flag (not verified)"))
            root.appendChild(QgsRuleBasedRenderer.Rule(
                QgsFillSymbol.createSimple({"color": "253,174,97,190",
                                            "outline_color": "215,48,31,255",
                                            "outline_width": "0.7"}),
                filterExp='coalesce("review", 0) = 1',
                label="To review (see review_why)"))
            layer.setRenderer(QgsRuleBasedRenderer(root))
        layer.triggerRepaint()


class _OutlineStyle(QgsProcessingLayerPostProcessorInterface):
    """Rejected groups and the worklist: dotted outline only."""

    def __init__(self, colour):
        super().__init__()
        self.colour = colour

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        if isinstance(layer, QgsVectorLayer):
            layer.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple({
                "color": "0,0,0,0", "outline_color": self.colour,
                "outline_width": "0.6", "outline_style": "dot"})))
            layer.triggerRepaint()


def _layer_names(geopackage) -> list:
    probe = QgsVectorLayer(str(geopackage), "probe", "ogr")
    if not probe.isValid():
        return []
    return [entry.split("!!::!!")[1] for entry in probe.dataProvider().subLayers()]


class BuildingFootprintsAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    CLASSIFICATION = "CLASSIFICATION"
    OUTPUT = "OUTPUT"
    AUDIT = "AUDIT"
    WORKERS = "WORKERS"
    CORE = "CORE"
    CRS = "CRS"
    CRS_OVERRIDE = "CRS_OVERRIDE"
    PARAMS = "PARAMS"
    SHAPEFILES = "SHAPEFILES"
    LOAD_AS_LAYER = "LOAD_AS_LAYER"
    WALL = "WALL"
    ROOF = "ROOF"
    GEOPACKAGE = "GEOPACKAGE"
    BUILDINGS = "BUILDINGS"
    TO_REVIEW = "TO_REVIEW"

    def __init__(self):
        super().__init__()
        self._post_processors = []      # Processing keeps weak references only
        self._last_lines = []

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "buildingfootprints"

    def displayName(self) -> str:  # noqa: N802
        return "Building footprints"

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("footprints")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("footprints")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Vectorises buildings from an airborne point cloud: wall footprint, roof "
                "outline and an ordered review worklist.")

    def shortHelpString(self) -> str:  # noqa: N802
        return (
            "<p>Extracts building polygons from an airborne LiDAR point cloud. The result "
            "is a <b>draft for expert review</b> with an ordered worklist, not a finished "
            "product.</p>"
            "<p><b>Classification.</b> The tool outlines the points of the building "
            "class (6) and uses the ground class (2) for heights, as in the ASPRS standard "
            "codes. <i>Automatic</i> uses the "
            "classes of the file, and classifies the file first with the plugin's "
            "Airborne classifier only when it has none (every point in class 0 or 1). "
            "Choose <i>Classify first</i> for a file whose classes are partial (ground "
            "only, for example). A wrong building class gives a wrong footprint: the "
            "tool cannot correct the classification.</p>"
            "<p><b>Layers written</b> (GeoPackage, in the CRS of the point cloud; "
            "nothing is reprojected):</p><ul>"
            "<li><b>wall_footprint</b>: the estimated facade line, the main product;</li>"
            "<li><b>roof_outline</b>: the roof edge, eaves included;</li>"
            "<li><b>rejected_groups</b>: building points that gave no building, with the "
            "reason;</li>"
            "<li><b>review_queue</b>: one row per task, in the order to review them.</li>"
            "</ul>"
            "<p><b>Reading the result.</b> Objects with <code>review = 1</code> are drawn "
            "in orange; <code>review_why</code> and <code>review_hint</code> say why and "
            "what to check. The other objects have <b>no automatic flag; they are not "
            "verified</b>.</p>"
            "<p><b>Coordinate reference system.</b> It is read from the file, which must "
            "be in a projected CRS in metres. Fill <i>CRS</i> only for a file that has "
            "none; a CRS that contradicts the file or its coordinates is refused.</p>"
            "<p><b>One file per run.</b> For a tile of a mosaic, give the tile with about "
            "30 m of neighbouring points and set <i>Core extent</i> to the tile without "
            "that margin, so buildings on a tile edge are exported once.</p>"
            "<p><b>Memory and time.</b> A dense 1 km tile takes minutes to more than an "
            "hour (glasshouse districts are the slowest). Each worker can use several GB; "
            "the default number of workers follows the free memory of the computer.</p>"
            "<p><b>Limits.</b> The method was checked against official building "
            "registries on a limited number of areas. Your data, and classifications "
            "produced by this plugin, may behave differently: review the result "
            "accordingly. Terraced houses under one "
            "roof come out as one block; structures lower than 1 m are listed, not "
            "outlined.</p>"
            "<p>The input file is never modified. The first run adds the packages the "
            "tool needs to the plugin's tools environment (about 400 MB, no admin "
            "rights).</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ, airborne)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER))
        self.addParameter(QgsProcessingParameterEnum(
            self.CLASSIFICATION, "Classification of the point cloud",
            options=["Automatic (classify first if it has no classes)",
                     "Use the classes of the file",
                     "Classify first (Airborne classifier)"],
            defaultValue=CLASSIFICATION_AUTO))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT, "Output folder"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.AUDIT, "Audit: find building points left without output",
            defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD_AS_LAYER, "Load the result in QGIS when finished", defaultValue=True))
        advanced = [
            QgsProcessingParameterNumber(
                self.WORKERS, "Worker processes (0 = automatic)",
                type=_NUMBER_INTEGER, defaultValue=0, minValue=0, maxValue=64),
            QgsProcessingParameterExtent(
                self.CORE, "Core extent (mosaic tile without its margin)",
                optional=True),
            QgsProcessingParameterCrs(
                self.CRS, "CRS (only if the file has none)", optional=True),
            QgsProcessingParameterBoolean(
                self.CRS_OVERRIDE, "The CRS in the file is wrong: use the one above",
                defaultValue=False),
            QgsProcessingParameterFile(
                self.PARAMS, "Extraction parameters (JSON file)", behavior=_FILE,
                optional=True, fileFilter="JSON (*.json)"),
            QgsProcessingParameterBoolean(
                self.SHAPEFILES, "Also write the two building layers as Shapefiles",
                defaultValue=False),
        ]
        for parameter in advanced:
            parameter.setFlags(parameter.flags() | _FLAG_ADVANCED)
            self.addParameter(parameter)
        self.addOutput(QgsProcessingOutputVectorLayer(
            self.WALL, "Wall footprint", QgsProcessing.TypeVectorPolygon))
        self.addOutput(QgsProcessingOutputVectorLayer(
            self.ROOF, "Roof outline", QgsProcessing.TypeVectorPolygon))
        self.addOutput(QgsProcessingOutputFile(self.GEOPACKAGE, "Delivery (GeoPackage)"))
        self.addOutput(QgsProcessingOutputNumber(self.BUILDINGS, "Buildings"))
        self.addOutput(QgsProcessingOutputNumber(self.TO_REVIEW, "Buildings flagged for review"))

    # ------------------------------------------------------------------
    def _run(self, cmd, feedback, cwd, allowed=(0,), what="The extraction"):
        """Run one step in the tools environment; its output goes to the
        log. Returns the exit code when it is in ``allowed``; raises
        otherwise with the last lines of the output (the step's own
        message)."""
        from ..utils import tools_env
        from ..utils.tool_process import ToolCancelled, run_tool, tool_environment

        env = tool_environment(TOOLS_DIR)
        # Compiled routines are cached next to the environment, not in the
        # plugin folder.
        env["NUMBA_CACHE_DIR"] = os.path.join(tools_env.tools_dir(), "numba_cache")

        lines = []
        self._last_lines = lines

        def on_line(line):
            lines.append(line)
            if line.strip():
                feedback.pushConsoleInfo(line)

        try:
            code = run_tool(cmd, on_line, feedback.isCanceled, env=env, cwd=str(cwd))
        except ToolCancelled:
            raise QgsProcessingException(
                "Cancelled: the extraction and its worker processes were stopped.") from None
        except FileNotFoundError as exc:
            raise QgsProcessingException(
                f"The tools environment could not be started ({exc}).") from exc
        if code not in allowed:
            tail = "\n".join(line for line in lines[-25:] if line.strip())
            if code == 2:
                raise QgsProcessingException(
                    f"{what} refused the input; nothing was written.\n{tail}")
            raise QgsProcessingException(f"{what} failed (exit code {code}).\n{tail}")
        return code

    def _classify_first(self, source_path, output_folder, context, feedback):
        """Classify ``source_path`` with the Airborne classifier; returns the
        classified file (in <output>/classified)."""
        import processing

        target = output_folder / "classified"
        feedback.pushInfo(
            f"Classifying {source_path.name} with the Airborne classifier first "
            f"(result in {target})...")
        try:
            result = processing.run(
                "aeriallidar:classify_point_cloud",
                {"INPUT": str(source_path), "CLASSIFIER": 0, "OUTPUT_FOLDER": str(target),
                 "SUFFIX": "_classified", "LOAD_AS_LAYER": False},
                context=context, feedback=feedback, is_child_algorithm=True)
        except QgsProcessingException as exc:
            raise QgsProcessingException(
                f"The point cloud could not be classified first: {exc}\nClassify it with "
                "the Airborne classifier of the plugin (or another tool), then run this "
                "tool with 'Use the classes of the file'.") from exc
        classified = Path(str(result.get("OUTPUT_FILE") or ""))
        if not classified.is_file():
            raise QgsProcessingException(
                "The Airborne classifier returned no file; the footprints were not extracted.")
        return classified

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from ..core.memory import available_memory_bytes
        from ..utils import tools_env

        source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
        mode = self.parameterAsEnum(parameters, self.CLASSIFICATION, context)
        scheme = fp_config.SCHEME
        output_folder = Path(self.parameterAsString(parameters, self.OUTPUT, context))
        output_folder.mkdir(parents=True, exist_ok=True)
        name = source_path.name
        for ending in (".copc.laz", ".laz", ".las"):
            if name.lower().endswith(ending):
                name = name[: -len(ending)]
                break
        for existing in (f"{name}.gpkg", f"{name}_delivery.gpkg"):
            if (output_folder / existing).exists() and not (
                    output_folder / f"{name}_run.json").exists():
                raise QgsProcessingException(
                    f"The output folder already holds {existing}, which this tool did not "
                    "write (there is no run record next to it). Choose another output "
                    "folder: no file of yours is replaced.")

        feedback.setProgress(1)
        if sys.version_info < fp_config.MIN_PYTHON:
            raise QgsProcessingException(
                f"The Building footprints tool needs Python {fp_config.MIN_PYTHON[0]}."
                f"{fp_config.MIN_PYTHON[1]} or later; this QGIS runs Python "
                f"{sys.version_info.major}.{sys.version_info.minor}. Use a more recent QGIS.")
        python = prepare_tools(
            feedback, packages=tuple(tools_env.BASE_PACKAGES) + tuple(fp_config.PACKAGES),
            label="the packages of the footprint tool (about 400 MB on disk)")
        tools = TOOLS_DIR / "footprint_tools"
        feedback.setProgress(4)

        # ---- Which classification the extraction reads ----------------------
        classify = mode == CLASSIFICATION_FIRST
        if mode == CLASSIFICATION_AUTO:
            feedback.pushInfo("Reading the classes of the file...")
            info = las_info(source_path, feedback, classes=True)
            classes = info.get("classes") or {}
            listed = ", ".join(f"{code}: {int(number):,}" for code, number in classes.items())
            feedback.pushInfo(f"{int(info['points']):,} points; classes present: {listed or 'none'}.")
            if is_unclassified(classes):
                classify = True
                feedback.pushInfo("The file has no classification (every point is in class "
                                  "0 or 1): it is classified first.")
            elif str(fp_config.BUILDING_CLASS) not in classes:
                feedback.pushWarning(
                    f"The file has classes but no point in class {fp_config.BUILDING_CLASS} "
                    "(building): no footprint can be extracted from its classification. If "
                    "the file is only partly classified (ground only, for example), run "
                    "again with 'Classify first with the Airborne classifier'.")
        cloud_file = source_path
        if classify:
            cloud_file = self._classify_first(source_path, output_folder, context, feedback)
            feedback.pushWarning(
                "These footprints come from the plugin's own classification of the file: "
                f"check the building class of {cloud_file.name} before relying on the "
                "outlines.")
        feedback.setProgress(15)

        # ---- Extraction -----------------------------------------------------
        workers = self.parameterAsInt(parameters, self.WORKERS, context)
        if workers <= 0:
            available = available_memory_bytes()
            workers = default_workers(available, os.cpu_count())
            memory = f"{available / 1e9:.0f} GB of free memory" if available else "unknown free memory"
            feedback.pushInfo(f"Workers: {workers} (automatic: {memory}, {os.cpu_count()} cores).")
        formats = "gpkg,shp" if self.parameterAsBoolean(parameters, self.SHAPEFILES,
                                                        context) else "gpkg"
        cmd = [python, "-m", "footprints.cli", "extract", str(cloud_file), "-o",
               str(output_folder), "--scheme", scheme, "--name", name, "--formats", formats,
               "--workers", str(workers)]
        crs = self.parameterAsCrs(parameters, self.CRS, context)
        if crs.isValid():
            if not crs.authid().upper().startswith("EPSG:"):
                raise QgsProcessingException(
                    f"Only an EPSG CRS can be given ({crs.authid() or crs.description()}).")
            cmd += ["--epsg", crs.authid().split(":")[1]]
            if self.parameterAsBoolean(parameters, self.CRS_OVERRIDE, context):
                cmd.append("--crs-override")
                feedback.pushWarning("The CRS of the file is declared wrong: the CRS given "
                                     f"({crs.authid()}) is used instead.")
        elif self.parameterAsBoolean(parameters, self.CRS_OVERRIDE, context):
            raise QgsProcessingException(
                "'The CRS in the file is wrong' is ticked but no CRS is given.")
        if parameters.get(self.CORE):
            # The extent may come from the map canvas, in the CRS of the
            # project: bring it into the coordinates of the point cloud.
            cloud_crs = crs if crs.isValid() else las_header_crs(
                las_info(cloud_file, feedback))
            if cloud_crs.isValid():
                extent = self.parameterAsExtent(parameters, self.CORE, context, cloud_crs)
            else:
                if self.parameterAsExtentCrs(parameters, self.CORE, context).isValid():
                    raise QgsProcessingException(
                        "The core extent has a CRS but the point cloud has none, so the "
                        "extent cannot be placed on it. Give the CRS of the point cloud "
                        "(advanced parameters).")
                extent = self.parameterAsExtent(parameters, self.CORE, context)
            if not extent.isNull() and not extent.isEmpty():
                cmd += ["--core", repr(extent.xMinimum()), repr(extent.yMinimum()),
                        repr(extent.xMaximum()), repr(extent.yMaximum())]
        overrides = self.parameterAsFile(parameters, self.PARAMS, context)
        if overrides:
            cmd += ["--params", overrides]
        feedback.pushInfo(f"Extracting buildings from {cloud_file.name} "
                          f"; this can take a long time on a dense tile...")
        self._run(cmd, feedback, output_folder)
        feedback.setProgress(75)

        verification = output_folder / f"{name}_verification.json"
        delivery = output_folder / f"{name}.gpkg"
        try:
            verified = json.loads(verification.read_text(encoding="utf-8")).get("ok") is True
        except (OSError, ValueError):
            verified = False
        if not verified or not delivery.is_file():
            raise QgsProcessingException(
                f"The extraction finished but its delivery is not verified ({verification.name} "
                "is missing or does not say ok). Nothing is loaded; run the tool again.")
        run_record = {}
        try:
            run_record = json.loads((output_folder / f"{name}_run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            feedback.pushWarning(f"{name}_run.json could not be read.")

        # ---- Audit, score and worklist, in this order, in one process ---------
        final = output_folder / f"{name}_delivery.gpkg"
        cmd = [python, str(tools / "finish.py"), "--delivery", str(delivery), "--points",
               str(cloud_file), "--scheme", scheme, "--final", str(final)]
        if self.parameterAsBoolean(parameters, self.AUDIT, context):
            cmd.append("--audit")
        self._run(cmd, feedback, output_folder, what="The audit and worklist step")
        outcome = {}
        for line in reversed(self._last_lines):
            if line.startswith("FINISH "):
                try:
                    outcome = json.loads(line[len("FINISH "):])
                except ValueError:
                    outcome = {}
                break
        if not final.is_file():
            raise QgsProcessingException(
                f"The worklist step finished but {final.name} is missing. Nothing is loaded; "
                "run the tool again.")
        if outcome.get("audit_patches"):
            feedback.pushWarning(
                "The audit found building points without any output. They are in "
                "'rejected_groups' (reason audit_unexplained) and at the top of the "
                "worklist as possible misses.")
        feedback.setProgress(96)

        # ---- Report ---------------------------------------------------------
        buildings = int(run_record.get("n_buildings") or 0)
        located = QgsVectorLayer(f"{final}|layername=rejected_groups", "rejected", "ogr")
        rejected = int(located.featureCount()) if located.isValid() else 0
        feedback.pushInfo(
            f"Buildings: {buildings:,}; ground available: {run_record.get('ground_supported')}; "
            f"groups of building points without a building: {rejected:,} (layer "
            "'no building here', with the reason of each).")
        if run_record.get("errors"):
            feedback.pushWarning(
                f"{run_record['errors']} building group(s) failed during the extraction; they are "
                f"listed in rejected_groups (reason error) and in {name}_run.json.")
        if run_record.get("ground_supported") is False:
            feedback.pushWarning(
                "No ground class was available: heights above ground could not be "
                "computed (flag GROUND_UNSUPPORTED). Check that ground points are in class 2.")
        if buildings == 0:
            feedback.pushWarning(
                f"No building was extracted ({run_record.get('note') or 'no building points'}). "
                f"Check that the file has points in class {fp_config.BUILDING_CLASS} "
                "(ASPRS building).")
        to_review = 0
        wall_uri = f"{final}|layername=wall_footprint"
        roof_uri = f"{final}|layername=roof_outline"
        probe = QgsVectorLayer(wall_uri, "wall", "ogr")
        if probe.isValid() and probe.fields().lookupField("review") >= 0:
            # Counted feature by feature: featureCount() of a filtered
            # layer can be "unknown" (-1).
            request = QgsFeatureRequest().setFilterExpression('"review" = 1')
            request.setNoAttributes()
            to_review = sum(1 for _feature in probe.getFeatures(request))
        if buildings:
            feedback.pushInfo(
                f"{to_review:,} of {buildings:,} buildings are flagged for review. The others "
                "have no automatic flag; they are not verified. Work through the layer "
                "'review worklist' in rank order.")
        feedback.pushInfo(f"Delivery: {final}")

        if self.parameterAsBoolean(parameters, self.LOAD_AS_LAYER, context):
            self._load(final, name, context)
        feedback.setProgress(100)
        return {self.WALL: wall_uri, self.ROOF: roof_uri, self.GEOPACKAGE: str(final),
                self.OUTPUT: str(output_folder), self.BUILDINGS: buildings,
                self.TO_REVIEW: to_review}

    def _load(self, geopackage, name, context):
        project = context.project()
        if project is None:
            return
        present = _layer_names(geopackage)

        def add(layer, title, output, post):
            self._post_processors.append(post)
            details = QgsProcessingContext.LayerDetails(title, project, output)
            details.setPostProcessor(post)
            force_layer_name(details)
            context.addLayerToLoadOnCompletion(f"{geopackage}|layername={layer}", details)

        if "rejected_groups" in present:
            add("rejected_groups", f"{name}: no building here (check)", "REJECTED",
                _OutlineStyle("215,48,31,255"))
        if "review_queue" in present:
            add("review_queue", f"{name}: review worklist", "QUEUE",
                _OutlineStyle("123,50,148,255"))
        if "roof_outline" in present:
            add("roof_outline", f"{name}: roof outline", self.ROOF, _BuildingStyle("roof"))
        if "wall_footprint" in present:
            add("wall_footprint", f"{name}: wall footprint", self.WALL, _BuildingStyle("wall"))
