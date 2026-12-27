"""Processing algorithm: separate the individual trees of a forest point cloud.

``aeriallidar:treesegmentation`` gives every point of a LAS / LAZ file the
number of its tree (0 for the points of no tree) and one of three classes,
ground, wood (stems and branches) or leaf, and writes:

* a copy of the file with every point and every field, the classes in the
  classification field, the classification of the input and the tree
  numbers in fields of their own (core/treeseg_config.py has the codes);
* a GeoPackage next to it, ``<output name>_trees.gpkg``, with the top of
  every tree (points: height, crown area and diameter, points of each
  class, review note, score) and its crown outline in plan (polygons, same
  fields). An existing GeoPackage of that name keeps its other layers.

Both files are written under temporary names and replace the outputs
together at the end (utils/output_safety.publish_together).

This file is the QGIS side: it reads the parameters, installs the model's
weights at the first run (utils/treeseg_model.py), starts the worker
process (tools/treeseg_worker.py) in the Python environment of the
classifiers, follows its progress, stops it on Cancel, writes the
GeoPackage and loads the results.

One run at a time: the worker holds the GPU, so the run waits for a
classification or another GPU tool of the plugin under way in this QGIS
session (core/run_lock.py).
"""
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsPointXY,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingOutputFile,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsVectorFileWriter,
    QgsVectorLayer,
)

from ..config import PLUGIN_NAME, ClassInfo
from ..core import treeseg_config
from ..core.credits import forpt_model_credit, forpt_model_credit_html
from ..utils.compat import scoped_enum
from .tool_common import (
    POINT_CLOUD_FILTER,
    being_edited,
    check_outputs,
    field_type,
    force_layer_name,
    full_path,
    las_header_crs,
    open_sqlite,
    place_in_group,
    point_cloud_file,
    refuse_without_nvidia,
    register_point_cloud_output,
)
from .woodleaf_algorithm import DEVICES, UNITS, _stamp, outcome_text

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
except AttributeError:
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")

WORKER = Path(__file__).resolve().parent.parent / "tools" / "treeseg_worker.py"

CLASS_MAPPING = {
    index + 1: ClassInfo(index + 1, label, code, colour)
    for index, (label, code, colour) in enumerate(zip(
        treeseg_config.LABELS, treeseg_config.CODES, treeseg_config.COLOURS))
}

SUITABLE_DATA = (
    "It is made for forest plots scanned from the ground or from low height: terrestrial "
    "(tripod), mobile, handheld or drone scanners. Sparse airborne data, such as national "
    "surveys, is not suitable: the run warns when the points are too far apart.")
PLOT_SIZE = (
    "Plots of up to a few hectares give the most reliable result; on large or steep areas "
    "trees can be missed or merged, and the run warns. Cut a large survey into plots first.")

# (name, kind: see tool_common.field_type)
TREE_FIELDS = (("tree_id", "int"), ("height_m", "double"), ("crown_area_m2", "double"),
               ("crown_diameter_m", "double"), ("points", "int"), ("ground_points", "int"),
               ("wood_points", "int"), ("leaf_points", "int"), ("review", "text"),
               ("score", "double"), ("z_top", "double"))
TREE_LAYERS = ("tree_tops", "crowns")


def trees_geopackage(output: Path) -> Path:
    """The GeoPackage of the trees of the point cloud ``output``."""
    return output.with_name(output.stem + "_trees.gpkg")


def geopackage_tables(path: Path) -> list:
    """The layers and tables of the existing GeoPackage ``path`` (its table of
    contents), read without changing it. QgsProcessingException when the file
    is not a GeoPackage: it is then never replaced."""
    import sqlite3
    try:
        connection = open_sqlite(path)
        try:
            return [name for (name,) in connection.execute(
                "SELECT table_name FROM gpkg_contents")]
        finally:
            connection.close()
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise QgsProcessingException(
            f"{path.name} already exists and is not a GeoPackage this tool can update "
            f"({exc}). Nothing was replaced: choose another output name, or move that file, "
            "and run again.") from exc


_COUNT_ROWS = {"tree_tops": 'SELECT COUNT(*) FROM "tree_tops"',
               "crowns": 'SELECT COUNT(*) FROM "crowns"'}


def _feature_counts(path: Path) -> dict:
    """{layer: rows} of the two tree layers of the GeoPackage ``path``."""
    import sqlite3
    connection = open_sqlite(path)
    try:
        counts = {}
        for name, statement in _COUNT_ROWS.items():
            try:
                counts[name] = int(connection.execute(statement).fetchone()[0])
            except sqlite3.Error:
                counts[name] = -1
        return counts
    finally:
        connection.close()


def write_trees(path: Path, rows: list, crs: QgsCoordinateReferenceSystem) -> None:
    """Layers ``tree_tops`` (points) and ``crowns`` (polygons) of ``rows``
    (core/treeseg.tree_table) into the GeoPackage ``path``: created, or, when
    it exists, these two layers replaced and its other layers kept. Without
    a valid ``crs`` the layers are written with an undefined spatial
    reference (never a guessed one)."""
    fields = QgsFields()
    for name, kind in TREE_FIELDS:
        fields.append(QgsField(name, field_type(kind)))
    for layer_name, geometry_type in (("tree_tops", "Point"), ("crowns", "Polygon")):
        uri = geometry_type + (f"?crs={crs.authid()}" if crs.isValid() and crs.authid() else "")
        layer = QgsVectorLayer(uri, layer_name, "memory")
        # A memory layer without a CRS takes the default one of QGIS (WGS 84):
        # set the CRS, or an invalid one, explicitly.
        layer.setCrs(crs if crs.isValid() else QgsCoordinateReferenceSystem())
        provider = layer.dataProvider()
        provider.addAttributes(fields)
        layer.updateFields()
        features = []
        for row in rows:
            feature = QgsFeature(layer.fields())
            if geometry_type == "Point":
                feature.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(row["x"], row["y"])))
            else:
                ring = [QgsPointXY(x, y) for x, y in row["hull"]]
                if len(ring) < 3:
                    continue
                feature.setGeometry(QgsGeometry.fromPolygonXY([ring + [ring[0]]]))
            feature.setAttributes([row.get(name, "" if kind == "text" else None)
                                   for name, kind in TREE_FIELDS])
            features.append(feature)
        provider.addFeatures(features)
        options = QgsVectorFileWriter.SaveVectorOptions()
        options.driverName = "GPKG"
        options.layerName = layer_name
        if path.exists():
            options.actionOnExistingFile = scoped_enum(
                QgsVectorFileWriter, "ActionOnExistingFile", "CreateOrOverwriteLayer")
        from qgis.core import QgsCoordinateTransformContext
        error = QgsVectorFileWriter.writeAsVectorFormatV3(
            layer, str(path), QgsCoordinateTransformContext(), options)
        if error[0] != scoped_enum(QgsVectorFileWriter, "WriterError", "NoError"):
            raise QgsProcessingException(
                f"The trees could not be written to {path.name}: {error[1]}")


def stage_trees(destination: Path, rows: list, crs: QgsCoordinateReferenceSystem):
    """The GeoPackage of the trees written to a temporary file next to
    ``destination``, checked, ready to replace it: (temporary path, layers
    of an existing ``destination`` that are kept). An existing GeoPackage is
    copied first, so that its other layers are kept; only ``tree_tops`` and
    ``crowns`` are written. The caller deletes the temporary file when it
    does not publish it."""
    import uuid
    kept = []
    staged = destination.with_name(
        f".{destination.stem}.partial-{uuid.uuid4().hex[:8]}{destination.suffix}")
    try:
        if destination.exists():
            kept = [name for name in geopackage_tables(destination) if name not in TREE_LAYERS]
            shutil.copy2(str(destination), str(staged))
        write_trees(staged, rows, crs)
        expected = {"tree_tops": len(rows),
                    "crowns": sum(1 for row in rows if len(row["hull"]) >= 3)}
        # Read back with SQLite, closed at once: a layer opened by QGIS would
        # keep the file open and stop it from being moved into place.
        counted = _feature_counts(staged)
        for name, count in expected.items():
            if counted.get(name) != count:
                raise QgsProcessingException(
                    f"The trees could not be written to {destination.name}: the layer {name} "
                    "could not be read back complete.")
        missing = [name for name in kept if name not in geopackage_tables(staged)]
        if missing:
            raise QgsProcessingException(
                f"The trees could not be written to {destination.name}: its layers "
                f"{', '.join(missing)} would be lost.")
    except BaseException:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        raise
    return staged, kept


class _TreeStyle:
    """Post-processor of the tree layers: tree tops as small green points,
    crowns as green outlines."""

    def __init__(self, kind):
        self.kind = kind

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        try:
            from qgis.core import QgsFillSymbol, QgsMarkerSymbol
            if self.kind == "tops":
                symbol = QgsMarkerSymbol.createSimple(
                    {"name": "circle", "color": "#2e7d32", "size": "1.6",
                     "outline_color": "#ffffff", "outline_width": "0.2"})
            else:
                symbol = QgsFillSymbol.createSimple(
                    {"color": "0,0,0,0", "outline_color": "#2e7d32", "outline_width": "0.4"})
            layer.renderer().setSymbol(symbol)
            layer.triggerRepaint()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)


def _style_processor(kind):
    from qgis.core import QgsProcessingLayerPostProcessorInterface

    class Style(QgsProcessingLayerPostProcessorInterface):
        def __init__(self):
            super().__init__()
            self.inner = _TreeStyle(kind)

        def postProcessLayer(self, layer, context, feedback):  # noqa: N802
            self.inner.postProcessLayer(layer, context, feedback)

    return Style()


class TreeSegmentationAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    OUTPUT = "OUTPUT"
    STEP = "STEP"
    LOAD = "LOAD_RESULT"
    DEVICE = "DEVICE"
    UNITS = "UNITS"
    POINTS = "POINTS"
    TREES = "TREES"
    GEOPACKAGE = "TREES_GEOPACKAGE"

    def __init__(self):
        super().__init__()
        self._coarse = ""
        self._complete = False      # the point cloud of the run is finished and its points counted
        self._post_processors = []

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "treesegmentation"

    def displayName(self) -> str:  # noqa: N802
        return "Tree segmentation"

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("treeseg")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("treeseg")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Separates the individual trees of a forest point cloud and gives every point "
                "the class ground, wood or leaf.")

    def shortHelpString(self) -> str:  # noqa: N802
        ground, wood, leaf = treeseg_config.CODES
        return (
            "<p>Separates the <b>individual trees</b> of a forest point cloud: every point gets "
            "the number of its tree, and one of three classes, <b>ground</b>, <b>wood</b> "
            "(stems and branches) or <b>leaf</b>, with a deep-learning model that reads the "
            "positions of the points only (X, Y, Z).</p>"
            f"<p><b>What data.</b> {SUITABLE_DATA}</p>"
            f"<p><b>Plot size.</b> {PLOT_SIZE}</p>"
            "<p><b>Output.</b> A copy of the input with every point, in the same order, and "
            "every field. The classes are written in the classification field: "
            f"<code>{ground}</code> ground, <code>{wood}</code> wood, <code>{leaf}</code> leaf "
            "(the codes of the Wood and leaf separation tool). The number of each point's tree "
            f"is in the field <code>{treeseg_config.TREE_FIELD}</code> (0 for the points of "
            "no tree, nearly all the ground), and the classification of the input in the field "
            f"<code>{treeseg_config.INPUT_CLASS_FIELD}</code>. Next to it, a GeoPackage named "
            "after the output point cloud, <code>&lt;output name&gt;_trees.gpkg</code>, with "
            "the top of every tree (points) and its crown outline in plan (polygons): its "
            "height (the vertical span of its points, in metres), crown area and diameter, "
            "its points in all and of each class, a <code>review</code> note (\"mostly "
            "ground\" when ground points outnumber the others, \"no wood\" when it has no "
            "wood point: look at these trees before using them), the score the model gives "
            "it (higher is surer; a ranking, not a probability, that can be a little above "
            "1) and <code>z_top</code>, the Z of its top in the file's units. The "
            "<code>tree_id</code> of the layers is the tree number of the point cloud (in a "
            "field with a suffix when the input already had one of that name, as the log "
            "says). "
            "Classes above 31 need LAS 1.4: an older file is written as LAS 1.4, every "
            "field kept.</p>"
            "<p><b>Distance between cylinders</b> (advanced). The model looks at the plot "
            "through overlapping vertical cylinders of 16 m radius. 4 m between them is the "
            "setting of the model's benchmark; 6 or 8 m run two to four times fewer cylinders, "
            "faster estimates that can change which trees are found and where they "
            "end.</p>"
            "<p><b>Units.</b> The model works in metres. The units are read from the CRS of "
            "the file; metres, international feet and US survey feet are handled. Set "
            "<i>Units of the point cloud</i> for a file without a CRS. Geographic coordinates "
            "(degrees) cannot be used: reproject the file first.</p>"
            "<p><b>What it needs.</b> A computer with an NVIDIA GPU, and the AI environment of "
            "the classifiers (their Setup installs it). The model needs a library, spconv, that "
            "the Setup installs only with such a GPU, also for a run on the processor (CPU), "
            "which is many times slower. The whole file is read into memory: about "
            f"{treeseg_config.HOST_GIB_PER_MILLION_POINTS:g} GB per million points, an "
            "estimate. The model (90 MB) is downloaded once from the page of its authors at "
            "the first run, and its checksum is verified.</p>"
            f"<p><b>Credits.</b> {forpt_model_credit_html('Tree segmentation')}</p>"
            "<p><b>Existing files.</b> The point cloud and the GeoPackage are first written "
            "to temporary files and checked (points counted, layers read back); they then "
            "replace the output files together. A run cancelled or failed before that step "
            "leaves both existing files as they were. An existing GeoPackage of that name "
            "keeps its other layers: only <code>tree_tops</code> and <code>crowns</code> "
            "are replaced. A file of that name that is not a GeoPackage is never "
            "replaced.</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER))
        self.addParameter(QgsProcessingParameterFileDestination(
            self.OUTPUT, "Output point cloud", "LAZ (*.laz);;LAS (*.las)"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD, "Load the results in QGIS when finished", defaultValue=True))
        for parameter in (
                QgsProcessingParameterEnum(
                    self.STEP, "Distance between cylinders",
                    options=[f"{step:g} m" + (" (benchmark setting)" if index == 0 else "")
                             for index, step in enumerate(treeseg_config.STEP_CHOICES_M)],
                    defaultValue=0),
                QgsProcessingParameterEnum(
                    self.DEVICE, "Device",
                    options=["Automatic (NVIDIA GPU when there is one)", "NVIDIA GPU",
                             "Processor (CPU), slower"], defaultValue=0),
                QgsProcessingParameterEnum(
                    self.UNITS, "Units of the point cloud",
                    options=[label for _value, label in UNITS], defaultValue=0)):
            parameter.setFlags(parameter.flags() | _FLAG_ADVANCED)
            self.addParameter(parameter)
        self.addOutput(QgsProcessingOutputNumber(self.POINTS, "Points in the file"))
        self.addOutput(QgsProcessingOutputNumber(self.TREES, "Trees found"))
        self.addOutput(QgsProcessingOutputFile(self.GEOPACKAGE, "Trees (GeoPackage)"))

    # ------------------------------------------------------------------
    def _output(self, parameters, context) -> Path:
        output = Path(full_path(self.parameterAsFileOutput(parameters, self.OUTPUT, context)))
        if output.suffix.lower() not in (".las", ".laz"):
            output = output.with_name(output.name + ".laz")
        return output

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from .tool_common import tool_output_lock
        output = self._output(parameters, context)
        # Both files of the result are reserved: the point clouds a.las and
        # a.laz share the GeoPackage a_trees.gpkg.
        with tool_output_lock(output, "Tree segmentation", "this output file", feedback), \
                tool_output_lock(trees_geopackage(output), "Tree segmentation",
                                 f"the GeoPackage {trees_geopackage(output).name}", feedback):
            return self._process(parameters, context, feedback, output)

    def _worker(self, python, mode, job, work, feedback, on_message=None, cancelled=None):
        from ..utils.tool_process import run_tool, tool_environment

        job_path = Path(work) / f"{mode}.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        state = {"result": None, "error": "", "cancelled": False}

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
                return
            if "result" in message:
                state["result"] = message["result"]
            elif "error" in message:
                state["error"] = str(message["error"])
            elif "cancelled" in message:
                state["cancelled"] = True
            elif on_message is not None:
                on_message(message)

        env = tool_environment()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            code = run_tool([python, "-B", str(WORKER), mode, str(job_path)], on_line,
                            cancelled or feedback.isCanceled, env=env, cwd=str(work),
                            warn=feedback.pushWarning)
        except FileNotFoundError as exc:
            raise QgsProcessingException(
                f"The AI environment of the plugin could not be started ({exc}). Run the "
                f"Setup again: Plugins > {PLUGIN_NAME} > Repair dependencies.") from exc
        return code, state

    def _process(self, parameters, context, feedback, output):
        from ..core.run_lock import exclusive_run
        from ..utils import treeseg_model
        from ..utils.output_safety import paths_alias
        from ..utils.tool_process import ToolCancelled
        from ..utils.venv_manager import get_venv_python_path, get_venv_status

        self._coarse, self._complete = "", False
        source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
        if output.exists() and paths_alias(source_path, output):
            raise QgsProcessingException(
                "The output would replace the input file. Choose another output file.")
        refuse_without_nvidia("Tree segmentation", "The tree model")
        ready, status = get_venv_status()
        if not ready:
            from ..dialogs.deps_install_dialog import setup_button_label
            raise QgsProcessingException(
                "The Tree segmentation tool runs in the AI environment of the classifiers, "
                f"which is not ready on this computer ({status}).\n\nOpen the Setup panel with "
                f"Plugins > {PLUGIN_NAME} > Repair dependencies (opening a classifier from the "
                f"toolbar opens it too) and click {setup_button_label()}. Then run this tool "
                "again. Nothing was run.")
        python = get_venv_python_path()
        geopackage = trees_geopackage(output)
        check_outputs(output, geopackage)
        if geopackage.exists():
            # Checked before any work: a file of that name that is not a
            # GeoPackage is never replaced, nor one that is being edited.
            if being_edited(geopackage):
                raise QgsProcessingException(
                    f"{geopackage.name} is being edited in QGIS or another program. Save the "
                    "edits and remove its layers from the project, or choose another output "
                    "file, then run the tool again. Nothing was run.")
            kept = [name for name in geopackage_tables(geopackage) if name not in TREE_LAYERS]
            feedback.pushInfo(
                f"{geopackage.name} exists: its layers tree_tops and crowns will be replaced"
                + (f", its other layers ({', '.join(kept)}) kept." if kept else "."))
        feedback.pushInfo(SUITABLE_DATA)
        feedback.pushInfo(forpt_model_credit("Tree segmentation"))

        work = Path(tempfile.mkdtemp(prefix="alc_treeseg_"))
        try:
            return self._run(parameters, context, feedback, python, treeseg_model, source_path,
                             output, work, exclusive_run, ToolCancelled)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _run(self, parameters, context, feedback, python, treeseg_model, source_path, output,
             work, exclusive_run, ToolCancelled):
        feedback.pushInfo(f"Reading the header of {source_path.name}...")
        base = {"input": str(source_path)}
        try:
            code, state = self._worker(python, "probe", base, work, feedback)
        except ToolCancelled:
            raise QgsProcessingException("Cancelled: nothing was run.") from None
        probe = state["result"]
        if code != 0 or not isinstance(probe, dict):
            reason = state["error"] or f"the worker stopped with code {code}"
            raise QgsProcessingException(
                f"'{source_path.name}' could not be read: {reason}\nNothing was run.")
        points = int(probe["file"]["points"])
        if points <= 0:
            raise QgsProcessingException(f"'{source_path.name}' holds no point. Nothing was run.")
        device = DEVICES[self.parameterAsEnum(parameters, self.DEVICE, context)]
        if not probe.get("torch"):
            raise QgsProcessingException(
                "The AI environment of the plugin could not load PyTorch"
                + (f" ({probe['torch_error']})" if probe.get("torch_error") else "")
                + f". Run Plugins > {PLUGIN_NAME} > Repair dependencies, then run this tool "
                "again. Nothing was run.")
        if not probe.get("spconv"):
            raise QgsProcessingException(
                "The plugin's AI environment has no sparse convolution library (spconv), "
                "which the tree model needs, also on the processor. The Setup of the plugin "
                "installs it on computers with an NVIDIA GPU. With such a GPU, run "
                f"Plugins > {PLUGIN_NAME} > Repair dependencies, then run this tool again; "
                "without one, the Tree segmentation tool cannot run on this computer. "
                "Nothing was run.")
        if device == "cuda" and not probe.get("cuda"):
            raise QgsProcessingException(
                "The NVIDIA GPU was asked for, but the plugin's AI environment cannot use one "
                "on this computer. Choose 'Automatic' or 'Processor (CPU)' as the device. "
                "Nothing was run.")
        need = points / 1e6 * treeseg_config.HOST_GIB_PER_MILLION_POINTS
        free = probe.get("memory_free_gib")
        if free is not None and need > float(free):
            feedback.pushWarning(
                f"The run needs about {need:.0f} GB of memory for {points / 1e6:.0f} million "
                f"points; the computer has {float(free):.0f} GB free. It may stop for lack of "
                "memory: close other programs, or cut the point cloud into smaller plots.")
        # The model is downloaded only once the file and the environment are
        # known to be usable.
        try:
            weights = treeseg_model.ensure(feedback.pushInfo, feedback.isCanceled)
        except treeseg_model.TreeModelUnavailable as exc:
            raise QgsProcessingException(str(exc)) from exc
        if feedback.isCanceled():
            raise QgsProcessingException("Cancelled: nothing was run.")

        units_value, _units_label = UNITS[self.parameterAsEnum(parameters, self.UNITS, context)]
        step = treeseg_config.STEP_CHOICES_M[self.parameterAsEnum(parameters, self.STEP, context)]
        import uuid
        # The worker writes the point cloud next to the output under a
        # temporary name; it replaces the output together with the GeoPackage.
        staged = output.with_name(
            f".{output.stem}.partial-staged{uuid.uuid4().hex[:8]}{output.suffix}")
        job = dict(base, output=str(staged), weights=str(weights), device=device,
                   units=units_value, step=step, cancel_file=str(work / "cancel"),
                   trees_json=str(work / "trees.json"))
        from ..utils import las_units, output_safety
        job["epsg_units"] = {str(code): list(las_units.epsg_units(int(code)))
                             for code in probe.get("epsg_codes") or []}
        if probe.get("projection"):
            job["promoted_crs"] = output_safety.promoted_wkt_of_payloads(probe["projection"])
        before = _stamp(output)
        run = {"phase": "start", "stage": ""}

        def ask_to_stop():
            try:
                Path(job["cancel_file"]).write_text("cancel", encoding="utf-8")
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)

        def on_message(message):
            if "progress" in message:
                feedback.setProgress(100.0 * float(message["progress"]))
                stage = str(message.get("stage") or "")
                if stage and stage != run["stage"]:
                    run["stage"] = stage
                    feedback.setProgressText(stage[:1].upper() + stage[1:])
            elif "phase" in message:
                run["phase"] = str(message["phase"])
            elif "coarse" in message:
                self._coarse = (
                    f"Tree segmentation: the points of {source_path.name} are about "
                    f"{float(message['coarse']) * 100:.0f} cm apart, too far apart for reliable "
                    "trees. The tool needs terrestrial, mobile, handheld or drone scans.")
            elif "warning" in message:
                feedback.pushWarning(str(message["warning"]))
            elif "info" in message:
                feedback.pushInfo(str(message["info"]))
            if feedback.isCanceled():
                ask_to_stop()

        def cancelled():
            if feedback.isCanceled():
                ask_to_stop()
                return True
            return False

        def outcome():
            return outcome_text(output.name, before, _stamp(output))

        def discard():
            self._remove_partial(output)
            self._remove_partial(staged)
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)

        started = time.monotonic()
        try:
            with exclusive_run(feedback.isCanceled, feedback.pushInfo):
                try:
                    code, state = self._worker(python, "run", job, work, feedback,
                                               on_message, cancelled)
                except ToolCancelled:
                    discard()
                    raise QgsProcessingException(f"Cancelled. {outcome()}") from None
        except InterruptedError:
            raise QgsProcessingException("Cancelled: nothing was run.") from None
        result = state["result"]
        if state["cancelled"] or (feedback.isCanceled() and not isinstance(result, dict)):
            discard()
            raise QgsProcessingException(f"Cancelled. {outcome()}")
        if code != 0 or not isinstance(result, dict):
            discard()
            reason = state["error"] or f"the worker stopped with code {code}"
            raise QgsProcessingException(f"{reason}\n{outcome()}")
        try:
            return self._finish(parameters, context, feedback, result, output, staged, work,
                                probe, started)
        except Exception as exc:
            reason = (str(exc) if isinstance(exc, QgsProcessingException) else
                      "The result could not be reported or loaded "
                      f"({type(exc).__name__}: {exc}).\n{outcome()}")
            kept = None
            if self._complete and not feedback.isCanceled():
                kept = self._keep_finished(staged, output)
            if kept != staged:
                discard()
            if kept is not None:
                reason += (f"\nThe point cloud itself is complete, with the number of the tree of "
                           f"every point, and is kept: {kept}. It has no GeoPackage with the tree "
                           "tops and crowns.")
            raise QgsProcessingException(reason) from exc

    @staticmethod
    def _keep_finished(staged, output):
        """The finished point cloud ``staged`` of a run whose trees could not
        be written, read back or put in place, under a name that is free (its
        own when no earlier result has it): making it again can take an hour.
        Returns where it is, None when there is none."""
        if not staged.is_file():
            return None
        target, number = output, 2
        while target.exists() or trees_geopackage(target).exists():
            target = output.with_name(f"{output.stem}_{number}{output.suffix}")
            number += 1
        try:
            staged.replace(target)
        except OSError:
            _LOG.warning("The finished point cloud keeps its temporary name: %s", staged)
            return staged
        return target

    def _finish(self, parameters, context, feedback, result, output, staged, work, probe,
                started):
        points = int(result["points"])
        written = int(result["points_written"])
        if written != points:
            raise QgsProcessingException(
                f"The output holds {written:,} points for {points:,} in the input. Do not use "
                "it, and report it on the issue tracker of the plugin.")
        self._complete = True
        trees = int(result["trees"])
        ground, wood, leaf = int(result["ground"]), int(result["wood"]), int(result["leaf"])

        def share(value):
            return f"{100.0 * value / max(points, 1):.1f} %"

        feedback.pushInfo(
            f"{points:,} points in, {written:,} points out; {trees:,} trees. Ground {ground:,} "
            f"({share(ground)}), wood {wood:,} ({share(wood)}), leaf {leaf:,} ({share(leaf)}). "
            f"Device: {result.get('device')}; {result.get('cylinders')} cylinders every "
            f"{result.get('step_m'):g} m; model {result.get('model_seconds')} s; total "
            f"{time.monotonic() - started:.0f} s.")
        rows = json.loads((Path(work) / "trees.json").read_text(encoding="utf-8"))
        crs = las_header_crs({"wkt": result.get("wkt"), "epsg": result.get("epsg")})
        if not crs.isValid():
            crs = las_header_crs(probe.get("file") or {})
        if not crs.isValid():
            feedback.pushWarning(
                "The point cloud has no coordinate reference system: the tree layers have none "
                "either. Set it on the layers (Layer properties > Source) to place them on a "
                "map.")
        geopackage = trees_geopackage(output)
        staged_trees, kept = stage_trees(geopackage, rows, crs)
        try:
            if feedback.isCanceled():
                raise QgsProcessingException(
                    "Cancelled before the results replaced the output files: nothing was "
                    "replaced.")
            if being_edited(geopackage):
                raise QgsProcessingException(
                    f"{geopackage.name} is being edited in QGIS or another program, and was not "
                    "replaced.")
            from ..utils.output_safety import publish_together
            try:
                publish_together([(staged, output), (staged_trees, geopackage)])
            except OSError as exc:
                raise QgsProcessingException(
                    f"The results could not replace {output.name} and {geopackage.name} "
                    f"({exc}). Close them in QGIS or in other programs and run again. Nothing "
                    "was replaced.") from exc
        finally:
            try:
                staged_trees.unlink(missing_ok=True)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        feedback.pushInfo(f"Written: {output}")
        feedback.pushInfo(f"Written: {geopackage} ({len(rows):,} trees"
                          + (f"; its other layers kept: {', '.join(kept)})" if kept else ")"))
        if self.parameterAsBoolean(parameters, self.LOAD, context):
            info = {"version": result.get("version"),
                    "extra_dimensions": result.get("extra_dimensions") or []}
            name = output.stem
            group = f"{name}: trees"
            register_point_cloud_output(self, output, self.OUTPUT, context, feedback, info,
                                        class_mapping=CLASS_MAPPING, group=group, order=1)
            project = context.project()
            if project is not None:
                for layer, title, kind, order in (("crowns", f"{name}: crowns", "crowns", 2),
                                                  ("tree_tops", f"{name}: tree tops", "tops", 3)):
                    details = QgsProcessingContext.LayerDetails(title, project, self.GEOPACKAGE)
                    processor = _style_processor(kind)
                    self._post_processors.append(processor)
                    details.setPostProcessor(processor)
                    force_layer_name(details)
                    place_in_group(details, group, order)
                    context.addLayerToLoadOnCompletion(f"{geopackage}|layername={layer}", details)
        return {self.OUTPUT: str(output), self.POINTS: points, self.TREES: trees,
                self.GEOPACKAGE: str(geopackage)}

    def postProcessAlgorithm(self, context, feedback):  # noqa: N802
        text, self._coarse = self._coarse, ""
        if not text:
            return {}
        try:
            from qgis.utils import iface
        except ImportError:
            iface = None
        if iface is not None:
            try:
                from qgis.core import Qgis
                iface.messageBar().pushMessage(
                    PLUGIN_NAME, text, level=Qgis.MessageLevel.Warning, duration=0)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        return {}

    @staticmethod
    def _remove_partial(output: Path) -> None:
        from .woodleaf_algorithm import WoodLeafSeparationAlgorithm
        WoodLeafSeparationAlgorithm._remove_partial(output)
