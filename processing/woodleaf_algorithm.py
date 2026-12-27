"""Processing algorithm: separate wood and leaf in a dense forest point cloud.

``aeriallidar:woodleafseparation`` gives every point of a LAS / LAZ file
one of three classes, ground, wood (stems and branches) or leaf, and writes
a copy of the file with every point and every field, the classes in the
classification field and the classification of the input in a field of
its own (core/woodleaf_config.py has the codes).

This file is the QGIS side: it reads the parameters, installs the model's
weights at the first run (utils/woodleaf_model.py), starts the worker
process (tools/woodleaf_worker.py) in the Python environment of the
classifiers, follows its progress, stops it on Cancel and loads the result
with a style per class.

One run at a time: the worker holds the GPU, so the run waits for a
classification or another GPU tool of the plugin under way in this QGIS
session (core/run_lock.py).
"""
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
)

from ..config import PLUGIN_NAME, ClassInfo
from ..core import woodleaf_config
from ..core.credits import forpt_model_credit, forpt_model_credit_html
from ..utils.compat import scoped_enum
from .tool_common import (
    POINT_CLOUD_FILTER, check_outputs, full_path, point_cloud_file, refuse_without_nvidia,
    register_point_cloud_output,
)

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
except AttributeError:
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")

WORKER = Path(__file__).resolve().parent.parent / "tools" / "woodleaf_worker.py"
DEVICES = ("auto", "cuda", "cpu")
# (value given to the worker, label): the names of utils/las_units.py.
UNITS = (("", "From the CRS of the point cloud"), ("metre", "Metres"),
         ("foot", "International feet"), ("us_foot", "US survey feet"))

CLASS_MAPPING = {
    index + 1: ClassInfo(index + 1, label, code, colour)
    for index, (label, code, colour) in enumerate(zip(
        woodleaf_config.LABELS, woodleaf_config.CODES, woodleaf_config.COLOURS))
}

SUITABLE_DATA = (
    "It needs dense point clouds in which the stems are visible: terrestrial (tripod), "
    "mobile or handheld scanners, or dense drone scans. Sparse airborne data, such as "
    "national surveys, is not suitable: the run warns when the points are too far apart.")
LEAF_OFF = (
    "Leaf-off (winter) scans: the stems and the main branches come out as wood, and the fine "
    "branches and twigs as leaf.")


UNREADABLE = "unreadable"


def _stamp(path):
    """(size, modification time, file id) of ``path``: a file replaced by
    another one gets another stamp. None when there is no such file,
    UNREADABLE when the system does not say (no access to the folder)."""
    try:
        status = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError:
        return UNREADABLE
    return status.st_size, status.st_mtime_ns, status.st_ino


def outcome_text(name: str, before, after) -> str:
    """What became of the output file ``name``, from its stamps before and
    after the run. The worker replaces the file in one step with a complete
    file whose points it has counted: the file is either as before the run or
    the complete new result, and the stamps say which when they can be read."""
    if UNREADABLE in (before, after):
        return (f"The state of the output file {name} could not be read. It is either as it "
                "was before the run or the complete new result: check it before you use it. "
                "The input file is unchanged.")
    if after == before:
        return ("No output was written; " + ("the existing output file is unchanged"
                                             if before is not None else "there is no output file")
                + ". The input file is unchanged.")
    if after is None:
        return (f"The output file {name} is no longer in its folder. The input file is "
                "unchanged.")
    return (f"The complete result had already replaced {name} (its points were counted "
            "before) when the run stopped. The input file is unchanged.")


class WoodLeafSeparationAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    OUTPUT = "OUTPUT"
    LOAD = "LOAD_RESULT"
    DEVICE = "DEVICE"
    UNITS = "UNITS"
    POINTS = "POINTS"
    GROUND = "GROUND"
    WOOD = "WOOD"
    LEAF = "LEAF"

    def __init__(self):
        super().__init__()
        self._coarse = ""

    def createInstance(self):  # noqa: N802
        return type(self)()

    def name(self) -> str:
        return "woodleafseparation"

    def displayName(self) -> str:  # noqa: N802
        return "Wood and leaf separation"

    def group(self) -> str:
        return "Tools"

    def groupId(self) -> str:  # noqa: N802
        return "tools"

    def icon(self):
        from ..gui.icons import tool_icon
        return tool_icon("woodleaf")

    def svgIconPath(self) -> str:  # noqa: N802
        from ..gui.icons import icon_path
        return icon_path("woodleaf")

    def shortDescription(self) -> str:  # noqa: N802
        return ("Gives every point of a dense forest point cloud the class ground, wood "
                "(stems and branches) or leaf.")

    def shortHelpString(self) -> str:  # noqa: N802
        ground, wood, leaf = woodleaf_config.CODES
        return (
            "<p>Gives every point of a forest point cloud one of three classes: "
            "<b>ground</b>, <b>wood</b> (stems and branches) or <b>leaf</b> (foliage and "
            "fine twigs), with a deep-learning model that reads the positions of the points "
            "only (X, Y, Z).</p>"
            f"<p><b>What data.</b> {SUITABLE_DATA}</p>"
            f"<p><b>{LEAF_OFF.split(':')[0]}.</b>{LEAF_OFF.split(':', 1)[1]}</p>"
            "<p><b>Output.</b> A copy of the input with every point, in the same order, and "
            "every field. The classes are written in the classification field: "
            f"<code>{ground}</code> ground, <code>{wood}</code> wood, <code>{leaf}</code> leaf "
            f"(codes {wood} and {leaf} are user-defined codes of the LAS standard, chosen apart "
            "from those of the other models of the plugin). The classification of the input "
            f"is kept in the field <code>{woodleaf_config.INPUT_CLASS_FIELD}</code>. Classes "
            "above 31 need LAS 1.4: an older file is written as LAS 1.4 with the matching "
            "point format, every field kept. The result is loaded with one colour per "
            "class.</p>"
            "<p><b>Units.</b> The model works in metres. The units are read from the CRS of "
            "the file, also when the file names it by an EPSG code alone; metres, "
            "international feet and US survey feet are handled. Set <i>Units of the point "
            "cloud</i> for a file without a CRS, or when the CRS of the file gives no units "
            "(the run then stops and says so). Geographic "
            "coordinates (degrees) cannot be used: reproject the file first.</p>"
            "<p><b>How it works.</b> The points are grouped in small cells; the model runs "
            "on square tiles with an overlap and every point takes the class of its cell. "
            "When a tile does not fit in the GPU memory, it is cut into smaller tiles and the "
            "run says so: classes near the edges of these tiles can differ slightly.</p>"
            "<p><b>What it needs.</b> A computer with an NVIDIA GPU, and the AI environment of "
            "the classifiers (their Setup installs it). The model needs a library, spconv, that "
            "the Setup installs only with such a GPU, also for a run on the processor (CPU), "
            "which is slower. The whole file is read into memory: about "
            f"{woodleaf_config.HOST_GIB_PER_MILLION_POINTS:g} GB per million points, an "
            "estimate. The model (32 MB) is downloaded once, at the first run, and its "
            "checksum is verified.</p>"
            "<p><b>Credits.</b> "
            f"{forpt_model_credit_html('Wood and leaf separation', converted=True)}</p>"
            "<p><b>Cancel.</b> The output is first written to a temporary file and its "
            "points are counted; it then replaces the output file in one step. A run "
            "cancelled or failed before that step leaves an existing output file as it was. "
            "After it, the output file holds the complete new result, and a Cancel or "
            "failure that comes later says so.</p>"
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER))
        self.addParameter(QgsProcessingParameterFileDestination(
            self.OUTPUT, "Output point cloud", "LAZ (*.laz);;LAS (*.las)"))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD, "Load the result in QGIS when finished", defaultValue=True))
        for parameter in (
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
        self.addOutput(QgsProcessingOutputNumber(self.GROUND, "Ground points"))
        self.addOutput(QgsProcessingOutputNumber(self.WOOD, "Wood points"))
        self.addOutput(QgsProcessingOutputNumber(self.LEAF, "Leaf points"))

    # ------------------------------------------------------------------
    def _output(self, parameters, context) -> Path:
        output = Path(full_path(self.parameterAsFileOutput(parameters, self.OUTPUT, context)))
        if output.suffix.lower() not in (".las", ".laz"):
            output = output.with_name(output.name + ".laz")
        return output

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from .tool_common import tool_output_lock
        output = self._output(parameters, context)
        with tool_output_lock(output, "Wood and leaf separation", "this output file", feedback):
            return self._process(parameters, context, feedback, output)

    def _worker(self, python, mode, job, work, feedback, on_message=None, cancelled=None):
        """Run the worker; returns (exit code, {"result", "error", "cancelled"}).
        Raises ToolCancelled when it was ended from outside."""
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
        from ..utils import woodleaf_model
        from ..utils.output_safety import paths_alias
        from ..utils.tool_process import ToolCancelled
        from ..utils.venv_manager import get_venv_python_path, get_venv_status

        self._coarse = ""
        source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
        if output.exists() and paths_alias(source_path, output):
            raise QgsProcessingException(
                "The output would replace the input file. Choose another output file.")
        refuse_without_nvidia("Wood and leaf separation", "The model")
        ready, status = get_venv_status()
        if not ready:
            from ..dialogs.deps_install_dialog import setup_button_label
            raise QgsProcessingException(
                "The Wood and leaf separation tool runs in the AI environment of the "
                f"classifiers, which is not ready on this computer ({status}).\n\nOpen the "
                f"Setup panel with Plugins > {PLUGIN_NAME} > Repair dependencies (opening a "
                f"classifier from the toolbar opens it too) and click {setup_button_label()}. "
                "Then run this tool again. Nothing was run.")
        python = get_venv_python_path()
        check_outputs(output)
        try:
            weights = woodleaf_model.ensure(feedback.pushInfo, feedback.isCanceled)
        except woodleaf_model.WoodLeafModelUnavailable as exc:
            raise QgsProcessingException(str(exc)) from exc
        if feedback.isCanceled():
            raise QgsProcessingException("Cancelled: nothing was run.")
        feedback.pushInfo(SUITABLE_DATA)
        feedback.pushInfo(forpt_model_credit("Wood and leaf separation", converted=True))

        work = Path(tempfile.mkdtemp(prefix="alc_woodleaf_"))
        try:
            return self._run(parameters, context, feedback, python, weights, source_path,
                             output, work, exclusive_run, ToolCancelled)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _run(self, parameters, context, feedback, python, weights, source_path, output,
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
                "which the wood and leaf model needs, also on the processor. The Setup of "
                "the plugin installs it on computers with an NVIDIA GPU. With such a GPU, run "
                f"Plugins > {PLUGIN_NAME} > Repair dependencies, then run this tool again; "
                "without one, the Wood and leaf tool cannot run on this computer. Nothing "
                "was run.")
        if device == "cuda" and not probe.get("cuda"):
            raise QgsProcessingException(
                "The NVIDIA GPU was asked for, but the plugin's AI environment cannot use one "
                "on this computer. Choose 'Automatic' or 'Processor (CPU)' as the device. "
                "Nothing was run.")
        need = points / 1e6 * woodleaf_config.HOST_GIB_PER_MILLION_POINTS
        free = probe.get("memory_free_gib")
        if free is not None and need > float(free):
            feedback.pushWarning(
                f"The run needs about {need:.0f} GB of memory for {points / 1e6:.0f} million "
                f"points; the computer has {float(free):.0f} GB free. It may stop for lack of "
                "memory: close other programs, or split the point cloud into smaller files.")

        units_value, _units_label = UNITS[self.parameterAsEnum(parameters, self.UNITS, context)]
        job = dict(base, output=str(output), weights=str(weights), device=device,
                   units=units_value, cancel_file=str(work / "cancel"))
        # What of the CRS only QGIS reads, for the worker: the units of a CRS
        # named by an EPSG code alone, and the CRS of a file in point formats
        # 0 to 5 written as WKT for its LAS 1.4 output.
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
                    f"Wood and leaf separation: the points of {source_path.name} are about "
                    f"{float(message['coarse']) * 100:.0f} cm apart, too far apart for "
                    "reliable wood and leaf classes. The tool needs dense terrestrial, mobile, "
                    "handheld or drone scans.")
            elif "warning" in message:
                feedback.pushWarning(str(message["warning"]))
            elif "info" in message:
                feedback.pushInfo(str(message["info"]))
            if feedback.isCanceled():
                ask_to_stop()

        def cancelled():
            # Until the output is published nothing replaces the previous
            # file: the worker can be ended at once.
            if feedback.isCanceled():
                ask_to_stop()
                return True
            return False

        def outcome():
            return outcome_text(output.name, before, _stamp(output))

        started = time.monotonic()
        try:
            with exclusive_run(feedback.isCanceled, feedback.pushInfo):
                try:
                    code, state = self._worker(python, "run", job, work, feedback,
                                               on_message, cancelled)
                except ToolCancelled:
                    self._remove_partial(output)
                    raise QgsProcessingException(f"Cancelled. {outcome()}") from None
        except InterruptedError:
            raise QgsProcessingException("Cancelled: nothing was run.") from None
        result = state["result"]
        if state["cancelled"] or (feedback.isCanceled() and not isinstance(result, dict)):
            self._remove_partial(output)
            raise QgsProcessingException(f"Cancelled. {outcome()}")
        if code != 0 or not isinstance(result, dict):
            self._remove_partial(output)
            reason = state["error"] or f"the worker stopped with code {code}"
            raise QgsProcessingException(f"{reason}\n{outcome()}")
        try:
            return self._finish(parameters, context, feedback, result, output, started)
        except QgsProcessingException:
            raise
        except Exception as exc:
            # The worker had finished; reporting or loading the result failed.
            raise QgsProcessingException(
                f"The result could not be reported or loaded ({type(exc).__name__}: {exc}).\n"
                f"{outcome()}") from exc

    def _finish(self, parameters, context, feedback, result, output, started):
        points = int(result["points"])
        written = int(result["points_written"])
        if written != points:
            raise QgsProcessingException(
                f"The output holds {written:,} points for {points:,} in the input. Do not use "
                "it, and report it on the issue tracker of the plugin.")
        ground, wood, leaf = int(result["ground"]), int(result["wood"]), int(result["leaf"])

        def share(value):
            return f"{100.0 * value / max(points, 1):.1f} %"

        feedback.pushInfo(
            f"{points:,} points in, {written:,} points out: ground {ground:,} ({share(ground)}), "
            f"wood {wood:,} ({share(wood)}), leaf {leaf:,} ({share(leaf)}). Device: "
            f"{result.get('device')}; {result.get('tiles')} tile(s); model "
            f"{result.get('model_seconds')} s; total {time.monotonic() - started:.0f} s.")
        feedback.pushInfo(f"Note: {LEAF_OFF}")
        feedback.pushInfo(f"Written: {output}")
        if self.parameterAsBoolean(parameters, self.LOAD, context):
            info = {"version": result.get("version"),
                    "extra_dimensions": result.get("extra_dimensions") or []}
            register_point_cloud_output(self, output, self.OUTPUT, context, feedback, info,
                                        class_mapping=CLASS_MAPPING)
        return {self.OUTPUT: str(output), self.POINTS: points, self.GROUND: ground,
                self.WOOD: wood, self.LEAF: leaf}

    def postProcessAlgorithm(self, context, feedback):  # noqa: N802
        """In the thread of the QGIS window: the warning about coarse data in
        the message bar too, where it is seen after the run."""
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
        """Temporary files of a stopped worker (it could not remove them itself)."""
        import glob
        pattern = f".{glob.escape(output.stem)}.partial-*{glob.escape(output.suffix)}"
        try:
            leftovers = list(output.parent.glob(pattern))
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
            return
        # A worker that was just ended can hold its file for a moment
        # (Windows): try again for a few seconds before giving up.
        deadline = time.monotonic() + 10.0
        for leftover in leftovers:
            while True:
                try:
                    leftover.unlink(missing_ok=True)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        _LOG.warning("A temporary file of the stopped run could not be "
                                     "removed: %s", leftover)
                        break
                    time.sleep(0.25)
