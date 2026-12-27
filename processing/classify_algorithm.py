"""Processing algorithms: classify airborne, Mobile Mapping or railway LiDAR.

Wrap the same classification pipeline used by the interactive dock so it
can be invoked from the Processing Toolbox, the Graphical Modeler and the
``qgis_process`` CLI.

Two algorithms share everything but the model choice:

* ``aeriallidar:classify_point_cloud`` (1.3): ``CLASSIFIER`` picks Airborne,
  Mobile mapping or Railway; Airborne runs the first of its engines that
  works on the computer.
* ``aeriallidar:classify_lidar`` (1.0 to 1.2): ``MODEL`` picks one model
  (engine) by its registry index. Kept for saved models, scripts and
  ``qgis_process`` calls, flagged deprecated so the Toolbox lists only the
  classifier algorithm. Its parameter stays visible, so editing a saved
  Graphical Modeler step keeps the model it names. Version 1.0 had no
  ``MODEL`` (its one model is today's standard engine) and 1.1 made the NVIDIA
  GPU engine the default: where it cannot run, the Airborne classifier's
  other engine runs, as in ``classify_point_cloud``, and a call without
  ``MODEL`` is told which model it got (see ClassifyLidarAlgorithm).

Output is written to the standard ASPRS ``classification`` dimension by
default (LAS / LAZ 1.4 / point format 6 when codes require >5 bits).
"""

import logging
from pathlib import Path

from qgis.core import (
    QgsProperty,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingOutputFile,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProcessingUtils,
)

from qgis.PyQt.QtCore import QVariant

from ..config import PLUGIN_NAME, TILE_DEFAULT_BUFFER_M
from ..core import licence_config
from ..core.credits import credits_html
from ..core.memory import bytes_per_tile_point, plan_processing
from ..core.registry import CLASSIFIERS, MODELS, classifier_for_model, model_locked
from ..utils.class_mapping import output_codes_json, output_model_spec, supports_output_codes, validate_model_output_field
from ..utils.compat import scoped_enum
from ..utils.las_units import UNIT_OVERRIDES, depth_axis_notice, resolve_units

_LOG = logging.getLogger(__name__)

# Scoped enums (QGIS >= 3.36, required by QGIS 4 / PyQt6) with the
# QGIS 3.34 spellings as fallback.
try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _ALG_DEPRECATED = _Qgis.ProcessingAlgorithmFlag.Deprecated
except AttributeError:
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _ALG_DEPRECATED = scoped_enum(QgsProcessingAlgorithm, "Flag", "FlagDeprecated")
try:
    _NUMBER_DOUBLE = _Qgis.ProcessingNumberParameterType.Double
except AttributeError:
    _NUMBER_DOUBLE = scoped_enum(QgsProcessingParameterNumber, "Type", "Double")


def _model_index_list() -> str:
    """The MODEL indexes of classify_lidar with their names: "0 ..., 1 ..."."""
    return ", ".join(f"{index} {spec.display_name}" for index, spec in enumerate(MODELS))


def _members_unlock_text() -> str:
    """How the members' models are unlocked, as this build allows it: a build
    without a licence service cannot take a key, and says so."""
    if licence_config.available():
        return ("each is unlocked by a licence key entered in the plugin, and without a "
                "key choosing them stops the algorithm with that message.")
    return ("this edition of the plugin cannot take a licence key, so choosing them "
            "stops the algorithm with that message.")


class _ClassifyAlgorithmBase(QgsProcessingAlgorithm):
    """Classify a LAS / LAZ / COPC point cloud with a deep-learning model.

    Subclasses add the model-choice parameter and resolve it to engines.
    """

    INPUT = "INPUT"
    CLASSIFIER = "CLASSIFIER"
    MODEL = "MODEL"
    OUTPUT_FOLDER = "OUTPUT_FOLDER"
    SUFFIX = "SUFFIX"
    FIELD_NAME = "FIELD_NAME"
    OUTPUT_CODES_JSON = "OUTPUT_CODES_JSON"
    DEVICE = "DEVICE"
    LOAD_AS_LAYER = "LOAD_AS_LAYER"
    TILE_ENABLED = "TILE_ENABLED"
    TILE_SIZE_M = "TILE_SIZE_M"
    TILE_BUFFER_M = "TILE_BUFFER_M"
    TILE_STREAMING = "TILE_STREAMING"
    UNITS = "UNITS"
    OUTPUT_FILE = "OUTPUT_FILE"

    # Index order is part of the algorithm's public interface (saved
    # models and scripts store the index), so new entries go at the end.
    DEVICE_OPTIONS = [
        "Auto (GPU if available)",
        "GPU (CUDA)",
        "CPU",
        "GPU (Apple MPS)",
    ]

    # The GPU memory allocator mode of this run, taken when the run is
    # prepared (prepareAlgorithm); None until then.
    _allocator_mode = None

    def tr(self, text: str) -> str:
        from .. import tr
        return tr(text, context="ClassifyLidarAlgorithm")

    def prepareAlgorithm(self, parameters, context, feedback):  # noqa: N802
        """Called when the run is created, before it is queued: the allocator
        choice is taken here, so a run that waits for another one, or for its
        weights, does not pick up a value changed in the dock meanwhile."""
        self._allocator_mode = self._allocator_snapshot()
        return super().prepareAlgorithm(parameters, context, feedback)

    @staticmethod
    def _allocator_snapshot() -> str:
        from ..core.cuda_allocator import preferred_mode
        return preferred_mode()

    def group(self) -> str:
        return self.tr("Classification")

    def groupId(self) -> str:  # noqa: N802
        return "classification"

    @staticmethod
    def _engine_table(spec) -> str:
        rows = "".join(
            f"<tr><td>{info.model_id}</td><td>{info.name}</td><td>{info.asprs_code}</td></tr>"
            for info in spec.class_mapping.values()
        )
        return ("<table><tr><th align=left>Model ID</th><th align=left>Class</th>"
                "<th align=left>Default output code</th></tr>"
                f"{rows}</table>")

    @staticmethod
    def _classifiers_help() -> str:
        parts = []
        for index, classifier in enumerate(CLASSIFIERS):
            parts.append(f"<p><b>{index} - {classifier.display_name}</b>: {classifier.description}</p>")
            if classifier.locked:
                link = f"<a href=\"{classifier.access_url}\">{classifier.access_url}</a>"
                steps = (f"1. Buy a licence: {link}. 2. Enter your key in the plugin menu, "
                         "\"Licence of the members' models\". "
                         if licence_config.available() else f"Buy a licence: {link}. ")
                parts.append(
                    f"<p><i>Locked on this computer.</i> {classifier.access} {steps}"
                    "Without a key, choosing it stops the algorithm with this message.</p>")
            for spec in classifier.engines:
                if len(classifier.engines) == 1:
                    role = "Model"
                elif spec is classifier.primary:
                    role = "Engine on NVIDIA CUDA GPUs"
                else:
                    role = ("Engine where the NVIDIA GPU engine cannot run "
                            "(CPU, Apple Silicon, other GPUs)")
                parts.append(
                    f"<p>{role}: <i>{spec.display_name}</i> ({spec.device_requirement_text()}). "
                    f"{spec.description} Licence: {spec.licence}.</p>"
                    + _ClassifyAlgorithmBase._engine_table(spec)
                )
        return "".join(parts)

    def _intro_help(self) -> str:
        raise NotImplementedError

    def _models_help(self) -> str:
        raise NotImplementedError

    def _choice_help(self) -> str:
        raise NotImplementedError

    def shortHelpString(self) -> str:  # noqa: N802
        return self.tr(
            f"<h3>{PLUGIN_NAME}</h3>"
            + self._intro_help()
            + self._models_help() +
            "<h4>ASPRS compliance</h4>"
            "<p>By default the classification is written to the standard "
            "LAS <code>classification</code> dimension. The file is "
            "automatically promoted to <b>LAS 1.4 / a compatible point format</b> "
            "when an assigned code exceeds the 5-bit legacy limit of point "
            "formats 0-5, so any classification code 0-255 is encoded losslessly. "
            "Mobile Mapping defaults 64, 65 and 66 are project-defined codes for "
            "pole-like objects, vehicles and fences/barriers. Railway uses the ASPRS "
            "classes Ground 2, Rail 10, Wire conductor 14 and Transmission tower 15 "
            "(masts and poles), High vegetation 5 for vegetation, 64 for fences (no ASPRS "
            "class; first user-definable code) and Unclassified 1 for other objects. "
            "Power lines uses Ground 2, High vegetation 5, Building 6, Wire conductor 14, "
            "Transmission tower 15 (poles, towers and masts) and Unclassified 1 for other "
            "objects.</p>"
            "<h4>Parameters</h4>"
            "<ul>"
            "<li><b>Input point cloud</b> - a single LAS, LAZ or "
            "<code>.copc.laz</code> file.</li>"
            + self._choice_help() +
            "<li><b>Output folder</b> - where the classified file is "
            "written.</li>"
            "<li><b>Output filename suffix</b> - appended before the "
            "extension. Default <code>_classified</code>.</li>"
            "<li><b>Classification field</b> - the dimension to write "
            "predictions into. Default <code>classification</code> "
            "(ASPRS standard). Mobile Mapping, Railway and Power lines always write to this "
            "existing field. "
            "Airborne models also support a new name to store raw model IDs in an extra-byte field.</li>"
            "<li><b>Output codes (JSON)</b> - optional overrides keyed "
            "by model class ID, for example <code>{\"5\": 64, \"6\": 65, \"7\": 66}</code>. "
            "Use the model IDs from the selected model's table above (1-9 for Mobile "
            "Mapping, 1-7 for Railway, 1-6 for Power lines). Values must be "
            "integers 0-255; omitted classes use model defaults. Repeated values "
            "merge classes. This parameter applies only to the Mobile Mapping, Railway and "
            "Power lines models (Railway and Power lines: with their licence key) and the "
            "existing classification field. "
            "Model IDs identify mapping rows; "
            "no extra label field is added. "
            "Processing uses this explicit parameter, independently of dock settings.</li>"
            "<li><b>Compute device</b> - <i>Auto</i> uses CUDA when "
            "PyTorch reports it, then Apple MPS, otherwise the CPU. "
            "<i>GPU (CUDA)</i> and <i>GPU (Apple MPS)</i> stop with a "
            "message when that device is not available.</li>"
            "<li><b>Load classified file in QGIS</b> - when on, the "
            "result is added to the project as a point-cloud layer.</li>"
            "</ul>"
            "<p>The output extension follows the input: <code>.las</code> "
            "in -> <code>.las</code> out, anything else -> <code>.laz</code>. "
            "COPC inputs are written as plain LAZ (the COPC spatial "
            "index is not regenerated).</p>"
            "<h4>Advanced parameters - tiling and streaming</h4>"
            "<p>Open the <b>Advanced Parameters</b> fold below to access:</p>"
            "<ul>"
            "<li><b>Process in spatial tiles</b> - splits the input into "
            "an N x N tile grid with a buffer halo, runs inference per "
            "tile and merges core predictions back. For files that do not "
            "fit in memory: a run in one piece is the reference result, and "
            "with the NVIDIA GPU models tiles can give a small share of the "
            "points another label (more with small tiles).</li>"
            "<li><b>Tile size in metres</b> - <code>0</code> means "
            "auto-size to ~10 M points per tile; positive value forces "
            "a square tile side.</li>"
            "<li><b>Tile buffer in metres</b> - context halo around "
            "each tile; predictions inside the buffer are discarded. "
            "<code>0</code> (default) uses the context the model needs "
            "(Airborne NVIDIA GPU engine 91.5 m, Mobile mapping and Railway 35 m, "
            "Power lines 145 m, Airborne standard engine 34 m; less on GPUs with little "
            "memory); a smaller value is raised to it.</li>"
            "<li><b>Files larger than RAM</b> are streamed automatically: "
            "when a file would not fit in memory, it is read in chunks, the "
            "points of each tile go to temporary files in a work folder inside "
            "the output folder (removed at the end), one tile is classified at "
            "a time and the output is written as it goes. The log says when "
            "that happens. Without tiling, a file that does not fit in memory "
            "in one piece is refused with the advice to enable tiling. "
            "<b>Always stream from disk</b> forces streaming, with or "
            "without tiling.</li>"
            "<li><b>Input units</b> - the model works in metres. By "
            "default the unit is read from the file's CRS (WKT or GeoTIFF "
            "keys) and feet are converted before inference; the log says "
            "what was found. Force metres or feet when the header is "
            "missing or wrong.</li>"
            "</ul>"
            "<h4>Notes</h4>"
            "<ul>"
            "<li>Airborne model mappings retain their established defaults. "
            "Mobile Mapping, Railway and Power lines output codes can be customized with the "
            "JSON parameter. "
            "The actual mapping and the model that ran are recorded in the output metadata.</li>"
            "</ul>"
            "<h4>Credits</h4>"
            "<p>" + credits_html() + "</p>")

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(
            QgsProcessingParameterFile(
                self.INPUT,
                self.tr("Input point cloud (LAS / LAZ / COPC)"),
                extension="laz",
                fileFilter="Point clouds (*.las *.laz *.copc.laz)",
            )
        )
        self._add_choice_parameter()
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT_FOLDER,
                self.tr("Output folder"),
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.SUFFIX,
                self.tr("Output filename suffix"),
                defaultValue="_classified",
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.DEVICE,
                self.tr("Compute device"),
                options=self.DEVICE_OPTIONS,
                defaultValue=0,
            )
        )

        # FIELD_NAME tucked under Advanced - 99% of users want the
        # standard ASPRS 'classification' dimension.
        self._add_advanced(
            QgsProcessingParameterString(
                self.FIELD_NAME,
                self.tr(
                    "Classification field (default = ASPRS standard "
                    "'classification' dimension)"
                ),
                defaultValue="classification",
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.LOAD_AS_LAYER,
                self.tr("Load classified file in QGIS when finished"),
                defaultValue=True,
            )
        )
        self._add_advanced(
            QgsProcessingParameterString(
                self.OUTPUT_CODES_JSON,
                self.tr("Mobile Mapping / Railway / Power lines output codes "
                        "(JSON; blank = model defaults)"),
                defaultValue="",
                optional=True,
            )
        )
        # -- Advanced parameters (collapsed in the dialog by default) --
        self._add_advanced(
            QgsProcessingParameterBoolean(
                self.TILE_ENABLED,
                self.tr(
                    "Process in spatial tiles (recommended for very large files)"
                ),
                defaultValue=False,
            )
        )
        self._add_advanced(
            QgsProcessingParameterNumber(
                self.TILE_SIZE_M,
                self.tr(
                    "Tile size in metres (0 = auto, ~10 M points per tile)"
                ),
                type=_NUMBER_DOUBLE,
                defaultValue=0.0,
                minValue=0.0,
                maxValue=50_000.0,
            )
        )
        self._add_advanced(
            QgsProcessingParameterNumber(
                self.TILE_BUFFER_M,
                self.tr("Tile buffer in metres (0 = automatic: the context the model needs)"),
                type=_NUMBER_DOUBLE,
                defaultValue=TILE_DEFAULT_BUFFER_M,
                minValue=0.0,
                maxValue=5_000.0,
            )
        )
        self._add_advanced(
            QgsProcessingParameterBoolean(
                self.TILE_STREAMING,
                self.tr(
                    "Always stream from disk (with tiling on, a file that does not fit "
                    "in RAM is streamed automatically)"
                ),
                defaultValue=False,
            )
        )
        self._add_advanced(
            QgsProcessingParameterEnum(
                self.UNITS,
                self.tr("Input units (the model works in metres)"),
                options=[label for _key, label in UNIT_OVERRIDES],
                defaultValue=0,
            )
        )
        # The classified file itself, so the Graphical Modeler can chain
        # it into a next step (v1.0.2 only returned the folder).
        self.addOutput(
            QgsProcessingOutputFile(
                self.OUTPUT_FILE, self.tr("Classified point cloud")
            )
        )

    # ------------------------------------------------------------------
    def _add_choice_parameter(self):
        raise NotImplementedError

    def _requested_engines(self, parameters, context, feedback):
        """(classifier or None, engines in preference order) for this run."""
        raise NotImplementedError

    @staticmethod
    def _omitted(parameters, name) -> bool:
        """True when the call leaves parameter ``name`` to its default: the key
        is missing (a call or a saved model step of a version that did not
        have the parameter), or its value is None, an empty literal, a null
        QVariant or an inactive property."""
        value = parameters.get(name)
        if isinstance(value, QgsProperty):
            return not value.isActive()
        return (value is None or (isinstance(value, str) and not value.strip())
                or (isinstance(value, QVariant) and value.isNull()))

    def _enum_index(self, parameters, name, context, count, meaning):
        """Index chosen for enum parameter ``name``, validated against ``count``.

        parameterAsEnum turns an out-of-range index, also one computed by an
        expression, into the default, which would silently run another
        model: evaluate and check the value here instead. Only an omitted
        value (missing, None, an empty literal or an inactive property)
        takes the parameter's default; whatever an active expression or
        property returns must itself be a valid index.
        """
        if self._omitted(parameters, name):
            return int(self.parameterDefinition(name).defaultValue() or 0)
        value = parameters.get(name)
        if isinstance(value, QgsProperty):
            source = value.expressionString() or value.field() or value.asExpression()
            evaluated = value.value(context.expressionContext(), None)
            value, ok = evaluated if isinstance(evaluated, tuple) else (evaluated, True)
            if not ok or value is None or (isinstance(value, QVariant) and value.isNull()):
                # Never the default: an active property must give an index.
                raise QgsProcessingException(self.tr(
                    f"{name} must be an integer from 0 to {count - 1} ({meaning}); "
                    f"'{source}' returned no value."))
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        index = None
        if isinstance(value, bool):
            index = None
        elif isinstance(value, int):
            index = value
        elif isinstance(value, float) and value.is_integer():
            index = int(value)
        elif isinstance(value, str) and value.strip().lstrip("-").isdecimal():
            index = int(value.strip())
        if index is None or not 0 <= index < count:
            raise QgsProcessingException(self.tr(
                f"{name} must be an integer from 0 to {count - 1} ({meaning}); got {value!r}."))
        return index

    def _select_engine(self, classifier, device, feedback, fallback_warning=None):
        """First engine of ``classifier`` that runs on ``device``, with the reason
        given as a warning when it is not the primary one.

        ``fallback_warning(reasons, spec)`` writes that warning for a caller
        with its own advice; by default it is the classifier's text."""
        from ..utils.backend_readiness import litept_dependency_status
        reasons = []
        for spec in classifier.engines:
            if not spec.supports_device(device):
                reasons.append(f"{spec.display_name} does not run on '{device}' "
                               f"({spec.device_requirement_text()})")
                continue
            if spec.family == "litept":
                ready, why = litept_dependency_status()
                if not ready:
                    reasons.append(f"{spec.display_name} cannot run: {why}")
                    continue
            if spec is not classifier.primary:
                if fallback_warning is None:
                    feedback.pushWarning(self.tr(
                        f"{classifier.display_name}: {'; '.join(reasons)}. Using its "
                        f"{spec.engine_name} ({len(spec.class_mapping)} classes)."))
                else:
                    feedback.pushWarning(self.tr(fallback_warning(reasons, spec)))
            return spec
        return classifier.primary

    def _engine_for_device(self, classifier, engines, device, feedback):
        """The engine of this run once the device is known, or None to keep the
        requested one: a classifier runs the first of its engines that works
        on the computer."""
        if classifier is not None and len(engines) > 1:
            return self._select_engine(classifier, device, feedback)
        return None

    # ------------------------------------------------------------------
    def _add_advanced(self, param):
        """Add a parameter under the dialog's 'Advanced Parameters' fold."""
        param.setFlags(param.flags() | _FLAG_ADVANCED)
        self.addParameter(param)

    # ------------------------------------------------------------------
    def _guard_input_output_collision(
            self,
            input_path: Path,
            output_path: Path) -> None:
        """Raise if writing would overwrite the input file in place."""
        from ..utils.output_safety import validate_output_paths
        try:
            validate_output_paths([input_path], [output_path])
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

    # ------------------------------------------------------------------
    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from ..core.run_lock import exclusive_run

        if self._allocator_mode is None:
            # Run without its preparation step (a direct call): taken now,
            # still before any wait.
            self._allocator_mode = self._allocator_snapshot()
        # One run at a time in the session (the dock and Processing share
        # the GPU and the RAM the memory plan counts on).
        try:
            with exclusive_run(feedback.isCanceled, feedback.pushInfo):
                return self._process_algorithm(parameters, context, feedback)
        except InterruptedError:
            raise QgsProcessingException(self.tr("Cancelled."))
        except QgsProcessingException as error:
            # An error of the system or of a library may quote a weights file
            # or its folder: the model is named instead (utils.neutral).
            from ..utils.neutral import neutral_text
            said = str(error)
            worded = neutral_text(said)
            if worded == said:
                raise
            raise QgsProcessingException(worded) from error

    def _process_algorithm(self, parameters, context, feedback):
        import numpy as np

        classifier, engines = self._requested_engines(parameters, context, feedback)
        output_codes = self.parameterAsString(parameters, self.OUTPUT_CODES_JSON, context)
        try:
            # Every engine of a classifier shares its output-code rules.
            spec = output_model_spec(engines[0], output_codes)
            field_name = validate_model_output_field(
                spec, self.parameterAsString(parameters, self.FIELD_NAME, context)
            )
        except ValueError as exc:
            raise QgsProcessingException(self.tr(f"Invalid output settings: {exc}")) from exc

        from ..utils.venv_manager import (
            ensure_venv_packages_available,
            get_venv_status,
        )
        from ..utils.model_manager import ModelManager
        from ..utils.logger import log_info, log_error

        is_ready, status_msg = get_venv_status()
        if not is_ready:
            # The button named here is the one the Setup panel shows for the
            # same environment (an environment of an older version is installed
            # again with Reinstall Dependencies, not with the first-install button).
            from ..dialogs.deps_install_dialog import setup_button_label
            raise QgsProcessingException(
                self.tr(
                    f"{PLUGIN_NAME} cannot classify yet: its AI dependencies are "
                    "not ready.\n\n"
                    f"Reason: {status_msg}\n\n"
                    f"Open the Setup panel with Plugins > {PLUGIN_NAME} > Repair "
                    "dependencies (opening a classifier from the toolbar opens it "
                    f"too) and click {setup_button_label()}. The setup installs "
                    "everything in the plugin's own folder, without administrator "
                    "rights and without changing the Python of QGIS.\n\n"
                    "This algorithm works once the setup has finished."
                )
            )
        # Make the venv site-packages importable from this Python process.
        ensure_venv_packages_available()

        input_path = Path(
            self.parameterAsFile(parameters, self.INPUT, context)
        )
        output_folder = Path(
            self.parameterAsString(parameters, self.OUTPUT_FOLDER, context)
        )
        suffix = self.parameterAsString(
            parameters, self.SUFFIX, context) or "_classified"
        device_choice = self.parameterAsEnum(parameters, self.DEVICE, context)
        load_as_layer = self.parameterAsBool(
            parameters, self.LOAD_AS_LAYER, context
        )
        tile_enabled = self.parameterAsBool(
            parameters, self.TILE_ENABLED, context
        )
        tile_size_m = float(self.parameterAsDouble(
            parameters, self.TILE_SIZE_M, context
        ))
        tile_buffer_m = float(self.parameterAsDouble(
            parameters, self.TILE_BUFFER_M, context
        ))
        tile_auto = tile_size_m <= 0.0
        tile_streaming = self.parameterAsBool(
            parameters, self.TILE_STREAMING, context
        )
        units_idx = self.parameterAsEnum(parameters, self.UNITS, context)
        if not 0 <= units_idx < len(UNIT_OVERRIDES):
            units_idx = 0
        units_override = UNIT_OVERRIDES[units_idx][0]

        # Before anything is computed: a folder that can only be read (a network
        # share) takes no result.
        from ..utils.output_safety import OutputFolderError, require_writable_folder
        try:
            require_writable_folder(output_folder)
        except OutputFolderError as exc:
            raise QgsProcessingException(self.tr(str(exc))) from exc

        # Resolve the compute device ("cuda", "mps" or "cpu"). The venv
        # was made importable above.
        from ..core.native_libraries import load_library
        torch = load_library("torch")
        cuda_available = torch.cuda.is_available()
        mps_attr = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_attr is not None and mps_attr.is_available())
        if device_choice == 1:
            if not cuda_available:
                raise QgsProcessingException(self.tr(
                    "CUDA was requested but no usable GPU is available."
                ))
            device = "cuda"
        elif device_choice == 3:
            if not mps_available:
                raise QgsProcessingException(self.tr(
                    "Apple MPS was requested but is not available in this "
                    "torch build."
                ))
            device = "mps"
        elif device_choice == 2:
            device = "cpu"
        else:
            device = "cuda" if cuda_available else (
                "mps" if mps_available else "cpu"
            )
        engine = self._engine_for_device(classifier, engines, device, feedback)
        if engine is not None:
            spec = output_model_spec(engine, output_codes)
        if not spec.supports_device(device):
            raise QgsProcessingException(self.tr(
                f"The {spec.short_name} does not run on '{device}' "
                f"({spec.device_requirement_text()}). Choose another classifier "
                "or compute device."
            ))
        manager = ModelManager(spec)

        # First use of a model: download its weights here (SHA-256
        # verified), so Processing and qgis_process need no manual step.
        if not manager.is_model_available():
            feedback.pushInfo(self.tr(
                f"Downloading the {spec.short_name} weights (first use, "
                f"about {spec.weights_size_mb:.0f} MB)..."
            ))

            def download_progress(received, total):
                if total > 0:
                    feedback.setProgress(min(99.0, 100.0 * received / total))

            try:
                ok, msg = manager.ensure_available(
                    download_progress, feedback.isCanceled)
            except InterruptedError:
                raise QgsProcessingException(self.tr("Cancelled."))
            if not ok:
                raise QgsProcessingException(msg)
            feedback.setProgress(0)

        # Imports deferred until dependencies are confirmed
        import laspy
        from ..core.backends import create_backend
        from ..workers.classifier_task import (
            ASPRS_CLASSIFICATION_FIELD,
            _classify_tiled,
            _ensure_asprs_classification_capacity,
            _resolve_output_path,
            output_record_length,
            _strip_copc_vlrs,
            _write_las,
        )

        from ..workers.classifier_task import (bind_ground_hooks, ground_cell_of, ground_estimate,
                                               ground_too_large_message)
        from ..core.memory import GROUND_BYTES_PER_CELL, ground_warning

        from ..utils.output_safety import (validate_label_field, read_complete, TruncatedFileError,
                                           checked_predictions,
                                           label_values, assign_labels, add_label_metadata, add_extra_dim_preserving_raw,
                                           extra_dim_description, promotion_crs_warning)
        # Created (not loaded) now: the plan needs to know whether the model
        # takes the height above ground, whose ground raster costs memory.
        backend = create_backend(
            spec, manager.get_model_path(), log=feedback.pushWarning,
        )
        if self._allocator_mode is not None and hasattr(backend, "allocator_mode"):
            backend.allocator_mode = self._allocator_mode
        ground_cell = ground_cell_of(backend)
        with laspy.open(str(input_path)) as reader:
            field_name = validate_label_field(reader.header.point_format, field_name, laspy)
            n_points = int(reader.header.point_count)
            record_length = int(reader.header.point_format.size)
            new_records = output_record_length(
                reader.header.point_format, field_name, spec.class_mapping)
            try:
                planned_units = resolve_units(reader.header, units_override)
            except ValueError:
                planned_units = None
            crs_warning = ""
            if planned_units is not None and not planned_units.angular:
                # Decided before any inference: a legacy file whose labels may
                # need LAS 1.4 point formats 6 to 10 and whose CRS cannot be
                # rewritten as the WKT these formats require. The run goes on.
                crs_warning = promotion_crs_warning(
                    reader.header, field_name, spec.class_mapping, input_path.name)
            ground_cells, ground_w, ground_h = ground_estimate(
                reader.header, planned_units, ground_cell)
        if crs_warning:
            feedback.pushWarning(self.tr(crs_warning))
        conflict = planned_units.conflict if planned_units is not None else ""
        if conflict:
            feedback.pushWarning(self.tr(f"{input_path.name}: {conflict}"))
        elif planned_units is not None and not planned_units.detected and not planned_units.angular:
            # Metres assumed for a file that states no unit: a file in feet would
            # be read 3.28 times too large. Shown as a warning, not an info line.
            feedback.pushWarning(self.tr(
                f"{input_path.name}: {planned_units.source}. If its coordinates are in feet, "
                "set 'Input units' and run again."))
        if planned_units is not None and not planned_units.angular and planned_units.z_down:
            # Heights on a downward axis (a depth CRS): the model is given -Z.
            feedback.pushWarning(self.tr(depth_axis_notice(input_path.name)))
        # Tiling is the user's choice; streaming follows from the memory the
        # file needs, and TILE_STREAMING forces it (with or without tiling).
        mode, reason = plan_processing(n_points, record_length, tile_enabled,
                                       force_streaming=tile_streaming,
                                       bytes_per_point=bytes_per_tile_point(spec.family),
                                       output_record_length=new_records,
                                       ground_cells=ground_cells)
        if mode == "ground_too_large":
            raise QgsProcessingException(self.tr(ground_too_large_message(input_path.name, reason)))
        ground_note = ground_warning(ground_cells, ground_w, ground_h, input_path.name)
        if ground_note:
            feedback.pushWarning(self.tr(ground_note))
        if mode == "too_large":
            raise QgsProcessingException(self.tr(
                f"Not enough memory to classify {input_path.name} in one piece: {reason} "
                "Tick 'Process in spatial tiles' (TILE_ENABLED, under Advanced parameters) and "
                "run again: the file is then classified tile by tile, and streamed from disk "
                "when it does not fit in memory."))
        if reason:
            feedback.pushInfo(self.tr(f"{input_path.name}: {reason}"))
        if not tile_enabled and mode == "streaming":
            tile_auto = True  # TILE_STREAMING without tiling: automatic tiles
        output_path = _resolve_output_path(input_path, output_folder, suffix)
        self._guard_input_output_collision(input_path, output_path)

        # Snapshot includes explicit output code overrides, independent
        # of interactive dock settings. Both writers record it in the VLR.
        class_mapping = spec.class_mapping
        if supports_output_codes(spec):
            feedback.pushInfo(self.tr(
                f"Output codes of the {spec.short_name}: {output_codes_json(spec)}"))

        if classifier is not None:
            feedback.pushInfo(self.tr(f"Classifier: {classifier.display_name}"))
        feedback.pushInfo(self.tr(f"Model: {spec.display_name}"))
        backend_loaded = False

        def ensure_loaded():
            nonlocal backend_loaded
            if not backend_loaded:
                backend.load(device)
                backend_loaded = True

        def predict_fn(xyz_m, progress_cb):
            ensure_loaded()
            return backend.predict(xyz_m, progress_cb, feedback.isCanceled)

        def context_buffer():
            ensure_loaded()  # the need depends on the GPU (crop budget)
            return getattr(backend, "context_buffer_m", None)
        # Tiles share the file's origin and use the model's context as buffer
        # (see LitePTBackend.set_reference_origin, core.tiling.resolve_buffer).
        predict_fn.set_reference_origin = getattr(backend, "set_reference_origin", None)
        predict_fn.context_buffer = context_buffer
        predict_fn.bytes_per_point = bytes_per_tile_point(spec.family)

        # One ground for a file processed in tiles or streamed (models that
        # take the height above ground), as in the panel. These hooks use only
        # the settings of the model card, so the network need not be loaded
        # for them; cancel and progress follow the ground computation.
        ground_size = (f", about {ground_cells * GROUND_BYTES_PER_CELL / 1024 ** 3:.1f} GB"
                       if ground_note else "")

        def ground_progress(fraction):
            if fraction >= 1.0:
                feedback.setProgressText(self.tr(f"Running the {spec.short_name}"))
            else:
                feedback.setProgressText(self.tr(
                    "Computing the ground for the height above ground "
                    f"({fraction:.0%}{ground_size})"))

        predict_fn = bind_ground_hooks(predict_fn, backend, feedback.isCanceled, ground_progress)

        # ---- Streaming dispatch (writes the output directly) ----------------
        is_asprs_field = field_name.lower() == ASPRS_CLASSIFICATION_FIELD
        if mode == "streaming":
            from ..workers.streaming_classifier import streaming_tiled_classify

            output_path = _resolve_output_path(
                input_path, output_folder, suffix
            )
            self._guard_input_output_collision(input_path, output_path)
            if output_path.exists():
                feedback.pushWarning(self.tr(
                    f"Output {output_path.name} already exists - overwriting."
                ))

            def stream_progress(p):
                if feedback.isCanceled():
                    raise InterruptedError()
                feedback.setProgress(int(min(100, max(0, p))))

            feedback.pushInfo(self.tr(
                "Streaming the file from disk in tiles (it is not loaded into RAM)."
            ))
            try:
                written = streaming_tiled_classify(
                    input_path=input_path,
                    output_path=output_path,
                    predict_fn=predict_fn,
                    device=device,
                    class_mapping=class_mapping,
                    field_description=f"AI classification ({spec.public_id})",
                    model_spec=spec,
                    laspy_module=laspy,
                    progress_callback=stream_progress,
                    cancel_callback=feedback.isCanceled,
                    field_name=field_name,
                    tile_auto=tile_auto,
                    tile_size_m=None if tile_auto else tile_size_m,
                    buffer_m=tile_buffer_m,
                    info_callback=feedback.pushInfo,
                    warning_callback=feedback.pushWarning,
                    units_override=units_override,
                    warn_crs=False,     # said above, before the plan
                )
            except InterruptedError:
                raise QgsProcessingException(self.tr("Cancelled."))
            except ValueError as exc:
                # A file cut short, found while it is streamed: said with its
                # name, as a message; the output is published only when complete.
                text = str(exc)
                if not text.startswith(("Truncated LAS/LAZ", "Cannot decode LAS/LAZ")):
                    raise
                raise QgsProcessingException(self.tr(
                    f"{input_path.name}: {text} The file is truncated or damaged (cut during a "
                    "copy or a download?). Nothing was written; get a complete copy of the "
                    "file and run again.")) from None
            finally:
                backend.unload()

            if written is None:
                raise QgsProcessingException(
                    self.tr("Streaming classification returned no result.")
                )

            log_info(f"Streaming processing wrote {written}")
            if load_as_layer:
                self._register_output_layer(written, context, feedback, spec, field_name)
            return {
                self.OUTPUT_FOLDER: str(output_folder),
                self.OUTPUT_FILE: str(written),
            }

        feedback.pushInfo(self.tr(f"Loading {input_path.name}..."))
        try:
            with laspy.open(str(input_path), laz_backend=laspy.LazBackend.LazrsParallel) as reader:
                las = read_complete(reader, input_path.name)
        except TruncatedFileError as exc:
            # A file cut short: said with its name and both counts, as a
            # message (not a traceback); nothing has been written.
            backend.unload()
            raise QgsProcessingException(self.tr(str(exc))) from None

        if len(las.x) == 0:
            raise QgsProcessingException(
                self.tr("Input file has zero points - nothing to classify.")
            )

        units = resolve_units(las.header, units_override)
        if units.angular:
            raise QgsProcessingException(self.tr(
                "The input is in geographic coordinates (degrees). The model "
                "needs projected coordinates: reproject the file (for example "
                "to the local UTM zone) and run again."
            ))
        feedback.pushInfo(self.tr(f"Coordinate units: {units.describe()}"))
        pcd = units.apply(np.transpose(np.array([las.x, las.y, las.z])))

        def progress_cb(p):
            if feedback.isCanceled():
                raise InterruptedError()
            feedback.setProgress(min(100, max(0, int(p))))

        feedback.pushInfo(self.tr(
            f"Running the {spec.short_name} on {device.upper()}..."
        ))
        try:
            if mode == "tiled":
                feedback.pushInfo(self.tr(
                    "Tiling enabled "
                    f"(auto={tile_auto}, tile={tile_size_m or 'auto'} m, "
                    f"buffer={'automatic' if tile_buffer_m <= 0 else f'{tile_buffer_m:g} m'})."
                ))
                preds = _classify_tiled(
                    pcd, predict_fn, progress_cb, feedback.isCanceled,
                    auto=tile_auto,
                    tile_size_m=None if tile_auto else tile_size_m,
                    buffer_m=tile_buffer_m,
                )
            else:
                preds = predict_fn(pcd, progress_cb)
        except InterruptedError:
            raise QgsProcessingException(self.tr("Cancelled."))
        except Exception as exc:  # pragma: no cover - surfaced to user
            log_error(f"Inference failed: {exc}")
            raise QgsProcessingException(
                self.tr(f"Classification failed: {exc}")
            )
        finally:
            backend.unload()

        if preds is None:
            raise QgsProcessingException(
                self.tr("Classifier returned no results.")
            )

        preds = checked_predictions(preds, len(las.points))
        is_asprs_field = field_name == ASPRS_CLASSIFICATION_FIELD
        asprs = label_values(preds, class_mapping, raw_ids=not is_asprs_field)

        if is_asprs_field:
            try:
                max_code = int(asprs.max())
            except ValueError:
                max_code = 0
            las = _ensure_asprs_classification_capacity(
                las, laspy, max_code,
                preserve_legacy_angle=not supports_output_codes(spec),
                info=lambda note: feedback.pushInfo(self.tr(note)))
            las.classification = asprs.astype(np.uint8)
            feedback.pushInfo(
                self.tr(
                    "Writing to standard ASPRS 'classification' dimension "
                    f"(point format {las.point_format.id}, "
                    f"LAS {las.header.version})."
                )
            )
        else:
            if field_name in las.point_format.dimension_names:
                assign_labels(las, field_name, asprs)
            else:
                add_extra_dim_preserving_raw(las, laspy.ExtraBytesParams(
                    name=field_name, type="int32",
                    description=extra_dim_description(f"AI classification ({spec.public_id})"),
                ))
                assign_labels(las, field_name, asprs)
            feedback.pushInfo(
                self.tr(
                    f"Writing to extra-byte field '{field_name}' "
                    "(non-standard, not ASPRS-compliant)."
                )
            )

        add_label_metadata(las.header, spec, field_name)
        _strip_copc_vlrs(las)
        from ..utils.output_safety import make_writable
        for note in make_writable(las.header):
            feedback.pushInfo(self.tr(note))

        output_path = _resolve_output_path(input_path, output_folder, suffix)
        self._guard_input_output_collision(input_path, output_path)
        if output_path.exists():
            feedback.pushWarning(self.tr(
                f"Output {output_path.name} already exists - overwriting."
            ))
        feedback.pushInfo(self.tr(f"Writing {output_path.name}..."))
        try:
            _write_las(las, output_path, laspy, cancel_callback=feedback.isCanceled)
        except InterruptedError:
            raise QgsProcessingException(self.tr("Cancelled."))

        log_info(f"Processing algorithm wrote {output_path}")

        if load_as_layer:
            self._register_output_layer(output_path, context, feedback, spec, field_name)

        return {
            self.OUTPUT_FOLDER: str(output_folder),
            self.OUTPUT_FILE: str(output_path),
        }

    # ------------------------------------------------------------------
    def _register_output_layer(self, output_path: Path, context, feedback, spec=None,
                               field_name="classification") -> None:
        """Ask Processing to load the result once the algorithm has finished.

        ``processAlgorithm`` runs in a worker thread when launched from
        the Toolbox, and creating a layer plus adding it to the project
        from there is not thread-safe (v1.0.2 did exactly that and could
        crash QGIS). ``addLayerToLoadOnCompletion`` defers the load to
        the main thread; the post-processor then attaches the 3D
        renderer there, so a 3D Map View shows the points instead of a
        flat sprite.
        """
        project = context.project()
        if project is None:
            feedback.pushInfo(self.tr(
                "No project in this context; the classified file is not "
                "loaded as a layer."
            ))
            return

        # This method runs in the Processing worker. Keep the primary output
        # as OUTPUT_FILE and register only the optional compatible viewing copy.
        from ..utils.pointcloud_view import prepare_qgis_view
        view_path = prepare_qgis_view(
            output_path, cancel_callback=feedback.isCanceled,
            info_callback=feedback.pushInfo, warning_callback=feedback.pushWarning,
        )
        if feedback.isCanceled():
            return

        details = QgsProcessingContext.LayerDetails(
            output_path.stem, project, self.OUTPUT_FILE, _POINT_CLOUD_HINT
        )
        # Processing only keeps a weak reference to the post-processor;
        # one that is garbage-collected is silently skipped.
        standard_field = spec is not None and field_name.strip().lower() == "classification"
        self._post_processor = _PointCloud3DPostProcessor(
            spec.class_mapping if standard_field else None,
            classify_2d=bool(standard_field and supports_output_codes(spec)),
            primary_output=output_path,
        )
        details.setPostProcessor(self._post_processor)
        context.addLayerToLoadOnCompletion(str(view_path), details)
        feedback.pushInfo(self.tr(
            f"'{view_path.name}' will be added to the project when the "
            "algorithm finishes."
        ))


# Point-cloud hint for addLayerToLoadOnCompletion (QGIS >= 3.22); older
# builds fall back to the generic loader, which also handles LAS/LAZ.
_POINT_CLOUD_HINT = getattr(
    QgsProcessingUtils.LayerHint, "PointCloud",
    QgsProcessingUtils.LayerHint.UnknownType,
)


class _PointCloud3DPostProcessor(QgsProcessingLayerPostProcessorInterface):
    """Runs on the main thread after Processing loaded the output layer."""

    def __init__(self, class_mapping=None, classify_2d=False, primary_output=None):
        super().__init__()
        from copy import deepcopy
        self.class_mapping = deepcopy(class_mapping)
        self.classify_2d = classify_2d
        self.primary_output = primary_output

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        try:
            from ..utils.helpers import enable_point_cloud_3d_rendering
            enable_point_cloud_3d_rendering(layer, self.class_mapping, self.classify_2d)
        except Exception as exc:
            feedback.pushWarning(
                f"Could not attach a 3D renderer to '{layer.name()}': {exc}"
            )
        if self.primary_output is not None:
            # Viewing copies of earlier runs that no layer uses any more.
            try:
                from ..utils.pointcloud_view import remove_stale_views
                project = context.project() if context is not None else None
                in_use = ([lyr.source() for lyr in project.mapLayers().values()]
                          if project is not None else [])
                remove_stale_views(self.primary_output, keep=layer.source(), in_use=in_use)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)


class ClassifyPointCloudAlgorithm(_ClassifyAlgorithmBase):
    """Version 1.3 interface: choose a classifier (acquisition type)."""

    def createInstance(self):  # noqa: N802
        return ClassifyPointCloudAlgorithm()

    def name(self) -> str:
        return "classify_point_cloud"

    def displayName(self) -> str:  # noqa: N802
        return self.tr("Classify LiDAR point cloud (airborne, mobile mapping, railway, power lines)")

    def _intro_help(self) -> str:
        return (
            "<p>Deep-learning semantic segmentation of airborne and Mobile Mapping "
            "point clouds (LAS / LAZ / COPC). Choose the classifier for the "
            "acquisition type: Airborne or Mobile mapping (nine classes, editable "
            "output codes). The Railway and Power lines classifiers are members' "
            "models: " + _members_unlock_text() + "</p>"
        )

    def _models_help(self) -> str:
        return "<h4>Classifiers</h4>" + self._classifiers_help()

    def _choice_help(self) -> str:
        return (
            "<li><b>Classifier</b> - Airborne (0), Mobile mapping (1), Railway (2) "
            "or Power lines (3). Railway and Power lines are members' models: "
            + _members_unlock_text() + " Mobile mapping, "
            "Railway and Power lines need an NVIDIA CUDA GPU. "
            "Airborne uses its NVIDIA GPU engine on NVIDIA CUDA GPUs and its standard engine "
            "elsewhere; the log says which engine ran and why. "
            "The weights download automatically the first time a model is used "
            "(SHA-256 verified). Scripts and models from versions 1.0 to 1.2 use "
            "the algorithm <code>aeriallidar:classify_lidar</code> and its "
            "<code>MODEL</code> parameter, which keep working.</li>"
        )

    def _add_choice_parameter(self):
        # Index order is part of the public interface (saved models store
        # the index): append new classifiers only.
        self.addParameter(
            QgsProcessingParameterEnum(
                self.CLASSIFIER,
                self.tr("Classifier"),
                options=[classifier.list_label for classifier in CLASSIFIERS],
                defaultValue=0,
            )
        )

    def _requested_engines(self, parameters, context, feedback):
        index = self._enum_index(parameters, self.CLASSIFIER, context, len(CLASSIFIERS),
                                 "0 Airborne, 1 Mobile mapping, 2 Railway, 3 Power lines")
        classifier = CLASSIFIERS[index]
        if classifier.access:
            # A members' classifier: the daily check of the licence, if one is due
            # (qgis_process and models never open the panel that does it).
            from ..utils import licence
            licence.refresh_quietly()
        if classifier.locked:
            raise QgsProcessingException(self.tr(
                f"{classifier.display_name}: locked on this computer. {classifier.access_message()}"))
        return classifier, classifier.engines


class ClassifyLidarAlgorithm(_ClassifyAlgorithmBase):
    """Interface of versions 1.0 to 1.2: choose one model by index.

    Deprecated (hidden from the Toolbox) but fully supported, so saved
    Graphical Modeler models, scripts and qgis_process calls keep running
    and editing the model they name.

    Version 1.0 had one model, today's standard engine, and no MODEL parameter; 1.1
    added MODEL with the NVIDIA GPU engine (index 0) as its default. A 1.0 call
    or a model step saved by 1.0 reaches this algorithm without MODEL (QGIS
    passes only the parameters a step stores), so it asks for the NVIDIA GPU
    engine. Where that engine cannot run (CPU or Apple chosen, no
    CUDA GPU, GPU dependencies missing), the run uses the Airborne
    classifier's other engine, the standard one, exactly as classify_point_cloud
    does, which gives the labels of 1.0 for a 1.0 call; a warning says so.
    Where it runs, a call without MODEL keeps the default of 1.1 and later
    (the NVIDIA GPU engine), with a warning that its labels differ from 1.0's
    and how to keep the 1.0 model. Nothing in a call without MODEL proves
    that it comes from 1.0: a later script may rely on the default with the
    same keys. Only the opposite can be seen (UNITS, OUTPUT_CODES_JSON or
    DEVICE=3, which 1.0 did not have), so the warning is given to every call
    without MODEL.
    """

    # Set by _requested_engines for the run.
    _model_omitted = False

    def createInstance(self):  # noqa: N802
        return ClassifyLidarAlgorithm()

    def name(self) -> str:
        return "classify_lidar"

    def displayName(self) -> str:  # noqa: N802
        return self.tr("Classify LiDAR point cloud with a chosen model (1.0 to 1.2 interface)")

    def flags(self):
        return super().flags() | _ALG_DEPRECATED

    def _intro_help(self) -> str:
        return (
            "<p>The algorithm of versions 1.0 to 1.2, kept for saved models, scripts "
            "and <code>qgis_process</code> calls: <code>MODEL</code> selects one model "
            "by its index. New work should use <i>Classify LiDAR point cloud</i> "
            "(<code>aeriallidar:classify_point_cloud</code>), which picks the model "
            "for the computer.</p>"
            "<p>MODEL 0, Airborne (NVIDIA GPU engine), is the default since version 1.1 and "
            "needs an NVIDIA CUDA GPU. On another device (CPU or Apple chosen, no CUDA GPU) "
            "the run uses the Airborne classifier's other engine, MODEL 1, Airborne (standard "
            "engine), as <i>Classify LiDAR point cloud</i> does, and a warning says so. "
            "Version 1.0 had no MODEL parameter: its only model was today's MODEL 1, so "
            "its calls and saved models give the labels of 1.0 on the CPU, and those of "
            "MODEL 0, with a warning, where a CUDA GPU is used. Set MODEL=1 to keep "
            "the labels of 1.0 on every device.</p>"
        )

    def _models_help(self) -> str:
        return "<h4>Models</h4>" + "".join(
            f"<p><b>{index} - {spec.display_name}</b> ({spec.device_requirement_text()}): "
            f"{spec.description} Licence: {spec.licence}.</p>" + self._engine_table(spec)
            for index, spec in enumerate(MODELS)
        )

    def _choice_help(self) -> str:
        return (
            "<li><b>Model</b> - " + _model_index_list() + ". "
            "The Railway (3) and Power lines (4) models are members' models: "
            + _members_unlock_text() + " Models 0, 2, 3 and 4 need an "
            "NVIDIA CUDA GPU; where model 0 (the default) cannot run, "
            "model 1 runs instead, with a warning. The weights download "
            "automatically the first time a model is used (SHA-256 verified).</li>"
        )

    def _add_choice_parameter(self):
        # Index order is part of the public interface: append only.
        self.addParameter(
            QgsProcessingParameterEnum(
                self.MODEL,
                self.tr("Model"),
                options=[spec.display_name for spec in MODELS],
                defaultValue=0,
            )
        )

    def _requested_engines(self, parameters, context, feedback):
        index = self._enum_index(
            parameters, self.MODEL, context, len(MODELS),
            _model_index_list())
        self._model_omitted = self._omitted(parameters, self.MODEL)
        spec = MODELS[index]
        try:
            if classifier_for_model(spec.id).access:
                from ..utils import licence
                licence.refresh_quietly()
        except KeyError:
            pass
        if model_locked(spec.id):
            classifier = classifier_for_model(spec.id)
            raise QgsProcessingException(self.tr(
                f"The {spec.short_name} is locked on this computer. "
                f"{classifier.access_message()}"))
        return None, (spec,)

    def _engine_for_device(self, classifier, engines, device, feedback):
        """MODEL names one engine. When it is the first engine of a classifier
        that has others (Airborne, NVIDIA GPU engine) and cannot run here, the
        classifier's next engine runs, chosen as classify_point_cloud chooses
        it (the same function), with a warning of its own. Every other model
        runs as named, or stops with its device message."""
        spec = engines[0]
        try:
            owner = classifier_for_model(spec.id)
        except KeyError:
            return None
        if len(owner.engines) < 2 or owner.primary.id != spec.id:
            return None
        chosen = self._select_engine(owner, device, feedback,
                                     fallback_warning=self._fallback_warning)
        if chosen.id == spec.id and self._model_omitted:
            feedback.pushWarning(self.tr(self._default_model_warning(spec, owner)))
        return chosen

    def _fallback_warning(self, reasons, spec):
        """Warning of a run whose MODEL (given or by default) cannot run here."""
        asked = classifier_for_model(spec.id).primary
        if self._model_omitted:
            lead = (f"This call does not set MODEL, so it asks for the default model, "
                    f"{asked.display_name}. ")
        else:
            lead = f"MODEL=0 asks for {asked.display_name}. "
        return (
            f"{lead}{'; '.join(reasons)}. {spec.display_name} ran instead "
            f"({len(spec.class_mapping)} classes): the Airborne classifier's other engine, "
            "which 'Classify LiDAR point cloud' uses on this computer, and the model of "
            f"versions 1.0.x. To choose the model yourself, set MODEL=1 for "
            f"{spec.display_name} on any device, or MODEL=0 for {asked.display_name} on "
            "an NVIDIA CUDA GPU.")

    @staticmethod
    def _default_model_warning(spec, owner):
        """Warning of a call without MODEL that runs the default model of 1.1+."""
        other = owner.engines[1]
        return (
            f"This call does not set MODEL, so it runs the default model, {spec.display_name}, "
            "on this NVIDIA CUDA GPU. Versions 1.0.x had one model, "
            f"{other.display_name}; since version 1.1 a call without MODEL runs "
            f"{spec.display_name} where a CUDA GPU is present, and its labels differ from "
            f"those of a 1.0.x run. To keep the model of 1.0.x, set MODEL=1 "
            f"({other.display_name}), or run 'Classify LiDAR point cloud' "
            "(aeriallidar:classify_point_cloud) with the Airborne classifier on the CPU "
            f"(DEVICE=2). Set MODEL=0 to choose {spec.display_name} and stop this warning.")
