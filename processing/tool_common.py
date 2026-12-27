"""Shared parts of the tool algorithms (class from polygons, footprints).

What both need from QGIS: the file behind a point-cloud parameter, the
coordinate reference system of that file, and the loading of a result
once the algorithm has finished.
"""
import logging
import os
import re
from contextlib import contextmanager
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingUtils,
    QgsUnitTypes,
)

from ..utils.pointcloud_view import VIEW_SUFFIX, is_view_file

_LOG = logging.getLogger(__name__)

POINT_CLOUD_FILTER = "Point clouds (*.las *.laz *.LAS *.LAZ)"
_VIEW_NAME = re.compile(r"\.[0-9a-f]{12}" + re.escape(VIEW_SUFFIX) + "$", re.IGNORECASE)
_POINT_CLOUD_HINT = getattr(
    QgsProcessingUtils.LayerHint, "PointCloud",
    QgsProcessingUtils.LayerHint.UnknownType,
)


TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
QGIS_VERSION = Qgis.QGIS_VERSION_INT


def field_type(kind):
    """The type of a field ("double", "int" or "text") as QgsField takes it
    in this QGIS: a QMetaType.Type from 3.38 on, a QVariant.Type before (it
    refuses the other one with a TypeError). The version decides, not the
    names that exist: PyQt5 has QMetaType.Type in every QGIS."""
    if QGIS_VERSION >= 33800:
        from qgis.PyQt.QtCore import QMetaType
        return {"double": QMetaType.Type.Double, "int": QMetaType.Type.Int,
                "text": QMetaType.Type.QString}[kind]
    from qgis.PyQt.QtCore import QVariant
    return {"double": QVariant.Double, "int": QVariant.Int, "text": QVariant.String}[kind]


def prepare_tools(feedback, packages=None, label="the tools' packages", requirements=None):
    """Make the tools environment ready (created at first use) with
    ``packages`` (default: the base set). Returns its Python. Raises
    QgsProcessingException with what to do when it cannot be prepared."""
    from ..utils import tools_env
    try:
        tools_env.ensure(packages or tools_env.BASE_PACKAGES, label,
                         feedback.pushInfo, feedback.isCanceled, requirements)
    except tools_env.ToolSetupError as exc:
        raise QgsProcessingException(str(exc)) from exc
    return tools_env.tools_python()


def las_info(path, feedback, classes=False) -> dict:
    """Header facts of a LAS / LAZ file (tools/las_info.py), read in the
    tools environment. With ``classes``: the exact number of points of
    every class (a full read of the file)."""
    import json
    from ..utils import tools_env
    from ..utils.tool_process import ToolCancelled, run_tool

    lines = []
    cmd = [tools_env.tools_python(), str(TOOLS_DIR / "las_info.py"), str(path)]
    if classes:
        cmd.append("--classes")
    try:
        code = run_tool(cmd, lines.append, feedback.isCanceled, warn=feedback.pushWarning)
    except ToolCancelled:
        raise QgsProcessingException("Cancelled.") from None
    except FileNotFoundError as exc:
        raise QgsProcessingException(f"The tools environment could not be started: {exc}") from exc
    info = None
    for line in reversed(lines):
        try:
            candidate = json.loads(line)
        except ValueError:
            candidate = None
        if isinstance(candidate, dict):
            info = candidate
            break
    if info is None or code != 0 or "error" in info:
        reason = (info or {}).get("error") or " | ".join(lines[-5:]) or f"exit code {code}"
        raise QgsProcessingException(f"'{Path(path).name}' could not be read: {reason}")
    return info


def primary_of_view(path) -> Path:
    """The LAS / LAZ a viewing copy (``*.qgis-view.copc.laz``) was made from.

    The plugin loads such a copy when QGIS cannot display the classified
    file itself; the copy may be reordered, so tools read the original.
    Raises FileNotFoundError when the original is no longer next to it.
    """
    path = Path(path)
    stem = _VIEW_NAME.sub("", path.name)
    for suffix in (".laz", ".las", ".LAZ", ".LAS"):
        candidate = path.with_name(stem + suffix)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"'{path.name}' is a display copy made by the plugin, and the classified file it "
        f"was made from ({stem}.laz) is no longer in the same folder. Choose the "
        "classified LAS / LAZ file itself.")


def full_path(text) -> str:
    """The complete path of a file or folder given relative to the folder
    QGIS was started in (qgis_process, a script). The programs of the tools
    run in other folders, and a result keeps the path of its input. A
    complete path stays as it is written."""
    text = str(text or "")
    return os.path.abspath(text) if text and not os.path.isabs(text) else text


def point_cloud_file(algorithm, parameters, name, context):
    """(file, None) behind the point-cloud parameter ``name``.

    The parameter is a file, not a layer: QGIS cannot open every valid
    LAS file as a layer (some builds refuse LAS 1.4 files with extra
    fields, and some have no point-cloud reader at all), and the tools
    must work on those too. A display copy made by the plugin is replaced
    by the file it was made from.
    """
    text = algorithm.parameterAsFile(parameters, name, context)
    if not text:
        text = algorithm.parameterAsString(parameters, name, context)
    text = (text or "").split("|")[0]
    if not text or not os.path.isfile(text):
        raise QgsProcessingException(
            f"The point cloud '{text}' is not a file on this computer. Choose a LAS / LAZ "
            "file. Remote and EPT sources are not supported: export them to LAZ first.")
    path = Path(full_path(text))
    if is_view_file(path):
        try:
            path = primary_of_view(path)
        except FileNotFoundError as exc:
            raise QgsProcessingException(str(exc)) from exc
    if path.suffix.lower() not in (".las", ".laz"):
        raise QgsProcessingException(
            f"'{path.name}' is not a LAS / LAZ file. Export the point cloud to LAZ first.")
    return path, None


def las_header_crs(info) -> QgsCoordinateReferenceSystem:
    """CRS written in the header of a LAS / LAZ file, from ``las_info``
    (invalid when the file has none): the WKT record first, then the EPSG
    code of the GeoTIFF keys (LAS 1.0 to 1.3)."""
    if info.get("wkt"):
        crs = QgsCoordinateReferenceSystem.fromWkt(str(info["wkt"]))
        if crs.isValid():
            return crs
    if info.get("epsg"):
        crs = QgsCoordinateReferenceSystem.fromEpsgId(int(info["epsg"]))
        if crs.isValid():
            return crs
    return QgsCoordinateReferenceSystem()


def units_of_crs(crs):
    """The units of coordinates in ``crs``, for a point cloud whose file does
    not state its own: a utils.las_units.LinearUnits (the heights in the unit
    of the vertical part or the third axis when the CRS has one). None for a
    CRS in degrees, or whose unit cannot be told."""
    from ..utils import las_units
    try:
        text = crs.toWkt(Qgis.CrsWktVariant.Wkt2_2019)
    except AttributeError:                      # QGIS before 3.36
        text = crs.toWkt(QgsCoordinateReferenceSystem.WKT2_2019)
    found = las_units.units_from_wkt(text)
    if found is None and not crs.isGeographic():
        try:
            metres = Qgis.DistanceUnit.Meters
        except AttributeError:
            metres = QgsUnitTypes.DistanceMeters
        factor = float(QgsUnitTypes.fromUnitToUnitFactor(crs.mapUnits(), metres))
        found = las_units.LinearUnits(factor, factor, "CRS") if factor > 0 else None
    return None if found is None or found.angular else found


def classifier_units(name, info, crs, wrong=False) -> int:
    """The choice of 'Input units' for a classifier of the plugin that reads
    the point cloud ``name``, whose file states no CRS (``info``: its
    las_info), or a wrong one (``wrong``): the unit of ``crs``, the CRS the
    user gave. 0, as the file says, when there is nothing to tell. Refuses a
    CRS a classifier cannot be told: it takes one unit for X, Y and Z."""
    from ..utils import las_units
    if not crs.isValid() or (info.get("crs_record") and not wrong):
        return 0
    units, label = units_of_crs(crs), crs.authid() or crs.description()
    if units is None:
        raise QgsProcessingException(
            f"{name} has to be classified first, which needs a CRS in metres or feet: {label} is in "
            "degrees, or its unit is not known. Reproject the point cloud to a projected CRS "
            "(Processing > Point cloud data management > Reproject), then run the tool again. "
            "Nothing was classified.")
    choice = las_units.override_choice(units)
    if not choice:
        raise QgsProcessingException(
            f"{name} has to be classified first, and a classifier can be told one unit for X, Y and "
            f"Z. {label} has {units.describe()}, which a classifier reads only from the file: write "
            "this CRS into the file (Processing > Point cloud data management > Assign projection), "
            "then run the tool again. Nothing was classified.")
    return choice


def refuse_without_nvidia(tool, model) -> None:
    """Refuse a tool whose model needs the library spconv on a computer that
    cannot have it, before the Setup is asked for or anything is downloaded:
    the Setup installs spconv only with an NVIDIA GPU, and the model needs it
    for a run on the processor as well."""
    from ..utils import venv_manager
    marker = venv_manager._read_install_marker() or {}
    if marker.get("cuda_mode") == "cuda" or venv_manager.detect_nvidia_gpu()[0]:
        return
    raise QgsProcessingException(
        f"The {tool} tool needs a computer with an NVIDIA GPU, and none was found on this one. "
        f"{model} needs a library (spconv) that the Setup of the plugin installs only with such a "
        "GPU, also for a run on the processor. Nothing was downloaded or run.")


def being_edited(path) -> bool:
    """Whether the GeoPackage ``path`` is being edited in QGIS or another
    program: SQLite then keeps the edits in a file <name>-wal next to it. A
    new file put in the place of the first would take in what that file
    holds, and the edits would be lost. Windows refuses to replace an open
    file; Linux and macOS do not."""
    return os.path.lexists(f"{path}-wal")


def point_cloud_crs(path, layer, declared, info, label="point cloud"):
    """The CRS the coordinates of ``path`` are in, and where it comes from.

    The CRS in the file header (``info`` from ``las_info``); ``layer``,
    when a caller has one, comes first. ``declared`` (the
    algorithm's CRS parameter) is only for a point cloud with no CRS at
    all: one that contradicts the file or the layer is refused, never
    silently preferred.
    """
    crs = QgsCoordinateReferenceSystem()
    origin = ""
    if layer is not None and layer.crs().isValid():
        crs, origin = layer.crs(), "layer"
    if not crs.isValid():
        crs = las_header_crs(info)
        origin = "file header"
    declared_valid = declared is not None and declared.isValid()
    if crs.isValid():
        if declared_valid and declared != crs:
            raise QgsProcessingException(
                f"The {label} is in {crs.authid() or crs.description()} (from its {origin}), "
                f"but the CRS parameter says {declared.authid() or declared.description()}. "
                "Leave the CRS parameter empty: it is only for a point cloud that has no "
                "CRS. If the file's CRS is wrong, write the right one into the file first "
                "(Processing > Point cloud data management > Assign projection).")
        return crs, origin
    if declared_valid:
        return declared, "CRS parameter"
    return QgsCoordinateReferenceSystem(), ""


def refuse_unwritable(folder) -> None:
    """Refuse a folder in which no file can be made. (On Windows,
    tempfile.mkdtemp tries such a folder two thousand million times.)"""
    probe = Path(folder) / f".alc_write_test_{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise QgsProcessingException(
            f"The output folder {folder} cannot be written ({exc}). Choose another output folder. Nothing was "
            "written.") from exc


def check_output_folder(path) -> None:
    """Before the work of a tool that writes the file ``path``: its folder, or
    the one it will be made in, takes a new file."""
    folder = Path(path).parent
    while not folder.is_dir() and folder != folder.parent:
        folder = folder.parent
    refuse_unwritable(folder)


def check_outputs(*paths) -> None:
    """Before the work of a tool that writes the files ``paths``: their folder
    takes a new file, and none of them is open in a program that keeps it
    from being replaced (Windows)."""
    from .forest_algorithm import replaceable
    check_output_folder(paths[0])
    held = [Path(path).name for path in paths if not replaceable(path)]
    if held:
        raise QgsProcessingException(
            f"{' and '.join(held)} cannot be replaced: open in QGIS or another program. Remove the "
            "layers from the project (or close the program), or choose another output file, then "
            "run the tool again. Nothing was run.")


def force_layer_name(details) -> None:
    """Keep the name given to a result layer even when the Processing option
    "Use filename as layer name" is on (four layers of one GeoPackage would
    otherwise all carry the name of the file)."""
    try:
        details.forceName = True
    except AttributeError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def place_in_group(details, group, order=None) -> None:
    """Load a result layer into the layer group ``group`` (made at the top of
    the layer list when the project has none of that name, and used again by
    the next run), at the place ``order`` in it: a higher order is higher in
    the group. QGIS 3.32 and later; older versions load at the top."""
    try:
        details.groupName = str(group)
        if order is not None:
            details.layerSortKey = int(order)
    except AttributeError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def open_sqlite(path):
    """A connection to the existing GeoPackage (or other SQLite file)
    ``path``, to read it; the caller closes it. It is opened by its plain
    path. An address (file:...?mode=ro) cannot name a file on a network drive
    of Windows: SQLite refuses the name of the server in it, and
    Path.resolve() turns the letter of such a drive into that name.
    FileNotFoundError when there is no file (SQLite would make an empty one)."""
    import sqlite3
    if not Path(path).is_file():
        raise FileNotFoundError(f"there is no file {path}")
    return sqlite3.connect(str(path))


def geopackage_layers(path) -> list:
    """The names of the layers of a GeoPackage (empty when it cannot be read),
    read from its table of contents without opening it as a layer."""
    import sqlite3
    try:
        connection = open_sqlite(path)
    except (OSError, sqlite3.Error):
        return []
    try:
        return [name for (name,) in connection.execute("SELECT table_name FROM gpkg_contents")]
    except sqlite3.Error:
        return []
    finally:
        connection.close()


def register_point_cloud_output(algorithm, output_path, output_name, context, feedback,
                                info=None, layer_name=None, class_mapping=None,
                                group=None, order=None):
    """Ask Processing to load ``output_path`` when the algorithm finishes.

    Runs in the Processing worker thread, so nothing is added to the
    project here. ``info`` (``las_info`` of a file with the same layout,
    the input of a tool that copies it) says whether QGIS may be unable
    to show the file itself: a LAS 1.4 file with extra fields. Only then
    is a display copy prepared, which needs laspy inside QGIS, that is the
    classifiers' environment; without it the file itself is loaded. The
    result is always the file returned by the algorithm. ``class_mapping``
    ({id: ClassInfo}): the layer is drawn by these classes of its
    classification field, in 2D and 3D.
    """
    from .classify_algorithm import _PointCloud3DPostProcessor

    project = context.project()
    if project is None:
        feedback.pushInfo("No project in this context: the result is not loaded as a layer.")
        return
    output_path = Path(output_path)
    view_path = output_path
    version = str((info or {}).get("version") or "")
    needs_view = bool((info or {}).get("extra_dimensions")) and version >= "1.4"
    if needs_view:
        prepared = False
        try:
            from ..utils.venv_manager import ensure_venv_packages_available, get_venv_status
            ready, _status = get_venv_status()
            if ready and ensure_venv_packages_available():
                from ..utils.pointcloud_view import prepare_qgis_view
                view_path = prepare_qgis_view(
                    output_path, cancel_callback=feedback.isCanceled,
                    info_callback=feedback.pushInfo, warning_callback=feedback.pushWarning,
                )
                prepared = True
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        if not prepared:
            feedback.pushInfo(
                "The file has extra fields (LAS 1.4). If QGIS does not display it, open it "
                "after the classifiers' Setup has run once: the plugin then prepares a copy "
                "QGIS can show. The file itself is complete either way.")
    if feedback.isCanceled():
        return
    details = QgsProcessingContext.LayerDetails(
        layer_name or output_path.stem, project, output_name, _POINT_CLOUD_HINT)
    # Processing keeps a weak reference to the post-processor: the
    # algorithm instance holds it until the layer is loaded.
    algorithm._post_processor = _PointCloud3DPostProcessor(
        class_mapping, classify_2d=bool(class_mapping), primary_output=output_path)
    kept = getattr(algorithm, "_post_processors", None)
    if isinstance(kept, list):
        # Several point clouds of one run: each post-processor is kept.
        kept.append(algorithm._post_processor)
    details.setPostProcessor(algorithm._post_processor)
    force_layer_name(details)
    if group:
        place_in_group(details, group, order)
    context.addLayerToLoadOnCompletion(str(view_path), details)


@contextmanager
def tool_output_lock(target, tool: str, what: str, feedback=None):
    """One run of a tool writes ``target`` (a path, or several parts that
    name a result together) at a time, across the QGIS windows of this
    computer: its files are written, replaced and, on a Cancel, cleaned up
    under names that a second run on the same result would share.

    A second run on the same result is refused before any work, with the
    way out. Where the plugin's folder cannot hold a lock, the run goes on
    without it (said in the log)."""
    from ..utils.venv_manager import CACHE_DIR
    from ..utils.window_lock import LockBusy, lock_name, window_lock

    parts = target if isinstance(target, (list, tuple)) else (target,)

    def no_lock(error):
        if feedback is not None:
            feedback.pushInfo(
                f"The plugin's folder cannot hold a lock between QGIS windows "
                f"({type(error).__name__}): do not start two {tool} runs on the same output "
                "at the same time.")

    try:
        with window_lock(Path(CACHE_DIR) / "output_locks", lock_name("output", *parts),
                         wait=False, on_unavailable=no_lock):
            yield
    except LockBusy:
        raise QgsProcessingException(
            f"Another {tool} run is writing {what}. Wait for it to finish, or choose "
            "another output. Nothing was run.") from None
