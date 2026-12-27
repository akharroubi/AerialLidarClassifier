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

Since 1.4: one run at a time writes into an output folder (a lock file, also
across QGIS processes); the status and the notes a reviewer wrote in the
worklist are kept by a run into the same folder, for one file and for a set
of tiles; the Shapefile copies of an earlier run are removed when a later
run of the same name does not write them.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import sys
import tempfile
import time
import uuid
from pathlib import Path

from qgis.core import (
    QgsFillSymbol,
    QgsMapLayer,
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
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsRuleBasedRenderer,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
)

from ..core import footprints_config as fp_config
from ..utils.compat import scoped_enum
from .tool_common import (
    POINT_CLOUD_FILTER, TOOLS_DIR, being_edited, classifier_units, force_layer_name, full_path,
    las_header_crs, las_info, open_sqlite, place_in_group, point_cloud_file, prepare_tools, primary_of_view,
    register_point_cloud_output,
)
from ..utils.pointcloud_view import is_view_file

_LOG = logging.getLogger(__name__)

try:
    from qgis.core import Qgis as _Qgis
    _FLAG_ADVANCED = _Qgis.ProcessingParameterFlag.Advanced
    _NUMBER_INTEGER = _Qgis.ProcessingNumberParameterType.Integer
    _FILE = _Qgis.ProcessingFileParameterBehavior.File
    _POINT_CLOUD = _Qgis.ProcessingSourceType.PointCloud
except AttributeError:
    _FLAG_ADVANCED = scoped_enum(QgsProcessingParameterDefinition, "Flag", "FlagAdvanced")
    _NUMBER_INTEGER = scoped_enum(QgsProcessingParameterNumber, "Type", "Integer")
    _FILE = scoped_enum(QgsProcessingParameterFile, "Behavior", "File")
    _POINT_CLOUD = QgsProcessing.TypePointCloud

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


def file_stem(path) -> str:
    """The name of a point cloud file without its extension (.copc.laz too)."""
    name = Path(path).name
    for ending in (".copc.laz", ".laz", ".las"):
        if name.lower().endswith(ending):
            return name[: -len(ending)]
    return name


def same_file_key(path) -> str:
    """One key per file on disk, whatever the spelling of its path."""
    return os.path.normcase(os.path.realpath(str(path)))


def tile_ids(paths) -> list:
    """A distinct name for every tile, from its file name: the names of the
    files of its run and the prefix of its object ids. Two files of the same
    name (in different folders) get _2, _3... in the order of their paths, so
    the names do not depend on the order the tiles were given in."""
    stems = [file_stem(p) for p in paths]
    ids = list(stems)
    taken = {stem.lower() for stem in stems}
    for stem in sorted(set(s.lower() for s in stems)):
        same = sorted((same_file_key(p), k) for k, p in enumerate(paths) if stems[k].lower() == stem)
        for number, (_key, k) in enumerate(same[1:], start=2):
            candidate = f"{stems[k]}_{number}"
            while candidate.lower() in taken:
                candidate += "_"
            taken.add(candidate.lower())
            ids[k] = candidate
    return ids


def tile_file(value, context) -> Path:
    """The LAS / LAZ file behind one entry of the tiles parameter: a layer, a
    layer id or a path. A layer is not loaded from a path (QGIS would index
    the file next to it); a display copy made by the plugin is replaced by
    the file it was made from."""
    layer = value if isinstance(value, QgsMapLayer) else None
    text = str(value or "").strip()
    if layer is None and text:
        project = context.project()
        layer = project.mapLayer(text) if project is not None else None
        if layer is None:
            layer = context.temporaryLayerStore().mapLayer(text)
    if layer is not None:
        text = layer.source()
    text = text.split("|")[0]
    if not text or not os.path.isfile(text):
        raise QgsProcessingException(
            f"The tile '{text or value}' is not a file on this computer. Give LAS / LAZ files; "
            "remote and EPT sources are not supported: export them to LAZ first.")
    path = Path(full_path(text))
    if is_view_file(path):
        try:
            path = primary_of_view(path)
        except FileNotFoundError as exc:
            raise QgsProcessingException(str(exc)) from exc
    if path.suffix.lower() not in (".las", ".laz"):
        raise QgsProcessingException(
            f"'{path.name}' is not a LAS / LAZ file. Export the point cloud to LAZ first.")
    return path


def _entries(value) -> list:
    """The entries of a multiple-layer value: a list, or one text with
    entries separated by ';' (as a model or a script may pass them)."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, QgsMapLayer):
        items = [value]
    else:
        text = str(value).strip()
        items = [text] if not text or os.path.isfile(text.split("|")[0]) else text.split(";")
    return [item for item in items if isinstance(item, QgsMapLayer) or str(item or "").strip()]


# ---------------------------------------------------------------------------
# Files of an earlier delivery that are in use, and work folders
# ---------------------------------------------------------------------------

_IN_USE_ADVICE = ("it is in use, most likely by its layers loaded in QGIS. Remove those layers "
                  "from the project (or choose another output folder) and run the tool again.")


# The options of the tools (tools/footprints, tools/footprint_tools) by the name of their
# setting in QGIS.
_SETTINGS = (("--crs-override", "'The CRS in the file is wrong: use the one above'"),
             ("--epsg", "'CRS (only if the file has none)'"))


def in_words_of_the_panel(text) -> str:
    """A message of the tools with the names their options have on the screen."""
    for option, setting in _SETTINGS:
        text = text.replace(option, setting)
    return text


def in_use_refusal(path) -> QgsProcessingException:
    """The refusal of a run whose earlier delivery is in use, found before anything is
    written."""
    return QgsProcessingException(
        f"{Path(path).name} in the output folder cannot be replaced: {_IN_USE_ADVICE} Nothing "
        "was written; the files of the earlier run are untouched.")


# A step of the tools that could not replace a file: Windows refuses with error 5 (access
# denied) or 32 (sharing violation) while another program, QGIS included, holds the file open.
_PERMISSION_ERROR = re.compile(
    r"PermissionError: \[WinError (?:5|32)\][^']*'([^']+)'(?: -> '([^']+)')?")


def file_in_use(lines) -> str:
    """The name of the file a step could not replace because it is in use (from the step's
    output), or ''."""
    for line in reversed(list(lines)):
        found = _PERMISSION_ERROR.search(line)
        if found:
            return Path((found.group(2) or found.group(1)).replace("\\\\", "\\")).name
    return ""


class FilesInUse(Exception):
    """A file or folder of an earlier delivery cannot be replaced: another program holds it."""

    def __init__(self, path):
        super().__init__(str(path))
        self.path = Path(path)


def delivery_targets(folder, name) -> list:
    """The files and folders a run named ``name`` writes into ``folder`` that QGIS can hold
    open as layers (GeoPackages, Shapefile folders, GeoParquet)."""
    folder = Path(folder)
    return [folder / entry for entry in (
        f"{name}.gpkg", f"{name}_delivery.gpkg", f"{name}_audited.gpkg",
        f"{name}_coverage_patches.gpkg", f"{name}_wall_shp", f"{name}_roof_shp",
        f"{name}.parquet")]


def _free_name(path, tag) -> Path:
    """A name next to ``path`` that does not exist yet."""
    path = Path(path)
    for number in range(1000):
        candidate = path.with_name(f"{path.name}.{tag}{number or ''}")
        if not os.path.lexists(candidate):
            return candidate
    raise QgsProcessingException(f"No free name next to {path} for a temporary rename.")


def check_replaceable(paths) -> None:
    """Raise FilesInUse for the first existing path that cannot be replaced. Each one is
    renamed to a free name and back: Windows refuses to rename a file (or a folder holding a
    file) that a program, QGIS included, has open. Nothing changes otherwise."""
    for path in paths:
        path = Path(path)
        if not os.path.lexists(path):
            continue
        if being_edited(path):
            raise FilesInUse(path)
        probe = _free_name(path, "in_use_check")
        try:
            os.replace(path, probe)
        except PermissionError as exc:
            raise FilesInUse(path) from exc
        except OSError as exc:
            raise QgsProcessingException(
                f"{path.name} in the output folder cannot be replaced ({exc}). Nothing was "
                "written.") from exc
        try:
            os.replace(probe, path)
        except OSError as exc:
            raise QgsProcessingException(
                f"{path.name} could not be given back its name after a check ({exc}); it is "
                f"now {probe.name}. Rename it back to {path.name}.") from exc


def remove_folders(folders, wait=20.0) -> list:
    """Remove ``folders`` and return those still present. A process that was just ended
    (Cancel) can hold its files for a moment after it is reported stopped, and a folder holding
    them cannot be removed meanwhile: the removal is tried again, every 0.2 s, for at most
    ``wait`` seconds."""
    left = [Path(folder) for folder in folders]
    deadline = time.monotonic() + wait
    while True:
        for folder in left:
            shutil.rmtree(folder, ignore_errors=True)
        left = [folder for folder in left if os.path.lexists(folder)]
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.2)


# ---------------------------------------------------------------------------
# One run at a time into an output folder, also across processes
# ---------------------------------------------------------------------------

LOCK_NAME = ".footprints_run.lock"
_UNREADABLE_LOCK_AGE = 30.0     # s: a lock file that stays unreadable this long was left by a crash


def process_state(pid) -> tuple:
    """(running, started) of the process ``pid`` on this computer. ``running``: True, False, or
    None when it cannot be known. ``started``: when the process started, as the system reports
    it (a number only compared with the same number read earlier; None when unknown). A process
    id is given again to a new process after a while: the start time tells the two apart."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None, None
    if pid <= 0:
        return False, None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.GetProcessTimes.argtypes = (
            [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4)
        kernel.GetProcessTimes.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION: to ask whether it has ended, and when
        # it started
        handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)
        if not handle:
            # 5: access denied, a process of another account; any other error: no such process
            return (True, None) if ctypes.get_last_error() == 5 else (False, None)
        try:
            running = kernel.WaitForSingleObject(handle, 0) == 0x102      # WAIT_TIMEOUT: not ended
            times = [wintypes.FILETIME() for _ in range(4)]
            started = None
            if kernel.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
                started = ((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime) / 1e7
            return running, started
        finally:
            kernel.CloseHandle(handle)
    stat = Path(f"/proc/{pid}/stat")
    if Path("/proc/self/stat").is_file():                     # Linux
        try:
            # the fields after the name of the program (which may hold spaces and brackets)
            fields = stat.read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
            return True, float(fields[19])                # start time, in clock ticks since boot
        except FileNotFoundError:
            return False, None
        except (OSError, IndexError, ValueError):
            return None, None
    try:
        os.kill(pid, 0)                                   # signal 0: only asks whether it exists
    except ProcessLookupError:
        return False, None
    except PermissionError:
        return True, None
    except OSError:
        return None, None
    return True, None


class OutputBusy(Exception):
    """Another run holds the output folder. ``record``: what its lock file says ({} when it
    cannot be read); ``verified``: False when the run could not be checked to be alive (another
    computer, or a system that does not tell when a process started)."""

    def __init__(self, path, record, verified=True):
        super().__init__(str(path))
        self.path, self.record, self.verified = Path(path), dict(record or {}), verified


class OutputLock:
    """The lock of one output folder: the file ``LOCK_NAME`` in it, created by the run that
    holds the folder and removed when that run ends. It names its owner (computer, process id,
    when that process started, a token of the run), so that a lock left by a run that was
    killed is recognised (its process is gone, or the process id now belongs to a process
    started at another time) and replaced. A lock that cannot be checked (another computer on a
    shared folder) is taken to be held."""

    def __init__(self, folder):
        self.path = Path(folder) / LOCK_NAME
        self.token = uuid.uuid4().hex
        self.held = False
        self.replaced_stale = False

    def _record(self) -> dict:
        _running, started = process_state(os.getpid())
        return dict(tool="Building footprints", pid=os.getpid(), process_started=started,
                    host=socket.gethostname(), token=self.token,
                    since=time.strftime("%Y-%m-%d %H:%M:%S"))

    def _read(self, path=None, wait=2.0):
        """The record of a lock file; None when it is gone; {} when it cannot be read (another
        run may be writing it this instant: read again for a moment)."""
        path = Path(path or self.path)
        deadline = time.monotonic() + wait
        while True:
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(record, dict) and record.get("token"):
                    return record
            except FileNotFoundError:
                return None
            except (OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                return {}
            time.sleep(0.1)

    def _stale(self, record) -> tuple:
        """(stale, verified) for the record of an existing lock."""
        if not record:
            try:
                age = time.time() - self.path.stat().st_mtime
            except OSError:
                return False, False
            return age > _UNREADABLE_LOCK_AGE, False
        if record.get("host") != socket.gethostname():
            return False, False
        running, started = process_state(record.get("pid"))
        if running is False:
            return True, True
        recorded = record.get("process_started")
        if running and started is not None and recorded is not None:
            return abs(float(started) - float(recorded)) > 1.0, True
        return False, False

    def _remove_stale(self, record) -> None:
        """Take a stale lock file away. It is renamed first and read again: when another run
        replaced it in the meantime, that run's lock is put back and OutputBusy is raised."""
        aside = self.path.with_name(f"{LOCK_NAME}.{self.token}.stale")
        try:
            os.replace(self.path, aside)
        except FileNotFoundError:
            return
        moved = self._read(aside, wait=0.0) or {}
        if moved.get("token") == (record or {}).get("token"):
            aside.unlink(missing_ok=True)
            return
        try:
            os.link(aside, self.path)          # fails when a lock exists again: never overwrites
        except OSError:
            if not os.path.lexists(self.path):
                os.replace(aside, self.path)
        aside.unlink(missing_ok=True)
        raise OutputBusy(self.path, moved, verified=False)

    def acquire(self) -> "OutputLock":
        for _attempt in range(4):
            try:
                handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                record = self._read()
                if record is None:
                    continue                    # removed meanwhile: try again
                stale, verified = self._stale(record)
                if not stale:
                    raise OutputBusy(self.path, record, verified) from None
                self._remove_stale(record)
                self.replaced_stale = True
                continue
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(self._record(), stream)
            self.held = True
            return self
        raise OutputBusy(self.path, self._read() or {}, verified=False)

    def mine(self) -> bool:
        """True while the lock file is this run's."""
        return self.held and (self._read(wait=0.5) or {}).get("token") == self.token

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        if (self._read(wait=0.5) or {}).get("token") == self.token:
            try:
                self.path.unlink()
            except OSError:
                _LOG.debug("The lock file %s could not be removed", self.path, exc_info=True)


def busy_refusal(busy) -> QgsProcessingException:
    """The refusal of a run into an output folder another run is writing into."""
    record = busy.record
    who = ""
    if record.get("pid"):
        here = record.get("host") == socket.gethostname()
        where = "this computer" if here else f"the computer {record.get('host') or 'unknown'}"
        who = (f" (started {record.get('since') or 'at an unknown time'}, process "
               f"{record['pid']} on {where})")
    text = ("Another run of Building footprints is writing into this output folder"
            f"{who}. Wait for it to finish, or choose another output folder. Nothing was written.")
    if not busy.verified:
        text += (f" If you are sure that no run is under way, delete the file {LOCK_NAME} in the "
                 "output folder and run the tool again.")
    return QgsProcessingException(text)


# ---------------------------------------------------------------------------
# What an earlier run of the same name wrote and a new run does not write again
# ---------------------------------------------------------------------------

def file_sha256(path, chunk=1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded_outputs(folder, name) -> dict:
    """{relative path: SHA-256} of the files of the delivery ``name`` in ``folder`` that carry
    its name, as its verification record lists them: what that run generated. {} when there is
    no record. A file shared by every delivery of the folder (the field dictionary of the
    Shapefiles) is not one of them."""
    try:
        record = json.loads(
            (Path(folder) / f"{name}_verification.json").read_text(encoding="utf-8"))
        files = record.get("files") or {}
        return {str(relative): str(entry["sha256"]) for relative, entry in files.items()
                if str(relative).split("/")[0].startswith((f"{name}_", f"{name}."))
                and not {"", ".", ".."} & set(re.split(r"[/\\]", str(relative)))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def record_delivery(final, record_path) -> None:
    """Write the SHA-256 of the delivered GeoPackage into the record of its run: the next run
    into the folder sees by it whether somebody changed the file."""
    record_path = Path(record_path)
    part = record_path.with_name(f".{record_path.name}.part")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["delivered"] = {"file": Path(final).name, "sha256": file_sha256(final)}
        part.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        os.replace(part, record_path)
    except (OSError, ValueError, TypeError):
        _LOG.warning("The state of %s was not recorded", final, exc_info=True)
        part.unlink(missing_ok=True)


def keep_changed_delivery(folder, name):
    """A copy of the delivery ``name`` in ``folder`` when it is not (or cannot be told to be) as
    its run wrote it, before a new run replaces it. Status and notes of the worklist are carried
    over; outlines corrected by hand and layers that were added are not. Returns the path of
    the copy, None when none is needed."""
    folder = Path(folder)
    delivery = folder / f"{name}_delivery.gpkg"
    if not delivery.is_file():
        return None
    try:
        record = json.loads((folder / f"{name}_run.json").read_text(encoding="utf-8"))
        known = record["delivered"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        known = None
    now = file_sha256(delivery)
    if now == known:
        return None
    changed = time.strftime("%Y%m%d_%H%M%S", time.localtime(delivery.stat().st_mtime))
    copy, number = folder / f"{name}_delivery_{changed}.gpkg", 2
    while copy.exists() and file_sha256(copy) != now:
        copy = folder / f"{name}_delivery_{changed}_{number}.gpkg"
        number += 1
    if not copy.exists():
        shutil.copy2(delivery, copy)
    return copy


def _inside(path, folder) -> bool:
    """Whether a file lies in a folder, links followed: the record of a folder
    that somebody else made may name any file."""
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except (OSError, ValueError):
        return False


def outputs_to_retire(folder, earlier, current) -> tuple:
    """(to remove, changed): the files an earlier run generated (``earlier``, from
    recorded_outputs) that the new run did not write again (``current``). A file still as the
    earlier run wrote it is to remove; one that was changed since (edited by somebody) is kept
    and named. Files the earlier run did not write are not looked at."""
    remove, changed = [], []
    for relative in sorted(set(earlier) - set(current)):
        path = Path(folder) / relative
        if not path.is_file() or not _inside(path, folder):
            continue
        try:
            same = file_sha256(path) == earlier[relative]
        except OSError:
            same = False
        (remove if same else changed).append(path)
    return remove, changed


def remove_empty_folders(folders) -> None:
    for folder in sorted({Path(f) for f in folders}, key=lambda f: -len(f.parts)):
        try:
            folder.rmdir()                      # only when nothing is left in it
        except OSError:
            pass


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


_COUNT_REVIEW = 'SELECT count(*) FROM "wall_footprint" WHERE "review" = 1'
_COUNT_FLAG = ("SELECT count(*) FROM \"wall_footprint\" "
               "WHERE instr(';' || coalesce(\"qa_flags\", '') || ';', ?) > 0")


def count_rows(geopackage, query, parameters=()):
    """The result of one of the fixed counting queries above on a delivered GeoPackage: 0 when
    it has no layer of buildings, None when the file cannot be read (the caller says so). Read
    with sqlite3, not through a QGIS layer: reading the features of a layer leaves the file open
    for a minute afterwards (OGR keeps the connection in a pool), and a run into the same folder
    meanwhile would find the delivery in use."""
    import sqlite3
    from contextlib import closing
    try:
        with closing(open_sqlite(geopackage)) as database:
            if not database.execute("SELECT count(*) FROM sqlite_master WHERE name = "
                                    "'wall_footprint'").fetchone()[0]:
                return 0
            return int(database.execute(query, tuple(parameters)).fetchone()[0])
    except (sqlite3.Error, OSError, ValueError, TypeError):
        _LOG.warning("The buildings of %s could not be counted", geopackage, exc_info=True)
        return None


def _layer_names(geopackage) -> list:
    probe = QgsVectorLayer(str(geopackage), "probe", "ogr")
    if not probe.isValid():
        return []
    return [entry.split("!!::!!")[1] for entry in probe.dataProvider().subLayers()]


class BuildingFootprintsAlgorithm(QgsProcessingAlgorithm):
    INPUT = "INPUT"
    TILES = "TILES"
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
    LOAD_WALL = "LOAD_WALL"
    LOAD_ROOF = "LOAD_ROOF"
    LOAD_REVIEW = "LOAD_REVIEW"
    LOAD_CLASSIFIED = "LOAD_CLASSIFIED"
    WALL = "WALL"
    ROOF = "ROOF"
    GEOPACKAGE = "GEOPACKAGE"
    BUILDINGS = "BUILDINGS"
    TO_REVIEW = "TO_REVIEW"

    def __init__(self):
        super().__init__()
        self._post_processors = []      # Processing keeps weak references only
        self._last_lines = []
        self._lock = None               # the lock of the output folder, while a run holds it
        self._classified = []           # the point clouds the run classified first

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
        return ("Vectorises buildings from an airborne point cloud, one file or several tiles: "
                "wall footprint, roof outline and an ordered review worklist.")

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
            "<p><b>Files and layers.</b> The delivery is <code>&lt;name&gt;_delivery.gpkg</code> "
            "in the output folder. <i>Also write ... as Shapefiles</i> adds a Shapefile copy "
            "of wall_footprint and roof_outline, for programs that do not read GeoPackage. "
            "The <i>Load</i> ticks choose which layers are added to the project, in one group "
            "named after the file; they do not change the results. The review layers are the "
            "review worklist and the building points without a building. When the tool "
            "classified the file first, the classified point cloud is in the folder "
            "<code>classified</code> and can be loaded too; QGIS then writes an index file "
            "for its display next to it.</p>"
            "<p><b>Reading the result.</b> Objects with <code>review = 1</code> are drawn "
            "in orange; <code>review_why</code> and <code>review_hint</code> say why and "
            "what to check. The other objects have <b>no automatic flag; they are not "
            "verified</b>.</p>"
            "<p><b>Coordinate reference system.</b> It is read from the file, which must "
            "be in a projected CRS in metres or in feet. Fill <i>CRS</i> only for a file "
            "that has none; a CRS that contradicts the file or its coordinates is "
            "refused.</p>"
            "<p><b>Files in feet.</b> The extraction measures in metres. Coordinates in "
            "US survey feet or international feet (X and Y, Z, or both) are converted "
            "when the file is read, and the log says what was found. The layers written "
            "are in the CRS of the file, in its own unit. The attributes are in metres "
            "whatever the unit of the file: areas in square metres, lengths and heights "
            "in metres, Z elevations in metres above the vertical datum of the file. A "
            "file whose CRS says nothing about Z has Z in the unit of X and Y. A unit "
            "that is declared but cannot be determined is refused. Heights on a downward "
            "vertical axis are read correctly: when the vertical CRS of the file measures "
            "depth (its axis points down, as EPSG:5715 does), Z is read as a depth and turned "
            "into heights, and every height and Z elevation of the result points up. Tiles "
            "with upward and downward axes on the same vertical datum can be used together.</p>"
            "<p><b>Several tiles.</b> Add the other tiles of the survey to <i>More tiles of "
            "the same survey</i> (loaded layers or files): the result is one delivery for "
            "all of them. A building on a tile border, or in the overlap of two tiles, is "
            "completed with the points of the neighbouring tiles and exported once (one that "
            "cannot be completed is flagged SEAM_INCOMPLETE and listed in the worklist). Where "
            "two tiles overlap, each takes the part up to the middle of the overlap. The "
            "tiles must be in one CRS and lie side by side in rows and columns, with or "
            "without overlap. Their heights may be in different units (metres in one tile, "
            "feet in another, on the same vertical datum): each tile is read with its own "
            "unit. Tiles without a vertical CRS, next to tiles that have one, are read in "
            "the unit of their X and Y and taken to be on the same vertical datum, with a "
            "warning naming them. Tiles on different vertical datums are refused, with the "
            "tiles named, since heights are not brought from one datum to another; when the "
            "vertical CRS written in a file is wrong, give the CRS and tick <i>The CRS in "
            "the file is wrong</i>. "
            "Tiles that overlap must end at the same line along the edges "
            "that cross their overlap: two tiles of a row that overlap start and end at the "
            "same south and north lines. A set where the outer edge of the survey steps in or "
            "out at an overlap is refused, with the two tiles and the edge named; tiles cut "
            "edge to edge, without overlap, may have any outer edge. The same file given twice "
            "is used once; a copy of a tile, or a tile lying mostly inside another, is "
            "refused. A building cut by the end of the data, on the outer edge of the set, is "
            "flagged TILE_EDGE. Tiles that leave a place without points between them are "
            "extracted, with a warning naming them: a building there is cut on both sides "
            "and flagged TILE_EDGE. Each tile is classified or not as the <i>Classification</i> "
            "parameter says. The records of each tile's run are kept in the folder "
            "&lt;name&gt;_tiles.</p>"
            "<p><b>Running again into the same folder.</b> Remove the layers of the earlier "
            "result of the same name from the project first: on Windows, files that QGIS holds "
            "open cannot be replaced, and the run is then refused before it starts. With "
            "several tiles, the new result replaces the earlier one only when the whole run "
            "has succeeded. The <code>status</code> and the <code>note</code> written in "
            "<b>review_queue</b> are kept for the tasks that still exist; the tasks that no "
            "longer exist go to <b>review_queue_closed</b> with their notes. Shapefile "
            "copies written by an earlier run are removed when the new run does not write "
            "them. One run at a time writes into an output folder: a second run into the "
            "same folder is refused while the first one is under way.</p>"
            "<p><b>Incomplete files.</b> A LAS / LAZ file that holds fewer points than its "
            "header declares (a copy or a download that was cut) is refused, with the two "
            "numbers.</p>"
            "<p><b>One tile of a larger survey.</b> Without the other tiles, give the tile "
            "with about 30 m of neighbouring points and set <i>Core extent</i> to the tile "
            "without that margin, so buildings on a tile edge are exported once.</p>"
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
        # Optional since tiles can be given in TILES alone; checkParameterValues
        # asks for at least one point cloud.
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT, "Point cloud (LAS / LAZ, airborne)", behavior=_FILE,
            fileFilter=POINT_CLOUD_FILTER, optional=True))
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.TILES, "More tiles of the same survey (one result for all)",
            layerType=_POINT_CLOUD, optional=True))
        self.addParameter(QgsProcessingParameterEnum(
            self.CLASSIFICATION, "Classification of the point cloud",
            options=["Automatic (classify first if it has no classes)",
                     "Use the classes of the file",
                     "Classify first (Airborne classifier)"],
            defaultValue=CLASSIFICATION_AUTO))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT, "Output folder"))
        # Name, type and default as in 1.4.2; only its place moved (it was
        # an advanced parameter).
        self.addParameter(QgsProcessingParameterBoolean(
            self.SHAPEFILES,
            "Also write the wall footprints and roof outlines as Shapefiles (.shp)",
            defaultValue=False))
        self.addParameter(QgsProcessingParameterBoolean(
            self.AUDIT, "Audit: find building points left without output",
            defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean(
            self.LOAD_AS_LAYER, "Load the result in QGIS when finished", defaultValue=True))
        # Added in 1.5.0. Their defaults load what 1.4.2 loaded; they choose
        # layers only and change no result (QGIS writes an index file next to
        # a point cloud it loads, which is why LOAD_CLASSIFIED is off).
        for name, text, default in (
                (self.LOAD_WALL, "Load: wall footprints (the main result)", True),
                (self.LOAD_ROOF, "Load: roof outlines", True),
                (self.LOAD_REVIEW,
                 "Load: review layers (review worklist, building points without a building)",
                 True),
                (self.LOAD_CLASSIFIED,
                 "Load: the classified point cloud, when the tool classified the file first",
                 False)):
            self.addParameter(QgsProcessingParameterBoolean(name, text, defaultValue=default))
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
    def _run(self, cmd, feedback, cwd=None, allowed=(0,), what="The extraction"):
        """Run one step in the tools environment; its output goes to the
        log. Returns the exit code when it is in ``allowed``; raises
        otherwise with the last lines of the output (the step's own
        message). It works in ``cwd``, a folder made for this run, or in an
        empty one: Python programs look for modules in their working folder,
        so it must never be a folder of the user."""
        if cwd is None:
            with tempfile.TemporaryDirectory(prefix="alc_footprints_") as empty:
                return self._run(cmd, feedback, empty, allowed, what)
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
            code = run_tool(cmd, on_line, feedback.isCanceled, env=env, cwd=str(cwd),
                            warn=feedback.pushWarning)
        except ToolCancelled:
            raise QgsProcessingException(
                f"Cancelled: {what[:1].lower()}{what[1:]} was stopped, with its worker "
                "processes.") from None
        except FileNotFoundError as exc:
            raise QgsProcessingException(
                f"The tools environment could not be started ({exc}).") from exc
        if code not in allowed:
            in_use = file_in_use(lines)
            if in_use:
                raise QgsProcessingException(
                    f"{what} could not replace {in_use}: {_IN_USE_ADVICE} Nothing was loaded.")
            tail = in_words_of_the_panel("\n".join(line for line in lines[-25:] if line.strip()))
            if code == 2:
                raise QgsProcessingException(
                    f"{what} refused the input; nothing was written.\n{tail}")
            raise QgsProcessingException(f"{what} failed (exit code {code}).\n{tail}")
        return code

    @staticmethod
    def classified_path(source_path, output_folder, suffix="_classified") -> Path:
        """Where the Airborne classifier writes ``source_path`` classified with ``suffix``
        (as workers/classifier_task._resolve_output_path: the file name without its extension,
        .copc.laz too, then the suffix; LAS stays LAS, anything else becomes LAZ)."""
        source_path = Path(source_path)
        extension = ".las" if source_path.suffix.lower() == ".las" else ".laz"
        return Path(output_folder) / "classified" / f"{file_stem(source_path)}{suffix}{extension}"

    def _classify_first(self, source_path, output_folder, context, feedback,
                        suffix="_classified", units=0):
        """Classify ``source_path`` with the Airborne classifier; returns the
        classified file (in <output>/classified, named with ``suffix``).
        ``units``: the classifier's choice of input units (classifier_units)."""
        import processing

        target = output_folder / "classified"
        feedback.pushInfo(
            f"Classifying {source_path.name} with the Airborne classifier first "
            f"(result in {target})...")
        try:
            result = processing.run(
                "aeriallidar:classify_point_cloud",
                {"INPUT": str(source_path), "CLASSIFIER": 0, "OUTPUT_FOLDER": str(target),
                 "SUFFIX": suffix, "UNITS": units, "LOAD_AS_LAYER": False},
                context=context, feedback=feedback, is_child_algorithm=True)
        except QgsProcessingException as exc:
            if feedback.isCanceled():
                raise QgsProcessingException(
                    f"Cancelled: the classification of {source_path.name} was stopped.") from None
            raise QgsProcessingException(
                f"The point cloud could not be classified first: {exc}\nClassify "
                f"{source_path.name} in the panel of the Airborne classifier, which has every "
                "option of the classification, or with another tool. Then give the classified "
                "file to this tool.") from exc
        if feedback.isCanceled():
            raise QgsProcessingException(
                f"Cancelled: the classification of {source_path.name} was stopped.")
        classified = Path(str(result.get("OUTPUT_FILE") or ""))
        if not classified.is_file():
            raise QgsProcessingException(
                "The Airborne classifier returned no file; the footprints were not extracted.")
        self._classified.append(classified)
        return classified

    # ------------------------------------------------------------------
    # Which point clouds
    # ------------------------------------------------------------------
    _NO_INPUT = ("Choose a point cloud: fill 'Point cloud', or add the tiles to 'More tiles "
                 "of the same survey'.")

    @staticmethod
    def _value(value, context):
        try:
            from qgis.core import QgsProperty
            if isinstance(value, QgsProperty):
                result = value.valueAsString(context.expressionContext())
                return result[0] if isinstance(result, tuple) else result
        except ImportError:
            pass
        return value

    def _tile_entries(self, parameters, context) -> list:
        return _entries(self._value(parameters.get(self.TILES), context))

    def _input_text(self, parameters, context) -> str:
        if parameters.get(self.INPUT) is None:
            return ""
        text = self.parameterAsFile(parameters, self.INPUT, context)
        if not text:
            text = self.parameterAsString(parameters, self.INPUT, context)
        return (text or "").strip()

    def checkParameterValues(self, parameters, context):  # noqa: N802
        # The point clouds first: without one, nothing else matters.
        entries = self._tile_entries(parameters, context)
        if not self._input_text(parameters, context) and not entries:
            return False, self._NO_INPUT
        # The tiles are checked as files here: QGIS's own check would open every file given
        # by its path as a layer, trying each data provider in turn.
        others = {key: value for key, value in parameters.items() if key != self.TILES}
        ok, message = super().checkParameterValues(others, context)
        if not ok:
            return ok, message
        try:
            for entry in entries:
                tile_file(entry, context)
        except QgsProcessingException as exc:
            return False, str(exc)
        return True, ""

    def point_clouds(self, parameters, context, feedback=None) -> list:
        """The files to extract: 'Point cloud' first, then the tiles, each
        file once (two spellings of one path are one file)."""
        files = []
        if self._input_text(parameters, context):
            files.append(point_cloud_file(self, parameters, self.INPUT, context)[0])
        files += [tile_file(entry, context) for entry in self._tile_entries(parameters, context)]
        if not files:
            raise QgsProcessingException(self._NO_INPUT)
        unique, seen = [], {}
        for path in files:
            key = same_file_key(path)
            if key in seen:
                if feedback is not None:
                    feedback.pushInfo(f"{path.name} is given twice: it is used once.")
                continue
            seen[key] = path
            unique.append(path)
        return unique

    _CORE_WITH_TILES = (
        "'Core extent' is for one tile of a larger survey given alone. With several "
        "tiles, the part each tile owns is computed from the tiles: leave 'Core "
        "extent' empty.")

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        self._classified = []
        sources = self.point_clouds(parameters, context, feedback)
        if len(sources) > 1 and parameters.get(self.CORE):
            raise QgsProcessingException(self._CORE_WITH_TILES)
        # One run at a time writes into an output folder, also from another QGIS: a second run
        # is refused here, before it renames, removes or writes anything.
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
        try:
            output_folder.mkdir(parents=True, exist_ok=True)
            lock = OutputLock(output_folder).acquire()
        except OutputBusy as busy:
            raise busy_refusal(busy) from None
        except OSError as exc:
            raise QgsProcessingException(
                f"The output folder {output_folder} cannot be written ({exc}). Choose another "
                "output folder. Nothing was written.") from exc
        if lock.replaced_stale:
            feedback.pushInfo("A lock file left in the output folder by a run that ended without "
                              "finishing was removed.")
        self._lock = lock
        try:
            if len(sources) > 1:
                return self._process_set(sources, parameters, context, feedback)
            return self._process_one(sources[0], parameters, context, feedback)
        except QgsProcessingException as exc:
            if not self._classified:
                raise
            raise QgsProcessingException(f"{exc}\n{self._classified_are_kept()}") from exc
        finally:
            self._lock = None
            lock.release()

    def _classified_are_kept(self) -> str:
        """Where the point clouds are that a run classified before it stopped, and how to go
        on without classifying them again (which can take hours)."""
        names = [path.name for path in self._classified]
        folder = self._classified[0].parent
        if len(names) == 1:
            return (f"The point cloud was classified before that, and the result is kept: "
                    f"{self._classified[0]}. Give that file to the tool instead of the original "
                    "to go on without classifying again.")
        listed = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
        return (f"{len(names)} tiles were classified before that, and are kept in {folder}: "
                f"{listed}. Give these files to the tool instead of the originals to go on "
                "without classifying them again.")

    def _process_one(self, source_path, parameters, context, feedback):
        """One point cloud: the run as it has always been."""
        from ..core.memory import available_memory_bytes
        from ..utils import tools_env

        mode = self.parameterAsEnum(parameters, self.CLASSIFICATION, context)
        scheme = fp_config.SCHEME
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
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
        # An earlier delivery of this name loaded in QGIS cannot be replaced on Windows: say so
        # now, not after the extraction.
        try:
            check_replaceable(delivery_targets(output_folder, name))
        except FilesInUse as exc:
            raise in_use_refusal(exc.path) from None
        # What the earlier run of this name wrote (its verification record), read before the
        # extraction replaces that record.
        earlier = recorded_outputs(output_folder, name)
        self._keep_changed(output_folder, name, feedback)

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

        # ---- The CRS: known from the header, so checked before a classification
        crs = self.parameterAsCrs(parameters, self.CRS, context)
        crs_arguments = self._crs_arguments(parameters, context, feedback, files="file")
        header = las_info(source_path, feedback)
        if not header["crs_record"] and not crs.isValid():
            raise QgsProcessingException(
                f"{source_path.name} does not say which CRS its coordinates are in. Choose it in "
                "'CRS (only if the file has none)' (advanced parameters) and run the tool again. "
                "Nothing was written.")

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
                    "again with 'Classify first (Airborne classifier)'.")
        cloud_file = source_path
        if classify:
            units = classifier_units(
                source_path.name, header, crs,
                wrong=self.parameterAsBoolean(parameters, self.CRS_OVERRIDE, context))
            with tempfile.TemporaryDirectory(prefix="alc_footprints_") as scratch:
                # What the extraction would refuse in the header, before hours of classification.
                self._plan(python, [{"id": name, "path": str(source_path)}],
                           Path(scratch) / "index.json", crs_arguments, feedback)
            cloud_file = self._classify_first(source_path, output_folder, context, feedback,
                                              units=units)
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
        cmd = [python, str(TOOLS_DIR / "run_footprints.py"), "extract", str(cloud_file), "-o",
               str(output_folder), "--scheme", scheme, "--name", name, "--formats", formats,
               "--workers", str(workers)] + crs_arguments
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
        overrides = full_path(self.parameterAsFile(parameters, self.PARAMS, context))
        if overrides:
            cmd += ["--params", overrides]
        feedback.pushInfo(f"Extracting buildings from {cloud_file.name} "
                          f"; this can take a long time on a dense tile...")
        self._run(cmd, feedback)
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
        self._run(cmd, feedback, what="The audit and worklist step")
        self._check_finish(final, feedback)
        # The run has succeeded: what the earlier run of this name wrote and this one did not
        # (its Shapefile copies) no longer describes the result.
        self._retire_now(output_folder, earlier, recorded_outputs(output_folder, name), feedback)
        feedback.setProgress(96)
        return self._report(final, name, run_record, output_folder, parameters, context, feedback)

    @staticmethod
    def _say_retired(feedback, folder, removed, changed, failed=()):
        """What became of the files of an earlier run that the new run did not write again."""
        folder = Path(folder)

        def names(paths):
            return ", ".join(str(Path(path).relative_to(folder)) for path in paths)

        if removed:
            feedback.pushInfo(
                "Removed, written by the earlier run of this name and not by this one: "
                f"{names(removed)}.")
        if changed:
            feedback.pushWarning(
                f"Kept, although this run did not write them: {names(changed)}. The earlier run "
                "of this name wrote them and they were changed since. They do not describe the "
                "new result: remove them or keep them under another name.")
        if failed:
            feedback.pushWarning(
                f"Could not be removed (in use?): {names(failed)}. The earlier run of this name "
                "wrote them and this run did not: they do not describe the new result. Remove "
                "them.")

    def _retire_now(self, output_folder, earlier, current, feedback):
        """Remove the files of the earlier run that this run did not write again (one file:
        the delivery is already in place)."""
        remove, changed = outputs_to_retire(output_folder, earlier, current)
        removed, failed = [], []
        for path in remove:
            try:
                path.unlink()
                removed.append(path)
            except OSError:
                failed.append(path)
        remove_empty_folders(path.parent for path in removed if path.parent != Path(output_folder))
        self._say_retired(feedback, output_folder, removed, changed, failed)

    def _check_finish(self, final, feedback):
        """The outcome of finish.py, from its last line; the final delivery must exist."""
        outcome = {}
        for line in reversed(self._last_lines):
            if line.startswith("FINISH "):
                try:
                    outcome = json.loads(line[len("FINISH "):])
                except ValueError:
                    outcome = {}
                break
        if not Path(final).is_file():
            raise QgsProcessingException(
                f"The worklist step finished but {Path(final).name} is missing. Nothing is loaded; "
                "run the tool again.")
        if outcome.get("audit_patches"):
            feedback.pushWarning(
                "The audit found building points without any output. They are in the layer "
                "'no building here (check)' (reason audit_unexplained) and at the top of the "
                "worklist as possible misses.")
        return outcome

    @staticmethod
    def _keep_changed(output_folder, name, feedback) -> None:
        """Keep a copy of the earlier delivery when it was changed by hand, and say so."""
        try:
            copy = keep_changed_delivery(output_folder, name)
        except OSError as exc:
            raise QgsProcessingException(
                f"{name}_delivery.gpkg was changed since it was written, and could not be copied "
                f"before the new delivery replaces it ({exc}). Copy it yourself or choose another "
                "output folder. Nothing was written.") from exc
        if copy is not None:
            feedback.pushWarning(
                f"{name}_delivery.gpkg of the earlier run was changed since (or comes from a "
                f"version before 1.8.1, which does not tell). It is kept as {copy.name}: the new "
                "delivery takes over the status and the notes of the worklist, not outlines "
                "corrected by hand or layers that were added.")

    def _report(self, final, name, run_record, output_folder, parameters, context, feedback):
        """The numbers of the delivery in the log, the layers to load, the outputs."""
        record_delivery(final, output_folder / f"{name}_run.json")
        buildings = int(run_record.get("n_buildings") or 0)
        # The layer is written only when there is something in it. It is opened by name
        # only when the delivery has it: asking OGR for a layer that is not there writes
        # "Cannot find layer rejected_groups" in the log of QGIS at every run.
        rejected = 0
        if "rejected_groups" in _layer_names(final):
            located = QgsVectorLayer(f"{final}|layername=rejected_groups", "rejected", "ogr")
            rejected = int(located.featureCount()) if located.isValid() else 0
        feedback.pushInfo(
            f"Buildings: {buildings:,}; ground available: {run_record.get('ground_supported')}; "
            f"groups of building points without a building: {rejected:,} (layer "
            "'no building here', with the reason of each).")
        if run_record.get("errors"):
            feedback.pushWarning(
                f"{run_record['errors']} building group(s) failed during the extraction; they are "
                f"in the layer 'no building here (check)' (reason error) and in {name}_run.json.")
        if run_record.get("ground_supported") is False:
            feedback.pushWarning(
                "No ground class was available: heights above ground could not be "
                "computed (flag GROUND_UNSUPPORTED). Check that ground points are in class 2.")
        crs_record = run_record.get("crs") or {}
        z_unit = crs_record.get("z_unit") or {}
        where = "tiles" if run_record.get("tile_set") else "file"
        xy_factor = float(crs_record.get("xy_to_metre") or 1.0)
        if xy_factor != 1.0:
            feedback.pushWarning(
                f"X and Y of the {where} are in {crs_record.get('xy_unit')} "
                f"(1 {crs_record.get('xy_unit')} = {xy_factor!r} m). They were converted to "
                "metres for the extraction. The layers of the result are in the CRS of the "
                f"{where}, in {crs_record.get('xy_unit')}; their attributes are in metres: areas "
                "in square metres, lengths and heights in metres, Z elevations in metres.")
        # a set of tiles: the heights of every tile (the record of the set), not of the first
        z_unit = run_record.get("heights_of_the_tiles") or z_unit
        if z_unit.get("mixed_units"):
            feedback.pushWarning(
                f"The heights of the tiles are not in one unit or do not point the same way: "
                f"{z_unit.get('summary')}. The Z of each tile was converted to metres with its "
                "own unit" + (" and the direction of its vertical axis (a depth is read as -Z)"
                              if z_unit.get("down") else "") + ". Every height and Z value of "
                "the result is in metres" + (", pointing up." if z_unit.get("down") else "."))
        elif z_unit.get("down"):
            unit = z_unit.get("unit") or "metre"
            conversion = "" if unit == "metre" else f" and converted from {unit} to metres"
            feedback.pushWarning(
                f"The vertical axis of the {where} points down "
                f"({z_unit.get('vertical_crs') or z_unit.get('source')}): Z is a depth, so the "
                f"heights were read as -Z{conversion}. Every height and Z value of the result is "
                "in metres, pointing up.")
        elif z_unit.get("converted"):
            feedback.pushWarning(
                f"Z of the {where} is in {z_unit.get('unit')} "
                f"({z_unit.get('vertical_crs') or z_unit.get('source')}): it was converted to "
                "metres. Every height and Z value of the result is in metres.")
        if z_unit.get("header_not_used"):
            feedback.pushWarning(
                "The CRS in the file is declared wrong, so its vertical CRS was not used "
                f"({z_unit['header_not_used']}): Z was read as "
                f"{'metres' if not z_unit.get('converted') else z_unit.get('unit')}. Check the "
                "heights of the result.")
        if buildings == 0:
            feedback.pushWarning(self.no_building_text(run_record, rejected))
        wall_uri = f"{final}|layername=wall_footprint"
        roof_uri = f"{final}|layername=roof_outline"
        to_review = count_rows(final, _COUNT_REVIEW)
        if to_review is None:
            feedback.pushWarning(
                f"How many buildings are flagged for review could not be read from {final.name}. "
                "Look at the layer 'review worklist', or at the field review of the wall "
                "footprints.")
        elif buildings:
            feedback.pushInfo(
                f"{to_review:,} of {buildings:,} buildings are flagged for review. The others "
                "have no automatic flag; they are not verified. Work through the layer "
                "'review worklist' in rank order.")
        feedback.pushInfo(f"Delivery: {final}")

        if self.parameterAsBoolean(parameters, self.LOAD_AS_LAYER, context):
            self._load(final, name, context, parameters, feedback)
        feedback.setProgress(100)
        return {self.WALL: wall_uri, self.ROOF: roof_uri, self.GEOPACKAGE: str(final),
                self.OUTPUT: str(output_folder), self.BUILDINGS: buildings,
                self.TO_REVIEW: to_review}

    # ------------------------------------------------------------------
    # Several tiles: one delivery for the set
    # ------------------------------------------------------------------
    @staticmethod
    def _check_cancel(feedback, step):
        """Stop when Cancel was pressed, naming the step that was about to start."""
        if feedback.isCanceled():
            raise QgsProcessingException(f"Cancelled before {step}.")

    def _crs_arguments(self, parameters, context, feedback, files="files") -> list:
        """--epsg / --crs-override for the tools, from the CRS parameters."""
        crs = self.parameterAsCrs(parameters, self.CRS, context)
        override = self.parameterAsBoolean(parameters, self.CRS_OVERRIDE, context)
        if crs.isValid():
            if not crs.authid().upper().startswith("EPSG:"):
                raise QgsProcessingException(
                    f"Only an EPSG CRS can be given ({crs.authid() or crs.description()}).")
            arguments = ["--epsg", crs.authid().split(":")[1]]
            if override:
                arguments.append("--crs-override")
                feedback.pushWarning(f"The CRS of the {files} is declared wrong: the CRS given "
                                     f"({crs.authid()}) is used instead.")
            return arguments
        if override:
            raise QgsProcessingException(
                "'The CRS in the file is wrong' is ticked but no CRS is given.")
        return []

    def _plan(self, python, entries, index_path, crs_arguments, feedback, previous=None) -> dict:
        """Check the tiles and compute their cores (tools/footprint_tools/tile_set.py, which
        reads the file headers only). A refusal names the tiles and the reason. ``previous``:
        the delivery this run replaces; refused now when the notes of its worklist could not
        be carried over (another CRS)."""
        listing = index_path.with_name("tile_set_input.json")
        listing.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        cmd = [python, str(TOOLS_DIR / "footprint_tools" / "tile_set.py"), "--tiles", str(listing),
               "--out", str(index_path)] + list(crs_arguments)
        if previous is not None:
            cmd += ["--previous", str(previous)]
        code = self._run(cmd, feedback, index_path.parent, allowed=(0, 2),
                         what="The check of the tiles")
        if code == 2:
            reason = in_words_of_the_panel(" ".join(
                line.split("tile set:", 1)[1].strip() for line in self._last_lines
                if "tile set:" in line)) or "see the log"
            raise QgsProcessingException(
                (f"The tiles cannot be extracted together: {reason} " if len(entries) > 1 else
                 f"{Path(entries[0]['path']).name} cannot be used: {reason} ")
                + "Nothing was written.")
        try:
            return json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise QgsProcessingException(f"The index of the tiles could not be read: {exc}") from exc

    @staticmethod
    def _log_cost(index, feedback):
        """What a set costs, in the log: points read and points held by one run."""
        tiles = index["tiles"]
        points = int(index.get("points") or 0)
        reads = int(index.get("point_reads") or 0)
        reach = float(index.get("halo", 30.0)) + float(index.get("keep_margin", 130.0))
        by_id = {t["id"]: t for t in tiles}
        held = max(sum(int(by_id[i]["points"]) for i in [t["id"]] + list(t.get("neighbours", [])))
                   for t in tiles)
        feedback.pushInfo(
            f"{len(tiles)} tiles, {points:,} points in their files. The tiles are extracted one "
            f"after the other. Each run also reads the tiles within {reach:.0f} m of its own tile, "
            "so that the buildings on its borders are complete: about "
            f"{reads:,} points are read in all ({reads / max(points, 1):.1f} times the number of "
            f"points in the files). One run keeps at most {held:,} points in memory, those of its "
            f"tile and of the tiles it reads, cut to {reach:.0f} m around its tile. The points of "
            "a building that reaches farther are read again from the files.")

    @staticmethod
    def _verified(folder, name) -> bool:
        try:
            record = json.loads((Path(folder) / f"{name}_verification.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return record.get("ok") is True and (Path(folder) / f"{name}.gpkg").is_file()

    @staticmethod
    def _count_flag(geopackage, flag):
        """Buildings whose qa_flags (separated by ';') hold ``flag`` (None: not readable)."""
        return count_rows(geopackage, _COUNT_FLAG, (f";{flag};",))

    def _process_set(self, sources, parameters, context, feedback):
        """Several tiles of one survey: every tile is extracted in mosaic mode (its core, the
        points of its neighbours), the tiles are assembled into one GeoPackage, and the audit
        and the worklist are made once for the whole set."""
        from ..core.memory import available_memory_bytes
        from ..utils import tools_env

        mode = self.parameterAsEnum(parameters, self.CLASSIFICATION, context)
        scheme = fp_config.SCHEME
        if parameters.get(self.CORE):
            raise QgsProcessingException(self._CORE_WITH_TILES)
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
        output_folder.mkdir(parents=True, exist_ok=True)
        ids = tile_ids(sources)
        name = f"{file_stem(sources[0])}_mosaic"
        tiles_dir = output_folder / f"{name}_tiles"
        for existing in (f"{name}.gpkg", f"{name}_delivery.gpkg"):
            if (output_folder / existing).exists() and not (
                    output_folder / f"{name}_run.json").exists():
                raise QgsProcessingException(
                    f"The output folder already holds {existing}, which this tool did not "
                    "write (there is no run record next to it). Choose another output "
                    "folder: no file of yours is replaced.")
        if tiles_dir.exists() and not (tiles_dir / "tile_set.json").is_file():
            raise QgsProcessingException(
                f"The output folder already holds a folder {tiles_dir.name} that this tool did "
                "not write. Choose another output folder: no file of yours is replaced.")
        self._check_no_backup(output_folder, name)
        # An earlier delivery of this name loaded in QGIS cannot be replaced on Windows: say so
        # now, not after the extraction of every tile. _publish checks again at the end.
        try:
            check_replaceable([tiles_dir] + delivery_targets(output_folder, name))
        except FilesInUse as exc:
            raise in_use_refusal(exc.path) from None
        self._keep_changed(output_folder, name, feedback)
        feedback.pushInfo(f"{len(sources)} point clouds: one delivery for all of them "
                          f"({name}_delivery.gpkg).")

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
        crs_arguments = self._crs_arguments(parameters, context, feedback)
        feedback.setProgress(4)

        # Everything is written into two work folders next to the delivery; they replace the
        # earlier delivery of this name only when the whole set has succeeded. Their names
        # carry the token of this run: no other run writes into them or removes them. The
        # work folders an earlier run left behind (it failed, or was killed) are removed
        # first: this run holds the lock of the output folder, so no run is using them.
        token = (self._lock.token if self._lock is not None else uuid.uuid4().hex)[:8]
        staging = output_folder / f"{name}_tiles.{token}.partial"
        assembled = output_folder / f"{name}_set.{token}.partial"
        left = remove_folders(self._work_folders(output_folder, name))
        if left:
            raise QgsProcessingException(
                f"The work folder {left[0]} of an earlier run cannot be removed: a file in it is "
                "in use. Close the program that holds it (or restart QGIS), then run the tool "
                "again. Nothing was written.")
        staging.mkdir(parents=True)
        assembled.mkdir(parents=True)
        index_path = staging / "tile_set.json"
        # The earlier delivery of this name: its worklist holds what a reviewer wrote. It is
        # only read; the new worklist takes over the status and the note of its tasks.
        previous = output_folder / f"{name}_delivery.gpkg"
        previous = previous if previous.is_file() else None
        keep_records = False
        try:
            # ---- The tiles: one CRS, no tile twice, the cores -----------------
            entries = [dict(id=tile_id, path=str(path)) for tile_id, path in zip(ids, sources)]
            index = self._plan(python, entries, index_path, crs_arguments, feedback,
                               previous=previous)
            if index.get("left_out"):
                feedback.pushWarning("Left out, their files hold no point: "
                                     + ", ".join(index["left_out"]) + ".")
            tiles = index["tiles"]
            self._warn_gaps(index, feedback)
            self._say_heights(index, feedback)
            unit = float(index.get("xy_to_metre") or 1.0)      # the index is in the unit of the tiles
            feedback.pushInfo(
                "Tiles and the part of the area each one owns (cores split the overlaps at "
                "their middle): " + "; ".join(
                    f"{Path(t['path']).name} {(t['core'][2] - t['core'][0]) * unit:.0f} x "
                    f"{(t['core'][3] - t['core'][1]) * unit:.0f} m" for t in tiles) + ".")
            feedback.setProgress(5)

            # ---- Which classification each tile is read with ------------------
            crs = self.parameterAsCrs(parameters, self.CRS, context)
            wrong = self.parameterAsBoolean(parameters, self.CRS_OVERRIDE, context)
            to_classify, without_buildings, units = [], [], {}
            for number, tile in enumerate(tiles, start=1):
                path = Path(tile["path"])
                classify = mode == CLASSIFICATION_FIRST
                if mode == CLASSIFICATION_AUTO:
                    self._check_cancel(feedback, f"reading the classes of {path.name}")
                    feedback.pushInfo(f"Tile {number} of {len(tiles)}: reading the classes of "
                                      f"{path.name}...")
                    info = las_info(path, feedback, classes=True)
                    classes = info.get("classes") or {}
                    listed = ", ".join(f"{code}: {int(count):,}" for code, count in classes.items())
                    feedback.pushInfo(f"{path.name}: {int(info['points']):,} points; classes "
                                      f"present: {listed or 'none'}.")
                    if is_unclassified(classes):
                        classify = True
                        feedback.pushInfo(f"{path.name} has no classification (every point is in "
                                          "class 0 or 1): it is classified first.")
                    elif str(fp_config.BUILDING_CLASS) not in classes:
                        without_buildings.append(path.name)
                if classify:
                    # (The header is read again only when a CRS was given: with 300 tiles that takes minutes.)
                    if mode != CLASSIFICATION_AUTO:
                        info = las_info(path, feedback) if crs.isValid() else {}
                    units[tile["id"]] = classifier_units(path.name, info, crs, wrong=wrong)
                    to_classify.append(tile)
                feedback.setProgress(5 + 2 * number / len(tiles))
            if without_buildings:
                feedback.pushWarning(
                    f"These tiles have classes but no point in class {fp_config.BUILDING_CLASS} "
                    f"(building): {', '.join(without_buildings)}. No footprint can come from "
                    "them. If they are only partly classified (ground only, for example), run "
                    "again with 'Classify first (Airborne classifier)'.")
            classified = []
            if to_classify:
                # Every classified file is named before any tile is classified, so that two
                # tiles never share one and no tile given is overwritten.
                planned = self._classified_files(to_classify, tiles, output_folder)
                files = {t["id"]: Path(t["path"]) for t in tiles}
                for number, tile in enumerate(to_classify, start=1):
                    path = Path(tile["path"])
                    self._check_cancel(feedback, f"the classification of {path.name}")
                    target, suffix = planned[tile["id"]]
                    cloud = self._classify_first(path, output_folder, context, feedback,
                                                 suffix=suffix, units=units[tile["id"]])
                    if same_file_key(cloud) != same_file_key(target):
                        raise QgsProcessingException(
                            f"The Airborne classifier wrote {cloud} where {target} was expected; "
                            "the footprints were not extracted.")
                    classified.append(cloud.name)
                    files[tile["id"]] = cloud
                    feedback.setProgress(7 + 8 * number / len(to_classify))
                feedback.pushWarning(
                    "These footprints come in part from the plugin's own classification: check "
                    f"the building class of {', '.join(classified)} before relying on the "
                    "outlines.")
                index = self._plan(
                    python, [dict(id=t["id"], path=str(files[t["id"]])) for t in tiles],
                    index_path, crs_arguments, feedback)
                tiles = index["tiles"]
            self._log_cost(index, feedback)

            # ---- Extraction, tile by tile -------------------------------------
            workers = self.parameterAsInt(parameters, self.WORKERS, context)
            if workers <= 0:
                available = available_memory_bytes()
                workers = default_workers(available, os.cpu_count())
                memory = (f"{available / 1e9:.0f} GB of free memory" if available
                          else "unknown free memory")
                feedback.pushInfo(f"Workers: {workers} (automatic: {memory}, "
                                  f"{os.cpu_count()} cores).")
            overrides = full_path(self.parameterAsFile(parameters, self.PARAMS, context))
            keep_records = True
            for number, tile in enumerate(tiles, start=1):
                label = Path(tile["path"]).name
                self._check_cancel(feedback, f"the extraction of the tile {label}")
                feedback.pushInfo(f"Tile {number} of {len(tiles)}: extracting the buildings of "
                                  f"{label}...")
                # The index is given relative to the work folder, so that the run records
                # still name it once the folder becomes <name>_tiles.
                cmd = [python, str(TOOLS_DIR / "run_footprints.py"), "extract", tile["path"], "-o",
                       str(staging), "--scheme", scheme, "--name", tile["id"], "--formats",
                       "gpkg", "--workers", str(workers), "--core",
                       *[repr(float(v)) for v in tile["core"]], "--tile-set", index_path.name]
                cmd += crs_arguments
                if overrides:
                    cmd += ["--params", overrides]
                self._run(cmd, feedback, staging, what=f"The extraction of the tile {label}")
                if not self._verified(staging, tile["id"]):
                    raise QgsProcessingException(
                        f"The extraction of the tile {label} finished but its result is not "
                        f"verified ({tile['id']}_verification.json is missing or does not say "
                        "ok). Nothing new was delivered; run the tool again.")
                feedback.setProgress(15 + 60 * number / len(tiles))

            # ---- Assembly of the tiles ------------------------------------------
            self._check_cancel(feedback, "the assembly of the tiles")
            feedback.pushInfo(f"Assembling the {len(tiles)} tiles into one delivery...")
            listing = staging / "assembled_tiles.txt"
            listing.write_text("\n".join(str(staging / f"{t['id']}.gpkg") for t in tiles) + "\n",
                               encoding="utf-8")
            record = staging / "set_record.json"
            record.write_text(json.dumps(dict(
                set_name=name, tile_set=f"{tiles_dir.name}/{index_path.name}",
                tiles_in_set=[dict(id=t["id"], file=t["path"], points=t["points"],
                                   bounds=t["bounds"], core=t["core"]) for t in tiles],
                places_without_points_between_tiles=index.get("gaps") or [],
                heights_of_the_tiles=index.get("z_unit") or {},
                classified_by_the_plugin=classified), indent=1), encoding="utf-8")
            formats = "gpkg,shp" if self.parameterAsBoolean(parameters, self.SHAPEFILES,
                                                            context) else "gpkg"
            self._run([python, str(tools / "assemble_mosaic.py"), str(assembled), f"@{listing}",
                       "--delivery", name, "--formats", formats, "--record", str(record)],
                      feedback, assembled, what="The assembly of the tiles")
            stats = {}
            for line in reversed(self._last_lines):
                if line.startswith("ASSEMBLY "):
                    try:
                        stats = json.loads(line[len("ASSEMBLY "):])
                    except ValueError:
                        stats = {}
                    break
            if not self._verified(assembled, name):
                raise QgsProcessingException(
                    "The assembly finished but its delivery is not verified. Nothing new was "
                    "delivered; run the tool again.")
            feedback.setProgress(80)

            # ---- Audit (with the points of every tile) and worklist, once -------
            self._check_cancel(feedback, "the audit and worklist step")
            feedback.pushInfo("Audit and review worklist of the whole set...")
            final_work = assembled / f"{name}_delivery.gpkg"
            cmd = [python, str(tools / "finish.py"), "--delivery", str(assembled / f"{name}.gpkg"),
                   "--tile-set", str(index_path), "--scheme", scheme, "--final", str(final_work)]
            if self.parameterAsBoolean(parameters, self.AUDIT, context):
                cmd.append("--audit")
            if previous is not None:
                # The final delivery is written in the work folder, where no earlier worklist
                # is: the one of the delivery in place is named, so that the status and the
                # notes of its tasks are kept.
                cmd += ["--previous", str(previous)]
            self._run(cmd, feedback, assembled, what="The audit and worklist step")
            self._check_finish(final_work, feedback)
            self._check_cancel(feedback, "the delivery")

            # ---- Delivery: the work folders replace the earlier result ---------
            if self._lock is not None and not self._lock.mine():
                raise QgsProcessingException(
                    f"The lock file {LOCK_NAME} of this run is gone from the output folder, or "
                    "belongs to another run now: the new delivery was not moved into place. "
                    "Nothing new was delivered; run the tool again.")
            final = self._publish(staging, assembled, tiles_dir, output_folder, name, feedback)
        except FilesInUse as exc:
            self._discard(feedback, staging, assembled)
            raise QgsProcessingException(
                f"The new delivery could not replace {exc.path.name}: {_IN_USE_ADVICE} Nothing "
                "new was delivered: the files of the earlier run are untouched and the result "
                "of this run was discarded.") from None
        except BaseException as exc:
            if feedback.isCanceled() or not keep_records:
                # The processes of a step that was cancelled may hold their files for a moment
                # after they are reported stopped: remove_folders tries again for a while.
                self._discard(feedback, staging, assembled)
                if feedback.isCanceled() and isinstance(exc, QgsProcessingException):
                    raise QgsProcessingException(
                        f"{exc} Nothing new was delivered; an earlier delivery of this name is "
                        "untouched.") from None
                raise
            kept = [staging] if staging.is_dir() else []
            if assembled.is_dir() and any(assembled.iterdir()):
                kept.append(assembled)
            else:
                remove_folders([assembled], wait=2.0)
            backup = output_folder / f"{name}_replaced.partial"
            earlier = (f"the files of the earlier delivery are in {backup}" if
                       os.path.lexists(backup) else "an earlier delivery of this name is untouched")
            # Only folders that exist are named.
            note = (f"The records of this run are kept in {' and '.join(map(str, kept))} for "
                    f"the diagnosis; {earlier}." if kept else
                    f"The work folders of this run are gone; {earlier}.")
            if isinstance(exc, QgsProcessingException):
                raise QgsProcessingException(f"{exc}\n{note}") from exc
            feedback.pushWarning(note)
            raise
        feedback.setProgress(96)

        if stats:
            feedback.pushInfo(
                f"Assembly of {len(tiles)} tiles: {stats.get('objects_in', 0):,} objects from the "
                f"tiles, {stats.get('objects_out', 0):,} delivered; "
                f"{stats.get('removed_contained', 0):,} removed as lying mostly inside a roof "
                f"of another tile; {stats.get('clipped', 0):,} cut where they overlapped "
                "another (flag OVERLAP_CLIPPED, to review).")
        incomplete = self._count_flag(final, "SEAM_INCOMPLETE")
        if incomplete is None:
            feedback.pushWarning(
                f"{final.name} could not be read to count the buildings cut at the borders of the "
                "tiles. Look for the flags SEAM_INCOMPLETE (not completed across the tiles, the "
                "outline may be cut) and TILE_EDGE (at the outer edge) in the worklist.")
        if incomplete:
            feedback.pushWarning(
                f"{incomplete:,} building(s) could not be completed across the tiles (flag "
                "SEAM_INCOMPLETE): their outline may be cut. They are in the worklist.")
        edge = self._count_flag(final, "TILE_EDGE")
        if edge:
            feedback.pushInfo(
                f"{edge:,} building(s) touch the outer edge of the tiles (flag TILE_EDGE): they "
                "may continue beyond the data. They are in the worklist.")
        run_record = {}
        try:
            run_record = json.loads((output_folder / f"{name}_run.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            feedback.pushWarning(f"{name}_run.json could not be read.")
        feedback.pushInfo(f"The records of every tile's run are in {tiles_dir}.")
        return self._report(final, name, run_record, output_folder, parameters, context,
                            feedback)

    @staticmethod
    def _work_folders(output_folder, name) -> list:
        """The work folders of the runs named ``name`` in ``output_folder``: <name>_tiles and
        <name>_set, with the token of a run before .partial (and without one, as 1.4.0 release
        candidates named them)."""
        pattern = re.compile(re.escape(name) + r"_(tiles|set)(\.[0-9a-f]{8})?\.partial")
        try:
            return sorted(entry for entry in Path(output_folder).iterdir()
                          if entry.is_dir() and pattern.fullmatch(entry.name))
        except OSError:
            return []

    @staticmethod
    def no_building_text(run_record, rejected=0) -> str:
        """Why a run delivered no building, as the run record tells it: the building points
        the extraction read (n_building_points of a run, n_building_points_read of each tile
        of a set), never a claim that there were none when the record does not say so."""
        record = run_record or {}
        several = bool(record.get("tile_set") or record.get("tiles"))
        what = "tiles" if several else "file"
        counts = [record.get("n_building_points")]
        counts += [tile.get("n_building_points_read") for tile in record.get("tiles") or []
                   if isinstance(tile, dict)]
        known = [int(count) for count in counts if isinstance(count, (int, float))]
        note = f" ({record['note']})" if record.get("note") else ""
        code = fp_config.BUILDING_CLASS
        if known and max(known) > 0:
            seen = (f"the file has {known[0]:,} points in class {code} (ASPRS building)"
                    if not several and len(known) == 1 else
                    f"the {what} have points in class {code} (ASPRS building)")
            groups = (f" The {rejected:,} group(s) of building points that gave no building are in "
                      "the layer 'no building here', each with its reason." if rejected else "")
            return (f"No building was extracted{note}, although {seen}: none of them formed a "
                    f"building.{groups} Check the ground class (2), and that the heights of the "
                    f"{what} are right: a wrong vertical CRS puts the roofs under the ground.")
        if known:
            return (f"No building was extracted: the {what} {'have' if several else 'has'} no point "
                    f"in class {code} (ASPRS building){note}. Classify the "
                    f"{what} first, or check the class codes.")
        return (f"No building was extracted{note}. Check that the "
                f"{'tiles have' if several else 'file has'} points in class {code} (ASPRS "
                "building).")

    @staticmethod
    def _say_heights(index, feedback):
        """What the planner found about the heights of the tiles (index["z_unit"]): the unit of
        each tile when they differ, and a warning when only some tiles name a vertical CRS."""
        heights = index.get("z_unit") or {}
        if heights.get("mixed_units"):
            feedback.pushInfo(
                f"Heights of the tiles: {heights.get('summary')}. Each tile is converted to "
                "metres with its own unit.")
        if heights.get("warning"):
            feedback.pushWarning(heights["warning"])

    @staticmethod
    def _warn_gaps(index, feedback, limit=8):
        """Warn when tiles leave a place without points between them (index["gaps"], from
        tile_set.py), naming the tiles."""
        gaps = index.get("gaps") or []
        if not gaps:
            return
        listed = "; ".join(
            f"{gap['low_file']} and {gap['high_file']} ({gap.get('width_m', gap['width']):.1f} m "
            f"apart from {'west to east' if gap['across'] == 'x' else 'south to north'}, along "
            f"{gap.get('length_m', gap['length']):.0f} m)" for gap in gaps[:limit])
        more = (f"; and {len(gaps) - limit} more (all are in the run record)"
                if len(gaps) > limit else "")
        feedback.pushWarning(
            f"The tiles leave {len(gaps)} place(s) without points between them: {listed}{more}. "
            "If points are missing there (a tile that was not given, a strip cut out of the "
            "tiles), a building at that place is cut on both sides and flagged TILE_EDGE: add "
            "the missing tiles and run again, or check these buildings in the worklist. Over "
            "water, or where the survey has no returns, nothing is missing.")

    def _classified_files(self, to_classify, tiles, output_folder) -> dict:
        """{tile id: (classified file, suffix)} for the tiles to classify. Each tile gets its
        own file, named after its id: <id>_classified.las / .laz in <output>/classified (two
        tiles with the same file name in different folders have different ids). Checked
        before any tile is classified: no two tiles share a file, and no tile given is
        overwritten."""
        inputs = {same_file_key(t["path"]): Path(t["path"]).name for t in tiles}
        planned, taken = {}, {}
        for tile in to_classify:
            path = Path(tile["path"])
            stem = file_stem(path)
            # tile_ids makes every id from the file name: the suffix turns <stem> into <id>.
            own = tile["id"][len(stem):] if tile["id"].startswith(stem) else f"_{tile['id']}"
            suffix = f"{own}_classified"
            target = self.classified_path(path, output_folder, suffix)
            key = same_file_key(target)
            if key in taken:
                raise QgsProcessingException(
                    f"{taken[key]} and {path.name} would be classified into the same file "
                    f"({target.name}). Give tiles with different file names, or classify them "
                    "first and run with 'Use the classes of the file'. Nothing was classified.")
            if key in inputs:
                raise QgsProcessingException(
                    f"Classifying {path.name} would overwrite {target}, which is one of the "
                    f"tiles given ({inputs[key]}). Move that tile out of the folder 'classified' "
                    "of the output folder, or choose another output folder. Nothing was "
                    "classified.")
            taken[key] = path.name
            planned[tile["id"]] = (target, suffix)
        return planned

    @staticmethod
    def _check_no_backup(output_folder, name) -> Path:
        """The backup folder of a delivery (see _publish); refuse when one is left from a
        replacement that was interrupted: it holds the files of an earlier delivery."""
        backup = Path(output_folder) / f"{name}_replaced.partial"
        if os.path.lexists(backup):
            raise QgsProcessingException(
                f"The output folder holds {backup.name}, the files of an earlier delivery whose "
                "replacement was interrupted. Move its files back next to it (or delete it if "
                "they are not needed), then run the tool again. Nothing new was delivered.")
        return backup

    @staticmethod
    def _discard(feedback, *folders):
        """Remove work folders; one still held by a process is named in a warning."""
        left = remove_folders(folders)
        if left:
            feedback.pushWarning(
                f"The work folder {', '.join(str(folder) for folder in left)} could not be "
                "removed: a file in it is still in use. It is not part of any delivery; the "
                "next run into this folder removes it.")

    def _publish(self, staging, assembled, tiles_dir, output_folder, name, feedback) -> Path:
        """Move the work folders into place, all or nothing: the records of the tiles become
        <name>_tiles, the files of the assembled delivery go next to it, the final delivery
        last.

        1. Every target that exists (the earlier delivery) is first moved into a backup
           folder. A target that cannot be moved (Windows refuses while a program, QGIS
           included, holds it open) stops the delivery: the targets already moved are put
           back and FilesInUse names it.
        2. The new files are moved into place. On a failure they go back into the work
           folders and the earlier files are put back.
        3. The backup folder is removed."""
        final_name = f"{name}_delivery.gpkg"
        moves = [(staging, tiles_dir)] + [
            (entry, output_folder / entry.name)
            for entry in sorted(assembled.iterdir(), key=lambda p: (p.name == final_name, p.name))
            if not entry.name.startswith(".footprints_tmp_")]
        # What the earlier delivery of this name was written with and this one is not (its
        # Shapefile copies): moved away with the files that are replaced, so that a failure
        # puts them back too. Files inside a folder that is replaced as a whole go with it.
        replaced = {target for _source, target in moves}
        retire, changed = outputs_to_retire(
            output_folder, recorded_outputs(output_folder, name), recorded_outputs(assembled, name))
        retire = [path for path in retire
                  if not any(target == path or target in path.parents for target in replaced)]
        changed = [path for path in changed
                   if not any(target == path or target in path.parents for target in replaced)]
        backup = self._check_no_backup(output_folder, name)
        backup.mkdir()
        saved, placed = [], []
        try:
            for _source, target in moves:
                if os.path.lexists(target):
                    kept = backup / target.name
                    if being_edited(target):
                        raise FilesInUse(target)
                    try:
                        os.replace(target, kept)
                    except PermissionError as exc:
                        raise FilesInUse(target) from exc
                    saved.append((target, kept))
            for target in retire:
                kept = backup / "not_written_again" / target.relative_to(output_folder)
                kept.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(target, kept)
                except PermissionError as exc:
                    raise FilesInUse(target) from exc
                saved.append((target, kept))
            for source, target in moves:
                os.replace(source, target)
                placed.append((source, target))
        except BaseException as exc:
            problems = []
            for source, target in reversed(placed):
                try:
                    os.replace(target, source)
                except OSError as error:
                    problems.append(f"{target.name} ({error})")
            for target, kept in reversed(saved):
                try:
                    os.replace(kept, target)
                except OSError as error:
                    problems.append(f"{target.name} ({error})")
            if problems:
                raise QgsProcessingException(
                    f"The delivery failed ({exc}) and the earlier delivery could not be put back "
                    f"in full: {'; '.join(problems)}. Its files are in {backup}.") from exc
            remove_folders([backup], wait=2.0)
            if isinstance(exc, FilesInUse):
                raise
            raise QgsProcessingException(
                f"The new delivery could not be moved into place ({exc}). Nothing new was "
                "delivered; an earlier delivery of this name is untouched.") from exc
        left = remove_folders([backup, assembled])
        if left:
            feedback.pushWarning(
                f"{', '.join(str(folder) for folder in left)} could not be removed: a file in "
                "it is still in use. The new delivery is complete; remove that folder later.")
        remove_empty_folders(path.parent for path in retire if path.parent != Path(output_folder))
        self._say_retired(feedback, output_folder, retire, changed)
        return output_folder / final_name

    def _load(self, geopackage, name, context, parameters=None, feedback=None):
        """The layers ticked, in one group named after the file: from the top, wall
        footprints, roof outlines, review worklist, building points without a building,
        then the point clouds the run classified first."""
        project = context.project()
        if project is None:
            return
        parameters = parameters or {}
        present = _layer_names(geopackage)
        group = f"{name}: building footprints"

        def ticked(parameter):
            return self.parameterAsBoolean(parameters, parameter, context)

        def add(layer, title, output, post, order):
            self._post_processors.append(post)
            details = QgsProcessingContext.LayerDetails(title, project, output)
            details.setPostProcessor(post)
            force_layer_name(details)
            place_in_group(details, group, order)
            context.addLayerToLoadOnCompletion(f"{geopackage}|layername={layer}", details)

        if ticked(self.LOAD_REVIEW):
            if "rejected_groups" in present:
                add("rejected_groups", f"{name}: no building here (check)", "REJECTED",
                    _OutlineStyle("215,48,31,255"), 2)
            if "review_queue" in present:
                add("review_queue", f"{name}: review worklist", "QUEUE",
                    _OutlineStyle("123,50,148,255"), 3)
        if ticked(self.LOAD_ROOF) and "roof_outline" in present:
            add("roof_outline", f"{name}: roof outline", self.ROOF, _BuildingStyle("roof"), 4)
        if ticked(self.LOAD_WALL) and "wall_footprint" in present:
            add("wall_footprint", f"{name}: wall footprint", self.WALL, _BuildingStyle("wall"),
                5)
        if not ticked(self.LOAD_CLASSIFIED) or feedback is None:
            return
        for number, cloud in enumerate(self._classified, start=1):
            if not Path(cloud).is_file():
                continue
            try:
                info = las_info(Path(cloud), feedback)
            except Exception:
                info = None
            register_point_cloud_output(
                self, cloud, f"CLASSIFIED_{number}", context, feedback, info,
                layer_name=f"{name}: classified point cloud ({Path(cloud).name})",
                group=group, order=1)
