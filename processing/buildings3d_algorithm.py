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

Where roofer works. On Windows roofer opens its files with the narrow
(ANSI) functions and without long path support: a path with a character
outside ASCII, or longer than 259 characters, fails, sometimes with no
message at all. When the point cloud, the output folder or roofer's own
data folder has such a path, roofer runs in a short ASCII work folder of
its own, outside the output folder: in %LOCALAPPDATA%\\LiDAR AI
Classifier\\work when that path is ASCII and short, else in a folder of
the user account in ProgramData. The work folder is created private to
the user account (no other account can list, read or add files in it),
and a folder above it that another account created is refused. The point
cloud is given to roofer as a hard link, or as a copy when the link is
not possible, its data files likewise. Elsewhere, and on Linux and
macOS, roofer works in ``<name>_roofer_raw`` in the output folder.

QGIS on Windows is not long path aware: it cannot open a path longer
than 259 characters. The delivery is therefore written under short fixed
names in a staging folder of the run, and the finished files are moved
into the output folder by the QGIS side under their final names; a run
whose final names would be too long is refused before anything is
written. The work folder is removed at the end, also after a failure or
a Cancel; one left by a run that QGIS could not end (QGIS closed or
stopped) is removed at the start of the next run, which says so.
"""
import json
import logging
import os
import re
import shutil
import stat
import sys
import time
import uuid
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


def roofer_srs(crs) -> str:
    """The value of roofer's --srs for ``crs``: its authority code, or ''.

    roofer 1.0.0 takes a CRS only as an authority code PROJ knows (EPSG,
    ESRI, IGNF...): a WKT or a PROJ string is refused ("Invalid user
    override SRS"), and so is a CRS the user defined in QGIS (USER:...)."""
    if crs is None or not crs.isValid():
        return ""
    authid = (crs.authid() or "").strip()
    if ":" not in authid or authid.split(":", 1)[0].upper() == "USER":
        return ""
    return authid


def declared_crs_problem(crs) -> str:
    """Why the CRS parameter cannot be given to roofer ('' when it can)."""
    if crs is None or not crs.isValid() or roofer_srs(crs):
        return ""
    what = crs.description() or crs.authid() or "a custom CRS"
    return (f"The CRS parameter ({what}) has no authority code such as EPSG:2154, and "
            f"roofer {roofer_config.VERSION} accepts a CRS only by such a code. Choose "
            "the CRS by its code in the list, or leave the parameter empty when the point "
            "cloud has a CRS of its own.")


# ---- where roofer works (see the module docstring) -------------------------
WINDOWS_PATH_LIMIT = 259        # MAX_PATH without the final NUL
ROOFER_NAME_ROOM = 41           # "\<x>_<y>.city.jsonl" roofer writes in its output folder
COPY_MARGIN = 256 * 1024 * 1024
APP_FOLDER = "LiDAR AI Classifier"
WORK_ROOT_NAME = (APP_FOLDER, "work")           # shared root of the 1.4.0 release candidates (cleaned only)
WORK_ROOT_LENGTH = 120          # longest work root: the paths inside stay far below the limit
LOCK_NAME = "run.lock"          # in each work folder: the process that uses it
STALE_WITHOUT_LOCK_S = 24 * 3600
# The finished files are written under short fixed names in a staging folder
# of the run, and take their final names only in the output folder.
STAGING_NAME = "d"
STAGED_NAMES = {"cityjson": "c.json", "geopackage": "g.gpkg", "record": "r.json"}
LONGEST_STAGED_NAME = "g.part.gpkg-journal"     # the longest name the finish step writes
_RUN_FOLDER = re.compile(r"^[0-9a-f]{8}$")
_ROOFER_OUTPUT = re.compile(r"^-?[0-9]+_-?[0-9]+\.city\.jsonl$")
# Owners that may hold a folder above the work folders: the system, the
# administrators and TrustedInstaller (this user account is always allowed).
_TRUSTED_OWNERS = ("S-1-5-18", "S-1-5-32-544",
                   "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464")
_FILE_ATTRIBUTE_READONLY = 0x1
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def roofer_can_open(path, room=0, platform=None) -> bool:
    """True when roofer can open ``path`` (and names ``room`` characters
    longer inside it). Only Windows has the limits."""
    if (platform or sys.platform) != "win32":
        return True
    text = str(path)
    return text.isascii() and len(text) + room <= WINDOWS_PATH_LIMIT


def work_folder_reasons(source, output_folder, name, share=None, platform=None) -> list:
    """Why roofer cannot work in the output folder on this computer
    (empty when it can, always on Linux and macOS)."""
    if (platform or sys.platform) != "win32":
        return []
    reasons = []
    raw_out = Path(output_folder) / f"{name}_roofer_raw" / "out"
    if not str(source).isascii():
        reasons.append("the path of the point cloud has characters other than ASCII")
    elif not roofer_can_open(source, platform="win32"):
        reasons.append(f"the path of the point cloud is {len(str(source))} characters long")
    if not str(output_folder).isascii() or not str(name).isascii():
        reasons.append("the path of the output folder has characters other than ASCII")
    elif not roofer_can_open(raw_out, ROOFER_NAME_ROOM, platform="win32"):
        reasons.append(f"the output folder is {len(str(output_folder))} characters long, too "
                       f"long for the paths roofer writes there (at most "
                       f"{WINDOWS_PATH_LIMIT} characters)")
    if share is not None and not str(share).isascii():
        reasons.append("the folder of roofer's data files has characters other than ASCII")
    return reasons


# ---- paths QGIS opens ------------------------------------------------------
# QGIS on Windows (qgis-bin.exe, qgis-ltr-bin.exe) is not long path aware:
# whatever the registry says, it cannot open a path longer than 259
# characters. Every path the QGIS side and the tools step open is therefore
# kept within that limit: the files of the run have short fixed names in
# short folders, and the paths that come from the user's choices (the output
# folder and the name of the point cloud) are checked before anything runs.
def result_names(name) -> dict:
    """The final names of the three files of the delivery."""
    return {"cityjson": f"{name}_buildings.city.json",
            "geopackage": f"{name}_buildings.gpkg",
            "record": f"{name}_buildings_run.json"}


def deliver_temporary(token, position) -> str:
    """The hidden name a delivered file has in the output folder before its
    final name."""
    return f".b3d{token}.{position}"


def fallback_staging(token) -> str:
    """The hidden staging folder in the output folder, used when the disk
    of the work folder is too full for the result."""
    return f".b3d{token}"


def output_paths(output_folder, name, keep_raw) -> list:
    """The longest form of every path in the output folder that a run
    opens: the result (and the journal of its GeoPackage), the hidden
    names of the delivery, the hidden staging folder and, with
    ``keep_raw``, the raw output of roofer."""
    out = os.path.abspath(str(output_folder))
    names = result_names(name)
    token = "0" * 8
    paths = [os.path.join(out, names["cityjson"]),
             os.path.join(out, names["geopackage"] + "-journal"),
             os.path.join(out, names["record"]),
             os.path.join(out, deliver_temporary(token, 9)),
             os.path.join(out, fallback_staging(token), LONGEST_STAGED_NAME)]
    if keep_raw:
        kept = os.path.join(out, f"{name}_roofer_raw")
        paths += [os.path.join(kept, "footprints.gpkg"),
                  os.path.join(kept, "out") + "x" * ROOFER_NAME_ROOM]
    return paths


def output_path_problem(output_folder, name, keep_raw, platform=None) -> str:
    """Why QGIS could not open the files of this run on Windows ('' when it
    can, always on Linux and macOS)."""
    if (platform or sys.platform) != "win32":
        return ""
    folder = os.path.abspath(str(output_folder))
    longest = max(len(path) for path in output_paths(folder, name, keep_raw))
    if longest <= WINDOWS_PATH_LIMIT:
        return ""
    room = WINDOWS_PATH_LIMIT - (longest - len(folder))
    advice = (f"Choose an output folder whose path has at most {room} characters, or give "
              "the point cloud a shorter file name" if room >= 3 else
              "Give the point cloud a shorter file name")
    if keep_raw:
        advice += ", or do not keep the raw output of roofer"
    return (f"The files of this run would have paths up to {longest} characters long: the "
            f"output folder has {len(folder)} characters and the names made from the point "
            f"cloud's name '{name}' add the rest. QGIS on Windows cannot open a path longer "
            f"than {WINDOWS_PATH_LIMIT} characters. {advice}. Nothing was written.")


def source_path_problem(text, platform=None) -> str:
    """Why QGIS cannot open the point cloud at ``text`` on Windows ('' when
    it can)."""
    if (platform or sys.platform) != "win32" or not text:
        return ""
    full = os.path.abspath(str(text))
    if len(full) <= WINDOWS_PATH_LIMIT:
        return ""
    return (f"The path of the point cloud is {len(full)} characters long, and QGIS on Windows "
            f"cannot open a path longer than {WINDOWS_PATH_LIMIT} characters. Move the file "
            "to a folder with a shorter path, or give it a shorter name.")


def extended_path(path) -> str:
    """``path`` in the form Windows opens at any length (\\\\?\\C:\\...), so
    that a folder can be removed whatever the length of the paths in it."""
    text = os.path.abspath(str(path))
    if sys.platform != "win32" or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


def _plain_path(text) -> str:
    text = str(text)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    return text[4:] if text.startswith("\\\\?\\") else text


# ---- Windows security, through ctypes --------------------------------------
class _Win:
    """The few Windows functions the work folder needs, loaded once."""
    _api = None

    @classmethod
    def api(cls):
        if cls._api is None:
            import ctypes
            import types
            from ctypes import wintypes as w
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
            pointer, out = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            dword_out = ctypes.POINTER(w.DWORD)
            time_out = ctypes.POINTER(ctypes.c_ulonglong)
            api = types.SimpleNamespace(ctypes=ctypes, w=w)

            def bind(library, name, result, *arguments):
                function = getattr(library, name)
                function.restype = result
                function.argtypes = list(arguments)
                setattr(api, name, function)

            bind(kernel32, "LocalFree", pointer, pointer)
            bind(kernel32, "CloseHandle", w.BOOL, w.HANDLE)
            bind(kernel32, "GetCurrentProcess", w.HANDLE)
            bind(kernel32, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
            bind(kernel32, "GetExitCodeProcess", w.BOOL, w.HANDLE, dword_out)
            bind(kernel32, "GetProcessTimes", w.BOOL, w.HANDLE, time_out, time_out,
                 time_out, time_out)
            bind(kernel32, "CreateDirectoryW", w.BOOL, w.LPCWSTR, pointer)
            bind(kernel32, "CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, pointer,
                 w.DWORD, w.DWORD, w.HANDLE)
            bind(kernel32, "SetFileInformationByHandle", w.BOOL, w.HANDLE, ctypes.c_int,
                 pointer, w.DWORD)
            bind(kernel32, "FindFirstFileNameW", w.HANDLE, w.LPCWSTR, w.DWORD, dword_out,
                 w.LPWSTR)
            bind(kernel32, "FindNextFileNameW", w.BOOL, w.HANDLE, dword_out, w.LPWSTR)
            bind(kernel32, "FindClose", w.BOOL, w.HANDLE)
            bind(kernel32, "GetVolumePathNameW", w.BOOL, w.LPCWSTR, w.LPWSTR, w.DWORD)
            bind(advapi32, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD,
                 ctypes.POINTER(w.HANDLE))
            bind(advapi32, "GetTokenInformation", w.BOOL, w.HANDLE, ctypes.c_int, pointer,
                 w.DWORD, dword_out)
            bind(advapi32, "ConvertSidToStringSidW", w.BOOL, pointer, out)
            bind(advapi32, "GetNamedSecurityInfoW", w.DWORD, w.LPCWSTR, ctypes.c_int, w.DWORD,
                 out, out, out, out, out)
            bind(advapi32, "ConvertStringSecurityDescriptorToSecurityDescriptorW", w.BOOL,
                 w.LPCWSTR, w.DWORD, out, ctypes.POINTER(w.ULONG))
            bind(advapi32, "ConvertSecurityDescriptorToStringSecurityDescriptorW", w.BOOL,
                 pointer, w.DWORD, w.DWORD, out, ctypes.POINTER(w.ULONG))
            api.invalid = ctypes.c_void_p(-1).value
            cls._api = api
        return cls._api

    @staticmethod
    def error(api, filename=None):
        code = api.ctypes.get_last_error()
        return OSError(None, api.ctypes.FormatError(code).strip(), filename, code)

    @classmethod
    def sid_text(cls, api, sid) -> str:
        text = api.ctypes.c_void_p()
        if not api.ConvertSidToStringSidW(sid, api.ctypes.byref(text)):
            raise cls.error(api)
        try:
            return api.ctypes.wstring_at(text.value)
        finally:
            api.LocalFree(text)


_USER_SID = []


def current_user_sid() -> str:
    """The SID of the user account this QGIS runs under (Windows)."""
    if not _USER_SID:
        api = _Win.api()
        ctypes = api.ctypes
        token = api.w.HANDLE()
        if not api.OpenProcessToken(api.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
            raise _Win.error(api)
        try:
            needed = api.w.DWORD()
            api.GetTokenInformation(token, 1, None, 0, ctypes.byref(needed))
            buffer = ctypes.create_string_buffer(max(needed.value, 64))
            if not api.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(needed)):
                raise _Win.error(api)
            sid = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
            _USER_SID.append(_Win.sid_text(api, sid))
        finally:
            api.CloseHandle(token)
    return _USER_SID[0]


def owner_sid(path) -> str:
    """The SID of the owner of ``path`` (Windows)."""
    api = _Win.api()
    ctypes = api.ctypes
    owner, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
    code = api.GetNamedSecurityInfoW(str(path), 1, 0x1, ctypes.byref(owner), None, None, None,
                                     ctypes.byref(descriptor))
    if code:
        raise OSError(None, ctypes.FormatError(code).strip(), str(path), code)
    try:
        return _Win.sid_text(api, owner)
    finally:
        api.LocalFree(descriptor)


def security_text(path) -> str:
    """Owner and access rules of ``path`` as SDDL text (Windows; for checks)."""
    api = _Win.api()
    ctypes = api.ctypes
    descriptor, text = ctypes.c_void_p(), ctypes.c_void_p()
    code = api.GetNamedSecurityInfoW(str(path), 1, 0x1 | 0x4, None, None, None, None,
                                     ctypes.byref(descriptor))
    if code:
        raise OSError(None, ctypes.FormatError(code).strip(), str(path), code)
    try:
        if not api.ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor, 1, 0x1 | 0x4, ctypes.byref(text), None):
            raise _Win.error(api, str(path))
        try:
            return ctypes.wstring_at(text.value)
        finally:
            api.LocalFree(text)
    finally:
        api.LocalFree(descriptor)


def make_private_folder(path) -> None:
    """Create the folder ``path`` that only this user account (with the
    system and the administrators) can open: on Windows its access rules
    are set when it is created and inherit nothing from the folder above.
    Raises FileExistsError when it exists."""
    if sys.platform != "win32":
        os.mkdir(path, 0o700)
        return
    api = _Win.api()
    ctypes = api.ctypes
    me = current_user_sid()
    rules = f"D:P(A;OICI;FA;;;{me})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
    descriptor = ctypes.c_void_p()
    if not api.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            rules, 1, ctypes.byref(descriptor), None):
        raise _Win.error(api, str(path))
    try:
        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("nLength", api.w.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                        ("bInheritHandle", api.w.BOOL)]

        attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor.value,
                                        False)
        if not api.CreateDirectoryW(str(path), ctypes.byref(attributes)):
            raise _Win.error(api, str(path))
    finally:
        api.LocalFree(descriptor)


def is_reparse_point(path) -> bool:
    """True for a symbolic link or a junction (a folder that leads elsewhere)."""
    try:
        status = os.lstat(path)
    except OSError:
        return False
    return (stat.S_ISLNK(status.st_mode)
            or bool(getattr(status, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT))


def foreign_owner(path, trusted=True) -> str:
    """'' when ``path`` belongs to this user account (or, with ``trusted``,
    to the system or the administrators), else why it does not."""
    if sys.platform != "win32":
        try:
            uid = os.lstat(path).st_uid
        except OSError as exc:
            return f"its owner cannot be read ({exc.strerror or exc})"
        return "" if uid == os.getuid() or (trusted and uid == 0) else \
            "it belongs to another user account"
    try:
        owner = owner_sid(path)
    except OSError as exc:
        return f"its owner cannot be read ({exc.strerror or exc})"
    if owner == current_user_sid() or (trusted and owner in _TRUSTED_OWNERS):
        return ""
    return "it belongs to another user account"


def user_key() -> str:
    """A short name for this user account, for the work roots outside the
    user profile (other accounts get their own)."""
    import hashlib
    if sys.platform == "win32":
        identity = current_user_sid()
    else:
        identity = str(os.getuid())
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]


def work_roots(environ=None, key=None) -> list:
    """Folders that may hold the work folder, best first, all of this user
    account and with short ASCII paths: %LOCALAPPDATA%\\LiDAR AI Classifier
    work, then (when that path has other characters or is too long) a folder
    of this account in ProgramData, then one in the temporary folder. Each
    work folder is made private to the account when it is created
    (make_private_folder). The work root is never inside %LOCALAPPDATA%\\LiDAR
    AI Classifier: that folder holds the licence, and its presence tells the
    licence code that an older licence file was already moved there."""
    import tempfile
    environ = os.environ if environ is None else environ
    key = key or user_key()
    roots = []
    local = environ.get("LOCALAPPDATA")
    if local and os.path.isabs(local):
        roots.append(Path(local) / f"{APP_FOLDER} work")
    for variable in ("ProgramData", "ALLUSERSPROFILE"):
        base = environ.get(variable)
        if base and os.path.isabs(base):
            roots.append(Path(base) / f"{APP_FOLDER} work {key}")
    roots.append(Path(tempfile.gettempdir()) / f"alc_work_{key}")
    return _usable_roots(roots)


def legacy_work_roots(environ=None) -> list:
    """Shared work roots of the release candidates of 1.4.0: only cleaned
    (this account's folders in them), never used for a new run."""
    import tempfile
    environ = os.environ if environ is None else environ
    roots = [Path(environ[variable]).joinpath(*WORK_ROOT_NAME)
             for variable in ("ProgramData", "ALLUSERSPROFILE", "PUBLIC")
             if environ.get(variable) and os.path.isabs(environ[variable])]
    roots.append(Path(tempfile.gettempdir()) / "alc_work")
    return _usable_roots(roots)


def _usable_roots(roots) -> list:
    usable, seen = [], set()
    for root in roots:
        key = os.path.normcase(str(root))
        if key in seen or not str(root).isascii() or len(str(root)) > WORK_ROOT_LENGTH:
            continue
        seen.add(key)
        usable.append(root)
    return usable


def prepare_work_root(root) -> str:
    """Make ``root`` ready for a new work folder: '' when it is, else why it
    cannot be used. A folder of the root that is a link elsewhere, or that
    another user account created, is refused: whoever owns a folder can
    change what is inside it."""
    root = Path(root)
    levels = [root.parent, root] if root.parent.name == APP_FOLDER else [root]
    for created in (False, True):
        for level in levels:
            if not os.path.lexists(level):
                continue
            if is_reparse_point(level) or not level.is_dir():
                return f"{level} is not a plain folder"
            why = foreign_owner(level)
            if why:
                return f"{level} already exists and {why}"
        if created or root.is_dir():
            return ""
        try:
            root.parent.mkdir(parents=True, exist_ok=True)
            make_private_folder(root)
        except FileExistsError:
            continue
        except OSError as exc:
            return f"{root}: {exc.strerror or exc}"
    return ""


def process_state(pid) -> tuple:
    """(running, start time or None) of the process ``pid``."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False, None
    if pid <= 0:
        return False, None
    if sys.platform == "win32":
        api = _Win.api()
        ctypes = api.ctypes
        handle = api.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5, None       # access denied: it exists
        try:
            code = api.w.DWORD()
            if api.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != 259:
                return False, None                          # 259: STILL_ACTIVE
            times = [ctypes.c_ulonglong() for _ in range(4)]
            if api.GetProcessTimes(handle, *[ctypes.byref(value) for value in times]):
                return True, int(times[0].value)
            return True, None
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, None
    except PermissionError:
        return True, None
    except OSError:
        return False, None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return True, int(fields[19])
    except (OSError, IndexError, ValueError):
        return True, None


def write_lock(folder) -> None:
    """Say in ``folder`` which process uses it (for stale_work_folders)."""
    _running, started = process_state(os.getpid())
    (Path(folder) / LOCK_NAME).write_text(json.dumps(
        {"pid": os.getpid(), "process_started": started, "started": time.time()}),
        encoding="utf-8")


def new_work_folder(root) -> Path:
    """A new private work folder in ``root`` (ready), with its lock."""
    for _attempt in range(8):
        folder = Path(root) / uuid.uuid4().hex[:8]
        try:
            make_private_folder(folder)
        except FileExistsError:
            continue
        except FileNotFoundError:           # an ending run removed the empty root
            problem = prepare_work_root(root)
            if problem:
                raise OSError(problem) from None
            continue
        try:
            write_lock(folder)
        except BaseException:
            remove_tree(folder, attempts=1)
            raise
        return folder
    raise OSError(f"no new folder could be created in {root}")


def _newest_change(folder) -> float:
    newest = os.stat(folder).st_mtime
    for base, _folders, files in os.walk(folder):
        for name in files:
            try:
                newest = max(newest, os.lstat(os.path.join(base, name)).st_mtime)
            except OSError:
                continue
    return newest


def work_folder_in_use(folder, now=None) -> bool:
    """True when a run may still use ``folder``: its lock names a process
    that runs (the same one: same start time), or, without a lock, it
    changed less than a day ago."""
    folder = Path(folder)
    try:
        data = json.loads((folder / LOCK_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = None
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("pid"), int):
        running, started = process_state(data["pid"])
        if not running:
            return False
        recorded = data.get("process_started")
        return recorded is None or started is None or int(recorded) == started
    try:
        newest = _newest_change(folder)
    except OSError:
        return True
    return (time.time() if now is None else now) - newest < STALE_WITHOUT_LOCK_S


def stale_work_folders(now=None) -> list:
    """This account's work folders that no run uses any more: left by a
    run that QGIS could not end (QGIS closed, stopped or crashed)."""
    found = []
    roots = [(root, True) for root in work_roots()] + \
        [(root, False) for root in legacy_work_roots()]
    seen = set()
    for root, own in roots:
        key = os.path.normcase(str(root))
        if key in seen or not root.is_dir() or is_reparse_point(root):
            continue
        seen.add(key)
        if own and foreign_owner(root):
            continue
        try:
            entries = list(os.scandir(root))
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            if (not _RUN_FOLDER.match(entry.name) or is_reparse_point(path)
                    or not entry.is_dir(follow_symlinks=False)):
                continue
            # A shared root of the release candidates holds folders of
            # other accounts too: only this account's are looked at.
            if foreign_owner(path, trusted=own) or work_folder_in_use(path, now):
                continue
            found.append(path)
    return found


def tree_size(folder) -> tuple:
    """(bytes in ``folder``, bytes that removing it frees): a hard link to a
    file kept elsewhere frees nothing."""
    total = freed = 0
    for base, _folders, files in os.walk(extended_path(folder)):
        for name in files:
            try:
                status = os.lstat(os.path.join(base, name))
            except OSError:
                continue
            total += status.st_size
            if status.st_nlink <= 1:
                freed += status.st_size
    return total, freed


def roofer_outputs(results) -> list:
    """The files roofer writes for a run in ``results`` (one CityJSONSeq per
    tile, named after its corner: 000123_004567.city.jsonl), and nothing
    else that may be there."""
    found = []
    try:
        entries = list(os.scandir(results))
    except OSError:
        return []
    for entry in entries:
        if (_ROOFER_OUTPUT.match(entry.name) and entry.is_file(follow_symlinks=False)
                and not is_reparse_point(entry.path)):
            found.append(Path(entry.path))
    return sorted(found)


def same_volume(first, second) -> bool:
    try:
        return os.stat(first).st_dev == os.stat(second).st_dev
    except OSError:
        return False


def link_or_copy(source, target) -> str:
    """``target`` made a hard link of ``source``, else a copy: 'link' or 'copy'."""
    try:
        os.link(source, target)
        return "link"
    except OSError:
        shutil.copyfile(source, target)
        return "copy"


def link_or_copy_tree(source, target) -> None:
    """The files of ``source`` under ``target``, as hard links or copies."""
    for folder, _subfolders, files in os.walk(source):
        destination = Path(target) / Path(folder).relative_to(source)
        destination.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            link_or_copy(Path(folder) / file_name, destination / file_name)


# ---- removing the work folder ----------------------------------------------
def _read_only(path) -> bool:
    try:
        status = os.lstat(path)
    except OSError:
        return False
    return bool(getattr(status, "st_file_attributes", 0) & _FILE_ATTRIBUTE_READONLY)


def _delete_ignoring_read_only(path) -> bool:
    """Delete the name ``path`` of a read-only file without changing the
    attribute (Windows 10 1809 and later). False when not possible."""
    if sys.platform != "win32":
        return False
    api = _Win.api()
    ctypes = api.ctypes
    # DELETE access, every sharing mode, the name itself (not a link's target).
    handle = api.CreateFileW(extended_path(path), 0x00010000, 0x7, None, 3,
                             0x02000000 | 0x00200000, None)
    if handle in (None, 0, api.invalid):
        return False
    try:
        # FILE_DISPOSITION_FLAG_DELETE | IGNORE_READONLY_ATTRIBUTE, with
        # POSIX_SEMANTICS when the file system has them.
        for flags in (0x1 | 0x10 | 0x2, 0x1 | 0x10):
            value = api.w.DWORD(flags)
            if api.SetFileInformationByHandle(handle, 21, ctypes.byref(value), 4):
                break
        else:
            return False
    finally:
        api.CloseHandle(handle)
    return not os.path.lexists(extended_path(path))


def _other_names(path) -> list:
    """The other names (hard links) of the file at ``path`` (Windows)."""
    api = _Win.api()
    ctypes = api.ctypes
    plain = _plain_path(os.path.abspath(str(path)))
    volume = ctypes.create_unicode_buffer(1024)
    if not api.GetVolumePathNameW(plain, volume, 1024):
        return []
    base = _plain_path(volume.value).rstrip("\\")
    size = api.w.DWORD(32768)
    name = ctypes.create_unicode_buffer(32768)
    handle = api.FindFirstFileNameW(extended_path(path), 0, ctypes.byref(size), name)
    if handle in (None, 0, api.invalid):
        return []
    names = []
    try:
        while True:
            names.append(base + name.value)
            size.value = 32768
            if not api.FindNextFileNameW(handle, ctypes.byref(size), name):
                break
    finally:
        api.FindClose(handle)
    own = os.path.normcase(plain)
    return [other for other in names if os.path.normcase(other) != own]


def _set_read_only(path) -> None:
    try:
        os.chmod(extended_path(path), stat.S_IREAD)
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def unlink_read_only(path) -> None:
    """Remove the name ``path`` of a read-only file. On Windows the
    attribute belongs to the file, not to the name: clearing it on a hard
    link to a point cloud would clear it on the point cloud too. The name
    is deleted without touching the attribute, or, where Windows cannot do
    that, the attribute is put back on every other name of the file."""
    if _delete_ignoring_read_only(path):
        return
    others = []
    if sys.platform == "win32" and os.lstat(path).st_nlink > 1:
        others = _other_names(path)
    os.chmod(path, stat.S_IWRITE)
    try:
        os.unlink(path)
    except OSError:
        _set_read_only(path)
        raise
    finally:
        for other in others:
            _set_read_only(other)


def _failure_reason(errors) -> str:
    """What stopped a removal, in words."""
    for error in errors:
        if getattr(error, "winerror", None) == 32:
            return "a program still holds a file in it"
    for error in errors:
        if getattr(error, "winerror", None) == 145:     # folder not empty: see the files
            continue
        name = Path(_plain_path(getattr(error, "filename", "") or "")).name
        what = getattr(error, "strerror", None) or str(error)
        return f"{what}: {name}" if name else what
    return "it is still there"


def remove_tree_reason(path, attempts=25, wait=0.2) -> str:
    """Remove ``path``: '' when it is gone, else why it is not. After a
    Cancel the stopped programs may hold their files for a moment, so it is
    tried again. Read-only files are removed without changing the files
    they are linked to, and paths of any length are reached."""
    target = extended_path(path)
    errors = []

    def failed(function, name, error):
        if (function in (os.unlink, os.remove) and isinstance(error, PermissionError)
                and _read_only(name)):
            try:
                unlink_read_only(name)
                return
            except OSError as again:
                error = again
        errors.append(error)

    for attempt in range(attempts):
        if not os.path.lexists(target):
            return ""
        errors.clear()
        if sys.version_info >= (3, 12):
            shutil.rmtree(target, onexc=failed)
        else:
            shutil.rmtree(target, onerror=lambda function, name, info:
                          failed(function, name, info[1]))
        if not os.path.lexists(target):
            return ""
        if attempt + 1 < attempts:
            time.sleep(wait)
    return _failure_reason(errors)


def remove_tree(path, attempts=25, wait=0.2) -> bool:
    """Remove ``path`` (see remove_tree_reason). True when it is gone."""
    return not remove_tree_reason(path, attempts, wait)


def copy_file(source, target, cancelled, block=16 * 1024 * 1024) -> None:
    """Copy ``source`` to ``target``, stopping when ``cancelled()`` says so."""
    with open(source, "rb") as reader, open(target, "wb") as writer:
        while True:
            if cancelled():
                raise QgsProcessingException("Cancelled.")
            data = reader.read(block)
            if not data:
                break
            writer.write(data)


def deliver(files, output_folder, cancelled) -> None:
    """Move the finished files into the output folder: ``files`` is a list of
    (staged file, final name), in the order they are moved (the run record
    last).

    Each file first reaches the output folder under a short hidden name (a
    rename on the same disk, else a copy that a Cancel stops) and takes
    its final name only when all of them are there; the hidden names are
    removed whatever happens. A result of an earlier run that is open in
    another program is said before anything is replaced."""
    output_folder = Path(output_folder)
    files = [(Path(staged), final) for staged, final in files]
    for staged, final in files:
        if not staged.is_file():
            raise QgsProcessingException(
                f"The writing of the result failed: {final} was not written.")
        if not replaceable(output_folder / final):
            raise QgsProcessingException(
                f"{final} is in use by another program (its layers may be loaded in "
                "QGIS) and cannot be replaced. Remove those layers or choose another output "
                "folder; nothing was changed.")
    token = uuid.uuid4().hex[:8]
    moved = []
    try:
        for position, (staged, _final) in enumerate(files):
            if cancelled():
                raise QgsProcessingException("Cancelled.")
            temporary = output_folder / deliver_temporary(token, position)
            moved.append(temporary)
            try:
                os.replace(staged, temporary)
            except OSError:
                copy_file(staged, temporary, cancelled)
        for (_staged, final), temporary in zip(files, moved):
            os.replace(temporary, output_folder / final)
    except OSError as exc:
        where = getattr(exc, "filename", None) or output_folder
        raise QgsProcessingException(
            f"The result could not be moved into the output folder ({exc.strerror or exc}: "
            f"{where}). Check that the output folder can be written to, then run the tool "
            "again.") from exc
    finally:
        for temporary in moved:
            try:
                temporary.unlink()
            except OSError:
                continue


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

    def _run_roofer(self, cmd, env, raw, feedback):
        """Run roofer to its end; its messages go to the log. Returns the
        seconds and its last messages."""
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
            code = run_tool(cmd, on_line, feedback.isCanceled, env=env, cwd=str(raw))
        except ToolCancelled:
            raise QgsProcessingException("Cancelled: roofer was stopped.") from None
        except FileNotFoundError as exc:
            raise QgsProcessingException(f"roofer could not be started ({exc}).") from exc
        if code != 0:
            raise QgsProcessingException(
                f"roofer stopped with exit code {code}:\n" + "\n".join(tail[-8:]))
        return round(time.monotonic() - started, 1), list(tail)

    def checkParameterValues(self, parameters, context):  # noqa: N802
        ok, message = super().checkParameterValues(parameters, context)
        if not ok:
            return ok, message
        problem = declared_crs_problem(self.parameterAsCrs(parameters, self.CRS, context))
        if problem:
            return False, problem
        return True, message

    def _work_folder(self, source_path, share, feedback):
        """A new work folder for roofer outside the output folder, private to
        this user account, with the point cloud (and roofer's data files when
        ``share`` is given) reachable by ASCII paths. Returns (folder, point
        cloud, data folder)."""
        size = source_path.stat().st_size
        refused = []
        for root in work_roots():
            problem = prepare_work_root(root)
            if problem:
                refused.append(problem)
                continue
            try:
                folder = new_work_folder(root)
            except OSError as exc:
                refused.append(f"{root}: {exc.strerror or exc}")
                continue
            try:
                cloud = source_path
                if not roofer_can_open(source_path):
                    suffix = ".laz" if source_path.name.lower().endswith(".laz") else ".las"
                    cloud = folder / f"cloud{suffix}"
                    try:
                        os.link(source_path, cloud)
                        feedback.pushInfo(f"roofer reads the point cloud through a hard link in "
                                          f"{folder} (the file is not copied).")
                    except OSError:
                        free = shutil.disk_usage(folder).free
                        if free < size + COPY_MARGIN:
                            needed = (size + COPY_MARGIN) / 1e9
                            refused.append(f"{root}: {free / 1e9:.1f} GB free, {needed:.1f} GB "
                                           "needed for a copy of the point cloud")
                            remove_tree(folder)
                            self._remove_work_root(folder)
                            continue
                        feedback.pushInfo(
                            f"The point cloud is on another disk than {root}: it is copied "
                            f"there for roofer ({size / 1e6:,.0f} MB). The copy is deleted "
                            "after the run.")
                        copy_file(source_path, cloud, feedback.isCanceled)
                data = None
                if share is not None:
                    data = folder / "share"
                    for part in ("proj", "gdal"):
                        if (share / part).is_dir():
                            link_or_copy_tree(share / part, data / part)
                return folder, cloud, data
            except BaseException:
                remove_tree(folder)
                self._remove_work_root(folder)
                raise
        detail = "; ".join(refused) or "no folder with an ASCII path was found"
        raise QgsProcessingException(
            "roofer cannot open the paths of this run, and no work folder could be prepared "
            f"for it ({detail}). Move the point cloud and choose an output folder whose paths "
            "have only ASCII characters (A to Z, digits, no accents) and are shorter, or free "
            "some disk space.")

    @staticmethod
    def _keep_raw(raw, kept_raw, feedback):
        """The raw output of roofer (and the footprints it read) kept in the
        output folder when it ran in a work folder of its own."""
        if raw == kept_raw:
            return
        try:
            kept_raw.mkdir(parents=True, exist_ok=True)
            if (raw / "footprints.gpkg").is_file():
                shutil.copyfile(raw / "footprints.gpkg", kept_raw / "footprints.gpkg")
            (kept_raw / "out").mkdir(exist_ok=True)
            for path in roofer_outputs(raw / "out"):
                shutil.copyfile(path, kept_raw / "out" / path.name)
        except OSError as exc:
            remove_tree(kept_raw)
            feedback.pushWarning(
                f"The raw output of roofer could not be kept in {kept_raw} ({exc}). The "
                "result itself is complete.")

    @staticmethod
    def _remove_work_root(folder):
        """Remove the work root of ``folder`` when it is empty (another run
        may be using it; a new run creates it again)."""
        root = Path(folder).parent
        key = os.path.normcase(str(root))
        legacy = {os.path.normcase(str(path)) for path in legacy_work_roots()}
        if key not in legacy and key not in {os.path.normcase(str(path))
                                             for path in work_roots()}:
            return
        try:
            root.rmdir()
        except OSError:
            return
        if key in legacy and root.parent.name == APP_FOLDER:
            try:
                root.parent.rmdir()         # ProgramData\LiDAR AI Classifier of 1.4.0 candidates
            except OSError:
                pass

    @staticmethod
    def _remove_stale_work_folders(feedback):
        """Remove the work folders that earlier runs of this account left
        (QGIS closed, stopped or crashed during a run), and say so."""
        try:
            stale = stale_work_folders()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
            return
        removed, freed, linked, places = 0, 0, 0, []
        for folder in stale:
            total, unique = tree_size(folder)
            reason = remove_tree_reason(folder, attempts=1)
            if reason:
                feedback.pushWarning(
                    f"A work folder left by an earlier run, {folder} ({total / 1e6:,.0f} MB), "
                    f"could not be removed ({reason}). Delete it once no program uses it.")
                continue
            removed += 1
            freed += unique
            linked += total - unique
            if str(folder.parent) not in places:
                places.append(str(folder.parent))
            Buildings3DAlgorithm._remove_work_root(folder)
        if removed:
            text = (f"Removed {removed} work folder(s) left in {', '.join(places)} by earlier "
                    "runs of this tool that did not end (QGIS was closed or stopped during the "
                    f"run): {freed / 1e6:,.0f} MB freed.")
            if linked:
                text += (" They also held links to point clouds of yours, which are kept "
                         "unchanged.")
            feedback.pushInfo(text)

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from ..utils import roofer_program, tools_env

        problem = declared_crs_problem(self.parameterAsCrs(parameters, self.CRS, context))
        if problem:
            raise QgsProcessingException(problem)
        # QGIS on Windows cannot open a path longer than 259 characters: the
        # paths that come from the user's choices are checked before anything.
        given = (self.parameterAsFile(parameters, self.INPUT, context)
                 or self.parameterAsString(parameters, self.INPUT, context))
        problem = source_path_problem((given or "").split("|")[0])
        if problem:
            raise QgsProcessingException(problem)
        source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
        output_folder = Path(self.parameterAsString(parameters, self.OUTPUT, context))
        name = source_path.name
        for ending in (".copc.laz", ".laz", ".las"):
            if name.lower().endswith(ending):
                name = name[: -len(ending)]
                break
        keep_raw = self.parameterAsBoolean(parameters, self.KEEP_RAW, context)
        problem = output_path_problem(output_folder, name, keep_raw)
        if problem:
            raise QgsProcessingException(problem)
        output_folder.mkdir(parents=True, exist_ok=True)
        final_names = result_names(name)
        record = output_folder / final_names["record"]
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
        self._remove_stale_work_folders(feedback)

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
        kept_raw = output_folder / f"{name}_roofer_raw"
        if kept_raw.exists():
            if not record.exists() and any(kept_raw.iterdir()):
                raise QgsProcessingException(
                    f"The output folder already holds {kept_raw.name}, which this tool did not "
                    "write. Choose another output folder.")
            remove_tree(kept_raw)
        # ---- where roofer works: the output folder, or a work folder of its own
        share = Path(program).resolve().parent.parent / "share"
        reasons = work_folder_reasons(source_path, output_folder, name,
                                      share if share.is_dir() else None)
        program_env = roofer_program.program_environment(program)
        cloud_for_roofer = source_path
        if reasons:
            raw, cloud_for_roofer, data = self._work_folder(
                source_path, share if not str(share).isascii() else None, feedback)
            if data is not None:
                if (data / "gdal").is_dir():
                    program_env["GDAL_DATA"] = str(data / "gdal")
                if (data / "proj").is_dir():
                    program_env["PROJ_DATA"] = program_env["PROJ_LIB"] = str(data / "proj")
            feedback.pushInfo(
                "roofer on Windows opens only paths of ASCII characters up to "
                f"{WINDOWS_PATH_LIMIT} characters long, and " + "; ".join(reasons) + ". It "
                f"works in {raw} and the finished files are moved into the output folder.")
        else:
            raw = kept_raw
            raw.mkdir(parents=True, exist_ok=True)
        staging = raw / STAGING_NAME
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
                "srs": roofer_srs(cloud_crs) if origin == "CRS parameter" else "",
            }
            results = raw / "out"
            results.mkdir(exist_ok=True)
            cmd = roofer_command(program, cloud_for_roofer, footprints, results, lods, jobs,
                                 options)
            feedback.pushInfo(f"Running roofer ({lod_label}, {jobs} jobs) on "
                              f"{prepared['written']:,} footprints...")
            seconds, tail = self._run_roofer(cmd, program_env, raw, feedback)
            feedback.pushInfo(f"roofer finished in {seconds:.0f} s.")
            # Only the files roofer writes for a run are read.
            written = roofer_outputs(results)
            if not written:
                raise QgsProcessingException(
                    "roofer ended without error but wrote no building model. Its last "
                    "messages:\n" + ("\n".join(tail[-8:]) or "(none)"))
            feedback.setProgress(82)

            # ---- delivery: written in the staging folder, then moved
            if not same_volume(raw, output_folder):
                needed = 4 * sum(path.stat().st_size for path in written) + 64 * 1024 * 1024
                if shutil.disk_usage(raw).free < needed:
                    staging = output_folder / fallback_staging(uuid.uuid4().hex[:8])
                    feedback.pushInfo(
                        f"The disk of {raw} has too little free space for the result: it is "
                        "written in a hidden folder of the output folder instead.")
            staging.mkdir()
            staged = {key: staging / value for key, value in STAGED_NAMES.items()}
            outcome = self._tool(python, "finish", {
                "inputs": [str(path) for path in written],
                "files": {key: str(path) for key, path in staged.items()},
                "final_names": final_names, "final_dir": str(output_folder),
                "raw": str(results), "out_dir": str(staging), "name": name, "id_field": "bid",
                "crs_wkt": wkt, "epsg": None,
                "source": source_path.name, "lods": " + ".join(lods), "roofer": version,
                "seconds": seconds,
                "parameters": {key: value for key, value in options.items() if key != "srs"}},
                raw, feedback, "The writing of the result")
            feedback.setProgress(92)
            deliver([(staged[key], final_names[key])
                     for key in ("cityjson", "geopackage", "record")],
                    output_folder, feedback.isCanceled)
            finished = True
            if keep_raw:
                self._keep_raw(raw, kept_raw, feedback)
        finally:
            leftovers = [staging]
            if raw != kept_raw or not (keep_raw and finished):
                leftovers.append(raw)
            for folder in leftovers:
                reason = remove_tree_reason(folder)
                if reason:
                    feedback.pushWarning(
                        f"The temporary folder {folder} could not be removed ({reason}). "
                        "Delete it once the run is over.")
            if raw != kept_raw:
                self._remove_work_root(raw)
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
