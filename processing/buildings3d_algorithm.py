"""Processing algorithm: 3D building models (LoD2) from a point cloud.

``aeriallidar:buildings3d`` reconstructs a 3D model of each building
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
     reprojected to it, the points are never moved; a point cloud in feet
     is modelled in metres and the result is delivered in its own units
     (see "Units" below);
  4. every building gets a review flag with its reason, and buildings
     without a model are kept in the result and counted; so is a building
     whose model is incomplete or that roofer returned without an outline:
     one odd building never costs the run;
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
macOS, roofer works in a hidden folder of the run in the output folder
(``.b3d`` and eight characters), removed at the end like the other.

Units. roofer's settings are in metres and it reads no unit from a file: a
point cloud with heights in feet would give buildings 3.28 times too high.
The unit of the horizontal coordinates comes from the CRS, the unit of the
heights from its vertical CRS or third axis (when it declares none: the
metre for a CRS in metres, the horizontal unit otherwise, and the log says
so). When either is not the metre, roofer runs on a metric twin of the
inputs in the private work folder: a copy of the point cloud whose header
alone is changed (scale factors, offsets and extent multiplied by the
length of the unit; the point records are the same bytes, so nothing is
rounded), and footprints scaled alike. The twin and the footprints carry no
CRS, because the records of the file would state the wrong unit for them;
roofer needs none. The result is then brought back to the units of the
file, exactly (the integer vertices of the CityJSON are kept and its
transform divided by the same lengths), and gets the CRS of the file.
Positions and elevations are delivered in the units of the file; measures
(height, area, volume, RMSE, density, slope) in metres, square metres,
cubic metres, points per square metre and degrees. A unit that is declared
but whose length is not known is refused. A vertical CRS whose axis points
down (a depth, as EPSG:5715) is read from the same records: the twin then
reads -Z (its z scale factor and offset change sign, the records are the
same bytes), roofer models heights pointing up, and the delivery goes back
to depths, like the Z of the file (see tools/buildings3d.py, to_file_units).

The output folder changes only at the very end, and as a whole: the three
files of the result, and the raw output of roofer when it is kept
(``<name>_roofer_raw``), replace those of an earlier run together. The
earlier ones are first set aside under hidden names and put back, all of
them, if anything fails; a run that is cancelled or fails before that
leaves the earlier result, its kept raw output included, as it was.

QGIS on Windows is not long path aware: it cannot open a path longer
than 259 characters. The delivery is therefore written under short fixed
names in a staging folder of the run, and the finished files are moved
into the output folder by the QGIS side under their final names; a run
whose final names would be too long is refused before anything is
written. The work folder is removed at the end, also after a failure or
a Cancel; one left by a run that QGIS could not end (QGIS closed or
stopped) is removed at the start of the next run, which says so.
"""
import contextlib
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import struct
import sys
import time
import uuid
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsFeatureRequest,
    QgsFillSymbol,
    QgsProjUtils,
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
    QgsUnitTypes,
    QgsVectorLayer,
)

from ..core import roofer_config
from .polygon_class_algorithm import (
    _FILE, _FLAG_ADVANCED, _METERS, _NUMBER_DOUBLE, _NUMBER_INTEGER, _POLYGON_GEOMETRY,
)
from .tool_common import (
    POINT_CLOUD_FILTER, TOOLS_DIR, being_edited, force_layer_name, full_path, las_info, open_sqlite,
    point_cloud_crs, point_cloud_file, prepare_tools, tool_output_lock,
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
    """False when ``path`` exists and cannot be replaced now (open in a program, or, on every
    system, a GeoPackage that is being edited)."""
    path = Path(path)
    if not path.exists():
        return True
    if being_edited(path):
        return False
    try:
        os.rename(path, path)
    except OSError:
        return False
    return True


def roofer_srs(crs) -> str:
    """The value of roofer's --srs for ``crs``: its authority code, or ''.

    roofer (1.0.0 and 1.1.0) takes a CRS only as an authority code PROJ knows (EPSG,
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


# ---- the unit of the heights -----------------------------------------------
# roofer's settings (plane tolerance, point density...) are in metres and it
# reads no unit: heights in feet would give buildings 3.28 times too high.
# The units of a point cloud are read here, from the CRS records of its
# header (no tools environment is needed for that); a file that is not in
# metres is given to roofer as a metric twin (see the module docstring).
_WKT_PIECE = re.compile(r'\s*("(?:[^"]|"")*"|[\[\](),]|[^\[\](),"]+)')
_VERTICAL_NODES = ("VERT_CS", "VERTCS", "VERTCRS", "VERTICALCRS")
_UNIT_NODES = ("UNIT", "LENGTHUNIT")
# Parts of a CRS definition that describe another CRS than the one the
# coordinates are in.
_OTHER_CRS_NODES = ("TARGETCRS", "ABRIDGEDTRANSFORMATION", "GEOIDMODEL", "BASEVERTCRS",
                    "DERIVINGCONVERSION", "CONVERSION")
# EPSG codes of units of length a GeoTIFF key may name, for a QGIS whose
# PROJ database cannot be found (every other code is read from that database).
_UNIT_CODES = {9001: ("metre", 1.0), 9002: ("foot", 0.3048),
               9003: ("US survey foot", 1200.0 / 3937.0)}
_PROJ_UNITS = {}            # {EPSG code: (name, kind, size) or None}, as read
_PROJ_DATABASE = []         # [path or None] once looked for
_METRE_NAMES = ("metre", "meter", "metres", "meters", "m")
_HORIZONTAL_NODES = ("PROJCRS", "PROJECTEDCRS", "PROJCS", "ENGCRS", "ENGINEERINGCRS", "LOCAL_CS")
_EXACT_LENGTHS = (1.0, 0.3048, 1200.0 / 3937.0)     # metre, foot, US survey foot
_TWIN_RECORD_USER = b"unit twin no crs"             # 16 bytes: a record no reader takes for a CRS
_HIDDEN_RECORD_USERS = (b"LASF_Projection", b"copc")
_PROJECTION_USER = b"LASF_Projection"
_WKT_RECORD, _GEOKEY_RECORD = 2112, 34735
_LARGEST_CRS_RECORD = 16 * 1024 * 1024


class _Word(str):
    """A WKT word outside quotes (a keyword, a number, an axis direction)."""


def parse_wkt(text):
    """A CRS in WKT (version 1 or 2, square or round brackets) as nested
    lists [KEYWORD, argument...]; a quoted text is a str, a word outside
    quotes a _Word, a KEYWORD[...] a list. None when ``text`` is not WKT."""
    top = []
    stack = [top]
    for piece in _WKT_PIECE.findall(text or ""):
        if piece in ("[", "("):
            if not stack[-1] or not isinstance(stack[-1][-1], _Word):
                return None
            node = [stack[-1].pop().upper()]
            stack[-1].append(node)
            stack.append(node)
        elif piece in ("]", ")"):
            if len(stack) == 1:
                return None
            stack.pop()
        elif piece.startswith('"'):
            stack[-1].append(piece[1:-1].replace('""', '"'))
        elif piece.strip(", "):
            stack[-1].append(_Word(piece.strip()))
    if len(stack) != 1 or not top or not all(isinstance(item, list) for item in top):
        return None
    # The Esri spelling writes a compound CRS as two definitions in a row.
    return top[0] if len(top) == 1 else ["", *top]


def _nodes(node, keywords) -> list:
    return [item for item in node[1:] if isinstance(item, list) and item[0] in keywords]


def _name(node) -> str:
    return next((item for item in node[1:]
                 if isinstance(item, str) and not isinstance(item, _Word)), "")


def _length_unit(node):
    """(name, metres per unit or None) of the unit written directly in ``node``."""
    for unit in _nodes(node, _UNIT_NODES):
        metres = None
        for item in unit[1:]:
            if isinstance(item, _Word):
                try:
                    metres = float(item)
                except ValueError:
                    continue
                break
        if metres is not None and not (metres > 0 and metres < float("inf")):
            metres = None
        return _name(unit), metres
    return None


def _walk(node):
    """``node`` and the nodes below it, in the order of the text, without
    the parts that describe another CRS."""
    yield node
    for item in node[1:]:
        if isinstance(item, list) and item[0] not in _OTHER_CRS_NODES:
            yield from _walk(item)


def _points_down(node) -> bool:
    """True when the vertical CRS ``node`` measures depth: its axis points
    down (WKT 1 and 2: AXIS["Depth",DOWN]; the Esri spelling:
    PARAMETER["Direction",-1])."""
    for axis in _nodes(node, ("AXIS",)):
        direction = [str(item).lower() for item in axis[1:] if isinstance(item, _Word)]
        if "down" in direction:
            return True
        if "up" in direction:
            return False
    for parameter in _nodes(node, ("PARAMETER",)):
        if _name(parameter).strip().lower() != "direction":
            continue
        for item in parameter[1:]:
            if isinstance(item, _Word):
                try:
                    return float(item) < 0
                except ValueError:
                    break
    return False


def wkt_vertical_unit(text):
    """(unit name, metres per unit or None, name of what declares it, True
    when the axis points down) of the heights of the CRS ``text`` (WKT): the
    unit and direction of its vertical CRS, else of the vertical axis of a
    CRS with three axes. A vertical axis pointing down (a depth, as EPSG:5715
    "MSL depth") gives Z values that grow downwards: the heights are -Z.
    None when the CRS says nothing about heights or is not readable."""
    tree = parse_wkt(text)
    if tree is None:
        return None
    for node in _walk(tree):
        if node[0] not in _VERTICAL_NODES:
            continue
        for holder in _nodes(node, ("AXIS",)) + [node]:
            unit = _length_unit(holder)
            if unit is not None:
                return unit[0], unit[1], f"vertical CRS '{_name(node)}'", _points_down(node)
    for node in _walk(tree):
        systems = _nodes(node, ("CS",))
        if not systems or "3" not in [str(item) for item in systems[0][1:]]:
            continue
        for axis in _nodes(node, ("AXIS",)):
            direction = [str(item).lower() for item in axis[1:] if isinstance(item, _Word)]
            if "up" in direction or "down" in direction:
                unit = _length_unit(axis) or _length_unit(node)
                if unit is not None:
                    return (unit[0], unit[1], f"third axis of the CRS '{_name(node)}'",
                            "down" in direction)
    return None


def vertical_points_down(unit) -> bool:
    """True when the heights declared as ``unit`` (see declared_vertical_unit)
    are on a vertical axis pointing down."""
    return bool(unit is not None and len(unit) > 3 and unit[3])


def wkt_horizontal_unit(text):
    """(unit name, metres per unit or None) of the horizontal coordinates of
    the projected CRS ``text`` (WKT), or None."""
    tree = parse_wkt(text)
    if tree is None:
        return None
    for node in _walk(tree):
        if node[0] not in _HORIZONTAL_NODES:
            continue
        for axis in _nodes(node, ("AXIS",)):
            direction = [str(item).lower() for item in axis[1:] if isinstance(item, _Word)]
            if "up" not in direction and "down" not in direction:
                unit = _length_unit(axis) or _length_unit(node)
                if unit is not None:
                    return unit
        unit = _length_unit(node)
        if unit is not None:
            return unit
    return None


def unit_metres(unit):
    """The length in metres of a unit (name, metres per unit or None, ...):
    its number, the exact value of the foot and the US survey foot when the
    number is one of them to twelve digits, 1 for a metre known by name
    alone, None when the length is not known."""
    if unit[1] is None:
        return 1.0 if str(unit[0]).strip().lower() in _METRE_NAMES else None
    metres = float(unit[1])
    for exact in _EXACT_LENGTHS:
        if abs(metres - exact) <= 1e-12 * exact:
            return exact
    return metres


def is_metre(unit) -> bool:
    """True when the unit (name, metres per unit or None, ...) is the metre."""
    return unit_metres(unit) == 1.0


def proj_database():
    """The database of PROJ (proj.db) this QGIS reads its CRS and units
    from, or None: in the folders PROJ searches, then in those the
    environment names."""
    if not _PROJ_DATABASE:
        folders = []
        try:
            folders += [str(folder) for folder in QgsProjUtils.searchPaths()]
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        for variable in ("PROJ_DATA", "PROJ_LIB"):
            folders += [folder for folder in os.environ.get(variable, "").split(os.pathsep)
                        if folder]
        found = None
        for folder in folders:
            candidate = Path(folder) / "proj.db"
            try:
                if candidate.is_file():
                    found = candidate
                    break
            except OSError:
                continue
        _PROJ_DATABASE.append(found)
    return _PROJ_DATABASE[0]


def epsg_unit(code):
    """(name, kind, size) of the unit of measure with the EPSG code ``code``
    in PROJ's database: kind is 'length', 'angle', 'scale'..., size the
    length in metres of a unit of length. None when the code is not there.
    Raises LookupError when the database cannot be found or read."""
    code = int(code)
    if code not in _PROJ_UNITS:
        database = proj_database()
        if database is None:
            raise LookupError("PROJ's database was not found")
        try:
            connection = open_sqlite(database)
            try:
                row = connection.execute(
                    "SELECT name, type, conv_factor FROM unit_of_measure "
                    "WHERE auth_name = 'EPSG' AND code = ?", (code,)).fetchone()
            finally:
                connection.close()
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise LookupError(f"PROJ's database could not be read ({exc})") from exc
        _PROJ_UNITS[code] = None if row is None else (
            str(row[0]), str(row[1]), None if row[2] is None else float(row[2]))
    return _PROJ_UNITS[code]


def length_unit_of_code(code) -> tuple:
    """(unit name, metres per unit or None) of the EPSG unit code a GeoTIFF
    key names: any unit of length of PROJ's database (foot, Clarke's foot,
    kilometre...); the metre, the foot and the US survey foot when that
    database is not found. The length is None, and the name says why, for a
    code that is not a unit of length there or that is not known."""
    code = int(code)
    try:
        known = epsg_unit(code)
    except LookupError:
        return _UNIT_CODES.get(code, (f"unit EPSG:{code}", None))
    if known is None:
        return f"unit EPSG:{code}", None
    name, kind, size = known
    if kind != "length" or size is None or not 0 < size < float("inf"):
        return f"{name} (EPSG:{code}, a unit of {kind}, not of length)", None
    return name, size


def las_crs_records(path) -> tuple:
    """(WKT text or None, {GeoTIFF key: value}) of the CRS records in the
    header of the LAS / LAZ file ``path``, read from its bytes: the records
    after the header and, in LAS 1.4, those after the points. Raises
    ValueError when the file is not a LAS file, OSError when unreadable."""
    wkt, keys = None, {}

    def take(user, record, data):
        nonlocal wkt
        if user.split(b"\x00")[0].strip() != _PROJECTION_USER:
            return
        if record == _WKT_RECORD:
            text = data.decode("utf-8", errors="ignore").strip("\x00 \r\n\t")
            if text:
                wkt = text
        elif record == _GEOKEY_RECORD and not keys and len(data) >= 8:
            count = min(struct.unpack_from("<H", data, 6)[0], (len(data) - 8) // 8)
            for position in range(count):
                key, location, _count, value = struct.unpack_from("<4H", data, 8 + 8 * position)
                if location == 0:
                    keys[int(key)] = int(value)

    with open(path, "rb") as stream:
        head = stream.read(375)
        if len(head) < 227 or head[:4] != b"LASF":
            raise ValueError("not a LAS file")
        version = (head[24], head[25])
        header_size = struct.unpack_from("<H", head, 94)[0]
        records = struct.unpack_from("<I", head, 100)[0]
        stream.seek(header_size)
        for _number in range(records):
            entry = stream.read(54)
            if len(entry) < 54:
                break
            record, length = struct.unpack_from("<HH", entry, 18)
            if record in (_WKT_RECORD, _GEOKEY_RECORD):
                take(entry[2:18], record, stream.read(length))
            else:
                stream.seek(length, os.SEEK_CUR)
        if version >= (1, 4) and header_size >= 247 and len(head) >= 247:
            start, records = struct.unpack_from("<QI", head, 235)
            if start and records:
                stream.seek(start)
                for _number in range(records):
                    entry = stream.read(60)
                    if len(entry) < 60:
                        break
                    record = struct.unpack_from("<H", entry, 18)[0]
                    length = struct.unpack_from("<Q", entry, 20)[0]
                    if record in (_WKT_RECORD, _GEOKEY_RECORD) and length <= _LARGEST_CRS_RECORD:
                        take(entry[2:18], record, stream.read(length))
                    else:
                        stream.seek(length, os.SEEK_CUR)
    return wkt, keys


def _wkt2(crs) -> str:
    """``crs`` as WKT 2 (2019), which keeps a vertical CRS and the unit of
    every axis."""
    try:
        variant = Qgis.CrsWktVariant.Wkt2_2019
    except AttributeError:               # QGIS before 3.36
        variant = QgsCoordinateReferenceSystem.WKT2_2019
    return crs.toWkt(variant)


def crs_vertical_unit(crs):
    """The unit of the heights of a QGIS CRS (see wkt_vertical_unit), or None."""
    if crs is None or not crs.isValid():
        return None
    return wkt_vertical_unit(_wkt2(crs))


def declared_vertical_unit(wkt, keys, declared=None):
    """(unit name, metres per unit or None, where it is declared, True when
    the vertical axis points down) of the
    heights of a point cloud whose header holds the CRS records ``wkt`` and
    ``keys`` (see las_crs_records), or None when nothing says in which unit
    the heights are. ``declared`` (the CRS parameter) counts only for a file
    without any CRS record. When several records speak, the first of this
    order is believed: the WKT record as PROJ reads it, the same record read
    as text (a QGIS that keeps only the horizontal part), the vertical unit
    key, the vertical CRS key."""
    found = []
    if wkt:
        unit = crs_vertical_unit(QgsCoordinateReferenceSystem.fromWkt(wkt))
        if unit is not None:
            found.append((unit[0], unit[1], f"{unit[2]} in the CRS of the file", unit[3]))
        unit = wkt_vertical_unit(wkt)
        if unit is not None:
            found.append((unit[0], unit[1], f"{unit[2]} in the CRS of the file", unit[3]))
    code = keys.get(4099)                   # VerticalUnitsGeoKey
    vertical_code = keys.get(4096)          # VerticalCSTypeGeoKey: an EPSG vertical CRS
    by_code = None
    if vertical_code not in (None, 0, 32767):
        by_code = crs_vertical_unit(QgsCoordinateReferenceSystem(f"EPSG:{int(vertical_code)}"))
    if code not in (None, 0, 32767):
        name, metres = length_unit_of_code(code)
        # A unit key says nothing of the direction: the vertical CRS key does.
        found.append((name, metres, "vertical unit key in the header of the file",
                      vertical_points_down(by_code)))
    if by_code is not None:
        found.append((by_code[0], by_code[1],
                      f"{by_code[2]} (EPSG:{int(vertical_code)}) in the header of the file",
                      by_code[3]))
    if not wkt and not keys and declared is not None and declared.isValid():
        unit = crs_vertical_unit(declared)
        if unit is not None:
            found.append((unit[0], unit[1], f"{unit[2]} given in the CRS parameter", unit[3]))
    return found[0] if found else None


def vertical_unit_problem(unit) -> str:
    """Why a point cloud that declares its heights in ``unit`` cannot be
    modelled: '' unless the length of the unit is not known."""
    if unit is None or unit_metres(unit) is not None:
        return ""
    name, _metres, where = unit[:3]
    return (f"The point cloud gives the unit of its heights as '{name}' ({where}), and the "
            "length of that unit in metres is not known to this tool, so the heights cannot "
            "be converted safely. Write into the file a vertical CRS whose unit is a unit of "
            "length (metre, foot, US survey foot...), or remove the wrong record, then run "
            "the tool again. Nothing was written.")


def horizontal_unit(crs):
    """(unit name, metres per unit or None) of the horizontal coordinates of
    the projected CRS ``crs``: from its definition, else from what QGIS
    knows of its unit."""
    unit = wkt_horizontal_unit(_wkt2(crs))
    if unit is not None and unit_metres(unit) is not None:
        return unit[0], unit_metres(unit)
    kind = crs.mapUnits()
    name = QgsUnitTypes.toString(kind) or (unit[0] if unit else "unknown unit")
    try:
        unknown = Qgis.DistanceUnit.Unknown
    except AttributeError:               # QGIS before 3.30
        unknown = QgsUnitTypes.DistanceUnknownUnit
    if kind == unknown:
        return name, None
    metres = float(QgsUnitTypes.fromUnitToUnitFactor(kind, _METERS))
    return name, unit_metres((name, metres)) if metres > 0 else None


def cloud_units(crs, vertical) -> dict:
    """The units of a point cloud in the projected CRS ``crs`` whose header
    declares the heights in ``vertical`` (see declared_vertical_unit; None:
    nothing declared). ``fx`` and ``fz`` are the lengths in metres of the
    horizontal unit and of the unit of the heights. Heights without a
    declared unit are in metres when the CRS is in metres, else in the
    horizontal unit of the CRS. ``down`` is True when the vertical axis
    points down (a depth): the heights are then -Z, and ``sz`` (the signed
    factor that turns Z into a height in metres) is -fz; roofer runs on a
    copy whose heights point up, and the result goes back to the file's
    convention. Raises QgsProcessingException when a unit has no known
    length."""
    name, fx = horizontal_unit(crs)
    if fx is None:
        raise QgsProcessingException(
            f"The point cloud is in {crs.authid() or crs.description()}, whose unit of "
            f"length ('{name}') has no length in metres known to this tool, so the "
            "coordinates cannot be converted safely. Reproject the file to a CRS in metres "
            "first (Processing > Point cloud data management > Reproject).")
    problem = vertical_unit_problem(vertical)
    if problem:
        raise QgsProcessingException(problem)
    if vertical is None:
        fz, vertical_name = fx, name
        origin = ("not declared by the point cloud (no vertical CRS, no vertical unit): "
                  + ("taken as metres" if fx == 1.0 else
                     "taken as the unit of the horizontal coordinates"))
    else:
        fz, vertical_name = unit_metres(vertical), vertical[0]
        origin = f"from the {vertical[2]}"
    down = vertical_points_down(vertical)
    if down:
        origin += "; its axis points down (Z is a depth), so the heights are -Z"
    return {"fx": fx, "fz": fz, "down": down, "sz": -fz if down else fz, "horizontal": name,
            "vertical": vertical_name, "vertical_declared": vertical is not None,
            "vertical_from": origin, "metric": fx == 1.0 and fz == 1.0 and not down}


def units_text(units) -> str:
    """The units of a point cloud in one sentence part, for the log."""
    def length(name, metres):
        return name if metres == 1.0 else f"{name} of {metres:.10g} m"
    return (f"horizontal unit: {length(units['horizontal'], units['fx'])}; unit of the "
            f"heights: {length(units['vertical'], units['fz'])}, {units['vertical_from']}")


def patch_las_units(path, fx, fz) -> None:
    """Make the LAS / LAZ file ``path`` (a private copy) metric by its header
    alone: the scale factors, the offsets and the extent are multiplied by
    the length of the unit (``fx`` for x and y, ``fz`` for z). The point
    records hold integers that the reader multiplies by the scale factors,
    and are not touched: every coordinate of the copy is the coordinate of
    the original times the length of its unit, with no rounding. In a LAZ
    file the header is not compressed, so the same change applies.

    The CRS records of the copy would now state the wrong unit (and the
    octree records of a COPC file the old extent): their user id is
    overwritten, in the records after the header and after the points, so
    that a reader which finds a record by its user id (PDAL, laspy, QGIS)
    does not take them for what they were: for these the copy has no CRS and
    reads as a plain LAS / LAZ file. roofer (1.0.0 and 1.1.0) finds a WKT
    record by its record number alone and still reads this one; it
    transforms nothing with it, and runs with the WKT in feet and in metres
    gave the same model.

    ``fz`` is signed: for a point cloud whose vertical axis points down (a
    depth), it is minus the length of the unit, so that the copy reads
    heights pointing up (the scale factor and offset of z change sign, and
    the largest and smallest z of the extent change places). The records
    are still the same bytes: the heights of the copy are exactly -Z times
    the length of the unit. roofer (1.1.0) and laspy read such a header."""
    if not (fx > 0 and fz != 0 and abs(fz) < float("inf")):
        raise ValueError(f"invalid unit lengths for a metric copy: {fx!r}, {fz!r}")
    with open(path, "r+b") as stream:
        head = stream.read(375)
        if len(head) < 227 or head[:4] != b"LASF":
            raise ValueError("not a LAS file")
        values = struct.unpack_from("<12d", head, 131)
        by_axis = (fx, fx, fz)
        # scale x y z, offset x y z, then max x, min x, max y, min y, max z, min z
        changed = [values[axis] * by_axis[axis] for axis in range(3)]
        changed += [values[3 + axis] * by_axis[axis] for axis in range(3)]
        changed += [values[6 + index] * by_axis[index // 2] for index in range(6)]
        if fz < 0:
            # max z and min z: their order changes with the sign
            changed[10], changed[11] = changed[11], changed[10]
        stream.seek(131)
        stream.write(struct.pack("<12d", *changed))
        header_size = struct.unpack_from("<H", head, 94)[0]
        records = struct.unpack_from("<I", head, 100)[0]
        position = header_size
        for _number in range(records):
            stream.seek(position)
            entry = stream.read(54)
            if len(entry) < 54:
                break
            if entry[2:18].split(b"\x00")[0].strip() in _HIDDEN_RECORD_USERS:
                stream.seek(position + 2)
                stream.write(_TWIN_RECORD_USER)
            position += 54 + struct.unpack_from("<H", entry, 20)[0]
        if (head[24], head[25]) >= (1, 4) and header_size >= 247 and len(head) >= 247:
            position, records = struct.unpack_from("<QI", head, 235)
            for _number in range(records if position else 0):
                stream.seek(position)
                entry = stream.read(60)
                if len(entry) < 60:
                    break
                if entry[2:18].split(b"\x00")[0].strip() in _HIDDEN_RECORD_USERS:
                    stream.seek(position + 2)
                    stream.write(_TWIN_RECORD_USER)
                position += 60 + struct.unpack_from("<Q", entry, 20)[0]


_EPSG_URL = "https://www.opengis.net/def/crs/EPSG/0/{}"


def _compound_epsg_parts(crs):
    """(horizontal EPSG code, vertical EPSG code) of a compound CRS whose two
    parts have EPSG codes, or None."""
    found = re.match(r"^EPSG:(\d+)\+(\d+)$", (crs.authid() or "").strip(), re.IGNORECASE)
    if found:
        return int(found.group(1)), int(found.group(2))
    codes = []
    for name in ("horizontalCrs", "verticalCrs"):          # QGIS 3.38 and later
        part = getattr(crs, name, None)
        try:
            authid = (part().authid() or "").strip() if part is not None else ""
        except Exception:
            authid = ""
        if authid.upper().startswith("EPSG:") and authid[5:].isdigit():
            codes.append(int(authid[5:]))
    if len(codes) == 2:
        return tuple(codes)
    try:
        import pyproj
        parts = pyproj.CRS.from_wkt(crs.toWkt(QgsCoordinateReferenceSystem.WKT2_2019)).sub_crs_list
        codes = [part.to_epsg() for part in parts]
    except Exception:
        _LOG.debug("Compound CRS parts not read", exc_info=True)
        return None
    if len(codes) == 2 and all(codes):
        return int(codes[0]), int(codes[1])
    return None


def reference_system_url(crs) -> str:
    """The CityJSON reference system of ``crs``, or ''. CityJSON 2.0.2 takes
    one OGC address of the form .../def/crs/EPSG/0/<code>: the code of the
    CRS, the registered code of a compound CRS when PROJ knows one (for
    example 7415), or else the code of its horizontal part (the vertical part
    is then named by cityjson_reference)."""
    authid = (crs.authid() or "").strip()
    if authid.upper().startswith("EPSG:") and authid[5:].isdigit():
        return _EPSG_URL.format(int(authid[5:]))
    parts = _compound_epsg_parts(crs)
    if not parts:
        return ""
    try:
        import pyproj
        code = pyproj.CRS.from_wkt(crs.toWkt(QgsCoordinateReferenceSystem.WKT2_2019)).to_epsg(
            min_confidence=100)
    except Exception:
        code = None
    return _EPSG_URL.format(int(code or parts[0]))


def _vertical_direction(crs) -> str:
    """'up' or 'down': the direction of the vertical axis of ``crs``, or ''."""
    try:
        import pyproj
        found = pyproj.CRS.from_wkt(crs.toWkt(QgsCoordinateReferenceSystem.WKT2_2019))
        parts = found.sub_crs_list or [found]
        for part in parts:
            for axis in part.axis_info:
                direction = (axis.direction or "").lower()
                if direction in ("up", "down"):
                    return direction
    except Exception:
        _LOG.debug("Vertical axis direction not read", exc_info=True)
    return ""


def cityjson_reference(crs) -> dict:
    """The metadata members of the CityJSON file that name the CRS ``crs``:
    "referenceSystem" (see reference_system_url) and, for a CRS with a
    vertical EPSG part, "+verticalReferenceSystem" (its address) and
    "+verticalAxis" ("up" for heights, "down" for depths). The two members
    start with "+", as CityJSON asks of added properties, and the file stays
    valid against the CityJSON 2.0.2 schema."""
    members = {}
    url = reference_system_url(crs)
    if url:
        members["referenceSystem"] = url
    parts = _compound_epsg_parts(crs)
    if parts:
        members["+verticalReferenceSystem"] = _EPSG_URL.format(parts[1])
        direction = _vertical_direction(crs)
        if direction:
            members["+verticalAxis"] = direction
    return members


def cloud_crs_with_vertical(crs, path):
    """``crs`` with the vertical CRS that the LAS file ``path`` names by its
    GeoTIFF key alone (VerticalCSTypeGeoKey, LAS 1.2 and 1.3): QGIS reads only
    the horizontal part of such a file. The compound CRS is built from the two
    EPSG codes, so that the outputs keep the vertical system and its
    direction (a depth system included). ``crs`` itself in any other case."""
    if crs.isGeographic() or _compound_epsg_parts(crs) is not None:
        return crs
    authid = (crs.authid() or "").strip()
    if not (authid.upper().startswith("EPSG:") and authid[5:].isdigit()):
        return crs
    try:
        _wkt, keys = las_crs_records(path)
    except (OSError, ValueError):
        return crs
    vertical = keys.get(4096)
    if vertical in (None, 0, 32767):
        return crs
    try:
        import pyproj
        compound = pyproj.CRS(f"EPSG:{int(authid[5:])}+{int(vertical)}")
        full = QgsCoordinateReferenceSystem.fromWkt(compound.to_wkt("WKT2_2019"))
    except Exception:
        _LOG.debug("Compound CRS from the GeoTIFF keys not built", exc_info=True)
        return crs
    return full if full.isValid() else crs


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
KEEP_NAME = "k"                 # in the work folder: the raw output to keep, before its move
STAGED_NAMES = {"cityjson": "c.json", "geopackage": "g.gpkg", "record": "r.json"}
LONGEST_STAGED_NAME = "g.part.gpkg-journal"     # the longest name the finish step writes
_RUN_FOLDER = re.compile(r"^[0-9a-f]{8}$")
_OUTPUT_WORK = re.compile(r"^\.b3d[0-9a-f]{8}$")           # work or staging folder of a run
_OUTPUT_BACKUP = re.compile(r"^\.b3d[0-9a-f]{8}\.o[0-9]$")  # earlier file set aside by deliver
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


def deliver_backup(token, position) -> str:
    """The hidden name a file of an earlier run has in the output folder
    while the new result takes its place."""
    return f".b3d{token}.o{position}"


def fallback_staging(token) -> str:
    """The hidden folder of a run in the output folder: the folder roofer
    works in when it can open the paths of the output folder, or the
    staging folder used when the disk of the work folder is too full for
    the result."""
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
             os.path.join(out, deliver_backup(token, 9)),
             os.path.join(out, fallback_staging(token), LONGEST_STAGED_NAME)]
    if keep_raw:
        # The raw output under its final name, and under the hidden name it
        # has while it is copied in from a work folder on another disk.
        for kept in (os.path.join(out, f"{name}_roofer_raw"),
                     os.path.join(out, deliver_temporary(token, 9))):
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


def output_work_folder(output_folder) -> Path:
    """A new hidden folder of this run in ``output_folder`` (see
    fallback_staging), with its lock: roofer works there when it can open
    the paths of the output folder. Its name is new at every run, so a run
    never touches what an earlier run left or kept."""
    for _attempt in range(8):
        folder = Path(output_folder) / fallback_staging(uuid.uuid4().hex[:8])
        try:
            os.mkdir(folder)
        except FileExistsError:
            continue
        try:
            write_lock(folder)
        except BaseException:
            remove_tree(folder, attempts=1)
            raise
        return folder
    raise OSError(f"no new folder could be created in {output_folder}")


def output_leftovers(output_folder) -> tuple:
    """(hidden folders of runs that did not end, earlier files set aside by a
    replacement that did not finish) in ``output_folder``. A folder counts
    only with the lock of a process that no longer runs: QGIS was closed or
    stopped during that run."""
    stale, backups = [], []
    try:
        entries = list(os.scandir(output_folder))
    except OSError:
        return stale, backups
    for entry in entries:
        path = Path(entry.path)
        if _OUTPUT_BACKUP.match(entry.name):
            backups.append(path)
        elif (_OUTPUT_WORK.match(entry.name) and entry.is_dir(follow_symlinks=False)
              and not is_reparse_point(path) and (path / LOCK_NAME).is_file()
              and not work_folder_in_use(path)):
            stale.append(path)
    return sorted(stale), sorted(backups)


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


def copy_tree(source, target, cancelled) -> None:
    """Copy the folder ``source`` to ``target``, stopping when ``cancelled()``
    says so."""
    for folder, _subfolders, files in os.walk(source):
        destination = Path(target) / Path(folder).relative_to(source)
        destination.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            copy_file(Path(folder) / file_name, destination / file_name, cancelled)


def _discard(path) -> bool:
    """Remove the file or folder ``path``; True when it is gone."""
    path = Path(path)
    if not os.path.lexists(path):
        return True
    if path.is_dir() and not is_reparse_point(path):
        return remove_tree(path, attempts=5)
    try:
        path.unlink()
    except OSError:
        return False
    return True


def _held_open(error) -> bool:
    """True when Windows refused ``error``'s operation because a program
    holds the file open (access denied, sharing violation)."""
    return isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32)


def deliver(files, output_folder, cancelled, retire=()) -> list:
    """Move the finished result into the output folder, all of it or nothing:
    ``files`` is a list of (staged file or folder, final name), in the order
    they are moved (the run record last, then the raw output of roofer when
    it is kept); ``retire`` names what a result of an earlier run may have
    left that this one does not write (its kept raw output) and that goes
    with it.

    1. Each item first reaches the output folder under a short hidden name
       (a rename on the same disk, else a copy that a Cancel stops). Nothing
       of an earlier result has changed yet.
    2. Every file or folder of the earlier result is set aside under another
       hidden name. One that cannot be (Windows refuses while a program, QGIS
       included, holds it open) stops the delivery.
    3. The new items take their final names.
    4. The earlier ones are removed.

    A failure in 2 or 3 puts every earlier file back under its name, so the
    output folder never holds a mix of two runs; the error names the file in
    use. Should one not go back, it is kept under its hidden name and the
    error says which. The hidden names of the new items are removed whatever
    happens. Returns the earlier files that could not be removed at the end
    (the new result is complete; the caller says so)."""
    output_folder = Path(output_folder)
    files = [(Path(staged), final) for staged, final in files]
    for staged, final in files:
        if not staged.exists():
            raise QgsProcessingException(
                f"The writing of the result failed: {final} was not written.")
        if not replaceable(output_folder / final):
            raise QgsProcessingException(
                f"{final} is in use by another program (its layers may be loaded in "
                "QGIS) and cannot be replaced. Remove those layers or choose another output "
                "folder; nothing was changed.")
    token = uuid.uuid4().hex[:8]
    moved, saved, placed = [], [], []
    try:
        for position, (staged, _final) in enumerate(files):
            if cancelled():
                raise QgsProcessingException("Cancelled.")
            temporary = output_folder / deliver_temporary(token, position)
            moved.append(temporary)
            # Copied, not moved: a moved file keeps the rights of the private work folder it was
            # made in, and colleagues could not open the result in a shared folder.
            try:
                if staged.is_dir():
                    copy_tree(staged, temporary, cancelled)
                else:
                    copy_file(staged, temporary, cancelled)
            except OSError:                         # (no room for a copy, for example)
                _discard(temporary)
                os.replace(staged, temporary)
    except OSError as exc:
        for temporary in moved:
            _discard(temporary)
        where = getattr(exc, "filename", None) or output_folder
        raise QgsProcessingException(
            f"The result could not be moved into the output folder ({exc.strerror or exc}: "
            f"{where}). Check that the output folder can be written to, then run the tool "
            "again.") from exc
    except BaseException:
        for temporary in moved:
            _discard(temporary)
        raise
    # From here the earlier result is replaced as a whole or not at all.
    current = output_folder
    try:
        targets = [final for _staged, final in files] + [name for name in retire]
        for position, final in enumerate(targets):
            current = output_folder / final
            if os.path.lexists(current):
                backup = output_folder / deliver_backup(token, position)
                os.replace(current, backup)
                saved.append((current, backup))
        for (_staged, final), temporary in zip(files, moved):
            current = output_folder / final
            os.replace(temporary, current)
            placed.append((temporary, current))
    except BaseException as exc:
        kept = []
        for temporary, final in reversed(placed):
            try:
                os.replace(final, temporary)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        for final, backup in reversed(saved):
            try:
                os.replace(backup, final)
            except OSError:
                kept.append(f"{final.name} (kept as {backup.name})")
        for temporary in moved:
            _discard(temporary)
        if not isinstance(exc, OSError):
            raise
        if _held_open(exc):
            text = (f"{current.name} is in use by another program (its layers may be loaded "
                    "in QGIS) and cannot be replaced. Remove those layers or choose another "
                    "output folder, then run the tool again.")
        else:
            text = (f"The result could not be moved into the output folder ({exc.strerror or exc}"
                    f": {current}). Check that the output folder can be written to, then run "
                    "the tool again.")
        if kept:
            text += (" The files of the earlier run could not all be put back under their "
                     f"names: {', '.join(kept)} in the output folder. Give them their names "
                     "back once no program uses them.")
        else:
            text += " Nothing was changed: the files of the earlier run are as they were."
        raise QgsProcessingException(text) from exc
    return [backup for _final, backup in saved if not _discard(backup)]


def _named(identifiers, total) -> str:
    """The identifiers of a few buildings, for a message: 'a', 'b' and 3 more."""
    identifiers = [str(identifier) for identifier in identifiers or []][:5]
    text = ", ".join(f"'{identifier}'" for identifier in identifiers)
    more = int(total) - len(identifiers)
    if more > 0:
        text += f" and {more:,} more" if text else f"{more:,} building(s)"
    return text


def program_version(text):
    """(major, minor, patch) of the version line roofer prints, or None."""
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", str(text or ""))
    return tuple(int(part) for part in found.groups()) if found else None


def legacy_options(version_line) -> bool:
    """True for a roofer older than 1.1 (a program given in the parameters):
    it reads the plane detection values only from its command line."""
    version = program_version(version_line)
    return version is not None and version < (1, 1, 0)


def roofer_config_text(options) -> str:
    """The configuration file of one run (TOML). Since roofer 1.1 the plane
    detection values are read from the [reconstruction.plane-detector]
    section; their command-line names (--plane-detect-epsilon,
    --plane-detect-min-points) are deprecated, print a warning at every run
    and go in roofer 2.0. roofer refuses a key it does not know."""
    return ("[reconstruction.plane-detector]\n"
            f"plane-epsilon = {float(options['plane_epsilon'])!r}\n"
            f"min-plane-points = {int(options['plane_min_points'])}\n")


def roofer_command(program, cloud, footprints, raw, lods, jobs, options) -> list:
    """The roofer command line of one run (every option explicit).

    ``options["config"]`` is the configuration file of the run (see
    roofer_config_text); without it (``options["legacy"]``: a roofer older
    than 1.1) the plane detection values go on the command line."""
    cmd = [str(program)]
    if options.get("config") and not options.get("legacy"):
        cmd += ["--config", str(options["config"])]
    cmd += ["--jobs", str(int(jobs)),
            "--bld-class", str(roofer_config.BUILDING_CLASS),
            "--grnd-class", str(roofer_config.GROUND_CLASS)]
    for lod in ("1.2", "1.3", "2.2"):
        flag = "lod" + lod.replace(".", "")
        cmd.append(f"--{flag}" if lod in lods else f"--no-{flag}")
    cmd += ["--id-attribute", "bid", "--polygon-source-layer", "footprints"]
    if options.get("roof_fallback"):
        cmd += ["--h-roof-attribute", str(options["roof_fallback"])]
    if options.get("srs"):
        cmd += ["--srs", str(options["srs"])]
    cmd += ["--complexity-factor", repr(float(options["complexity"]))]
    if options.get("legacy") or not options.get("config"):
        cmd += ["--plane-detect-epsilon", repr(float(options["plane_epsilon"])),
                "--plane-detect-min-points", str(int(options["plane_min_points"]))]
    cmd += ["--ceil-point-density", repr(float(options["density_cap"])),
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
        return ("Attempts a 3D model (LoD 1.2, 1.3 or 2.2) of each building footprint from a "
                "classified airborne point cloud, with roofer. A building that cannot be "
                "modelled is delivered with a flag giving the reason.")

    def shortHelpString(self) -> str:  # noqa: N802
        return (
            "<p>Attempts a 3D model of each building from an airborne LiDAR point cloud and a "
            "layer of building footprints. A building that cannot be modelled is delivered "
            "with its footprint and a flag giving the reason; a building whose detailed roof "
            "could not be reconstructed is delivered as a simple block, labelled LoD 1.1 "
            "and flagged SIMPLE_EXTRUSION. The result is a <b>draft for expert review</b>: "
            "every building carries a review flag and the reason for it.</p>"
            "<p><b>What you need.</b> A LAS / LAZ file whose ground points are in class 2 "
            "and building points in class 6 (ASPRS codes; classify it first with the "
            "Airborne classifier if it is not), in a projected CRS in metres or in feet. And "
            "a polygon "
            "layer with one outline per building: the <i>wall footprint</i> or <i>roof "
            "outline</i> of the Building footprints tool, a cadastre or any other source. "
            "Footprints in another CRS are reprojected to the point cloud.</p>"
            "<p><b>Files written</b> in the output folder:</p><ul>"
            "<li><b>*_buildings.city.json</b>: every building as CityJSON 2.0;</li>"
            "<li><b>*_buildings.gpkg</b>, layer <b>buildings</b>: the outline used for each "
            "building with its heights, roof type, volume, fit to the points (<code>rmse</code>) "
            "and the review flag, the level of detail delivered (<code>lod</code>) and the "
            "one asked for (<code>lod_requested</code>); layer <b>surfaces_3d</b>: each roof, "
            "wall and ground surface as a 3D polygon, with the slope and aspect of the roof "
            "planes.</li></ul>"
            "<p><b>Units.</b> The geometry and the elevations (<code>h_ground</code>, "
            "<code>h_roof_*</code>, <code>h_ridge</code>, <code>z_min</code>, "
            "<code>z_max</code>) are in the units of the point cloud. The measures are metric "
            "whatever these units: <code>height</code>, <code>height_max</code> and "
            "<code>rmse</code> in metres, <code>area</code> in square metres, "
            "<code>volume</code> in cubic metres, <code>slope</code> and <code>aspect</code> "
            "in degrees. A point cloud in feet is modelled in metres, on a copy whose header "
            "alone is changed, and delivered in feet with its own CRS; the log gives the "
            "units found. A point cloud whose vertical CRS measures depth (its axis points "
            "down) is modelled with heights pointing up and delivered as depths, like its "
            "own Z; the measures stay positive.</p>"
            "<p><b>Reading the result.</b> <code>modelled = 0</code>: no 3D model could be "
            "built (<code>roof_type</code> says why). <code>review = 1</code>: check the "
            "model; <code>review_why</code> and <code>review_hint</code> say what. The other "
            "buildings have <b>no automatic flag; they are not verified</b>. The model can be "
            "no better than the classification and the footprints it is given.</p>"
            f"<p><b>The reconstruction program.</b> This tool runs {roofer_config.CREDIT} "
            f"(<a href=\"{roofer_config.HOMEPAGE}\">{roofer_config.HOMEPAGE}</a>). It is "
            "not part of the plugin: its official release for your system (Windows 64-bit, "
            "Linux x86_64 or macOS on Apple silicon; 17 to 26 MB) is downloaded once at the "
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
                            feedback.isCanceled, env=tool_environment(), cwd=str(folder),
                            warn=feedback.pushWarning)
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
            code = run_tool(cmd, on_line, feedback.isCanceled, env=env, cwd=str(raw),
                            warn=feedback.pushWarning)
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
        declared = self.parameterAsCrs(parameters, self.CRS, context)
        problem = declared_crs_problem(declared)
        if problem:
            return False, problem
        # Heights in a unit whose length is not known: said now, before any
        # setup. A file that cannot be read here is left to the run.
        try:
            source_path, _layer = point_cloud_file(self, parameters, self.INPUT, context)
            unit = declared_vertical_unit(*las_crs_records(source_path), declared)
        except (QgsProcessingException, OSError, ValueError, struct.error):
            return True, message
        problem = vertical_unit_problem(unit)
        if problem:
            return False, problem
        return True, message

    def _work_folder(self, source_path, share, feedback, units=None):
        """A new work folder for roofer outside the output folder, private to
        this user account, with the point cloud (and roofer's data files when
        ``share`` is given) reachable by ASCII paths. With ``units`` (a point
        cloud that is not in metres, see cloud_units) the point cloud there is
        its metric twin: always a copy, whose header is then changed
        (patch_las_units). Returns (folder, point cloud, data folder)."""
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
                if units is not None or not roofer_can_open(source_path):
                    suffix = ".laz" if source_path.name.lower().endswith(".laz") else ".las"
                    cloud = folder / f"cloud{suffix}"
                    linked = False
                    if units is None:
                        try:
                            os.link(source_path, cloud)
                            linked = True
                            feedback.pushInfo(
                                f"roofer reads the point cloud through a hard link in "
                                f"{folder} (the file is not copied).")
                        except OSError:
                            linked = False
                    if not linked:
                        free = shutil.disk_usage(folder).free
                        if free < size + COPY_MARGIN:
                            needed = (size + COPY_MARGIN) / 1e9
                            refused.append(f"{root}: {free / 1e9:.1f} GB free, {needed:.1f} GB "
                                           "needed for a copy of the point cloud")
                            remove_tree(folder)
                            self._remove_work_root(folder)
                            continue
                        if units is None:
                            feedback.pushInfo(
                                f"The point cloud is on another disk than {root}: it is copied "
                                f"there for roofer ({size / 1e6:,.0f} MB). The copy is deleted "
                                "after the run.")
                        else:
                            feedback.pushInfo(
                                f"The point cloud is copied into {folder} ({size / 1e6:,.0f} "
                                "MB) and the header of the copy is changed so that it reads "
                                "in metres" + (", with heights pointing up"
                                               if units.get("down") else "")
                                + "; its points are not rewritten. The copy is deleted "
                                "after the run.")
                        started = time.monotonic()
                        copy_file(source_path, cloud, feedback.isCanceled)
                        if units is not None:
                            patch_las_units(cloud, units["fx"], units.get("sz", units["fz"]))
                            feedback.pushInfo(
                                f"Metric copy ready in {time.monotonic() - started:.1f} s.")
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
        if units is not None:
            raise QgsProcessingException(
                "The point cloud is not in metres and roofer needs a metric copy of it, for "
                f"which no work folder could be prepared ({detail}). Free some disk space "
                f"(the copy needs the size of the file, {size / 1e9:.1f} GB, and is deleted "
                "after the run), then run the tool again.")
        raise QgsProcessingException(
            "roofer cannot open the paths of this run, and no work folder could be prepared "
            f"for it ({detail}). Move the point cloud and choose an output folder whose paths "
            "have only ASCII characters (A to Z, digits, no accents) and are shorter, or free "
            "some disk space.")

    @staticmethod
    def _raw_to_keep(raw, in_output, written) -> Path:
        """The raw output of roofer gathered in one folder of the work folder
        ``raw``, ready to be moved into the output folder with the result:
        what roofer left when it worked in the output folder (the footprints
        it read, its log, its output), and the footprints and the files of
        its output when it worked in a work folder of its own."""
        keep = raw / KEEP_NAME
        keep.mkdir()
        if in_output:
            for entry in list(raw.iterdir()):
                if entry.name not in (STAGING_NAME, KEEP_NAME, LOCK_NAME):
                    os.replace(entry, keep / entry.name)
            return keep
        if (raw / "footprints.gpkg").is_file():
            os.replace(raw / "footprints.gpkg", keep / "footprints.gpkg")
        (keep / "out").mkdir()
        for path in written:
            os.replace(path, keep / "out" / path.name)
        return keep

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

    @staticmethod
    def _clear_output_leftovers(output_folder, feedback):
        """Remove the hidden folders that runs of this tool which did not end
        left in the output folder (QGIS closed or stopped during the run),
        and name the earlier files a replacement that did not finish set
        aside there."""
        stale, backups = output_leftovers(output_folder)
        for folder in stale:
            reason = remove_tree_reason(folder, attempts=1)
            if reason:
                feedback.pushWarning(
                    f"A hidden folder left by an earlier run, {folder}, could not be removed "
                    f"({reason}). Delete it once no program uses it.")
            else:
                feedback.pushInfo(
                    f"Removed {folder}, a hidden folder left by an earlier run of this tool "
                    "that did not end (QGIS was closed or stopped during the run).")
        if backups:
            feedback.pushWarning(
                f"The output folder holds {len(backups)} hidden item(s) of an earlier result "
                f"of this tool ({', '.join(path.name for path in backups)}): its replacement "
                "did not finish, or they could not be removed afterwards. Delete them when "
                "the result next to them is complete.")

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        with contextlib.ExitStack() as held:
            return self._process(parameters, context, feedback, held)

    def _process(self, parameters, context, feedback, held):
        from ..utils import roofer_program, tools_env

        declared = self.parameterAsCrs(parameters, self.CRS, context)
        problem = declared_crs_problem(declared)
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
        # Heights in a unit whose length is not known are refused before any
        # setup (also said when the parameters are checked).
        try:
            crs_records = las_crs_records(source_path)
        except (OSError, ValueError, struct.error):
            crs_records = None          # read again below, by the tools environment
        if crs_records is not None:
            vertical = declared_vertical_unit(*crs_records, declared)
            problem = vertical_unit_problem(vertical)
            if problem:
                raise QgsProcessingException(problem)
        output_folder = Path(full_path(self.parameterAsString(parameters, self.OUTPUT, context)))
        name = source_path.name
        for ending in (".copc.laz", ".laz", ".las"):
            if name.lower().endswith(ending):
                name = name[: -len(ending)]
                break
        keep_raw = self.parameterAsBoolean(parameters, self.KEEP_RAW, context)
        problem = output_path_problem(output_folder, name, keep_raw)
        if problem:
            raise QgsProcessingException(problem)
        # Two runs that deliver the same result at the same moment could mix
        # their files (CityJSON of one, GeoPackage of the other): one at a
        # time per result, until this run has delivered or cleaned up.
        held.enter_context(tool_output_lock(
            (output_folder, name), "3D buildings",
            f"the result '{name}' in this output folder", feedback))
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
        self._clear_output_leftovers(output_folder, feedback)

        # ---- the program, before any long step: a missing build is said at once
        feedback.setProgress(1)
        custom = full_path(self.parameterAsFile(parameters, self.ROOFER, context))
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
        cloud_crs, origin = point_cloud_crs(source_path, None, declared, info)
        if not cloud_crs.isValid():
            raise QgsProcessingException(
                "The point cloud has no coordinate reference system, so the footprints cannot "
                "be placed on it. Give its CRS in the advanced parameters.")
        if cloud_crs.isGeographic():
            raise QgsProcessingException(
                f"The point cloud is in {cloud_crs.authid() or cloud_crs.description()}, which "
                "is not a projected CRS. Reproject the file first (Processing > "
                "Point cloud data management > Reproject).")
        feedback.pushInfo(f"Point cloud CRS: {cloud_crs.authid() or cloud_crs.description()} "
                          f"(from the {origin}).")
        if crs_records is None:
            # The header could not be read here: the CRS the tools environment
            # read from it is what is known of the heights.
            vertical = declared_vertical_unit(info.get("wkt") or "", {}, declared)
        units = cloud_units(cloud_crs, vertical)
        if units["metric"]:
            feedback.pushInfo(f"Units of the point cloud: {units_text(units)}.")
        elif units.get("down"):
            feedback.pushWarning(
                f"Units of the point cloud: {units_text(units)}. roofer works in metres with "
                "heights pointing up: the model is computed on a metric copy of the inputs "
                "whose heights are -Z, and delivered in the units and the vertical direction of "
                "the file. Positions and elevations (the geometry, h_ground, h_roof_*, h_ridge, "
                "z_min, z_max) are in the units of the file and are depths, like its Z; height, "
                "height_max and rmse are in metres, area in square metres, volume in cubic "
                "metres.")
        else:
            feedback.pushInfo(
                f"Units of the point cloud: {units_text(units)}. roofer works in metres: the "
                "model is computed on a metric copy of the inputs and delivered in the units "
                "of the file. Positions and elevations (the geometry, h_ground, h_roof_*, "
                "h_ridge, z_min, z_max) are in the units of the file; height, height_max and "
                "rmse are in metres, area in square metres, volume in cubic metres.")
        bounds = info.get("bounds") or []
        if len(bounds) < 6:
            raise QgsProcessingException("The extent of the point cloud could not be read.")
        feedback.setProgress(10)

        # ---- footprints, brought into the CRS of the point cloud
        items = self._footprint_items(parameters, context, feedback, cloud_crs)
        # The raw output an earlier run kept is replaced (or removed, when this
        # run keeps none) only with the result, at the end of a run that
        # succeeded: until then it is not touched.
        kept_raw = output_folder / f"{name}_roofer_raw"
        if kept_raw.is_dir() and not record.exists() and any(kept_raw.iterdir()):
            raise QgsProcessingException(
                f"The output folder already holds {kept_raw.name}, which this tool did not "
                "write. Choose another output folder.")
        # ---- where roofer works: the output folder, or a work folder of its own
        share = Path(program).resolve().parent.parent / "share"
        reasons = work_folder_reasons(source_path, output_folder, name,
                                      share if share.is_dir() else None)
        program_env = roofer_program.program_environment(program)
        cloud_for_roofer = source_path
        # roofer works in a private work folder of its own when it cannot open
        # the paths of the run, or when it needs a metric twin of the inputs.
        own_work = bool(reasons) or not units["metric"]
        if own_work:
            raw, cloud_for_roofer, data = self._work_folder(
                source_path, share if share.is_dir() and not str(share).isascii() else None,
                feedback, None if units["metric"] else units)
            if data is not None:
                if (data / "gdal").is_dir():
                    program_env["GDAL_DATA"] = str(data / "gdal")
                if (data / "proj").is_dir():
                    program_env["PROJ_DATA"] = program_env["PROJ_LIB"] = str(data / "proj")
            if reasons:
                feedback.pushInfo(
                    "roofer on Windows opens only paths of ASCII characters up to "
                    f"{WINDOWS_PATH_LIMIT} characters long, and " + "; ".join(reasons) + ". It "
                    f"works in {raw} and the finished files are moved into the output folder.")
            else:
                feedback.pushInfo(f"roofer works in {raw} and the finished files are moved "
                                  "into the output folder.")
        else:
            try:
                raw = output_work_folder(output_folder)
            except OSError as exc:
                raise QgsProcessingException(
                    f"No work folder could be created in the output folder {output_folder} "
                    f"({exc.strerror or exc}). Check that the output folder can be written "
                    "to, or choose another one.") from exc
        staging = raw / STAGING_NAME
        try:
            footprints = raw / "footprints.gpkg"
            # A LAS 1.2 file may name its vertical CRS by a GeoTIFF key alone:
            # the outputs get the whole compound CRS (its direction included).
            full_crs = cloud_crs_with_vertical(cloud_crs, source_path)
            wkt = (cloud_crs.toWkt() if full_crs is cloud_crs
                   else full_crs.toWkt(QgsCoordinateReferenceSystem.WKT2_2019))
            # The footprints of a metric twin are scaled like it and carry no
            # CRS: the CRS of the file would state the wrong unit for them.
            # Each footprint also gets the roof elevation of the LoD 1.1 block
            # roofer builds when it finds no roof plane (tools/buildings3d.py,
            # ROOF_FALLBACK_FIELD), read from the point cloud roofer reads.
            prepared = self._tool(python, "footprints", {
                "items": items, "bounds": [bounds[0], bounds[1], bounds[3], bounds[4]],
                "crs_wkt": wkt if units["metric"] else None, "epsg": None,
                "xy_factor": units["fx"], "out": str(footprints),
                "cloud": str(cloud_for_roofer),
                "building_class": roofer_config.BUILDING_CLASS,
                "ground_class": roofer_config.GROUND_CLASS},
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
                # Only a point cloud without CRS needs it: roofer reads the others
                # itself. A metric twin runs without any CRS (roofer reprojects
                # nothing); the result gets the CRS of the file afterwards.
                "srs": (roofer_srs(cloud_crs)
                        if origin == "CRS parameter" and units["metric"] else ""),
            }
            if prepared.get("fallback_heights") is not None:
                options["roof_fallback"] = roofer_config.ROOF_FALLBACK_FIELD
                feedback.pushInfo(
                    f"Roof elevation for a simple block (LoD 1.1), used where roofer finds "
                    f"no roof plane: read for {int(prepared['fallback_heights']):,} of "
                    f"{prepared['written']:,} footprints (the others have fewer than "
                    "1 building point per m2).")
            results = raw / "out"
            results.mkdir(exist_ok=True)
            options["legacy"] = legacy_options(version)
            if not options["legacy"]:
                options["config"] = str(raw / "roofer.toml")
                Path(options["config"]).write_text(roofer_config_text(options),
                                                   encoding="utf-8")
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
                    staging = output_work_folder(output_folder)
                    feedback.pushInfo(
                        f"The disk of {raw} has too little free space for the result: it is "
                        "written in a hidden folder of the output folder instead.")
            if not staging.is_dir():
                staging.mkdir()
            staged = {key: staging / value for key, value in STAGED_NAMES.items()}
            outcome = self._tool(python, "finish", {
                "inputs": [str(path) for path in written],
                "files": {key: str(path) for key, path in staged.items()},
                "final_names": final_names, "final_dir": str(output_folder),
                "raw": str(results), "out_dir": str(staging), "name": name, "id_field": "bid",
                "footprints": str(footprints),
                "units": {key: units[key] for key in (
                    "fx", "fz", "down", "horizontal", "vertical", "vertical_declared",
                    "vertical_from")},
                # referenceSystem is used when roofer wrote none (a metric
                # twin, or a compound CRS); the vertical members always.
                "reference": cityjson_reference(full_crs),
                "crs_wkt": wkt, "epsg": None,
                "source": source_path.name, "lods": " + ".join(lods), "roofer": version,
                "seconds": seconds,
                "parameters": {key: value for key, value in options.items()
                               if key not in ("srs", "config", "legacy")}},
                raw, feedback, "The writing of the result")
            feedback.setProgress(92)
            # The result, and the raw output of roofer when it is kept, replace
            # those of an earlier run together; raw output that an earlier run
            # kept goes with that run's result when this one keeps none.
            delivery = [(staged[key], final_names[key])
                        for key in ("cityjson", "geopackage", "record")]
            if keep_raw:
                delivery.append((self._raw_to_keep(raw, not own_work, written), kept_raw.name))
                if not units["metric"]:
                    feedback.pushInfo(
                        "The raw output of roofer that is kept is the one of the metric copy: "
                        "its coordinates are in metres and it carries no CRS.")
            left = deliver(delivery, output_folder, feedback.isCanceled,
                           retire=() if keep_raw else (kept_raw.name,))
            for path in left:
                feedback.pushWarning(
                    f"{path}, a file of the earlier result that was replaced, could not be "
                    "removed (a program still holds it). The new result is complete; delete "
                    "that hidden item later.")
        finally:
            for folder in dict.fromkeys((staging, raw)):
                reason = remove_tree_reason(folder)
                if reason:
                    feedback.pushWarning(
                        f"The temporary folder {folder} could not be removed ({reason}). "
                        "Delete it once the run is over.")
            if own_work:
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
        incomplete = int(outcome.get("incomplete_models") or 0)
        without_outline = int(outcome.get("without_outline") or 0)
        feedback.pushInfo(
            f"Buildings: {int(outcome['buildings']):,}; with a 3D model: {modelled:,}"
            + (f" (of which {incomplete:,} incomplete)" if incomplete else "")
            + f"; roof surfaces: {int(outcome['roof_surfaces']):,}.")
        if missing:
            feedback.pushWarning(
                f"{missing:,} building(s) have no 3D model (hatched in red in the layer "
                "'buildings'; the field roof_type says why).")
        # An odd building never stops the run: it is delivered with its flag,
        # counted, and said here.
        if incomplete:
            feedback.pushWarning(
                f"{incomplete:,} building(s) have a 3D model without a roof surface or without "
                f"a wall surface ({_named(outcome.get('incomplete_identifiers'), incomplete)}). "
                "They are delivered as roofer made them, counted with the buildings that have "
                "a 3D model, and flagged INCOMPLETE_MODEL in review_why: check them.")
        if without_outline:
            feedback.pushWarning(
                f"{without_outline:,} building(s) came back from roofer without an outline "
                f"({_named(outcome.get('without_outline_identifiers'), without_outline)}). The "
                "layer 'buildings' shows the footprint given for them, flagged NO_OUTLINE in "
                "review_why: check them.")
        blocks = int(outcome.get("simple_blocks") or 0)
        if blocks:
            feedback.pushWarning(
                f"{blocks:,} building(s) are delivered as a simple block instead of the level of "
                f"detail asked for ({lod_label}): roofer could not model their roof in detail. "
                "Their level of detail is given as 1.1 in the CityJSON file and in the field "
                "lod of the layer 'buildings' (lod_requested keeps the one asked for), and they "
                "are flagged SIMPLE_EXTRUSION.")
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
