"""Linear units of a LAS file and the factors that bring XYZ to metres.

The inference backends require coordinates in metres. Most
US LiDAR is delivered in US survey feet; fed as-is, every distance is
3.28 times too large for the model, buildings come out as wires and
towers (GitHub issue #5) and there are about ten times more voxel
blocks to run (issue #2). The plugin therefore reads the units from the
LAS header (WKT CRS or GeoTIFF keys), converts the coordinates it hands
to the model, and says what it did in the log. When the header carries
no CRS at all it assumes metres and says that too; the user can force
the units from the dock or the Processing algorithm.

No laspy, QGIS or pyproj is required. QGIS is used only as an optional
EPSG lookup when the header gives a CRS code but no unit key, and only
when it is importable (the plugin always runs inside QGIS; the unit
tests do not).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import logging

_LOG = logging.getLogger(__name__)

METRE = 1.0
INTERNATIONAL_FOOT = 0.3048
US_SURVEY_FOOT = 1200.0 / 3937.0  # 0.30480060960121924

# EPSG unit-of-measure codes as used by the GeoTIFF keys
# ProjLinearUnitsGeoKey (3076) and VerticalUnitsGeoKey (4099).
_EPSG_LINEAR_UNIT_FACTORS = {
    9001: METRE,
    9002: INTERNATIONAL_FOOT,
    9003: US_SURVEY_FOOT,
    9036: 1000.0,  # kilometre
}

# Override names accepted from the dock and the Processing algorithm,
# in display order. "auto" means: read the header.
UNIT_OVERRIDES = [
    ("auto", "Auto-detect from the file's CRS"),
    ("metre", "Metres"),
    ("foot", "International feet"),
    ("us_foot", "US survey feet"),
]
_OVERRIDE_FACTORS = {
    "metre": METRE,
    "foot": INTERNATIONAL_FOOT,
    "us_foot": US_SURVEY_FOOT,
}


def override_choice(units) -> int:
    """The place in UNIT_OVERRIDES of the unit that X, Y and Z share in
    ``units`` (a LinearUnits); 0 when there is none: the heights have a unit
    of their own or point down, or the unit is not in the list."""
    for number, (key, _label) in enumerate(UNIT_OVERRIDES):
        factor = _OVERRIDE_FACTORS.get(key)
        if factor and abs(units.xy_to_m - factor) < 1e-9 and abs(units.z_to_m - factor) < 1e-9:
            return number
    return 0


def unit_label(factor: float) -> str:
    """Human-readable name of a unit given its length in metres (the sign of
    a factor for a downward axis is not part of the unit)."""
    factor = abs(factor)
    if abs(factor - METRE) < 1e-9:
        return "metre"
    if abs(factor - US_SURVEY_FOOT) < 1e-9:
        return "US survey foot"
    if abs(factor - INTERNATIONAL_FOOT) < 1e-9:
        return "foot"
    if abs(factor - 1000.0) < 1e-9:
        return "kilometre"
    return f"{factor:g} m unit"


def depth_axis_notice(name: str) -> str:
    """What is said when the vertical axis of a file's CRS points down."""
    return (f"{name}: the vertical axis of its CRS points down (Z is a depth). The model is "
            "given heights pointing up (-Z); the Z values of the output file are those of the "
            "input, only the classes change.")


def unit_plural(factor: float) -> str:
    """The unit as in "the CRS is in ...": metres, US survey feet..."""
    names = {"metre": "metres", "US survey foot": "US survey feet",
             "foot": "international feet", "kilometre": "kilometres"}
    label = unit_label(factor)
    return names.get(label, label + "s")


@dataclass
class LinearUnits:
    """Factors that turn the file's XY and Z into metres, and where they came from.

    ``z_to_m`` turns the file's Z into a height in metres pointing up: the
    length of the unit of Z, negative when the vertical axis of the file's
    CRS points down (a depth, such as EPSG:5715 "MSL depth"). The model then
    sees heights pointing up (-Z); the output keeps the file's Z values.
    ``z_unit_m`` is the length of the unit alone and ``z_down`` the direction.
    """

    xy_to_m: float
    z_to_m: float
    source: str
    detected: bool = True   # False: the header said nothing, metres assumed
    angular: bool = False   # geographic CRS (degrees): no linear factor
    # With a units override: why it contradicts the unit the file's CRS
    # states ("" when it does not, or when the CRS states none).
    conflict: str = ""

    @property
    def z_down(self) -> bool:
        return self.z_to_m < 0

    @property
    def z_unit_m(self) -> float:
        return abs(self.z_to_m)

    @property
    def is_metric(self) -> bool:
        return (
            not self.angular
            and abs(self.xy_to_m - 1.0) < 1e-9
            and abs(self.z_to_m - 1.0) < 1e-9
        )

    def describe(self) -> str:
        if self.angular:
            return f"geographic coordinates in degrees ({self.source})"
        if self.is_metric:
            return f"metres ({self.source})"
        if self.z_down:
            return (
                f"XY in {unit_label(self.xy_to_m)}, Z in {unit_label(self.z_unit_m)}"
                f" on a vertical axis pointing down ({self.source}); the model is given "
                "heights in metres (-Z), the output keeps the file's Z values"
            )
        return (
            f"XY in {unit_label(self.xy_to_m)}, Z in {unit_label(self.z_to_m)}"
            f" ({self.source}); converting to metres for the model"
        )

    def apply(self, pcd: np.ndarray) -> np.ndarray:
        """Return ``pcd`` (N, 3) scaled to metres (a copy when scaling)."""
        out = np.asarray(pcd, dtype=np.float64)
        if self.is_metric:
            return out
        out = out.copy()
        out[:, 0] *= self.xy_to_m
        out[:, 1] *= self.xy_to_m
        out[:, 2] *= self.z_to_m
        return out


# ---------------------------------------------------------------------------
# WKT (1 and 2)
# ---------------------------------------------------------------------------

class _Node:
    __slots__ = ("keyword", "args")

    def __init__(self, keyword: str, args: list):
        self.keyword = keyword
        self.args = args


def _parse_wkt(text: str) -> Optional[_Node]:
    """Parse a WKT string into a tree of ``KEYWORD[args...]`` nodes.

    Arguments are quoted strings (str), numbers (float), bare tokens
    such as ``east`` or ``Cartesian`` (str) or nested nodes. Both
    ``[]`` and ``()`` brackets are accepted. Returns None on malformed
    input instead of raising.
    """
    n = len(text)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and text[pos] in " \t\r\n":
            pos += 1

    def parse_value():
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("unexpected end of WKT")
        if text[pos] == '"':
            pos += 1
            buf = []
            while pos < n:
                ch = text[pos]
                if ch == '"':
                    if pos + 1 < n and text[pos + 1] == '"':
                        buf.append('"')
                        pos += 2
                        continue
                    break
                buf.append(ch)
                pos += 1
            pos += 1  # closing quote
            return "".join(buf)
        start = pos
        while pos < n and text[pos] not in "[](),":
            pos += 1
        token = text[start:pos].strip()
        skip_ws()
        if pos < n and text[pos] in "[(":
            close = "]" if text[pos] == "[" else ")"
            pos += 1
            args = []
            while True:
                skip_ws()
                if pos < n and text[pos] == close:
                    pos += 1
                    break
                args.append(parse_value())
                skip_ws()
                if pos < n and text[pos] == ",":
                    pos += 1
                    continue
                if pos < n and text[pos] == close:
                    pos += 1
                    break
                raise ValueError("malformed WKT")
            return _Node(token.upper(), args)
        try:
            return float(token)
        except ValueError:
            return token

    nodes = []
    try:
        node = parse_value()
        if not isinstance(node, _Node):
            return None
        nodes.append(node)
        # The Esri spelling writes a compound CRS as two definitions in a
        # row (PROJCS[...],VERTCS[...]): they are kept under one node. A
        # malformed tail leaves the first definition as it was read.
        skip_ws()
        while pos < n and text[pos] == ",":
            pos += 1
            following = parse_value()
            if isinstance(following, _Node):
                nodes.append(following)
            skip_ws()
    except (ValueError, IndexError, RecursionError):
        if not nodes:
            return None
    return nodes[0] if len(nodes) == 1 else _Node("", nodes)


_LINEAR_UNIT_KEYWORDS = {"UNIT", "LENGTHUNIT"}
# Subtrees whose UNIT / LENGTHUNIT nodes are not the coordinate units:
# the geographic base (degrees), the projection parameters (a false
# easting may be given in metres for a feet CRS), datums and metadata.
_SKIP_SUBTREES = {
    "GEOGCS", "GEOGCRS", "GEODCRS", "GEODETICCRS", "BASEGEOGCRS",
    "BASEGEODCRS", "CONVERSION", "PROJECTION", "PARAMETER", "DATUM",
    "VERT_DATUM", "VDATUM", "TOWGS84", "PRIMEM", "SPHEROID", "ELLIPSOID",
    "ID", "AUTHORITY", "REMARK", "USAGE", "BBOX", "AREA", "SCOPE",
    "EXTENSION", "DERIVINGCONVERSION",
}
_PROJECTED = {"PROJCS", "PROJCRS", "PROJECTEDCRS"}
_LOCAL = {"LOCAL_CS", "ENGCRS", "ENGINEERINGCRS"}
_VERTICAL = {"VERT_CS", "VERTCS", "VERTCRS", "VERTICALCRS"}     # VERTCS: Esri spelling
_GEOGRAPHIC = {"GEOGCS", "GEOGCRS", "GEODCRS", "GEODETICCRS"}


def _factor_from_name(name: str) -> Optional[float]:
    n = name.lower()
    if "foot" in n or "feet" in n or n in ("ft", "ftus", "us-ft", "us_ft"):
        if "us" in n or "survey" in n:
            return US_SURVEY_FOOT
        return INTERNATIONAL_FOOT
    # "kilometre" contains "met": test it first.
    if "kilomet" in n:
        return 1000.0
    if "met" in n:
        return METRE
    return None


def _unit_node_factor(unit: _Node) -> Optional[float]:
    """Metres per unit: the node's number when it is a valid length (finite,
    positive), else the unit's name. A broken number (0, negative, NaN) in
    the file's metadata would otherwise collapse or mirror the cloud."""
    for arg in unit.args[1:]:
        if isinstance(arg, float):
            if math.isfinite(arg) and arg > 0:
                return arg
            break
    if unit.args and isinstance(unit.args[0], str):
        return _factor_from_name(unit.args[0])
    return None


def _find_unit_factor(node: _Node) -> Optional[float]:
    """First linear unit under ``node``, skipping subtrees with other units."""
    for arg in node.args:
        if not isinstance(arg, _Node):
            continue
        if arg.keyword in _LINEAR_UNIT_KEYWORDS:
            factor = _unit_node_factor(arg)
            if factor is not None:
                return factor
        elif arg.keyword not in _SKIP_SUBTREES:
            factor = _find_unit_factor(arg)
            if factor is not None:
                return factor
    return None


def _find_node(node: _Node, keywords: set) -> Optional[_Node]:
    if node.keyword in keywords:
        return node
    for arg in node.args:
        if isinstance(arg, _Node):
            found = _find_node(arg, keywords)
            if found is not None:
                return found
    return None


_VERTICAL_DIRECTIONS = {"up", "down"}


def _direct_unit_factor(node: _Node) -> Optional[float]:
    """Linear unit given directly under ``node`` (not in a subtree)."""
    for arg in node.args:
        if isinstance(arg, _Node) and arg.keyword in _LINEAR_UNIT_KEYWORDS:
            factor = _unit_node_factor(arg)
            if factor is not None:
                return factor
    return None


def _axis_units(node: _Node) -> list:
    """``(direction, own unit or None)`` of each AXIS directly under ``node``.

    The direction is the second argument of AXIS (``east``, ``north``,
    ``up``..., lower case). WKT2 allows a LENGTHUNIT per axis; an axis
    without one uses the unit of the coordinate system.
    """
    axes = []
    for arg in node.args:
        if not isinstance(arg, _Node) or arg.keyword != "AXIS":
            continue
        direction = ""
        for item in arg.args[1:]:
            if isinstance(item, str):
                direction = item.strip().lower()
                break
        axes.append((direction, _direct_unit_factor(arg)))
    return axes


def _vertical_points_down(vertical: _Node) -> bool:
    """True when the vertical CRS ``vertical`` measures depth: its axis
    points down (WKT 1 and 2: ``AXIS["Depth",DOWN]``; the Esri spelling:
    ``PARAMETER["Direction",-1]``). Without either, heights point up."""
    for direction, _unit in _axis_units(vertical):
        if direction in _VERTICAL_DIRECTIONS:
            return direction == "down"
    for arg in vertical.args:
        if (isinstance(arg, _Node) and arg.keyword == "PARAMETER" and arg.args
                and isinstance(arg.args[0], str) and arg.args[0].strip().lower() == "direction"):
            value = next((item for item in arg.args[1:] if isinstance(item, float)), None)
            return value is not None and value < 0
    return False


def _three_axis_units(horizontal: _Node) -> Optional[tuple]:
    """``(xy, z, down)`` units of a projected or engineering CRS that has its
    own vertical axis (a 3D CRS such as EPSG:2263 promoted to 3D: easting
    and northing in US survey feet, ellipsoidal height in metres), with True
    when that axis points down; None when the CRS has no vertical axis or
    its unit cannot be read."""
    axes = _axis_units(horizontal)
    if not any(direction in _VERTICAL_DIRECTIONS for direction, _unit in axes):
        return None
    shared = _direct_unit_factor(horizontal)
    xy = z = None
    down = False
    for direction, own in axes:
        unit = own if own is not None else shared
        if direction in _VERTICAL_DIRECTIONS:
            if z is None:
                z, down = unit, direction == "down"
        else:
            xy = unit if xy is None else xy
    if xy is None or z is None:
        return None
    return xy, z, down


def units_from_wkt(wkt: str) -> Optional[LinearUnits]:
    """Read the horizontal and vertical linear units from a WKT CRS string.

    The vertical unit comes from the vertical CRS of a compound CRS, or
    from the vertical axis of a three-axis projected CRS (each axis of a
    WKT2 CRS can carry its own unit). Returns None when the string cannot
    be parsed or carries no linear unit; an ``angular`` result for a
    geographic (degrees) CRS.
    """
    root = _parse_wkt(wkt or "")
    if root is None:
        return None
    horizontal = _find_node(root, _PROJECTED) or _find_node(root, _LOCAL)
    if horizontal is None:
        if _find_node(root, _GEOGRAPHIC) is not None:
            return LinearUnits(1.0, 1.0, "WKT CRS is geographic", angular=True)
        return None
    xy = _find_unit_factor(horizontal)
    if xy is None:
        return None
    vertical = _find_node(root, _VERTICAL)
    z = _find_unit_factor(vertical) if vertical is not None else None
    if z is None:
        three_axis = _three_axis_units(horizontal)
        if three_axis is not None:
            xy, z, down = three_axis
            return LinearUnits(
                xy, -z if down else z,
                f"WKT CRS: {unit_label(xy)} horizontal, {unit_label(z)} vertical "
                "(third axis of the CRS" + (", pointing down" if down else "") + ")",
            )
        return LinearUnits(
            xy, xy,
            f"WKT CRS: {unit_label(xy)}; no vertical CRS, Z assumed in the "
            "same unit",
        )
    down = _vertical_points_down(vertical)
    return LinearUnits(
        xy, -z if down else z,
        f"WKT CRS: {unit_label(xy)} horizontal, {unit_label(z)} vertical"
        + (" on an axis pointing down (depth)" if down else ""),
    )


# ---------------------------------------------------------------------------
# GeoTIFF keys (LAS 1.0 to 1.3, and LAS 1.4 files without a WKT record)
# ---------------------------------------------------------------------------

# EPSG code -> (metres per unit or None, vertical axis points down), read
# inside QGIS by the caller of a worker process (which has no QGIS) and
# given to it with use_epsg_units: the worker then reads a file whose CRS is
# an EPSG code alone exactly as QGIS does.
_GIVEN_EPSG = {}


def epsg_units(code: int):
    """(metres per unit or None, vertical axis points down) of EPSG ``code``,
    as this process reads them (inside QGIS: from QGIS's definition)."""
    return _epsg_crs_unit_factor(code), _epsg_vertical_down(code)


def use_epsg_units(table) -> None:
    """Use the units of these EPSG codes, {code: (metres per unit, down)},
    read inside QGIS by epsg_units."""
    _GIVEN_EPSG.clear()
    for code, (factor, down) in dict(table or {}).items():
        _GIVEN_EPSG[int(code)] = (float(factor) if factor else None, bool(down))


def _epsg_crs_unit_factor(code: int) -> Optional[float]:
    """Length of the CRS unit in metres via QGIS (or as given by
    use_epsg_units), or None when neither knows the code."""
    given = _GIVEN_EPSG.get(int(code)) if str(code).strip().lstrip("-").isdigit() else None
    if given is not None and given[0]:
        return given[0]
    try:
        from qgis.core import Qgis, QgsCoordinateReferenceSystem, QgsUnitTypes
    except Exception:
        return None
    try:
        crs = QgsCoordinateReferenceSystem(f"EPSG:{int(code)}")
        if not crs.isValid() or crs.isGeographic():
            return None
        # Before QGIS 3.40, mapUnits() gives US survey feet (and other
        # historical feet) as the international foot (about 2 mm per km
        # off). The unit factor of the CRS definition is exact: read it
        # first, and fall back on mapUnits() when it cannot be read.
        try:
            try:
                variant = Qgis.CrsWktVariant.Wkt2_2019
            except AttributeError:           # QGIS before 3.36
                variant = QgsCoordinateReferenceSystem.WKT2_2019
            root = _parse_wkt(crs.toWkt(variant))
            if root is not None:
                coordinate = _find_node(root, _PROJECTED | _LOCAL)
                if coordinate is None:
                    coordinate = _find_node(root, _VERTICAL)
                    # A vertical part of a CRS whose plan is in degrees: not ours to read.
                    if coordinate is not None and _find_node(root, _GEOGRAPHIC) is not None:
                        return None
                factor = _find_unit_factor(coordinate) if coordinate is not None else None
                if factor is not None:
                    return factor
        except Exception:
            _LOG.debug("QGIS gave no readable definition for EPSG:%s", code, exc_info=True)
        unit = crs.mapUnits()
        metres = Qgis.DistanceUnit.Meters  # QGIS 3.30+
        factor = float(QgsUnitTypes.fromUnitToUnitFactor(unit, metres))
        return factor if factor > 0 else None
    except Exception:
        return None


def _epsg_vertical_down(code: int) -> bool:
    """True when the axis of the EPSG vertical CRS ``code`` points down (a
    depth CRS such as EPSG:5715 "MSL depth"). Inside QGIS, as its unit is
    read (_epsg_crs_unit_factor): from the definition QGIS (PROJ) gives for
    the code, read with the WKT reader of this module; outside QGIS (the
    unit tests, the tools), as pyproj reads it (axis_info direction). False
    when the code is not known. A code given by use_epsg_units is read from
    there."""
    given = _GIVEN_EPSG.get(int(code)) if str(code).strip().lstrip("-").isdigit() else None
    if given is not None:
        return given[1]
    try:
        from qgis.core import QgsCoordinateReferenceSystem
    except Exception:
        QgsCoordinateReferenceSystem = None
    if QgsCoordinateReferenceSystem is not None:
        try:
            crs = QgsCoordinateReferenceSystem(f"EPSG:{int(code)}")
            if not crs.isValid():
                return False
            try:
                from qgis.core import Qgis
                variant = Qgis.CrsWktVariant.Wkt2_2019
            except AttributeError:           # QGIS before 3.36
                variant = QgsCoordinateReferenceSystem.WKT2_2019
            root = _parse_wkt(crs.toWkt(variant))
            vertical = _find_node(root, _VERTICAL) if root is not None else None
            return bool(vertical is not None and _vertical_points_down(vertical))
        except Exception:
            _LOG.debug("QGIS could not read EPSG:%s", code, exc_info=True)
            return False
    try:
        from pyproj import CRS
        axes = CRS.from_epsg(int(code)).axis_info
        return bool(axes) and str(axes[-1].direction).strip().lower() == "down"
    except Exception:
        _LOG.debug("pyproj could not read EPSG:%s", code, exc_info=True)
        return False


def units_from_geokeys(keys: dict) -> Optional[LinearUnits]:
    """Read the units from GeoTIFF SHORT keys (``{key id: value}``).

    Uses ProjLinearUnitsGeoKey (3076) and VerticalUnitsGeoKey (4099);
    falls back to the EPSG CRS codes (3072, 4096) through QGIS.
    """
    if not keys:
        return None
    model_type = keys.get(1024)  # 1 projected, 2 geographic, 3 geocentric
    projected_code = keys.get(3072)
    if model_type == 2 and projected_code in (None, 0, 32767):
        return LinearUnits(1.0, 1.0, "GeoTIFF keys: geographic CRS", angular=True)

    xy = None
    parts = []
    if keys.get(3076) in _EPSG_LINEAR_UNIT_FACTORS:
        xy = _EPSG_LINEAR_UNIT_FACTORS[keys[3076]]
        parts.append(f"ProjLinearUnitsGeoKey {keys[3076]} ({unit_label(xy)})")
    elif projected_code not in (None, 0, 32767):
        xy = _epsg_crs_unit_factor(projected_code)
        if xy is not None:
            parts.append(f"EPSG:{projected_code} ({unit_label(xy)})")
    if xy is None:
        return None

    z = None
    if keys.get(4099) in _EPSG_LINEAR_UNIT_FACTORS:
        z = _EPSG_LINEAR_UNIT_FACTORS[keys[4099]]
        parts.append(f"VerticalUnitsGeoKey {keys[4099]} ({unit_label(z)})")
    vertical_code = keys.get(4096)
    if z is None and vertical_code not in (None, 0, 32767):
        z = _epsg_crs_unit_factor(vertical_code)
        if z is None:
            raise ValueError(f"Cannot resolve units of vertical EPSG:{vertical_code}; select explicit input units.")
        parts.append(f"vertical EPSG:{vertical_code} ({unit_label(z)})")
    if z is None:
        z = xy
        parts.append("no vertical CRS/unit key, Z assumed in the same unit")
    elif vertical_code not in (None, 0, 32767) and _epsg_vertical_down(vertical_code):
        # The vertical CRS measures depth (its axis points down): heights are -Z.
        z = -z
        parts.append(f"the axis of vertical EPSG:{vertical_code} points down (depth)")
    return LinearUnits(xy, z, "GeoTIFF keys: " + ", ".join(parts))


# ---------------------------------------------------------------------------
# LAS header access (laspy objects, duck-typed so tests can stub them)
# ---------------------------------------------------------------------------

def _header_vlrs(header) -> list:
    vlrs = []
    for attr in ("vlrs", "evlrs"):
        try:
            vlrs.extend(list(getattr(header, attr, None) or []))
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
    return vlrs


def _header_wkt(header) -> Optional[str]:
    for vlr in _header_vlrs(header):
        is_wkt = type(vlr).__name__ == "WktCoordinateSystemVlr" or (
            str(getattr(vlr, "user_id", "")).strip("\x00") == "LASF_Projection"
            and getattr(vlr, "record_id", None) == 2112
        )
        if not is_wkt:
            continue
        text = getattr(vlr, "string", None)
        if text:
            return str(text)
        raw = getattr(vlr, "record_data", None)
        if raw:
            try:
                return bytes(raw).decode("utf-8", errors="ignore").strip("\x00")
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
    return None


def _header_geokeys(header) -> dict:
    for vlr in _header_vlrs(header):
        if type(vlr).__name__ != "GeoKeyDirectoryVlr":
            continue
        keys = {}
        for entry in getattr(vlr, "geo_keys", []) or []:
            try:
                if int(entry.tiff_tag_location) == 0:
                    keys[int(entry.id)] = int(entry.value_offset)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
                continue
        return keys
    return {}


def detect_linear_units(header) -> LinearUnits:
    """Units of a laspy header: WKT first, then GeoTIFF keys, else metres."""
    wkt = _header_wkt(header)
    if wkt:
        units = units_from_wkt(wkt)
        if units is not None:
            return units
    keys = _header_geokeys(header)
    if keys:
        units = units_from_geokeys(keys)
        if units is not None:
            return units
    if wkt or keys:
        return LinearUnits(
            1.0, 1.0,
            "the LAS header has a CRS but its unit could not be read; "
            "metres assumed",
            detected=False,
        )
    return LinearUnits(
        1.0, 1.0, "no CRS in the LAS header; metres assumed", detected=False,
    )


def resolve_units(header, override: Optional[str] = None) -> LinearUnits:
    """Units to use for ``header``: the user's override, else detection."""
    key = (override or "auto").strip().lower()
    try:
        detected = detect_linear_units(header)
    except ValueError:
        if key not in _OVERRIDE_FACTORS:
            raise
        # GeoTIFF angular checks precede vertical-unit resolution. An explicit
        # linear override can therefore repair unknown vertical units safely.
        detected = None
    if detected is not None and detected.angular:
        return detected
    if key in _OVERRIDE_FACTORS:
        factor = _OVERRIDE_FACTORS[key]
        conflict = ""
        if detected is not None and detected.detected and (
                abs(detected.xy_to_m - factor) > 1e-9 or abs(detected.z_unit_m - factor) > 1e-9):
            same = abs(detected.xy_to_m - detected.z_unit_m) < 1e-9
            stated = (unit_plural(detected.xy_to_m) if same
                      else f"{unit_plural(detected.xy_to_m)} (XY) and "
                           f"{unit_plural(detected.z_unit_m)} (Z)")
            forced = unit_plural(factor)
            conflict = (f"its CRS is in {stated}, but the input units are forced to "
                        f"{forced}: {forced} are used. If the CRS is right, set Input "
                        "units back to auto-detect and run again.")
        # The override names a unit, not a direction: a CRS whose vertical
        # axis points down (a depth) keeps it, and the model still gets -Z.
        down = detected is not None and detected.detected and detected.z_down
        return LinearUnits(
            factor, -factor if down else factor,
            f"user override: {unit_label(factor)}"
            + ("; the vertical axis of the CRS points down (depth)" if down else ""),
            conflict=conflict,
        )
    return detected
