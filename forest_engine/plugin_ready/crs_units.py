"""Coordinate reference system of a LAS/LAZ file: EPSG, WKT, horizontal and vertical units, written back to the LAZ.

The forest tools compute in metres (review finding F7: a file in US survey feet was measured as if in metres).
``resolve`` tells the factors that bring the file's coordinates to metres, or refuses when it cannot tell;
``write_crs`` puts the CRS into the output LAZ (finding F8). Works with pyproj when it is installed and without it
(WKT and GeoTIFF keys read directly), because the plugin's Python may not have pyproj.
"""
from __future__ import annotations

import dataclasses
import re
from typing import List, Optional, Tuple, Union

US_FOOT = 1200 / 3937
# GeoTIFF linear unit codes (ProjLinearUnitsGeoKey 3076, VerticalUnitsGeoKey 4099)
GEOKEY_UNITS = {9001: 1.0, 9002: 0.3048, 9003: US_FOOT, 9030: 1852.0, 9036: 1000.0, 9005: 0.3047972654,
                9014: 1.8288, 9035: 0.0254}


class CrsError(ValueError):
    """The CRS cannot be used as given (geographic, unknown units, or contradicting the file)."""


@dataclasses.dataclass
class CrsInfo:
    epsg: Optional[int] = None
    wkt: str = ""
    h_to_m: float = 1.0                 # file horizontal unit -> metres
    v_to_m: float = 1.0                 # file vertical unit -> metres
    unit_name: str = "metre"
    source: str = "none"                # where the CRS came from: file / argument / none
    notes: Tuple[str, ...] = ()

    @property
    def metric(self) -> bool:
        return abs(self.h_to_m - 1) < 1e-12 and abs(self.v_to_m - 1) < 1e-12

    def record(self) -> dict:
        return {"epsg": self.epsg, "source": self.source, "horizontal_unit_to_m": self.h_to_m,
                "vertical_unit_to_m": self.v_to_m, "unit": self.unit_name, "notes": list(self.notes)}


# ----------------------------------------------------------------------------- WKT without pyproj

def _parse_wkt(s: str):
    """WKT1/WKT2 -> nested (NAME, [children]); children are strings, numbers or nodes."""
    tokens = re.findall(r'"(?:[^"]|"")*"|[A-Za-z_][A-Za-z0-9_]*|[-+0-9.eE]+|[\[\](),]', s)
    pos = 0

    def node():
        nonlocal pos
        name = tokens[pos]; pos += 1
        kids = []
        if pos < len(tokens) and tokens[pos] in "[(":
            pos += 1
            while tokens[pos] not in "])":
                t = tokens[pos]
                if t == ",":
                    pos += 1
                elif t.startswith('"'):
                    kids.append(t[1:-1]); pos += 1
                elif re.match(r"[-+0-9.]", t):
                    kids.append(float(t)); pos += 1
                else:
                    kids.append(node())
            pos += 1
        return (name.upper(), kids)

    return node()


def _nodes(n, names):
    return [k for k in n[1] if isinstance(k, tuple) and k[0] in names]


def _unit_factor(n) -> Optional[float]:
    for u in _nodes(n, ("UNIT", "LENGTHUNIT")):
        nums = [k for k in u[1] if isinstance(k, float)]
        if nums:
            return nums[0]
    for ax in _nodes(n, ("AXIS",)):                          # WKT2: units on the axes
        f = _unit_factor(ax)
        if f:
            return f
    return None


def _units_from_wkt(wkt: str) -> Tuple[bool, Optional[float], Optional[float], str]:
    """(geographic, horizontal factor, vertical factor, name) from a WKT string."""
    root = _parse_wkt(wkt)
    parts = [root] + (_nodes(root, ("PROJCS", "PROJCRS", "PROJECTEDCRS", "GEOGCS", "GEOGCRS", "GEODCRS",
                                    "GEOGRAPHICCRS", "VERT_CS", "VERTCRS", "VERTICALCRS"))
                      if root[0] in ("COMPD_CS", "COMPOUNDCRS") else [])
    geographic, h, v, name = False, None, None, ""
    for p in parts:
        if p[0] in ("PROJCS", "PROJCRS", "PROJECTEDCRS"):
            h = _unit_factor(p)
            u = _nodes(p, ("UNIT", "LENGTHUNIT"))
            name = u[0][1][0] if u and u[0][1] else name
        elif p[0] in ("GEOGCS", "GEOGCRS", "GEODCRS", "GEOGRAPHICCRS"):
            geographic = True
        elif p[0] in ("VERT_CS", "VERTCRS", "VERTICALCRS"):
            v = _unit_factor(p)
    return geographic, h, v, name


# ----------------------------------------------------------------------------- reading the file

def _file_crs(las) -> Tuple[Optional[int], str, Optional[dict]]:
    """EPSG, WKT and GeoTIFF keys stored in the file's VLRs (no pyproj needed)."""
    epsg, wkt, keys = None, "", None
    for v in list(las.header.vlrs) + list(getattr(las, "evlrs", None) or []):
        cls = type(v).__name__
        if cls == "WktCoordinateSystemVlr":
            wkt = (v.string or "").strip("\0 ")
        elif cls == "GeoKeyDirectoryVlr":
            keys = {int(k.id): int(k.value_offset) for k in v.geo_keys if int(k.tiff_tag_location) == 0}
            epsg = keys.get(3072) or keys.get(2048) or epsg
            if epsg in (0, 32767):
                epsg = None
    if wkt:
        m = re.findall(r'(?:AUTHORITY|ID)\[\s*"EPSG"\s*,\s*"?(\d+)"?\s*\]\s*\]*\s*$', wkt)
        epsg = epsg or (int(m[-1]) if m else None)
    return epsg, wkt, keys


def _known_metric(epsg: int) -> bool:
    """Projected systems certain to be in metres, used only when pyproj is missing and the file names no unit:
    UTM (WGS 84, ETRS89, NAD83), ETRS89-LAEA/LCC, Web Mercator and a few national grids."""
    e = int(epsg)
    return (32601 <= e <= 32660 or 32701 <= e <= 32760 or 25828 <= e <= 25838 or 26901 <= e <= 26923
            or e in (3034, 3035, 3857, 2154, 31466, 31467, 31468, 31469, 28992, 27700, 3006, 2180, 2056, 5514, 3067,
                     3301, 3346, 3059, 2100, 3763, 25829, 23031, 23032, 23033, 4087))


def _pyproj():
    try:
        import pyproj
        return pyproj
    except Exception:
        return None


def _from_pyproj(crs) -> Tuple[bool, float, Optional[float], str]:
    if crs.is_geographic:
        return True, 1.0, None, "degree"
    sub = crs.sub_crs_list or [crs]
    hor = sub[0]
    ax = hor.axis_info[0]
    v = None
    if len(sub) > 1 and sub[1].axis_info:
        v = sub[1].axis_info[0].unit_conversion_factor
    return False, ax.unit_conversion_factor, v, ax.unit_name


def resolve(las=None, epsg: Optional[int] = None, wkt: str = "",
            units: Optional[Union[str, Tuple[float, float]]] = None) -> CrsInfo:
    """CRS of the outputs and the unit factors for processing in metres.

    ``epsg``/``wkt`` given by the caller (the plugin passes its layer's CRS) are used when the file has none, and
    must agree with the file when it has one. ``units`` overrides the unit factors: "m", "ft", "us-ft" or
    (horizontal, vertical) metres per unit. Raises ``CrsError`` for a geographic CRS (degrees cannot be measured in)
    and when the units cannot be told (pyproj missing and no unit in the file)."""
    f_epsg, f_wkt, keys = _file_crs(las) if las is not None else (None, "", None)
    notes: List[str] = []
    if f_epsg and epsg and int(epsg) != int(f_epsg):
        raise CrsError(f"EPSG {epsg} given, but the file states EPSG {f_epsg}: reproject the file, or leave the "
                       "EPSG out to use the file's CRS")
    info = CrsInfo(epsg=int(f_epsg or epsg) if (f_epsg or epsg) else None, wkt=f_wkt or wkt or "",
                   source="file" if (f_epsg or f_wkt or keys) else ("argument" if (epsg or wkt) else "none"))
    if isinstance(units, str):
        f = {"m": 1.0, "ft": 0.3048, "us-ft": US_FOOT}[units]
        units = (f, f)
    if units is not None:
        info.h_to_m, info.v_to_m, info.unit_name = float(units[0]), float(units[1]), "given"
        notes.append("units given by the caller")
        info.notes = tuple(notes)
        return info
    geographic, h, v, name = False, None, None, ""
    pp = _pyproj()
    if pp is not None and (info.wkt or info.epsg):
        crs = pp.CRS.from_user_input(info.wkt or f"EPSG:{info.epsg}")
        geographic, h, v, name = _from_pyproj(crs)
        if not info.wkt:
            info.wkt = crs.to_wkt()
        info.epsg = info.epsg or crs.to_epsg()
    elif info.wkt:
        geographic, h, v, name = _units_from_wkt(info.wkt)
    elif keys:
        geographic = keys.get(1024) == 2
        h = GEOKEY_UNITS.get(keys.get(3076, 0))
        v = GEOKEY_UNITS.get(keys.get(4099, 0))
        name = {1.0: "metre", 0.3048: "foot", US_FOOT: "US survey foot"}.get(h, "") if h else ""
    if h is None and info.epsg and 4000 <= int(info.epsg) < 5000:   # EPSG's geographic CRS range
        geographic = True
    if h is None and not geographic and info.epsg and _known_metric(info.epsg):
        h, name = 1.0, "metre"
        notes.append("units from the built-in list of metric EPSG codes")
    if info.source == "none":
        notes.append("no CRS: coordinates taken as metres")
        info.notes = tuple(notes)
        return info
    if geographic:
        raise CrsError("the CRS is geographic (degrees): reproject the file to a projected CRS in metres or feet")
    if h is None:
        raise CrsError(f"cannot tell the units of {'EPSG ' + str(info.epsg) if info.epsg else 'the CRS'} without "
                       "pyproj: pass units ('m', 'ft', 'us-ft')")
    if v is None:
        v = h
        notes.append("no vertical CRS: heights taken in the horizontal unit")
    info.h_to_m, info.v_to_m, info.unit_name = float(h), float(v), name or ""
    info.notes = tuple(notes)
    return info


# ----------------------------------------------------------------------------- writing the LAZ

def write_crs(las, info: CrsInfo) -> str:
    """Puts the CRS into ``las`` when the file has none; returns what was done. Leaves a file's own CRS alone."""
    epsg, wkt, keys = _file_crs(las)
    if epsg or wkt or keys:
        return "file's own CRS kept"
    if info.source == "none":
        return "no CRS"
    pp = _pyproj()
    if pp is not None:
        las.header.add_crs(pp.CRS.from_user_input(info.wkt or f"EPSG:{info.epsg}"))
        return "CRS added"
    from laspy.vlrs.known import GeoKeyDirectoryVlr, GeoKeyEntryStruct, WktCoordinateSystemVlr
    new = las.header.version.minor >= 4 or las.header.point_format.id >= 6
    if new:
        if not info.wkt:
            raise CrsError("a LAS 1.4 file needs the CRS as WKT: pass crs_wkt (pyproj is not installed)")
        las.header.vlrs.append(WktCoordinateSystemVlr(info.wkt))
        las.header.global_encoding.wkt = True
        return "CRS added (WKT)"
    if not info.epsg:
        raise CrsError("an EPSG code is needed to write GeoTIFF keys (pyproj is not installed)")
    vlr = GeoKeyDirectoryVlr()
    vlr.geo_keys.clear()        # 1.5.1: laspy starts the directory with one empty entry, which QGIS cannot read
    entries =[(1024, 1), (1025, 1), (3072, int(info.epsg))]
    for k, val in entries:
        e = GeoKeyEntryStruct()
        e.id, e.tiff_tag_location, e.count, e.value_offset = k, 0, 1, val
        vlr.geo_keys.append(e)
    vlr.geo_keys_header.number_of_keys = len(entries)
    las.header.vlrs.append(vlr)
    return "CRS added (GeoTIFF keys)"
