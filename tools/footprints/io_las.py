"""Point cloud ingest (Stage 0)."""
from __future__ import annotations

import logging

from dataclasses import dataclass, field
from pathlib import Path
import datetime as _dt

import numpy as np
import laspy

# origin of GPS adjusted standard time (GPS week time is ambiguous -> ignored)
_GPS_ORIGIN = _dt.datetime(1980, 1, 6, tzinfo=_dt.timezone.utc)

_LOG = logging.getLogger(__name__)


class EmptySelection(ValueError):
    """The file, or the requested box of it, holds no points."""


class LasFileError(Exception):
    """A LAS / LAZ file that cannot be used as it is. The message names the file and says why.
    Not a ValueError: a reader that skips a file without points (EmptySelection) must not skip
    a file that is damaged."""


# ---------------------------------------------------------------------------- the unit of Z
_NOT_A_CODE = (None, 0, 32767)        # GeoTIFF key values meaning "no code" / "user defined"
Z_ADVICE = ("Heights are computed in metres, so the unit of Z must be known. Write a vertical CRS "
            "with a known unit into the file, or declare the CRS of the file wrong and give the right "
            "one (--crs-override with --epsg; in QGIS: 'The CRS in the file is wrong' with the CRS): "
            "Z is then read in the unit of that CRS.")


@dataclass
class Vertical:
    """What a file says about its heights: the vertical CRS and the unit of Z.

    declared: the header states a unit for Z (a vertical CRS, a third axis, or the GeoTIFF
    vertical keys); when it states none, Z is taken to be in the unit of X and Y (metres in a
    CRS in metres, feet in a CRS in feet). to_metre: the length of one unit of Z in metres.
    crs: the vertical CRS (pyproj) when the header names one. datum, datum_code: the vertical
    datum the heights refer to (its name, and its EPSG code when it has one); None when the
    header names none (no vertical CRS, or a unit alone).
    down: the vertical axis of the CRS points down (a depth, as EPSG:5715 "MSL depth"): a
    larger Z is lower. The heights are then -Z; `factor` is the signed factor that turns the Z
    of the file into a height in metres pointing up."""
    declared: bool = False
    unit: str | None = None
    to_metre: float = 1.0
    name: str | None = None
    epsg: int | None = None
    source: str = "no vertical unit in the header"
    crs: object = None
    datum: str | None = None
    datum_code: int | None = None
    down: bool = False

    @property
    def factor(self) -> float:
        """Z of the file times this is the height in metres, pointing up."""
        return -self.to_metre if self.down else self.to_metre

    @property
    def axis(self) -> str:
        return "down" if self.down else "up"

    def same_datum(self, other: "Vertical") -> bool:
        """The heights of the two can be put together: the same vertical datum, whatever the
        unit (Z is converted to metres for each file), or one of them names no datum (it is
        then taken to share the other's). By the code of the datum when both have one, else by
        its name."""
        if self.datum is None or other.datum is None:
            return True
        if self.datum_code is not None and other.datum_code is not None:
            return self.datum_code == other.datum_code
        return " ".join(self.datum.casefold().split()) == " ".join(other.datum.casefold().split())

    def datum_label(self) -> str:
        if self.datum is None:
            return "no vertical datum named"
        return self.datum + (f" (EPSG:{self.datum_code})" if self.datum_code else "")

    @property
    def metric(self) -> bool:
        return abs(self.to_metre - 1.0) < 1e-12

    def same(self, other: "Vertical") -> bool:
        """The same vertical CRS (or the same unit, when neither names a CRS)."""
        if self.declared != other.declared:
            return False
        if not self.declared:
            return True
        if abs(self.to_metre - other.to_metre) > 1e-12 * max(self.to_metre, other.to_metre):
            return False
        if self.down != other.down:
            return False
        if (self.crs is None) != (other.crs is None):
            return False
        if self.crs is None:
            return True
        if self.epsg is not None and self.epsg == other.epsg:
            return True
        try:
            return bool(self.crs.equals(other.crs, ignore_axis_order=True))
        except Exception:
            return False

    def label(self) -> str:
        if not self.declared:
            return "no vertical CRS"
        what = self.name or "unit of Z only"
        code = f"EPSG:{self.epsg}, " if self.epsg else ""
        return f"{what} ({code}{self.unit}{', axis pointing down' if self.down else ''})"

    def record(self) -> dict:
        return dict(declared=self.declared, unit=self.unit, to_metre=self.to_metre, axis=self.axis,
                    vertical_crs=self.name, vertical_epsg=self.epsg, vertical_datum=self.datum,
                    vertical_datum_epsg=self.datum_code, source=self.source)


def horizontal_unit(crs) -> tuple[str, float | None]:
    """(name, length in metres) of the unit of X and Y of a pyproj CRS, from its horizontal
    part. The length is None when the coordinates are not lengths (a geographic CRS: degrees),
    when the two axes differ, or when the unit is not known; ("", None) without a CRS."""
    import math
    if crs is None:
        return "", None
    h = crs = _unbound(crs)
    if crs.is_compound:
        for c in crs.sub_crs_list:
            if c.is_projected or c.is_geographic:
                h = _unbound(c)
                break
    axes = list(h.axis_info[:2])
    unit = (axes[0].unit_name or "") if axes else ""
    if not h.is_projected or len(axes) < 2:
        return unit, None
    try:
        f0, f1 = float(axes[0].unit_conversion_factor), float(axes[1].unit_conversion_factor)
    except (TypeError, ValueError):
        return unit, None
    if not (math.isfinite(f0) and f0 > 0 and f0 == f1):
        return unit, None
    return unit, f0


def _axis_vertical(axis, name, epsg, source, crs, file_name: str) -> Vertical:
    import math
    factor = getattr(axis, "unit_conversion_factor", None)
    unit = getattr(axis, "unit_name", None) or "unknown"
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        factor = float("nan")
    if not math.isfinite(factor) or factor <= 0:
        raise LasFileError(f"{file_name}: the CRS in its header declares heights ({name}) in a unit that "
                           f"cannot be determined (unit: {unit}). {Z_ADVICE}")
    # the direction of the axis, as pyproj reads it: "up" for a height, "down" for a depth
    down = str(getattr(axis, "direction", "") or "").strip().lower() == "down"
    return Vertical(True, unit, factor, name, epsg, source, crs, down=down)


def _geo_keys(hdr) -> dict:
    """The SHORT GeoTIFF keys of the header ({key id: value}); {} when it has none."""
    keys = {}
    for vlr in list(getattr(hdr, "vlrs", None) or []):
        if type(vlr).__name__ != "GeoKeyDirectoryVlr":
            continue
        for entry in getattr(vlr, "geo_keys", None) or []:
            try:
                if int(entry.tiff_tag_location) == 0:
                    keys[int(entry.id)] = int(entry.value_offset)
            except (TypeError, ValueError, AttributeError):
                continue
    return keys


def _has_wkt(hdr) -> bool:
    records = list(getattr(hdr, "vlrs", None) or []) + list(getattr(hdr, "evlrs", None) or [])
    return any(type(v).__name__ == "WktCoordinateSystemVlr" for v in records)


def _datum_of(crs, epsg=None) -> tuple[str | None, int | None]:
    """(name, EPSG code or None) of the datum of a CRS. A CRS read from WKT has lost the code of
    its datum: it is taken from the EPSG definition of the CRS when the CRS is recognised."""
    try:
        datum = crs.datum
        name = datum.name if datum is not None else None
        code = ((datum.to_json_dict() if datum is not None else {}).get("id") or {}).get("code")
        if code is None and epsg:
            from pyproj import CRS
            code = (CRS.from_epsg(int(epsg)).datum.to_json_dict().get("id") or {}).get("code")
        return name, (int(code) if code is not None else None)
    except Exception:
        return None, None


def _unbound(crs):
    """The CRS itself when it comes with a transformation to another CRS (a vertical CRS written
    with its geoid grid, a CRS with TOWGS84): its unit, its code and its datum are those of the
    CRS inside."""
    for _ in range(4):
        inner = getattr(crs, "source_crs", None) if getattr(crs, "is_bound", False) else None
        if inner is None:
            break
        crs = inner
    return crs


def _with_datum(v: Vertical, name, code) -> Vertical:
    v.datum, v.datum_code = name, code
    return v


def crs_vertical(crs, file_name: str = "the CRS given", source: str = "CRS") -> Vertical:
    """The unit of the heights of a pyproj CRS: its vertical CRS when it is compound, else its
    third axis when it has one; no declaration for a CRS of two axes."""
    if crs is None:
        return Vertical()
    crs = _unbound(crs)
    if crs.is_compound:
        for c in crs.sub_crs_list:
            if c.is_vertical:
                c = _unbound(c)
                if not c.axis_info:
                    raise LasFileError(f"{file_name}: the CRS in its header declares a vertical CRS ({c.name}) "
                                       f"without a unit. {Z_ADVICE}")
                code = c.to_epsg()
                return _with_datum(_axis_vertical(c.axis_info[0], c.name, code, f"vertical CRS of the {source}",
                                                  c, file_name), *_datum_of(c, code))
    if crs.is_vertical and crs.axis_info:
        code = crs.to_epsg()
        return _with_datum(_axis_vertical(crs.axis_info[0], crs.name, code, f"vertical CRS of the {source}", crs,
                                          file_name), *_datum_of(crs, code))
    if len(crs.axis_info) >= 3:
        # heights above the ellipsoid of the datum of the CRS
        axis = crs.axis_info[2]
        name, _code = _datum_of(crs)
        return _with_datum(_axis_vertical(axis, f"{crs.name}, {axis.name}".strip(), None,
                                          f"third axis of the {source}", None, file_name),
                           f"ellipsoid of {name}" if name else None, None)
    return Vertical()


def header_vertical(hdr, file_name: str) -> Vertical:
    """What a LAS header says about the unit of Z: the vertical CRS of its CRS (or its third
    axis), else the GeoTIFF keys VerticalUnitsGeoKey (4099) and VerticalCSTypeGeoKey (4096) of a
    file without a WKT record. LasFileError when a unit is declared but cannot be determined."""
    try:
        crs = hdr.parse_crs()
    except Exception:
        crs = None
    found = crs_vertical(crs, file_name, "header (WKT)" if _has_wkt(hdr) else "header")
    if found.declared or _has_wkt(hdr):
        return found
    keys = _geo_keys(hdr)
    unit_code, crs_code = keys.get(4099), keys.get(4096)
    by_unit = by_crs = None
    if unit_code not in _NOT_A_CODE:
        from pyproj.database import get_units_map
        units = {str(u.code): u for u in get_units_map(auth_name="EPSG", category="linear").values()}
        unit = units.get(str(unit_code))
        if unit is None:
            # an EPSG unit code that is not a length (or not a code at all)
            raise LasFileError(f"{file_name}: its header gives the unit of Z as the code {unit_code} "
                               f"(VerticalUnitsGeoKey), which is not a known unit of length. {Z_ADVICE}")
        by_unit = _axis_vertical(type("Axis", (), dict(unit_conversion_factor=unit.conv_factor,
                                                       unit_name=unit.name))(),
                                 None, None, "GeoTIFF keys of the header (VerticalUnitsGeoKey)", None, file_name)
    if crs_code not in _NOT_A_CODE:
        from pyproj import CRS
        try:
            v = CRS.from_epsg(int(crs_code))
            by_crs = crs_vertical(v, file_name, "GeoTIFF keys of the header (VerticalCSTypeGeoKey)")
        except LasFileError:
            raise
        except Exception:
            v = None
        if by_crs is None or not by_crs.declared:
            if by_unit is None:
                raise LasFileError(f"{file_name}: its header names the vertical CRS EPSG:{crs_code} "
                                   f"(VerticalCSTypeGeoKey), whose unit cannot be determined. {Z_ADVICE}")
            by_crs = None
    if by_unit is not None and by_crs is not None:
        if abs(by_unit.to_metre - by_crs.to_metre) > 1e-12:
            raise LasFileError(f"{file_name}: its header gives two different units for Z: {by_unit.unit} "
                               f"(VerticalUnitsGeoKey) and {by_crs.unit} (vertical CRS EPSG:{crs_code}). "
                               f"{Z_ADVICE}")
        return by_crs
    return by_crs or by_unit or Vertical()


# ---------------------------------------------------------------------------- reading a file
def _open(path: Path):
    """laspy.open with a message naming the file when it cannot be opened (a compressed file
    that was cut short fails here: its chunk table is at the end)."""
    try:
        return laspy.open(path)
    except (OSError, MemoryError):                        # not found, no permission: said as it is
        raise
    except Exception as ex:
        raise LasFileError(f"{path.name} cannot be read as a LAS / LAZ file ({type(ex).__name__}: {ex}). "
                           "The file is damaged or incomplete (cut during a copy or a download?): get a "
                           "complete copy.") from ex


def check_storage(hdr, path: Path) -> None:
    """An uncompressed LAS file must hold every point record its header declares: the size of
    the file is compared with the place the declared records take. Nothing is read. A
    compressed file (LAZ) cannot be checked this way; read_las counts its records."""
    if getattr(hdr, "are_points_compressed", False):
        return
    declared = int(hdr.point_count)
    size, start = int(hdr.point_format.size), int(hdr.offset_to_point_data)
    have = Path(path).stat().st_size
    if size <= 0 or have >= start + declared * size:
        return
    room = max(0, have - start) // size
    raise LasFileError(f"{Path(path).name} is incomplete: its header declares {declared:,} points, but the file "
                       f"({have:,} bytes) has room for {room:,} only. It was probably cut during a copy or "
                       "a download: get a complete copy.")


def las_check(path: str | Path) -> None:
    """Refuse (LasFileError) a file that cannot be opened, or an uncompressed LAS that is
    shorter than its header says. Only the header is read."""
    path = Path(path)
    with _open(path) as fh:
        check_storage(fh.header, path)


def las_vertical(path: str | Path) -> Vertical:
    """What the header of a LAS/LAZ/COPC file says about the unit of Z (no points are read)."""
    path = Path(path)
    with _open(path) as fh:
        return header_vertical(fh.header, path.name)


@dataclass
class PointCloud:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    cls: np.ndarray
    return_number: np.ndarray
    number_of_returns: np.ndarray
    gps_time: np.ndarray | None = None
    crs_wkt: str | None = None
    source: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.x)

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    @property
    def xyz(self) -> np.ndarray:
        return np.column_stack([self.x, self.y, self.z])

    def subset(self, mask: np.ndarray) -> "PointCloud":
        g = None if self.gps_time is None else self.gps_time[mask]
        return PointCloud(self.x[mask], self.y[mask], self.z[mask], self.cls[mask],
                          self.return_number[mask], self.number_of_returns[mask],
                          g, self.crs_wkt, self.source, dict(self.meta))

    @staticmethod
    def concat(clouds: list["PointCloud"]) -> "PointCloud":
        clouds = [c for c in clouds if len(c)]
        if not clouds:
            raise ValueError("no points")
        g = None
        if all(c.gps_time is not None for c in clouds):
            g = np.concatenate([c.gps_time for c in clouds])
        return PointCloud(
            np.concatenate([c.x for c in clouds]), np.concatenate([c.y for c in clouds]),
            np.concatenate([c.z for c in clouds]), np.concatenate([c.cls for c in clouds]),
            np.concatenate([c.return_number for c in clouds]),
            np.concatenate([c.number_of_returns for c in clouds]), g,
            clouds[0].crs_wkt, clouds[0].source, dict(clouds[0].meta))

    def bounds(self) -> tuple[float, float, float, float]:
        return float(self.x.min()), float(self.y.min()), float(self.x.max()), float(self.y.max())

    def date_range(self) -> tuple[str | None, str | None]:
        """Acquisition date range from adjusted GPS standard time, if present."""
        if self.gps_time is None or len(self.gps_time) == 0:
            return None, None
        t0, t1 = np.nanmin(self.gps_time), np.nanmax(self.gps_time)
        if t0 < 1e7:  # GPS week seconds: no absolute date
            return None, None
        f = lambda t: (_GPS_ORIGIN + _dt.timedelta(seconds=float(t) + 1e9)).date().isoformat()
        return f(t0), f(t1)


def _is_copc(hdr) -> bool:
    return any(getattr(v, "user_id", "") == "copc" for v in (hdr.vlrs or []))


def las_crs(path: str | Path) -> str | None:
    """CRS of a LAS/LAZ/COPC file as WKT, from its header (no points are read); None if absent."""
    with _open(Path(path)) as fh:
        try:
            c = fh.header.parse_crs()
            return c.to_wkt() if c is not None else None
        except Exception:
            return None


def las_count(path: str | Path) -> int:
    """Number of point records of a LAS/LAZ/COPC file, from its header."""
    with _open(Path(path)) as fh:
        return int(fh.header.point_count)


def las_bounds(path: str | Path) -> tuple[float, float, float, float]:
    """Bounds of the points of a LAS/LAZ/COPC file, from its header (no points are read)."""
    with _open(Path(path)) as fh:
        h = fh.header
        return float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1])


def read_las(path: str | Path, bbox: tuple[float, float, float, float] | None = None,
             classes: list[int] | None = None, chunk: int = 5_000_000,
             z_to_metre: float | None = None, xy_to_metre: float | None = None) -> PointCloud:
    """Read a LAS/LAZ/COPC file in metres, optionally clipped to bbox and class list.

    COPC files are read through their spatial index (a bbox query reads only the needed nodes;
    sequential decompression of some national COPC tiles fails in lazrs). Withheld and synthetic
    returns are dropped: they are not measurements.

    The points are returned in metres, whatever the unit of the file: X and Y are multiplied
    by `xy_to_metre`, by default the length of the unit of the CRS in the header (1 without a
    CRS), and Z by `z_to_metre`, by default the signed factor of the vertical CRS the header
    declares (Vertical.factor, see header_vertical; the unit of X and Y when it declares none).
    The factor is negative for a vertical axis that points down (a depth): Z is then turned
    into a height, so that the heights read always point up. `bbox` is in metres too: it is
    applied to the converted coordinates.

    A file read from its first record to its last must give the number of records its header
    declares (counted before the box and the classes are applied): LasFileError otherwise, with
    the file and both numbers. An uncompressed LAS shorter than its header says is refused
    before any point is read."""
    path = Path(path)
    parts: list[PointCloud] = []
    with _open(path) as fh:
        hdr = fh.header
        check_storage(hdr, path)
        declared = int(hdr.point_count)
        crs = c = None
        try:
            c = hdr.parse_crs()
            crs = c.to_wkt() if c is not None else None
        except Exception:
            crs = None
        xf = float((horizontal_unit(c)[1] or 1.0) if xy_to_metre is None else xy_to_metre)
        if z_to_metre is None:
            v = header_vertical(hdr, path.name)
            zf = float(v.factor if v.declared else xf)
        else:
            zf = float(z_to_metre)
        has_gps = "gps_time" in hdr.point_format.dimension_names
        copc = _is_copc(hdr)
        mins, maxs = np.asarray(hdr.mins[:2], float), np.asarray(hdr.maxs[:2], float)

    def take(pts):
        x = np.asarray(pts.x, dtype=np.float64)
        y = np.asarray(pts.y, dtype=np.float64)
        if xf != 1.0:
            x, y = x * xf, y * xf
        m = np.ones(len(x), bool)
        if bbox is not None:
            m &= (x >= bbox[0]) & (y >= bbox[1]) & (x <= bbox[2]) & (y <= bbox[3])
        cl = np.asarray(pts.classification, dtype=np.uint8)
        if classes is not None:
            m &= np.isin(cl, classes)
        for flag in ("withheld", "synthetic"):
            try:
                m &= ~np.asarray(getattr(pts, flag), bool)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        if not m.any():
            return
        z = np.asarray(pts.z, dtype=np.float64)[m]
        if zf != 1.0:
            z = z * zf
        parts.append(PointCloud(
            x[m], y[m], z, cl[m],
            np.asarray(pts.return_number, dtype=np.uint8)[m],
            np.asarray(pts.number_of_returns, dtype=np.uint8)[m],
            np.asarray(pts.gps_time, dtype=np.float64)[m] if has_gps else None,
            crs, path.name))

    done = False
    if copc:
        try:
            from laspy import CopcReader, Bounds
            # the index of the file is in the unit of the file
            lo = np.array(bbox[:2], float) / xf if bbox is not None else mins
            hi = np.array(bbox[2:], float) / xf if bbox is not None else maxs
            with CopcReader.open(path) as r:
                take(r.query(Bounds(mins=lo, maxs=hi)))
            done = True
        except Exception:
            parts.clear()
    if not done:
        got = 0
        with _open(path) as fh:
            chunks = iter(fh.chunk_iterator(chunk))
            while True:
                try:
                    pts = next(chunks)
                except StopIteration:
                    break
                except MemoryError:
                    raise
                except Exception as ex:
                    raise LasFileError(f"{path.name} could not be read to its end: reading stopped after "
                                       f"{got:,} of the {declared:,} points its header declares "
                                       f"({type(ex).__name__}: {ex}). The file is damaged or incomplete: get "
                                       "a complete copy.") from ex
                got += len(pts)                           # before the box and the classes
                take(pts)
        if got != declared:
            raise LasFileError(f"{path.name} is incomplete: its header declares {declared:,} points, but "
                               f"{got:,} were read. It was probably cut during a copy or a download: get a "
                               "complete copy.")
    if not parts:
        raise EmptySelection(f"{path}: no points in selection")
    pc = PointCloud.concat(parts)
    pc.crs_wkt = crs
    pc.source = path.name
    return pc


def write_las(pc: PointCloud, path: str | Path, epsg: int | None = None,
              extra: dict[str, np.ndarray] | None = None) -> None:
    """Write a PointCloud (used by the synthetic generator and debug output)."""
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = [np.floor(pc.x.min()), np.floor(pc.y.min()), np.floor(pc.z.min())]
    hdr.scales = [0.001, 0.001, 0.001]
    if epsg:
        from pyproj import CRS
        hdr.add_crs(CRS.from_epsg(epsg))
    if extra:
        for k, v in extra.items():
            hdr.add_extra_dim(laspy.ExtraBytesParams(name=k, type=v.dtype))
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = pc.x, pc.y, pc.z
    las.classification = pc.cls
    las.return_number = pc.return_number
    las.number_of_returns = pc.number_of_returns
    if pc.gps_time is not None:
        las.gps_time = pc.gps_time
    if extra:
        for k, v in extra.items():
            setattr(las, k, v)
    las.write(str(path))
