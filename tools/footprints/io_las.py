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
    with laspy.open(Path(path)) as fh:
        try:
            c = fh.header.parse_crs()
            return c.to_wkt() if c is not None else None
        except Exception:
            return None


def las_count(path: str | Path) -> int:
    """Number of point records of a LAS/LAZ/COPC file, from its header."""
    with laspy.open(Path(path)) as fh:
        return int(fh.header.point_count)


def las_bounds(path: str | Path) -> tuple[float, float, float, float]:
    """Bounds of the points of a LAS/LAZ/COPC file, from its header (no points are read)."""
    with laspy.open(Path(path)) as fh:
        h = fh.header
        return float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1])


def read_las(path: str | Path, bbox: tuple[float, float, float, float] | None = None,
             classes: list[int] | None = None, chunk: int = 5_000_000) -> PointCloud:
    """Read a LAS/LAZ/COPC file, optionally clipped to bbox and class list.

    COPC files are read through their spatial index (a bbox query reads only the needed nodes;
    sequential decompression of some national COPC tiles fails in lazrs). Withheld and synthetic
    returns are dropped: they are not measurements."""
    path = Path(path)
    parts: list[PointCloud] = []
    with laspy.open(path) as fh:
        hdr = fh.header
        crs = None
        try:
            c = hdr.parse_crs()
            crs = c.to_wkt() if c is not None else None
        except Exception:
            crs = None
        has_gps = "gps_time" in hdr.point_format.dimension_names
        copc = _is_copc(hdr)
        mins, maxs = np.asarray(hdr.mins[:2], float), np.asarray(hdr.maxs[:2], float)

    def take(pts):
        x = np.asarray(pts.x, dtype=np.float64)
        y = np.asarray(pts.y, dtype=np.float64)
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
        parts.append(PointCloud(
            x[m], y[m], np.asarray(pts.z, dtype=np.float64)[m], cl[m],
            np.asarray(pts.return_number, dtype=np.uint8)[m],
            np.asarray(pts.number_of_returns, dtype=np.uint8)[m],
            np.asarray(pts.gps_time, dtype=np.float64)[m] if has_gps else None,
            crs, path.name))

    done = False
    if copc:
        try:
            from laspy import CopcReader, Bounds
            lo = np.array(bbox[:2], float) if bbox is not None else mins
            hi = np.array(bbox[2:], float) if bbox is not None else maxs
            with CopcReader.open(path) as r:
                take(r.query(Bounds(mins=lo, maxs=hi)))
            done = True
        except Exception:
            parts.clear()
    if not done:
        with laspy.open(path) as fh:
            for pts in fh.chunk_iterator(chunk):
                take(pts)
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
