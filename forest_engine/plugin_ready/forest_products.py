"""Products of the forest tool, in the formats users and foresters use most, without GDAL.

Per tree  : stem position, DBH (cm, in), basal area, height, crown base (approx.), crown area and diameter,
            quality and flags  -> GeoPackage layers ``trees`` (points), ``crowns`` (polygons),
            ``stem_circles`` (DBH circles) + CSV
Per stand : stems/ha, basal area/ha, quadratic mean DBH, mean / Lorey / dominant height, DBH and height
            classes, measurement yield -> CSV + self-contained HTML report
Rasters   : DTM, DSM, CHM (GeoTIFF, float32, nodata -9999)

Pure numpy / scipy / sqlite3: the same code runs inside QGIS (which can also restyle the layers).
"""
from __future__ import annotations

import csv
import html
import json
import math
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial import ConvexHull

NODATA = -9999.0
INCH = 0.0254
FOOT = 0.3048


# ----------------------------------------------------------------------------- per-tree attributes

class Coverage:
    """Where the data are: occupied ``cell`` m cells, gaps up to ``close_m`` closed and inner holes filled (a sparse
    scan does not shrink the plot to its returns; review finding F9). Gives the covered area and the distance of
    any point to the edge of the data (edge flag of crowns, finding: bounding box missed a circular plot edge)."""

    def __init__(self, xyz: np.ndarray, cell: float = 1.0, close_m: float = 2.0):
        from scipy import ndimage
        self.cell = cell
        q = np.floor(np.asarray(xyz)[:, :2] / cell).astype(np.int64)
        self.i0, self.j0 = q[:, 0].min() - 2, q[:, 1].min() - 2
        ni, nj = q[:, 0].max() - self.i0 + 3, q[:, 1].max() - self.j0 + 3
        occ = np.zeros((ni, nj), bool)
        occ[q[:, 0] - self.i0, q[:, 1] - self.j0] = True
        self.occupied_cells = int(occ.sum())
        r = max(1, int(round(close_m / cell)))
        disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
        mask = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(occ, r), structure=disk))[r:-r, r:-r] | occ
        self.mask = mask
        self.area_ha = float(mask.sum()) * cell * cell / 10_000.0
        self._dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * cell

    def edge_distance(self, xy: np.ndarray) -> np.ndarray:
        q = np.floor(np.asarray(xy)[:, :2] / self.cell).astype(np.int64)
        i = np.clip(q[:, 0] - self.i0, 0, self.mask.shape[0] - 1)
        j = np.clip(q[:, 1] - self.j0, 0, self.mask.shape[1] - 1)
        return self._dist[i, j] - self.cell / 2


def tree_attributes(xyz: np.ndarray, tree_id: np.ndarray, hag: np.ndarray, rows: List[Dict],
                    coverage: Optional["Coverage"] = None, edge_m: float = 1.0) -> List[Dict]:
    """Adds crown polygon (convex hull of the tree in plan), crown area / diameter, approximate crown base
    height, basal area, imperial columns and an edge flag (crown within ``edge_m`` of the edge of the data) to the
    rows of tree_dbh. Rows of stems found outside any tree (tree_id < 0) get stem attributes only."""
    tid = np.asarray(tree_id).astype(np.int64)
    sel = np.flatnonzero(tid > 0)
    order = sel[np.argsort(tid[sel], kind="stable")]
    ids, starts = np.unique(tid[order], return_index=True)
    bounds = np.r_[starts, len(order)]
    where = {int(t): (bounds[k], bounds[k + 1]) for k, t in enumerate(ids)}
    cov = coverage if coverage is not None else (Coverage(xyz) if len(xyz) else None)
    crown_cache: Dict[int, Dict] = {}
    for r in rows:
        d = r.get("dbh_cm")
        r["dbh_in"] = round(d / 100 / INCH, 1) if d else None
        r["basal_area_m2"] = round(math.pi / 4 * (d / 100) ** 2, 4) if d else None
        h = r.get("tree_height_m")
        r["tree_height_ft"] = round(h / FOOT, 1) if h else None
        t = int(r["tree_id"])
        if t <= 0 or t not in where:
            r.update(crown=None, crown_area_m2=None, crown_diameter_m=None, crown_base_m=None, edge=False)
            continue
        if t not in crown_cache:
            a, b = where[t]
            idx = order[a:b]
            p, hh = xyz[idx], hag[idx]
            c: Dict = {"crown": None, "crown_area_m2": None, "crown_diameter_m": None, "crown_base_m": None}
            canopy = hh > 2.0
            q = p[canopy, :2] if canopy.sum() >= 10 else p[:, :2]
            if len(q) >= 3:
                try:
                    hull = ConvexHull(q)
                    ring = q[hull.vertices]
                    c["crown"] = np.vstack([ring, ring[:1]])
                    c["crown_area_m2"] = round(float(hull.volume), 2)          # 2D hull: volume = area
                    c["crown_diameter_m"] = round(2 * math.sqrt(hull.volume / math.pi), 2)
                except Exception:
                    pass
            c["crown_base_m"] = _crown_base(p, hh)
            c["edge"] = bool(len(q) and cov is not None and float(cov.edge_distance(q).min()) < edge_m)
            crown_cache[t] = c
        r.update(crown_cache[t])
        if r["edge"] and "crown near the data edge" not in (r.get("flags") or ""):
            r["flags"] = "; ".join(f for f in [r.get("flags") or "", "crown near the data edge"] if f)
    return rows


def _crown_base(p: np.ndarray, hag: np.ndarray, step: float = 0.5, reach: float = 1.0) -> Optional[float]:
    """Approximate crown base: the lowest 0.5 m layer (above 1.3 m) from which the tree's points spread more than
    ``reach`` m around the layer's own centre in at least three of the next four layers. The centre follows the
    stem from layer to layer, so a leaning trunk is not taken for a crown. Approximate by design (branches and
    foliage are not separated); left empty when the profile is unclear."""
    if len(p) < 50 or hag.max() < 3:
        return None
    top = hag.max()
    layers = np.arange(1.3, top, step)

    def spread(z):
        m = (hag >= z) & (hag < z + step)
        if m.sum() < 5:
            return False
        q = p[m, :2]
        return np.percentile(np.hypot(*(q - np.median(q, axis=0)).T), 90) > reach

    wide = np.array([spread(z) for z in layers])
    for i in range(len(layers)):
        if wide[i] and wide[i:i + 4].sum() >= min(3, len(wide) - i):
            return round(float(layers[i]), 1)
    return None


# ----------------------------------------------------------------------------- stand summary

def _role(r: Dict) -> str:
    """Rows written before tree_dbh 0.2 have no role: infer it."""
    if r.get("role"):
        return r["role"]
    return "stem" if r.get("dbh_cm") else "no stem"


def _counted(r: Dict) -> bool:
    return bool(r["counted"]) if "counted" in r else (_role(r) == "stem" and not r.get("doubtful"))


def stand_summary(rows: List[Dict], area_ha: float, dbh_min_cm: float = 0.0, class_cm: float = 5.0,
                  area_source: str = "") -> Dict:
    """Stand figures. One population for every figure (review finding F9): the counted stems, i.e. stems with a DBH
    of at least ``dbh_min_cm`` that are not doubtful, branches or fragments; this is the population the validation
    measured (stems/ha −17 %, basal area +3 % on LAUT TLS). Reported apart, never mixed in: trees without a visible
    stem (height and crown, no DBH), doubtful stems, and the totals with them; the counts per stratum (linked to a
    segmented tree or not × grade) show what each part contributes (finding F15)."""
    stems = [r for r in rows if _role(r) == "stem" and r.get("dbh_cm") and r["dbh_cm"] >= dbh_min_cm]
    trees = [r for r in stems if _counted(r)]
    doubt = [r for r in stems if not _counted(r)]
    no_stem = [r for r in rows if _role(r) == "no stem"]
    d = np.array([r["dbh_cm"] for r in trees], float)
    ba = math.pi / 4 * (d / 100) ** 2
    h = np.array([r["tree_height_m"] for r in trees if r.get("tree_height_m")], float)
    hd = np.array([(r["dbh_cm"], r["tree_height_m"]) for r in trees if r.get("tree_height_m")], float)
    per_ha = (lambda n: round(n / area_ha, 1) if area_ha > 0 else None)
    ba_doubt = sum(math.pi / 4 * (r["dbh_cm"] / 100) ** 2 for r in doubt)
    out = {"area_ha": round(area_ha, 4), "area_source": area_source, "dbh_min_cm": dbh_min_cm,
           "stems": len(trees),
           "stems_per_ha": per_ha(len(trees)),
           "basal_area_m2_per_ha": round(float(ba.sum()) / area_ha, 2) if area_ha > 0 and len(d) else None,
           "qmd_cm": round(float(np.sqrt((d ** 2).mean())), 1) if len(d) else None,
           "mean_dbh_cm": round(float(d.mean()), 1) if len(d) else None,
           "mean_height_m": round(float(h.mean()), 1) if len(h) else None,
           "lorey_height_m": round(float((math.pi / 4 * (hd[:, 0] / 100) ** 2 * hd[:, 1]).sum()
                                         / (math.pi / 4 * (hd[:, 0] / 100) ** 2).sum()), 1) if len(hd) else None,
           "dominant_height_m": None, "measured_share": None,
           "trees_without_dbh": len(no_stem),
           "stems_per_ha_incl_trees_without_dbh": per_ha(len(trees) + len(no_stem)),
           "doubtful_stems": len(doubt),
           "stems_per_ha_incl_doubtful": per_ha(len(trees) + len(doubt)),
           "basal_area_m2_per_ha_incl_doubtful": (round((float(ba.sum()) + ba_doubt) / area_ha, 2)
                                                  if area_ha > 0 and (len(d) or doubt) else None),
           "branches_not_counted": sum(_role(r) == "branch" for r in rows),
           "fragments_not_counted": sum(_role(r) == "fragment" for r in rows)}
    strata = {}
    for r in stems:
        k = ("in a tree" if r.get("tree_id", 0) > 0 else "outside every tree", r.get("quality") or "-")
        s = strata.setdefault(k, {"where": k[0], "grade": k[1], "stems": 0, "basal_area_m2_per_ha": 0.0, "counted": 0})
        s["stems"] += 1
        s["counted"] += int(_counted(r))
        s["basal_area_m2_per_ha"] += math.pi / 4 * (r["dbh_cm"] / 100) ** 2 / area_ha if area_ha > 0 else 0.0
    out["strata"] = [dict(v, basal_area_m2_per_ha=round(v["basal_area_m2_per_ha"], 2)) for _, v in sorted(strata.items())]
    if len(hd) and area_ha > 0:                                   # mean height of the 100 thickest trees per ha
        k = max(1, int(round(100 * area_ha)))
        out["dominant_height_m"] = round(float(hd[np.argsort(-hd[:, 0])[:k], 1].mean()), 1)
    st = [r.get("dbh_status") for r in trees]
    if st:
        out["measured_share"] = round(st.count("measured") / len(st), 3)
    if len(d):
        edges = np.arange(0, max(d.max(), class_cm) + class_cm, class_cm)
        n, _ = np.histogram(d, edges)
        b, _ = np.histogram(d, edges, weights=ba)
        out["dbh_classes"] = [{"from_cm": float(edges[i]), "to_cm": float(edges[i + 1]), "trees": int(n[i]),
                               "stems_per_ha": round(n[i] / area_ha, 1) if area_ha > 0 else None,
                               "basal_area_m2_per_ha": round(b[i] / area_ha, 3) if area_ha > 0 else None}
                              for i in range(len(n)) if n[i] or edges[i] >= d.min() - class_cm]
    if len(h):
        edges = np.arange(0, h.max() + 5, 5)
        n, _ = np.histogram(h, edges)
        out["height_classes"] = [{"from_m": float(edges[i]), "to_m": float(edges[i + 1]), "trees": int(n[i])}
                                 for i in range(len(n))]
    return out


def plot_area_ha(xyz: np.ndarray, cell: float = 1.0) -> float:
    """Area covered by the data, in ha: occupied 1 m cells with gaps up to 2 m closed (``Coverage``). An estimate:
    pass the surveyed plot boundary or area when there is one."""
    return Coverage(xyz, cell).area_ha


def polygon_area_ha(ring: np.ndarray) -> float:
    x, y = np.asarray(ring, float).T
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2 / 10_000.0


def inside(ring: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Points inside a polygon ring (even-odd rule)."""
    ring = np.asarray(ring, float)
    xi, yi = ring[:, 0], ring[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[:, None]
    cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj == yi, 1e-300, yj - yi) + xi)
    return cross.sum(axis=1) % 2 == 1


# ----------------------------------------------------------------------------- rasters

def surfaces(xyz: np.ndarray, hag: np.ndarray, ground, res: float = 0.5):
    """DTM (from the ground model), DSM (highest return) and CHM (highest height above ground) on one grid.
    Returns dict name -> array (rows north to south) and the grid origin (x0, y_top, res)."""
    x0 = math.floor(xyz[:, 0].min() / res) * res
    y1 = math.ceil(xyz[:, 1].max() / res) * res
    nx = int(math.ceil((xyz[:, 0].max() - x0) / res)) + 1
    ny = int(math.ceil((y1 - xyz[:, 1].min()) / res)) + 1
    col = np.clip(((xyz[:, 0] - x0) / res).astype(np.int64), 0, nx - 1)
    row = np.clip(((y1 - xyz[:, 1]) / res).astype(np.int64), 0, ny - 1)
    flat = row * nx + col
    dsm = np.full(nx * ny, -np.inf)
    np.maximum.at(dsm, flat, xyz[:, 2])
    chm = np.full(nx * ny, -np.inf)
    np.maximum.at(chm, flat, hag)
    occupied = np.isfinite(dsm)
    cx = x0 + (np.arange(nx) + 0.5) * res
    cy = y1 - (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(cx, cy)
    dtm = ground.z_at(gx.ravel(), gy.ravel())
    out = {"dtm": dtm, "dsm": np.where(occupied, dsm, NODATA), "chm": np.where(occupied, np.maximum(chm, 0.0), NODATA)}
    return {k: v.reshape(ny, nx).astype(np.float32) for k, v in out.items()}, (x0, y1, res)


def write_geotiff(path, arr: np.ndarray, x0: float, y_top: float, res: float, epsg: Optional[int] = None,
                  nodata: float = NODATA) -> None:
    """Minimal single-band float32 GeoTIFF (uncompressed, one strip per row), readable by QGIS / GDAL."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    ny, nx = a.shape
    data = a.tobytes()
    keys = [1, 1, 0, 0]                          # GeoKeyDirectory header, entries appended below
    entries = [(1024, 0, 1, 1), (1025, 0, 1, 1)]  # GTModelType projected, RasterType PixelIsArea
    if epsg:
        entries.append((3072, 0, 1, int(epsg)))  # ProjectedCSTypeGeoKey
    keys[3] = len(entries)
    for e in entries:
        keys += list(e)
    nodata_s = (repr(float(nodata)) + "\0").encode()
    tags = []                                    # (tag, type, count, value bytes)

    def add(tag, typ, values):
        fmt = {3: "H", 4: "I", 12: "d", 2: "s"}[typ]
        if typ == 2:
            tags.append((tag, typ, len(values), values))
        else:
            tags.append((tag, typ, len(values), struct.pack("<" + fmt * len(values), *values)))

    row_bytes = nx * 4
    header = 8
    add(256, 4, [nx]); add(257, 4, [ny]); add(258, 3, [32]); add(259, 3, [1]); add(262, 3, [1])
    add(273, 4, [0] * ny)                        # strip offsets, filled below
    add(277, 3, [1]); add(278, 4, [1]); add(279, 4, [row_bytes] * ny); add(284, 3, [1]); add(339, 3, [3])
    add(33550, 12, [res, res, 0.0]); add(33922, 12, [0.0, 0.0, 0.0, x0, y_top, 0.0]); add(34735, 3, keys)
    add(42113, 2, nodata_s)
    tags.sort(key=lambda t: t[0])
    ifd_size = 2 + 12 * len(tags) + 4
    extra_at = header + ifd_size
    blobs, offsets = b"", {}
    for tag, typ, count, val in tags:
        if len(val) > 4:
            offsets[tag] = extra_at + len(blobs)
            blobs += val + (b"\0" if len(val) % 2 else b"")
    data_at = extra_at + len(blobs)
    strip = struct.pack("<" + "I" * ny, *[data_at + i * row_bytes for i in range(ny)])
    if 273 in offsets:
        blobs = blobs[:offsets[273] - extra_at] + strip + blobs[offsets[273] - extra_at + len(strip):]
    else:                                        # one row: the offset sits in the IFD entry itself
        tags = [(t, ty, c, strip if t == 273 else v) for t, ty, c, v in tags]
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", header))
        f.write(struct.pack("<H", len(tags)))
        for tag, typ, count, val in tags:
            f.write(struct.pack("<HHI", tag, typ, count))
            f.write(struct.pack("<I", offsets[tag]) if tag in offsets else val.ljust(4, b"\0"))
        f.write(struct.pack("<I", 0))
        f.write(blobs)
        f.write(data)


# ----------------------------------------------------------------------------- GeoPackage (sqlite3)

def _wkb_point(x, y):
    return struct.pack("<BIdd", 1, 1, x, y)


def _closed(ring) -> np.ndarray:
    """The ring with its last vertex exactly equal to the first (1.5.1): a polygon ring must close exactly. The
    stem circles ended on sin(2 pi), which is not exactly 0, so some of them did not close."""
    ring = np.array(ring, float)
    if len(ring) and not np.array_equal(ring[0], ring[-1]):
        if np.allclose(ring[0], ring[-1], rtol=0, atol=1e-9 * max(1.0, float(np.abs(ring).max()))):
            ring[-1] = ring[0]
        else:
            ring = np.vstack([ring, ring[:1]])
    return ring


def _wkb_polygon(ring):
    ring = _closed(ring)
    return struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(ring)) + np.asarray(ring, "<f8").tobytes()


def _gpkg_geom(wkb: bytes, srs_id: int, env) -> bytes:
    # GeoPackage binary header: magic, version 0, flags (little endian, envelope xy), srs id, envelope
    return b"GP" + bytes([0, 0b0000_0011]) + struct.pack("<i", srs_id) + struct.pack("<4d", *env) + wkb


def write_gpkg(path, layers: Dict[str, Dict], epsg: Optional[int] = None, srs_wkt: str = "") -> None:
    """``layers``: name -> {"geometry": "POINT"|"POLYGON", "fields": [(name, "REAL"|"INTEGER"|"TEXT")],
    "features": [(geometry, {field: value})]} with geometry (x, y) or an (n, 2) closed ring."""
    path = Path(path)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(str(path))
    cur = con.cursor()
    cur.execute("PRAGMA application_id = 1196444487")    # 'GPKG'
    cur.execute("PRAGMA user_version = 10200")
    cur.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY, "
                "organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, "
                "description TEXT)")
    cur.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", [
        ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", "undefined cartesian coordinate reference system"),
        ("Undefined geographic SRS", 0, "NONE", 0, "undefined", "undefined geographic coordinate reference system"),
        ("WGS 84 geodetic", 4326, "EPSG", 4326, 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
         'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]', "longitude/latitude WGS 84")])
    srs_id = -1
    if epsg and epsg != 4326:
        cur.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)",
                    (f"EPSG:{epsg}", int(epsg), "EPSG", int(epsg), srs_wkt or "undefined", ""))
        srs_id = int(epsg)
    elif epsg == 4326:
        srs_id = 4326
    cur.execute("CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, "
                "identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL, "
                "min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER)")
    cur.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, "
                "geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, "
                "CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name))")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    for name, layer in layers.items():
        fields = layer["fields"]
        cols = ", ".join(f'"{f}" {t}' for f, t in fields)
        cur.execute(f'CREATE TABLE "{name}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom {layer["geometry"]}'
                    + (f", {cols}" if cols else "") + ")")
        xs, ys = [], []
        for geom, attrs in layer["features"]:
            if layer["geometry"] == "POINT":
                x, y = float(geom[0]), float(geom[1])
                blob, env = _wkb_point(x, y), (x, x, y, y)
                xs += [x]; ys += [y]
            else:
                ring = np.asarray(geom, float)
                env = (ring[:, 0].min(), ring[:, 0].max(), ring[:, 1].min(), ring[:, 1].max())
                blob = _wkb_polygon(ring)
                xs += [env[0], env[1]]; ys += [env[2], env[3]]
            vals = [_sql(attrs.get(f)) for f, _ in fields]
            cur.execute(f'INSERT INTO "{name}" (geom' + "".join(f', "{f}"' for f, _ in fields) + ") VALUES (?"
                        + ",?" * len(fields) + ")", [_gpkg_geom(blob, srs_id, env)] + vals)
        bbox = (min(xs), min(ys), max(xs), max(ys)) if xs else (None, None, None, None)
        cur.execute("INSERT INTO gpkg_contents VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (name, "features", name, layer.get("description", ""), now, *bbox, srs_id))
        cur.execute("INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,0,0)", (name, "geom", layer["geometry"], srs_id))
    con.commit()
    con.close()


def _sql(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


TREE_FIELDS = [("tree_id", "INTEGER"), ("stem", "INTEGER"), ("role", "TEXT"), ("counted", "INTEGER"),
               ("dbh_cm", "REAL"), ("dbh_in", "REAL"),
               ("dbh_status", "TEXT"), ("quality", "TEXT"), ("confidence", "REAL"), ("doubtful", "INTEGER"),
               ("basal_area_m2", "REAL"),
               ("tree_height_m", "REAL"), ("tree_height_ft", "REAL"), ("height_source", "TEXT"), ("crown_base_m", "REAL"),
               ("crown_area_m2", "REAL"), ("crown_diameter_m", "REAL"), ("dbh_height_m", "REAL"),
               ("arc_coverage", "REAL"), ("fit_rmse_cm", "REAL"), ("tilt_deg", "REAL"), ("tree_points", "INTEGER"),
               ("edge", "INTEGER"), ("flags", "TEXT")]


def tree_layers(rows: List[Dict], method: str = "", h_to_m: float = 1.0) -> Dict[str, Dict]:
    """GeoPackage layers. ``rows`` carry x, y and crown rings in the output CRS units; ``h_to_m`` converts the
    DBH circles (drawn at true size) to those units."""
    trees = {"geometry": "POINT", "description": f"Trees at their stem position ({method})",
             "fields": TREE_FIELDS, "features": [((r["x"], r["y"]), r) for r in rows]}
    seen, crowns = set(), []
    for r in rows:
        if r.get("crown") is not None and r["tree_id"] not in seen:
            seen.add(r["tree_id"])
            crowns.append((r["crown"], r))
    crown_layer = {"geometry": "POLYGON", "description": "Crown projection (convex hull of the tree in plan)",
                   "fields": [("tree_id", "INTEGER"), ("tree_height_m", "REAL"), ("crown_area_m2", "REAL"),
                              ("crown_diameter_m", "REAL"), ("crown_base_m", "REAL"), ("edge", "INTEGER")],
                   "features": crowns}
    a = np.linspace(0, 2 * np.pi, 37)
    circles = [(np.c_[r["x"] + r["dbh_cm"] / 200 / h_to_m * np.cos(a), r["y"] + r["dbh_cm"] / 200 / h_to_m * np.sin(a)], r)
               for r in rows if r.get("dbh_cm")]
    circle_layer = {"geometry": "POLYGON", "description": "Stem cross-section at breast height (true size)",
                    "fields": [("tree_id", "INTEGER"), ("stem", "INTEGER"), ("role", "TEXT"), ("counted", "INTEGER"),
                               ("dbh_cm", "REAL"), ("dbh_status", "TEXT"), ("quality", "TEXT"), ("doubtful", "INTEGER")],
                    "features": circles}
    return {"trees": trees, "crowns": crown_layer, "stem_circles": circle_layer}


# ----------------------------------------------------------------------------- tables and report

CSV_FIELDS = [f for f, _ in TREE_FIELDS[:2]] + ["x", "y"] + [f for f, _ in TREE_FIELDS[2:]]


def write_tree_csv(rows: List[Dict], path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (int(r[k]) if isinstance(r.get(k), (bool, np.bool_)) else r[k]))
                        for k in CSV_FIELDS})


def write_stand_csv(summary: Dict, path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in summary.items():
            if not isinstance(v, list):
                w.writerow([k, "" if v is None else v])
        for key in ("dbh_classes", "height_classes", "strata"):
            if summary.get(key):
                w.writerow([])
                cols = list(summary[key][0])
                w.writerow(cols)
                for row in summary[key]:
                    w.writerow([row[c] for c in cols])


def _svg_bars(classes, label_key, value_key, unit, width=520, height=170):
    if not classes:
        return ""
    vals = [c[value_key] or 0 for c in classes]
    top = max(vals) or 1
    bw = (width - 40) / len(classes)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{value_key} by class">']
    for i, (c, v) in enumerate(zip(classes, vals)):
        h = (height - 40) * v / top
        x = 30 + i * bw
        parts.append(f'<rect x="{x + 1:.1f}" y="{height - 25 - h:.1f}" width="{max(bw - 2, 1):.1f}" height="{h:.1f}" '
                     f'rx="2" fill="#4a7ab8"><title>{c[label_key]:g}-{list(c.values())[1]:g} {unit}: {v}</title></rect>')
        if v and len(classes) <= 24:
            parts.append(f'<text x="{x + bw / 2:.1f}" y="{height - 29 - h:.1f}" font-size="10" text-anchor="middle" '
                         f'fill="#333">{v:g}</text>')
        if len(classes) <= 16 or i % 2 == 0:
            parts.append(f'<text x="{x + bw / 2:.1f}" y="{height - 10}" font-size="10" text-anchor="middle" '
                         f'fill="#555">{c[label_key]:g}</text>')
    parts.append(f'<text x="{width - 4}" y="{height - 10}" font-size="10" text-anchor="end" fill="#555">{unit}</text></svg>')
    return "".join(parts)


def write_report(path, summary: Dict, meta: Dict, rows: List[Dict]) -> None:
    """Self-contained HTML report: inputs and route, stand table, DBH and height classes, QA counts, notices."""
    def tr(k, v):
        return f"<tr><th>{html.escape(k)}</th><td>{html.escape('' if v is None else str(v))}</td></tr>"
    labels = {"area_ha": "Area (ha)", "area_source": "Area from", "dbh_min_cm": "Smallest DBH counted (cm)",
              "stems": "Stems counted (with a DBH, not doubtful)", "stems_per_ha": "Stems per ha",
              "basal_area_m2_per_ha": "Basal area (m²/ha)", "qmd_cm": "Quadratic mean DBH (cm)",
              "mean_dbh_cm": "Mean DBH (cm)", "mean_height_m": "Mean height of the counted stems (m)",
              "lorey_height_m": "Lorey's height (m)", "dominant_height_m": "Dominant height, 100 thickest/ha (m)",
              "measured_share": "DBH measured (not extrapolated)",
              "trees_without_dbh": "Trees without a visible stem (height and crown only, not counted above)",
              "stems_per_ha_incl_trees_without_dbh": "Stems per ha including trees without a visible stem",
              "doubtful_stems": "Doubtful stems, not counted above (grade C, outside every tree)",
              "stems_per_ha_incl_doubtful": "Stems per ha including doubtful stems",
              "basal_area_m2_per_ha_incl_doubtful": "Basal area including doubtful stems (m²/ha)",
              "branches_not_counted": "Branches or duplicates overlapping a stem (not counted)",
              "fragments_not_counted": "Parts of a tree split by the segmentation (not counted)"}
    strata = "".join(f"<tr><td>{html.escape(s['where'])}</td><td>{html.escape(s['grade'])}</td><td>{s['stems']}</td>"
                     f"<td>{s['counted']}</td><td>{s['basal_area_m2_per_ha']}</td></tr>" for s in summary.get("strata", []))
    cloud = meta.get("stems", "cloud") == "cloud"
    method = ("One stem search over the whole cloud (no wood/leaf separation), each stem linked to the segmented tree "
              "that owns most points around it at 0.5–2 m" if cloud else
              "Each segmented tree searched for stems on its own points (no wood/leaf separation), plus stems in the "
              "points without a tree")
    flags = {}
    for r in rows:
        for f in filter(None, (r.get("flags") or "").split("; ")):
            key = f.split(" at ")[0][:70]
            flags[key] = flags.get(key, 0) + 1
    status = {}
    for r in rows:
        status[r.get("dbh_status") or "none"] = status.get(r.get("dbh_status") or "none", 0) + 1
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forest inventory report</title><style>
body{{font-family:system-ui,Segoe UI,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222;background:#fff}}
h1{{font-weight:500}} table{{border-collapse:collapse;margin:8px 0 20px}} th,td{{border-bottom:1px solid #ddd;padding:4px 10px;text-align:left}}
td{{font-variant-numeric:tabular-nums}} .muted{{color:#666;font-size:13px}}</style></head><body>
<h1>Forest inventory report</h1>
<p class="muted">{html.escape(meta.get('input', ''))} · {html.escape(meta.get('platform', ''))} · {html.escape(meta.get('created', ''))}</p>
{f'<p style="border-left:4px solid #c05621;padding:6px 10px;background:#fff7ed"><b>Warning.</b> {html.escape(meta["warning"])}</p>' if meta.get('warning') else ''}
<h2>Stand</h2><table>{''.join(tr(labels.get(k, k), v) for k, v in summary.items() if not isinstance(v, list))}</table>
<h2>Trees per DBH class (5 cm)</h2>{_svg_bars(summary.get('dbh_classes', []), 'from_cm', 'trees', 'cm')}
<h2>Trees per height class (5 m)</h2>{_svg_bars(summary.get('height_classes', []), 'from_m', 'trees', 'm')}
<h2>DBH status</h2><table>{''.join(tr(k, v) for k, v in sorted(status.items()))}</table>
<h2>Stems by where they stand and fit grade</h2>
<table><tr><th>Where</th><th>Grade</th><th>Stems</th><th>Counted</th><th>Basal area (m²/ha)</th></tr>{strata}</table>
<p class="muted">The grade (A, B, C) says how well a circle fits the stem points, not whether the object is a tree: a pole can
be grade A, a real tree scanned from one side grade C. Stems outside every segmented tree can be small trees the
segmentation missed, or poles and other objects: check them on the map.</p>
<h2>Flags to review</h2><table>{''.join(tr(k, v) for k, v in sorted(flags.items(), key=lambda kv: -kv[1])) or tr('none', '')}</table>
<h2>Method</h2><table>{''.join(tr(k, v if not isinstance(v, (dict, list)) else json.dumps(v)) for k, v in meta.items() if k not in ('input', 'platform', 'created'))}</table>
<p class="muted">{html.escape(method)}. DBH is the median of thin slices around breast height perpendicular to the stem
axis, or of the circle fits around breast height ("measured"); "extrapolated" and "predicted" DBH come from the taper of
the stem above when breast height is hidden. Tree height: the segmented tree's highest point for its main stem; the points
above the stem for other stems. Crown base is approximate. Stand figures use one population, the counted stems (a DBH,
not doubtful); doubtful stems (grade C outside every segmented tree: about half were false on the development plots) and
trees without a visible stem are reported apart. Per-hectare figures depend on the area: see "Area from".</p>
</body></html>"""
    Path(path).write_text(doc, encoding="utf-8")
