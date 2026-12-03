"""A classified scene cut into 2 x 2 tiles, for the checks of the footprint tool on a tile set.

Run with the Python of the tools environment (it needs numpy, shapely and laspy):

    python footprints_mosaic_scene.py OUTDIR [--overlap 20] [--rho 10] [--origin X Y] [--epsg CODE]
    python footprints_mosaic_scene.py OUTDIR --small [--rho 8]
    python footprints_mosaic_scene.py --twin SOURCE.las TWIN.las --epsg CODE [--vertical CODE]
                                      [--xy-unit METRES] [--z-unit METRES]

Writes into OUTDIR:
  * full.las: the whole scene (300 x 300 m, EPSG:32631, ASPRS classes: ground 2, building 6,
    high vegetation 5), the reference for a single run on the merged cloud;
  * tile_sw.las, tile_se.las, tile_nw.las, tile_ne.las: the four tiles. The seams are at 150 m;
    with --overlap D every tile reaches D / 2 beyond each seam it has, so neighbours share a
    strip of width D holding the same points;
  * truth.gpkg: the outline of every building (layer "buildings", field "name").

The buildings: one fully inside each tile, one straddling each half of each seam, one on the
corner of the four tiles, an L-shaped one crossing both seams, one 115 m long (longer than the
30 m halo) across a seam, and one cut by the outer boundary of the set (its points stop at the
end of the data, so it is TILE_EDGE in every run). Same seed, same scene. --origin and --epsg
put the scene somewhere else (the default: 500000, 5600000 in EPSG:32631).

--small writes a 120 x 120 m scene cut into a west and an east tile (tile_w.las, tile_e.las,
seam at 60 m; full.las; truth.gpkg): a building cut by the west end of the data, one cut by the
east end, one across the seam and one inside each tile. Also changed/tile_e.las, the east tile
without the building at its east end, and gap/tile_w.las, gap/tile_e.las, the two tiles with a
strip of 8 m cut out between them (56 m to 64 m), through the building on the seam.

--twin writes the same point records in another unit: TWIN.las holds the integers of
SOURCE.las, with scales and offsets divided by the length of the unit (--xy-unit for X and Y,
--z-unit for Z, in metres; default: the US survey foot for both), and the CRS --epsg (with
--vertical: a compound CRS). Read back and multiplied by the unit, its coordinates are those
of SOURCE.las up to the last digits of a double.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from footprints.io_las import PointCloud, write_las  # noqa: E402

X0, Y0 = 500000.0, 5600000.0
SIZE, SEAM = 300.0, 150.0


def buildings():
    """name -> (outline in local metres, roof height, kind)."""
    rot = lambda g, a: affinity.rotate(g, a, origin="centroid")     # noqa: E731
    out = {
        "inside_sw": (box(30, 30, 48, 42), 7.0, "flat"),
        "inside_se": (rot(box(250, 30, 268, 44), 20), 8.0, "gable"),
        "inside_nw": (box(30, 250, 46, 262), 6.5, "flat"),
        "inside_ne": (box(250, 250, 270, 264), 9.0, "flat"),
        "seam_x_south": (rot(box(140, 88, 162, 102), 15), 7.5, "gable"),
        "seam_x_north": (box(138, 215, 158, 230), 6.0, "flat"),
        "seam_y_west": (box(70, 140, 84, 161), 8.0, "flat"),
        "seam_y_east": (rot(box(230, 143, 246, 158), -10), 7.0, "flat"),
        "corner": (rot(box(142, 142, 158, 158), 10), 10.0, "flat"),
        "l_two_seams": (Polygon([(120, 178), (200, 178), (200, 190), (120, 190)]).union(
            box(188, 118, 200, 190)), 9.0, "flat"),
        "long": (box(100, 40, 215, 52), 8.5, "flat"),
        "outer_edge": (box(290, 100, 310, 115), 7.0, "flat"),
    }
    return out


def ground_z(x, y):
    return 0.01 * x + 0.004 * y


def small_buildings():
    """The buildings of the small scene (120 x 120 m, a west and an east tile, seam at 60 m)."""
    return {
        "west_edge": (box(-6, 20, 12, 32), 7.0, "flat"),
        "inside_w": (box(22, 80, 36, 92), 6.5, "flat"),
        "seam": (box(52, 50, 70, 62), 8.0, "flat"),
        "inside_e": (box(85, 20, 100, 34), 7.5, "flat"),
        "east_edge": (box(108, 70, 126, 82), 7.0, "flat"),
    }


SMALL, SMALL_SEAM = 120.0, 60.0


def scene(rho: float, seed: int = 7, layout=None, size: float | None = None):
    """The point cloud and the buildings. layout, size: another set of buildings and another
    side of the square (default: buildings() on 300 m)."""
    SIZE = globals()["SIZE"] if size is None else float(size)       # noqa: N806
    rng = np.random.default_rng(seed)
    xs, ys, zs, cl, rn, nr = [], [], [], [], [], []

    def emit(x, y, z, c, r_=1, n_=1):
        xs.append(x); ys.append(y); zs.append(z)
        cl.append(np.full(len(x), c, np.uint8))
        rn.append(np.broadcast_to(np.asarray(r_, np.uint8), x.shape).copy())
        nr.append(np.broadcast_to(np.asarray(n_, np.uint8), x.shape).copy())

    B = buildings() if layout is None else layout
    for name, (g, h, kind) in B.items():
        x0, y0, x1, y1 = g.bounds
        n = rng.poisson(rho * (x1 - x0) * (y1 - y0))
        px, py = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
        m = shapely.contains_xy(g, px, py)
        px, py = px[m], py[m]
        if kind == "gable":                          # ridge along the long axis of the box
            c = g.centroid
            rect = g.minimum_rotated_rectangle
            pts = np.asarray(rect.exterior.coords)[:4]
            e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
            short = e1 if np.hypot(*e1) < np.hypot(*e2) else e2
            u = short / np.hypot(*short)
            d = np.abs((px - c.x) * u[0] + (py - c.y) * u[1])
            pz = h + 3.0 - 3.0 * d / (0.5 * np.hypot(*short))
        else:
            pz = np.full(len(px), h)
        pz = ground_z(px, py) + pz + rng.normal(0, 0.03, len(px))
        emit(px + rng.normal(0, 0.03, len(px)), py + rng.normal(0, 0.03, len(px)), pz, 6)
        ring = np.asarray(g.exterior.coords)
        for p, q in zip(ring[:-1], ring[1:]):
            length = float(np.hypot(*(q - p)))
            k = rng.poisson(0.3 * rho * length * h)
            t = rng.uniform(0, 1, k)
            wx, wy = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
            emit(wx + rng.normal(0, 0.03, k), wy + rng.normal(0, 0.03, k),
                 ground_z(wx, wy) + rng.uniform(0.3, h - 0.2, k), 6)
    roofs = shapely.union_all([g for g, _, _ in B.values()])
    n = rng.poisson(rho * SIZE * SIZE)
    gx, gy = rng.uniform(0, SIZE, n), rng.uniform(0, SIZE, n)
    m = ~shapely.contains_xy(roofs, gx, gy)
    emit(gx[m], gy[m], ground_z(gx[m], gy[m]) + rng.normal(0, 0.03, int(m.sum())), 2)
    for cx, cy in ((100.0, 120.0), (200.0, 70.0), (60.0, 200.0), (152.0, 260.0)):
        k = rng.poisson(rho * 25)
        th = rng.uniform(0, 2 * np.pi, k)
        r = 3.0 * np.sqrt(rng.uniform(0, 1, k))
        px, py = cx + r * np.cos(th), cy + r * np.sin(th)
        emit(px, py, ground_z(px, py) + rng.uniform(4, 10, k), 5, rng.integers(1, 3, k), 3)
    x = np.concatenate(xs); y = np.concatenate(ys); z = np.concatenate(zs)
    c = np.concatenate(cl); r_ = np.concatenate(rn); n_ = np.concatenate(nr)
    keep = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)          # the data end at the set's boundary
    return PointCloud(X0 + x[keep], Y0 + y[keep], z[keep], c[keep], r_[keep], n_[keep]), B


def write(out: Path, overlap: float, rho: float, epsg: int = 32631):
    out.mkdir(parents=True, exist_ok=True)
    pc, B = scene(rho)
    write_las(pc, out / "full.las", epsg=epsg)
    half = overlap / 2.0
    lx, ly = pc.x - X0, pc.y - Y0
    for name, (i, j) in (("sw", (0, 0)), ("se", (1, 0)), ("nw", (0, 1)), ("ne", (1, 1))):
        xa = 0.0 if i == 0 else SEAM - half
        xb = SEAM + half if i == 0 else SIZE + 1
        ya = 0.0 if j == 0 else SEAM - half
        yb = SEAM + half if j == 0 else SIZE + 1
        m = (lx >= xa) & (lx < xb) & (ly >= ya) & (ly < yb)
        write_las(pc.subset(m), out / f"tile_{name}.las", epsg=epsg)
    _truth(out, B, epsg)
    print(f"wrote {len(pc):,} points, {len(B)} buildings, overlap {overlap} m to {out}")


def _truth(out: Path, B: dict, epsg: int):
    import geopandas as gpd
    gpd.GeoDataFrame({"name": list(B)}, geometry=[affinity.translate(g, X0, Y0) for g, _, _ in B.values()],
                     crs=f"EPSG:{epsg}").to_file(out / "truth.gpkg", layer="buildings", driver="GPKG")


def write_small(out: Path, rho: float, epsg: int = 32631):
    """The small scene and its variants (see the module description)."""
    out.mkdir(parents=True, exist_ok=True)
    pc, B = scene(rho, seed=11, layout=small_buildings(), size=SMALL)
    write_las(pc, out / "full.las", epsg=epsg)
    lx, ly = pc.x - X0, pc.y - Y0
    west, east = lx < SMALL_SEAM, lx >= SMALL_SEAM
    write_las(pc.subset(west), out / "tile_w.las", epsg=epsg)
    write_las(pc.subset(east), out / "tile_e.las", epsg=epsg)
    # the east tile without the building at its east end (its building points are left out)
    gone = (pc.cls == 6) & (lx > 104) & (ly > 66) & (ly < 86)
    (out / "changed").mkdir(exist_ok=True)
    write_las(pc.subset(east & ~gone), out / "changed" / "tile_e.las", epsg=epsg)
    # a strip of 8 m cut out between the two tiles
    (out / "gap").mkdir(exist_ok=True)
    write_las(pc.subset(lx < 56), out / "gap" / "tile_w.las", epsg=epsg)
    write_las(pc.subset(lx >= 64), out / "gap" / "tile_e.las", epsg=epsg)
    _truth(out, B, epsg)
    print(f"wrote the small scene: {len(pc):,} points, {len(B)} buildings, to {out}")


US_SURVEY_FOOT = 1200.0 / 3937.0


def write_twin(source: Path, twin: Path, epsg: int, vertical: int | None = None,
               xy_unit: float = US_SURVEY_FOOT, z_unit: float = US_SURVEY_FOOT):
    """The point records of `source` in another unit: the same integers, scales and offsets
    divided by the length of the unit in metres, and the CRS `epsg` (+ `vertical`)."""
    import laspy
    from pyproj import CRS
    from pyproj.crs import CompoundCRS
    src = laspy.read(source)
    crs = CRS.from_epsg(epsg)
    if vertical:
        crs = CompoundCRS(f"{crs.name} + {CRS.from_epsg(vertical).name}", [crs, CRS.from_epsg(vertical)])
    units = np.array([xy_unit, xy_unit, z_unit], float)
    hdr = laspy.LasHeader(point_format=src.header.point_format.id, version=str(src.header.version))
    hdr.scales = np.asarray(src.header.scales, float) / units
    hdr.offsets = np.asarray(src.header.offsets, float) / units
    hdr.add_crs(crs)
    out = laspy.LasData(hdr)
    out.points = laspy.ScaleAwarePointRecord(src.points.array.copy(), hdr.point_format, hdr.scales, hdr.offsets)
    twin.parent.mkdir(parents=True, exist_ok=True)
    out.write(str(twin))
    print(f"wrote {twin}: {len(out.points):,} points of {source.name}, 1 unit of X and Y = {xy_unit!r} m, "
          f"1 unit of Z = {z_unit!r} m, {crs.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--overlap", type=float, default=0.0)
    ap.add_argument("--rho", type=float)
    ap.add_argument("--origin", nargs=2, type=float, metavar=("X", "Y"))
    ap.add_argument("--epsg", type=int, default=32631)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--twin", nargs=2, metavar=("SOURCE", "TWIN"))
    ap.add_argument("--vertical", type=int)
    ap.add_argument("--xy-unit", type=float, default=US_SURVEY_FOOT)
    ap.add_argument("--z-unit", type=float, default=US_SURVEY_FOOT)
    a = ap.parse_args()
    if a.origin:
        X0, Y0 = a.origin
    if a.twin:
        write_twin(Path(a.twin[0]), Path(a.twin[1]), a.epsg, a.vertical, a.xy_unit, a.z_unit)
    elif a.small:
        write_small(Path(a.out), a.rho or 8.0, a.epsg)
    else:
        write(Path(a.out), a.overlap, a.rho or 10.0, a.epsg)
