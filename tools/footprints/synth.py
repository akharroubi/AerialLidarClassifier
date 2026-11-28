"""Synthetic ALS scenes with exact roof-outline and wall-footprint truth.

Used for unit/integration tests: gable/hip houses with eave vs gable
overhang, flat L-shape, courtyard block, terraced row with a height step,
circular tank, small shed, rotated industrial hall, trees touching a roof.
"""
from __future__ import annotations

import numpy as np
import shapely
import geopandas as gpd
from shapely.geometry import Polygon, Point
from shapely import affinity

from .io_las import PointCloud


def _rect(x0, y0, x1, y1):
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def make_scene(rho: float = 15.0, wall_frac: float = 0.35, scheme: str = "asprs", seed: int = 0,
               noise_z: float = 0.03, noise_xy: float = 0.03):
    rng = np.random.default_rng(seed)
    B = []  # (id, wall_poly, roof_poly, zfun(x,y)->z, ground_level, eave_h, kind)

    def ground_z(x, y):
        return 0.01 * x + 0.005 * y

    def add(bid, wall, roof, zfun, kind, eave):
        B.append(dict(id=bid, wall=wall, roof=roof, z=zfun, kind=kind, eave=eave))

    # 1 gable house, rotated 23 deg about its origin, placed at (20, 20)
    def gable_local(w, d, eave, ridge, ox_e, ox_g):
        wall = _rect(0, 0, w, d)
        roof = _rect(-ox_g, -ox_e, w + ox_g, d + ox_e)
        half = d / 2

        def z(xl, yl):
            return ridge - (ridge - eave) / half * np.abs(yl - half)
        return wall, roof, z

    def place(wall, roof, zl, ang, tx, ty):
        t = np.radians(ang)
        c, s = np.cos(t), np.sin(t)
        W = affinity.translate(affinity.rotate(wall, ang, origin=(0, 0)), tx, ty)
        R = affinity.translate(affinity.rotate(roof, ang, origin=(0, 0)), tx, ty)

        def z(x, y):
            xl = c * (x - tx) + s * (y - ty)
            yl = -s * (x - tx) + c * (y - ty)
            return zl(xl, yl)
        return W, R, z

    w, r, z = gable_local(10, 8, 6.0, 9.0, 0.5, 0.2)
    W, R, Z = place(w, r, z, 23, 20, 20)
    add("gable", W, R, Z, "gable", 6.0)

    # 2 hip house 12 x 9, overhang 0.4 all round
    def hip_local(wl, d, eave, ridge, o):
        wall = _rect(0, 0, wl, d)
        roof = _rect(-o, -o, wl + o, d + o)
        k = (ridge - eave) / (d / 2)

        def z(xl, yl):
            dist = np.minimum.reduce([xl, wl - xl, yl, d - yl])
            return eave + k * np.clip(dist, -o, None)
        return wall, roof, z
    w, r, z = hip_local(12, 9, 5.5, 8.5, 0.4)
    W, R, Z = place(w, r, z, -12, 60, 15)
    add("hip", W, R, Z, "hip", 5.5)

    # 3 flat L, no overhang (parapet), h 10
    L = Polygon([(0, 0), (20, 0), (20, 6), (8, 6), (8, 15), (0, 15)])
    L = affinity.translate(affinity.rotate(L, -37, origin=(0, 0)), 95, 25)
    add("flat_L", L, L, lambda x, y: np.full_like(x, 10.0), "flat", 10.0)

    # 4 courtyard block 30x30 with 10x10 hole, h 12
    C = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)], [[(10, 10), (20, 10), (20, 20), (10, 20)]])
    C = affinity.translate(C, 15, 60)
    add("court", C, C, lambda x, y: np.full_like(x, 12.0), "flat", 12.0)

    # 5 terraced row: 4 units 6 x 9; units 3-4 are 2.5 m higher (step)
    for i in range(4):
        hi = 2.5 if i >= 2 else 0.0
        wall = _rect(i * 6, 0, (i + 1) * 6, 9)
        ox_end_l = 0.1 if i == 0 else 0.0
        ox_end_r = 0.1 if i == 3 else 0.0
        roof = _rect(i * 6 - ox_end_l, -0.4, (i + 1) * 6 + ox_end_r, 9.4)
        e, rg = 6.0 + hi, 9.0 + hi

        def zt(xl, yl, e=e, rg=rg):
            return rg - (rg - e) / 4.5 * np.abs(yl - 4.5)
        W, R, Z = place(wall, roof, zt, 8, 60, 55)
        add(f"terrace{i+1}", W, R, Z, "gable", e)

    # 6 circular tank
    T = Point(110, 80).buffer(8, quad_segs=32)
    add("tank", T, T, lambda x, y: np.full_like(x, 12.0), "flat", 12.0)

    # 7 small shed 3 x 2.5, h 2.6
    S = _rect(52, 95, 55, 97.5)
    add("shed", S, S, lambda x, y: np.full_like(x, 2.6), "flat", 2.6)

    # 8 rotated industrial hall 60 x 40, h 9, overhang 0
    H = affinity.translate(affinity.rotate(_rect(0, 0, 60, 40), 10, origin=(0, 0)), 140, 10)
    add("hall", H, H, lambda x, y: np.full_like(x, 9.0) + 0.002 * (x - 140), "flat", 9.0)

    # ------------------------------------------------------------------ sample
    xmin, ymin, xmax, ymax = 0, 0, 210, 110
    xs, ys, zs, cl, rn, nr = [], [], [], [], [], []
    wall_class = 6
    tree_class = 5
    roofs = [b["roof"] for b in B]
    roof_union = shapely.union_all(roofs)

    def emit(x, y, z, c, r_=1, n_=1):
        xs.append(x); ys.append(y); zs.append(z)
        cl.append(np.full(len(x), c, np.uint8))
        rn.append(np.broadcast_to(np.asarray(r_, np.uint8), x.shape).copy())
        nr.append(np.broadcast_to(np.asarray(n_, np.uint8), x.shape).copy())

    # roofs (top view, uniform)
    for b in B:
        x0, y0, x1, y1 = b["roof"].bounds
        n = rng.poisson(rho * (x1 - x0) * (y1 - y0))
        px, py = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
        m = shapely.contains_xy(b["roof"], px, py)
        # higher terrace units occlude nothing here (2.5D); keep all
        px, py = px[m], py[m]
        pz = ground_z(px, py) + b["z"](px, py) + rng.normal(0, noise_z, len(px))
        emit(px + rng.normal(0, noise_xy, len(px)), py + rng.normal(0, noise_xy, len(px)), pz, 6)
    # walls (vertical, below the eave, density wall_frac*rho per m2 of facade)
    for b in B:
        others = [o["wall"] for o in B if o is not b]
        for ring in [b["wall"].exterior, *b["wall"].interiors]:
            c = np.asarray(ring.coords)
            for p, q in zip(c[:-1], c[1:]):
                Lg = np.hypot(*(q - p))
                mid = Point(0.5 * (p + q))
                if any(o.distance(mid) < 0.05 for o in others):
                    continue  # party wall: not observable
                n = rng.poisson(wall_frac * rho * Lg * b["eave"])
                t = rng.uniform(0, 1, n)
                hz = rng.uniform(0.3, b["eave"] - 0.2, n)
                px = p[0] + t * (q[0] - p[0])
                py = p[1] + t * (q[1] - p[1])
                emit(px + rng.normal(0, noise_xy, n), py + rng.normal(0, noise_xy, n),
                     ground_z(px, py) + hz, wall_class)
    # remove wall points that lie strictly inside another building's roof (party walls)
    # ground (occluded under roofs)
    n = rng.poisson(rho * (xmax - xmin) * (ymax - ymin))
    gx, gy = rng.uniform(xmin, xmax, n), rng.uniform(ymin, ymax, n)
    m = ~shapely.contains_xy(roof_union, gx, gy)
    gx, gy = gx[m], gy[m]
    emit(gx, gy, ground_z(gx, gy) + rng.normal(0, noise_z, len(gx)), 2)
    # trees touching the gable house roof
    for cx, cy in ((31.5, 33.0), (14.0, 31.0)):
        k = rng.poisson(rho * 25)
        th = rng.uniform(0, 2 * np.pi, k)
        rr = 3.0 * np.sqrt(rng.uniform(0, 1, k))
        px, py = cx + rr * np.cos(th), cy + rr * np.sin(th)
        pz = ground_z(px, py) + rng.uniform(4, 10, k)
        emit(px, py, pz, tree_class, rng.integers(1, 3, k), 3)
    x = np.concatenate(xs); y = np.concatenate(ys); z = np.concatenate(zs)
    c = np.concatenate(cl); r_ = np.concatenate(rn); n_ = np.concatenate(nr)
    gps = np.full(len(x), 1.4e9)  # a fixed adjusted-GPS time
    pc = PointCloud(x, y, z, c, r_, n_, gps, None, f"synthetic_{scheme}")
    truth = gpd.GeoDataFrame(
        dict(id=[b["id"] for b in B], kind=[b["kind"] for b in B],
             roof=[b["roof"] for b in B]),
        geometry=[b["wall"] for b in B], crs="EPSG:32631")
    return pc, truth
