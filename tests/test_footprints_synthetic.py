"""Synthetic scenes through the footprint extraction (tools/footprints).

Run with a Python that has the packages of the Building footprints tool
(numpy, scipy, shapely, geopandas, numba, scikit-image, networkx, laspy):
    python -m pytest tests/test_footprints_synthetic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("geopandas")
pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import shapely
from shapely import affinity
from shapely.geometry import Polygon, Point, box

from footprints.config import Params
from footprints.boundary import trace_boundary
from footprints.regularize import regularize
from footprints.features import spacing_stats
from footprints.synth import make_scene
from footprints.pipeline import extract
from footprints.io_out import to_frames, write_outputs
from footprints.validate import validate

RNG = np.random.default_rng(1)


def _sample(poly, rho, offset=(0.0, 0.0)):
    x0, y0, x1, y1 = poly.bounds
    n = int((x1 - x0) * (y1 - y0) * rho)
    pts = np.column_stack([RNG.uniform(x0, x1, n), RNG.uniform(y0, y1, n)])
    return pts[shapely.contains_xy(poly, pts[:, 0], pts[:, 1])] + np.asarray(offset)


SHAPES = {
    "rect": (affinity.rotate(Polygon([(0, 0), (12, 0), (12, 8), (0, 8)]), 23, origin=(0, 0)), 4, 0),
    "L": (affinity.rotate(Polygon([(0, 0), (20, 0), (20, 6), (8, 6), (8, 15), (0, 15)]), -37, origin=(0, 0)), 6, 0),
    "court": (Polygon([(0, 0), (30, 0), (30, 30), (0, 30)], [[(10, 10), (20, 10), (20, 20), (10, 20)]]), 4, 1),
    "circle": (Point(0, 0).buffer(8, quad_segs=32), None, 0),
}


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("offset", [(0.0, 0.0), (569000.0, 6277000.0)])
def test_regularize_shapes(name, offset):
    g, nv, nh = SHAPES[name]
    xy = _sample(g, 12, offset)
    _, s95 = spacing_stats(xy)
    a, r, _ = trace_boundary(xy, s95)
    assert a.area > 0.9 * g.area, "alpha shape lost area (large-coordinate precision?)"
    res = regularize(a, 1 / np.sqrt(12), s95, r, Params())
    p = affinity.translate(res.polygon, -offset[0], -offset[1])
    iou = p.intersection(g).area / p.union(g).area
    assert iou > 0.94
    assert res.status == 0
    if nv is not None:
        assert len(p.exterior.coords) - 1 == nv
        assert len(p.interiors) == nh
    else:
        assert res.model == "circle"


@pytest.mark.parametrize("offset", [(0.0, 0.0), (569000.0, 6277000.0)])
def test_regularize_arc_bay(offset):
    """A rectangular house with a semicircular stair tower keeps its arc."""
    body = Polygon([(0, 0), (20, 0), (20, 12), (0, 12)])
    g = affinity.rotate(body.union(Point(8, 12).buffer(3, quad_segs=32)), 17, origin=(0, 0))
    xy = _sample(g, 12, offset)
    _, s95 = spacing_stats(xy)
    a, r, _ = trace_boundary(xy, s95)
    res = regularize(a, 1 / np.sqrt(12), s95, r, Params())
    p = affinity.translate(res.polygon, -offset[0], -offset[1])
    assert "arc" in res.model
    assert p.intersection(g).area / p.union(g).area > 0.95
    off = Params(); off.enable_arcs = False
    plain = affinity.translate(regularize(a, 1 / np.sqrt(12), s95, r, off).polygon, -offset[0], -offset[1])
    assert p.symmetric_difference(g).area < plain.symmetric_difference(g).area


def _edge_dirs(p, min_len=3.0):
    c = np.asarray(p.exterior.coords)
    d = np.diff(c, axis=0)
    L = np.hypot(*d.T)
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))[L >= min_len] % 180, L


def _has_stair(p, short=2.5):
    c = np.asarray(p.exterior.coords)
    d = np.diff(c, axis=0)
    L = np.hypot(*d.T)
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    t = (np.roll(a, -1) - a + 180) % 360 - 180
    run = 0
    for k in range(len(L)):
        if L[k] < short and 60 <= abs(t[k]) <= 120 and (run == 0 or np.sign(t[k]) != np.sign(t[k - 1])):
            run += 1
            if run >= 3:
                return True
        else:
            run = 0
    return False


@pytest.mark.parametrize("offset", [(0.0, 0.0), (569000.0, 6277000.0)])
def test_oblique_wall_no_staircase(offset):
    """A house whose short side is cut by a 25 deg wall keeps one straight oblique edge."""
    g = affinity.rotate(Polygon([(0, 0), (24, 0), (24, 6), (18, 12), (0, 12)]), 10, origin=(0, 0))
    g = Polygon([(0, 0), (24, 0), (24, 4), (10, 4 + 14 * np.tan(np.radians(25))), (0, 10.5)])
    xy = _sample(g, 12, offset)
    _, s95 = spacing_stats(xy)
    a, r, _ = trace_boundary(xy, s95)
    res = regularize(a, 1 / np.sqrt(12), s95, r, Params())
    p = affinity.translate(res.polygon, -offset[0], -offset[1])
    assert not _has_stair(p)
    assert p.intersection(g).area / p.union(g).area > 0.95


@pytest.mark.parametrize("offset", [(0.0, 0.0), (569000.0, 6277000.0)])
def test_near_right_angle_not_forced(offset):
    """A 30 m block whose end wall is 5 deg off square keeps its 85 deg corner."""
    t = np.tan(np.radians(5))
    g = affinity.rotate(Polygon([(0, 0), (30, 0), (30 + 12 * t, 12), (0, 12)]), 31, origin=(0, 0))
    xy = _sample(g, 12, offset)
    _, s95 = spacing_stats(xy)
    a, r, _ = trace_boundary(xy, s95)
    res = regularize(a, 1 / np.sqrt(12), s95, r, Params())
    p = affinity.translate(res.polygon, -offset[0], -offset[1])
    dirs, _ = _edge_dirs(p, 8.0)
    want = np.array([31.0, 31.0 + 90 - 5])            # long side and the 85 deg end wall
    err = [min(abs(((d - w + 90) % 180) - 90) for d in dirs) for w in want]
    assert max(err) < 1.5, (res.model, dirs)
    assert p.intersection(g).area / p.union(g).area > 0.96


@pytest.fixture(scope="module")
def scene_result():
    pc, truth = make_scene(rho=15, scheme="asprs", seed=0)
    res = extract(pc, "asprs", Params(workers=1, enable_step_split=True), tile_id="t", log=lambda s: None)
    return pc, truth, res


def test_pipeline_wall_accuracy(scene_result):
    _, truth, res = scene_result
    roof, wall = to_frames(res.buildings, "EPSG:32631")
    r = validate(wall, truth)
    assert r["pairs"]["iou"]["median"] > 0.98
    assert abs(r["offset"]["mu_sys"]) < 0.05
    assert r["isprs"]["completeness_ge50"] == 1.0


def test_pipeline_overhang_estimates(scene_result):
    _, _, res = scene_result
    by = {}
    for b in res.buildings:
        a = b["attrs"]
        if a["roof_type"] == "hip":
            by["hip"] = a
        elif a["roof_type"] == "gable" and 85 < a["area_roof"] < 100:   # the 10 x 8 gable house
            by["gable"] = a
    assert abs(by["hip"]["overhang_eave_med"] - 0.40) < 0.1
    assert abs(by["gable"]["overhang_eave_med"] - 0.50) < 0.1
    assert abs(by["gable"]["overhang_gable_med"] - 0.20) < 0.1


def test_step_split_and_party_walls(scene_result):
    _, _, res = scene_result
    kids = [b for b in res.buildings if b["n_children"] > 1]
    assert len(kids) == 2
    a, b = kids[0]["geom_wall"], kids[1]["geom_wall"]
    assert a.intersection(b).area < 0.5          # no overlap
    assert a.distance(b) < 0.05                  # shared party wall kept coincident


def test_exports_roundtrip(scene_result, tmp_path):
    _, _, res = scene_result
    roof, wall = to_frames(res.buildings, "EPSG:32631")
    w = write_outputs(roof, wall, tmp_path, "t", ("gpkg", "shp"))
    assert w["verification"]["ok"]


def test_large_coordinates_equivalent():
    """Same scene shifted to large national-grid coordinates gives the same footprints."""
    pc, truth = make_scene(rho=10, scheme="asprs", seed=3)
    pc.x = pc.x + 569000.0
    pc.y = pc.y + 6277000.0
    res = extract(pc, "asprs", Params(workers=1), tile_id="L", log=lambda s: None)
    roof, wall = to_frames(res.buildings, "EPSG:32631")
    truth = truth.set_geometry(truth.geometry.translate(569000.0, 6277000.0))
    r = validate(wall, truth)
    assert r["isprs"]["completeness_ge50"] == 1.0
    assert r["pairs"]["iou"]["median"] > 0.97


def _jogs(p, short=2.5):
    """Z-steps: short edges whose two corners turn ~90 deg in opposite senses."""
    c = np.asarray(p.exterior.coords)[:-1]
    e = np.roll(c, -1, axis=0) - c
    L = np.hypot(*e.T)
    a = np.arctan2(e[:, 1], e[:, 0])
    t = np.degrees((a - np.roll(a, 1) + np.pi) % (2 * np.pi) - np.pi)
    tn = np.roll(t, -1)
    return int(np.sum((L < short) & (np.abs(np.abs(t) - 90) < 20) & (np.abs(np.abs(tn) - 90) < 20)
                      & (np.sign(t) != np.sign(tn))))


def _fit(g, offset, seed=3, rho=12):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = g.bounds
    n = int((x1 - x0) * (y1 - y0) * rho)
    pts = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    xy = pts[shapely.contains_xy(g, pts[:, 0], pts[:, 1])] + np.asarray(offset)
    _, s95 = spacing_stats(xy)
    a, r, _ = trace_boundary(xy, s95)
    res = regularize(a, 1 / np.sqrt(rho), s95, r, Params())
    return res, affinity.translate(res.polygon, -offset[0], -offset[1])


@pytest.mark.parametrize("offset", [(0.0, 0.0), (569000.0, 6277000.0)])
def test_staggered_terrace_keeps_its_steps(offset):
    """Five staggered terraced houses (6 m wide, each set back 1.5 m): 8 real Z-steps."""
    houses = [box(6 * k, 1.5 * k, 6 * k + 6, 1.5 * k + 10) for k in range(5)]
    g = affinity.rotate(shapely.union_all(houses), 21, origin=(0, 0))
    res, p = _fit(g, offset)
    assert _jogs(p) >= 6, (res.model, res.assembly, _jogs(p))
    assert p.intersection(g).area / p.union(g).area > 0.95


@pytest.mark.parametrize("offset", [(0.0, 0.0), (569000.0, 6277000.0)])
def test_real_short_step_corner_is_kept(offset):
    """A corner built as four real 1.5 m x 1.5 m steps (the pattern staircase removal targets),
    at an urban density (25 pts/m2): the points follow the steps, so the evidence keeps them.
    (At ~12 pts/m2 a 1.5 m step holds too few boundary points to be resolved at all.)"""
    ring = [(0, 0), (24, 0), (24, 6)]
    x, y = 24.0, 6.0
    for _ in range(4):
        x -= 1.5; ring.append((x, y)); y += 1.5; ring.append((x, y))
    ring += [(0, y)]
    g = affinity.rotate(Polygon(ring), 17, origin=(0, 0))
    res, p = _fit(g, offset, rho=25)
    assert _jogs(p) >= 4, (res.model, res.assembly, _jogs(p))
    assert p.intersection(g).area / p.union(g).area > 0.96
