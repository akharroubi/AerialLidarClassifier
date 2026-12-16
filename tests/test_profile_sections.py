"""Tests of tools/profile_sections.py (the Profiles and cross-sections engine).

The scenes are synthetic and have known answers: a plane, a surface with
known breaks, ground that is missing over a known interval. What the
engine computes is compared with those answers and, on random ground,
with an independent computation (the triangulation of all the points at
once, read by point location instead of by the crossing of its sides).

Run with a Python that has numpy, laspy (with a LAZ backend) and scipy:
    python -m pytest tests/test_profile_sections.py
"""
import csv
import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")
pytest.importorskip("scipy")
from scipy.spatial import Delaunay  # noqa: E402

TESTS = Path(__file__).resolve().parent
TOOL = TESTS.parent / "tools" / "profile_sections.py"
_spec = importlib.util.spec_from_file_location("profile_sections", TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)
sys.path.insert(0, str(TESTS))
import crs_fixtures  # noqa: E402

FOOT = 0.3048


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def plane(x, y):
    return 100.0 + 0.1 * np.asarray(x) + 0.2 * np.asarray(y)


def write_cloud(path, x, y, z, classes=None, keys=None, scale=0.001, withheld=None):
    """A LAS 1.2 file (point format 3) with these points, class 2 unless given."""
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [scale, scale, scale]
    header.offsets = [0.0, 0.0, 0.0]
    if keys is not None:
        header.vlrs.extend(crs_fixtures.geotiff_records(laspy, keys))
    cloud = laspy.LasData(header)
    cloud.x = np.asarray(x, dtype=np.float64)
    cloud.y = np.asarray(y, dtype=np.float64)
    cloud.z = np.asarray(z, dtype=np.float64)
    count = len(cloud.x)
    cloud.classification = (np.full(count, 2, dtype=np.uint8) if classes is None
                            else np.asarray(classes, dtype=np.uint8))
    if withheld is not None:
        cloud.withheld = np.asarray(withheld, dtype=np.uint8)
    cloud.write(str(path))
    return path


def scattered(seed, x0, x1, y0, y1, spacing=0.5):
    """Points on a grid moved at random by up to 0.3 of its spacing, stored
    at the millimetre: no three on a line, no four on a circle."""
    rng = np.random.default_rng(seed)
    xs = np.arange(x0, x1 + spacing / 2, spacing)
    ys = np.arange(y0, y1 + spacing / 2, spacing)
    xx, yy = np.meshgrid(xs, ys)
    x = xx.ravel() + rng.uniform(-0.3, 0.3, xx.size) * spacing
    y = yy.ravel() + rng.uniform(-0.3, 0.3, yy.size) * spacing
    return np.round(x, 3), np.round(y, 3)


def cross(identifier, centre, tangent, left, right, station=None):
    """A cross-section as the QGIS side describes it: from the left end to
    the right end, looking along the tangent; R = (Ty, -Tx) points right."""
    centre = np.asarray(centre, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    tangent = tangent / np.hypot(*tangent)
    right_normal = np.array([tangent[1], -tangent[0]])
    start = centre - left * right_normal
    end = centre + right * right_normal
    return {"id": identifier, "kind": "cross", "axis": "A1", "station": station,
            "label": None, "path": [start.tolist(), end.tolist()], "origin": left,
            "base": None, "marks": [[left, "axis"]]}


def line(identifier, path, kind="line", base=None, marks=()):
    return {"id": identifier, "kind": kind, "axis": None, "station": None, "label": None,
            "path": [list(map(float, vertex)) for vertex in path], "origin": 0.0,
            "base": base, "marks": [list(mark) for mark in marks]}


def run(tmp_path, inputs, profiles, name="work", **options):
    work = tmp_path / name
    work.mkdir()
    job = {"inputs": [str(path) for path in inputs], "work": str(work),
           "ground_classes": [2], "profiles": profiles, "max_edge": 2.0,
           "tolerance": 0.0, "max_points": 0, "table_step": 0.0, "write_csv": True}
    job.update(options)
    messages = []
    summary = tool.run(job, lambda kind, value: messages.append((kind, value)))
    with open(work / "sections.jsonl", encoding="utf-8") as handle:
        results = [json.loads(text) for text in handle]
    return summary, results, work


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def height_at(result, distance):
    """Height of the delivered line of ``result`` at ``distance`` (None in a gap)."""
    for part in result["parts"]:
        if part["d"][0] - 1e-9 <= distance <= part["d"][-1] + 1e-9:
            return float(np.interp(distance, part["d"], part["z"]))
    return None


@pytest.fixture
def plane_cloud(tmp_path):
    x, y = scattered(1, -6, 32, -12, 12)
    return write_cloud(tmp_path / "plane.las", x, y, plane(x, y))


# ---------------------------------------------------------------------------
# A. A straight axis over a plane
# ---------------------------------------------------------------------------

def test_cross_section_of_a_plane_is_exact(tmp_path, plane_cloud):
    """Eastbound axis, station 10, left 3, right 5: ends (10, 3) and
    (10, -5), heights 101.6, 101.0 and 100.0 at offsets -3, 0 and +5."""
    section = cross("A1 1+010", (10.0, 0.0), (1.0, 0.0), 3.0, 5.0, station=1010.0)
    summary, results, work = run(tmp_path, [plane_cloud], [section], tolerance=0.03)
    result = results[0]
    assert result["status"] == "complete"
    assert result["coverage"] == pytest.approx(1.0)
    assert result["gaps"] == []
    assert result["length"] == pytest.approx(8.0)
    part = result["parts"][0]
    # The points are stored at the millimetre: the plane through them is the
    # plane to a few tenths of a millimetre.
    assert part["d"] == pytest.approx([0.0, 3.0, 8.0])
    assert part["z"] == pytest.approx([101.6, 101.0, 100.0], abs=1e-3)
    assert part["role"] == ["left_end", "axis", "right_end"]
    assert list(zip(part["x"], part["y"])) == pytest.approx([(10, 3), (10, 0), (10, -5)])
    assert result["deviation"] <= 0.03
    assert summary["profiles"] == 1 and summary["complete"] == 1

    rows = rows_of(work / "profile_points.csv")
    assert [row["profile"] for row in rows] == ["A1 1+010"] * 3
    assert [float(row["offset"]) for row in rows] == [-3.0, 0.0, 5.0]
    assert [float(row["distance"]) for row in rows] == [0.0, 3.0, 8.0]
    assert [float(row["station"]) for row in rows] == [1010.0] * 3
    assert [(float(row["x"]), float(row["y"])) for row in rows] == [(10, 3), (10, 0), (10, -5)]
    assert [float(row["z"]) for row in rows] == pytest.approx([101.6, 101.0, 100.0], abs=1e-3)
    assert [row["role"] for row in rows] == ["left_end", "axis", "right_end"]


def test_every_vertex_of_the_full_line_lies_on_the_plane(tmp_path, plane_cloud):
    section = cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 5.0)
    _summary, results, _work = run(tmp_path, [plane_cloud], [section], tolerance=0.0)
    part = results[0]["parts"][0]
    assert len(part["d"]) > 10                    # one vertex per side crossed
    assert np.all(np.diff(part["d"]) > 0)
    assert part["z"] == pytest.approx(plane(part["x"], part["y"]), abs=1e-3)


def test_points_on_a_square_grid_cut_along_a_grid_line(tmp_path):
    """Corners of triangles exactly on the cut, and sides that lie along it."""
    xx, yy = np.meshgrid(np.arange(0.0, 21.0), np.arange(-6.0, 7.0))
    cloud = write_cloud(tmp_path / "grid.las", xx.ravel(), yy.ravel(),
                        plane(xx.ravel(), yy.ravel()))
    sections = [cross("on", (10.0, 0.0), (1.0, 0.0), 4.0, 4.0),
                cross("between", (10.5, 0.0), (1.0, 0.0), 4.0, 4.0),
                line("diagonal", [(2.0, -4.0), (10.0, 4.0)])]
    _summary, results, _work = run(tmp_path, [cloud], sections)
    for result in results:
        assert result["status"] == "complete", result["id"]
        for part in result["parts"]:
            assert np.all(np.diff(part["d"]) > 0)
            assert part["z"] == pytest.approx(plane(part["x"], part["y"]), abs=1e-9)
    assert results[0]["parts"][0]["d"] == pytest.approx(np.arange(0.0, 9.0))


def test_reversed_cut_gives_the_same_ground(tmp_path, plane_cloud):
    forward = line("f", [(4.0, -5.0), (15.0, 6.0)])
    backward = line("b", [(15.0, 6.0), (4.0, -5.0)])
    _summary, results, _work = run(tmp_path, [plane_cloud], [forward, backward])
    first, second = results
    length = first["length"]
    assert second["length"] == pytest.approx(length)
    d = np.asarray(first["parts"][0]["d"])
    mirrored = length - np.asarray(second["parts"][0]["d"])[::-1]
    assert mirrored == pytest.approx(d, abs=1e-9)
    assert second["parts"][0]["z"][::-1] == pytest.approx(first["parts"][0]["z"], abs=1e-9)


# ---------------------------------------------------------------------------
# C. A supplied line with a bend; a long profile cut into pieces
# ---------------------------------------------------------------------------

def test_bent_line_keeps_its_length_and_its_bend(tmp_path, plane_cloud):
    """S07 follows (0, 0), (3, 0), (3, 4): length 7, the bend at 3; it has
    no station and no offset."""
    supplied = line("S07", [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)])
    _summary, results, work = run(tmp_path, [plane_cloud], [supplied])
    result = results[0]
    assert result["length"] == pytest.approx(7.0)
    part = result["parts"][0]
    # The slope of the plane changes at the bend: it is a vertex of the line.
    at_bend = int(np.argmin(np.abs(np.asarray(part["d"]) - 3.0)))
    assert part["d"][at_bend] == pytest.approx(3.0, abs=1e-9)
    assert part["z"][at_bend] == pytest.approx(100.3, abs=1e-3)
    assert (part["x"][at_bend], part["y"][at_bend]) == pytest.approx((3.0, 0.0))
    assert part["role"][0] == "start" and part["role"][-1] == "end"
    assert part["z"] == pytest.approx(plane(part["x"], part["y"]), abs=1e-3)
    # Within 0.03, three vertices are enough, and the line in space still
    # turns at the corner of the path.
    _summary, results, work = run(tmp_path, [plane_cloud], [supplied], name="simple",
                                  tolerance=0.03)
    result = results[0]
    assert len(result["parts"][0]["d"]) == 3 and result["deviation"] <= 0.03
    corners = np.asarray(result["lines"][0])
    assert any(np.allclose(corner[:2], (3.0, 0.0)) for corner in corners)
    assert corners[:, 2] == pytest.approx(plane(corners[:, 0], corners[:, 1]), abs=0.03)
    rows = rows_of(work / "profile_points.csv")
    assert {row["station"] for row in rows} == {""}
    assert {row["offset"] for row in rows} == {""}


def test_line_in_space_follows_a_bend_the_profile_does_not_need(tmp_path):
    """On flat ground the profile is one straight line, and its line in
    space still goes round the corner of the path."""
    x, y = scattered(2, -3, 12, -3, 12)
    cloud = write_cloud(tmp_path / "flat.las", x, y, np.full(x.size, 50.0))
    bent = line("bent", [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0)])
    _summary, results, _work = run(tmp_path, [cloud], [bent], tolerance=0.01)
    assert results[0]["parts"][0]["d"] == pytest.approx([0.0, 16.0])
    assert np.asarray(results[0]["lines"][0]) == pytest.approx(
        np.array([[0.0, 0.0, 50.0], [8.0, 0.0, 50.0], [8.0, 8.0, 50.0]]))


def test_long_profile_is_continuous_across_its_pieces(tmp_path):
    """A 300 m path is triangulated in pieces of 50 m: the line has no gap
    and no extra vertex where two pieces meet, and the stations stay."""
    x, y = scattered(3, -4, 304, -4, 4, spacing=1.0)
    cloud = write_cloud(tmp_path / "strip.las", x, y, plane(x, y))
    stations = [[float(value), "station"] for value in range(0, 301, 10)]
    profile = line("A1 long", [(0.0, 0.0), (300.0, 0.0)], kind="long", base=1000.0,
                   marks=stations)
    assert len(tool.path_pieces(np.array([[0.0, 0.0], [300.0, 0.0]]),
                                np.array([0.0, 300.0]), 50.0)) == 6
    _summary, results, work = run(tmp_path, [cloud], [profile], tolerance=0.03)
    result = results[0]
    assert result["status"] == "complete" and result["gaps"] == []
    part = result["parts"][0]
    # A plane within 0.03: only the ends and the stations are left.
    assert part["d"] == pytest.approx(np.arange(0.0, 301.0, 10.0))
    assert part["z"] == pytest.approx(100.0 + 0.1 * np.arange(0.0, 301.0, 10.0), abs=1e-3)
    assert part["role"][0] == "station" and set(part["role"]) == {"station"}
    rows = rows_of(work / "profile_points.csv")
    assert [float(row["station"]) for row in rows] == pytest.approx(
        1000.0 + np.arange(0.0, 301.0, 10.0))
    # With every vertex kept, none lies at the limit of a piece (50, 100...).
    _summary, results, _work = run(tmp_path, [cloud], [dict(profile, marks=[])], name="full")
    d = np.asarray(results[0]["parts"][0]["d"])
    assert len(results[0]["parts"]) == 1
    assert not np.any(np.isclose(d[1:-1] % 50.0, 0.0, atol=1e-9))


# ---------------------------------------------------------------------------
# D. Missing ground
# ---------------------------------------------------------------------------

def test_missing_ground_is_a_gap_never_a_bridge(tmp_path):
    """Ground on [0, 3] and [7, 10] of a 10 m line: two parts, 60 %
    coverage, a longest gap of 4, no height at 5."""
    xs = np.concatenate((np.arange(0.0, 3.01, 0.25), np.arange(7.0, 10.01, 0.25)))
    xx, yy = np.meshgrid(xs, np.arange(-3.0, 3.01, 0.25))
    cloud = write_cloud(tmp_path / "gap.las", xx.ravel(), yy.ravel(),
                        plane(xx.ravel(), yy.ravel()))
    profile = line("gap", [(0.0, 0.1), (10.0, 0.1)])
    summary, results, work = run(tmp_path, [cloud], [profile], max_edge=1.0, tolerance=0.03,
                                 table_step=1.0)
    result = results[0]
    assert result["status"] == "partial"
    assert len(result["parts"]) == 2
    assert result["coverage"] == pytest.approx(0.6)
    assert result["longest_gap"] == pytest.approx(4.0)
    assert result["gaps"] == [pytest.approx([3.0, 7.0])]
    assert [part["d"][0] for part in result["parts"]] == pytest.approx([0.0, 7.0])
    assert [part["d"][-1] for part in result["parts"]] == pytest.approx([3.0, 10.0])
    assert result["parts"][0]["role"] == ["start", "gap_edge"]
    assert result["parts"][1]["role"] == ["gap_edge", "end"]
    assert height_at(result, 5.0) is None
    for space_line in result["lines"]:
        xs_of_line = [vertex[0] for vertex in space_line]
        assert max(xs_of_line) <= 3.0 + 1e-9 or min(xs_of_line) >= 7.0 - 1e-9
    assert summary["partial"] == 1 and summary["gap_length"] == pytest.approx(4.0)
    table = rows_of(work / "profile_table.csv")
    assert [float(row["distance"]) for row in table] == pytest.approx(np.arange(0.0, 11.0))
    heights = {float(row["distance"]): row["z"] for row in table}
    assert [heights[d] for d in (4.0, 5.0, 6.0)] == ["", "", ""]
    assert float(heights[3.0]) == pytest.approx(100.32, abs=1e-3)
    assert float(heights[7.0]) == pytest.approx(100.72, abs=1e-3)


def test_profiles_without_ground_stay_in_the_results(tmp_path, plane_cloud):
    """One cut over the ground, one beside it, one over points of another class."""
    x, y = scattered(4, 100, 110, -3, 3)
    other = write_cloud(tmp_path / "other.las", x, y, plane(x, y), classes=np.full(x.size, 6))
    sections = [cross("over", (10.0, 0.0), (1.0, 0.0), 3.0, 3.0),
                cross("beside", (60.0, 0.0), (1.0, 0.0), 3.0, 3.0),
                cross("class 6", (105.0, 0.0), (1.0, 0.0), 2.0, 2.0)]
    summary, results, work = run(tmp_path, [plane_cloud, other], sections)
    assert [result["id"] for result in results] == ["over", "beside", "class 6"]
    assert [result["status"] for result in results] == ["complete", "empty", "empty"]
    assert results[1]["parts"] == [] and results[1]["coverage"] == 0.0
    assert results[1]["gaps"] == [pytest.approx([0.0, 6.0])]
    assert (summary["complete"], summary["partial"], summary["empty"]) == (1, 0, 2)
    assert int(summary["corridor_classes"]["6"]) > 0
    assert {row["profile"] for row in rows_of(work / "profile_points.csv")} == {"over"}


def test_no_point_of_the_ground_class(tmp_path):
    x, y = scattered(5, 0, 20, -5, 5)
    cloud = write_cloud(tmp_path / "unclassified.las", x, y, plane(x, y),
                        classes=np.ones(x.size))
    summary, results, _work = run(tmp_path, [cloud],
                                  [cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 3.0)])
    assert results[0]["status"] == "empty"
    assert summary["ground_points"] == 0
    assert list(summary["corridor_classes"]) == ["1"]


def test_withheld_ground_points_are_not_used(tmp_path):
    x, y = scattered(6, 0, 20, -5, 5)
    z = plane(x, y)
    spike = np.arange(x.size) % 7 == 0
    z[spike] += 5.0
    cloud = write_cloud(tmp_path / "withheld.las", x, y, z, withheld=spike)
    summary, results, _work = run(tmp_path, [cloud],
                                  [cross("c", (10.0, 0.0), (1.0, 0.0), 4.0, 4.0)])
    part = results[0]["parts"][0]
    assert results[0]["status"] == "complete"
    assert part["z"] == pytest.approx(plane(part["x"], part["y"]), abs=1e-3)
    # Counted where they matter: near the cut.
    assert 0 < summary["withheld_ground_points"] <= int(spike.sum())


# ---------------------------------------------------------------------------
# E. Fewest vertices within a vertical tolerance
# ---------------------------------------------------------------------------

def test_a_notch_keeps_all_its_vertices():
    d = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    z = np.array([10.0, 10.0, 9.0, 10.0, 10.0])
    assert tool.fewest_vertices(d, z, 0.03).tolist() == [0, 1, 2, 3, 4]
    flat = np.full(5, 10.0)
    assert tool.fewest_vertices(d, flat, 0.03).tolist() == [0, 4]
    assert tool.fewest_vertices(d, flat, 0.0).tolist() == [0, 1, 2, 3, 4]


def test_profile_over_the_point_limit_keeps_its_vertices_and_is_marked(tmp_path):
    """A notch of 1 m: five vertices are needed at 0.03; a limit of 3
    changes nothing but the mark."""
    xs = np.repeat(np.arange(0.0, 5.0), 2)
    ys = np.tile([-1.0, 1.0], 5)
    zs = np.repeat([10.0, 10.0, 9.0, 10.0, 10.0], 2)
    cloud = write_cloud(tmp_path / "notch.las", xs, ys, zs)
    profile = line("notch", [(0.0, 0.0), (4.0, 0.0)])
    summary, results, _work = run(tmp_path, [cloud], [profile], tolerance=0.03, max_points=3,
                                  max_edge=3.0)
    part = results[0]["parts"][0]
    assert part["d"] == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
    assert part["z"] == pytest.approx([10.0, 10.0, 9.0, 10.0, 10.0])
    assert results[0]["vertices"] == 5 and results[0]["over_limit"] is True
    assert summary["over_limit"] == 1
    _summary, results, _work = run(tmp_path, [cloud], [profile], name="free", tolerance=0.03,
                                   max_points=5, max_edge=3.0)
    assert results[0]["over_limit"] is False


def _within(d, z, kept, tolerance):
    return np.max(np.abs(np.interp(d, d[kept], z[kept]) - z)) <= tolerance + 1e-12


def test_fewest_vertices_is_the_minimum_on_small_lines():
    """Against every subset of the vertices, on 200 random lines."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        count = int(rng.integers(3, 11))
        d = np.cumsum(rng.uniform(0.2, 2.0, count))
        z = np.cumsum(rng.normal(0.0, 0.05, count))
        tolerance = float(rng.uniform(0.01, 0.12))
        kept = tool.fewest_vertices(d, z, tolerance)
        assert kept[0] == 0 and kept[-1] == count - 1
        assert _within(d, z, kept, tolerance)
        fewest = count
        for size in range(0, count - 1):
            for middle in itertools.combinations(range(1, count - 1), size):
                if _within(d, z, np.array((0,) + middle + (count - 1,)), tolerance):
                    fewest = size + 2
                    break
            if fewest < count:
                break
        assert len(kept) == fewest


def test_simplified_part_keeps_marks_and_tolerance_on_a_long_line():
    rng = np.random.default_rng(8)
    count = 6000                                   # three runs of 2,000 vertices
    d = np.cumsum(rng.uniform(0.05, 0.4, count))
    z = np.cumsum(rng.normal(0.0, 0.01, count))
    fixed = np.zeros(count, dtype=bool)
    fixed[[17, 2500, 4999]] = True
    kept = tool.simplify_part(d, z, 0.03, fixed)
    assert np.all(np.diff(kept) > 0) and kept[0] == 0 and kept[-1] == count - 1
    assert {17, 2500, 4999} <= set(kept.tolist())
    assert tool.largest_deviation(d, z, kept) <= 0.03 + 1e-12
    assert len(kept) < count / 3
    # Not more vertices than a simplification of the whole line in one run
    # needs, but for the joins of the runs and the marks.
    whole = tool.fewest_vertices(d, z, 0.03)
    assert len(kept) <= len(whole) + 2 * (3 + 2)


# ---------------------------------------------------------------------------
# The section against an independent computation
# ---------------------------------------------------------------------------

def _reference(x, y, z, path, max_edge, step=0.01, max_circle=None):
    """Heights along a path from the triangulation of all the points at
    once, by point location: (distances, heights, supported). A triangle
    supports the line when none of its sides is longer than ``max_edge``
    and the circle through its corners has a radius of ``max_circle`` at
    most (twice ``max_edge`` when not given)."""
    max_circle = 2.0 * max_edge if max_circle is None else max_circle
    points = np.column_stack((x, y))
    mesh = Delaunay(points)
    path = np.asarray(path, dtype=float)
    cum = tool.path_distances(path)
    distances = np.arange(0.0, cum[-1] + step / 2, step)
    px, py = tool.points_on_path(path, cum, distances)
    simplex = mesh.find_simplex(np.column_stack((px, py)))
    heights = np.full(distances.size, np.nan)
    supported = np.zeros(distances.size, dtype=bool)
    inside = np.flatnonzero(simplex >= 0)
    corners = mesh.simplices[simplex[inside]]
    transform = mesh.transform[simplex[inside]]
    delta = np.column_stack((px[inside], py[inside])) - transform[:, 2]
    bary = np.einsum("nij,nj->ni", transform[:, :2], delta)
    weights = np.column_stack((bary, 1.0 - bary.sum(axis=1)))
    heights[inside] = np.sum(weights * z[corners], axis=1)
    corner_xy = points[corners]
    sides = np.max([np.hypot(*(corner_xy[:, a] - corner_xy[:, b]).T)
                    for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    a, b, c = corner_xy[:, 0], corner_xy[:, 1], corner_xy[:, 2]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    product = (np.hypot(*(a - b).T) * np.hypot(*(b - c).T) * np.hypot(*(c - a).T))
    with np.errstate(divide="ignore"):
        radius = product / (4.0 * area)          # R = abc / 4K, another formula than the tool's
    supported[inside] = (sides <= max_edge) & (radius <= max_circle)
    return distances, heights, supported


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_section_equals_the_triangulation_of_all_the_points(tmp_path, seed):
    """Rough ground with holes: the line made from the points near each
    piece is the section of the triangulation of all the points."""
    rng = np.random.default_rng(seed)
    count = 9000
    x = np.round(rng.uniform(0.0, 60.0, count), 3)
    y = np.round(rng.uniform(0.0, 40.0, count), 3)
    z = np.round(20.0 + 0.5 * np.sin(x / 3.0) + 0.3 * np.cos(y / 2.0)
                 + rng.normal(0.0, 0.02, count), 3)
    # Holes: a building, a pond, and a thin strip without points.
    hole = (((x > 20) & (x < 27) & (y > 10) & (y < 22)) | (np.hypot(x - 45, y - 25) < 4.0)
            | ((y > 30) & (y < 31.6)))
    x, y, z = x[~hole], y[~hole], z[~hole]
    cloud = write_cloud(tmp_path / "rough.las", x, y, z)
    max_edge = 1.2
    paths = {"straight": [(2.0, 16.0), (58.0, 17.5)],
             "bent": [(5.0, 3.0), (30.0, 28.0), (55.0, 36.0)],
             "long": [(1.0, 1.0), (59.0, 39.0)]}
    profiles = [line(name, path) for name, path in paths.items()]
    summary, results, _work = run(tmp_path, [cloud], profiles, max_edge=max_edge)
    assert summary["max_circle"] == pytest.approx(2.0 * max_edge)
    for result in results:
        distances, heights, supported = _reference(x, y, z, paths[result["id"]], max_edge)
        mine = np.array([np.nan if (value := height_at(result, d)) is None else value
                         for d in distances])
        both = supported & ~np.isnan(mine)
        assert both.sum() > 1000
        assert np.max(np.abs(mine[both] - heights[both])) < 1e-9
        # The supported lengths agree but for the places sampled at the very
        # edge of a gap (two per gap, 1 cm apart).
        differing = np.count_nonzero(supported != ~np.isnan(mine))
        assert differing <= 2 * (len(result["gaps"]) + 1)
        assert result["gaps"], "the scene has holes on every path"
        covered = sum(part["d"][-1] - part["d"][0] for part in result["parts"])
        assert covered == pytest.approx(supported.sum() * 0.01, abs=0.05)


def _holed_ground(seed, count=9000):
    """Rough ground with a building, a pond and a strip without points."""
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(0.0, 60.0, count), 3)
    y = np.round(rng.uniform(0.0, 40.0, count), 3)
    z = np.round(20.0 + 0.5 * np.sin(x / 3.0) + 0.3 * np.cos(y / 2.0)
                 + rng.normal(0.0, 0.02, count), 3)
    hole = (((x > 20) & (x < 27) & (y > 10) & (y < 22)) | (np.hypot(x - 45, y - 25) < 4.0)
            | ((y > 30) & (y < 31.6)))
    return x[~hole], y[~hole], z[~hole]


def _supported_at(x, y, max_edge, max_circle, places):
    """Whether the triangulation of all the points has, at each place, a
    triangle within the two limits (the radius by R = abc / 4K)."""
    points = np.column_stack((x, y))
    mesh = Delaunay(points)
    simplex = mesh.find_simplex(np.asarray(places, dtype=float))
    found = np.zeros(len(simplex), dtype=bool)
    inside = np.flatnonzero(simplex >= 0)
    a, b, c = (points[mesh.simplices[simplex[inside], k]] for k in range(3))
    lengths = [np.hypot(*(p - q).T) for p, q in ((a, b), (b, c), (c, a))]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    with np.errstate(divide="ignore"):
        radius = lengths[0] * lengths[1] * lengths[2] / (4.0 * area)
    found[inside] = (np.maximum.reduce(lengths) <= max_edge) & (radius <= max_circle)
    return found


@pytest.mark.parametrize("seed, max_circle", [(21, None), (22, None), (23, 30.0), (24, 0.9)])
def test_every_part_ends_exactly_where_the_surface_of_all_the_points_ends(tmp_path, seed,
                                                                          max_circle):
    """The line is on the surface of the whole survey to its very ends: a
    hair inside each end of a part there is a triangle within the two
    limits, a hair outside there is none. With the default circle, with a
    wide one (the points loaded reach 60 from the paths) and with a narrow
    one."""
    x, y, z = _holed_ground(seed)
    cloud = write_cloud(tmp_path / "rough.las", x, y, z)
    max_edge = 1.2
    paths = {"straight": [(2.0, 16.0), (58.0, 17.5)],
             "bent": [(5.0, 3.0), (30.0, 28.0), (55.0, 36.0)],
             "rim": [(19.6, 2.0), (20.4, 38.0)],          # along the wall of the building
             "long": [(1.0, 1.0), (59.0, 39.0)]}
    profiles = [line(name, path) for name, path in paths.items()]
    summary, results, _work = run(tmp_path, [cloud], profiles, max_edge=max_edge,
                                  max_circle=max_circle)
    radius = 2.0 * max_edge if max_circle is None else max_circle
    assert summary["max_circle"] == pytest.approx(radius)
    hair = 1e-6
    ends = 0
    for result in results:
        path = np.asarray(paths[result["id"]], dtype=float)
        cum = tool.path_distances(path)
        inside, outside = [], []
        for part in result["parts"]:
            first, last = part["d"][0], part["d"][-1]
            inside += [first + hair, last - hair]
            if first > hair:
                outside.append(first - hair)
            if last < cum[-1] - hair:
                outside.append(last + hair)
        ends += len(outside)
        for places, expected in ((inside, True), (outside, False)):
            px, py = tool.points_on_path(path, cum, np.array(places))
            found = _supported_at(x, y, max_edge, radius, np.column_stack((px, py)))
            assert np.all(found == expected), (result["id"], expected, np.array(places)[
                found != expected])
    assert ends > 12


def test_a_line_given_in_two_halves_is_the_line_given_whole(tmp_path):
    """The pieces a path is cut into do not show in the result: one line,
    and the same line given as two that meet at an odd place, deliver the
    same points to the last digit of the coordinates of the files."""
    x, y, z = _holed_ground(31)
    cloud = write_cloud(tmp_path / "rough.las", x, y, z)
    start, end = np.array([1.0, 3.0]), np.array([59.0, 37.0])
    cut = start + (end - start) * 0.437
    whole = line("whole", [start, end])
    halves = [line("first", [start, cut]), line("second", [cut, end])]
    _s, (one,), _w = run(tmp_path, [cloud], [whole], name="whole", max_edge=1.2)
    _s, (first, second), _w = run(tmp_path, [cloud], halves, name="halves", max_edge=1.2)
    offset = float(np.hypot(*(cut - start)))

    def heights(result, shift=0.0):
        return {round(d + shift, 6): h for part in result["parts"]
                for d, h in zip(part["d"], part["z"])}

    joined = {**heights(first), **heights(second, offset)}
    alone = heights(one)
    shared = sorted(set(alone) & set(joined))
    assert len(shared) > 150
    assert max(abs(alone[d] - joined[d]) for d in shared) < 1e-9
    # But for the vertex the two halves put at their meeting place, the
    # same vertices: the same triangles carried both.
    extra = set(joined) - set(alone)
    assert all(abs(d - offset) < 1e-5 for d in extra), sorted(extra)
    assert not set(alone) - set(joined)


def test_the_two_sizes_of_a_triangle():
    """Longest side and radius of the circle, from the corners sorted by x
    then y: a 3-4-5 triangle, a triangle with three equal sides, three
    points on one line."""
    x = np.array([0.0, 0.0, 3.0, 10.0, 10.5, 11.0, 20.0, 21.0, 22.0])
    y = np.array([0.0, 4.0, 0.0, 0.0, np.sqrt(0.75), 0.0, 5.0, 6.0, 7.0])
    tri = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    sides, radius, centre_x, centre_y = tool.triangle_sizes(x, y, tri)
    assert sides == pytest.approx([5.0, 1.0, 2.0 * np.sqrt(2.0)])
    assert radius[:2] == pytest.approx([2.5, 1.0 / np.sqrt(3.0)])
    assert np.isinf(radius[2])
    # The centre, from the first corner: the middle of the long side of the 3-4-5.
    assert (centre_x[0], centre_y[0]) == pytest.approx((1.5, 2.0))
    # Far from the origin, as real coordinates are: the same numbers.
    far_sides, far_radius, far_cx, far_cy = tool.triangle_sizes(x + 4_000_000.0,
                                                                y + 600_000.0, tri)
    assert far_sides == pytest.approx(sides, abs=1e-9)
    assert far_radius[:2] == pytest.approx(radius[:2], abs=1e-9)
    assert far_cx[:2] == pytest.approx(centre_x[:2], abs=1e-9)
    assert far_cy[:2] == pytest.approx(centre_y[:2], abs=1e-9)


def test_a_thin_triangle_at_the_rim_of_a_wide_gap_carries_no_line(tmp_path):
    """Ground up to a rim with nothing beyond it. Three points of the rim
    lie almost on one line, the middle one 5 cm inside: a triangle with
    sides of 2, 1 and 1 that closes the rim, and no line is drawn on it. A
    circle wide enough to hold it draws it."""
    xs, ys = scattered(41, 0.0, 20.0, 0.0, 10.0)
    keep = ys >= 0.2
    x = np.concatenate((xs[keep], [9.0, 10.0, 11.0]))
    y = np.concatenate((ys[keep], [0.0, 0.05, 0.0]))         # the rim, bowed by 5 cm
    z = np.full(x.size, 10.0)
    cloud = write_cloud(tmp_path / "rim.las", x, y, z)
    section = line("across", [(10.2, 5.0), (10.2, -3.0)])
    summary, (result,), _w = run(tmp_path, [cloud], [section], name="default")
    assert summary["max_circle"] == pytest.approx(4.0)
    end = result["parts"][-1]["d"][-1]
    # It stops on the side from (10, 0.05) to (11, 0), at y = 0.04.
    assert 5.0 - end == pytest.approx(0.04, abs=1e-9)
    # The circle through (9, 0), (10, 0.05), (11, 0) has a radius of 10.025.
    _s, (wide,), _w = run(tmp_path, [cloud], [section], name="wide", max_circle=10.1)
    assert wide["parts"][-1]["d"][-1] == pytest.approx(5.0, abs=1e-9)     # the rim, y = 0
    _s, (narrow,), _w = run(tmp_path, [cloud], [section], name="narrow", max_circle=9.9)
    assert narrow["parts"][-1]["d"][-1] == pytest.approx(end, abs=1e-9)


def test_a_circle_too_small_for_the_longest_side_is_said(tmp_path, plane_cloud):
    """A circle that cannot hold a triangle with three sides of the longest
    side is accepted and said: the lines will have more gaps."""
    work = tmp_path / "work"
    work.mkdir()
    job = {"inputs": [str(plane_cloud)], "work": str(work), "ground_classes": [2],
           "profiles": [cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 5.0)], "max_edge": 2.0,
           "max_circle": 1.0, "tolerance": 0.0, "max_points": 0, "table_step": 0.0,
           "write_csv": False}
    said = []
    summary = tool.run(job, lambda kind, value: said.append((kind, value)))
    warnings = [text for kind, text in said if kind == "warning"]
    assert summary["max_circle"] == 1.0
    assert any("largest circle" in text and "more gaps" in text for text in warnings), warnings
    said.clear()
    (tmp_path / "second").mkdir()
    tool.run(dict(job, work=str(tmp_path / "second"), max_circle=1.2), lambda kind, value:
             said.append((kind, value)))
    assert not [text for kind, text in said if kind == "warning" and "circle" in text]
    for wrong in (-1.0, float("inf")):
        (tmp_path / f"wrong{wrong}").mkdir()
        with pytest.raises(tool.Refused, match="largest circle"):
            tool.run(dict(job, work=str(tmp_path / f"wrong{wrong}"), max_circle=wrong))


# ---------------------------------------------------------------------------
# F. Units
# ---------------------------------------------------------------------------

def test_the_same_ground_in_feet_and_in_metres(tmp_path):
    """One scene written in metres and in international feet, cut by the
    same lines given in the units of each file: the same ground."""
    x, y = scattered(14, -2, 42, -12, 12)
    z = 50.0 + 0.3 * np.sin(x / 2.0) + 0.05 * y
    metres = write_cloud(tmp_path / "metres.las", x, y, z, keys=crs_fixtures.LOCAL_METRES,
                         scale=0.0001)
    feet = write_cloud(tmp_path / "feet.las", x / FOOT, y / FOOT, z / FOOT,
                       keys=crs_fixtures.LOCAL_FEET, scale=0.0001)

    def profiles(factor):
        return [cross("c", (20.0 / factor, 0.0), (1.0, 0.0), 8.0 / factor, 10.0 / factor),
                line("l", [(0.0, -5.0 / factor), (40.0 / factor, 6.0 / factor)], kind="long",
                     base=0.0, marks=[[10.0 / factor, "station"], [20.0 / factor, "station"]])]

    in_m, results_m, _ = run(tmp_path, [metres], profiles(1.0), name="m", tolerance=0.02,
                             max_edge=None)
    in_ft, results_ft, _ = run(tmp_path, [feet], profiles(FOOT), name="ft",
                               tolerance=0.02 / FOOT, max_edge=None)
    assert in_m["units"]["xy"] == "metres" and in_m["max_edge"] == pytest.approx(2.0)
    assert in_ft["units"]["xy"] == "international feet"
    assert in_ft["units"]["xy_to_m"] == pytest.approx(FOOT)
    assert in_ft["max_edge"] == pytest.approx(2.0 / FOOT)       # 2 m, in feet
    assert in_m["max_circle"] == pytest.approx(4.0)             # twice the longest side
    assert in_ft["max_circle"] == pytest.approx(4.0 / FOOT)
    for metric, imperial in zip(results_m, results_ft):
        assert imperial["status"] == metric["status"] == "complete"
        assert imperial["length"] * FOOT == pytest.approx(metric["length"], abs=1e-6)
        # The two files store the same ground rounded on two different
        # grids (0.1 mm and 0.0001 ft): the full lines agree to that.
        for d in np.linspace(0.0, metric["length"], 400):
            assert height_at(imperial, d / FOOT) * FOOT == pytest.approx(
                height_at(metric, d), abs=2e-4)
        assert imperial["deviation"] * FOOT <= 0.02 + 1e-9
        assert abs(imperial["vertices"] - metric["vertices"]) <= 2


def test_geographic_coordinates_are_refused(tmp_path):
    x, y = scattered(15, 0, 10, 0, 10)
    geographic = [(1024, 2), (2048, 4326)]
    cloud = write_cloud(tmp_path / "degrees.las", x, y, plane(x, y), keys=geographic)
    with pytest.raises(tool.Refused, match="geographic coordinates"):
        run(tmp_path, [cloud], [line("l", [(1.0, 1.0), (9.0, 9.0)])])


def test_units_of_a_file_without_crs_are_said_to_be_assumed(tmp_path, plane_cloud):
    summary, _results, _work = run(tmp_path, [plane_cloud],
                                   [cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 3.0)])
    assert summary["units"]["detected"] is False
    assert summary["units"]["xy_to_m"] == 1.0
    summary, _results, _work = run(tmp_path, [plane_cloud],
                                   [cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 3.0)],
                                   name="forced", units="us_foot", max_edge=None)
    assert summary["units"]["xy"] == "US survey feet"
    assert summary["max_edge"] == pytest.approx(2.0 * 3937.0 / 1200.0)


def test_tiles_in_different_units_are_refused(tmp_path):
    x, y = scattered(16, 0, 10, 0, 10)
    first = write_cloud(tmp_path / "m.las", x, y, plane(x, y), keys=crs_fixtures.LOCAL_METRES)
    second = write_cloud(tmp_path / "ft.las", x, y, plane(x, y), keys=crs_fixtures.LOCAL_FEET)
    with pytest.raises(tool.Refused, match="not in the same units"):
        run(tmp_path, [first, second], [line("l", [(1.0, 1.0), (9.0, 9.0)])])


# ---------------------------------------------------------------------------
# G. Tiles: seams, order, overlap
# ---------------------------------------------------------------------------

def test_tiles_split_across_a_cut_give_the_same_lines(tmp_path):
    rng = np.random.default_rng(17)
    count = 6000
    x = np.round(rng.uniform(0.0, 40.0, count), 3)
    y = np.round(rng.uniform(0.0, 30.0, count), 3)
    z = np.round(10.0 + 0.4 * np.sin(x / 2.5) + rng.normal(0.0, 0.02, count), 3)
    whole = write_cloud(tmp_path / "whole.las", x, y, z)
    west = x < 20.0
    # The two tiles share a band of 1 m: its points are in both files.
    band = np.abs(x - 20.0) < 0.5
    first = write_cloud(tmp_path / "west.las", x[west | band], y[west | band], z[west | band])
    second = write_cloud(tmp_path / "east.las", x[~west | band], y[~west | band],
                         z[~west | band])
    far = write_cloud(tmp_path / "far.las", x + 500.0, y, z)
    profiles = [line("across", [(3.0, 14.0), (37.0, 16.0)]),
                cross("seam", (20.0, 15.0), (1.0, 0.0), 10.0, 10.0),
                line("bent", [(5.0, 5.0), (20.0, 25.0), (35.0, 6.0)])]
    one, results_one, _ = run(tmp_path, [whole], profiles, name="one", tolerance=0.03)
    two, results_two, _ = run(tmp_path, [first, second, far], profiles, name="two",
                              tolerance=0.03)
    swapped, results_swapped, _ = run(tmp_path, [far, second, first], profiles, name="swapped",
                                      tolerance=0.03)
    assert two["files_skipped"] == ["far.las"] and swapped["files_skipped"] == ["far.las"]
    assert two["ground_points"] > one["ground_points"]          # the shared band, twice
    for reference, split, reordered in zip(results_one, results_two, results_swapped):
        assert split["parts"] == reference["parts"]
        assert reordered["parts"] == reference["parts"]
        assert split["gaps"] == reference["gaps"]
        assert split["lines"] == reference["lines"]


# ---------------------------------------------------------------------------
# Very dense ground
# ---------------------------------------------------------------------------

def test_thinning_keeps_the_point_of_median_height_of_each_cell():
    x = np.array([0.01, 0.02, 0.03, 0.04, 0.11, 0.12, 0.26])
    y = np.array([0.01, 0.02, 0.03, 0.04, 0.01, 0.02, 0.01])
    z = np.array([5.0, 9.0, 7.0, 6.0, 1.0, 2.0, 3.0])
    kept = tool.thin_ground(x, y, z, 0.1)
    # Cell 0: heights 5, 6, 7, 9, the upper middle one (7). Cell 1: 1, 2 gives 2.
    assert sorted(zip(*map(np.ndarray.tolist, kept))) == [
        (0.03, 0.03, 7.0), (0.12, 0.02, 2.0), (0.26, 0.01, 3.0)]
    same = tool.thin_ground(x[::-1].copy(), y[::-1].copy(), z[::-1].copy(), 0.1)
    assert sorted(zip(*map(np.ndarray.tolist, same))) == sorted(
        zip(*map(np.ndarray.tolist, kept)))
    untouched = tool.thin_ground(x, y, z, 0.0)
    assert untouched[0] is x and untouched[2] is z


def test_thinned_dense_ground_gives_a_calmer_line_on_the_same_terrain(tmp_path):
    """A flat road scanned with 1 cm of noise at 2,500 points per square
    metre: with one point per 5 cm cell the line needs fewer points and
    lies closer to the road."""
    rng = np.random.default_rng(21)
    count = 60000
    x = np.round(rng.uniform(0.0, 6.0, count), 3)
    y = np.round(rng.uniform(0.0, 4.0, count), 3)
    z = np.round(30.0 + 0.02 * x + rng.normal(0.0, 0.01, count), 3)
    cloud = write_cloud(tmp_path / "dense.las", x, y, z)
    profile = line("road", [(0.5, 2.0), (5.5, 2.0)])
    every, results_every, _ = run(tmp_path, [cloud], [profile], name="every", tolerance=0.01)
    thinned, results_thinned, _ = run(tmp_path, [cloud], [profile], name="thinned",
                                      tolerance=0.01, ground_spacing=0.05)
    assert every["ground_points"] == every["ground_points_loaded"]
    assert every["ground_density_per_m2"] > 2000
    assert thinned["ground_spacing"] == 0.05
    assert thinned["ground_points"] < every["ground_points"] / 4
    assert thinned["ground_points_loaded"] == every["ground_points_loaded"]
    assert results_thinned[0]["status"] == "complete"

    def error(result):
        part = result["parts"][0]
        truth = 30.0 + 0.02 * np.asarray(part["x"])
        return float(np.sqrt(np.mean((np.asarray(part["z"]) - truth) ** 2)))

    assert results_thinned[0]["vertices"] < results_every[0]["vertices"]
    assert error(results_thinned[0]) < error(results_every[0])
    # The same tiles in two files and another order: the same points are kept.
    west = x < 3.0
    first = write_cloud(tmp_path / "w.las", x[west], y[west], z[west])
    second = write_cloud(tmp_path / "e.las", x[~west], y[~west], z[~west])
    _split, results_split, _ = run(tmp_path, [second, first], [profile], name="split",
                                   tolerance=0.01, ground_spacing=0.05)
    assert results_split[0]["parts"] == results_thinned[0]["parts"]


def test_spacing_wider_than_the_triangle_side_is_refused(tmp_path, plane_cloud):
    with pytest.raises(tool.Refused, match="smaller than the longest triangle side"):
        run(tmp_path, [plane_cloud], [line("l", [(0.0, 0.0), (5.0, 0.0)])], ground_spacing=2.5)


# ---------------------------------------------------------------------------
# The regular table
# ---------------------------------------------------------------------------

def test_regular_table_of_a_35_m_cut_has_141_places(tmp_path):
    x, y = scattered(18, 0, 20, -22, 17)
    cloud = write_cloud(tmp_path / "wide.las", x, y, plane(x, y))
    section = cross("RD01 0+010", (10.0, 0.0), (1.0, 0.0), 15.0, 20.0, station=10.0)
    _summary, _results, work = run(tmp_path, [cloud], [section], table_step=0.25)
    table = rows_of(work / "profile_table.csv")
    offsets = [float(row["offset"]) for row in table]
    assert len(table) == 141
    assert offsets == pytest.approx(np.arange(-15.0, 20.01, 0.25))
    assert offsets.count(0.0) == 1
    assert all(row["z"] for row in table)
    assert [float(row["z"]) for row in table] == pytest.approx(
        plane([float(row["x"]) for row in table], [float(row["y"]) for row in table]), abs=2e-3)


def test_table_places_include_both_ends_of_an_uneven_cut():
    profile = {"kind": "cross", "origin": 3.1}
    places = tool.table_places(profile, 8.3, 1.0)
    assert places == pytest.approx([0.0, 0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1, 8.3])
    places = tool.table_places({"kind": "line", "origin": 0.0}, 2.5, 1.0)
    assert places == pytest.approx([0.0, 1.0, 2.0, 2.5])


# ---------------------------------------------------------------------------
# Jobs that cannot run, and the command line
# ---------------------------------------------------------------------------

def test_two_profiles_with_one_identifier_are_refused(tmp_path, plane_cloud):
    twice = [line("same", [(0.0, 0.0), (5.0, 0.0)]), line("same", [(0.0, 1.0), (5.0, 1.0)])]
    with pytest.raises(tool.Refused, match="identifier 'same'"):
        run(tmp_path, [plane_cloud], twice)


def test_path_of_zero_length_is_refused(tmp_path, plane_cloud):
    with pytest.raises(tool.Refused, match="zero length"):
        run(tmp_path, [plane_cloud], [line("dot", [(1.0, 1.0), (1.0, 1.0)])])


def test_repeated_vertices_of_a_path_are_one():
    path = tool.clean_path([[0, 0], [0, 0], [3, 0], [3, 0], [3, 4]])
    assert path.tolist() == [[0, 0], [3, 0], [3, 4]]
    assert tool.path_distances(path).tolist() == [0.0, 3.0, 7.0]


def test_truncated_file_is_refused(tmp_path, plane_cloud):
    data = plane_cloud.read_bytes()
    cut = tmp_path / "cut.las"
    cut.write_bytes(data[: len(data) - 3400])
    with pytest.raises(tool.Refused, match="truncated or damaged"):
        run(tmp_path, [cut], [cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 3.0)])


def test_command_line_probe_and_run(tmp_path, plane_cloud):
    work = tmp_path / "work"
    work.mkdir()
    job = {"inputs": [str(plane_cloud)], "work": str(work), "ground_classes": [2],
           "profiles": [cross("c", (10.0, 0.0), (1.0, 0.0), 3.0, 5.0)], "max_edge": None,
           "tolerance": 0.03, "write_csv": True}
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")

    def call(mode):
        done = subprocess.run([sys.executable, str(TOOL), mode, str(job_path)],
                              capture_output=True, text=True, encoding="utf-8")
        return done.returncode, [json.loads(text) for text in done.stdout.splitlines() if text]

    code, messages = call("probe")
    assert code == 0
    info = messages[-1]["result"]["files"][0]
    assert info["points"] > 0 and info["epsg_codes"] == [] and info["wkt"] is None
    code, messages = call("run")
    assert code == 0
    assert "result" in messages[-1] and messages[-1]["result"]["complete"] == 1
    assert any("progress" in message for message in messages)
    assert (work / "sections.jsonl").is_file() and (work / "profile_points.csv").is_file()
    job["profiles"] = []
    job_path.write_text(json.dumps(job), encoding="utf-8")
    code, messages = call("run")
    assert code == 2 and "no profile" in messages[-1]["error"]
