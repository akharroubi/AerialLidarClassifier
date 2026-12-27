"""Tests of the engine of the "Power line clearance" tool, without QGIS.

The scenes are synthetic lines with known cables (powerline_scene.py)."""
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("shapely", reason="the tools environment has it")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import powerline_scene as scenes_module  # noqa: E402
import powerline_worker as worker  # noqa: E402
from powerline_scene import survey  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

conductor, trace, network, clearance = worker.modules()
rules = worker.rules()
SCENES = scenes_module.scenes()


# ---------------------------------------------------------------------------
# The curve
# ---------------------------------------------------------------------------

def test_curve_is_the_catenary():
    truth = scenes_module.catenary((0, 0, 30), (400, 0, 42), 1100.0, n=300)
    fit = conductor.fit_conductor(truth)
    assert np.abs(fit.aside(truth)[1]).max() < 1e-3
    assert fit.curve.constant == pytest.approx(1100.0, rel=1e-3)
    # The sag below the chord, from the exact points.
    chord = np.interp(truth[:, 0], [0, 400], [30, 42])
    assert fit.sag() == pytest.approx(float((chord - truth[:, 2]).max()), abs=2e-3)


def test_derivatives_against_differences():
    curve = conductor.Curve(1.0, 0.02, 0.15, 20.0, -0.06, 1 / 700.0, 50.0)
    u = np.array([-90.0, 0.0, 50.0, 50.2, 210.0])
    dv, dz, v, z = curve.derivatives(u)
    assert np.allclose(v, curve.v(u)) and np.allclose(z, curve.z(u))
    for i, (name, step) in enumerate(zip(conductor.PARAMETERS, (1e-4, 1e-6, 1e-5, 1e-4, 1e-6, 1e-8))):
        up = curve.replaced(**{name: getattr(curve, name) + step})
        down = curve.replaced(**{name: getattr(curve, name) - step})
        assert np.allclose(dv[:, i], (up.v(u) - down.v(u)) / (2 * step), rtol=1e-4, atol=1e-4)
        assert np.allclose(dz[:, i], (up.z(u) - down.z(u)) / (2 * step), rtol=1e-4, atol=1e-3)


def test_fit_ignores_other_objects():
    rng = np.random.default_rng(1)
    truth = scenes_module.catenary((0, 0, 30), (300, 0, 31), 900.0, n=900)
    points = truth + rng.normal(0, 0.03, truth.shape)
    branch = np.column_stack([rng.uniform(120, 135, 200), rng.normal(0, 0.6, 200),
                              rng.uniform(17.5, 19.5, 200)])
    fit = conductor.fit_conductor(np.vstack([points, branch]))
    assert np.sqrt(np.mean(fit.aside(truth)[1] ** 2)) < 0.02


def test_swing_is_measured():
    rng = np.random.default_rng(2)
    truth = scenes_module.catenary((0, 0, 40), (360, 0, 40), 800.0, n=2000, swing=11.0)
    fit = conductor.fit_conductor(truth + rng.normal(0, 0.03, truth.shape))
    assert abs(fit.curve.swing) == pytest.approx(11.0, abs=0.5)
    still = scenes_module.catenary((0, 0, 40), (360, 0, 40), 800.0, n=2000)
    assert abs(conductor.fit_conductor(still + rng.normal(0, 0.03, still.shape)).curve.swing) < 0.5


def test_uncertainty_tells_the_error():
    """Half a span seen: the far end is off by about what sigma_z says."""
    ratio = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        truth = scenes_module.catenary((0, 0, 40), (300, 0, 40), 900.0, n=601)
        seen = truth[truth[:, 0] < 150]
        fit = conductor.fit_conductor(seen + rng.normal(0, 0.05, seen.shape))
        u, _, _ = fit.local(truth[-1:])
        ratio.append(float((fit.curve.z(u)[0] - truth[-1, 2]) / fit.curve.sigma_z(u)[0]))
    assert 0.4 < np.std(ratio) < 1.8
    assert fit.curve.sigma_z(u)[0] > 5 * fit.curve.sigma_z(np.array([fit.curve.ref]))[0]


def test_fixed_places_are_kept():
    rng = np.random.default_rng(3)
    truth = scenes_module.catenary((0, 0, 40), (300, 0, 44), 900.0, n=600)
    few = truth[200:260] + rng.normal(0, 0.03, (60, 3))
    fit = conductor.fit_conductor(few, fixed=[truth[0], truth[-1]])
    assert np.abs(fit.aside(truth[[0, -1]])[1]).max() < 0.02
    assert np.abs(fit.aside(truth)[1]).max() < 0.25
    # Three clicked places alone make a conductor.
    fit = conductor.fit_conductor(np.empty((0, 3)), fixed=[truth[0], truth[300], truth[-1]])
    assert np.abs(fit.aside(truth)[1]).max() < 0.02 and fit.curve.points == 0


def test_record_makes_the_same_conductor():
    truth = scenes_module.catenary((10, 5, 40), (300, 60, 44), 900.0, n=500)
    fit = conductor.fit_conductor(truth)
    again = conductor.Conductor.from_record(json.loads(json.dumps(fit.record())))
    u = np.linspace(fit.curve.start, fit.curve.end, 50)
    assert np.allclose(again.world(u), fit.world(u), atol=1e-9)
    assert np.allclose(again.curve.sigma_z(u), fit.curve.sigma_z(u))


def test_too_few_points_make_nothing():
    assert conductor.fit_conductor(np.zeros((3, 3))) is None
    assert conductor.fit_conductor(np.tile([[1.0, 2.0, 3.0]], (50, 1))) is None


# ---------------------------------------------------------------------------
# Conductors, supports and spans
# ---------------------------------------------------------------------------

def solve(name, turn=0.0, shift=0.0):
    scene = SCENES[name]
    pieces, _ = trace.trace(scene.points(14))
    pieces, supports, ends, spans, loose = network.build(pieces, scene.points(15))
    network.name_lines(spans, supports, pieces)
    return scene, pieces, supports, spans, loose


@pytest.mark.parametrize("name", [n for n in SCENES if n not in ("stack", "no_poles")])
def test_every_cable_is_found_once(name):
    scene, pieces, supports, spans, _ = solve(name)
    found = scenes_module.score(scene, [pieces[k].line for span in spans for k in span.members])
    assert found["whole"] == found["cables"], found
    assert found["found"] > 0.99 and found["right"] > 0.98, found
    assert found["conductors"] <= found["cables"] + 1, found
    assert found["height"] < 0.03, found
    truth = Counter(Counter((a, b) for a, b, _ in scene.cables).values())
    closed = Counter(len(span.members) for span in spans if span.supports[1] >= 0)
    if name != "low_voltage":
        assert closed == truth


def test_stacked_cables_are_separated():
    scene, pieces, _, spans, _ = solve("stack")
    found = scenes_module.score(scene, [pieces[k].line for span in spans for k in span.members])
    assert found["whole"] >= 14 and found["found"] > 0.97 and found["right"] > 0.97, found


def test_supports_without_pole_points():
    scene, pieces, supports, spans, _ = solve("no_poles")
    used = [supports[s] for span in spans for s in span.supports if s >= 0]
    assert {s.source for s in used} == {"conductors"}
    xs = sorted({round(s.x) for s in used})
    assert len(xs) == 2 and abs(xs[0] - 300) <= 1 and abs(xs[1] - 640) <= 1
    assert sorted(len(span.members) for span in spans) == [3, 3, 3]


def test_names_follow_the_line():
    _, _, supports, spans, _ = solve("three_phases")
    names = sorted(span.name for span in spans)
    assert names == ["L1 S1-S2", "L1 S2-S3", "L1 S3-S4"]
    order = {s.name: s.x for s in supports}
    x = [order[f"S{i}"] for i in range(1, 5)]
    assert x == sorted(x) or x == sorted(x, reverse=True)


def test_roofs_labelled_as_wire_do_not_hide_the_line():
    scene = SCENES["three_phases"]
    rng = np.random.default_rng(4)
    parts = [scene.points(14)]
    for _building in range(4):
        x, y = rng.uniform(0, 900), rng.choice([-1, 1]) * rng.uniform(15, 60)
        parts.append(np.column_stack([rng.uniform(x, x + 20, 15000), rng.uniform(y, y + 12, 15000),
                                      8 + rng.normal(0, .03, 15000)]))
        parts.append(np.column_stack([rng.uniform(x, x + 20, 8000), y + rng.normal(0, .03, 8000),
                                      rng.uniform(0, 8, 8000)]))
    facts = {}
    pieces, _ = trace.trace(np.vstack(parts), facts=facts)
    found = scenes_module.score(scene, [piece.line for piece in pieces])
    assert found["whole"] == 9 and found["found"] > 0.99
    assert facts["surface"] > 0.8 * 4 * 23000
    long = [piece for piece in pieces if piece.length > 25]
    assert len(long) == 9


def test_order_of_the_points_does_not_matter():
    points = SCENES["corners"].points(14)
    first, _ = trace.trace(points)
    second, _ = trace.trace(points[np.random.default_rng(9).permutation(len(points))])
    assert len(first) == len(second)
    assert sum(p.length for p in first) == pytest.approx(sum(p.length for p in second), rel=0.01)


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

def test_distance_is_exact():
    rng = np.random.default_rng(4)
    truth = [scenes_module.catenary((0, y, 20), (150, y, 24), 400.0, n=300) for y in (0, 0.4, 6)]
    lines = [conductor.fit_conductor(t) for t in truth]
    drawn = [(line.curve.start, line.curve.end) for line in lines]
    curves = clearance.Lines(lines, drawn)
    points = np.column_stack([rng.uniform(-3, 153, 1500), rng.uniform(-8, 14, 1500), rng.uniform(8, 28, 1500)])
    distance, owner, u, place = curves.nearest(points, 10.0)
    dense = np.stack([line.world(np.linspace(*limits, 40001)) for line, limits in zip(lines, drawn)])
    for i in range(0, 1500, 7):
        exact = np.sqrt(((dense - points[i]) ** 2).sum(2)).min()
        if exact < 9.9:
            assert distance[i] == pytest.approx(exact, abs=0.01)
            assert np.linalg.norm(place[i] - points[i]) == pytest.approx(distance[i], abs=1e-9)
        elif exact > 10.1:
            assert not np.isfinite(distance[i])


def test_shortcut_changes_nothing():
    """Block by block, with and without it: the same closest distances and
    the same points under the limits."""
    rng = np.random.default_rng(12)
    lines = [conductor.fit_conductor(scenes_module.catenary((0, y, 20 + z), (150, y, 24 + z), 400.0, n=300))
             for y, z in ((0, 0), (0.3, 0), (0, 0.4), (6, 1))]
    curves = clearance.Lines(lines, [(line.curve.start, line.curve.end) for line in lines])
    shortcut = clearance.Shortcut(curves, 10.0)
    limits = np.array([5.0, 5.0, 0.0, 5.0])
    plain, quick = {}, {}
    count = [0, 0]
    measured = 0
    for _block in range(6):
        xyz = np.column_stack([rng.uniform(-5, 155, 20000), rng.uniform(-14, 18, 20000), rng.uniform(0, 17, 20000)])
        kind = rng.integers(0, 4, 20000)
        need = shortcut.needed(xyz, kind, limits, quick)
        measured += int(need.sum())
        for turn, (best, mask) in enumerate(((plain, np.ones(20000, bool)), (quick, need))):
            distance, owner, _u, _place = curves.nearest(xyz[mask], 10.0)
            hit = np.isfinite(distance)
            clearance.keep_closest(best, owner[hit], kind[mask][hit], distance[hit], 0.25)
            count[turn] += int((distance < limits[kind[mask]]).sum())
    assert plain == quick and count[0] == count[1] > 0
    assert measured < 0.5 * 120000


def test_parts_of_the_distance():
    xyz = np.array([[0, 0, 0], [3, 0, 10], [0, 1, 14.0]])
    place = np.array([[0, 0.5, 10], [0, 0, 10.5], [0, 0, 10.0]])
    horizontal, vertical, where = clearance.split_distance(xyz, place)
    assert horizontal.tolist() == [0.5, 3, 1] and vertical.tolist() == [10, 0.5, -4]
    assert [clearance.WHERE[w] for w in where] == ["under", "beside", "above"]


def test_assumed_positions_only_come_closer():
    line = conductor.fit_conductor(scenes_module.catenary((0, 0, 20), (200, 0, 20), 500.0, n=400))
    drawn = [(line.curve.start, line.curve.end)]
    middle = line.world(np.array([0.5 * sum(drawn[0])]))[0]
    below, beside = middle - [0, 0, 6], middle + [0, 6, 1.0]
    plain = clearance.Lines([line], drawn).nearest(np.array([below, beside]), 20.0)[0]
    lower = clearance.curves_of([line], drawn, sag=2.0).nearest(np.array([below, beside]), 20.0)[0]
    assert plain[0] == pytest.approx(6.0, abs=0.01) and lower[0] == pytest.approx(4.0, abs=0.02)
    blown = clearance.curves_of([line], drawn, swing=20.0).nearest(np.array([below, beside]), 20.0)[0]
    assert blown[1] < plain[1] - 1.0 and blown[0] <= plain[0] + 1e-6


def test_ground_follows_a_slope_and_stops():
    x, y = np.meshgrid(np.arange(0, 50.0, 0.7), np.arange(0, 50.0, 0.7))
    ground = clearance.Ground()
    ground.add(np.column_stack([x.ravel(), y.ravel(), 0.3 * x.ravel()]))
    ground.finish()
    at = ground.at(np.array([10.2, 30.0, 200.0]), np.array([10.0, 44.0, 10.0]))
    assert at[0] == pytest.approx(3.06, abs=0.15) and at[1] == pytest.approx(9.0, abs=0.15)
    assert np.isnan(at[2])


def test_ground_beside_a_road_follows_its_slope():
    """Only a strip was seen, below the slope: the height next to it is that
    of the slope, not of the strip. One row of cells says nothing about it."""
    for way in (0, 1):
        x, y = np.meshgrid(np.arange(0, 60.0, 0.5), np.arange(-5.0, -1.6, 0.5))
        xy = np.column_stack([x.ravel(), y.ravel()])[:, [way, 1 - way]]
        ground = clearance.Ground()
        ground.add(np.column_stack([xy, 0.7 * xy[:, 1 - way]]))
        ground.finish()
        place = np.array([[30.0, 0.0]])[:, [way, 1 - way]]
        assert ground.at(place[:, 0], place[:, 1], 3.0)[0] == pytest.approx(0.0, abs=0.3)
    row = clearance.Ground()
    row.add(np.column_stack([np.arange(0, 60, 0.2), np.full(300, -1.5), np.full(300, 4.0)]))
    row.finish()
    assert row.at(np.array([30.0]), np.array([0.5]), 3.0)[0] == pytest.approx(4.0, abs=0.01)


def test_cells_with_and_without_a_table():
    """The quick way of the cells and the one for wide blocks say the same."""
    rng = np.random.default_rng(21)
    xyz = np.column_stack([rng.uniform(-40, 60, 30000), rng.uniform(-70, 20, 30000), rng.normal(5, 3, 30000)])
    found = []
    for most in (clearance.Cells.MOST_CELLS, 0):
        ground, highest = clearance.Ground(), clearance.Highest()
        ground.MOST_CELLS = highest.MOST_CELLS = most
        for part in np.array_split(xyz, 3):
            ground.add(part)
            highest.add(part)
        ground.finish()
        order = np.lexsort(ground.places.T)
        found.append((ground.places[order], ground.height[order], highest.finish()))
    assert np.allclose(found[0][0], found[1][0]) and np.allclose(found[0][1], found[1][1])
    key = [np.lexsort(f[2].T) for f in found]
    assert np.array_equal(found[0][2][key[0]], found[1][2][key[1]])


def test_a_tree_that_reaches_the_line():
    line = conductor.fit_conductor(scenes_module.catenary((0, 0, 15), (100, 0, 15), 400.0, n=300))
    curves = clearance.Lines([line], [(line.curve.start, line.curve.end)])
    ground = clearance.Ground()
    x, y = np.meshgrid(np.arange(-5, 105.0), np.arange(-40, 40.0))
    ground.add(np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]))
    ground.finish()
    # The conductor is about 11.9 m up at mid-span. A foot 10 m aside is 15.5 m away from it.
    height = float(line.world(np.array([0.5 * (line.curve.start + line.curve.end)]))[0][2])
    away = math.hypot(10.0, height)
    tall, short = [50.0, 10.0, away + 0.5], [30.0, -10.0, 9.0]
    found = clearance.Treetops(np.array([tall, short]), ground).reaching(curves, 45.0, 0.0)
    assert len(found) == 1 and found[0]["over"] == pytest.approx(0.5, abs=0.1)
    found = clearance.Treetops(np.array([[50.0, 10.0, away - 1.0]]), ground).reaching(curves, 45.0, 2.0)
    assert len(found) == 1 and found[0]["over"] == pytest.approx(1.0, abs=0.1)


def test_a_tree_without_ground_below():
    """Dense forest: the ground is taken from farther away, or the tree is counted as unknown."""
    line = conductor.fit_conductor(scenes_module.catenary((0, 0, 15), (100, 0, 15), 400.0, n=300))
    curves = clearance.Lines([line], [(line.curve.start, line.curve.end)])
    ground = clearance.Ground()
    x, y = np.meshgrid(np.arange(-5, 105.0), np.arange(-5, 5.0))
    ground.add(np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]))
    ground.finish()
    trees = clearance.Treetops(np.array([[50.0, 15.0, 30.0], [50.0, 45.0, 40.0]]), ground)
    found, lost = trees.reaching(curves, 60.0, 0.0), len(trees.lost(curves, 60.0))
    assert [t["guessed"] for t in found] == [True] and found[0]["height"] == pytest.approx(30.0, abs=0.1) and lost == 1


def test_returns_of_the_cable_are_not_objects():
    rng = np.random.default_rng(6)
    on = np.column_stack([np.linspace(0, 50, 60), rng.normal(0, 0.04, 60), np.full(60, 10.0)])
    branch = np.column_stack([rng.normal(30, 0.4, 400), rng.normal(0, 0.5, 400), rng.normal(9.6, 0.4, 400)])
    xyz = np.vstack([on, branch])
    distance = np.hypot(xyz[:, 1], xyz[:, 2] - 10.0)
    own = clearance.returns_of_the_cable(xyz, distance, np.zeros(len(xyz), int))
    far = np.abs(on[:, 0] - 30) > 3
    assert own[:60][far].all() and not own[60:].any()


# ---------------------------------------------------------------------------
# The whole run, on files
# ---------------------------------------------------------------------------

def job_of(folder, paths, **changes):
    work = Path(folder) / f"work_{len(list(Path(folder).glob('work_*')))}"
    work.mkdir()
    job = {"inputs": paths, "work": str(work), "near": 3.0, "far": 5.0, "search": 10.0, "trees": True,
           "near_points": True, "units": "metre",
           "classes": {"wire": [14], "pole": [15], "ground": [2], "vegetation": [3, 4, 5], "building": [6]}}
    job.update(changes)
    return job, work


def results(work):
    return json.loads((work / worker.STATE).read_text(encoding="utf-8"))


def test_run_measures_what_was_built(tmp_path):
    laspy = pytest.importorskip("laspy")
    _, paths = survey(tmp_path)
    job, work = job_of(tmp_path, paths)
    said = []
    result = worker.run(job, lambda kind, value: said.append((kind, value)))
    state = results(work)
    assert result["spans"] == 2 and result["conductors"] == 6 and result["supports"] == 3
    assert [s["status"] for s in state["spans"]] == ["measured", "measured"]
    assert result["wire_used"] == result["wire_points"]
    near = {p["where"]: p for p in state["places"]}
    assert near["under"]["distance"] == pytest.approx(2.0, abs=0.05) and near["under"]["level"] == 1
    assert near["beside"]["distance"] == pytest.approx(4.0, abs=0.06) and near["beside"]["level"] == 2
    assert near["under"]["vertical"] == pytest.approx(2.0, abs=0.05)
    assert near["under"]["station"] == pytest.approx(90.0, abs=1.5)
    assert len(state["trees"]) >= 1 and all(abs(t["x"] - 60) > 5 or abs(t["y"] + 17) > 3 for t in state["trees"])
    # The lowest height above ground is that of the lowest cable of the scene.
    lowest = min(float(t[:, 2].min()) for a, b, t in _.cables if (a, b) == (0, 1))
    assert min(s["lowest"] for s in state["spans"]) == pytest.approx(
        min(float(t[:, 2].min()) for *_x, t in _.cables), abs=0.05)
    assert lowest > 0
    near_points = laspy.read(str(work / worker.NEAR_POINTS))
    assert len(near_points) == result["near_points"] and float(near_points["conductor_distance"].max()) <= 10.0
    assert set(np.unique(near_points.classification)) <= {2, 5, 14, 15}
    kinds = [kind for kind, _value in said]
    assert "warning" not in kinds and kinds[-1] == "progress"


def test_tiles_give_the_same_result(tmp_path):
    _, whole = survey(tmp_path, "whole")
    _, parts = survey(tmp_path, "parts", tiles=3)
    states = []
    for paths in (whole, parts):
        job, work = job_of(tmp_path, paths, near_points=False)
        worker.run(job)
        states.append(results(work))
    a, b = states
    assert [s["name"] for s in a["spans"]] == [s["name"] for s in b["spans"]]
    for p, q in zip(a["spans"], b["spans"]):
        assert p["lowest"] == pytest.approx(q["lowest"], abs=0.01)
        assert p["closest_vegetation"] == pytest.approx(q["closest_vegetation"], abs=0.01)
    assert len(a["places"]) == len(b["places"]) and len(a["trees"]) == len(b["trees"])


@pytest.mark.parametrize("units, factor", [("foot", 0.3048), ("us_foot", 1200 / 3937)])
def test_feet_give_the_same_metres(tmp_path, units, factor):
    _, metres = survey(tmp_path, "metres")
    _, feet = survey(tmp_path, "feet", unit=factor)
    states = []
    for paths, unit in ((metres, "metre"), (feet, units)):
        job, work = job_of(tmp_path, paths, units=unit, near_points=False)
        worker.run(job)
        states.append(results(work))
    a, b = states
    for p, q in zip(a["spans"], b["spans"]):
        assert p["length"] == pytest.approx(q["length"], abs=0.05)
        assert p["closest_vegetation"] == pytest.approx(q["closest_vegetation"], abs=0.02)
    assert len(a["places"]) == len(b["places"])


def test_heights_stored_as_depths(tmp_path):
    """A vertical axis that points down: the same line, not one upside down."""
    pytest.importorskip("laspy")
    from woodleaf_scene import UTM31_WKT
    vertical = ('VERT_CS["MSL depth",VERT_DATUM["Mean Sea Level",2005,AUTHORITY["EPSG","5100"]],'
                'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Depth",DOWN],AUTHORITY["EPSG","5715"]]]')
    down = 'COMPD_CS["WGS 84 / UTM zone 31N + MSL depth",' + UTM31_WKT + "," + vertical
    states = []
    for name, more in (("up", {"wkt": UTM31_WKT}), ("down", {"wkt": down, "down": True})):
        _, paths = survey(tmp_path, name, **more)
        job, work = job_of(tmp_path, paths, units=None, near_points=False)
        worker.run(job)
        states.append(results(work))
    a, b = states
    assert (a["z_to_m"], b["z_to_m"]) == (1.0, -1.0)
    assert [s["status"] for s in b["spans"]] == ["measured", "measured"]
    for p, q in zip(a["spans"], b["spans"]):
        assert p["lowest"] == pytest.approx(q["lowest"], abs=0.02) and q["lowest"] > 5
        assert p["closest_vegetation"] == pytest.approx(q["closest_vegetation"], abs=0.02)
    assert len(a["trees"]) == len(b["trees"])


def test_wire_points_that_make_no_line(tmp_path):
    laspy = pytest.importorskip("laspy")
    rng = np.random.default_rng(3)
    las = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
    cloud = rng.uniform(0, 60, (3000, 3)) * [1, 1, 0.3]
    las.x, las.y, las.z = cloud.T
    las.classification = np.where(np.arange(3000) < 300, 14, 5)
    las.write(str(tmp_path / "blob.las"))
    job, work = job_of(tmp_path, [str(tmp_path / "blob.las")])
    with pytest.raises(worker.Refused, match="do not lie along lines"):
        worker.run(job)


def test_reviewed_conductors_are_used(tmp_path):
    _, paths = survey(tmp_path)
    job, first = job_of(tmp_path, paths)
    worker.run(job)
    state = results(first)
    # The reviewer rejects the cable the tree is under: the next one is farther.
    place = min(state["places"], key=lambda p: p["distance"])
    state["conductors"][place["conductor"]]["status"] = "rejected"
    (first / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    job, second = job_of(tmp_path, paths, review=str(first))
    result = worker.run(job)
    after = results(second)
    assert result["conductors"] == 5
    assert after["conductors"][place["conductor"]]["status"] == "rejected"
    assert after["conductors"][place["conductor"]]["measured"] is False
    assert min(p["distance"] for p in after["places"]) > place["distance"] + 0.5
    assert [c["curve"]["h"] for c in after["conductors"]] == [c["curve"]["h"] for c in state["conductors"]]


def test_a_missing_conductor_is_said():
    spans = [{"line": "L1", "supports": [k, k + 1]} for k in range(4)] + [
        {"line": "L1", "supports": [4, -1]}, {"line": "L2", "supports": [1, 7]}]
    fewer = rules.fewer_than_beside
    assert fewer(spans, [3, 2, 3, 3, 1, 1]) == {1: 3, 4: 3}
    assert fewer(spans, [3, 3, 3, 3, 3, 1]) == {}
    # One cable missing in two or three spans in a row.
    assert fewer(spans, [3, 2, 2, 3, 3, 1]) == {1: 3, 2: 3}
    assert fewer(spans, [3, 2, 2, 2, 3, 1]) == {1: 3, 2: 3, 3: 3}
    assert fewer(spans, [3, 1, 2, 3, 3, 1]) == {1: 2, 2: 3}
    # A cable that ends at a support for good is not missing in all the spans after it.
    assert fewer(spans, [3, 3, 2, 2, 2, 1]) == {}
    # The other line that shares a support says nothing about this one.
    assert fewer(spans, [4, 2, 4, 4, 4, 9]) == {1: 4}


def test_cables_of_a_span():
    whole, halves = [(0.0, 1.0)], [(0.0, 0.45), (0.45, 1.0)]
    assert rules.cables_of([whole] * 3, 200.0) == (3, 0.0)
    assert rules.cables_of([whole] * 2 + [halves], 200.0) == (3, 0.0)
    assert rules.cables_of([whole] * 2 + [[(0.0, 0.47)], [(0.44, 1.0)]], 200.0) == (3, 0.0)      # they overlap a little
    # Two cables of a short span divided at different places.
    parts = [[(0.0, 0.33), (0.33, 1.0)], [(0.0, 0.66), (0.66, 1.0)], whole]
    assert rules.cables_of(parts, 45.0) == (3, 0.0)
    cables, bare = rules.cables_of([whole] * 2 + [halves[:1]], 200.0)
    assert cables == 3 and bare == pytest.approx(110.0, abs=2.5)
    assert rules.cables_of([[(0.004, 0.997)]] * 3, 200.0) == (3, 0.0)
    assert rules.cables_of([], 200.0) == (0, 0.0)


def test_an_answer_holds_for_its_question_only():
    missing = {"kind": rules.MISSING, "have": 2, "want": 3}
    assert rules.accepted(missing, [dict(missing)])
    assert not rules.accepted({**missing, "have": 1}, [dict(missing)])
    assert not rules.accepted(missing, [{"kind": rules.WIRE, "percent": 14}])
    wire = {"kind": rules.WIRE, "percent": 14}
    assert rules.accepted({**wire, "percent": 15}, [wire]) and not rules.accepted({**wire, "percent": 30}, [wire])


def test_the_longest_run():
    assert rules.longest_run([False, True, True, False, True], 2.0) == 4.0
    assert rules.longest_run([True, True, True], 1.5) == 4.5 and rules.longest_run([False] * 3, 1.0) == 0.0
    assert rules.longest_run([], 1.0) == 0.0


def test_wire_points_left_over_are_said(tmp_path):
    """A cable whose conductor the reviewer deleted: its points are there."""
    _, paths = survey(tmp_path)
    job, first = job_of(tmp_path, paths, near_points=False)
    assert worker.run(job)["spans_missing"] == 0
    state = results(first)
    gone = next(k for k, c in enumerate(state["conductors"]) if c["name"].endswith("S1-S2 / 2"))
    del state["conductors"][gone]
    # The cables of the scene are 3 m apart: bring its points within sight of the next one.
    with np.load(first / worker.POINTS) as stored:
        arrays = {name: stored[name] for name in stored.files}
    line = conductor.Conductor.from_record(state["conductors"][gone]["curve"])
    u, off = line.aside(arrays["wire"].astype(float))
    moved = (off < 0.2) & (np.arange(len(u)) % 3 == 0)
    arrays["wire"][moved, 2] += 0.9
    np.savez(first / worker.POINTS, **arrays)
    (first / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    job, second = job_of(tmp_path, paths, near_points=False, review=str(first))
    assert worker.run(job)["spans_missing"] == 1
    span = next(s for s in results(second)["spans"] if s["status"] == "to check")
    assert any("on no conductor" in r for r in span["reasons"])


# ---------------------------------------------------------------------------
# What must never look clear when it is not
# ---------------------------------------------------------------------------

def plain(xs=(0, 180, 350), offsets=((-3, 0.5), (0, 0), (3, 0.5)), top=16, constant=600.0, ground=True, **cable):
    """A line without anything near it."""
    scene = scenes_module.line_scene(list(offsets), list(xs), [top] * len(xs), constant, seed=8, **cable)
    if ground:
        scene.ground((min(xs) - 25, -60), (max(xs) + 25, 60), 1.0)
    return scene


def ball(scene, centre, radius=0.8, count=500, code=5):
    d = scene.rng.normal(0, 1, (count, 3))
    scene.add(code, np.asarray(centre) + radius * d / np.linalg.norm(d, axis=1)[:, None])


def measure(tmp_path, scene, name="scene", options=None, **changes):
    paths = scenes_module.write(scene, tmp_path, name, **(options or {}))
    job, work = job_of(tmp_path, paths, near_points=changes.pop("near_points", False), **changes)
    said = []
    result = worker.run(job, lambda kind, value: said.append(value) if kind == "warning" else None)
    return result, results(work), said, paths, work


def test_a_cable_seen_on_part_of_a_span(tmp_path):
    """All three cables of the middle span have points on its first half
    only, and a tree stands beside the part that was not seen."""
    scene = plain((0, 150, 350, 500), ground=True)
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 240) & (wire[:, 0] < 349))]]
    truth = scene.cables[4][2]
    ball(scene, truth[np.argmin(abs(truth[:, 0] - 300))] + [0, 0, -2.3])
    _, state, _, _, _ = measure(tmp_path, scene)
    stub = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert stub and all(s["status"] == "partly measured" for s in stub), state["spans"]
    assert any("3 conductor(s) stop inside the point cloud" in r for s in stub for r in s["reasons"])
    # At the edge of the cloud a cable ends too, and nothing is wrong.
    scene = plain((0, 150, 300))
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 260] for p in scene.parts[code]]
    _, state, _, _, _ = measure(tmp_path, scene, "edge")
    assert {s["status"] for s in state["spans"]} == {"measured"}, state["spans"]


def test_a_conductor_short_of_its_support_is_said(tmp_path):
    scene = plain()
    wire = scene.points(14)
    outer = wire[:, 1] > 2
    scene.parts[14] = [wire[~(outer & (wire[:, 0] > 120) & (wire[:, 0] < 178))]]
    _, state, _, _, _ = measure(tmp_path, scene)
    said = [r for c in state["conductors"] for r in c["reasons"]] + [r for s in state["spans"] for r in s["reasons"]]
    assert any("before the support" in r or "stop inside" in r for r in said)
    assert {s["status"] for s in state["spans"]} != {"measured"}


def test_ground_to_the_side_is_not_the_ground_below(tmp_path):
    """Ground was seen on a road down the slope only: no height is given
    from it, and the span is not called measured."""
    scene = plain(ground=False)
    x, y = np.meshgrid(np.arange(-20, 370, 0.5), np.arange(-11, -6, 0.5))
    scene.add(2, np.column_stack([x.ravel(), y.ravel(), 0.7 * y.ravel()]))
    _, state, _, _, _ = measure(tmp_path, scene)
    assert {s["status"] for s in state["spans"]} == {"not assessed"}
    assert all(s["lowest"] is None for s in state["spans"])


def test_a_tree_between_two_lines_counts_for_both(tmp_path):
    scene = plain()
    second = scenes_module.line_scene([(0, 0.0)], [0, 180, 350], [16] * 3, 600.0, seed=9, bends=[12] * 3)
    for code, parts in second.parts.items():
        scene.parts[code] += parts
    scene.cables += second.cables
    z = scene.cables[0][2][:, 2].min()
    ball(scene, [90, 6.5, z], 0.5)                       # 3 m from the first line, 5 m from the second
    _, state, _, _, _ = measure(tmp_path, scene, far=7.0)
    lines = {s["line"] for s in state["spans"] if s["places"]}
    assert len(lines) == 2, [(s["name"], s["places"]) for s in state["spans"]]
    near = sorted(s["closest_vegetation"] for s in state["spans"] if s["places"])
    assert near[0] == pytest.approx(3.0, abs=0.15) and near[1] == pytest.approx(5.0, abs=0.15)


def test_everything_between_the_surveyed_and_the_assumed_position():
    """An object on the way of a swinging or sagging cable is touched by it,
    and beside it the distance is that of the nearest of all positions."""
    line = conductor.fit_conductor(scenes_module.catenary((0, 0, 40), (300, 0, 40), 900.0, n=500))
    drawn = [(line.curve.start, line.curve.end)]
    u = np.array([0.5 * sum(drawn[0])])
    middle, depth = line.world(u)[0], 40.0 - float(line.curve.z(u)[0])
    on_the_way = [middle + [0, math.sin(a) * depth, (1 - math.cos(a)) * depth] for a in np.radians([12, 23, 38, -31])]
    distance = clearance.curves_of([line], drawn, swing=45.0).nearest(np.array(on_the_way), 30.0)[0]
    assert distance.max() < 0.01
    lower = [middle - [0, 0, d] for d in (0.4, 1.3, 2.2, 3.0)]
    distance = clearance.curves_of([line], drawn, sag=3.0).nearest(np.array(lower), 30.0)[0]
    assert distance.max() < 0.01


@pytest.mark.parametrize("sag, swing, rise", [(3.0, 45.0, 0.0), (10.0, 60.0, 0.0), (0.0, 30.0, 45.0), (4.0, 0.0, -20.0),
                                              (5.0, 80.0, 25.0)])
def test_assumed_positions_against_all_of_them(sag, swing, rise):
    """The distance to the swept region against a dense set of positions."""
    rng = np.random.default_rng(int(sag * 10 + swing))
    truth = scenes_module.catenary((0, 0, 40), (260, 0, 40 + rise), 600.0, n=500)
    line = conductor.fit_conductor(truth)
    low, high = line.curve.start, line.curve.end
    swept = clearance.curves_of([line], [(low, high)], sag, swing)
    u = np.linspace(low, high, 521)
    share = np.linspace(0, 1, 521)
    z = line.curve.z(u)
    chord = z[0] + (z[-1] - z[0]) * share
    every = []
    for extra in np.linspace(0, sag, 31 if sag else 1):
        depth = np.maximum(chord - z, 0) + 4 * extra * share * (1 - share)
        for a in np.radians(np.linspace(-swing, swing, 61 if swing else 1)):
            every.append(line.world(u, line.curve.v(u) + math.sin(a) * depth, chord - math.cos(a) * depth))
    from scipy.spatial import cKDTree
    middle = line.world(np.array([0.5 * (low + high)]))[0]
    points = middle + rng.uniform([-140, -30, -25], [140, 30, 25], (4000, 3))
    exact = cKDTree(np.vstack(every)).query(points)[0]
    found, owner, along, place = swept.nearest(points, 12.0)
    near = exact < 11.0
    assert near.sum() > 500 and np.isfinite(found[near]).all()
    # The dense set has steps too: it is never closer, and at most a step farther.
    assert (found[near] <= exact[near] + 1e-6).all() and (exact[near] - found[near]).max() < 0.5
    assert np.allclose(np.linalg.norm(place[near] - points[near], axis=1), found[near], atol=1e-6)
    assert not np.isfinite(found[exact > 12.5]).any()
    # And the shortcut leaves nothing out that is closer than a limit.
    limits, best = np.array([5.0]), {}
    need = clearance.Shortcut(swept, 12.0).needed(points, np.zeros(len(points), int), limits, best)
    assert need[exact < 5.0].all()


@pytest.mark.parametrize("side", [1, -1])
def test_an_assumed_swing_is_measured_on_both_sides(tmp_path, side):
    """A crown half a metre outside the swung cable, on either side."""
    scene = scenes_module.line_scene([(0, 0.0)], [0, 400], [60, 60], 1000.0, seed=3)
    scene.ground((-20, -90), (420, 90), 2.0)
    middle = scene.cables[0][2][190]                     # not at the edge of two places of 20 m
    depth = 60.0 - middle[2]
    a = math.radians(45.0)
    swung = middle + [0, side * math.sin(a) * depth, (1 - math.cos(a)) * depth]
    out = np.array([0, side * math.sin(a), -math.cos(a)])
    ball(scene, swung + out * 1.3, 0.8)
    result, state, _, _, _ = measure(tmp_path, scene, swing=45.0)
    assert result["nearer"] == 1 and state["places"][0]["distance"] == pytest.approx(0.5, abs=0.1)


def test_divided_and_half_rejected(tmp_path):
    """A cable divided in the review and one half rejected: the span is not
    called measured, whatever was approved."""
    scene = plain()
    _, state, _, paths, work = measure(tmp_path, scene)
    k = next(i for i, c in enumerate(state["conductors"]) if c["name"].endswith("S1-S2 / 2"))
    record = state["conductors"][k]
    low, high = record["drawn"]
    cut = 0.5 * (low + high)
    for status, wanted in (("approved", "measured"), ("rejected", "partly measured")):
        halves = [dict(record, drawn=[low, cut], status="approved", curve=dict(record["curve"], end=cut)),
                  dict(record, name="half", drawn=[cut, high], status=status, curve=dict(record["curve"], start=cut))]
        (work / worker.STATE).write_text(json.dumps(dict(
            state, conductors=[c for i, c in enumerate(state["conductors"]) if i != k] + halves)), encoding="utf-8")
        job, after = job_of(tmp_path, paths, near_points=False, review=str(work))
        worker.run(job)
        span = results(after)["spans"][0]
        assert span["status"] == wanted and span["cables"] == 3, span
        stops = any("before the support" in r for c in results(after)["conductors"] for r in c["reasons"])
        assert stops == (status == "rejected")               # not while the other half goes on
        # The span beside it is not said to lack a cable.
        assert results(after)["spans"][1]["status"] == "measured"
    assert any("is not drawn over" in r for r in span["reasons"])


def test_a_span_without_any_wire_point(tmp_path):
    """Two poles where cables end and nothing between them: the span is
    there, and it is not assessed."""
    scene = plain((0, 150, 330, 480))
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 150.3) & (wire[:, 0] < 329.7))]]
    ball(scene, scene.cables[4][2][200] + [0, 0, -2.3])
    result, state, _, _, _ = measure(tmp_path, scene)
    empty = [s for s in state["spans"] if s["conductors"] == 0]
    assert len(empty) == 1 and empty[0]["status"] == "not assessed" and result["spans_empty"] == 1
    assert "no wire point" in empty[0]["reasons"][0] and empty[0]["length"] == pytest.approx(180.0, abs=1.0)
    assert [s["name"] for s in state["spans"]] in (["L1 S1-S2", "L1 S2-S3", "L1 S3-S4"],)
    # A line that ends, and another that crosses its end, make no span.
    far = plain((0, 150))
    other = scenes_module.line_scene([(0, 0.0)], [260, 260.1], [16] * 2, 600.0, seed=9, bends=[-90, 90])
    for code, parts in other.parts.items():
        far.parts[code] += parts
    _, state, _, _, _ = measure(tmp_path, far, "crossing")
    assert all(s["conductors"] for s in state["spans"])


def test_the_last_span_without_any_wire_point(tmp_path):
    """A pole where the next support would be, and no cable to it. A lamp or
    a pole aside makes no span."""
    scene = plain((0, 150, 300, 450))
    wire = scene.points(14)
    scene.parts[14] = [wire[wire[:, 0] < 300.3]]
    result, state, _, _, _ = measure(tmp_path, scene)
    empty = [s for s in state["spans"] if s["conductors"] == 0]
    assert len(empty) == 1 and empty[0]["status"] == "not assessed" and result["spans_empty"] == 1
    assert empty[0]["length"] == pytest.approx(150.0, abs=1.0) and len(state["supports"]) == 4
    other = plain((0, 150, 300))
    other.support(420, 90, height=16.0)                   # not ahead
    other.support(430, 2, height=6.0)                     # a lamp
    other.support(640, 0, height=16.0)                    # too far
    _, state, _, _, _ = measure(tmp_path, other, "lamps")
    assert all(s["conductors"] for s in state["spans"]) and len(state["supports"]) == 3


def bent(points, offsets=((-3, 0.5), (0, 0), (3, 0.5)), top=16):
    """A line over supports anywhere, with ground."""
    xs, ys = zip(*points)
    scene = scenes_module.line_scene(list(offsets), list(xs), [top] * len(xs), 600.0, seed=8, bends=list(ys))
    scene.ground((min(xs) - 25, min(ys) - 40), (max(xs) + 25, max(ys) + 40), 1.0)
    return scene


def unseen(scene, *cables):
    """Take the wire points of these cables of the scene away."""
    wire = scene.points(14)
    for n in cables:
        truth = scene.cables[n][2]
        s = np.linspace(0, 1, 2000)
        dense = np.column_stack([np.interp(s, np.linspace(0, 1, len(truth)), truth[:, i]) for i in range(3)])
        from scipy.spatial import cKDTree
        wire = wire[cKDTree(dense).query(wire)[0] > 0.4]
    scene.parts[14] = [wire]
    return scene


def test_a_lost_span_at_corners_and_branches(tmp_path):
    """The line turns by 45 degrees at both ends of the span without wire; a
    branch leaves where the line should go on; and the first span of a
    branch is lost."""
    r = 150 / math.sqrt(2)
    line = bent([(0, 0), (150, 0), (150 + r, r), (300 + r, r)])
    _, state, _, _, _ = measure(tmp_path, unseen(line, 3, 4, 5), "corner")
    assert [round(s["length"], -1) for s in state["spans"] if not s["conductors"]] == [150], [s["name"] for s in state["spans"]]

    def branched(*lost):
        scene = bent([(0, 0), (150, 0), (300, 0), (450, 0)])
        branch = scenes_module.line_scene([(-1, 0.5), (1, 0.5)], [150, 151, 152], [16] * 3, 600.0, seed=4, bends=[0, 140, 280])
        for code, parts in branch.parts.items():
            scene.parts[code] += parts
        scene.ground((100, 40), (200, 300), 1.0)
        scene.cables += branch.cables
        return unseen(scene, *lost)

    for name, lost in (("main", (3, 4, 5)), ("branch", (9, 10))):
        _, state, _, _, _ = measure(tmp_path, branched(*lost), name)
        empty = [s for s in state["spans"] if not s["conductors"]]
        assert len(empty) == 1 and empty[0]["status"] == "not assessed", (name, [s["name"] for s in state["spans"]])
    _, state, _, _, _ = measure(tmp_path, branched(), "all")
    assert all(s["conductors"] for s in state["spans"])


def test_cables_that_stop_before_a_shadow(tmp_path):
    """No point at all right behind the end, and the cloud goes on farther
    out; and a building metres below the end holds nothing."""
    scene = plain((0, 150, 350))
    scene.parts[14] = [scene.points(14)[scene.points(14)[:, 0] < 240]]
    for code in (2,):
        p = scene.points(code)
        scene.parts[code] = [p[~((p[:, 0] > 240) & (p[:, 0] < 253))]]
    _, state, _, _, _ = measure(tmp_path, scene, "shadow")
    assert [s["status"] for s in state["spans"] if min(s["supports"]) < 0] == ["partly measured"]
    scene = plain((0, 150, 350))
    scene.parts[14] = [scene.points(14)[scene.points(14)[:, 0] < 240]]
    end = scene.cables[4][2][np.argmin(np.abs(scene.cables[4][2][:, 0] - 240))]
    x, y = np.meshgrid(np.arange(236, 244, 0.3), np.arange(-6, 6, 0.3))
    scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, end[2] - 1.9)]))
    _, state, _, _, _ = measure(tmp_path, scene, "building")
    assert [s["status"] for s in state["spans"] if min(s["supports"]) < 0] == ["partly measured"]


def test_a_divided_cable_keeps_its_assumed_positions(tmp_path):
    """Divided in the middle on all three cables, and measured again: the
    same distances with an extra sag."""
    scene = plain((0, 180, 360))
    ball(scene, scene.cables[1][2][200] - [0, 0, 3.5 + 0.8])
    _, state, _, paths, work = measure(tmp_path, scene, extra_sag=3.0)
    before = state["spans"][0]
    records = []
    for record in state["conductors"]:
        if record["span"] == 0:
            low, high = record["drawn"]
            cut = 0.5 * (low + high)
            records += [dict(record, drawn=[low, cut], curve=dict(record["curve"], end=cut), status="approved"),
                        dict(record, name=record["name"] + "b", drawn=[cut, high], curve=dict(record["curve"], start=cut),
                             status="approved")]
        else:
            records.append(record)
    (work / worker.STATE).write_text(json.dumps(dict(state, conductors=records)), encoding="utf-8")
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work), extra_sag=3.0)
    worker.run(job)
    after = results(second)["spans"][0]
    assert before["closest_vegetation"] == pytest.approx(0.5, abs=0.1)
    assert after["closest_vegetation"] == pytest.approx(before["closest_vegetation"], abs=0.02)
    assert after["lowest"] == pytest.approx(before["lowest"], abs=0.02) and after["status"] == "measured"


def test_a_tree_behind_a_cutting(tmp_path):
    """A road in a cutting, and forest behind the edge of its bank without a
    ground point: the bank does not go on rising under the trees."""
    scene = plain((0, 150, 300), ground=False)
    x, y = np.meshgrid(np.arange(-20, 320, 1.0), np.arange(-12, 22.1, 0.5))
    height = np.clip((np.abs(y) - 12.0) / 1.5, 0, 6.0)
    scene.add(2, np.column_stack([x.ravel(), y.ravel(), height.ravel()]))
    top = scene.cables[2][2][200]
    foot = np.array([top[0], 26.6, 6.0])
    reach = float(np.linalg.norm(top - foot))
    rng = scene.rng
    scene.add(5, np.column_stack([rng.normal(foot[0], .2, 200), rng.normal(foot[1], .2, 200),
                                  rng.uniform(9, 6.0 + reach + 1.0, 200)]))
    _, state, _, _, _ = measure(tmp_path, scene)
    mine = [t for t in state["trees"] if abs(t["y"] + state["origin"][1] - 4000000 - 26.6) < 1.5]
    assert mine and not mine[0]["ground_seen"]


def test_spans_lost_in_a_row(tmp_path):
    """Two spans without wire, with their pole; one long span; and the last
    two of a line: each is a row, and none is measured."""
    def without(xs, low, high):
        scene = plain(xs)
        wire = scene.points(14)
        scene.parts[14] = [wire[~((wire[:, 0] > low + 0.3) & (wire[:, 0] < high - 0.3))]]
        return scene

    for name, scene, lengths in (("two", without((0, 160, 320, 480, 640), 160, 480), [160, 160]),
                                 ("long", without((0, 100, 400, 500), 100, 400), [300]),
                                 # (Behind the end of a line, one pole alone counts: lamps stand in rows.)
                                 ("last", without((0, 150, 300, 450, 600), 300, 700), [150])):
        result, state, _, _, _ = measure(tmp_path, scene, name)
        empty = [s for s in state["spans"] if s["conductors"] == 0]
        assert [round(s["length"], -1) for s in empty] == lengths, name
        assert {s["status"] for s in empty} == {"not assessed"} and result["spans_empty"] == len(empty)


def test_fewer_cables_from_some_support_on(tmp_path):
    """The first three spans of six have one cable less: it may end there,
    and the row says so."""
    scene = plain((0, 150, 300, 450, 600, 750, 900))
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 1] > 1.5) & (wire[:, 0] < 450))]]
    _, state, _, _, _ = measure(tmp_path, scene)
    said = [(s["name"], r) for s in state["spans"] for r in s["reasons"]]
    assert said == [("L1 S3-S4", "2 cable(s) here, and 3 in the span next to it (L1 S4-S5)")]
    assert {s["status"] for s in state["spans"]} == {"measured"}


@pytest.mark.parametrize("offsets, aside", [(((-4.5, 0), (-1.5, 0), (1.5, 0), (4.5, 0)), 3.0),
                                            (((-0.6, 0), (0, 0), (0.6, 0)), 0.6), (((-1.5, 0), (1.5, 0), (0, 4)), 4.2),
                                            (((-8.0, 2), (0, 2), (8.0, 2)), 8.0), (((-4, 7), (4, 7), (0, 0)), 8.0)])
def test_a_cable_in_pieces_beside_several(tmp_path, offsets, aside):
    """However many points the other cables have, and though its points look
    like a surface between them: the span says where they are, and how far."""
    scene = plain((0, 60, 120), offsets=offsets, top=14, constant=900.0)
    wire = scene.points(14)
    last = np.array(offsets[-1])
    own = np.hypot(wire[:, 1] - last[0], 0) < 0.3
    if last[0] == 0 and last[1]:
        own &= wire[:, 2] < 14 - 2.5
    scene.parts[14] = [wire[~own | (wire[:, 0] % 15 < 2.0)]]
    _, state, _, _, _ = measure(tmp_path, scene)
    for span in (s for s in state["spans"] if s["conductors"] == len(offsets) - 1):
        said = [r for r in span["reasons"] if r.startswith("wire points along")]
        assert span["status"] == "to check" and said, span
        assert span["wire_far"] == pytest.approx(aside, abs=0.3) and f"up to {span['wire_far']:.1f} m from its cables" in said[0]


def test_the_middle_of_a_stack_in_pieces(tmp_path):
    """Its points lie between two cables: few for each of them, and few
    compared with those of all cables together."""
    scene = plain((0, 45, 90), offsets=((0, 0), (0, 0.6), (0, 1.2), (0, 1.8)), top=9, constant=300.0)
    wire, parts = scene.points(14), []
    for a, b, truth in scene.cables:
        low = truth[0, 2]
        inside = (wire[:, 0] >= truth[0, 0]) & (wire[:, 0] < truth[-1, 0])
        height = wire[:, 2] - np.interp(wire[:, 0], truth[:, 0], truth[:, 2])
        own = wire[inside & (np.abs(height) < 0.2)]
        parts.append(own[own[:, 0] % 15 < 2.5] if abs(low - (9 - 0.6)) < 0.01 else own)
    scene.parts[14] = parts
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 3]
    assert len(line) == 2 and all(s["status"] == "to check" and any("on no conductor" in r for r in s["reasons"])
                                  for s in line), state["spans"]


def test_the_middle_cable_in_pieces_side_by_side(tmp_path):
    scene = plain((0, 79, 158), offsets=((-0.7, 0), (0, 0), (0.7, 0)), per_m=28)
    wire = scene.points(14)
    scene.parts[14] = [wire[(np.abs(wire[:, 1]) > 0.35) | (wire[:, 0] % 13 < 1.3)]]
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 2]
    assert len(line) == 2 and all(s["status"] == "to check" and s["wire_along"] >= 0.25 for s in line), state["spans"]


def test_noise_around_a_cable_asks_nothing(tmp_path):
    """A few percent of the points of a cable lie up to 0.6 m above and below it."""
    scene = plain((0, 60, 120), top=14, constant=900.0, per_m=40)
    wire = scene.points(14)
    some = scene.rng.random(len(wire)) < 0.03
    wire[some, 2] += scene.rng.uniform(0.3, 0.6, int(some.sum())) * scene.rng.choice([-1, 1], int(some.sum()))
    scene.parts[14] = [wire]
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 3]
    assert len(line) == 2 and all(s["status"] == "measured" and s["wire_left"] > 100 for s in line), line


@pytest.mark.parametrize("length", [6.0, 10.0])
def test_a_cable_in_longer_pieces(tmp_path, length):
    """Pieces long enough for a curve, too short for a cable: their points
    are on no conductor of the span."""
    scene = plain((0, 60, 120, 180), offsets=((-1.2, 0), (0, 0), (1.2, 0)), top=12, constant=600.0)
    wire = scene.points(14)
    scene.parts[14] = [wire[(wire[:, 1] < 0.6) | (wire[:, 0] % 25 < length)]]
    result, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] >= 2]
    # (A piece at a support is a row of its own, with an open end.)
    opened = {max(s["supports"]) for s in state["spans"] if min(s["supports"]) < 0 and s["status"] != "measured"}
    assert len(line) == 3 and all(s["status"] == "to check" or opened & set(s["supports"]) for s in line), state["spans"]
    assert sum(s["status"] == "to check" for s in line) >= 2


def test_wire_points_between_supports_are_told(tmp_path):
    """Only the middle of a span was seen: it has wire points, and no conductor."""
    scene = plain((0, 70, 140, 210), top=12, constant=600.0)
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 70.3) & (wire[:, 0] < 139.7)) | (np.abs(wire[:, 0] - 105) < 4)]]
    _, state, _, _, _ = measure(tmp_path, scene)
    empty = [s for s in state["spans"] if s["conductors"] == 0]
    assert empty and all("wire points lie between these supports" in s["reasons"][0] for s in empty), state["spans"]


def test_two_lines_closer_than_their_cables(tmp_path):
    """The cable of one line that faces the other one is in pieces: its own
    line is asked, though the other one is nearer."""
    scene = plain((0, 150, 300), offsets=((-4, 0), (0, 0), (4, 0)))
    wire = scene.points(14)
    scene.parts[14] = [wire[(wire[:, 1] < 2) | (wire[:, 0] % 15 < 2.0)]]
    other = scenes_module.line_scene([(-4, 0), (0, 0), (4, 0)], [0, 150, 300], [16] * 3, 600.0, seed=5, bends=[11.0] * 3)
    for code in (14, 15):
        scene.parts[code] = scene.parts[code] + other.parts[code]
    _, state, _, _, _ = measure(tmp_path, scene)
    mine = [s for s in state["spans"] if s["conductors"] == 2 and min(s["supports"]) >= 0]
    assert len(mine) == 2 and all(s["status"] == "to check" for s in mine), state["spans"]


def test_insulators_with_the_wire_class_ask_nothing(tmp_path):
    """Strings and loops at the attachments, denser than the cables."""
    scene = plain((0, 40, 80, 120), top=11, constant=400.0, per_m=25)
    rng = scene.rng
    for x in (0, 40, 80, 120):
        for y in (-3, 0, 3):
            for side in (-1, 1):
                n = 40
                scene.add(14, np.column_stack([x + side * rng.uniform(0.1, 0.8, n), y + rng.normal(0, .05, n),
                                               11 - (0.5 if y else 0) + rng.uniform(0.3, 0.7, n)]))
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 3]
    assert len(line) == 3 and not any(q["kind"] == "wire" for s in line for q in s["questions"]), state["spans"]


def test_a_tree_with_the_wire_class(tmp_path):
    """The crown closest to a cable was classified as wire: its distance is
    not known, and the span says so, however long it is."""
    scene = plain((0, 400, 800), top=30, constant=1500.0)
    truth = scene.cables[1][2]
    place = truth[200]
    ball(scene, place + [0, 0, -2.7], radius=1.5, count=1200, code=14)
    result, state, _, _, _ = measure(tmp_path, scene)
    span = next(s for s in state["spans"] if s["wire_objects"])
    assert span["status"] == "partly measured" and span["conductors"] == 3
    assert span["wire_object_at"] == pytest.approx(1.2, abs=0.2)
    assert any("were not measured: a tree or a roof with the wire class looks like that" in r for r in span["reasons"])
    assert result["spans_objects"] == [span["name"]] and result["spans_part_below"] == 0


def test_the_edge_of_the_cloud_beside_a_line(tmp_path):
    """Nothing was scanned on one side: the span does not read measured."""
    scene = plain((0, 150, 300))
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 1] > -4.0] for p in scene.parts[code]]
    result, state, _, _, _ = measure(tmp_path, scene)
    assert {s["status"] for s in state["spans"]} == {"partly measured"} and result["spans_side"] == 2
    assert all("nothing was scanned 5 m beside the cables, on one or both sides, along 100 %"
               in rules.in_unit(s["reasons"][0], "m") for s in state["spans"])


def test_a_shield_wire_in_class_13_is_told(tmp_path):
    scene = plain((0, 150, 300))
    scene.add(13, scene.points(14)[::3] + [0, 0, 9.0])
    result, _, _, paths, _ = measure(tmp_path, scene)
    assert result["class_13"] > 1000
    job, _ = job_of(tmp_path, paths, near_points=False)
    job["classes"]["wire"] = [13, 14]
    assert worker.run(job)["class_13"] == 0


def test_the_distance_of_a_tree_beside_noise(tmp_path):
    """Stray points right at the cables do not make the tree close."""
    scene = plain((0, 80, 160), top=14, constant=700.0, per_m=30)
    wire = scene.points(14)
    some = scene.rng.random(len(wire)) < 0.02
    wire[some] += scene.rng.normal(0, 0.25, (int(some.sum()), 3))
    scene.parts[14] = [wire]
    place = scene.cables[2][2][200]
    ball(scene, place + [0, 4.0 + 1.2, 0], radius=1.2, count=1500, code=14)
    _, state, _, _, _ = measure(tmp_path, scene)
    span = next(s for s in state["spans"] if s["wire_objects"])
    assert span["wire_object_at"] == pytest.approx(4.0, abs=0.25), span


@pytest.mark.parametrize("apart, count, noise", [(0.32, 400, 0), (0.44, 60, 0), (0.5, 150, 0.02), (1.5, 25, 0),
                                                 (1.7, 40, 0.02), (4.0, 100, 0.01), (2.5, 300, 0.05)])
def test_the_distance_of_a_tree_close_by(tmp_path, apart, count, noise):
    """A tree with the wire class, close to the outer cable or with few
    points, with and without stray points at the cables."""
    scene = plain((0, 100, 200), top=14, constant=700.0, per_m=40)
    wire = scene.points(14)
    some = scene.rng.random(len(wire)) < noise
    wire[some] += scene.rng.normal(0, 0.3, (int(some.sum()), 3))
    truth = scene.cables[2][2]
    ball(scene, truth[170] + [0, apart + 1.5, 0], radius=1.5, count=count, code=14)
    crown = scene.parts[14][-1]
    true = min(np.linalg.norm(truth - q, axis=1).min() for q in crown)
    scene.parts[14] = [wire, crown]
    _, state, _, _, _ = measure(tmp_path, scene)
    span = next(s for s in state["spans"] if s["wire_objects"])
    # (Exact without stray points; among them the closest points of a tree are not known as such.)
    assert abs(span["wire_object_at"] - true) < (0.3 if noise else 0.02), (true, span["wire_object_at"])
    assert any("a tree or a roof with the wire class looks like that" in r for r in span["reasons"]), span["reasons"]
    assert span["status"] in ("partly measured", "to check")


@pytest.mark.parametrize("offsets, piece, long", [
    (((-3, 0), (0, 0), (3, 0)), (0, -1.6), 9), (((-6, 0), (-3, 0), (0, 0), (3, 0), (6, 0)), (0, -2.0), 8)])
def test_a_cable_that_was_seen_in_one_place_only(tmp_path, offsets, piece, long):
    """One short piece of it in the middle of every span: the span asks."""
    scene = plain((0, 80, 160, 240), offsets=offsets, top=14, constant=700.0, per_m=12)
    for _a, _b, cable in scene.cables[len(offsets) // 2::len(offsets)]:
        some = cable[np.abs(cable[:, 0] % 80 - 41) < long / 2] + [0, *piece]
        some = some[np.linspace(0, len(some) - 1, 12 * long).astype(int)]
        scene.add(14, some + scene.rng.normal(0, 0.02, some.shape))
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if min(s["supports"]) >= 0]
    assert len(line) == 3 and all(any(q["kind"] == "wire" for q in s["questions"]) for s in line), [
        (s["wire_left"], s["wire_clear"], s["wire_on"], s["reasons"]) for s in line]


def test_a_cable_in_pieces_close_to_the_next_one(tmp_path):
    """Four cables 0.3 m apart; three metres in fourteen of the lowest were seen."""
    scene = plain((0, 90, 180), offsets=((0, 0.6), (0, 0.3), (0, 0)), top=12, constant=700.0, per_m=25)
    for _a, _b, cable in scene.cables[0::3]:
        some = np.repeat(cable[(cable[:, 0] % 90) % 14 < 3], 6, axis=0) - [0, 0, 0.3]
        scene.add(14, some + scene.rng.normal(0, 0.02, some.shape))
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if min(s["supports"]) >= 0]
    assert len(line) >= 2 and all(s["status"] == "to check" for s in line), [
        (s["wire_left"], s["wire_clear"], s["wire_on"], s["reasons"]) for s in line]


def test_noise_of_the_line_beside_it(tmp_path):
    """Two sound lines, closer to each other than their own cables are."""
    scene = plain((0, 200, 400), offsets=((-6, 0), (0, 0), (6, 0)), top=20, constant=1200.0, per_m=60)
    other = scenes_module.line_scene([(-6, 0), (0, 0), (6, 0)], [0, 200, 400], [20] * 3, 1200.0, seed=5, bends=[19.0] * 3,
                                     per_m=60)
    for code in (14, 15):
        scene.parts[code] = scene.parts[code] + other.parts[code]
    wire = scene.points(14)
    some = scene.rng.random(len(wire)) < 0.01
    wire[some, 2] += scene.rng.uniform(0.15, 0.6, int(some.sum())) * scene.rng.choice([-1, 1], int(some.sum()))
    scene.parts[14] = [wire]
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 3]
    assert len(line) == 4 and not any(q["kind"] == "wire" for s in line for q in s["questions"]), [s["reasons"] for s in line]


@pytest.mark.parametrize("every, radius, count", [(40, 0.3, 60), (8, 0.25, 30)])
def test_markers_on_the_earth_wire(tmp_path, every, radius, count):
    """Warning balls or bird diverters with the wire class, on one cable of seven."""
    offsets = tuple((x, y) for x in (-5, 5) for y in (5, 9, 13)) + ((0, 0),)
    scene = plain((0, 260, 520), offsets=offsets, top=30, constant=1500.0, per_m=10)
    for _a, _b, cable in scene.cables[6::7]:
        for x in np.arange(cable[0, 0] + 15, cable[-1, 0] - 10, every):
            ball(scene, cable[np.argmin(np.abs(cable[:, 0] - x))], radius=radius, count=count, code=14)
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 7]
    assert len(line) == 2 and not any(q["kind"] == "wire" for s in line for q in s["questions"]), [
        (s["wire_left"], s["wire_clear"], s["reasons"]) for s in line]


def test_long_tension_strings_on_a_line_with_six_cables(tmp_path):
    """Double strings of 4.5 m with the wire class, denser than the cables."""
    offsets = tuple((x, y) for x in (-4, 4) for y in (0, 3, 6))
    scene = plain((0, 150, 300), offsets=offsets, top=24, constant=1200.0, per_m=20)
    for _a, _b, cable in scene.cables:
        u = np.hypot(*(cable[:, :2] - cable[0, :2]).T)
        for at in (np.linspace(0, 4.5, 180), u[-1] - np.linspace(0, 4.5, 180)):
            string = np.column_stack([np.interp(at, u, cable[:, i]) for i in range(3)])
            string[:, 1] += 0.25 * scene.rng.choice([-1, 1], len(at))
            scene.add(14, string + scene.rng.normal(0, 0.03, string.shape))
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 6 and min(s["supports"]) >= 0]
    assert len(line) == 2 and not any(q["kind"] == "wire" for s in line for q in s["questions"]), [
        (s["wire_left"], s["wire_clear"], s["reasons"]) for s in line]


def test_noise_on_a_line_with_six_cables(tmp_path):
    scene = plain((0, 200, 400), offsets=tuple((x, y) for x in (-4, 4) for y in (0, 3, 6)), top=24, constant=1200.0,
                  per_m=20)
    wire = scene.points(14)
    some = scene.rng.random(len(wire)) < 0.03
    wire[some, 2] += scene.rng.uniform(0.15, 0.6, int(some.sum())) * scene.rng.choice([-1, 1], int(some.sum()))
    scene.parts[14] = [wire]
    _, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 6]
    assert len(line) == 2 and not any(q["kind"] == "wire" for s in line for q in s["questions"]), [s["reasons"] for s in line]


def test_pieces_of_a_wire_that_crosses(tmp_path):
    """A narrow cloud cuts the cables that cross below the line into short
    pieces: none of them is a cable of this line."""
    scene = plain((0, 90, 180), top=14, constant=900.0)
    for x in (30.0, 42.0, 54.0):
        y = scene.rng.uniform(-5, 5, 150)
        scene.add(14, np.column_stack([np.full(150, x), y, np.full(150, 8.0)]) + scene.rng.normal(0, .02, (150, 3)))
    for code in scene.parts:
        scene.parts[code] = [p[np.abs(p[:, 1]) < 5.5] for p in scene.parts[code]]
    result, state, _, _, _ = measure(tmp_path, scene)
    line = [s for s in state["spans"] if s["conductors"] == 3]
    assert len(line) == 2 and not any(q["kind"] == "wire" for s in line for q in s["questions"]), [s["reasons"] for s in line]
    assert result["wire_apart"] == 0


@pytest.mark.parametrize("cut, wanted", [(1.0, "partly measured"), (3.0, "partly measured"), (9.0, "measured")])
def test_a_strip_that_is_missing_beside_a_line(tmp_path, cut, wanted):
    """Ground every half metre: a strip from 3 m outwards is missed too."""
    scene = plain((0, 150, 300), ground=False)
    scene.ground((-25, -25), (325, 25), 0.5)
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 1] < 3.0 + cut] for p in scene.parts[code]]
    _, state, _, _, _ = measure(tmp_path, scene)
    assert {s["status"] for s in state["spans"]} == {wanted}, [s["reasons"] for s in state["spans"]]


def test_a_corridor_that_is_narrow_on_both_sides(tmp_path):
    scene = plain((0, 150, 300))
    for code in scene.parts:
        scene.parts[code] = [p[np.abs(p[:, 1]) < 4.0] for p in scene.parts[code]]
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["spans_side"] == 2
    assert all("beside the cables, on one or both sides, along" in s["reasons"][0] for s in state["spans"])


def test_a_line_that_was_not_found_is_said(tmp_path):
    """Pieces of wire 14 m beside the line, away from every span."""
    scene = plain((0, 150, 300), offsets=((0, 0),))
    other = plain((0, 150, 300), offsets=((14, 0),)).points(14)
    scene.add(14, other[other[:, 0] % 15 < 2.0])
    result, state, _, _, _ = measure(tmp_path, scene)
    assert {s["status"] for s in state["spans"] if s["conductors"]} == {"measured"}
    assert result["wire_apart"] > 0.8 * (other[:, 0] % 15 < 2.0).sum()


def test_two_cables_divided_at_the_same_place(tmp_path):
    """The half of one is not the other half of the cable beside it."""
    scene = plain((0, 60, 120), offsets=((-0.6, 0), (0, 0), (0.6, 0)))
    _, state, _, paths, work = measure(tmp_path, scene)
    halves, first = [], [k for k, c in enumerate(state["conductors"]) if c["span"] == 0][:2]
    for k, c in enumerate(state["conductors"]):
        if k not in first:
            halves.append(c)
            continue
        low, high = c["drawn"]
        cut = 0.5 * (low + high)
        halves += [dict(c, drawn=[low, cut]), dict(c, name=f"{c['name']}b", drawn=[cut, high])]
    for gone, wanted, cables in ((None, {"measured"}, 3), (1, {"to check", "measured"}, 3)):
        if gone is not None:
            halves[gone] = dict(halves[gone], status="rejected")
        (work / worker.STATE).write_text(json.dumps(dict(state, conductors=halves)), encoding="utf-8")
        job, after = job_of(tmp_path, paths, near_points=False, review=str(work))
        worker.run(job)
        spans = results(after)["spans"]
        assert {s["status"] for s in spans} == wanted and spans[0]["cables"] == cables, spans[0]
    assert any("is not drawn over" in r for r in spans[0]["reasons"])


def test_a_divided_cable_over_a_river(tmp_path):
    """The share of the span that was seen does not change with a cut."""
    scene = plain((0, 110, 220))
    for code in (2, 14):
        if code == 2:
            scene.parts[code] = [p[(p[:, 0] < 40) | (p[:, 0] > 73)] for p in scene.parts[code]]
    _, state, _, paths, work = measure(tmp_path, scene)
    i = next(i for i, s in enumerate(state["spans"]) if s["cloud_seen"] < 0.9)
    k = next(k for k, c in enumerate(state["conductors"]) if c["span"] == i)
    c = state["conductors"][k]
    cut = 0.5 * sum(c["drawn"])
    parts = [dict(c, drawn=[c["drawn"][0], cut]), dict(c, name="half", drawn=[cut, c["drawn"][1]])]
    (work / worker.STATE).write_text(json.dumps(dict(
        state, conductors=[o for n, o in enumerate(state["conductors"]) if n != k] + parts)), encoding="utf-8")
    job, after = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    now, then = results(after)["spans"][i], state["spans"][i]
    assert now["status"] == then["status"] == "partly measured"
    assert now["cloud_seen"] == pytest.approx(then["cloud_seen"], abs=0.02)


@pytest.mark.parametrize("apart", [0.4, 1.2, 3.0])
def test_cables_that_stop_side_by_side(tmp_path, apart):
    """The end of the cable beside it is not the other half of a cable: all
    of them stop inside the cloud, and a tree stands where they were not seen."""
    scene = plain((0, 100, 200), offsets=((-apart, 0), (0, 0), (apart, 0)))
    wire, pole = scene.points(14), scene.points(15)
    scene.parts[14] = [wire[wire[:, 0] < 150]]
    scene.parts[15] = [pole[pole[:, 0] < 150]]
    scene.add(1, pole[pole[:, 0] > 150])
    ball(scene, scene.cables[4][2][300] + [0, 0, -2.3])
    _, state, _, _, _ = measure(tmp_path, scene)
    last = next(s for s in state["spans"] if min(s["supports"]) < 0)
    assert last["status"] == "partly measured", last
    assert any(r.startswith("3 conductor(s) stop inside the point cloud") for r in last["reasons"])


def test_a_cable_in_pieces_far_from_the_others(tmp_path):
    """The third cable hangs 4 m aside and has wire points in short pieces
    only: no conductor is made of them, and the span says so. Roof points of
    the wire class are not asked about."""
    scene = plain((0, 150, 300), offsets=((-4, 0), (0, 0), (4, 0)))
    wire = scene.points(14)
    third = wire[:, 1] > 2.0
    scene.parts[14] = [wire[~third | (wire[:, 0] % 15 < 2.0)]]
    result, state, _, _, _ = measure(tmp_path, scene)
    assert [s["conductors"] for s in state["spans"]] == [2, 2], state["spans"]
    assert {s["status"] for s in state["spans"]} == {"to check"} and result["spans_missing"] == 2
    assert all(any("on no conductor" in r for r in s["reasons"]) for s in state["spans"])
    roof = plain((0, 150, 300))
    rng = np.random.default_rng(3)
    roof.add(14, np.column_stack([rng.uniform(60, 75, 9000), rng.uniform(6, 14, 9000), 9 + rng.normal(0, .03, 9000)]))
    result, state, _, _, _ = measure(tmp_path, roof, "roof")
    # (Lines made of the edges of the roof are asked about, those of the cables are not.)
    line = [s for s in state["spans"] if s["conductors"] == 3]
    assert len(line) == 2 and {(s["status"], s["wire_left"]) for s in line} == {("measured", 0)}
    assert "measured" not in {s["status"] for s in state["spans"] if s["conductors"] != 3}


def test_lamps_behind_the_end_of_a_line(tmp_path):
    """One doubtful span at most; put away in the review, it does not come
    back when the result is measured again."""
    scene = plain((0, 45, 90, 135), top=9)
    for n in range(6):
        scene.support(135 + 35 * (n + 1), 1.0, height=7.0)
    result, state, _, paths, work = measure(tmp_path, scene)
    assert result["spans"] - result["spans_empty"] == 3 and result["spans_empty"] <= 1
    empty = next(s for s in state["spans"] if s["conductors"] == 0)
    assert [q["kind"] for q in empty["open"]] == ["empty"] and result["spans_missing"] == 0
    empty["accepted"] = [{"kind": "empty", "gone": True}]
    (work / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    after = worker.run(job)
    assert (after["spans"], after["spans_empty"], after["spans_not"]) == (3, 0, 0)
    assert {s["status"] for s in results(second)["spans"]} == {"measured"}


def test_cables_missing_next_to_a_span_without_wire():
    """A span without any cable is not known: the spans behind it count."""
    def asked(*cables):
        spans = [{"line": "L1", "supports": [i, i + 1]} for i in range(len(cables))]
        found = rules.fewer_than_beside(spans, cables)
        return found, rules.fewer_from_here(spans, cables, found)

    assert asked(4, 2, 4) == ({1: 4}, {})
    assert asked(3, 3, 0, 2) == ({3: 3}, {})
    assert asked(3, 0, 2, 2, 0, 3) == ({2: 3, 3: 3}, {})
    assert asked(3, 0, 2, 2, 2) == ({}, {2: 0})              # to the end of the line: the note says so
    assert asked(3, 3, 2, 2, 2, 0, 3, 3) == ({2: 3, 3: 3, 4: 3}, {})
    assert asked(2, 0, 0, 2) == asked(0, 3) == asked(0, 0) == ({}, {})
    # Two lines may meet at an invented span: that one can be put away, and the question goes with it.
    assert asked(2, 0, 4) == ({0: 4}, {})


@pytest.mark.parametrize("way", [1, -1])
def test_what_is_not_drawn_of_a_cable_with_an_open_end(way):
    """From its support to the farthest place it is drawn to. One that is
    drawn past the support lacks nothing there."""
    def state_of(*parts):
        lines = []
        for low, high in parts:
            x = np.linspace(low, high, 60)
            lines.append(conductor.fit_conductor(np.column_stack([way * x, 0.02 * x, 20 + (x - 60) ** 2 / 1200])))
        records = [{"drawn": [line.curve.start, line.curve.end]} for line in lines]
        return rules.holes_of(list(range(len(lines))), {"conductors": records}, lines.__getitem__, {"x": 0.0, "y": 0.0})

    assert state_of((0.0, 40.0)) == state_of((-2.5, 40.0)) == state_of((1.2, 40.0)) == 0.0
    assert state_of((6.0, 40.0)) == pytest.approx(6.0, abs=0.1)
    assert state_of((-0.5, 20.0), (30.0, 60.0)) == pytest.approx(10.0, abs=0.1)
    assert state_of((4.0, 20.0), (20.5, 60.0)) == pytest.approx(4.0, abs=0.1)


def test_sag_at_an_open_end_on_a_slope(tmp_path):
    """The support beyond the edge of the cloud is not known. Falling ground
    puts the estimate too far away: the height is not said to be larger than
    it is with the support at the end that was seen."""
    slope = -0.20
    scene = scenes_module.line_scene([(0, 0.0)], [0, 200, 400], [20] * 3, 1000.0, seed=3, base=[0, 200 * slope, 400 * slope])
    scene.ground((-20, -40), (420, 40), 1.0, lambda x, y: slope * x)
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 380] for p in scene.parts[code]]
    _, state, _, _, _ = measure(tmp_path, scene, extra_sag=2.0)
    truth = scene.cables[1][2]
    share = (truth[:, 0] - 200) / 200.0
    lowest = float((truth[:, 2] - 8.0 * share * (1 - share) - slope * truth[:, 0]).min())
    last = next(s for s in state["spans"] if min(s["supports"]) < 0)
    assert last["lowest"] <= lowest + 0.1 and last["status"] == "partly measured"
    assert any("too small or too large" in r for r in last["reasons"])


@pytest.mark.parametrize("turn", [0, 90, 180, 270, 25])
def test_a_corner_in_every_direction(tmp_path, turn):
    """Cables on 7 m arms at a corner of 60 degrees end metres beyond the
    tower centre: a tree under such an end has its distance, whatever the
    direction of the line."""
    a = math.radians(60)
    scene = scenes_module.line_scene([(-7, 0.5), (0, 0), (7, 0.5)], [0, 220, 220 + 220 * math.cos(a)], [22] * 3, 800.0,
                                     seed=4, bends=[0, 0, 220 * math.sin(a)])
    for s in range(3):                                    # the arms are in the pole class
        x, y = scene.supports[s][:2]
        ends = [t[0 if i else -1] for i, (p, q, t) in ((n // 3, c) for n, c in enumerate(scene.cables)) if s in (p, q)]
        for end in ends[:3]:
            share = np.linspace(0, 1, 60)[:, None]
            scene.add(15, np.array([x, y, 21.7]) * (1 - share) + np.append(end[:2], 21.7) * share)
    outer = max((t[-1] for p, q, t in scene.cables[:3]), key=lambda e: math.hypot(e[0] - 220, e[1]) + (e[1] < 0) * 0.1)
    ball(scene, outer - [0, 0, 2.0 + 0.4], 0.4)
    scene.ground((-30, -40), (400, 260), 1.0)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    for code, parts in scene.parts.items():
        scene.parts[code] = [np.column_stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]]) for p in parts]
    _, state, _, _, _ = measure(tmp_path, scene, f"corner{turn}")
    near = sorted(s["closest_vegetation"] for s in state["spans"] if s["closest_vegetation"] is not None)
    assert len(near) == 2 and near[0] == pytest.approx(2.0, abs=0.12) and near[1] < 2.9, near


@pytest.mark.parametrize("cut", [80, 106, 150])
def test_assumed_positions_where_the_cloud_ends(tmp_path, cut):
    """The second span is cut by the edge of the cloud: the extra sag does
    not end there. What is said is not farther than the truth."""
    scene = plain((0, 200, 400), offsets=((0, 0),), top=26, constant=625.0)
    truth = scene.cables[1][2]
    at = 200 + cut - 6.0
    share = (at - 200) / 200
    z = float(np.interp(at, truth[:, 0], truth[:, 2]))
    ball(scene, [at, 0, z - 6.0 - 0.3], 0.3)
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 200 + cut] for p in scene.parts[code]]
    _, state, _, _, _ = measure(tmp_path, scene, extra_sag=3.0)
    span = state["spans"][1]
    true = 6.0 - 4 * 3.0 * share * (1 - share)
    assert true - 1.0 < span["closest_vegetation"] < true + 0.25, (true, span["closest_vegetation"])
    assert span["status"] == "partly measured" and "estimated there" in "; ".join(span["reasons"])


def test_an_assumption_never_makes_a_distance_larger(tmp_path):
    """Small and thin objects under the cable, as surveyed and assumed."""
    scene = plain((0, 180), offsets=((0, 0),))
    truth = scene.cables[0][2]
    ball(scene, truth[200] - [0, 0, 1.5], 0.2, 300)
    x = np.linspace(-1.5, 1.5, 200)
    scene.add(5, truth[90] + np.column_stack([x, np.zeros(200), np.full(200, -1.3)]) + scene.rng.normal(0, 0.03, (200, 3)))
    scene.add(6, truth[310] + np.column_stack([np.zeros(80), np.zeros(80), -np.linspace(1.0, 3.0, 80)]))
    _, before, _, paths, _ = measure(tmp_path, scene)
    for sag, swing in ((3.0, 0.0), (2.0, 30.0), (0.0, 20.0)):
        job, work = job_of(tmp_path, paths, near_points=False, extra_sag=sag, swing=swing)
        result = worker.run(job)
        after = results(work)
        assert result["own_returns"] == 0 and len(after["places"]) >= 3 <= len(before["places"])
        for name in ("closest_vegetation", "closest_building", "lowest"):
            assert after["spans"][0][name] <= before["spans"][0][name] + 1e-3


def test_returns_of_the_cable_beside_a_tree(tmp_path):
    """Three in a hundred returns of the cable are labelled vegetation, and
    a dense crown hangs 1.6 m below: that is its distance."""
    scene = plain((0, 180), offsets=((0, 0),), per_m=30)
    truth = scene.cables[0][2]
    ball(scene, truth[200] - [0, 0, 1.6 + 1.2], 1.2, 1500)
    wire = scene.points(14)
    wrong = scene.rng.random(len(wire)) < 0.03
    scene.parts[14], scene.parts[5] = [wire[~wrong]], [scene.points(5), wire[wrong]]
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["own_returns"] >= 0.98 * wrong.sum()
    assert state["spans"][0]["closest_vegetation"] == pytest.approx(1.6, abs=0.05)


def test_cables_that_cross_are_to_check():
    """A curve that follows one cable of a stack at one end and another at
    the other end; parallel cables and a fan of cables say nothing."""
    def state_of(*ends):
        records, lines = [], []
        for n, (z0, z1, y0, y1) in enumerate(ends):
            line = conductor.fit_conductor(scenes_module.catenary((0, y0, z0), (47, y1, z1), 200.0, n=300))
            lines.append(line)
            records.append({"name": f"L1 S1-S2 / {n + 1}", "span": 0, "drawn": [line.curve.start, line.curve.end],
                            "scatter_z": 0.04})
        return {"conductors": records}, lines

    state, lines = state_of((9.2, 9.2, 0, 0), (8.8, 8.8, 0, 0), (8.4, 7.6, 0, 0), (8.0, 8.0, 0, 0))
    said = [rules.among_others(k, state, lines.__getitem__, range(4)) for k in range(4)]
    assert not said[0] and not said[1]
    assert said[2] == ["crosses conductor 4 of this span: it may follow two cables"] and said[3]
    state, lines = state_of((9, 9, -1, -1), (9, 9, 0, 0), (9, 9, 1, 1))
    assert not any(rules.among_others(k, state, lines.__getitem__, range(3)) for k in range(3))
    state, lines = state_of((9, 7, -2, 0.0), (9, 7, 0, 0.05), (9, 7, 2, 0.1))
    assert not any(rules.among_others(k, state, lines.__getitem__, range(3)) for k in range(3))
    state["conductors"][1]["scatter_z"] = 0.12
    assert "scattered more than" in rules.among_others(1, state, lines.__getitem__, range(3))[0]


def test_a_shed_below_the_line_holds_no_cable(tmp_path):
    """Cables that stop above a low building go on, and so do those that end
    over a roof when a pole without a line stands ahead. At a wall they end."""
    for below, ahead, wanted in ((9.0, True, "partly measured"), (0.0, True, "measured"), (0.0, False, "measured"),
                                 (1.0, True, "partly measured"), (1.0, False, "measured")):
        scene = plain((0, 150, 350))
        wire = scene.points(14)
        scene.parts[14] = [wire[~(wire[:, 0] > 250)]]
        x, y = np.meshgrid(np.arange(249, 254, 0.3), np.arange(-5, 5, 0.3))
        top = scene.cables[4][2]
        z = float(np.interp(250, top[:, 0], top[:, 2])) - below
        scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)]))
        if not ahead:
            pole = scene.points(15)
            scene.parts[15] = [pole[pole[:, 0] < 300]]
        _, state, _, _, _ = measure(tmp_path, scene, f"shed{below}{ahead}")
        stub = [s for s in state["spans"] if min(s["supports"]) < 0]
        assert {s["status"] for s in stub} == {wanted}, (below, ahead, [s["reasons"] for s in stub])


def test_a_line_that_is_lost_over_a_roof(tmp_path):
    """The next pole holds the rest of it: the cables do not end at the roof."""
    scene = plain((0, 150, 350, 500))
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 250) & (wire[:, 0] < 349))]]
    top = scene.cables[4][2]
    x, y = np.meshgrid(np.arange(249, 254, 0.3), np.arange(-5, 5, 0.3))
    scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, float(np.interp(250, top[:, 0], top[:, 2])) - 1.0)]))
    _, state, _, _, _ = measure(tmp_path, scene)
    stub = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert stub and {s["status"] for s in stub} == {"partly measured"}, [(s["name"], s["reasons"]) for s in state["spans"]]
    assert all("stop inside the point cloud" in s["reasons"][0] for s in stub)


@pytest.mark.parametrize("offsets", [((0, 0),), ((-1, 0), (0, 0.4), (1, 0))])
@pytest.mark.parametrize("corner", [True, False])
def test_a_line_lost_over_a_roof_before_a_corner_or_a_tap(tmp_path, offsets, corner):
    """The cables known at the next pole all run across: it is a corner, or
    the pole of the line that is tapped. It stands right in line."""
    scene = scenes_module.Scene()
    for x, y in [(0, 0), (45, 0), (90, 0)] + ([(90, 45), (90, 90)] if corner else [(90, -45), (90, 45)]):
        scene.add(15, np.column_stack([np.full(120, x), np.full(120, y), np.linspace(0, 10.5, 120)])
                  + scene.rng.normal(0, .04, (120, 3)))
    for n, (v, h) in enumerate(offsets):
        scene.cable(0, 1, np.array([0, v, 9 + h]), np.array([45, v, 9 + h]), 300.0, per_m=20)
        scene.cable(1, 2, np.array([45, v, 9 + h]), np.array([90, v, 9 + h]), 300.0, per_m=20)
        for low, high in ((0, 45), (45, 90)) if corner else ((-45, 0), (0, 45)):
            scene.cable(3 + n, 4, np.array([90 + v, low, 9 + h]), np.array([90 + v, high, 9 + h]), 300.0, per_m=20)
    scene.parts[14] = [p[~((np.abs(p[:, 1]) < 1.5) & (p[:, 0] > 68) & (p[:, 0] < 88))] for p in scene.parts[14]]
    x, y = np.meshgrid(np.arange(66, 74, 0.3), np.arange(-5, 5, 0.3))
    scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 7.3)]))
    scene.ground((-20, -110), (140, 110), 1.0)
    _, state, _, _, _ = measure(tmp_path, scene)
    stub = [s for s in state["spans"] if min(s["supports"]) < 0 and s["conductors"]]
    assert stub and {s["status"] for s in stub} == {"partly measured"}, [(s["name"], s["reasons"]) for s in state["spans"]]
    assert all("stop inside the point cloud" in s["reasons"][0] for s in stub)


@pytest.mark.parametrize("eaves", [False, True])
def test_a_facade_beside_the_line_ends_no_cable(tmp_path, eaves):
    """The wall of a tall house runs along the cable, 0.9 m beside it, or its
    eaves 0.5 m; the cable is lost there, 27 m before its next pole."""
    scene = plain((0, 45, 90, 135), offsets=((0, 0),), top=9, constant=300.0, per_m=20)
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 63) & (wire[:, 0] < 89))]]
    x, z = np.meshgrid(np.arange(58, 80, 0.2), np.arange(0, 12, 0.2))
    scene.add(6, np.column_stack([x.ravel(), np.full(x.size, 0.9), z.ravel()]))
    if eaves:
        x, y = np.meshgrid(np.arange(58, 80, 0.2), np.arange(0.5, 1.0, 0.1))
        scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 8.4)]))
    _, state, _, _, _ = measure(tmp_path, scene)
    stub = [s for s in state["spans"] if min(s["supports"]) < 0 and s["conductors"]]
    assert stub and all("1 conductor(s) stop inside the point cloud" in s["reasons"][0] for s in stub), [
        (s["name"], s["reasons"]) for s in state["spans"]]


@pytest.mark.parametrize("mast", [False, True])
def test_a_service_drop_before_another_street(tmp_path, mast):
    """It ends at the wall of a house, or at a mast on its roof; the poles
    behind the house hold the line of the next street."""
    scene = plain((0, 40, 80, 120), offsets=((0, 0),), top=9, constant=300.0)
    top = np.array([40.0, 0.0, 8.8])
    wall = np.array([40.5, 14.5, 5.5])
    scene.cable(1, 1, top, wall, 400.0, per_m=20)
    if mast:
        x, y = np.meshgrid(np.arange(33, 48, 0.25), np.arange(13, 22, 0.25))
        scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 4.6)]))
    else:
        x, z = np.meshgrid(np.arange(33, 48, 0.25), np.arange(0, 6.5, 0.25))
        scene.add(6, np.column_stack([x.ravel(), np.full(x.size, 14.6), z.ravel()]))
    street = scenes_module.line_scene([(0, 0.0)], [0, 40, 80, 120], [9] * 4, 300.0, seed=6, bends=[45.0] * 4)
    for code in (14, 15):
        scene.parts[code] = scene.parts[code] + street.parts[code]
    _, state, _, _, _ = measure(tmp_path, scene)
    drop = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert len(drop) == 1 and drop[0]["status"] == "measured", drop
    assert drop[0]["reasons"] == ["1 conductor(s) end at a building"]


def test_a_wall_that_comes_later_in_the_file(tmp_path, monkeypatch):
    """A ledge below the end of a service drop is read first, the wall it
    ends at in a later part of the file; a lamp stands behind the house."""
    monkeypatch.setattr(worker, "CHUNK_POINTS", 400)
    scene = plain((0, 40, 80, 120), offsets=((0, 0),), top=9, constant=300.0)
    scene.cable(1, 1, np.array([40.0, 0.0, 8.8]), np.array([40.5, 14.5, 5.5]), 400.0, per_m=20)
    x, y = np.meshgrid(np.arange(33, 48, 0.25), np.arange(13.5, 14.6, 0.25))
    scene.add(6, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 4.5)]))
    x, z = np.meshgrid(np.arange(33, 48, 0.25), np.arange(0, 6.5, 0.25))
    scene.add(6, np.column_stack([x.ravel(), np.full(x.size, 14.6), z.ravel()]))
    scene.add(15, np.column_stack([np.full(100, 40.8), np.full(100, 32.0), np.linspace(0, 8, 100)])
              + scene.rng.normal(0, 0.05, (100, 3)))
    _, state, _, _, _ = measure(tmp_path, scene)
    drop = [s for s in state["spans"] if min(s["supports"]) < 0 and s["conductors"]]
    assert len(drop) == 1 and drop[0]["reasons"] == ["1 conductor(s) end at a building"], drop


@pytest.mark.parametrize("part, code", [("half", 6), ("outer", 6), ("middle", 6), ("start", 6), ("half", 2), ("half", 1)])
def test_a_cable_that_goes_on_in_another_class(tmp_path, part, code):
    """A classifier took a part of the cables for a building: that is no wall
    they end at, and the tree under that part is not in the result."""
    scene = plain((0, 180, 350, 520))
    wire = scene.points(14)
    x, y = wire[:, 0], wire[:, 1]
    gone = {"half": (x > 240) & (x < 349), "outer": (y > 2) & (x > 90) & (x < 178),
            "middle": (x > 70) & (x < 110), "start": (x > 2) & (x < 90)}[part]
    scene.parts[14] = [wire[~gone]]
    scene.add(code, wire[gone])
    lost = wire[gone]
    ball(scene, lost[np.argmin(np.abs(lost[:, 0] - np.median(lost[:, 0])))] + [0, 0, -2.3])
    _, state, _, _, _ = measure(tmp_path, scene)
    cut = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert cut and all(s["status"] == "partly measured" and s["part"][0] == "cables" for s in cut), state["spans"]
    assert all("stop where points of another class, such as building, go on along the cable" in s["reasons"][0] for s in cut)
    assert not any("end at a building" in reason for s in state["spans"] for reason in s["reasons"])


def cut_before_the_last_pole(offsets, back=22.0, xs=(0, 40, 80), top=9, constant=300.0):
    """A line whose cables have the building class over the last ``back`` metres."""
    scene = plain(xs, offsets=offsets, top=top, constant=constant)
    wire = scene.points(14)
    gone = (wire[:, 0] > xs[-1] - back) & (wire[:, 0] < xs[-1] - 0.5)
    scene.parts[14] = [wire[~gone]]
    scene.add(6, wire[gone])
    return scene, wire[gone]


def without_ground(scene, x0, x1, y0, y1):
    ground = scene.points(2)
    scene.parts[2] = [ground[~((ground[:, 0] > x0) & (ground[:, 0] < x1) & (ground[:, 1] > y0) & (ground[:, 1] < y1))]]


@pytest.mark.parametrize("offsets", [((-0.6, 0), (-0.2, 0), (0.2, 0), (0.6, 0)), ((-0.5, 0), (0, 0), (0.5, 0)),
                                     ((0, 0), (0, 0.4), (0, 0.8), (0, 1.2))])
def test_cables_side_by_side_are_no_roof(tmp_path, offsets):
    """Close to each other, and cut at one place: the others are neither the
    roof that one of them ends at, nor the wall."""
    scene, _ = cut_before_the_last_pole(offsets)
    _, state, _, _, _ = measure(tmp_path, scene)
    last = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert last and all(s["status"] == "partly measured" and s["part"][0] == "cables" for s in last), state["spans"]


@pytest.mark.parametrize("house", ["roof below", "eaves beside"])
def test_a_cable_that_passes_a_house_does_not_end_there(tmp_path, house):
    """Its own points have the building class there, 22 m before the pole."""
    scene, gone = cut_before_the_last_pole(((0, 0),))
    height = float(gone[np.argmin(np.abs(gone[:, 0] - 62)), 2])
    y0, y1 = (-4.0, 6.0) if house == "roof below" else (0.7, 6.7)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(56, 70, 0.3), np.arange(y0, y1, 0.3)))
    scene.add(6, np.column_stack([x, y, np.full(len(x), height - 0.8) if house == "roof below" else height + 0.5 * (y - 0.7)]))
    without_ground(scene, 56, 70, y0, y1)
    _, state, _, _, _ = measure(tmp_path, scene)
    last, = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert last["status"] == "partly measured" and "end at a building" not in " ".join(last["reasons"]), last


def test_cables_over_a_river(tmp_path):
    """Three cables 1.4 m apart have the building class over the water, where
    nothing was seen below them."""
    scene = plain((0, 90, 180), offsets=((-1.4, 0), (0, 0), (1.4, 0)), top=12, constant=500.0)
    wire = scene.points(14)
    gone = (wire[:, 0] > 98) & (wire[:, 0] < 164)
    scene.parts[14] = [wire[~gone]]
    scene.add(6, wire[gone])
    without_ground(scene, 97, 165, -61, 61)
    _, state, _, _, _ = measure(tmp_path, scene)
    banks = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert len(banks) == 2 and all(s["status"] == "partly measured" for s in banks), state["spans"]


def test_a_circuit_above_mixed_points(tmp_path):
    """The upper cables have the building class, and so has every second point
    of the measured ones right below them."""
    scene = plain((0, 180, 350))
    wire = scene.points(14)
    other = np.arange(len(wire)) % 2 == 0
    scene.parts[14] = [wire[~other]]
    scene.add(6, wire[other])
    scene.add(6, wire + [0, 0, 8.0])
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["air"]["length"] > 300 and {tuple(s["part"]) for s in state["spans"]} == {("air",)}, state["spans"]


def connection(wires, end, slope=0.0, lamp=False):
    """A street line and a house 8 m wide whose gable stands at y = 14.6: the
    ``wires`` (metres aside) end there at the height ``end``. The ridge is at
    8 m and the roof falls to both sides, or it is flat."""
    scene = plain((0, 40, 80, 120), offsets=((0, 0),), top=9, constant=300.0)
    for aside in wires:
        scene.cable(1, 1, np.array([40.0 + aside, 0.0, 8.8]), np.array([40.0 + aside, 14.5, end]), 400.0, per_m=20)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(36, 44, 0.3), np.arange(14.7, 26, 0.3)))
    scene.add(6, np.column_stack([x, y, 8.0 - slope * np.abs(x - 40.0)]))
    without_ground(scene, 36, 44, 14.7, 26)
    if lamp:
        scene.add(15, np.column_stack([np.full(100, 40.3), np.full(100, 55.0), np.linspace(0, 8, 100)])
                  + scene.rng.normal(0, 0.05, (100, 3)))
    return scene


@pytest.mark.parametrize("wires, end, slope, lamp", [((0.0,), 7.4, 1.2, False), ((-0.2, 0.2), 7.2, 1.5, False),
                                                     ((-0.6, -0.2, 0.2, 0.6), 7.9, 0.0, True), ((-0.5, 0.0, 0.5), 8.1, 0.0, True)])
def test_wires_that_end_at_a_house(tmp_path, wires, end, slope, lamp):
    """Below the ridge of a steep roof, which goes on along their way; and at
    the height of a flat roof, with a lamp behind the house."""
    result, state, _, _, _ = measure(tmp_path, connection(wires, end, slope, lamp))
    drops = [s for s in state["spans"] if min(s["supports"]) < 0 and s["conductors"] and s["length"] < 30]
    assert drops and all(s["status"] == "measured" for s in drops), drops
    assert sum(int(s["reasons"][0].split()[0]) for s in drops) == len(wires) and result["air"]["length"] == 0.0


def test_a_cable_between_two_that_are_building_everywhere(tmp_path):
    """The outer cables have no conductor, and are no wall for the middle one."""
    scene = plain((0, 40, 80), offsets=((-0.5, 0), (0, 0), (0.5, 0)), top=9, constant=300.0)
    wire = scene.points(14)
    gone = (np.abs(wire[:, 1]) > 0.25) | ((wire[:, 0] > 58) & (wire[:, 0] < 79.5))
    scene.parts[14] = [wire[~gone]]
    scene.add(6, wire[gone])
    _, state, _, _, _ = measure(tmp_path, scene)
    assert all(s["status"] == "partly measured" for s in state["spans"] if min(s["supports"]) < 0), state["spans"]
    assert not any("end at a building" in reason for s in state["spans"] for reason in s["reasons"])


def test_a_lost_cable_above_trees(tmp_path):
    """The second cable has the building class; dense crowns 2 m below it hide
    the ground at places."""
    scene = plain((0, 100, 200), offsets=((0, 0), (5.5, 0)))
    wire = scene.points(14)
    lost = wire[:, 1] > 2.5
    scene.parts[14] = [wire[~lost]]
    scene.add(6, wire[lost])
    for x in range(12, 200, 25):
        below = float(np.median(wire[lost][np.abs(wire[lost][:, 0] - x) < 1.0][:, 2])) - 2.0
        a, r = scene.rng.uniform(0, 2 * np.pi, 900), 3.0 * np.sqrt(scene.rng.uniform(0, 1, 900))
        scene.add(5, np.column_stack([x + r * np.cos(a), 5.5 + r * np.sin(a), below - 0.15 * r ** 2]))
        ground = scene.points(2)
        scene.parts[2] = [ground[np.hypot(ground[:, 0] - x, ground[:, 1] - 5.5) > 3.0]]
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["air"]["length"] > 150 and result["spans_air"] == [s["name"] for s in state["spans"]], result["air"]


def test_the_edge_of_a_roof_is_no_cable(tmp_path):
    """A service drop ends at the gable of a house; the edge of the roof goes
    on along its way, and the ground is seen beside it."""
    scene = plain((0, 40, 80, 120), offsets=((0, 0),), top=9, constant=300.0)
    scene.cable(1, 1, np.array([40.0, 0.0, 8.8]), np.array([40.5, 14.5, 5.5]), 400.0, per_m=20)
    x, y = np.meshgrid(np.arange(40.2, 48, 0.25), np.arange(14.7, 26, 0.25))
    ground = scene.points(2)
    scene.parts[2] = [ground[~((ground[:, 0] > 40.2) & (ground[:, 0] < 48) & (ground[:, 1] > 14.7) & (ground[:, 1] < 26))]]
    scene.add(6, np.column_stack([x.ravel(), y.ravel(), 5.3 - 0.2 * (y.ravel() - 14.7)]))
    result, state, _, _, _ = measure(tmp_path, scene)
    drop = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert len(drop) == 1 and drop[0]["reasons"] == ["1 conductor(s) end at a building"], drop
    assert result["air"]["length"] == 0.0 and result["spans_air"] == []


@pytest.mark.parametrize("above", [3.0, 8.0])
def test_a_circuit_taken_for_a_building(tmp_path, above):
    """The upper cables of a line have the building class everywhere: the
    spans say that something hangs there, also after a review, and a cable
    that is measured has none beside it."""
    scene = plain((0, 180, 350))
    upper = scenes_module.line_scene([(-3, 0.5 - above), (0, -above), (3, 0.5 - above)], [0, 180, 350], [16] * 3, 600.0, seed=5)
    scene.add(6, np.vstack(upper.parts[14]))
    result, state, _, paths, first = measure(tmp_path, scene)
    assert result["air"]["rows"] == 1 and result["air"]["length"] == pytest.approx(350, abs=5)
    assert 500_100 < result["air"]["x"] < 500_250                      # in the middle of the line, as the file counts
    assert [s["part"] for s in state["spans"]] == [["air"]] * 2 and result["spans_air"] == [s["name"] for s in state["spans"]]
    assert all(s["status"] == "partly measured" and s["air"] > 150 for s in state["spans"])
    job, _ = job_of(tmp_path, paths, near_points=False, review=str(first))
    again = worker.run(job)
    assert again["air"] == pytest.approx(result["air"]) and again["spans_air"] == result["spans_air"]


def test_returns_of_a_cable_are_no_missing_cable(tmp_path):
    """Every fourth point of the cables has the building class: they lie on
    conductors that are measured."""
    scene = plain((0, 180, 350))
    wire = scene.points(14)
    other = np.arange(len(wire)) % 4 == 0
    scene.parts[14] = [wire[~other]]
    scene.add(6, wire[other])
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["air"]["length"] == 0.0 and {s["status"] for s in state["spans"]} == {"measured"}, state["spans"]


def test_no_wire_but_cables_in_the_building_class(tmp_path):
    scene = plain((0, 180, 350))
    scene.add(6, np.vstack(scene.parts.pop(14)))
    scene.parts[14] = []
    paths = scenes_module.write(scene, tmp_path, "scene")
    job, _ = job_of(tmp_path, paths, near_points=False)
    with pytest.raises(worker.Refused, match="NO_WIRE.*0 points of the wire class.*hang in the air in long rows, 35. m in all"):
        worker.run(job)


def rows_of(built, ground):
    air = clearance.InTheAir()
    for some, layer in ((built, 0), (ground, 1)):
        for part in np.array_split(some, 3):                    # as blocks of a file
            air.add(part, np.full(len(part), layer))
    return air.rows(air.cells())


def covered(boxes, height, per, rng):
    """Roofs, and the ground around them."""
    ground = np.column_stack([rng.uniform(-60, 360, (int(420 * 420 * per), 2)), np.zeros(int(420 * 420 * per))])
    roofs = []
    for x0, x1, y0, y1 in boxes:
        n = int((x1 - x0) * (y1 - y0) * per)
        roofs.append(np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), np.full(n, height)]))
        ground = ground[~((ground[:, 0] > x0 + 0.3) & (ground[:, 0] < x1 - 0.3) & (ground[:, 1] > y0 + 0.3) & (ground[:, 1] < y1 - 0.3))]
    return np.vstack(roofs), ground


@pytest.mark.parametrize("per", [1.0, 4.0])
def test_buildings_are_no_rows_in_the_air(per):
    rng = np.random.default_rng(3)
    for boxes in ([(x, x + 10, y, y + 8) for x in range(0, 300, 16) for y in (0, 30)],
                  [(x, x + 5.5, y, y + 5.5) for x in range(0, 300, 9) for y in (0, 12)], [(0, 200, 0, 9)]):
        roofs, ground = covered(boxes, 6.5, per, rng)
        assert len(rows_of(roofs, ground)[2]) == 0
    # A street front along the grid, scanned from the street, with balconies and a cornice.
    x = rng.uniform(0, 120, 40_000)
    front = np.column_stack([x, np.full(len(x), 10.3), rng.uniform(0, 14, len(x))])
    far = np.column_stack([rng.uniform(0, 120, 9000), rng.uniform(9.2, 10.3, 9000), rng.choice([5.0, 8.0, 14.0], 9000)])
    ground = np.column_stack([rng.uniform(-10, 130, 30_000), rng.uniform(0, 10.2, 30_000), np.zeros(30_000)])
    assert len(rows_of(np.vstack([front, far]), ground)[2]) == 0
    # Stray points high above a street, one after the other.
    stray = np.column_stack([np.sort(rng.uniform(0, 200, 160)), rng.uniform(0, 6, 160), rng.uniform(20, 45, 160)])
    assert len(rows_of(stray, ground)[2]) == 0
    # A wall from top to bottom; and a wide canopy, with the ground seen below it.
    wall = np.column_stack([rng.uniform(0, 80, 6000), rng.normal(5, 0.05, 6000), rng.uniform(0, 12, 6000)])
    _, ground = covered([(0, 1, 0, 1)], 6.5, per, rng)
    assert len(rows_of(wall, ground)[2]) == 0
    if per > 1:
        assert len(rows_of(covered([(0, 60, 0, 25)], 7.0, per, rng)[0], ground)[2]) == 0


@pytest.mark.parametrize("apart, turn", [(0.0, 0.0), (1.0, 37.0), (2.0, 90.0), (3.0, 215.0), (7.0, 300.0)])
def test_cables_in_the_building_class_are_rows(apart, turn):
    """Also across the tiles of the grid, and at negative coordinates."""
    rng, a = np.random.default_rng(4), np.radians(turn)
    x = np.tile(np.sort(rng.uniform(0, 600, 1200)), 3)
    y = np.repeat([0.0, apart, 2 * apart], 1200) + rng.normal(0, 0.05, 3600)
    wire = np.column_stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), 14 + (x - 300) ** 2 / 9000])
    ground = np.column_stack([rng.uniform(-620, 620, (1_600_000, 2)), np.zeros(1_600_000)])
    cells, row, length = rows_of(wire, ground)
    assert length.sum() > 540 and length.max() < 620 and len(cells) == len(row) and set(row) == set(range(len(length)))
    assert np.abs(-cells[:, 0] * np.sin(a) + cells[:, 1] * np.cos(a) - apart).max() < apart + 1.0


def test_a_tree_at_a_support_counts_for_both_spans(tmp_path):
    scene = plain((0, 150, 300))
    ball(scene, [150, 5.5, 15.5], 0.7)
    result, state, _, _, _ = measure(tmp_path, scene)
    near = [s["closest_vegetation"] for s in state["spans"]]
    assert near[0] == pytest.approx(near[1], abs=0.05) and near[0] == pytest.approx(1.8, abs=0.15)
    assert [s["places"] for s in state["spans"]] == [1, 1]
    assert result["trees"] == len({(t["x"], t["y"]) for t in state["trees"]}) <= len(state["trees"])


def test_returns_of_one_cable_beside_another(tmp_path):
    """Returns of a cable labelled as vegetation, 4 m from a second line: no
    object, for neither line, and no tree."""
    scene = plain(offsets=((0, 0),))
    second = scenes_module.line_scene([(0, 0.0)], [0, 180, 350], [16] * 3, 600.0, seed=9, bends=[4] * 3)
    for code, parts in second.parts.items():
        scene.parts[code] += parts
    truth = second.cables[0][2]
    pick = np.linspace(20, 380, 60).astype(int)
    scene.add(5, truth[pick] + scene.rng.normal(0, 0.02, (60, 3)))
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["own_returns"] == 60 and state["places"] == [] and state["trees"] == []
    assert {s["closest_vegetation"] for s in state["spans"]} == {None}


def test_ground_beside_the_conductor(tmp_path):
    """A rock face next to a cable is listed without any height asked for."""
    scene = plain()
    truth = scene.cables[2][2][200]
    y, z = np.meshgrid(np.arange(truth[1] + 1.5, truth[1] + 6, 0.3), np.arange(0, 20, 0.3))
    scene.add(2, np.column_stack([np.full(y.size, truth[0]), y.ravel(), z.ravel()]))
    result, state, _, _, _ = measure(tmp_path, scene)
    rock = [p for p in state["places"] if p["kind"] == "ground"]
    assert rock and rock[0]["level"] == 1 and rock[0]["distance"] == pytest.approx(1.5, abs=0.1)
    assert result["ground_places"] == 0 and result["nearer"] >= 1


def test_two_tiles_of_one_name(tmp_path):
    """As many points and one name, in two folders: a review reads both."""
    laspy = pytest.importorskip("laspy")
    scene = plain()
    ball(scene, scene.cables[4][2][200] + [0, 0, -2.8])
    paths = scenes_module.write(scene, tmp_path, "tile", tiles=2)
    clouds = [laspy.read(p) for p in paths]
    few = min(len(c) for c in clouds)
    named = []
    for n, cloud in enumerate(clouds):
        ground = np.flatnonzero(np.asarray(cloud.classification) == 2)
        cloud.points = cloud.points[np.setdiff1d(np.arange(len(cloud)), ground[:len(cloud) - few])]
        (tmp_path / f"f{n}").mkdir()
        cloud.write(str(tmp_path / f"f{n}" / "same.las"))
        named.append(str(tmp_path / f"f{n}" / "same.las"))
    job, first = job_of(tmp_path, named, near_points=False)
    before = worker.run(job)
    for order in (named, named[::-1]):
        job, _ = job_of(tmp_path, order, near_points=False, review=str(first))
        after = worker.run(job)
        assert (after["places"], after["nearer"]) == (before["places"], before["nearer"]) == (1, 1)
    # Also when the survey was moved, in either order.
    for n in (0, 1):
        (tmp_path / f"f{n}").rename(tmp_path / f"moved{n}")
    named = [name.replace(f"f{n}", f"moved{n}") for n, name in enumerate(named)]
    for order in (named, named[::-1]):
        job, _ = job_of(tmp_path, order, near_points=False, review=str(first))
        assert worker.run(job)["nearer"] == 1
    job, _ = job_of(tmp_path, [named[0], named[0]][:1], near_points=False, review=str(first))
    with pytest.raises(worker.Refused, match="other point clouds"):
        worker.run(job)


def test_a_stray_first_point_keeps_the_review_sharp(tmp_path):
    laspy = pytest.importorskip("laspy")
    paths = scenes_module.write(plain(), tmp_path, "stray")
    cloud = laspy.read(paths[0])
    cloud.points.array[0:1]["X"] = np.int32(-2_000_000_000)
    cloud.write(paths[0])
    job, first = job_of(tmp_path, paths, near_points=False)
    before = worker.run(job)
    state = results(first)
    assert abs(state["origin"][0] - 500000.0) < 1000
    job, _ = job_of(tmp_path, paths, near_points=False, review=str(first))
    assert worker.run(job)["wire_used"] == before["wire_used"]


def test_assumed_sag_lowers_the_height_too(tmp_path):
    scene = plain()
    _, before, _, paths, _ = measure(tmp_path, scene)
    job, work = job_of(tmp_path, paths, near_points=False, extra_sag=3.0)
    result = worker.run(job)
    after = results(work)
    for a, b in zip(before["spans"], after["spans"]):
        assert b["lowest"] == pytest.approx(a["lowest"] - 3.0, abs=0.15)
    assert result["conductors"] == 6 and rules.assumed_text(before["settings"]) == "as surveyed"
    assert rules.assumed_text(after["settings"]) == "as surveyed, and assumed with up to 3.00 m more sag"
    assert rules.assumed_text({"extra_sag": 8 * 0.3048, "swing": 0}, "ft").endswith("8.00 ft more sag")


def test_a_class_in_no_list_is_said(tmp_path):
    """Trees left in class 1: they are not measured, and the user hears it."""
    scene = plain()
    truth = scene.cables[1][2]
    ball(scene, truth[200] + [0, 0, -2.8], code=5)
    code_1 = scene.parts.pop(5)
    scene.parts[1] = code_1
    scene.parts[5] = []
    result, state, _, _, _ = measure(tmp_path, scene)
    assert state["places"] == [] and result["unlisted"]["1"]["points"] > 300
    assert result["unlisted"]["1"]["closest"] == pytest.approx(2.0, abs=0.1)
    # The span says it too, and only this one.
    span, other = sorted(state["spans"], key=lambda s: -s["unlisted"])
    assert result["spans_unlisted"] == [span["name"]] and other["status"] == "measured" and other["unlisted"] == 0
    assert span["status"] == "partly measured" and span["part"] == ["unlisted"] and span["unlisted_classes"] == [1]
    assert span["unlisted"] == result["unlisted"]["1"]["points"]
    place, stands = span["unlisted_where"]
    start = state["supports"][span["supports"][0]]
    x = truth[200][0] - (state["origin"][0] - 500000.0)
    assert place == pytest.approx(abs(x - start["x"]), abs=1.5) and stands is None and span["unlisted_places"] == 1
    assert [rules.in_unit(reason, "m") for reason in span["reasons"]] == [
        f"{span['unlisted']} points of class 1 lie closer than 5 m to a conductor away from its supports, the closest at "
        f"{span['unlisted_at']:.2f} m, {place:.0f} m from {start['name']}, and were not measured: their class is in none of "
        "the lists"]
    assert span["unlisted_at"] == pytest.approx(2.0, abs=0.1) and span["unlisted_held"] is None
    # With the class in a list it is measured, and nothing is left to say.
    job, work = job_of(tmp_path, scenes_module.write(scene, tmp_path, "listed"), near_points=False)
    job["classes"]["vegetation"] = [1, 3, 4, 5]
    assert worker.run(job)["spans_unlisted"] == []
    assert {s["status"] for s in results(work)["spans"]} == {"measured"} and results(work)["places"]
    # At a support they are counted apart: arms and insulators have no class.
    scene.parts[1] = [np.array([180.0, 0.0, 14.0]) + scene.rng.normal(0, 0.3, (200, 3))]
    result, _, _, _, _ = measure(tmp_path, scene, "arms")
    assert result["unlisted"]["1"]["points"] == 0 and result["unlisted"]["1"]["at_support"] > 100
    assert 0 < result["unlisted"]["1"]["held"] < 2.5
    assert result["spans_unlisted"] == [] and result["spans_checked"] == 2


def test_points_without_a_class_that_are_no_object(tmp_path):
    """Strays far apart, noise classes and returns of the cable itself leave
    the span measured."""
    scene = plain((0, 180))
    truth = scene.cables[1][2]
    far = np.linspace(20, len(truth) - 20, 18).astype(int)
    scene.add(1, truth[far] + [0, 0, -2.0])                                     # a point every 10 m
    ball(scene, truth[150] + [0, 0, -2.8], count=300, code=7)
    ball(scene, truth[200] + [0, 0, -2.8], count=300, code=18)
    scene.add(1, truth[np.linspace(60, 300, 60).astype(int)] + scene.rng.normal(0, 0.02, (60, 3)))
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["unlisted"]["1"]["points"] == 18 and result["unlisted"]["7"]["points"] > 100
    assert [(s["status"], s["unlisted"]) for s in state["spans"]] == [("measured", 0)] and result["spans_unlisted"] == []


@pytest.mark.parametrize("arm, code", [(2.0, 1), (6.0, 1), (6.0, 16), (6.0, 15), (9.0, 15)])
def test_insulators_and_arms_belong_to_the_support(tmp_path, arm, code):
    """However far from the middle of the tower the cables hang."""
    scene = scenes_module.line_scene([(-arm, 4.0), (0.0, 4.0), (arm, 4.0)], [0, 300, 600], [36] * 3, 1100.0, seed=8,
                                     lattice=True)
    scene.ground((-25, -60), (625, 60), 1.0)
    rng = scene.rng
    for x in (0, 300, 600):
        for y in (-arm, 0.0, arm):
            scene.add(15, np.column_stack([x + rng.normal(0, 0.3, 200), rng.uniform(min(0, y), max(0, y), 200),
                                           35.2 + rng.normal(0, 0.2, 200)]))
            scene.add(code, np.column_stack([x + rng.normal(0, 0.08, 60), y + rng.normal(0, 0.08, 60),
                                             rng.uniform(32.0, 35.0, 60)]))
    result, state, _, _, _ = measure(tmp_path, scene)
    assert [(s["status"], s["reasons"]) for s in state["spans"]] == [("measured", [])] * 2
    assert result["spans_unlisted"] == result["spans_posts"] == []
    if code != 15:
        found = result["unlisted"][str(code)]
        assert found["points"] == 0 and found["at_support"] > 200


def test_tension_strings_without_a_class(tmp_path):
    """Strings of 3 m in line with the cables, whose wire class begins behind
    them: they belong to the support, a tree behind them does not."""
    def scene():
        out = plain((0, 200), top=20)
        wire, parts = out.parts[14], []
        for points in wire:
            here = np.minimum(points[:, 0], 200 - points[:, 0]) < 3.0
            parts.append(points[here])
        out.parts[14] = [p[np.minimum(p[:, 0], 200 - p[:, 0]) >= 3.0] for p in wire]
        out.add(1, np.vstack(parts) + out.rng.normal(0, 0.1, (sum(map(len, parts)), 3)))
        return out
    result, state, _, _, _ = measure(tmp_path, scene())
    assert [s["unlisted"] for s in state["spans"]] == [0] and result["spans_unlisted"] == []
    with_tree = scene()
    truth = with_tree.cables[1][2]
    ball(with_tree, truth[np.argmin(np.abs(truth[:, 0] - 12.0))] + [0, 0, -2.8], code=1)
    result, state, _, _, _ = measure(tmp_path, with_tree, "tree")
    assert result["spans_unlisted"] == [state["spans"][0]["name"]]
    assert state["spans"][0]["unlisted_at"] == pytest.approx(2.0, abs=0.1)


def test_the_pole_class_away_from_the_supports(tmp_path):
    """A lamp under the line, and a tree that was classified as a pole beside
    it: each span says it, with the closest distance; its own poles are none."""
    scene = plain((0, 180, 350))
    rng = scene.rng
    low = scene.cables[1][2][len(scene.cables[1][2]) // 2]
    scene.add(15, np.column_stack([low[0] + rng.normal(0, 0.05, 300), low[1] + rng.normal(0, 0.05, 300),
                                   rng.uniform(0, low[2] - 1.2, 300)]))
    beside = scene.cables[-1][2][len(scene.cables[-1][2]) // 2]
    ball(scene, beside + [0, 3.6, 0], code=15)
    result, state, _, _, _ = measure(tmp_path, scene)
    assert [s["status"] for s in state["spans"]] == ["partly measured"] * 2
    assert [s["part"] for s in state["spans"]] == [["posts"]] * 2 and [s["unlisted"] for s in state["spans"]] == [0, 0]
    assert [s["posts_at"] for s in state["spans"]] == pytest.approx([1.2, 2.8], abs=0.1)
    assert result["spans_posts"] == [s["name"] for s in state["spans"]] and state["places"] == []
    for span in state["spans"]:
        start = state["supports"][span["supports"][0]]["name"]
        assert [rules.in_unit(reason, "m") for reason in span["reasons"]] == [
            f"{span['posts']} points of the pole class lie closer than 5 m to a conductor away from "
            f"its supports, the closest at {span['posts_at']:.2f} m, {span['posts_where'][0]:.0f} m from {start}, and were not "
            "measured: a lamp, another pole (also one of the line itself, where the cable does not bend) or a tree with the "
            "pole class looks like that"]
    # Without them the same line is measured.
    result, state, _, _, _ = measure(tmp_path, plain((0, 180, 350)), "own")
    assert [(s["status"], s["posts"], s["posts_at"]) for s in state["spans"]] == [("measured", 0, None)] * 2


def test_what_goes_on_from_a_support_is_its_own():
    own = np.array([0, 1, 5, 60, 64], dtype=float)
    #                   a string, a lamp, a hedge from the far support on, one that ends soon
    cell = np.array([0, 1, 2, 4, 5, 6, 8, 20, 21, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 64, 66], dtype=float)
    keep = worker._not_of_the_supports(cell, np.isin(cell, own))
    assert cell[keep].tolist() == [20, 21, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58]
    assert worker._not_of_the_supports(cell, np.zeros(len(cell), dtype=bool)).all()
    assert not worker._not_of_the_supports(cell, np.ones(len(cell), dtype=bool)).any()


def test_a_long_string_with_the_pole_class(tmp_path):
    """Strings of 7 m that are poles for the classifier, in line with the
    cables, and a lamp 14 m from the support: only the lamp is told."""
    def scene(lamp):
        out = plain((0, 200), top=20)
        wire = out.parts[14]
        apart = [np.minimum(p[:, 0], 200 - p[:, 0]) for p in wire]
        strings = np.vstack([p[(a > 3.0) & (a < 7.0)] for p, a in zip(wire, apart)])
        out.add(15, np.repeat(strings, 4, axis=0) + out.rng.normal(0, 0.1, (4 * len(strings), 3)))
        if lamp:
            truth = out.cables[1][2]
            top = truth[np.argmin(np.abs(truth[:, 0] - 14.0))]
            out.add(15, np.column_stack([14 + out.rng.normal(0, 0.05, 300), top[1] + out.rng.normal(0, 0.05, 300),
                                         out.rng.uniform(0, top[2] - 1.5, 300)]))
        return out
    result, state, _, _, _ = measure(tmp_path, scene(False), "strings")
    assert [(s["posts"], s["status"]) for s in state["spans"]] == [(0, "measured")]
    result, state, _, _, _ = measure(tmp_path, scene(True), "lamp")
    assert state["spans"][0]["posts"] > 50 and state["spans"][0]["posts_at"] == pytest.approx(1.5, abs=0.1)
    assert result["spans_posts"] == [state["spans"][0]["name"]]


def test_a_tree_at_the_pole_of_another_line(tmp_path):
    """Four metres from a pole, but in mid-span of this line: no insulator."""
    scene = plain((0, 180, 350))
    low = scene.cables[2][2][len(scene.cables[2][2]) // 2]
    other = [scene.support(x, 8.5, 0, 9.0) for x in (15, 90, 165)]
    for a, b, start, end in ((other[0], other[1], 15, 90), (other[1], other[2], 90, 165)):
        scene.cable(a, b, (start, 8.5, 8.8), (end, 8.5, 8.8), 500.0)
    ball(scene, [90.0, low[1] + 1.8, low[2]], radius=1.0, code=1)
    result, state, _, _, _ = measure(tmp_path, scene)
    span = min(state["spans"], key=lambda s: s["unlisted_at"] if s["unlisted_at"] is not None else 99.0)
    assert span["conductors"] == 3 and span["status"] == "partly measured" and span["name"] in result["spans_unlisted"]
    assert span["unlisted_at"] == pytest.approx(0.8, abs=0.1)


@pytest.mark.parametrize("noise", [7, 18])
def test_noise_around_a_cable_makes_no_object_of_its_returns(tmp_path, noise):
    """Returns of the cable that were left in class 1, in a cloud with noise
    points around the cable: they stay returns."""
    scene = plain((0, 180))
    truth = scene.cables[1][2]
    own = truth[(truth[:, 0] > 60) & (truth[:, 0] < 90)]
    scene.add(1, own[np.linspace(0, len(own) - 1, 90).astype(int)] + scene.rng.normal(0, 0.02, (90, 3)))
    turn, far = scene.rng.uniform(0, 2 * np.pi, 150), scene.rng.uniform(0.27, 0.6, 150)
    around = own[scene.rng.integers(0, len(own), 150)]
    scene.add(noise, around + np.column_stack([np.zeros(150), far * np.cos(turn), far * np.sin(turn)]))
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["own_returns"] == 90 and result["spans_unlisted"] == []
    assert [(s["status"], s["unlisted"]) for s in state["spans"]] == [("measured", 0)]
    assert result["unlisted"][str(noise)]["points"] == 150


@pytest.mark.parametrize("seed", range(4))
def test_an_object_between_cables_that_begin_at_different_places(tmp_path, seed):
    """No support in the cloud, and its edges cut the line at 60 degrees: the
    points of one object are counted together, whichever cable is closest."""
    scene = plain((0, 300), top=30, constant=1500.0)
    slope = np.tan(np.radians(60.0))
    for code in scene.parts:
        scene.parts[code] = [p[np.abs(p[:, 0] - 150.0 - slope * p[:, 1]) < 60.0] for p in scene.parts[code]]
    scene.parts[15] = []
    rng, low = np.random.default_rng(seed), scene.cables[1][2][len(scene.cables[1][2]) // 2]
    scene.add(1, [low[0], 1.5, low[2] - 2.0] + rng.normal(0, 0.3, (16, 3)))
    result, state, _, _, _ = measure(tmp_path, scene)
    assert [s["supports"] for s in state["spans"]] == [[-1, -1]] and state["spans"][0]["conductors"] == 3
    assert state["spans"][0]["unlisted"] == 16 and result["spans_unlisted"] == [state["spans"][0]["name"]]


def test_the_distance_of_the_user_comes_back_as_typed():
    for typed in [n / 100 for n in range(1, 6000)] + [125, 1000, 32.81, 8.53, 999.99]:
        assert rules.in_unit(f"closer than {rules.as_typed(typed * 0.3048)} to", "ft") == f"closer than {typed:g} ft to"
        assert rules.in_unit(f"closer than {rules.as_typed(typed)} to", "m") == f"closer than {typed:g} m to"
    # What was measured keeps its number of decimals.
    assert rules.in_unit("the closest at 3.03 m, 12 points", "ft") == "the closest at 9.94 ft, 12 points"
    assert rules.in_unit("5 m, 0.50 m and 12.30 m", "m") == "5 m, 0.50 m and 12.30 m"
    assert rules.in_unit("5 m, 0.50 m and 12.30 m", "ft") == "16 ft, 1.64 ft and 40.35 ft"


@pytest.mark.parametrize("which", ["near the poles", "a few anywhere", "one piece"])
def test_returns_of_a_cable_with_the_pole_class(tmp_path, which):
    """What a classifier takes for a pole on the cable itself is no lamp."""
    scene = plain((0, 180, 350))
    wire, rng = scene.points(14), scene.rng
    away = np.min([np.abs(wire[:, 0] - x) for x in (0, 180, 350)], axis=0)
    some = {"near the poles": (away < 15) & (rng.uniform(0, 1, len(wire)) < 0.3),
            "a few anywhere": rng.uniform(0, 1, len(wire)) < 0.02, "one piece": np.abs(wire[:, 0] - 90) < 0.8}[which]
    scene.parts[14] = [wire[~some]]
    scene.add(15, wire[some])
    result, state, _, _, _ = measure(tmp_path, scene)
    assert [(s["status"], s["reasons"], s["posts"]) for s in state["spans"]] == [("measured", [], 0)] * 2
    # (Those within 5 m of a support belong to it.)
    assert result["spans_posts"] == [] and result["own_returns"] == pytest.approx(np.count_nonzero(some & (away > 5.0)), abs=8)


def _post(scene, place, top, wide=0.05, count=400, code=15):
    scene.add(code, np.column_stack([place[0] + scene.rng.normal(0, wide, count), place[1] + scene.rng.normal(0, wide, count),
                                     scene.rng.uniform(0, top, count)]))


@pytest.mark.parametrize("gap", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("assumed", [{}, {"extra_sag": 1.5}, {"swing": 30.0}])
def test_a_lamp_under_a_cable(tmp_path, gap, assumed):
    """Thin, and on the cable or close under it: always something that was
    not measured, with its place, also with assumed positions that reach it."""
    scene = plain((0, 180))
    low = scene.cables[1][2][len(scene.cables[1][2]) // 3]
    _post(scene, low, low[2] - gap)
    result, state, _, _, _ = measure(tmp_path, scene, **assumed)
    span = state["spans"][0]
    assert span["status"] == "partly measured" and span["part"] == ["posts"] and result["spans_posts"] == [span["name"]]
    if not assumed:
        assert span["posts_at"] == pytest.approx(gap, abs=0.12)
    place, name = span["posts_where"]
    start = state["supports"][span["supports"][0]]
    assert place == pytest.approx(abs(low[0] - (start["x"] + state["origin"][0] - 500000.0)), abs=1.5) and name is None
    assert f"the closest at {span['posts_at']:.2f} m, {place:.0f} m from {start['name']}, and were not measured" in span["reasons"][0]


@pytest.mark.parametrize("constant", [300.0, 600.0, 1000.0])
def test_poles_that_a_taut_cable_passes(tmp_path, constant):
    """Low voltage: the cable hardly bends at its poles. Every pole is a
    support of its span, or the note says where it stands."""
    scene = scenes_module.line_scene([(0.0, 0.0)], [0, 20, 40, 60, 80], [8.0] * 5, constant, seed=4)
    scene.ground((-10, -30), (90, 30), 1.0)
    result, state, _, _, _ = measure(tmp_path, scene)
    assert result["supports"] + sum(s["posts_places"] for s in state["spans"]) == 5
    for span in state["spans"]:
        assert span["status"] == ("partly measured" if span["posts"] else "measured")
        if span["posts_places"] > 1:
            assert f"its supports in {span['posts_places']} places, the closest at" in span["reasons"][0]


def test_a_support_that_one_cable_passes(tmp_path):
    """Three cables hang on the middle pole; a taut one passes its top: the
    note names the pole."""
    scene = scenes_module.line_scene([(-0.6, 0.6), (0.0, 0.0), (0.6, 0.6)], [0, 60, 120], [10.0] * 3, 250.0, seed=6)
    scene.cable(0, 2, (0, 0.25, 9.6), (120, 0.25, 9.6), 9000.0)
    scene.ground((-10, -30), (130, 30), 1.0)
    result, state, _, _, _ = measure(tmp_path, scene)
    long, = [s for s in state["spans"] if s["length"] > 100]
    middle, = [q["name"] for i, q in enumerate(state["supports"]) if i not in long["supports"]]
    assert result["supports"] == 3 and result["spans_posts"] == [long["name"]] and long["posts_places"] == 1
    place, name = long["posts_where"]
    assert name == middle and place == pytest.approx(60.0, abs=1.0) and long["posts_at"] < 0.3
    start = state["supports"][long["supports"][0]]["name"]
    assert f"{place:.0f} m from {start} where {middle} stands, and were not measured" in long["reasons"][0]


@pytest.mark.parametrize("gap, aside, turn", [(0.2, 0.0, 90), (0.6, 0.0, 90), (1.0, 1.2, 90), (0.2, 1.2, 60), (0.36, 0.0, 45),
                                              (0.36, 0.0, 30)])
def test_the_pole_of_a_line_that_crosses(tmp_path, gap, aside, turn):
    """Its top stands close under a cable. It is a support of the result, of
    another line: an object that was not measured, however narrow and near."""
    scene = plain((0, 180), top=18)
    truth = scene.cables[1][2]
    low = truth[np.argmin(np.abs(truth[:, 0] - 70.0))]
    top, y = low[2] - gap, low[1] + aside
    way = np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))])
    poles = [scene.support(70.0 + d * way[0], y + d * way[1], 0, top) for d in (-45, 0, 45)]
    for a, b, start, end in ((poles[0], poles[1], -45, 0), (poles[1], poles[2], 0, 45)):
        scene.cable(a, b, (70.0 + start * way[0], y + start * way[1], top - 0.1), (70.0 + end * way[0], y + end * way[1], top - 0.1),
                    300.0)
    result, state, _, _, _ = measure(tmp_path, scene)
    span = max(state["spans"], key=lambda s: s["length"])
    assert span["length"] > 150 and span["status"] == "partly measured" and span["part"] == ["posts"]
    assert span["name"] in result["spans_posts"]
    foreign = state["supports"][min(range(len(state["supports"])), key=lambda i: math.hypot(
        state["supports"][i]["x"] + state["origin"][0] - 500070.0, state["supports"][i]["y"] + state["origin"][1] - 4000000.0 - y))]
    assert span["posts_where"][1] == foreign["name"]
    pole = scene.points(15)
    pole = pole[np.hypot(pole[:, 0] - 70.0, pole[:, 1] - y) < 1.0]
    near = np.vstack([np.column_stack([np.interp(np.linspace(0, 1, 20000), np.linspace(0, 1, len(c[2])), c[2][:, i])
                                       for i in range(3)]) for c in scene.cables[:3]])
    true = float(cKDTree(near).query(pole)[0].min())
    assert span["posts_at"] == pytest.approx(true, abs=0.05) and true < np.hypot(gap, aside) + 0.35


@pytest.mark.parametrize("seed, support", [(0, False), (2, True)])
def test_a_crown_that_became_a_support(tmp_path, seed, support):
    """A tree with the pole class in one cable of a stack. When that cable is
    cut there, the tree is a support of the result: the other cables, which
    pass it, still tell it."""
    scene = scenes_module.line_scene([(0, 0.2 + 0.35 * i) for i in range(4)], [0, 40, 80], [9.0] * 3, 200.0, seed=seed, per_m=4)
    scene.ground((-10, -20), (90, 20), 1.0)
    lowest = min((c[2] for c in scene.cables[4:]), key=lambda c: c[200, 2])
    place = lowest[np.argmin(np.abs(lowest[:, 0] - 62.0))]
    ball(scene, place, radius=1.2, count=600, code=15)
    _post(scene, place, place[2] - 1.0, count=200)
    result, state, _, _, _ = measure(tmp_path, scene)
    at = [q["x"] + state["origin"][0] - 500000.0 for q in state["supports"]]
    assert any(abs(x - 62.0) < 1.0 for x in at) == support
    passing = [s for s in state["spans"] if min(s["supports"]) >= 0 and min(at[q] for q in s["supports"]) < 45
               and max(at[q] for q in s["supports"]) > 75]
    assert passing and all(s["posts"] > 300 and s["posts_at"] < 0.2 for s in passing)
    assert set(result["spans_posts"]) >= {s["name"] for s in passing}


def test_a_tree_without_a_class_beside_a_pole(tmp_path):
    """A branch comes close to the cable 3 m from the pole, the rest of the
    tree stays 4 m away: the span gives both distances."""
    scene = plain((0, 80, 160), offsets=((0, 0),), top=11, constant=500.0)
    truth, rng = np.vstack([c[2] for c in scene.cables]), scene.rng
    along = rng.uniform(81.6, 94.0, 5000)
    x, z = np.unique(truth, axis=0)[:, [0, 2]].T
    scene.add(1, np.column_stack([along, 4.05 + np.abs(rng.normal(0, 0.8, 5000)),
                                  np.interp(along, x, z) + rng.normal(0, 0.5, 5000)]))
    scene.add(1, np.column_stack([83.0 + rng.normal(0, 0.15, 800), rng.uniform(0.5, 4.0, 800),
                                  np.interp(83.0, x, z) + rng.normal(0, 0.05, 800)]))
    result, state, _, _, _ = measure(tmp_path, scene)
    span = next(s for s in state["spans"] if s["unlisted"])
    assert span["status"] == "partly measured" and span["unlisted_at"] == pytest.approx(4.05, abs=0.1)
    assert span["unlisted_held"] == pytest.approx(0.5, abs=0.05)
    said = rules.in_unit(span["reasons"][0], "m")
    place, start = span["unlisted_where"][0], state["supports"][span["supports"][0]]["name"]
    assert (f"away from its supports, the closest at {span['unlisted_at']:.2f} m, {place:.0f} m from {start} (beside a support "
            f"they come to {span['unlisted_held']:.2f} m, where insulators and arms look the same), and were not measured") in said


@pytest.mark.parametrize("turn, arm, string", [(0, 7.0, 3.0), (30, 7.0, 3.5), (45, 7.0, 3.0), (60, 5.0, 3.0)])
def test_strings_without_a_class_at_a_corner(tmp_path, turn, arm, string):
    """A tension tower with long arms: the cables end metres beside its
    middle, and the wire begins behind strings that have no class."""
    a = np.radians(turn)
    xs, ys = [0.0, 260.0, 260.0 + 260.0 * np.cos(a)], [0.0, 0.0, 260.0 * np.sin(a)]
    scene = scenes_module.line_scene([(-arm, 5.0), (0.0, 1.0), (arm, 5.0)], xs, [32.0] * 3, 1200.0, seed=3, lattice=True,
                                     bends=ys, per_m=15)
    scene.ground((-30, -40), (560, 260), 1.5)
    rng, kept = scene.rng, []
    half = np.array([-np.sin(a / 2), np.cos(a / 2)])
    share = rng.uniform(-1, 1, 900)
    scene.add(15, np.column_stack([260.0 + arm * share * half[0], arm * share * half[1], np.full(900, 27.3)])
              + rng.normal(0, 0.15, (900, 3)))
    for wire in scene.parts[14]:
        ends = wire[[0, -1]]
        at = ends[np.argmin(np.hypot(ends[:, 0] - 260.0, ends[:, 1]))]
        far = np.linalg.norm(wire - at, axis=1)
        hung = np.repeat(wire[far < string], 4, axis=0)
        kept.append(wire[far >= string])
        scene.add(1, hung + rng.normal(0, 0.15, hung.shape))
    scene.parts[14] = kept
    result, state, _, _, _ = measure(tmp_path, scene)
    assert [(s["status"], s["reasons"]) for s in state["spans"]] == [("measured", [])] * 2
    assert result["unlisted"]["1"]["at_support"] > 200 and result["spans_unlisted"] == []


def test_a_small_object_where_the_wire_begins_late(tmp_path):
    """On the cable 6.4 m from a pole, with no wire point up to there: too
    wide for a string of insulators, so it is told."""
    scene = plain((0, 180), offsets=((0, 0),))
    truth = scene.cables[0][2]
    ball(scene, truth[np.argmin(np.abs(truth[:, 0] - 6.4))], radius=0.9, count=400, code=1)
    scene.parts[14] = [q[q[:, 0] > 5.9] for q in scene.parts[14]]
    result, state, _, _, _ = measure(tmp_path, scene)
    span = state["spans"][0]
    assert span["status"] == "partly measured" and span["unlisted"] > 100 and result["spans_unlisted"] == [span["name"]]


@pytest.mark.parametrize("turn", [0.0, 45.0, 120.0, 200.0])
def test_no_place_without_a_support(tmp_path, turn):
    """Both ends of the span are open: from which end would the metres be? The
    note gives the distance alone, and never a place below zero."""
    a = np.radians(turn)
    scene = scenes_module.line_scene([(-3, 0.5), (0, 0), (3, 0.5)], [0.0, 300.0 * np.cos(a)], [30, 30], 1500.0, seed=8,
                                     bends=[0.0, 300.0 * np.sin(a)], classified=False)
    way = np.array([np.cos(a), np.sin(a)])
    for code in scene.parts:
        scene.parts[code] = [q[np.abs(q[:, :2] @ way - 150.0) < 100.0] for q in scene.parts[code]]
    low = scene.cables[1][2][120]
    ball(scene, low + [0, 0, -2.0], radius=0.5, count=200, code=1)
    _, state, _, _, _ = measure(tmp_path, scene)
    span, = [s for s in state["spans"] if s["unlisted"]]
    assert span["supports"] == [-1, -1]
    said = rules.in_unit(next(r for r in span["reasons"] if "points of class 1" in r), "m")
    assert f"the closest at {span['unlisted_at']:.2f} m, and were not measured" in said and "along the span" not in said
    assert "-" not in rules.closest_of(dict(span, supports=[0, -1], unlisted_where=[-3.7, None]), "unlisted", [{"name": "S1"}])


def test_a_crown_with_the_pole_class_at_a_pole(tmp_path):
    """Up to about 10 m from a support nothing tells it from an arm or a
    stay: the run names the span, and one that goes on farther is told."""
    for far, told in ((9.0, False), (14.0, True)):
        scene = plain((0, 90, 180))
        rng, x = scene.rng, 90.5 + scene.rng.uniform(0, far - 0.5, 250)
        height = np.interp(x, *np.unique(scene.cables[4][2], axis=0)[:, [0, 2]].T)
        scene.add(15, np.column_stack([x, 3.3 + rng.uniform(0, 3, 250), height + rng.uniform(-3, 1, 250)]))
        result, state, _, _, _ = measure(tmp_path, scene, f"far{far:.0f}")
        # (The crown becomes a support beside the pole here, where some of the cables are taken to hang.)
        assert bool(result["spans_posts"]) == told and result["spans_goes_on"], far
        assert {s["name"] for s in state["spans"] if s["posts_own"]} == set(result["spans_goes_on"])


def test_an_open_end_with_an_assumed_sag(tmp_path):
    """The line leaves the cloud on both sides: what is estimated is said as
    such, and not as ground that was not seen."""
    scene = plain((0, 160, 320, 480))
    for code in scene.parts:
        scene.parts[code] = [q[(q[:, 0] > 60) & (q[:, 0] < 420)] for q in scene.parts[code]]
    result, state, _, paths, _ = measure(tmp_path, scene, extra_sag=1.5)
    assert result["spans_assumed"] == 2 and result["spans_part_below"] == 0
    open_ones = [s for s in state["spans"] if min(s["supports"]) < 0]
    assert len(open_ones) == 2 and all(s["part"] == ["assumed"] and s["status"] == "partly measured" for s in open_ones)
    # With a real hole in the ground, that span alone is counted for it.
    ground = scene.points(2)
    scene.parts[2] = [ground[np.abs(ground[:, 0] - 240) > 30]]
    result, _, _, _, _ = measure(tmp_path, scene, "hole", extra_sag=1.5)
    assert (result["spans_assumed"], result["spans_part_below"]) == (2, 1)
    job, _ = job_of(tmp_path, paths, near_points=False)
    assert worker.run(job)["spans_assumed"] == 0


@pytest.mark.parametrize("spans, length", [(170, 40.0), (260, 30.0), (400, 45.0)])
def test_a_long_straight_line_is_cut_at_its_poles(spans, length):
    """Kilometres without a corner: the sag of one span is not lost in the
    rounding of sums over the whole line."""
    rng, poles = np.random.default_rng(1), np.arange(spans + 1) * length
    s = np.arange(0.5, spans * length, 1.0)
    u = s % length
    z = 12.0 + 500.0 * (np.cosh((u - length / 2) / 500.0) - np.cosh(length / 1000.0)) + rng.normal(0, 0.01, len(s))
    ranges = trace.cut(s, rng.normal(0, 0.01, len(s)), z, 0.02)
    cuts = np.array([s[first] - 0.5 for first, _last in ranges])
    assert len(ranges) == spans and np.abs(cuts - poles[:-1]).max() <= 1.0


def test_a_tree_without_a_class_beside_two_spans(tmp_path):
    """Two lines side by side and two classes in one tree: each span says it,
    with the distance from its own cables, the more frequent class first."""
    scene = plain((0, 180), offsets=((-3, 0.5), (0, 0)))
    second = scenes_module.line_scene([(-3, 0.5), (0, 0)], [0, 180], [16, 16], 600.0, seed=9, bends=[9] * 2)
    for code, parts in second.parts.items():
        scene.parts[code] += parts
    low = scene.cables[1][2][len(scene.cables[1][2]) // 2]
    ball(scene, [low[0], 3.6, low[2]], radius=0.5, count=400, code=1)
    ball(scene, [low[0], 3.6, low[2]], radius=0.4, count=150, code=64)
    result, state, _, _, _ = measure(tmp_path, scene)
    spans = [s for s in state["spans"] if s["unlisted"]]
    assert len(spans) == 2 and sorted(result["spans_unlisted"]) == sorted(s["name"] for s in spans)
    assert all(s["unlisted_classes"] == [1, 64] and "points of classes 1 and 64 lie closer" in s["reasons"][0] for s in spans)
    assert sorted(s["unlisted_at"] for s in spans) == pytest.approx([1.95, 3.1], abs=0.06)
    assert rules.classes_in_words([1, 13, 64]) == "classes 1, 13 and 64"


def test_low_ground_is_counted_apart(tmp_path):
    scene = plain()
    ball(scene, scene.cables[1][2][200] + [0, 0, -2.8])
    result, state, _, paths, _ = measure(tmp_path, scene, ground_limit=13.0)
    assert (result["nearer"], result["places"]) == (1, 1) and result["ground_places"] >= 2
    assert {p["level"] for p in state["places"] if p["kind"] == "ground"} == {3}
    # Closer than a distance of the user as well: it is low ground all the same.
    job, work = job_of(tmp_path, paths, near_points=False, ground_limit=13.0, near=3.0, far=14.0)
    again = worker.run(job)
    levels = {p["level"] for p in results(work)["places"] if p["kind"] == "ground" and p["low"]}
    assert 2 in levels and again["ground_places"] >= 2
    assert sum(s["ground_places"] for s in results(work)["spans"]) == again["ground_places"]


def test_a_very_tall_tree_far_away(tmp_path):
    scene = plain()
    scene.ground((60, 45), (120, 75), 1.0)
    scene.add(5, np.column_stack([scene.rng.normal(90, .3, 400), scene.rng.normal(48, .3, 400), scene.rng.uniform(5, 53, 400)]))
    _, state, _, _, _ = measure(tmp_path, scene)
    assert any(t["height"] > 50 and t["foot"] < t["height"] for t in state["trees"])


def test_poles_in_the_class_of_the_mobile_mapping_classifier_are_named(tmp_path):
    """The free Mobile mapping classifier writes poles as class 64. The warning that no pole
    was found names that class and the setting, unless the user said what class 64 is."""
    laspy = pytest.importorskip("laspy")
    paths = scenes_module.write(plain(), tmp_path, "street", formats=[6])
    cloud = laspy.read(paths[0])
    codes = np.asarray(cloud.classification).copy()
    poles = int((codes == 15).sum())
    assert poles > 0
    codes[codes == 15] = 64
    cloud.classification = codes
    cloud.write(paths[0])

    def told(**classes):
        job, _work = job_of(tmp_path, paths, near_points=False,
                            classes={"wire": [14], "pole": [15], "ground": [2], **classes})
        said = []
        worker.run(job, lambda kind, value: said.append(value) if kind == "warning" else None)
        return " ".join(said)

    text = told()
    assert "no point of the pole class" in text
    assert f"Class 64 has {poles:,} points: the Mobile mapping classifier" in text
    assert "set 'Pole and tower classes' (advanced parameters) to 64" in text
    text = told(other=[64])
    assert "no point of the pole class" in text and "Class 64 has" not in text
    assert "no point of the pole class" not in told(pole=[64])


def test_tiles_of_different_point_formats(tmp_path):
    laspy = pytest.importorskip("laspy")
    scene = plain()
    ball(scene, scene.cables[4][2][200] + [0, 0, -3.0], code=64)
    paths = scenes_module.write(scene, tmp_path, "mixed", tiles=2, formats=[3, 7])
    job, work = job_of(tmp_path, paths, classes={"wire": [14], "pole": [15], "ground": [2], "vegetation": [5], "other": [64]})
    result = worker.run(job)
    las = laspy.read(str(work / worker.NEAR_POINTS))
    assert len(las) == result["near_points"] > 0 and 64 in np.unique(las.classification)


@pytest.mark.parametrize("formats, wanted", [((2, 6), 7), ((3, 9), 7), ((1, 2), 3), ((0, 1), 1), ((3, 8), 8)])
def test_near_points_keep_colours_and_angles(tmp_path, formats, wanted):
    """Tiles of an old and a new point format: the fields of both are kept."""
    laspy = pytest.importorskip("laspy")
    paths = scenes_module.write(plain(), tmp_path, "both", tiles=2, formats=list(formats))
    for path in paths:
        cloud = laspy.read(path)
        names = set(cloud.point_format.dimension_names)
        if "scan_angle_rank" in names:
            cloud.scan_angle_rank = np.full(len(cloud), 12, np.int8)
        else:
            cloud.scan_angle = np.full(len(cloud), 2000, np.int16)
        if "red" in names:
            cloud.red = np.full(len(cloud), 700, np.uint16)
        cloud.write(path)
    job, work = job_of(tmp_path, paths)
    worker.run(job)
    las = laspy.read(str(work / worker.NEAR_POINTS))
    assert las.point_format.id == wanted
    if wanted >= 6:
        assert np.allclose(np.asarray(las.scan_angle), 2000, atol=1)
    if any(f in (2, 3, 7, 8) for f in formats):
        assert 0.2 < (np.asarray(las.red) == 700).mean() <= 1.0


def test_every_conductor_rejected(tmp_path):
    _, state, _, paths, work = measure(tmp_path, plain())
    for record in state["conductors"]:
        record["status"] = "rejected"
    (work / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    job, second = job_of(tmp_path, paths, near_points=True, review=str(work))
    said = []
    result = worker.run(job, lambda kind, value: said.append(value) if kind == "warning" else None)
    assert result["conductors"] == 0 and any("every one was rejected" in s for s in said)
    assert {s["status"] for s in results(second)["spans"]} == {"not assessed"}
    assert {s["unlisted"] for s in results(second)["spans"]} == {0}
    with np.load(second / worker.POINTS) as stored:
        assert len(stored["near"]) > 100
    laspy = pytest.importorskip("laspy")
    assert len(laspy.read(str(second / worker.NEAR_POINTS))) == 0


def test_a_gap_inside_the_curve_is_not_seen(tmp_path):
    scene = plain(keep=lambda t: (t < 0.40) | (t > 0.62))
    truth = scene.cables[1][2]
    ball(scene, truth[204] + [0, 0, -2.8])
    ball(scene, truth[80] + [0, 0, -2.8])
    _, state, _, _, _ = measure(tmp_path, scene)
    seen = {round(p["station"], -1): p["seen"] for p in state["places"] if p["conductor"] is not None}
    assert sorted(seen.values()) == [False, True], seen


def test_a_branch_on_the_cable_in_a_sparse_cloud():
    """Two points per square metre: the top of a tree touches the cable."""
    rng = np.random.default_rng(31)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        crown = np.column_stack([rng.normal(30, 0.7, 14), rng.normal(0, 0.7, 14), 10.0 - rng.exponential(0.8, 14)])
        crown = np.vstack([crown[np.hypot(crown[:, 1], crown[:, 2] - 10.0) > 0.3], [[30.0, 0.05, 9.93]]])
        distance = np.hypot(crown[:, 1], crown[:, 2] - 10.0)
        own = clearance.returns_of_the_cable(crown, distance, np.zeros(len(crown), int))
        near = np.linalg.norm(crown[:-1] - crown[-1], axis=1) < 2.0
        assert own[-1] == (near.sum() < 3)


def test_wrong_headers_and_empty_tiles(tmp_path):
    """The extent in a header is not believed, and an empty tile is left out."""
    laspy = pytest.importorskip("laspy")
    import struct
    scene = plain()
    ball(scene, scene.cables[1][2][200] + [0, 0, -2.8])
    paths = scenes_module.write(scene, tmp_path, "good", tiles=2)
    job, work = job_of(tmp_path, paths, near_points=False)
    worker.run(job)
    good = results(work)
    with open(paths[0], "r+b") as handle:                  # max x, min x, max y, min y, max z, min z
        handle.seek(179)
        handle.write(struct.pack("<6d", *[0.0] * 6))
    header = laspy.LasHeader(point_format=6, version="1.4")
    laspy.LasData(header).write(str(tmp_path / "nothing.las"))
    job, work = job_of(tmp_path, paths + [str(tmp_path / "nothing.las")], near_points=False)
    worker.run(job)
    bad = results(work)
    assert len(bad["places"]) == len(good["places"]) == 1
    assert bad["places"][0]["distance"] == pytest.approx(good["places"][0]["distance"], abs=1e-3)
    # And a review of it changes nothing.
    job, again = job_of(tmp_path, paths, near_points=False, review=str(work))
    result = worker.run(job)
    assert result["wire_used"] == result["wire_points"]


def test_a_review_with_other_units_is_refused(tmp_path):
    _, paths = survey(tmp_path, "feet", unit=0.3048)
    job, first = job_of(tmp_path, paths, units="foot", near_points=False)
    worker.run(job)
    job, _ = job_of(tmp_path, paths, units="metre", near_points=False, review=str(first))
    with pytest.raises(worker.Refused, match="other units"):
        worker.run(job)
    _, others = survey(tmp_path, "others", unit=0.3048, tiles=2)
    job, _ = job_of(tmp_path, others, units="foot", near_points=False, review=str(first))
    with pytest.raises(worker.Refused, match="other point clouds"):
        worker.run(job)


def test_refusals(tmp_path):
    _, paths = survey(tmp_path)
    job, _ = job_of(tmp_path, paths, classes={"wire": [20], "pole": [15], "ground": [2]})
    with pytest.raises(worker.Refused, match="NO_WIRE"):
        worker.run(job)
    job, _ = job_of(tmp_path, paths, classes={"wire": [5], "pole": [15], "ground": [2]}, near=0)
    with pytest.raises(worker.Refused, match="more than 0"):
        worker.run(job)
    job, _ = job_of(tmp_path, [str(tmp_path / "none.las")])
    with pytest.raises(worker.Refused, match="does not exist"):
        worker.run(job)


def test_a_span_without_ground(tmp_path):
    """What is close to the cables was measured, their height was not. With
    no point at all below them, nothing is known."""
    _, paths = survey(tmp_path)
    job, work = job_of(tmp_path, paths, classes={"wire": [14], "pole": [15], "ground": [9], "vegetation": [5]})
    result = worker.run(job)
    state = results(work)
    assert result["no_ground"] and {s["status"] for s in state["spans"]} == {"partly measured"}
    assert len(state["places"]) == 2 and all(s["lowest"] is None for s in state["spans"])
    _, state, _, _, _ = measure(tmp_path, plain(ground=False), "nothing")
    assert {s["status"] for s in state["spans"]} == {"not assessed"}
    assert "no point of any object" in state["spans"][0]["reasons"][0]


def test_a_hole_in_the_cloud_is_said(tmp_path):
    """No point under 18 m of a span: water, a shadow of the scan."""
    scene = plain()
    scene.parts[2] = [p[~((p[:, 0] > 80) & (p[:, 0] < 98))] for p in scene.parts[2]]
    _, state, _, _, _ = measure(tmp_path, scene)
    first, second = state["spans"]
    assert first["status"] == "partly measured" and second["status"] == "measured"
    assert any("no point at all under" in r and "longest stretch 1" in r for r in first["reasons"])


def test_held_places_are_met_also_by_a_straight_cable():
    """A short tight cable, one end pulled down: the curve would have to bulge
    upwards. It stays straight, and passes through both ends."""
    truth = scenes_module.catenary((0, 0, 10), (30, 0, 10), 900.0, n=300)
    ends = [truth[0] - [0, 0, 1.0], truth[-1]]
    fit = conductor.fit_conductor(truth, fixed=ends)
    for end in ends:
        assert np.linalg.norm(fit.world(fit.local(end)[0]) - end) < 0.03
    # Three places whose middle one is above the chord: no cable passes there.
    fit = conductor.fit_conductor(np.empty((0, 3)), fixed=[[0, 0, 10], [40, 0, 10.5], [80, 0, 10]])
    assert fit is None or abs(float(fit.curve.z(fit.local(np.array([0, 0, 10.0]))[0])) - 10) > 0.05


def test_cells_of_close_points_lose_nothing(tmp_path):
    """The places from the cells and from every point: the same closest
    points, counts, outlines and heights, however the blocks were cut."""
    rng = np.random.default_rng(5)
    line = conductor.fit_conductor(scenes_module.catenary((0, 0, 12), (100, 0, 12), 400.0, n=300))
    curves = clearance.Lines([line], [(line.curve.start, line.curve.end)])
    xyz = np.vstack([rng.normal([30, 2, 9], [2, 1, 1], (30000, 3)), rng.normal([70, -3, 8], [1, 1, 2], (30000, 3))])
    distance, owner, u, place = curves.nearest(xyz, 5.0)
    hit = np.isfinite(distance)
    xyz, distance, owner, u, place = xyz[hit], distance[hit], owner[hit], u[hit], place[hit]
    kind = np.zeros(len(xyz), np.int64)
    whole = clearance.places(xyz, distance, np.zeros(len(xyz), np.int64), u, kind)
    close = clearance.Close(20.0, most=3000)
    for part in np.array_split(np.arange(len(xyz)), 7):
        close.add(0, kind[part], xyz[part], distance[part], owner[part], u[part], place[part], u[part])
    cells = close.finish()
    assert len(cells["distance"]) < 0.1 * len(xyz) and cells["count"].sum() == len(xyz)
    found = clearance.places(cells["xyz"], cells["distance"], cells["group"], cells["u"], cells["kind"])
    assert len(found) == len(whole)
    for a, b in zip(whole, found):
        assert distance[a].min() == cells["distance"][b].min() and len(a) == cells["count"][b].sum()
        assert xyz[a][:, 2].max() == cells["top"][b][:, 2].max()
        assert (u[a].min(), u[a].max()) == (cells["first"][b].min(), cells["last"][b].max())
        assert clearance.outline(xyz[a][:, :2]).equals(clearance.outline(cells["xyz"][b][:, :2]))


def test_neighbours_are_counted_from_a_few():
    rng = np.random.default_rng(6)
    xyz, kind = rng.uniform(0, 4, (40000, 3)), rng.integers(0, 2, 40000)
    keep = clearance.few_per_cell(xyz, kind)
    assert len(keep) < 0.95 * len(xyz)
    cell = np.column_stack([kind, np.floor(xyz / 0.25)])
    before, after = (np.unique(cell[i], axis=0, return_counts=True) for i in (slice(None), keep))
    assert (before[0] == after[0]).all() and (np.minimum(before[1], 5) == after[1]).all()


def test_strands_in_blocks(monkeypatch):
    """Cut into blocks of any size, the same points hang together."""
    wire = trace.thin(scenes_module.scenes()["three_phases"].points(14), trace.THIN)[0]
    axis, votes, spread, rival = trace.directions(wire, 3.0, 0.12)
    labels = []
    for size in (10 ** 9, 5000, 700):
        monkeypatch.setattr(trace, "BLOCK_POINTS", size)
        labels.append(trace.strands(wire, axis, votes > 3, 3.0, 0.12))
    for other in labels[1:]:
        pairs = np.unique(np.column_stack([labels[0], other]), axis=0)
        assert len(pairs) == len(np.unique(labels[0])) == len(np.unique(other))


def test_a_result_of_a_newer_version_or_damaged(tmp_path):
    _, state, _, paths, work = measure(tmp_path, plain())
    job, _ = job_of(tmp_path, paths, near_points=False, review=str(work))
    (work / worker.STATE).write_text(json.dumps(dict(state, version=worker.STATE_VERSION + 1)), encoding="utf-8")
    with pytest.raises(worker.Refused, match="newer version"):
        worker.run(job)
    for name, content in ((worker.STATE, b'{"version": 1'), (worker.STATE, b"{}")):
        (work / name).write_bytes(content)
        with pytest.raises(worker.Refused, match="damaged"):
            worker.run(job)
    (work / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    (work / worker.POINTS).write_bytes((work / worker.POINTS).read_bytes()[:5000])
    with pytest.raises(worker.Refused, match="damaged"):
        worker.run(job)


def test_a_rejected_conductor_leaves_its_points(tmp_path):
    """Rejected, and drawn again: the points go to the one that counts."""
    _, state, _, paths, work = measure(tmp_path, plain())
    k = 1
    count = state["conductors"][k]["points"]
    again = dict(state["conductors"][k], name="again", status="approved", fit="drawn")
    state["conductors"][k]["status"] = "rejected"
    state["conductors"].append(again)
    (work / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    job, after = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    found = results(after)
    assert found["conductors"][k]["points"] == 0 and found["conductors"][-1]["points"] > 0.98 * count
    assert found["spans"][0]["status"] == "measured"
    # Alone and rejected, its points are its own: they are not said to lack a conductor.
    state["conductors"].pop()
    (work / worker.STATE).write_text(json.dumps(state), encoding="utf-8")
    job, after = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    found = results(after)
    assert found["conductors"][k]["points"] > 0.98 * count and not any("%" in r for r in found["spans"][0]["reasons"])


def test_near_points_in_the_unit_of_the_tables(tmp_path):
    laspy = pytest.importorskip("laspy")
    _, paths = survey(tmp_path)
    most = []
    for unit in ("m", "ft"):
        job, work = job_of(tmp_path, paths, table_unit=unit)
        worker.run(job)
        las = laspy.read(str(work / worker.NEAR_POINTS))
        most.append(float(las["conductor_distance"].max()))
        text = {d.name: d.description for d in las.point_format.extra_dimensions}
        assert text["conductor_distance"] == f"distance to the conductor ({unit})"
    assert most[1] == pytest.approx(most[0] / 0.3048, rel=1e-3)


def test_modules_are_loaded_by_path():
    spec = importlib.util.spec_from_file_location("alone", str(ROOT / "tools" / "powerline_worker.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.STATE == worker.STATE
