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

conductor, trace, network, clearance = worker.modules()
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
    lower = clearance.Lines([line], drawn, sag=2.0).nearest(np.array([below, beside]), 20.0)[0]
    assert plain[0] == pytest.approx(6.0, abs=0.01) and lower[0] == pytest.approx(4.0, abs=0.02)
    blown = clearance.Lines([line], drawn, swing=20.0).nearest(np.array([below, beside]), 20.0)[0]
    assert blown[1] < plain[1] - 1.0 and blown[0] <= plain[0] + 1e-6


def test_ground_follows_a_slope_and_stops():
    x, y = np.meshgrid(np.arange(0, 50.0, 0.7), np.arange(0, 50.0, 0.7))
    ground = clearance.Ground()
    ground.add(np.column_stack([x.ravel(), y.ravel(), 0.3 * x.ravel()]))
    ground.finish()
    at = ground.at(np.array([10.2, 30.0, 200.0]), np.array([10.0, 44.0, 10.0]))
    assert at[0] == pytest.approx(3.06, abs=0.15) and at[1] == pytest.approx(9.0, abs=0.15)
    assert np.isnan(at[2])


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
    assert np.array_equal(found[0][0], found[1][0]) and np.allclose(found[0][1], found[1][1])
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
    found = clearance.tree_tops(np.array([tall, short]), ground, curves, 45.0, 0.0)
    assert len(found) == 1 and found[0]["over"] == pytest.approx(0.5, abs=0.1)
    found = clearance.tree_tops(np.array([[50.0, 10.0, away - 1.0]]), ground, curves, 45.0, 2.0)
    assert len(found) == 1 and found[0]["over"] == pytest.approx(1.0, abs=0.1)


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
    state = {"spans": [{"line": "L1", "supports": [k, k + 1]} for k in range(4)]
             + [{"line": "L1", "supports": [4, -1]}, {"line": "L2", "supports": [1, 7]}]}
    assert worker.missing_conductors(state, {0: 3, 1: 2, 2: 3, 3: 3, 4: 1, 5: 1}) == {1: (2, 3)}
    assert worker.missing_conductors(state, {0: 3, 1: 3, 2: 3, 3: 3}) == {}
    assert worker.missing_conductors(state, {0: 3, 1: 2, 2: 4, 3: 4}) == {}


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


def test_a_span_without_ground_is_not_assessed(tmp_path):
    _, paths = survey(tmp_path)
    job, work = job_of(tmp_path, paths, classes={"wire": [14], "pole": [15], "ground": [9], "vegetation": [5]})
    result = worker.run(job)
    state = results(work)
    assert result["no_ground"] and {s["status"] for s in state["spans"]} == {"not assessed"}


def test_modules_are_loaded_by_path():
    spec = importlib.util.spec_from_file_location("alone", str(ROOT / "tools" / "powerline_worker.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.STATE == worker.STATE
