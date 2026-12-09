"""The point filter of "Process only the points inside the plot boundary".

``tools/forest_worker.points_inside`` decides which points of the file the
Forest inventory tool processes. The engine decides with its own function
which stems belong to the plot. Both must give one answer at one place,
on the boundary itself too: otherwise a stem kept by one rule could stand
in points dropped by the other.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


worker = _module("alc_forest_worker_for_tests", ROOT / "tools" / "forest_worker.py")
products = _module("alc_forest_products_for_tests",
                   ROOT / "forest_engine" / "plugin_ready" / "forest_products.py")


def _rings(rng, count):
    for trial in range(count):
        corners = int(rng.integers(3, 40))
        angle = np.sort(rng.uniform(0, 2 * np.pi, corners))
        radius = rng.uniform(5, 30, corners)                     # star shapes, most of them concave
        ring = np.round(np.c_[100 + radius * np.cos(angle), 200 + radius * np.sin(angle)], 3)
        if trial % 3 == 0:
            ring = np.vstack([ring, ring[:1]])                   # closed ring, as QGIS gives it
        yield ring


def test_the_point_filter_gives_the_answer_of_the_engine_everywhere():
    rng = np.random.default_rng(3)
    for ring in _rings(rng, 40):
        x = np.round(rng.uniform(60, 140, 20000), 3)             # millimetres, as in a LAS file
        y = np.round(rng.uniform(160, 240, 20000), 3)
        # Points on the corners and along the sides of the ring as well.
        along = rng.uniform(0, 1, (len(ring), 25))
        following = np.roll(ring, -1, axis=0)
        on_x = (ring[:, :1] + along * (following[:, :1] - ring[:, :1])).ravel()
        on_y = (ring[:, 1:] + along * (following[:, 1:] - ring[:, 1:])).ravel()
        x = np.concatenate([x, ring[:, 0], on_x])
        y = np.concatenate([y, ring[:, 1], on_y])
        expected = products.inside(ring, x, y)
        assert expected.any() and not expected.all()
        for block in (len(x) + 1, 7000, 1):
            if block == 1 and len(x) > 2000:
                answer = worker.points_inside(np, ring, x[-2000:], y[-2000:], block=block)
                assert np.array_equal(answer, expected[-2000:])
            else:
                assert np.array_equal(worker.points_inside(np, ring, x, y, block=block), expected)


def test_a_rectangle_keeps_its_west_and_south_sides_and_nothing_far_away():
    box = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], dtype=float)
    x = np.array([5.0, -1.0, 11.0, 5.0, 0.0, 10.0, 5.0, 5.0, 1e6])
    y = np.array([5.0, 5.0, 5.0, 11.0, 5.0, 5.0, 0.0, 10.0, 5.0])
    answer = worker.points_inside(np, box, x, y).tolist()
    assert answer == [True, False, False, False, True, False, True, False, False]
    assert answer == products.inside(box, x, y).tolist()
    assert worker.points_inside(np, box, x[:0], y[:0]).tolist() == []
    # float32 coordinates and integer rings are read as they are
    assert worker.points_inside(np, box.astype(int), x.astype(np.float32),
                                y.astype(np.float32)).tolist() == answer
