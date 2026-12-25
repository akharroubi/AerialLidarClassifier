"""Small inputs and wrong paths the tools must survive.

- 3D buildings: footprints that hold no roof or ground cell give "height
  unknown", never an IndexError (tools/buildings3d.py).
- Coverage audit run by hand: an output path that is one of its inputs is
  refused before anything is read or removed
  (tools/footprint_tools/coverage_audit.py).
- Validation of footprints against a reference: distances are metres and
  areas square metres whatever the unit of the coordinates
  (tools/footprints/validate.py).

Run with the Python of the tools environment (numpy, shapely, geopandas, laspy):
    python -m pytest tests/test_tools_safety.py
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
try:
    import geopandas as gpd
    import laspy
    from shapely import affinity
    from shapely.geometry import Polygon, box
except ImportError:
    # The plugin's own environment has none of these: the release runner runs
    # this file with the Python of the tools environment (step "tools tests").
    if "pytest" in sys.modules:
        import pytest
        pytest.skip("needs the tools environment (geopandas, shapely)", allow_module_level=True)
    raise
import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "footprint_tools"))

from footprints.validate import validate  # noqa: E402


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


buildings3d = _module("alc_buildings3d_for_tests", TOOLS / "buildings3d.py")
coverage_audit = _module("alc_coverage_audit_for_tests",
                         TOOLS / "footprint_tools" / "coverage_audit.py")


# ---------------------------------------------------------------- 3D buildings
COURTYARD = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (8, 2), (8, 8), (2, 8)]])


def _tiny_cloud(folder, code):
    """Four points at 10 m in the courtyard of COURTYARD, all of class ``code``."""
    data = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
    data.x = np.array([3.1, 4.1, 5.1, 6.1])
    data.y = np.array([3.1, 4.1, 5.1, 6.1])
    data.z = np.full(4, 10.0)
    data.classification = np.full(4, code, dtype=np.uint8)
    path = Path(folder) / "tiny.las"
    data.write(str(path))
    return path


def test_roof_cells_in_no_footprint_give_an_unknown_height(tmp_path):
    cloud = _tiny_cloud(tmp_path, 6)
    assert buildings3d.roof_fallback_heights(cloud, [COURTYARD], 6, 2) == [None]


def test_no_roof_or_ground_point_gives_an_unknown_height(tmp_path):
    cloud = _tiny_cloud(tmp_path, 1)
    assert buildings3d.roof_fallback_heights(cloud, [COURTYARD], 6, 2) == [None]


def test_a_footprint_with_roof_cells_keeps_its_height_next_to_one_without(tmp_path):
    cloud = _tiny_cloud(tmp_path, 6)
    heights = buildings3d.roof_fallback_heights(cloud, [COURTYARD, box(3, 3, 4, 4)], 6, 2)
    assert heights == [None, 10.0]


# -------------------------------------------------------------- coverage audit
CONTENT = b"input must remain unchanged"


def _refused(folder, out, out_bundle=None):
    cloud, bundle = Path(folder) / "source.las", Path(folder) / "bundle.gpkg"
    for path in (cloud, bundle):
        if not path.exists():
            path.write_bytes(CONTENT)
    arguments = argparse.Namespace(
        bundle=str(bundle), points=[str(cloud)], clouds=None, scheme="asprs", out=str(out),
        out_bundle=str(out_bundle) if out_bundle else None, min_cells=None, min_pts=None)
    with pytest.raises(SystemExit) as stopped:
        coverage_audit.main_bundle(arguments)
    assert "REFUSED" in str(stopped.value)
    for path in (cloud, bundle):
        assert path.read_bytes() == CONTENT


def test_the_audit_refuses_to_write_its_patches_over_the_point_cloud(tmp_path):
    _refused(tmp_path, tmp_path / "source.las")


def test_the_audit_refuses_to_write_its_bundle_over_the_point_cloud(tmp_path):
    _refused(tmp_path, tmp_path / "patch.gpkg", tmp_path / "source.las")


def test_the_audit_refuses_an_output_that_is_its_input_bundle(tmp_path):
    _refused(tmp_path, tmp_path / "bundle.gpkg")
    _refused(tmp_path, tmp_path / "patch.gpkg", tmp_path / "bundle.gpkg")


def test_the_audit_refuses_one_file_for_its_two_outputs(tmp_path):
    _refused(tmp_path, tmp_path / "new.gpkg", tmp_path / "new.gpkg")


def test_the_audit_sees_a_hard_link_to_its_input(tmp_path):
    (tmp_path / "source.las").write_bytes(CONTENT)
    try:
        os.link(tmp_path / "source.las", tmp_path / "alias.gpkg")
    except OSError:
        pytest.skip("this file system has no hard links")
    _refused(tmp_path, tmp_path / "alias.gpkg")


# ------------------------------------------------------------------ validation
US_FOOT = 1200 / 3937


def _frame(shapes, feet=False, crs=True):
    if feet:
        shapes = [affinity.scale(s, xfact=1 / US_FOOT, yfact=1 / US_FOOT, origin=(0, 0))
                  for s in shapes]
    code = None if crs is None else ("EPSG:2263" if feet else "EPSG:32631")
    return gpd.GeoDataFrame(geometry=shapes, crs=code)


def test_the_same_scene_in_us_survey_feet_gives_the_same_measures():
    reference = [box(0, 0, 10, 10)]
    predicted = [affinity.translate(reference[0], xoff=0.4)]
    metres = validate(_frame(predicted), _frame(reference), buffer_search=False)
    in_feet = _frame(predicted, feet=True)
    before = list(in_feet.geometry.to_wkb())
    feet = validate(in_feet, _frame(reference, feet=True), buffer_search=False)
    assert metres["pairs"]["hd95"]["median"] == pytest.approx(0.4, abs=1e-6)
    for field in ("hd95", "bf1_0.50", "biou_05", "polis", "iou"):
        assert feet["pairs"][field]["median"] == pytest.approx(
            metres["pairs"][field]["median"], abs=1e-9), field
    assert list(in_feet.geometry.to_wkb()) == before          # the caller's layer is not changed


def test_the_smallest_object_is_in_square_metres_in_feet_too():
    for feet in (False, True):
        small = _frame([box(0, 0, 1, 1)], feet)
        assert validate(small, small, buffer_search=False)["n_pred"] == 0


def test_the_evaluation_area_is_in_the_units_of_the_layers():
    reference = [box(10, 10, 20, 20), box(40, 10, 50, 20)]
    for feet in (False, True):
        layer = _frame(reference, feet)
        core = box(0, 0, 30, 30)
        if feet:
            core = affinity.scale(core, xfact=1 / US_FOOT, yfact=1 / US_FOOT, origin=(0, 0))
        assert validate(layer, layer, eval_area=core, buffer_search=False)["n_pred"] == 1


def test_degrees_and_two_different_crs_are_refused():
    metres = _frame([box(0, 0, 10, 10)])
    for code in ("EPSG:4326", "EPSG:2263"):
        other = gpd.GeoDataFrame(geometry=list(metres.geometry), crs=code)
        with pytest.raises(ValueError):
            validate(metres, other, buffer_search=False)
    degrees = metres.set_crs("EPSG:4326", allow_override=True)
    with pytest.raises(ValueError):
        validate(degrees, degrees, buffer_search=False)


def test_layers_without_crs_are_measured_as_metres_and_it_is_said():
    reference = [box(0, 0, 10, 10)]
    predicted = [affinity.translate(reference[0], xoff=0.4)]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        result = validate(_frame(predicted, crs=None), _frame(reference, crs=None),
                          buffer_search=False)
    assert result["pairs"]["hd95"]["median"] == pytest.approx(0.4, abs=1e-6)
    assert any("taken as metres" in str(w.message) for w in said)

# ------------------------------------------------- Building footprints: copies
def test_a_copied_layer_keeps_whole_numbers_too_large_for_a_float(tmp_path):
    """A layer of the delivery that the post-processing copies as it is, with
    a 64-bit whole-number column that has an empty value: read as floats, the
    numbers above 2**53 were rounded, and the check of the copy read them the
    same way and accepted it."""
    import sqlite3

    import pandas as pd
    import _bundle as bundle

    source, copy = tmp_path / "source_delivery.gpkg", tmp_path / "copy.gpkg"
    numbers = [9007199254740993, None, 9007199254740995, 123]
    for layer in ("roof_outline", "wall_footprint"):
        gpd.GeoDataFrame({"n_pts_roof": [10]}, geometry=[box(0, 0, 1, 1)],
                         crs="EPSG:28992").to_file(source, layer=layer, driver="GPKG")
    gpd.GeoDataFrame({"parcel_id": pd.array(numbers, dtype="Int64")},
                     geometry=[box(i, 0, i + 1, 1) for i in range(4)],
                     crs="EPSG:28992").to_file(source, layer="my_notes", driver="GPKG")
    copied = bundle.copy_other_layers(source, copy, ())
    assert "my_notes" in copied
    connection = sqlite3.connect(copy)
    try:
        stored = [row[0] for row in connection.execute(
            "select parcel_id from my_notes order by fid")]
    finally:
        connection.close()
    assert stored == numbers
    bundle.verify_bundle(source, copy, {}, copied=["my_notes"])


def test_a_folder_of_data_is_never_a_part_of_the_program(tmp_path):
    """The engine of Building footprints, started in a folder that holds files
    named like Python modules (sent by somebody): none of them runs."""
    import subprocess
    folder = tmp_path / "block_footprints"
    (folder / "footprints").mkdir(parents=True)
    for name in ("json.py", "laspy.py", "numpy.py", "argparse.py", "footprints/__init__.py"):
        (folder / name).write_text("raise SystemExit('planted ' + __file__)\n", encoding="utf-8")
    tools = Path(__file__).resolve().parents[1] / "tools"
    done = subprocess.run([sys.executable, str(tools / "run_footprints.py"), "synth", str(tmp_path / "scene")], cwd=str(folder),
                          env=dict(os.environ, PYTHONPATH=str(tools)), capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "planted" not in done.stdout + done.stderr, done.stderr[-800:]
    assert any((tmp_path / "scene").iterdir())
    # Started as a module, Python takes the ones of the working folder: that is why it is a file.
    planted = subprocess.run([sys.executable, "-m", "footprints.cli", "synth", str(tmp_path / "other")], cwd=str(folder),
                             env=dict(os.environ, PYTHONPATH=str(tools)), capture_output=True, text=True, timeout=300)
    assert planted.returncode != 0 and "planted" in planted.stderr
