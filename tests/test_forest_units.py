"""Units the Forest inventory tool measures in, for the CRS cases the forest
engine's own reader gets wrong without pyproj (the plugin's environment has
no pyproj): a third axis in metres under feet, the Esri spelling of a
vertical CRS, a vertical axis pointing down (depth), a projected CRS named
by its code alone. The worker reads them with the plugin's reader
(utils/las_units.py) and gives them to the engine.

The worker and the engine run here as they run beside QGIS: no QGIS, no
model. The WKT texts in forest_units_wkt.json were written by pyproj 3.7.2
(EPSG:2277 Texas Central in US survey feet, EPSG:5703 NAVD88 height in
metres, EPSG:32632 UTM 32N, EPSG:5715 MSL depth in metres).
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

laspy = pytest.importorskip("laspy")

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))
import crs_fixtures as fixtures  # noqa: E402

US_FOOT = 1200 / 3937
WKT = json.loads((TESTS / "forest_units_wkt.json").read_text(encoding="utf-8"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


worker = _load("alc_forest_worker_units", ROOT / "tools" / "forest_worker.py")
sys.path.insert(0, str(ROOT / "forest_engine" / "plugin_ready"))
crs_units = _load("crs_units", ROOT / "forest_engine" / "plugin_ready" / "crs_units.py")
# As in the plugin's environment: the engine reads WKT without pyproj.
crs_units._pyproj = lambda: None


@pytest.fixture
def said(monkeypatch):
    messages = []
    monkeypatch.setattr(worker, "emit", lambda **message: messages.append(message))
    return messages


def _with_wkt(text):
    return fixtures.legacy_cloud(laspy, wkt=text, wkt_bit=True, point_format=6, version="1.4")


def _resolve(las, job=None):
    # Through a file, as the worker reads it (laspy parses the records then).
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cloud.las"
        las.write(str(path))
        read = laspy.read(str(path))
    return worker.resolve_crs(crs_units, read, dict({"epsg": None, "wkt": "", "units": None},
                                                    **(job or {})))


@pytest.mark.parametrize("case", ["projected_3d_mixed", "esri_compound", "compound_wkt1"])
def test_feet_with_heights_in_metres_are_measured_in_their_own_units(case, said):
    crs = _resolve(_with_wkt(WKT[case]))
    assert crs.h_to_m == pytest.approx(US_FOOT, rel=1e-9)
    assert crs.v_to_m == pytest.approx(1.0, rel=1e-12)
    warnings = [m["warning"] for m in said if "warning" in m]
    assert any("vertical 1 m" in text for text in warnings), warnings


def test_a_vertical_axis_pointing_down_gives_heights_pointing_up(said):
    crs = _resolve(_with_wkt(WKT["depth_compound"]))
    assert crs.h_to_m == pytest.approx(1.0)
    assert crs.v_to_m == pytest.approx(-1.0)
    warnings = " ".join(m["warning"] for m in said if "warning" in m)
    assert "points down" in warnings and "negative" in warnings


@pytest.mark.parametrize("code", [4547, 4647, 4486])
def test_a_projected_crs_named_by_its_code_alone_is_not_taken_for_degrees(code, said):
    las = fixtures.legacy_cloud(laspy, keys=[(1024, 1), (1025, 1), (3072, code)])
    # The units QGIS reads for these codes (all three are in metres).
    crs = _resolve(las, {"epsg_units": {str(code): [1.0, False]}})
    assert crs.h_to_m == pytest.approx(1.0) and crs.v_to_m == pytest.approx(1.0)
    assert crs.epsg == code


def test_a_geographic_crs_is_still_refused(said):
    las = fixtures.legacy_cloud(laspy, keys=[(1024, 2), (1025, 1), (2048, 4326)])
    with pytest.raises(worker.WorkerError, match="geographic coordinates"):
        _resolve(las, {"epsg_units": {"4326": [None, False]}})


def test_feet_in_the_file_and_units_set_by_hand_to_metres_are_said(said):
    las = fixtures.legacy_cloud(laspy, keys=fixtures.NEW_YORK_FTUS)
    crs = _resolve(las, {"units": "m", "units_label": "metres",
                         "epsg_units": {"2263": [US_FOOT, False]}})
    assert crs.h_to_m == 1.0
    warnings = " ".join(m["warning"] for m in said if "warning" in m)
    assert "set by hand (metres)" in warnings and "US survey foot" in warnings


def test_a_file_without_crs_is_still_taken_as_metres_with_a_warning(said):
    crs = _resolve(fixtures.legacy_cloud(laspy))
    assert (crs.h_to_m, crs.v_to_m) == (1.0, 1.0)
    assert any("no coordinate reference system" in m.get("warning", "") for m in said)
