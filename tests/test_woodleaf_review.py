"""Wood and leaf worker: the findings of the review of c06a801, checked here.

WL02: a file whose CRS is an EPSG code alone (GeoTIFF keys, no unit key) was
read as metres by the worker, which has no QGIS: QGIS now reads the units of
the code and gives them to the worker, and a declared CRS whose units no one
can read is refused with the way out instead of being taken as metres.
WL03: a file whose last record is cut was accepted; its layout is now checked
before it is read. WL04: the CRS of an older file could not be written as WKT
in its LAS 1.4 output by the worker (no GDAL, no QGIS): QGIS converts it and
gives it to the worker.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

laspy = pytest.importorskip("laspy")

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))
import crs_fixtures as fixtures  # noqa: E402


def _worker():
    spec = importlib.util.spec_from_file_location("alc_woodleaf_worker_review",
                                                  ROOT / "tools" / "woodleaf_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = _worker()
safety = worker.load_module("alc_output_safety", ROOT / "utils" / "output_safety.py")
units_module = worker.load_module("alc_las_units", ROOT / "utils" / "las_units.py")
US_FOOT = 1200 / 3937
EPSG_ONLY_FTUS = [(1024, 1), (1025, 1), (3072, 2263)]     # no unit key 3076


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    said = []
    monkeypatch.setattr(worker, "emit", lambda **message: said.append(message))
    yield said
    units_module.use_epsg_units({})
    safety._GIVEN_WKT.clear()


def _written(tmp_path, cloud, name="cloud.las"):
    path = tmp_path / name
    cloud.write(str(path))
    return laspy.read(str(path)), path


def test_epsg_only_feet_are_read_with_the_units_qgis_gives(tmp_path):
    las, path = _written(tmp_path, fixtures.legacy_cloud(laspy, EPSG_ONLY_FTUS))
    found = worker.crs_records(path, safety)
    assert found["epsg_codes"] == [2263]
    units = worker.resolve_units(las, {"epsg_units": {"2263": [US_FOOT, False]}})
    assert units.detected and abs(units.xy_to_m - US_FOOT) < 1e-15
    assert abs(units.z_to_m - US_FOOT) < 1e-15


def test_a_declared_crs_without_readable_units_is_refused_not_taken_as_metres(tmp_path):
    las, _path = _written(tmp_path, fixtures.legacy_cloud(laspy, EPSG_ONLY_FTUS))
    with pytest.raises(worker.WorkerError, match="Units of the point cloud"):
        worker.resolve_units(las, {})
    # Units set by hand are the way out.
    units = worker.resolve_units(las, {"units": "us_foot"})
    assert abs(units.xy_to_m - US_FOOT) < 1e-15


def test_a_file_without_crs_is_still_read_as_metres_with_a_warning(tmp_path, _quiet):
    las, _path = _written(tmp_path, fixtures.legacy_cloud(laspy))
    units = worker.resolve_units(las, {})
    assert units.xy_to_m == 1.0
    assert any("metres assumed" in str(message.get("warning", "")) for message in _quiet)


def _las14_with_evlr(tmp_path):
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.01, 0.01, 0.01]
    cloud = laspy.LasData(header)
    cloud.points = laspy.ScaleAwarePointRecord.zeros(6, header=header)
    from laspy.vlrs.vlrlist import VLRList
    cloud.evlrs = VLRList([laspy.VLR(user_id="Survey", record_id=9,
                                     description="after the points", record_data=b"x" * 40)])
    path = tmp_path / "evlr.las"
    cloud.write(str(path))
    return path


def test_a_file_whose_last_record_is_cut_is_said_and_its_points_kept(tmp_path):
    path = _las14_with_evlr(tmp_path)
    assert safety.validate_metadata_layout(path) == []     # the complete file passes
    data = path.read_bytes()
    cut = tmp_path / "cut.las"
    cut.write_bytes(data[:-5])
    # Strict: refused. As the tool reads it: the cut record after the points is reported.
    with pytest.raises(safety.TruncatedFileError):
        safety.validate_metadata_layout(cut)
    assert safety.validate_metadata_layout(cut, after_points="report") == [
        "an EVLR payload is incomplete"]
    # A file cut before its points is refused in every case.
    header_cut = tmp_path / "header_cut.las"
    header_cut.write_bytes(data[:200])
    with pytest.raises(safety.TruncatedFileError):
        safety.validate_metadata_layout(header_cut, after_points="report")
    with pytest.raises(safety.TruncatedFileError):
        worker.probe({"input": str(header_cut)})


def test_the_crs_of_an_older_file_is_written_as_the_wkt_qgis_converted(tmp_path, _quiet):
    las, path = _written(tmp_path, fixtures.legacy_cloud(laspy, fixtures.NEW_YORK_FTUS))
    payloads = worker.crs_records(path, safety)["projection"]
    # What the algorithm sends back after converting the records in QGIS.
    key = safety._records_key(safety._payload_records(payloads), payloads["wkt_first"])
    answer = {"key": key, "wkt": fixtures.WKT2_FTUS_GRID_METRE_HEIGHTS}
    assert safety.use_promoted_wkt(answer) == ""
    assert safety.promoted_crs_wkt(las.header) == fixtures.WKT2_FTUS_GRID_METRE_HEIGHTS
    upgraded = safety.upgrade_header_preserving_fields(las.header, laspy)
    assert upgraded.global_encoding.wkt
    assert fixtures.projection_ids(upgraded) == [fixtures.WKT]


def test_a_conversion_qgis_could_not_do_is_said_with_its_reason(tmp_path):
    las, path = _written(tmp_path, fixtures.legacy_cloud(laspy, fixtures.UNKNOWN_PROJECTED))
    payloads = worker.crs_records(path, safety)["projection"]
    key = safety._records_key(safety._payload_records(payloads), payloads["wkt_first"])
    reason = safety.use_promoted_wkt({"key": key, "error": "QGIS does not know EPSG:1000"})
    assert reason == "QGIS does not know EPSG:1000"
    with pytest.raises(safety.CrsConversionError):
        safety.promoted_crs_wkt(las.header)
