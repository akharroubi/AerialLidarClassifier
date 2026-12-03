"""The CRS of an output promoted to LAS 1.4 (utils/output_safety.py).

A legacy LAS (1.0 to 1.3, point formats 0 to 5) that receives a class code
above 31 is written as LAS 1.4 with point format 6 to 10. LAS 1.4 requires
the CRS of these formats as a WKT record with the WKT bit set; PDAL (and
QGIS) reads nothing else there. Versions 1.2 to 1.3.5 kept the GeoTIFF
records of the source: the classified file opened without a CRS in QGIS.

These tests cover what needs no CRS library: which record counts, how the
GeoTIFF records are handed to GDAL, what the promoted header carries, and
what happens when the CRS cannot be converted (as here, where neither GDAL
nor QGIS is importable): nothing is refused, the records of the source are
kept as they are, and a warning for the user is prepared before the run. The conversion itself, and the reading of the
outputs by PDAL inside QGIS 3 and 4, is in qgis_promotion_crs_checks.py.

Run with the plugin venv Python (numpy, laspy)::

    ~/.qgis_aerial_lidar_classifier/venv_py3.12/Scripts/python.exe -m pytest tests/test_promotion_crs.py

No QGIS, no GPU, no network.
"""

import struct
import sys
import types
from pathlib import Path

import laspy
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crs_fixtures as fixtures  # noqa: E402
from _load import load_plugin_module  # noqa: E402

safety = load_plugin_module("utils.output_safety")

UTM31N_WKT = (
    'PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
    'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",3],'
    'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
    'PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
    'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32631"]]'
)
FTUS_WKT = (
    'PROJCS["NAD83 / New York Long Island (ftUS)",GEOGCS["NAD83",'
    'DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["false_easting",984250],'
    'UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],'
    'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","2263"]]'
)
FTUS_WKT_METRE_HEIGHTS = (
    'COMPD_CS["NAD83 / New York Long Island (ftUS) + unknown",' + FTUS_WKT
    + ',VERT_CS["",VERT_DATUM["unknown",2005],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
    'AXIS["Up",UP]]]'
)


def _mapping(*codes):
    return {index + 1: types.SimpleNamespace(asprs_code=code) for index, code in enumerate(codes)}


def _converter(monkeypatch, text, traits=("projected",), seen=None):
    """Stand in for GDAL: every conversion returns ``text`` with ``traits``."""
    def convert(directory, doubles, ascii_params, local_unit=None):
        if seen is not None:
            seen.append((directory, doubles, ascii_params, local_unit))
        return (text, frozenset(traits)) if text is not None else (None, frozenset())
    monkeypatch.setattr(safety, "_wkt_from_geotiff_gdal", convert)


# --- the GeoTIFF records handed to GDAL ---------------------------------------

def _tiff_tags(data):
    assert data[:4] == b"II*\x00"
    offset = struct.unpack_from("<I", data, 4)[0]
    count = struct.unpack_from("<H", data, offset)[0]
    width = {2: 1, 3: 2, 4: 4, 12: 8}
    tags = {}
    for index in range(count):
        tag, kind, items, field = struct.unpack_from("<HHI4s", data, offset + 2 + 12 * index)
        size = items * width[kind]
        tags[tag] = (kind, field[:size] if size <= 4
                     else data[struct.unpack("<I", field)[0]:struct.unpack("<I", field)[0] + size])
    assert list(tags) == sorted(tags)                      # TIFF wants ascending tags
    assert struct.unpack_from("<I", data, offset + 2 + 12 * count)[0] == 0
    return tags


def test_geotiff_records_become_the_geokey_tags_of_a_one_pixel_tiff():
    directory = fixtures.geokey_directory(fixtures.CUSTOM_TM)
    data = safety._geotiff_with_keys(directory, fixtures.CUSTOM_TM_DOUBLES, fixtures.CUSTOM_TM_ASCII)
    tags = _tiff_tags(data)
    assert tags[34735] == (3, directory)
    assert tags[34736] == (12, fixtures.CUSTOM_TM_DOUBLES)
    assert tags[34737] == (2, fixtures.CUSTOM_TM_ASCII + b"\x00")
    assert tags[256][1] == tags[257][1] == struct.pack("<H", 1)            # one pixel
    pixel = struct.unpack("<I", tags[273][1])[0]
    assert 0 < pixel < len(data)
    # Keys only: the two optional records are left out.
    plain = _tiff_tags(safety._geotiff_with_keys(fixtures.geokey_directory(fixtures.UTM31N), b"", b""))
    assert 34736 not in plain and 34737 not in plain


def test_directory_that_declares_more_keys_than_it_holds_is_cut_to_what_it_holds():
    directory = fixtures.geokey_directory(fixtures.UTM31N)
    lying = directory[:6] + struct.pack("<H", 40) + directory[8:]
    assert len(safety._geokey_entries(lying)) == len(fixtures.UTM31N)
    tags = _tiff_tags(safety._geotiff_with_keys(lying, b"", b""))
    assert tags[34735][1] == directory
    assert safety._geokey_entries(b"") == [] and safety._geokey_entries(b"\x01\x00") == []


# --- which record gives the CRS ----------------------------------------------

def test_header_without_crs_has_nothing_to_convert():
    header = fixtures.legacy_cloud(laspy).header
    assert safety.promoted_crs_wkt(header) is None
    # Keys that declare no CRS (raster type only) are not a CRS either.
    header = fixtures.legacy_cloud(laspy, fixtures.NO_CRS_KEYS).header
    seen = []
    with pytest.MonkeyPatch.context() as patch:
        _converter(patch, None, seen=seen)
        assert safety.promoted_crs_wkt(header) is None
        assert len(seen) == 1
        # An empty directory, or one cut short, is not even handed to GDAL.
        for keys in ([], None):
            header = fixtures.legacy_cloud(laspy, fixtures.NO_CRS_KEYS if keys is None else keys).header
            if keys is None:
                record = [v for v in header.vlrs if v.record_id == fixtures.DIRECTORY][0]
                record.record_data = record.record_data[:5]
            assert safety.promoted_crs_wkt(header) is None
        assert len(seen) == 1


def test_geotiff_records_count_when_the_wkt_bit_is_clear(monkeypatch):
    seen = []
    _converter(monkeypatch, UTM31N_WKT, seen=seen)
    header = fixtures.legacy_cloud(laspy, fixtures.CUSTOM_TM, fixtures.CUSTOM_TM_DOUBLES,
                                   fixtures.CUSTOM_TM_ASCII, wkt=FTUS_WKT).header
    assert safety.promoted_crs_wkt(header) == UTM31N_WKT
    directory, doubles, ascii_params, local_unit = seen[0]
    assert directory == fixtures.geokey_directory(fixtures.CUSTOM_TM)
    assert doubles == fixtures.CUSTOM_TM_DOUBLES and ascii_params == fixtures.CUSTOM_TM_ASCII
    assert local_unit == ("metre", 1.0)                 # the unit the keys state


def test_wkt_record_counts_when_its_bit_is_set_or_it_is_alone(monkeypatch):
    seen = []
    _converter(monkeypatch, UTM31N_WKT, seen=seen)
    both = fixtures.legacy_cloud(laspy, fixtures.UTM31N, wkt=FTUS_WKT, wkt_bit=True, version="1.4").header
    assert safety.promoted_crs_wkt(both) == FTUS_WKT
    alone = fixtures.legacy_cloud(laspy, wkt=FTUS_WKT).header
    assert safety.promoted_crs_wkt(alone) == FTUS_WKT
    assert seen == []


# --- a result that is not what the keys declare is refused --------------------

@pytest.mark.parametrize("keys,described", [
    (fixtures.UTM31N, False),
    (fixtures.UTM31N_VERTICAL_UNIT, True),             # a vertical unit
    (fixtures.NEW_YORK_FTUS_METRE_HEIGHTS, True),      # heights in another unit than the grid
    (fixtures.UTM31N_NAVD88, True),                    # a vertical CRS
    (fixtures.UTM31N + [(4097, fixtures.ASCII, 9, 0)], True),   # a vertical citation
    (fixtures.UTM31N + [(4098, 5103)], True),          # a vertical datum
])
def test_heights_described_by_the_keys_must_be_in_the_result(monkeypatch, keys, described):
    grid = FTUS_WKT if keys is fixtures.NEW_YORK_FTUS_METRE_HEIGHTS else UTM31N_WKT
    with_heights = (FTUS_WKT_METRE_HEIGHTS if keys is fixtures.NEW_YORK_FTUS_METRE_HEIGHTS
                    else 'COMPD_CS["UTM + heights",' + UTM31N_WKT
                    + ',VERT_CS["heights",VERT_DATUM["unknown",2005],UNIT["metre",1],AXIS["Up",UP]]]')
    header = fixtures.legacy_cloud(laspy, keys, ascii_params=b"My datum|").header
    _converter(monkeypatch, grid)                       # the horizontal CRS alone
    if described:
        with pytest.raises(safety.CrsConversionError, match="heights"):
            safety.promoted_crs_wkt(header)
        _converter(monkeypatch, with_heights, traits=("projected", "compound"))
        assert safety.promoted_crs_wkt(header) == with_heights
    else:
        assert safety.promoted_crs_wkt(header) == grid


def test_units_of_the_wkt_must_be_those_of_the_keys(monkeypatch):
    # A conversion that changes the unit (here metres for US survey feet)
    # would change every distance the next reader computes: refused.
    _converter(monkeypatch, UTM31N_WKT)
    header = fixtures.legacy_cloud(laspy, fixtures.NEW_YORK_FTUS).header
    with pytest.raises(safety.CrsConversionError, match="units"):
        safety.promoted_crs_wkt(header)
    _converter(monkeypatch, FTUS_WKT)
    assert safety.promoted_crs_wkt(header) == FTUS_WKT
    # Heights in metres on a grid in feet: both units must come through.
    mixed = fixtures.legacy_cloud(laspy, fixtures.NEW_YORK_FTUS_METRE_HEIGHTS).header
    feet_everywhere = FTUS_WKT_METRE_HEIGHTS.replace('UNIT["metre",1,AUTHORITY["EPSG","9001"]]',
                                                     'UNIT["US survey foot",0.304800609601219]')
    _converter(monkeypatch, feet_everywhere, traits=("projected", "compound"))
    with pytest.raises(safety.CrsConversionError, match="units"):
        safety.promoted_crs_wkt(mixed)
    _converter(monkeypatch, FTUS_WKT_METRE_HEIGHTS, traits=("projected", "compound"))
    assert safety.promoted_crs_wkt(mixed) == FTUS_WKT_METRE_HEIGHTS


def test_another_kind_of_crs_than_the_keys_declare_is_refused(monkeypatch):
    header = fixtures.legacy_cloud(laspy, fixtures.UTM31N).header
    _converter(monkeypatch, 'VERT_CS["heights",VERT_DATUM["unknown",2005],UNIT["metre",1],AXIS["Up",UP]]',
               traits=())
    with pytest.raises(safety.CrsConversionError, match="another kind of CRS"):
        safety.promoted_crs_wkt(header)


def test_local_coordinates_keep_their_unit_and_an_unknown_code_is_refused(monkeypatch):
    local_feet = 'LOCAL_CS["unnamed",UNIT["foot",0.3048],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'
    seen = []
    _converter(monkeypatch, local_feet, traits=("local",), seen=seen)
    header = fixtures.legacy_cloud(laspy, fixtures.LOCAL_FEET).header
    assert safety.promoted_crs_wkt(header) == local_feet
    assert seen[0][3] == ("foot", 0.3048)
    # GDAL also gives local coordinates for a projected CRS code it does not
    # know: that is a declared CRS that could not be read.
    unknown = fixtures.legacy_cloud(laspy, fixtures.UNKNOWN_PROJECTED).header
    with pytest.raises(safety.CrsConversionError, match="not a known EPSG code"):
        safety.promoted_crs_wkt(unknown)


def test_declared_crs_that_gdal_cannot_read_is_refused(monkeypatch):
    _converter(monkeypatch, None)
    header = fixtures.legacy_cloud(laspy, fixtures.UNKNOWN_PROJECTED).header
    with pytest.raises(safety.CrsConversionError, match="GDAL reads no CRS"):
        safety.promoted_crs_wkt(header)


def test_wkt_too_long_for_a_record_is_refused(monkeypatch):
    _converter(monkeypatch, UTM31N_WKT[:-1] + ',EXTENSION["x","' + "y" * 70000 + '"]]')
    header = fixtures.legacy_cloud(laspy, fixtures.UTM31N).header
    with pytest.raises(safety.CrsConversionError, match="does not fit"):
        safety.promoted_crs_wkt(header)


# --- the promoted header -----------------------------------------------------

@pytest.mark.parametrize("point_format,target", [(0, 6), (1, 6), (2, 7), (3, 7)])
def test_promoted_header_carries_the_crs_as_wkt(monkeypatch, tmp_path, point_format, target):
    _converter(monkeypatch, UTM31N_WKT)
    cloud = fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=b"WGS 84 / UTM zone 31N|",
                                  point_format=point_format)
    source = tmp_path / "source.las"
    cloud.write(source)
    cloud = laspy.read(source)
    before = fixtures.other_records(cloud.header)
    header = safety.upgrade_header_preserving_fields(cloud.header, laspy, preserve_legacy_angle=False)
    assert header.point_format.id == target and str(header.version) == "1.4"
    assert header.global_encoding.wkt is True
    assert fixtures.projection_ids(header) == [fixtures.WKT]
    assert fixtures.wkt_of(header) == UTM31N_WKT
    assert fixtures.other_records(header) == before        # unrelated records, byte for byte
    # The source header is not touched.
    assert fixtures.projection_ids(cloud.header) == [fixtures.DIRECTORY, fixtures.ASCII]
    assert cloud.header.global_encoding.wkt is False
    assert "WKT" in safety.promotion_crs_note(cloud.header, header)
    # Written and read back.
    points = safety.convert_points_preserving_fields(cloud.points, header.point_format, header.scales,
                                                     header.offsets, laspy, preserve_legacy_angle=False)
    written = tmp_path / "promoted.las"
    laspy.LasData(header, points).write(written)
    back = laspy.read(written)
    assert back.header.global_encoding.wkt is True
    assert fixtures.projection_ids(back.header) == [fixtures.WKT]
    assert fixtures.wkt_of(back.header) == UTM31N_WKT
    assert fixtures.other_records(back.header) == before
    for name in ("X", "Y", "Z", "intensity", "point_source_id"):
        np.testing.assert_array_equal(back[name], cloud[name])


def test_promoted_header_without_crs_only_gets_the_wkt_bit(tmp_path):
    cloud = fixtures.legacy_cloud(laspy)
    header = safety.upgrade_header_preserving_fields(cloud.header, laspy)
    assert header.point_format.id == 7 and header.global_encoding.wkt is True
    assert fixtures.projection_ids(header) == []
    assert fixtures.other_records(header) == fixtures.other_records(cloud.header)
    assert safety.promotion_crs_note(cloud.header, header) == ""


def _crs_records(header):
    return [(record.record_id, record.description, bytes(record.record_data_bytes()))
            for record in header.vlrs if record.user_id == fixtures.PROJECTION]


def test_geotiff_records_that_declare_no_crs_stay_as_they_are(monkeypatch):
    # Nothing replaces them, so nothing is removed, and the WKT bit is not
    # set next to GeoTIFF records.
    _converter(monkeypatch, None)
    cloud = fixtures.legacy_cloud(laspy, fixtures.NO_CRS_KEYS)
    header = safety.upgrade_header_preserving_fields(cloud.header, laspy)
    assert header.point_format.id == 7 and header.global_encoding.wkt is False
    assert _crs_records(header) == _crs_records(cloud.header)
    assert safety.promotion_crs_warning(cloud.header, "classification", _mapping(2, 64), "a.las") == ""


def test_legacy_wkt_record_is_kept_and_its_bit_set():
    cloud = fixtures.legacy_cloud(laspy, wkt=FTUS_WKT)
    assert cloud.header.global_encoding.wkt is False
    header = safety.upgrade_header_preserving_fields(cloud.header, laspy)
    assert header.global_encoding.wkt is True
    assert fixtures.projection_ids(header) == [fixtures.WKT]
    assert fixtures.wkt_of(header) == FTUS_WKT


def test_header_already_in_format_6_with_wkt_is_untouched(monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("the CRS of a format 6 header must not be converted")
    monkeypatch.setattr(safety, "_wkt_from_geotiff_gdal", unexpected)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(FTUS_WKT))
    header.global_encoding.wkt = True
    before = [(v.user_id, v.record_id, v.description, bytes(v.record_data_bytes())) for v in header.vlrs]
    encoding = int(header.global_encoding.value)
    upgraded = safety.upgrade_header_preserving_fields(header, laspy)
    assert upgraded.point_format.id == 6
    after = [(v.user_id, v.record_id, v.description, bytes(v.record_data_bytes()))
             for v in upgraded.vlrs if v.user_id == fixtures.PROJECTION]
    assert after == before and int(upgraded.global_encoding.value) == encoding
    assert not safety.promotion_possible(header.point_format, "classification", _mapping(2, 64))
    assert safety.promotion_crs_warning(header, "classification", _mapping(2, 64), "a.las") == ""


# --- a CRS that cannot be converted: nothing refused, records kept, a warning --

def _no_crs_library(monkeypatch):
    """GDAL and QGIS are not importable in the plugin venv; make that sure
    (None in sys.modules makes the import raise ImportError)."""
    for name in ("osgeo", "qgis", "qgis.core"):
        monkeypatch.setitem(sys.modules, name, None)


def _assert_kept_as_in_the_source(cloud, header):
    assert header.point_format.id == 7 and str(header.version) == "1.4"
    assert _crs_records(header) == _crs_records(cloud.header)       # byte for byte
    assert header.global_encoding.wkt is False                      # no WKT record, no WKT bit
    assert int(header.global_encoding.value) == int(cloud.header.global_encoding.value)
    assert fixtures.other_records(header) == fixtures.other_records(cloud.header)
    assert safety.promotion_crs_note(cloud.header, header) == ""


def test_crs_that_cannot_be_converted_keeps_its_records_and_warns(monkeypatch, tmp_path):
    _no_crs_library(monkeypatch)
    cloud = fixtures.legacy_cloud(laspy, fixtures.UTM31N, ascii_params=b"WGS 84 / UTM zone 31N|")
    source = tmp_path / "source.las"
    cloud.write(source)
    cloud = laspy.read(source)
    # The promotion goes on and leaves the CRS as versions 1.2 to 1.3.5 did.
    header = safety.upgrade_header_preserving_fields(cloud.header, laspy, preserve_legacy_angle=False)
    _assert_kept_as_in_the_source(cloud, header)
    points = safety.convert_points_preserving_fields(cloud.points, header.point_format, header.scales,
                                                     header.offsets, laspy, preserve_legacy_angle=False)
    written = tmp_path / "promoted.las"
    laspy.LasData(header, points).write(written)
    back = laspy.read(written)
    _assert_kept_as_in_the_source(cloud, back.header)
    for name in ("X", "Y", "Z", "intensity", "point_source_id"):
        np.testing.assert_array_equal(back[name], cloud[name])
    # The warning is prepared before any inference, only when the run can
    # promote the file, and says what the user needs.
    message = safety.promotion_crs_warning(cloud.header, "classification", _mapping(2, 64), "source.las")
    assert message.startswith("source.las: the CRS of this file could not be rewritten in the "
                              "form LAS 1.4 requires (")
    for part in ("GDAL", "QGIS may open it without a CRS", "Layer properties, or Set CRS",
                 "export the file again with a standard CRS before classifying",
                 "The classification results are not affected."):
        assert part in message, part
    assert "—" not in message
    assert safety.promotion_crs_warning(cloud.header, "classification", _mapping(2, 31), "a.las") == ""
    assert safety.promotion_crs_warning(cloud.header, "my_labels", _mapping(2, 64), "a.las") == ""
    # A legacy file without a CRS has nothing to convert and nothing to warn about.
    assert safety.promotion_crs_warning(fixtures.legacy_cloud(laspy).header, "classification",
                                        _mapping(2, 64), "a.las") == ""


@pytest.mark.parametrize("failure", ["no CRS read", "unknown code", "another kind", "heights",
                                     "units", "library error"])
def test_every_failed_check_keeps_the_records_and_warns(monkeypatch, failure):
    keys = {"unknown code": fixtures.UNKNOWN_PROJECTED, "heights": fixtures.UTM31N_NAVD88,
            "units": fixtures.NEW_YORK_FTUS}.get(failure, fixtures.UTM31N)
    if failure == "no CRS read":
        _converter(monkeypatch, None)
    elif failure == "unknown code":
        _converter(monkeypatch, 'LOCAL_CS["unnamed",UNIT["metre",1]]', traits=("local",))
    elif failure == "another kind":
        _converter(monkeypatch, UTM31N_WKT, traits=("geographic",))
    elif failure == "library error":
        def broken(*_args, **_kwargs):
            raise RuntimeError("PROJ: database not found")
        monkeypatch.setattr(safety, "_wkt_from_geotiff_gdal", broken)
    else:
        _converter(monkeypatch, UTM31N_WKT)             # no heights; metres for US feet
    monkeypatch.setattr(safety._las_units(), "_epsg_crs_unit_factor", lambda code: 1.0)
    cloud = fixtures.legacy_cloud(laspy, keys)
    with pytest.raises(safety.CrsConversionError):
        safety.promoted_crs_wkt(cloud.header)
    _assert_kept_as_in_the_source(cloud, safety.upgrade_header_preserving_fields(cloud.header, laspy))
    message = safety.promotion_crs_warning(cloud.header, "classification", _mapping(2, 64), "tile.las")
    assert message.startswith("tile.las: the CRS of this file could not be rewritten")
    assert message.endswith("The classification results are not affected.")


def test_promotion_is_possible_only_for_codes_above_31_in_the_standard_field():
    legacy = laspy.PointFormat(3)
    assert safety.promotion_possible(legacy, "classification", _mapping(2, 64))
    assert safety.promotion_possible(legacy, " Classification ", _mapping(2, 32))
    assert safety.promotion_possible(legacy, None, _mapping(2, 255))
    assert not safety.promotion_possible(legacy, "classification", _mapping(2, 31))
    assert not safety.promotion_possible(legacy, "labels", _mapping(2, 64))
    assert not safety.promotion_possible(laspy.PointFormat(7), "classification", _mapping(2, 64))
    assert not safety.promotion_possible(legacy, "classification", {})
