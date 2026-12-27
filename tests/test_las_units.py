"""Tests for utils/las_units.py (CRS unit detection, GitHub issues #5 and #2).

Run with any Python that has numpy::

    python tests/test_las_units.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

units = load_plugin_module("utils.las_units")

FT_US = 0.30480060960121924

WKT1_COMPOUND_FTUS = (
    'COMPD_CS["NAD83 / California zone 5 (ftUS) + NAVD88 height (ftUS)",'
    'PROJCS["NAD83 / California zone 5 (ftUS)",GEOGCS["NAD83",'
    'DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,'
    '298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","6269"]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
    'AUTHORITY["EPSG","4269"]],PROJECTION["Lambert_Conformal_Conic_2SP"],'
    'PARAMETER["standard_parallel_1",35.46666666666667],'
    'PARAMETER["false_easting",6561666.667],'
    'UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],'
    'AXIS["X",EAST],AXIS["Y",NORTH],AUTHORITY["EPSG","2229"]],'
    'VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical '
    'Datum 1988",2005,AUTHORITY["EPSG","5103"]],'
    'UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],'
    'AXIS["Up",UP],AUTHORITY["EPSG","6360"]]]'
)

WKT2_COMPOUND_FTUS = (
    'COMPOUNDCRS["NAD83(2011) / Wisconsin Dane (ftUS) + NAVD88 height (ftUS)",'
    'PROJCRS["NAD83(2011) / Wisconsin Dane (ftUS)",BASEGEOGCRS["NAD83(2011)",'
    'DATUM["NAD83 (National Spatial Reference System 2011)",'
    'ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],'
    'PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],'
    'ID["EPSG",6318]],CONVERSION["Wisconsin CRS Dane County",'
    'METHOD["Lambert Conic Conformal (1SP)"],'
    'PARAMETER["Latitude of natural origin",43.0695160375,'
    'ANGLEUNIT["degree",0.0174532925199433]],'
    'PARAMETER["False easting",811000,LENGTHUNIT["metre",1]]],'
    'CS[Cartesian,2],AXIS["easting (X)",east,ORDER[1],'
    'LENGTHUNIT["US survey foot",0.304800609601219]],'
    'AXIS["northing (Y)",north,ORDER[2],'
    'LENGTHUNIT["US survey foot",0.304800609601219]],ID["EPSG",8193]],'
    'VERTCRS["NAVD88 height (ftUS)",VDATUM["North American Vertical Datum '
    '1988"],CS[vertical,1],AXIS["gravity-related height (H)",up,'
    'LENGTHUNIT["US survey foot",0.304800609601219]],ID["EPSG",6360]]]'
)

WKT2_METRIC = (
    'PROJCRS["RGF93 v1 / Lambert-93",BASEGEOGCRS["RGF93 v1",'
    'DATUM["Reseau Geodesique Francais 1993 v1",ELLIPSOID["GRS 1980",'
    '6378137,298.257222101,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,'
    'ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4171]],'
    'CONVERSION["Lambert-93",METHOD["Lambert Conic Conformal (2SP)"],'
    'PARAMETER["False easting",700000,LENGTHUNIT["metre",1]]],'
    'CS[Cartesian,2],AXIS["easting (X)",east,ORDER[1]],'
    'AXIS["northing (Y)",north,ORDER[2]],LENGTHUNIT["metre",1],'
    'USAGE[SCOPE["Engineering survey"],AREA["France"],BBOX[41.15,-9.86,'
    '51.56,10.38]],ID["EPSG",2154]]'
)

WKT1_PROJCS_FEET_NO_VERTICAL = (
    'PROJCS["NAD83 / Texas South Central (ftUS)",GEOGCS["NAD83",'
    'DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,'
    '298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["false_easting",'
    '1968500],UNIT["US survey foot",0.30480060960121924],AUTHORITY["EPSG","2278"]]'
)

WKT1_GEOGRAPHIC = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
    '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
    'AUTHORITY["EPSG","4326"]]'
)


def test_wkt1_compound_us_feet():
    u = units.units_from_wkt(WKT1_COMPOUND_FTUS)
    assert u is not None and not u.angular
    assert abs(u.xy_to_m - FT_US) < 1e-9 and abs(u.z_to_m - FT_US) < 1e-9
    assert not u.is_metric
    assert "US survey foot" in u.describe()


def test_wkt2_compound_us_feet_ignores_metric_projection_parameters():
    u = units.units_from_wkt(WKT2_COMPOUND_FTUS)
    assert u is not None
    assert abs(u.xy_to_m - FT_US) < 1e-9, u.describe()
    assert abs(u.z_to_m - FT_US) < 1e-9, u.describe()


def test_wkt2_metric():
    u = units.units_from_wkt(WKT2_METRIC)
    assert u is not None and u.is_metric, u.describe()


def test_wkt1_feet_without_vertical_crs_assumes_same_unit_for_z():
    u = units.units_from_wkt(WKT1_PROJCS_FEET_NO_VERTICAL)
    assert u is not None
    assert abs(u.xy_to_m - FT_US) < 1e-9 and abs(u.z_to_m - FT_US) < 1e-9
    assert "assumed" in u.source


def test_wkt_geographic_is_reported_as_angular():
    u = units.units_from_wkt(WKT1_GEOGRAPHIC)
    assert u is not None and u.angular


def test_wkt_garbage_returns_none():
    assert units.units_from_wkt('PROJCS["broken",UNIT["metre"') is None
    assert units.units_from_wkt("") is None


def test_geokeys_feet_xy_metres_z():
    u = units.units_from_geokeys({1024: 1, 3072: 2229, 3076: 9003, 4099: 9001})
    assert u is not None
    assert abs(u.xy_to_m - FT_US) < 1e-9 and u.z_to_m == 1.0


def test_geokeys_metric_and_missing_vertical():
    u = units.units_from_geokeys({1024: 1, 3072: 3812, 3076: 9001})
    assert u is not None and u.is_metric


def test_geokeys_geographic():
    u = units.units_from_geokeys({1024: 2, 2048: 4326})
    assert u is not None and u.angular


def test_header_without_crs_assumes_metres_and_says_so():
    class Header:
        vlrs = []
        evlrs = []
    u = units.detect_linear_units(Header())
    assert u.is_metric and not u.detected
    assert "assumed" in u.source


def test_header_with_wkt_vlr():
    class WktCoordinateSystemVlr:
        string = WKT1_COMPOUND_FTUS

    class Header:
        vlrs = [WktCoordinateSystemVlr()]
        evlrs = []
    u = units.detect_linear_units(Header())
    assert abs(u.xy_to_m - FT_US) < 1e-9 and u.detected


def test_header_with_geokey_vlr():
    class Entry:
        def __init__(self, id_, value):
            self.id, self.tiff_tag_location, self.count, self.value_offset = id_, 0, 1, value

    class GeoKeyDirectoryVlr:
        geo_keys = [Entry(1024, 1), Entry(3076, 9002), Entry(4099, 9001)]

    class Header:
        vlrs = [GeoKeyDirectoryVlr()]
    u = units.detect_linear_units(Header())
    assert abs(u.xy_to_m - 0.3048) < 1e-12 and u.z_to_m == 1.0


def test_override_wins_over_header():
    class WktCoordinateSystemVlr:
        string = WKT2_METRIC

    class Header:
        vlrs = [WktCoordinateSystemVlr()]
    u = units.resolve_units(Header(), "us_foot")
    assert abs(u.xy_to_m - FT_US) < 1e-9 and "override" in u.source
    assert units.resolve_units(Header(), "auto").is_metric
    assert units.resolve_units(Header(), None).is_metric


def _header_with(wkt):
    class WktCoordinateSystemVlr:
        string = wkt

    class Header:
        vlrs = [WktCoordinateSystemVlr()] if wkt else []
        evlrs = []
    return Header()


def test_override_contradicting_the_crs_is_reported():
    # A file in US survey feet run with the units forced to metres (the
    # forced choice of an earlier file): reported, metres still used.
    u = units.resolve_units(_header_with(WKT1_COMPOUND_FTUS), "metre")
    assert u.is_metric
    assert "US survey" in u.conflict and "forced to metres" in u.conflict
    # Same unit as the CRS, no CRS at all, or auto-detect: nothing to report.
    assert units.resolve_units(_header_with(WKT2_METRIC), "metre").conflict == ""
    assert units.resolve_units(_header_with(WKT1_COMPOUND_FTUS), "us_foot").conflict == ""
    assert units.resolve_units(_header_with(None), "us_foot").conflict == ""
    assert units.resolve_units(_header_with(WKT1_COMPOUND_FTUS), "auto").conflict == ""


def test_apply_scales_a_copy():
    u = units.LinearUnits(FT_US, 1.0, "test")
    pts = np.array([[1000.0, 2000.0, 30.0]])
    out = u.apply(pts)
    assert out is not pts
    assert abs(out[0, 0] - 1000 * FT_US) < 1e-9
    assert out[0, 2] == 30.0
    metric = units.LinearUnits(1.0, 1.0, "test")
    assert np.array_equal(metric.apply(pts), pts)


# A single projected CRS with three axes (EPSG:2263 promoted to 3D): easting
# and northing in US survey feet, ellipsoidal height in metres. Each axis of
# a WKT2 CRS carries its own unit.
WKT2_PROJECTED_3D_FTUS_XY_METRE_Z = (
    'PROJCRS["NAD83 / New York Long Island (ftUS)",BASEGEOGCRS["NAD83",'
    'DATUM["North American Datum 1983",ELLIPSOID["GRS 1980",6378137,'
    '298.257222101,LENGTHUNIT["metre",1]],ID["EPSG",6269]],'
    'PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8901]]],'
    'CONVERSION["SPCS83 New York Long Island zone (US survey foot)",'
    'METHOD["Lambert Conic Conformal (2SP)",ID["EPSG",9802]],'
    'PARAMETER["Latitude of false origin",40.1666666666667,'
    'ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8821]],'
    'PARAMETER["Easting at false origin",984250,'
    'LENGTHUNIT["US survey foot",0.304800609601219],ID["EPSG",8826]],'
    'ID["EPSG",15345]],CS[Cartesian,3],'
    'AXIS["easting (X)",east,ORDER[1],'
    'LENGTHUNIT["US survey foot",0.304800609601219,ID["EPSG",9003]]],'
    'AXIS["northing (Y)",north,ORDER[2],'
    'LENGTHUNIT["US survey foot",0.304800609601219,ID["EPSG",9003]]],'
    'AXIS["ellipsoidal height (h)",up,ORDER[3],'
    'LENGTHUNIT["metre",1,ID["EPSG",9001]]],'
    'USAGE[SCOPE["unknown"],AREA["United States (USA) - New York"],'
    'BBOX[40.47,-74.26,41.3,-71.8]],REMARK["Promoted to 3D from EPSG:2263"]]'
)

# Three axes that share the unit given once after them.
WKT2_PROJECTED_3D_SHARED_UNIT = (
    'PROJCRS["Site grid",BASEGEOGCRS["NAD83",DATUM["North American Datum 1983",'
    'ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],'
    'PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],'
    'CONVERSION["Site",METHOD["Transverse Mercator"],'
    'PARAMETER["False easting",500000,LENGTHUNIT["metre",1]]],'
    'CS[Cartesian,3],AXIS["(E)",east,ORDER[1]],AXIS["(N)",north,ORDER[2]],'
    'AXIS["ellipsoidal height (h)",up,ORDER[3]],'
    'LENGTHUNIT["US survey foot",0.304800609601219]]'
)


def test_three_axis_projected_crs_keeps_the_unit_of_its_vertical_axis():
    # 1.3.5 took the horizontal unit for Z: 1.40 m of relief reached the
    # model as 0.43 m.
    u = units.units_from_wkt(WKT2_PROJECTED_3D_FTUS_XY_METRE_Z)
    assert u is not None and u.detected and not u.angular
    assert abs(u.xy_to_m - FT_US) < 1e-9, u.describe()
    assert u.z_to_m == 1.0, u.describe()
    assert "third axis" in u.source and "metre vertical" in u.source
    points = np.array([[1000.0, 2000.0, 100.0], [1000.0, 2000.0, 101.4]])
    metres = u.apply(points)
    assert abs((metres[1, 2] - metres[0, 2]) - 1.4) < 1e-12
    assert abs(metres[0, 0] - 1000.0 * FT_US) < 1e-9
    assert abs(metres[0, 1] - 2000.0 * FT_US) < 1e-9
    # Through a LAS header, as the classifier reads it.
    resolved = units.resolve_units(_header_with(WKT2_PROJECTED_3D_FTUS_XY_METRE_Z))
    assert abs(resolved.xy_to_m - FT_US) < 1e-9 and resolved.z_to_m == 1.0


def test_three_axes_sharing_one_unit_use_it_for_z():
    u = units.units_from_wkt(WKT2_PROJECTED_3D_SHARED_UNIT)
    assert u is not None
    assert abs(u.xy_to_m - FT_US) < 1e-9 and abs(u.z_to_m - FT_US) < 1e-9


def test_two_axis_and_compound_crs_read_as_before():
    # The vertical CRS of a compound CRS still gives Z; two axes still mean
    # "same unit assumed", with the same wording.
    compound = units.units_from_wkt(WKT2_COMPOUND_FTUS)
    assert "third axis" not in compound.source
    assert compound.source == "WKT CRS: US survey foot horizontal, US survey foot vertical"
    flat = units.units_from_wkt(WKT1_PROJCS_FEET_NO_VERTICAL)
    assert flat.source == ("WKT CRS: US survey foot; no vertical CRS, Z assumed in the "
                           "same unit")
    metric = units.units_from_wkt(WKT2_METRIC)
    assert metric.is_metric and "assumed in the same unit" in metric.source


def test_one_forced_unit_conflicts_with_a_crs_of_two_units():
    # The override applies one unit to the three axes: whatever is forced
    # contradicts one axis of this CRS, and the report names both units.
    header = _header_with(WKT2_PROJECTED_3D_FTUS_XY_METRE_Z)
    for forced, label in (("us_foot", "US survey feet"), ("metre", "metres"),
                          ("foot", "international feet")):
        u = units.resolve_units(header, forced)
        assert abs(u.xy_to_m - u.z_to_m) < 1e-12
        assert "US survey feet (XY) and metres (Z)" in u.conflict, u.conflict
        assert f"forced to {label}" in u.conflict, u.conflict
    assert units.resolve_units(header, "auto").conflict == ""


# GEO-10: vertical CRSs whose axis points down (depths), as PROJ writes
# EPSG:5715 "MSL depth" in WKT 2, WKT 1 (GDAL) and the Esri spelling, and
# NAVD88 depth (ftUS) (EPSG:6358) under a UTM grid in metres.
UTM31N_WKT1 = (
    'PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["central_meridian",3],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
    'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32631"]]'
)
DEPTH_WKT2 = (
    'COMPOUNDCRS["RGF93 v1 / Lambert-93 + MSL depth",' + WKT2_METRIC + ','
    'VERTCRS["MSL depth",VDATUM["Mean Sea Level"],CS[vertical,1],'
    'AXIS["depth (D)",down,LENGTHUNIT["metre",1]],ID["EPSG",5715]]]'
)
DEPTH_WKT1 = (
    'COMPD_CS["UTM 31N + MSL depth",' + UTM31N_WKT1 + ','
    'VERT_CS["MSL depth",VERT_DATUM["Mean Sea Level",2005,AUTHORITY["EPSG","5100"]],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Depth",DOWN],AUTHORITY["EPSG","5715"]]]'
)
DEPTH_ESRI = (
    'PROJCS["WGS_1984_UTM_Zone_31N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["Central_Meridian",3.0],UNIT["Meter",1.0]],'
    'VERTCS["MSL_Depth",VDATUM["Mean_Sea_Level"],PARAMETER["Vertical_Shift",0.0],'
    'PARAMETER["Direction",-1.0],UNIT["Meter",1.0]]'
)
HEIGHT_ESRI = DEPTH_ESRI.replace('"MSL_Depth"', '"MSL_Height"').replace(
    'PARAMETER["Direction",-1.0]', 'PARAMETER["Direction",1.0]')
DEPTH_FTUS_WKT1 = (
    'COMPD_CS["UTM 31N + NAVD88 depth (ftUS)",' + UTM31N_WKT1 + ','
    'VERT_CS["NAVD88 depth (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],'
    'UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],'
    'AXIS["Depth",DOWN],AUTHORITY["EPSG","6358"]]]'
)


def test_depth_axis_gives_the_model_heights_pointing_up():
    for label, wkt, length in (("WKT 2", DEPTH_WKT2, 1.0), ("WKT 1", DEPTH_WKT1, 1.0),
                               ("Esri", DEPTH_ESRI, 1.0), ("ftUS", DEPTH_FTUS_WKT1, FT_US)):
        u = units.resolve_units(_header_with(wkt))
        assert u.detected and not u.angular, label
        assert u.z_down and abs(u.z_unit_m - length) < 1e-9, (label, u.z_to_m)
        assert abs(u.z_to_m + length) < 1e-9, (label, u.z_to_m)
        assert not u.is_metric and "pointing down" in u.describe(), label
        assert "output keeps the file's Z values" in u.describe(), label
        # depths of 100 and 108 (file units) are heights of -100 and -108 m
        points = np.array([[500000.0, 5600000.0, 100.0], [500000.0, 5600000.0, 108.0]])
        heights = u.apply(points)
        assert np.allclose(heights[:, 2], -points[:, 2] * length), label
        assert np.array_equal(heights[:, :2], points[:, :2]), label
        assert points[0, 2] == 100.0, "the input is not changed"
    # The same CRSs pointing up: unchanged.
    for wkt in (WKT1_COMPOUND_FTUS, WKT2_COMPOUND_FTUS, HEIGHT_ESRI, WKT2_METRIC):
        u = units.resolve_units(_header_with(wkt))
        assert not u.z_down and u.z_to_m > 0
    # The Esri spelling of a vertical CRS now gives its unit too.
    assert units.units_from_wkt(HEIGHT_ESRI).is_metric
    # The notice of the run names the file and says the Z values are kept.
    notice = units.depth_axis_notice("down.las")
    assert notice.startswith("down.las: ") and "-Z" in notice and "only the classes change" in notice


def test_depth_axis_is_kept_with_a_forced_unit():
    # The override names a unit, not a direction: the model still gets -Z.
    u = units.resolve_units(_header_with(DEPTH_FTUS_WKT1), "us_foot")
    assert u.z_down and abs(u.z_to_m + FT_US) < 1e-12 and "metres (XY)" in u.conflict
    u = units.resolve_units(_header_with(DEPTH_WKT2), "foot")
    assert u.z_down and abs(u.z_to_m + 0.3048) < 1e-12
    assert "forced to international feet" in u.conflict and "-" not in u.conflict.split(":")[0]
    assert "metres" in u.conflict and "pointing down" not in u.conflict
    # A file with no CRS and a forced unit points up.
    assert units.resolve_units(_header_with(None), "metre").z_to_m == 1.0


def test_depth_named_by_a_vertical_crs_key():
    from unittest import mock
    with mock.patch.object(units, "_epsg_vertical_down", lambda code: code in (5715, 6357, 6358)):
        u = units.units_from_geokeys({1024: 1, 3072: 32631, 3076: 9001, 4096: 5715, 4099: 9001})
        assert u.z_to_m == -1.0 and "points down" in u.source
        u = units.units_from_geokeys({1024: 1, 3072: 32631, 3076: 9001, 4096: 5714, 4099: 9001})
        assert u.z_to_m == 1.0
        # the unit key alone says nothing of the direction
        u = units.units_from_geokeys({1024: 1, 3072: 32631, 3076: 9001, 4099: 9003})
        assert abs(u.z_to_m - FT_US) < 1e-12
    # As pyproj reads the EPSG definitions (outside QGIS), when pyproj is there.
    try:
        import pyproj  # noqa: F401
    except ImportError:
        return
    assert units._epsg_vertical_down(5715) and units._epsg_vertical_down(6358)
    assert not units._epsg_vertical_down(5714) and not units._epsg_vertical_down(5703)


def test_the_choice_of_input_units_is_the_one_unit_of_a_crs():
    foot, survey = units.INTERNATIONAL_FOOT, units.US_SURVEY_FOOT

    def choice(plan, height):
        return units.override_choice(units.LinearUnits(plan, height, "test"))

    assert [choice(f, f) for f in (1.0, foot, survey)] == [1, 2, 3]
    # The heights in another unit, a depth, a unit that is not in the list.
    assert [choice(survey, 1.0), choice(1.0, -1.0), choice(1000.0, 1000.0), choice(foot, survey)] == [0] * 4


def test_unit_label_ignores_the_sign_of_a_depth():
    assert units.unit_label(-1.0) == "metre" and units.unit_label(-FT_US) == "US survey foot"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    raise SystemExit(1 if failures else 0)
