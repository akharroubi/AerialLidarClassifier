"""Forest engine 1.5.1: one test per correction of forest_engine/CHANGES_1.5.1.md.

Each test fails on the engine 1.5.0 and passes on 1.5.1. They run on the
engine in ``forest_engine/`` (the one the plugin pins), or on the engine
folder named by ``ALC_FOREST_ENGINE_SOURCE`` (to show the 1.5.0 failures).
No QGIS, no model: the engine's writers and its stem code are called
directly on small synthetic clouds.
"""
import importlib.util
import os
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")
pytest.importorskip("scipy")

ENGINE = Path(os.environ.get("ALC_FOREST_ENGINE_SOURCE")
              or Path(__file__).resolve().parents[1] / "forest_engine")
for _folder in (ENGINE / "plugin_ready", ENGINE / "port"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

_spec = importlib.util.spec_from_file_location("alc_engine_forest_tools_151",
                                               ENGINE / "plugin_ready" / "forest_tools.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
C, P, T = F.crs_units, F.P, F.tree_dbh

BIG = np.array([2 ** 53 + 1, 2 ** 53 + 3, 2 ** 53 + 5], np.uint64)
WKT_32632 = ('PROJCS["WGS 84 / UTM zone 32N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
             '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION['
             '"Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",9],'
             'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],'
             'UNIT["metre",1],AUTHORITY["EPSG","32632"]]')


def _fields(n=3):
    return [("treeID", np.arange(n) + 1, np.int32), ("tree_score", np.full(n, .5), np.float32),
            ("hag", np.arange(n) * 1.5, np.float32)]


def _cloud(path, fmt, version, evlrs=False):
    """A three-point file with every standard field set, a plain and a scaled 64-bit extra field
    holding values above 2**53, a scaled vector field, a field named like ours and one VLR."""
    las = laspy.create(point_format=fmt, file_version=version)
    las.header.scales = [.001, .002, .003]
    las.header.offsets = [500000, 5600000, 100]
    las.X, las.Y, las.Z = [0, 1000, 2000], [0, 3000, 6000], [0, 2000, 4000]
    for name in las.points.array.dtype.names:
        if name not in ("X", "Y", "Z"):
            las.points.array[name] = [1, 2, 3]
    if "wavepacket_index" in las.point_format.dimension_names:
        las.wavepacket_index = [0, 0, 0]
    las.add_extra_dims([
        laspy.ExtraBytesParams(name="plain_u64", type=np.uint64),
        laspy.ExtraBytesParams(name="scaled_u64", type=np.uint64, scales=[.001], offsets=[100]),
        laspy.ExtraBytesParams(name="vec3", type="3int16", scales=[.5, .5, .5], offsets=[0, 0, 0]),
        laspy.ExtraBytesParams(name="treeID", type=np.uint8)])
    las.points.array["plain_u64"] = BIG
    las.points.array["scaled_u64"] = BIG
    las.points.array["vec3"] = np.arange(9, dtype=np.int16).reshape(3, 3) - 4
    las.points.array["treeID"] = 7
    las.header.vlrs.append(laspy.VLR(user_id="test", record_id=100, record_data=b"a VLR"))
    if evlrs:
        from laspy.vlrs.known import WktCoordinateSystemVlr
        from laspy.vlrs.vlrlist import VLRList
        las.evlrs = VLRList([laspy.VLR(user_id="test", record_id=101, record_data=b"an EVLR"),
                             WktCoordinateSystemVlr(WKT_32632)])
        las.header.global_encoding.wkt = True
    las.write(path)
    return laspy.read(path)


CASES = [(fmt, "1.2" if fmt <= 3 else "1.3" if fmt <= 5 else "1.4", ext)
         for fmt in range(11) for ext in ("las", "laz")]


@pytest.mark.parametrize("fmt,version,ext", CASES)
def test_fe01_every_point_field_is_copied_as_stored(tmp_path, fmt, version, ext):
    """FE01: a scaled 64-bit extra field above 2**53 kept its last digits neither in the
    result nor in the caller's cloud (9007199254740993 became 9007199254740992)."""
    las = _cloud(tmp_path / f"in.{ext}", fmt, version, evlrs=version == "1.4")
    stored = las.points.array.copy()
    names, _what = F._write_laz(tmp_path / f"out.{ext}", las, _fields(), C.resolve(las),
                                lambda f: None, lambda: False)
    back = laspy.read(tmp_path / f"out.{ext}")
    assert len(back.points) == 3
    for name in stored.dtype.names:
        assert np.array_equal(back.points.array[name], stored[name]), name
    assert back.points.array["scaled_u64"].tolist() == BIG.tolist()
    assert np.array_equal(las.points.array, stored), "the caller's cloud changed"
    assert names["treeID"] == "treeID_1"
    for (base, values, typ) in _fields():
        assert np.array_equal(back[names[base]], values.astype(typ)), base
    assert np.array_equal(back.header.scales, las.header.scales)
    assert np.array_equal(back.header.offsets, las.header.offsets)
    assert any(v.user_id == "test" and v.record_id == 100 for v in back.header.vlrs)


def test_fe01_a_cancelled_write_leaves_the_caller_as_it_was(tmp_path):
    las = _cloud(tmp_path / "in.las", 3, "1.2")
    stored = las.points.array.copy()
    dims = list(las.point_format.dimension_names)
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 1

    with pytest.raises(InterruptedError):
        F._write_laz(tmp_path / "out.las", las, _fields(), C.resolve(las), lambda f: None, cancel, chunk=1)
    assert np.array_equal(las.points.array, stored)
    assert list(las.point_format.dimension_names) == dims


@pytest.mark.parametrize("ext", ["las", "laz"])
def test_fe02_records_after_the_points_are_written(tmp_path, ext):
    """FE02: the EVLRs of a LAS 1.4 file (here a WKT CRS among them) were dropped."""
    las = _cloud(tmp_path / f"in.{ext}", 6, "1.4", evlrs=True)
    F._write_laz(tmp_path / f"out.{ext}", las, _fields(), C.resolve(las), lambda f: None, lambda: False)
    back = laspy.read(tmp_path / f"out.{ext}")
    assert len(back.evlrs) == 2
    assert [bytes(v.record_data_bytes()) for v in back.evlrs] == [
        bytes(v.record_data_bytes()) for v in las.evlrs]
    assert C._file_crs(back)[0] == 32632


def test_fe04_geokeys_written_without_pyproj_hold_three_entries(tmp_path, monkeypatch):
    """FE04 (part): the GeoTIFF keys written without pyproj began with an empty entry."""
    monkeypatch.setattr(C, "_pyproj", lambda: None)
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header, laspy.ScaleAwarePointRecord.zeros(3, header=header))
    info = C.CrsInfo(epsg=32632, wkt=WKT_32632, source="argument")
    _names, what = F._write_laz(tmp_path / "out.las", las, _fields(), info, lambda f: None, lambda: False)
    assert what == "CRS added (GeoTIFF keys)"
    back = laspy.read(tmp_path / "out.las")
    keys = [v for v in back.header.vlrs if type(v).__name__ == "GeoKeyDirectoryVlr"]
    assert len(keys) == 1
    assert [(int(k.id), int(k.value_offset)) for k in keys[0].geo_keys] == [(1024, 1), (1025, 1), (3072, 32632)]
    assert int(keys[0].geo_keys_header.number_of_keys) == 3
    assert not las.header.vlrs, "the caller's header changed"


def _products(folder, boundary, area_ha):
    xyz = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [5, 5, 4], [4, 4, 6], [6, 4, 6], [6, 6, 6], [4, 6, 6]],
                   float)
    las = laspy.create(point_format=3, file_version="1.2")
    las.x, las.y, las.z = xyz.T
    rows = [{"tree_id": 1, "stem": 0, "role": "stem", "counted": True, "x": 5., "y": 5., "dbh_cm": 30.,
             "dbh_status": "measured", "tree_height_m": 6., "quality": "A"}]
    return F.write_products(folder, "plot", las, xyz, np.array([0, 0, 0, 1, 1, 1, 1, 1]), np.ones(8), rows,
                            T.GroundModel.flat(), {"platform": "TLS"}, boundary=boundary, area_ha=area_ha,
                            log=lambda s: None)["summary"]


def test_fe06_area_given_with_a_boundary_is_named_as_such(tmp_path):
    """FE06: with a boundary and an area, the figures used the area but the label said the boundary."""
    ring = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
    both = _products(tmp_path / "both", ring, .2)
    assert (both["area_ha"], both["stems_per_ha"]) == (.2, 5.0)
    assert both["area_source"] == "area given; plot boundary selects stems"
    alone = _products(tmp_path / "boundary", ring, None)
    assert (alone["area_ha"], alone["stems_per_ha"], alone["area_source"]) == (.01, 100.0, "plot boundary given")


def _cylinder(d=.30, tilt=0., n=24000, noise=.001, top=6., seed=100):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, top, n)
    th = rng.uniform(-np.pi, np.pi, n)
    a = np.deg2rad(tilt)
    axis, u, v = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)]), np.array([0, 1, 0])
    r = d / 2 + rng.normal(0, noise, n)
    return np.outer(t, axis) + (r * np.cos(th))[:, None] * u + (r * np.sin(th))[:, None] * v


def test_fe07_fork_rows_carry_the_fit_of_the_sections_used():
    """FE07: a 32 cm bole forking at 2.2 m: the corrected diameter came with the fit figures
    (residual 0, arc 0) of the replaced estimate."""
    lower = _cylinder(d=.32, top=2.25, n=8000)
    b1 = _cylinder(d=.18, tilt=20, top=2.8, n=18000); b1[:, 2] += 2.2; b1[:, 0] += .09
    b2 = _cylinder(d=.18, tilt=-20, top=2.8, n=18000, seed=102); b2[:, 2] += 2.2; b2[:, 0] -= .09
    xyz = np.vstack([lower, b1, b2])
    cfg, ground = T.Settings(), T.GroundModel.flat()
    prm = cfg.params()
    _, stems = T.S.detect(xyz, ground.hag(xyz), np.ones(len(xyz), bool), prm, ground, log=lambda s: None)
    T.S.link_fragments(stems)
    T._fix_forks(stems, cfg)
    forks = [s for s in stems if T.FORK_FLAG in s.flags]
    assert len(forks) == 1
    st = forks[0]
    near = [c for c in st.circles if abs(c.z - cfg.dbh_height) <= .35]
    diameters = np.array([2 * c.r for c in near])
    assert abs(100 * st.diameter - 32) < 1.5
    assert st.dbh_axis_rmse == pytest.approx(np.mean([c.rmse for c in near]))
    assert st.dbh_arc == pytest.approx(np.mean([c.occupied for c in near]) / prm.sectors)
    assert st.dbh_sd == pytest.approx(1.4826 * np.median(np.abs(diameters - np.median(diameters))))
    counted = [r for r in T.measure_cloud(xyz, np.ones(len(xyz), int), ground) if r["counted"]]
    assert len(counted) == 1 and counted[0]["dbh_status"] == "measured"
    assert counted[0]["fit_rmse_cm"] > 0 and counted[0]["arc_coverage"] > 0.5


def _rings(path, layer):
    connection = sqlite3.connect(str(path))
    try:
        blobs = [blob for (blob,) in connection.execute(f'SELECT geom FROM "{layer}"')]
    finally:
        connection.close()
    rings = []
    for blob in blobs:
        envelope = {1: 32, 2: 48, 3: 48, 4: 64}.get((blob[3] >> 1) & 7, 0)
        wkb = blob[8 + envelope:]
        count = struct.unpack("<I", wkb[9:13])[0]
        rings.append(np.frombuffer(wkb[13:13 + 16 * count], "<f8").reshape(count, 2))
    return rings


@pytest.mark.parametrize("h_to_m", [1.0, 0.3048])
def test_fe12_every_stem_circle_closes_exactly(tmp_path, h_to_m):
    """FE12: stem circles ended on sin(2 pi), not exactly 0: some rings did not close."""
    rng = np.random.default_rng(12)
    rows = [{"tree_id": i + 1, "stem": 0, "role": "stem", "counted": 1, "x": float(x), "y": float(y),
             "dbh_cm": float(d), "dbh_status": "measured", "quality": "A", "doubtful": 0}
            for i, (x, y, d) in enumerate(zip(rng.uniform(-50, 50, 300), rng.uniform(-2, 2, 300),
                                             rng.uniform(8, 90, 300)))]
    rows.append({"tree_id": 999, "stem": 0, "x": 1.0, "y": 1e-18, "dbh_cm": 40.0})
    path = tmp_path / "trees.gpkg"
    P.write_gpkg(path, P.tree_layers(rows, "test", h_to_m=h_to_m), epsg=32632)
    rings = _rings(path, "stem_circles")
    assert len(rings) == len(rows)
    assert all(len(ring) == 37 and np.array_equal(ring[0], ring[-1]) for ring in rings)


def test_the_engine_reports_its_version():
    assert F.VERSION.startswith("forest_tools 1.5.1 ")
