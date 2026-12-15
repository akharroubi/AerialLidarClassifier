"""Tests of tools/polygon_classify.py (the Class from polygons engine).

Run with a Python that has numpy, laspy (with a LAZ backend) and shapely 2:
    python -m pytest tests/test_polygon_classify.py
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")
shapely = pytest.importorskip("shapely")
from shapely.geometry import MultiPolygon, Polygon, box  # noqa: E402

TOOL = Path(__file__).resolve().parent.parent / "tools" / "polygon_classify.py"
_spec = importlib.util.spec_from_file_location("polygon_classify", TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_cloud(path, x, y, z=None, classes=None, point_format=6, version="1.4", extra=False):
    """A LAS / LAZ file with recognisable values in every field."""
    count = len(x)
    header = laspy.LasHeader(point_format=point_format, version=version)
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([0.0, 0.0, 0.0])
    if extra:
        header.add_extra_dim(laspy.ExtraBytesParams(name="tag", type=np.uint16))
    las = laspy.LasData(header)
    las.x = np.asarray(x, dtype=np.float64)
    las.y = np.asarray(y, dtype=np.float64)
    las.z = np.zeros(count) if z is None else np.asarray(z, dtype=np.float64)
    las.classification = (np.ones(count, dtype=np.uint8) if classes is None
                          else np.asarray(classes, dtype=np.uint8))
    las.intensity = (np.arange(count) % 65000).astype(np.uint16)
    las.return_number = (np.arange(count) % 3 + 1).astype(np.uint8)
    las.number_of_returns = np.full(count, 3, dtype=np.uint8)
    las.point_source_id = (np.arange(count) % 500).astype(np.uint16)
    if "gps_time" in las.point_format.dimension_names:
        las.gps_time = np.arange(count, dtype=np.float64) * 0.5
    if extra:
        las.tag = (np.arange(count) % 60000).astype(np.uint16)
    las.write(str(path))
    return path


def item(geometry, target, label=None):
    return {"wkb": geometry.wkb_hex, "class": target, "label": label or "p"}


def run(tmp_path, cloud, polygons, **options):
    job = {"input": str(cloud), "output": str(tmp_path / "out.laz"), "polygons": polygons}
    job.update(options)
    messages = []
    result = tool.classify(job, lambda kind, value: messages.append((kind, value)))
    return result, laspy.read(job["output"]), messages


def warnings_of(messages):
    return [value for kind, value in messages if kind == "warning"]


def grid(n=60, size=60.0):
    axis = (np.arange(n) + 0.5) * size / n
    xx, yy = np.meshgrid(axis, axis)
    return xx.ravel(), yy.ravel()


def reference_inside(x, y, geometry):
    """Point by point, with no index and no preparation."""
    return np.array([geometry.intersects(shapely.Point(a, b)) for a, b in zip(x, y)])


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def test_points_inside_take_the_class_and_others_keep_theirs(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y, classes=np.full(x.size, 2))
    square = box(10, 10, 30, 25)
    result, out, _ = run(tmp_path, cloud, [item(square, 9)])
    expected = (x >= 10) & (x <= 30) & (y >= 10) & (y <= 25)
    assert expected.sum() > 0
    assert np.array_equal(np.asarray(out.classification) == 9, expected)
    assert np.all(np.asarray(out.classification)[~expected] == 2)
    assert result["changed"] == int(expected.sum())
    assert result["inside_polygons"] == int(expected.sum())
    assert result["changed_by_source_class"] == {"2": int(expected.sum())}
    assert result["changed_by_new_class"] == {"9": int(expected.sum())}
    assert result["points"] == x.size


def test_hole_of_a_polygon_is_outside(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    lake = Polygon([(5, 5), (55, 5), (55, 55), (5, 55)],
                   holes=[[(20, 20), (40, 20), (40, 40), (20, 40)]])
    _, out, _ = run(tmp_path, cloud, [item(lake, 9)])
    classes = np.asarray(out.classification)
    island = (x > 20) & (x < 40) & (y > 20) & (y < 40)
    water = (x >= 5) & (x <= 55) & (y >= 5) & (y <= 55) & ~island
    assert island.sum() > 0
    assert np.all(classes[island] == 1)
    assert np.all(classes[water] == 9)


def test_point_on_the_edge_counts_as_inside(tmp_path):
    x = np.array([10.0, 20.0, 15.0, 9.999, 20.001])
    y = np.array([10.0, 20.0, 10.0, 15.0, 15.0])
    cloud = write_cloud(tmp_path / "in.las", x, y)
    _, out, _ = run(tmp_path, cloud, [item(box(10, 10, 20, 20), 9)])
    assert list(np.asarray(out.classification)) == [9, 9, 9, 1, 1]


def test_first_polygon_wins_where_polygons_overlap(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    first, second = box(10, 10, 35, 35), box(25, 25, 50, 50)
    _, out, _ = run(tmp_path, cloud, [item(first, 9), item(second, 6)])
    classes = np.asarray(out.classification)
    in_first = (x >= 10) & (x <= 35) & (y >= 10) & (y <= 35)
    in_second = (x >= 25) & (x <= 50) & (y >= 25) & (y <= 50)
    assert (in_first & in_second).sum() > 0
    assert np.all(classes[in_first] == 9)
    assert np.all(classes[in_second & ~in_first] == 6)
    _, swapped, _ = run(tmp_path, cloud, [item(second, 6), item(first, 9)])
    assert np.all(np.asarray(swapped.classification)[in_second] == 6)


def test_only_the_source_classes_change(tmp_path):
    x, y = grid()
    original = np.where(x < 30, 2, 5).astype(np.uint8)
    cloud = write_cloud(tmp_path / "in.laz", x, y, classes=original)
    result, out, _ = run(tmp_path, cloud, [item(box(0, 0, 60, 60), 9)], source_classes=[2])
    classes = np.asarray(out.classification)
    assert np.all(classes[original == 2] == 9)
    assert np.all(classes[original == 5] == 5)
    assert result["inside_polygons"] == x.size
    assert result["changed"] == int((original == 2).sum())


def test_outside_mode_changes_the_points_outside_every_polygon(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y, classes=np.full(x.size, 2))
    keep = [item(box(10, 10, 20, 20), 0), item(box(40, 40, 50, 50), 0)]
    result, out, _ = run(tmp_path, cloud, keep, mode="outside", outside_class=7)
    inside = (((x >= 10) & (x <= 20) & (y >= 10) & (y <= 20))
              | ((x >= 40) & (x <= 50) & (y >= 40) & (y <= 50)))
    classes = np.asarray(out.classification)
    assert np.all(classes[inside] == 2)
    assert np.all(classes[~inside] == 7)
    assert result["changed"] == int((~inside).sum())


def test_buffer_grows_and_shrinks_the_polygons(tmp_path):
    x, y = grid(n=120)
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    square = box(20, 20, 40, 40)
    counts = {}
    for distance in (-3.0, 0.0, 3.0):
        result, out, _ = run(tmp_path, cloud, [item(square, 9)], buffer=distance)
        expected = reference_inside(x, y, square.buffer(distance) if distance else square)
        assert np.array_equal(np.asarray(out.classification) == 9, expected)
        counts[distance] = result["changed"]
    assert counts[-3.0] < counts[0.0] < counts[3.0]


def test_points_already_in_the_class_are_counted_apart(tmp_path):
    x, y = grid()
    original = np.where(y < 30, 9, 2).astype(np.uint8)
    cloud = write_cloud(tmp_path / "in.laz", x, y, classes=original)
    result, out, _ = run(tmp_path, cloud, [item(box(0, 0, 60, 60), 9)])
    assert np.all(np.asarray(out.classification) == 9)
    assert result["already_in_class"] == int((original == 9).sum())
    assert result["changed"] == int((original == 2).sum())


def test_many_polygons_match_a_point_by_point_reference(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 500, 20000)
    y = rng.uniform(0, 500, 20000)
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    shapes = []
    for _ in range(300):
        cx, cy = rng.uniform(0, 500, 2)
        w, h = rng.uniform(2, 30, 2)
        shapes.append(shapely.affinity.rotate(box(cx, cy, cx + w, cy + h), rng.uniform(0, 90)))
    shapes.append(Polygon([(100, 100), (400, 120), (380, 300), (250, 200), (120, 380)]))
    shapes.append(MultiPolygon([box(450, 450, 470, 470), box(480, 480, 499, 499)]))
    items = [item(shape, 10 + (position % 20)) for position, shape in enumerate(shapes)]
    expected = np.ones(x.size, dtype=np.int64)
    for position in range(len(shapes) - 1, -1, -1):          # earlier polygons overwrite later
        expected[reference_inside(x, y, shapes[position])] = 10 + (position % 20)
    for chunk in (700, 5000, 2_000_000):
        _, out, _ = run(tmp_path, cloud, items, chunk_points=chunk)
        assert np.array_equal(np.asarray(out.classification), expected), chunk


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("point_format,version,suffix", [
    (0, "1.2", ".las"), (1, "1.2", ".laz"), (3, "1.2", ".laz"), (3, "1.4", ".las"),
    (6, "1.4", ".laz"), (7, "1.4", ".las"), (8, "1.4", ".laz"),
])
def test_every_other_field_and_the_order_are_unchanged(tmp_path, point_format, version, suffix):
    rng = np.random.default_rng(point_format)
    x = rng.uniform(0, 100, 5000)
    y = rng.uniform(0, 100, 5000)
    z = rng.uniform(-5, 40, 5000)
    cloud = write_cloud(tmp_path / f"in{suffix}", x, y, z, classes=rng.integers(1, 7, 5000),
                        point_format=point_format, version=version, extra=True)
    before = laspy.read(str(cloud))
    job = {"input": str(cloud), "output": str(tmp_path / f"out{suffix}"),
           "polygons": [item(box(20, 20, 70, 60), 9)], "chunk_points": 1300}
    tool.classify(job)
    after = laspy.read(job["output"])
    assert len(after.points) == len(before.points)
    assert after.header.point_format.id == point_format
    assert str(after.header.version) == version
    assert np.array_equal(after.header.scales, before.header.scales)
    assert np.array_equal(after.header.offsets, before.header.offsets)
    for name in before.point_format.dimension_names:
        if name in ("classification", "raw_classification"):
            continue
        assert np.array_equal(np.asarray(after[name]), np.asarray(before[name])), name
    inside = (np.asarray(before.x) >= 20) & (np.asarray(before.x) <= 70) \
        & (np.asarray(before.y) >= 20) & (np.asarray(before.y) <= 60)
    assert np.array_equal(np.asarray(after.classification),
                          np.where(inside, 9, np.asarray(before.classification)))
    # Input untouched.
    again = laspy.read(str(cloud))
    assert np.array_equal(np.asarray(again.classification), np.asarray(before.classification))


def test_legacy_flags_survive_a_class_change(tmp_path):
    x, y = grid(n=20)
    cloud = tmp_path / "in.las"
    write_cloud(cloud, x, y, point_format=1, version="1.2")
    las = laspy.read(str(cloud))
    las.synthetic = (np.arange(x.size) % 2).astype(bool)
    las.key_point = (np.arange(x.size) % 3 == 0)
    las.withheld = (np.arange(x.size) % 5 == 0)
    las.write(str(cloud))
    before = laspy.read(str(cloud))
    _, after, _ = run(tmp_path, cloud, [item(box(0, 0, 60, 60), 9)])
    assert np.all(np.asarray(after.classification) == 9)
    for flag in ("synthetic", "key_point", "withheld"):
        assert np.array_equal(np.asarray(after[flag]), np.asarray(before[flag])), flag


def test_class_above_31_is_refused_on_a_legacy_point_format(tmp_path):
    x, y = grid(n=10)
    cloud = write_cloud(tmp_path / "in.las", x, y, point_format=3, version="1.2")
    job = {"input": str(cloud), "output": str(tmp_path / "out.las"),
           "polygons": [item(box(0, 0, 60, 60), 64)]}
    with pytest.raises(tool.Refused, match="classes 0 to 31"):
        tool.classify(job)
    assert not Path(job["output"]).exists()
    modern = write_cloud(tmp_path / "in6.las", x, y, point_format=6)
    job["input"] = str(modern)
    tool.classify(job)
    assert np.all(np.asarray(laspy.read(job["output"]).classification) == 64)


def test_output_equal_to_input_is_refused_and_input_is_intact(tmp_path):
    x, y = grid(n=10)
    cloud = write_cloud(tmp_path / "in.las", x, y)
    content = cloud.read_bytes()
    for output in (cloud, tmp_path / "IN.las" if os.name == "nt" else cloud,
                   tmp_path / "sub" / ".." / "in.las"):
        (tmp_path / "sub").mkdir(exist_ok=True)
        job = {"input": str(cloud), "output": str(output),
               "polygons": [item(box(0, 0, 60, 60), 9)]}
        with pytest.raises(tool.Refused, match="never overwritten"):
            tool.classify(job)
        assert cloud.read_bytes() == content


def test_refusals_write_nothing(tmp_path):
    x, y = grid(n=10)
    cloud = write_cloud(tmp_path / "in.las", x, y)
    good = [item(box(0, 0, 60, 60), 9)]
    cases = [
        ({"polygons": []}, "No polygon"),
        ({"polygons": [item(shapely.LineString([(0, 0), (5, 5)]), 9)]}, "No polygon"),
        ({"polygons": [item(box(0, 0, 1, 1), 300)]}, "outside 0 to 255"),
        ({"polygons": good, "mode": "around"}, "Unknown mode"),
        ({"polygons": good, "mode": "outside"}, "outside the polygons is missing"),
        ({"polygons": good, "source_classes": [2, 999]}, "Source class 999"),
        ({"polygons": good, "output": str(tmp_path / "out.copc.laz")}, "not as COPC"),
        ({"polygons": good, "output": str(tmp_path / "out.txt")}, ".las or .laz"),
        ({"polygons": good, "input": str(tmp_path / "missing.las")}, "does not exist"),
    ]
    for options, message in cases:
        job = {"input": str(cloud), "output": str(tmp_path / "out.las")}
        job.update(options)
        with pytest.raises(tool.Refused, match=message):
            tool.classify(job)
        assert not Path(job["output"]).exists(), message
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.las"]


def test_invalid_polygon_is_repaired_and_reported(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    bowtie = Polygon([(10, 10), (40, 40), (40, 10), (10, 40)])
    assert not bowtie.is_valid
    result, out, messages = run(tmp_path, cloud, [item(bowtie, 9)])
    assert result["polygons_repaired"] == 1
    assert any("repaired" in text for text in warnings_of(messages))
    expected = reference_inside(x, y, shapely.make_valid(bowtie))
    assert expected.sum() > 0
    assert np.array_equal(np.asarray(out.classification) == 9, expected)


def test_no_overlap_gives_a_copy_and_a_warning(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y, classes=np.full(x.size, 2))
    result, out, messages = run(tmp_path, cloud, [item(box(5000, 5000, 5100, 5100), 9)])
    assert result["changed"] == 0 and result["polygons_overlapping_extent"] == 0
    assert np.all(np.asarray(out.classification) == 2)
    assert any("No polygon overlaps" in text and "coordinate reference systems" in text
               for text in warnings_of(messages))


def test_truncated_input_publishes_nothing_and_keeps_an_earlier_output(tmp_path):
    x, y = grid(n=100)
    cloud = write_cloud(tmp_path / "in.las", x, y)
    data = cloud.read_bytes()
    broken = tmp_path / "broken.las"
    broken.write_bytes(data[: len(data) - 30 * 1000 - 7])
    earlier = tmp_path / "out.las"
    earlier.write_bytes(b"earlier result")
    job = {"input": str(broken), "output": str(earlier),
           "polygons": [item(box(0, 0, 60, 60), 9)], "chunk_points": 900}
    with pytest.raises(Exception):
        tool.classify(job)
    assert earlier.read_bytes() == b"earlier result"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["broken.las", "in.las", "out.las"]


def test_cancel_leaves_no_file(tmp_path):
    x, y = grid(n=100)
    cloud = write_cloud(tmp_path / "in.las", x, y)
    job = {"input": str(cloud), "output": str(tmp_path / "out.las"),
           "polygons": [item(box(0, 0, 60, 60), 9)], "chunk_points": 500}
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(RuntimeError, match="Cancelled"):
        tool.classify(job, cancelled=cancelled)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.las"]


def test_copc_records_of_the_input_are_not_copied(tmp_path):
    x, y = grid(n=10)
    cloud = tmp_path / "in.las"
    write_cloud(cloud, x, y)
    las = laspy.read(str(cloud))
    las.header.vlrs.append(laspy.VLR(user_id="copc", record_id=1, description="info",
                                     record_data=b"\0" * 160))
    las.header.vlrs.append(laspy.VLR(user_id="mine", record_id=7, description="kept",
                                     record_data=b"abc"))
    las.write(str(cloud))
    _, out, _ = run(tmp_path, cloud, [item(box(0, 0, 60, 60), 9)])
    users = [vlr.user_id for vlr in out.header.vlrs]
    assert "mine" in users and "copc" not in [user.lower() for user in users]


WKT_32631 = (
    'PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",'
    '6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
    'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],'
    'PARAMETER["central_meridian",3],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
    'PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],'
    'AXIS["Northing",NORTH],AUTHORITY["EPSG","32631"]]')


def _cloud_with_extended_records(path):
    """LAS 1.4 whose only CRS is an extended record (EVLR) after the points,
    with a large record of its own, a COPC record and an extra dimension."""
    x, y = grid(n=40)
    write_cloud(path, x, y, extra=True)
    las = laspy.read(str(path))
    las.header.global_encoding.wkt = True
    assert not las.header.vlrs.get("WktCoordinateSystemVlr")
    las.header.evlrs = laspy.vlrs.vlrlist.VLRList([
        laspy.vlrs.known.WktCoordinateSystemVlr(WKT_32631),
        laspy.VLR(user_id="mine", record_id=42, description="big",
                  record_data=bytes(range(256)) * 344),          # 88,064 bytes
        laspy.VLR(user_id="copc", record_id=1000, description="hierarchy",
                  record_data=b"\0" * 32),
    ])
    las.write(str(path))
    return las


def _evlr_view(header):
    # laspy reads a COPC record into an object it cannot write back.
    return [(str(record.user_id).strip("\x00"), int(record.record_id),
             b"" if str(record.user_id).lower().startswith("copc") else bytes(record.record_data_bytes()))
            for record in header.evlrs or []]


@pytest.mark.parametrize("source_suffix,output_suffix", [(".las", ".las"), (".las", ".laz"),
                                                         (".laz", ".laz"), (".laz", ".las")])
def test_records_stored_after_the_points_and_the_crs_are_carried(tmp_path, source_suffix,
                                                                  output_suffix):
    cloud = tmp_path / ("in" + source_suffix)
    _cloud_with_extended_records(cloud)
    source = laspy.read(str(cloud))
    assert [user for user, _id, _data in _evlr_view(source.header)] == [
        "LASF_Projection", "mine", "copc"]
    output = tmp_path / ("out" + output_suffix)
    result = tool.classify({"input": str(cloud), "output": str(output),
                            "polygons": [item(box(0, 0, 30, 60), 9)]})
    out = laspy.read(str(output))
    expected = [record for record in _evlr_view(source.header) if record[0] != "copc"]
    assert _evlr_view(out.header) == expected
    assert out.header.global_encoding.wkt
    assert result["changed"] > 0 and len(out.points) == len(source.points)
    assert np.array_equal(np.asarray(out.tag), np.asarray(source.tag))
    try:
        import pyproj  # noqa: F401
    except ImportError:
        return
    assert out.header.parse_crs() is not None
    assert out.header.parse_crs().to_epsg() == 32631 == source.header.parse_crs().to_epsg()


def test_an_output_missing_records_of_the_input_is_never_published(tmp_path, monkeypatch):
    cloud = tmp_path / "in.las"
    _cloud_with_extended_records(cloud)
    output = tmp_path / "out.laz"
    output.write_bytes(b"earlier output")
    # The defect of 1.3.5: the extended records are not written.
    monkeypatch.setattr(laspy.LasWriter, "write_evlrs", lambda self, evlrs: None)
    with pytest.raises(RuntimeError, match="metadata records"):
        tool.classify({"input": str(cloud), "output": str(output),
                       "polygons": [item(box(0, 0, 30, 60), 9)]})
    assert output.read_bytes() == b"earlier output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.las", "out.laz"]


@pytest.mark.parametrize("suffix", [".las", ".laz"])
@pytest.mark.parametrize("cut_after", [0, 30, 160])
def test_a_file_cut_in_its_extended_records_is_refused(tmp_path, suffix, cut_after):
    """laspy reads the records of a cut file without an error (empty or
    shortened ones): the tool walks them in the file itself."""
    cloud = tmp_path / ("in" + suffix)
    _cloud_with_extended_records(cloud)
    with laspy.open(str(cloud)) as reader:
        start = int(reader.header.start_of_first_evlr)
    data = cloud.read_bytes()
    cloud.write_bytes(data[:start + cut_after])
    output = tmp_path / "out.laz"
    with pytest.raises(tool.Refused, match="extended record"):
        tool.classify({"input": str(cloud), "output": str(output),
                       "polygons": [item(box(0, 0, 30, 60), 9)]})
    assert not output.exists()


def test_extended_records_past_the_end_of_the_file_are_refused(tmp_path):
    cloud = tmp_path / "in.las"
    x, y = grid(n=10)
    write_cloud(cloud, x, y)
    data = bytearray(cloud.read_bytes())
    # LAS 1.4 header: start of first EVLR (uint64) at 235, number of EVLRs (uint32) at 243.
    data[235:243] = (len(data) + 1000).to_bytes(8, "little")
    data[243:247] = (2).to_bytes(4, "little")
    cloud.write_bytes(bytes(data))
    with pytest.raises(tool.Refused, match="beyond the end"):
        tool.classify({"input": str(cloud), "output": str(tmp_path / "out.las"),
                       "polygons": [item(box(0, 0, 30, 60), 9)]})


def _set_user_id_bytes(path, old, new):
    data = path.read_bytes()
    position = data.index(old.encode("ascii"))
    path.write_bytes(data[:position] + new + data[position + len(new):])


@pytest.mark.parametrize("extended", [False, True])
def test_a_record_name_of_16_characters_is_written_shorter_with_a_warning(tmp_path, extended):
    """The LAS user id holds 16 characters with no final null; laspy writes
    15. The run completes, says so, and carries the record's content."""
    x, y = grid(n=10)
    cloud = tmp_path / "in.las"
    write_cloud(cloud, x, y)
    las = laspy.read(str(cloud))
    record = laspy.VLR(user_id="Leica Geosystem", record_id=7, description="vendor",
                       record_data=b"vendor data")
    if extended:
        las.header.evlrs = laspy.vlrs.vlrlist.VLRList([record])
    else:
        las.header.vlrs.append(record)
    las.write(str(cloud))
    _set_user_id_bytes(cloud, "Leica Geosystem", b"Leica Geosystems")
    source = laspy.read(str(cloud))
    kind = "evlrs" if extended else "vlrs"
    assert [r.user_id for r in getattr(source.header, kind)
            if r.record_id == 7] == ["Leica Geosystems"]
    result, out, messages = run(tmp_path, cloud, [item(box(0, 0, 30, 60), 9)])
    carried = [r for r in getattr(out.header, kind) if r.record_id == 7]
    assert [(r.user_id, r.record_data) for r in carried] == [("Leica Geosystem", b"vendor data")]
    assert any("Leica Geosystems" in warning for warning in warnings_of(messages)), messages
    assert result["changed"] > 0


def _crs_epsg(header):
    try:
        import pyproj  # noqa: F401
    except ImportError:
        return "no pyproj"
    crs = header.parse_crs()
    return crs.to_epsg() if crs is not None else None


@pytest.mark.parametrize("version,point_format", [("1.4", 6), ("1.2", 1)])
def test_a_crs_record_whose_name_is_padded_with_a_space_keeps_the_crs(tmp_path, version,
                                                                      point_format):
    """'LASF_Projection ' (a space instead of the null): laspy keeps the record
    raw in the input and reads it as a CRS record in the output, in its own
    form; the check must compare like with like."""
    x, y = grid(n=10)
    cloud = tmp_path / "in.las"
    write_cloud(cloud, x, y, point_format=point_format, version=version)
    las = laspy.read(str(cloud))
    if version == "1.4":
        las.header.global_encoding.wkt = True
        # A WKT with no final null: laspy adds one when it writes its own record.
        las.header.vlrs.append(laspy.VLR(user_id="LASF_Projectioq", record_id=2112,
                                         description="wkt", record_data=WKT_32631.encode()))
    else:
        import pyproj
        las.header.add_crs(pyproj.CRS.from_epsg(32631))
        for record in las.header.vlrs:
            if record.record_id == 34735:
                record._user_id = "LASF_Projectioq"
                break
    las.write(str(cloud))
    _set_user_id_bytes(cloud, "LASF_Projectioq", b"LASF_Projection ")
    source = laspy.read(str(cloud))
    assert "LASF_Projection " in [r.user_id for r in source.header.vlrs]
    result, out, messages = run(tmp_path, cloud, [item(box(0, 0, 30, 60), 9)])
    assert result["changed"] > 0
    assert any("LASF_Projection " in warning for warning in warnings_of(messages)), messages
    assert _crs_epsg(out.header) in (32631, "no pyproj")


def test_a_non_ascii_description_does_not_stop_the_run(tmp_path):
    cloud = tmp_path / "in.las"
    _cloud_with_extended_records(cloud)
    data = bytearray(cloud.read_bytes())
    position = data.index(b"big")
    data[position:position + 4] = b"b\xe9g\x00"
    cloud.write_bytes(bytes(data))
    assert laspy.read(str(cloud)).header.evlrs[1].description == b"b\xe9g"
    result, out, messages = run(tmp_path, cloud, [item(box(0, 0, 30, 60), 9)])
    assert any("description 'b\xe9g'" in warning and "'b?g'" in warning
               for warning in warnings_of(messages)), messages
    mine = [r for r in out.header.evlrs if r.user_id == "mine"]
    assert len(mine) == 1 and mine[0].record_data == bytes(range(256)) * 344
    assert mine[0].description == "b?g"
    assert _evlr_view(out.header)[0][:2] == ("LASF_Projection", 2112)
    assert result["changed"] > 0


# ---------------------------------------------------------------------------
# Command line (how the plugin starts it)
# ---------------------------------------------------------------------------

def _cli(job_path):
    done = subprocess.run([sys.executable, str(TOOL), str(job_path)],
                          capture_output=True, text=True, check=False)
    return done.returncode, [json.loads(line) for line in done.stdout.splitlines() if line.strip()]


def test_command_line_success_and_refusal(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    job_path = tmp_path / "job.json"
    job = {"input": str(cloud), "output": str(tmp_path / "out.laz"),
           "polygons": [item(box(10, 10, 30, 30), 9)]}
    job_path.write_text(json.dumps(job), encoding="utf-8")
    code, lines = _cli(job_path)
    assert code == 0
    assert "result" in lines[-1] and lines[-1]["result"]["changed"] > 0
    assert any("progress" in line for line in lines)
    assert Path(job["output"]).is_file()

    job["output"] = job["input"]
    job_path.write_text(json.dumps(job), encoding="utf-8")
    code, lines = _cli(job_path)
    assert code == 2
    assert "never overwritten" in lines[-1]["error"]

    code, lines = _cli(tmp_path / "nothing.json")
    assert code == 2 and "could not be read" in lines[-1]["error"]


def test_overlap_of_different_classes_is_reported(tmp_path):
    x, y = grid()
    cloud = write_cloud(tmp_path / "in.laz", x, y)
    lake, roof, far = box(10, 10, 35, 35), box(25, 25, 50, 50), box(52, 52, 58, 58)
    result, _, messages = run(tmp_path, cloud, [item(lake, 9, "lake"), item(roof, 6, "roof"),
                                                item(far, 6, "far")])
    assert result["overlap_conflicts"] == 1
    text = [w for w in warnings_of(messages) if "overlap" in w]
    assert len(text) == 1 and "lake (class 9) and roof (class 6)" in text[0]
    # Same class, or touching without a shared area: no warning.
    result, _, messages = run(tmp_path, cloud, [item(lake, 9), item(roof, 9),
                                                item(box(35, 10, 45, 20), 6)])
    assert result["overlap_conflicts"] == 0
    assert not [w for w in warnings_of(messages) if "overlap" in w]


# ---------------------------------------------------------------------------
# The cell grid must give exactly what a test of every point gives
# ---------------------------------------------------------------------------

def _owners_by_brute_force(x, y, shapes):
    owner = np.full(x.size, -1, dtype=np.int64)
    for position in range(len(shapes) - 1, -1, -1):
        owner[reference_inside(x, y, shapes[position])] = position
    return owner


@pytest.mark.parametrize("seed", range(8))
def test_grid_owners_equal_a_test_of_every_point(seed):
    rng = np.random.default_rng(seed)
    shapes = []
    for _ in range(int(rng.integers(1, 40))):
        cx, cy = rng.uniform(0, 100, 2)
        kind = rng.integers(0, 4)
        if kind == 0:
            shape = box(cx, cy, cx + rng.uniform(0.01, 30), cy + rng.uniform(0.01, 30))
        elif kind == 1:
            shape = shapely.Point(cx, cy).buffer(rng.uniform(0.5, 25), 24)
            shape = shape.difference(shapely.Point(cx, cy).buffer(rng.uniform(0.1, 0.4) * 10))
        elif kind == 2:
            angles = np.sort(rng.uniform(0, 2 * np.pi, 9))
            radius = rng.uniform(2, 30, 9)
            shape = Polygon(np.c_[cx + radius * np.cos(angles), cy + radius * np.sin(angles)])
        else:
            shape = MultiPolygon([box(cx, cy, cx + 3, cy + 3), box(cx + 10, cy - 5, cx + 12, cy + 9)])
        shape = shapely.affinity.rotate(shape, rng.uniform(0, 90))
        if shape.is_valid and not shape.is_empty and shape.area > 0:
            shapes.append(shape)
    # Random points, points on a lattice (cell edges), and points on the outlines.
    x = np.concatenate([rng.uniform(-10, 110, 4000), np.repeat(np.arange(0, 101, 5.0), 21)])
    y = np.concatenate([rng.uniform(-10, 110, 4000), np.tile(np.arange(0, 101, 5.0), 21)])
    for shape in shapes[:10]:
        ring = shapely.get_coordinates(shapely.segmentize(shape.boundary, 0.7))
        x = np.concatenate([x, ring[:, 0]])
        y = np.concatenate([y, ring[:, 1]])
    expected = _owners_by_brute_force(x, y, shapes)
    for geometry in shapes:
        shapely.prepare(geometry)
    tree = shapely.STRtree(shapes)
    for bounds, count in (((0, 0, 100, 100), 1_000), ((0, 0, 100, 100), 40_000_000),
                          ((20, 30, 60, 70), 500_000), ((500, 500, 600, 600), 1_000),
                          ((0, 0, 0, 0), 10)):
        grid = tool.PolygonGrid(shapes, bounds, count, shapely)
        found = grid.owners(x, y, shapes, tree)
        assert np.array_equal(found, expected), (seed, bounds, count,
                                                 int((found != expected).sum()))
        # The entry the run uses: integer LAS coordinates with scale and offset.
        scales, offsets = (0.001, 0.001), (-3.0, 7.0)
        raw_x = np.rint((x - offsets[0]) / scales[0]).astype(np.int32)
        raw_y = np.rint((y - offsets[1]) / scales[1]).astype(np.int32)
        real_x, real_y = raw_x * scales[0] + offsets[0], raw_y * scales[1] + offsets[1]
        found = grid.owners_scaled(raw_x, raw_y, scales, offsets, shapes, tree)
        assert np.array_equal(found, _owners_by_brute_force(real_x, real_y, shapes)), (
            seed, bounds, count)


def test_grid_spares_the_exact_test_for_most_points():
    rng = np.random.default_rng(3)
    lake = shapely.Point(500, 500).buffer(300, 256)
    x, y = rng.uniform(0, 1000, 200_000), rng.uniform(0, 1000, 200_000)
    shapely.prepare(lake)
    grid = tool.PolygonGrid([lake], (0, 0, 1000, 1000), 10_000_000, shapely)
    first, full = grid.first_touch, grid.full_owner
    undecided = int(((first >= 0) & (first != full)).sum())
    assert undecided < 0.02 * first.size
    assert np.array_equal(grid.owners(x, y, [lake], shapely.STRtree([lake])) >= 0,
                          shapely.intersects_xy(lake, x, y))


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to replace a file held open")
def test_output_in_use_is_refused_before_the_run(tmp_path):
    x, y = grid(n=10)
    cloud = write_cloud(tmp_path / "in.las", x, y)
    output = tmp_path / "out.las"
    output.write_bytes(b"a layer of the project reads this file")
    job = {"input": str(cloud), "output": str(output), "polygons": [item(box(0, 0, 60, 60), 9)]}
    with open(output, "rb"):
        with pytest.raises(tool.Refused, match="is in use"):
            tool.classify(job)
    assert output.read_bytes() == b"a layer of the project reads this file"
    tool.classify(job)                      # free again: replaced
    assert len(laspy.read(str(output)).points) == x.size


def test_las_info_reports_classes_extra_fields_and_crs(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "las_info", TOOL.parent / "las_info.py")
    las_info = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(las_info)
    rng = np.random.default_rng(5)
    classes = rng.integers(0, 20, 30000)
    for point_format, version, suffix in ((3, "1.2", ".laz"), (6, "1.4", ".laz"),
                                          (8, "1.4", ".las")):
        x, y = rng.uniform(0, 50, 30000), rng.uniform(0, 50, 30000)
        cloud = write_cloud(tmp_path / f"c{point_format}{suffix}", x, y, classes=classes,
                            point_format=point_format, version=version,
                            extra=point_format == 8)
        info = las_info.describe(cloud, with_classes=True, chunk_points=7000)
        assert info["points"] == 30000 and info["point_format"] == point_format
        assert info["version"] == version
        assert info["extra_dimensions"] == (["tag"] if point_format == 8 else [])
        expected = {str(code): int(number)
                    for code, number in enumerate(np.bincount(classes, minlength=256)) if number}
        assert info["classes"] == expected
        assert "classes" not in las_info.describe(cloud)


# ---------------------------------------------------------------------------
# After the output replaced the previous one, nothing can fail any more
# ---------------------------------------------------------------------------

def _previous_output(tmp_path):
    cloud = write_cloud(tmp_path / "in.las", [1.0, 2.0, 9.0], [1.0, 2.0, 9.0])
    run(tmp_path, cloud, [item(box(0, 0, 5, 5), 6)])
    out = tmp_path / "out.laz"
    return cloud, out, out.read_bytes()


def test_a_last_report_that_fails_keeps_the_previous_output(tmp_path):
    cloud, out, previous = _previous_output(tmp_path)

    def report(kind, value):
        if kind == "progress" and value >= 100.0:
            raise BrokenPipeError(32, "the caller stopped reading")

    job = {"input": str(cloud), "output": str(out), "polygons": [item(box(0, 0, 5, 5), 9)]}
    with pytest.raises(BrokenPipeError):
        tool.classify(job, report)
    assert out.read_bytes() == previous
    assert not list(tmp_path.glob(".out.partial-*"))


def test_a_cancel_seen_at_the_last_report_keeps_the_previous_output(tmp_path):
    cloud, out, previous = _previous_output(tmp_path)
    asked = {"cancel": False}

    def report(kind, value):
        if kind == "progress" and value >= 100.0:
            asked["cancel"] = True            # Cancel clicked at the very end

    job = {"input": str(cloud), "output": str(out), "polygons": [item(box(0, 0, 5, 5), 9)]}
    with pytest.raises(RuntimeError, match="Cancelled"):
        tool.classify(job, report, lambda: asked["cancel"])
    assert out.read_bytes() == previous


def test_the_last_report_is_sent_before_the_output_is_replaced(tmp_path):
    cloud, out, previous = _previous_output(tmp_path)
    seen = {}

    def report(kind, value):
        if kind == "progress" and value >= 100.0:
            seen["output"] = out.read_bytes()

    job = {"input": str(cloud), "output": str(out), "polygons": [item(box(0, 0, 5, 5), 9)]}
    tool.classify(job, report)
    assert seen["output"] == previous                       # still the previous file then
    assert list(laspy.read(str(out)).classification) == [9, 9, 1]
