"""The footprint tool on a set of tiles: the planner (cores, refusals), the reader of a tile set,
and the assembly of the tiles (tools/footprint_tools/assemble_mosaic.py).

Run with the Python of the tools environment (numpy, shapely, geopandas, laspy, numba):
    python tests/test_footprints_mosaic.py          (no pytest needed)
    python -m pytest tests/test_footprints_mosaic.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
try:
    import geopandas as gpd
    import shapely
    from shapely.geometry import box
except ImportError:
    # The plugin's own environment has none of these: the release runner runs
    # this file with the Python of the tools environment (step "tools tests").
    if "pytest" in sys.modules:
        import pytest
        pytest.skip("needs the tools environment (geopandas, shapely)", allow_module_level=True)
    raise

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "footprint_tools"))

from footprints.io_las import PointCloud, write_las  # noqa: E402
import tile_set  # noqa: E402

X0, Y0 = 500000.0, 5600000.0


def _raises(fn, *words):
    try:
        fn()
    except SystemExit as ex:                  # SetError, InputError, a refusal of a tool
        text = str(ex)
        for w in words:
            assert w in text, (w, text)
        return text
    raise AssertionError("not refused")


# ----------------------------------------------------------------------------- cores
def _tiles(boxes):
    return [dict(id=f"t{k}", path=f"t{k}.las", points=100, bounds=list(b)) for k, b in enumerate(boxes)]


def _partition(boxes, claims=False):
    tiles = _tiles(boxes)
    cores, claim = tile_set.plan_cores([t["bounds"] for t in tiles])
    for t, c, r in zip(tiles, cores, claim):
        t["core"], t["claim"] = c, r
    tile_set.check_cores(tiles)
    return (cores, claim) if claims else cores


def _grid(overlap, jitter=0.0):
    h = overlap / 2
    rng = np.random.default_rng(3)
    j = lambda: float(rng.uniform(0, jitter))       # noqa: E731  header bounds a little short
    return [(0 + j(), 0 + j(), 150 + h - j(), 150 + h - j()), (150 - h + j(), 0 + j(), 300 - j(), 150 + h - j()),
            (0 + j(), 150 - h + j(), 150 + h - j(), 300 - j()), (150 - h + j(), 150 - h + j(), 300 - j(), 300 - j())]


def test_cores_of_a_regular_grid_split_at_the_middle():
    for overlap in (0.0, 20.0):
        cores = _partition(_grid(overlap))
        assert cores[0][2] == cores[1][0] == 150.0 and cores[0][3] == cores[2][1] == 150.0
        assert cores[3][0] == 150.0 and cores[3][1] == 150.0
        assert cores[0][0] == -1.0 and cores[3][2] == 301.0, "outer sides reach beyond the last points"
        total = shapely.union_all([box(*c) for c in cores]).area
        assert abs(total - sum(box(*c).area for c in cores)) < 1e-9, "no two cores overlap"


def test_header_bounds_a_few_centimetres_short_are_accepted():
    for overlap in (0.0, 20.0):
        boxes = _grid(overlap, jitter=0.3)
        cores, claims = _partition(boxes, claims=True)
        u = shapely.union_all([box(*c) for c in cores])
        assert u.contains(shapely.union_all([box(*b) for b in boxes]))
        # one line per column and per row: the cores of the four tiles meet at one point
        assert cores[0][2] == cores[1][0] == cores[2][2] == cores[3][0]
        assert cores[0][3] == cores[2][1] == cores[1][3] == cores[3][1]
        if overlap == 0.0:
            assert claims == [[b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1] for b in boxes], \
                "tiles that do not overlap keep all of their points"


def test_touching_tiles_keep_a_point_lying_on_the_line(tmp_path):
    """Two tiles cut at x = 100 whose stored coordinates both reach 100.000: the point of the
    west tile at 100.000 is still read (from the west tile), and owned by one tile only."""
    from footprints.cli import SetReader

    def cloud(x, y):
        n = len(x)
        return PointCloud(X0 + np.array(x, float), Y0 + np.array(y, float), np.zeros(n), np.full(n, 6, np.uint8),
                          np.ones(n, np.uint8), np.ones(n, np.uint8))
    west = cloud([50, 100, 60], [10, 20, 40])
    east = cloud([100, 150, 140], [30, 15, 35])
    listing = tmp_path / "tiles.json"
    listing.write_text(json.dumps([dict(id="w", path=_las(tmp_path / "w.las", west)),
                                   dict(id="e", path=_las(tmp_path / "e.las", east))]))
    assert tile_set.main(["--tiles", str(listing), "--out", str(tmp_path / "i.json")]) == 0
    index = json.loads((tmp_path / "i.json").read_text())
    e, w = index["tiles"]
    assert w["core"][2] == e["core"][0] == X0 + 100, "one owner for the line"
    window = (X0, Y0, X0 + 200, Y0 + 50)
    got = SetReader(index, window, None)(window)
    assert len(got) == 6 and sorted(np.round(got.y - Y0).tolist()) == [10, 15, 20, 30, 35, 40]


def test_staggered_seams_and_bricks_without_overlap_are_accepted():
    # overlap strips that line up in part: one line, in the part common to both
    boxes = [(0, 0, 160, 151), (140, 0, 300, 151), (0, 149, 170, 300), (150, 149, 300, 300)]
    cores = _partition(boxes)
    assert cores[0][2] == cores[2][2] == 155
    # the top row's overlap strip lies 25 m further east: two lines
    boxes = [(0, 0, 160, 151), (140, 0, 300, 151), (0, 149, 185, 300), (165, 149, 300, 300)]
    cores = _partition(boxes)
    assert cores[0][2] == 150 and cores[2][2] == 175
    # rows shifted by half a tile, no overlap
    bricks = [(0, 0, 100, 100), (100, 0, 200, 100), (50, 100, 150, 200), (150, 100, 250, 200)]
    _partition(bricks)


def test_irregular_overlaps_are_refused_with_the_tiles_named():
    # rows shifted by half a tile that overlap by 20 m: the top tile would take the strip of the
    # bottom row along its whole width, leaving the ends of that strip to no tile
    bricks = [(0, 0, 100, 110), (100, 0, 200, 110), (50, 90, 150, 200)]
    _raises(lambda: _partition(bricks), "would belong to no tile", "t0.las and t2.las overlap",
            "west edge", "t0.las reaches x = 0.00", "t2.las only x = 50.00",
            "do not overlap (cut edge to edge")
    # a tile lying mostly inside another, and the same tile twice
    _raises(lambda: tile_set.check_duplicates(_tiles([(0, 0, 100, 100), (10, 10, 90, 90)])),
            "hold the same ground")
    _raises(lambda: tile_set.check_duplicates(_tiles([(0, 0, 100, 100), (0, 0, 100, 100)])),
            "the same tile given twice")


def test_overlapping_tiles_ending_at_different_places_are_refused_with_the_edge_named():
    """A strip of three tiles with 35 m overlaps whose east tile ends 60 m short of the others
    (an outer edge that steps in at an overlap strip), or 40 m beyond them: the part of the
    overlap strip beyond the shorter tile cannot be given to one rectangle. The refusal names
    the two tiles, the edge, where each ends and what is accepted. The same strip without
    overlap, and with even ends, is accepted."""
    west, mid = (0, 0, 247.5, 260), (212.5, 0, 397.5, 260)
    ragged = [west, mid, (362.5, 0, 700, 200)]
    text = _raises(lambda: _partition(ragged), "t1.las and t2.las overlap",
                   "different places along their north edge", "t1.las reaches y = 260.00",
                   "t2.las only y = 200.00", "from y = 200.00 to y = 260.00",
                   "where only t1.las has data", "would belong to no tile",
                   "end at the same line along the edges that cross their overlap",
                   "do not overlap (cut edge to edge", "one by one")
    assert "regular grid" not in text, "the specific reason, not the general advice"
    tall = [west, mid, (362.5, 0, 700, 300)]
    _raises(lambda: _partition(tall), "t2.las and t1.las overlap", "north edge",
            "t2.las reaches y = 300.00", "t1.las only y = 260.00", "where only t2.las has data")
    south = [west, mid, (362.5, -50, 700, 260)]
    _raises(lambda: _partition(south), "south edge", "t2.las reaches y = -50.00")
    # rows: one tile above the other, the upper one ending 30 m short of the lower one in the east
    rows = [(0, 0, 300, 160), (0, 140, 270, 300)]
    _raises(lambda: _partition(rows), "t0.las and t1.las overlap", "east edge",
            "t0.las reaches x = 300.00", "t1.las only x = 270.00")
    found = tile_set.uneven_ends(_tiles(ragged))
    assert [(u["longer"]["id"], u["shorter"]["id"], u["edge"]) for u in found] == [("t1", "t2", "north")]
    assert found[0]["strip"] == [362.5, 200, 397.5, 260]
    # accepted: the same steps without overlap, even ends, and ends a few centimetres apart
    _partition([(0, 0, 230, 260), (230, 0, 380, 260), (380, 0, 700, 200)])
    _partition([(0, 0, 230, 260), (230, 0, 380, 260), (380, 0, 700, 300)])
    _partition([west, mid, (362.5, 0, 700, 260)])
    _partition([west, mid, (362.5, 0.04, 700, 259.97)])
    assert tile_set.uneven_ends(_tiles([west, mid, (362.5, 0.04, 700, 259.97)])) == []


# ----------------------------------------------------------------------------- planner on files
def _cloud(x0, y0, x1, y1, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
    return PointCloud(X0 + x, Y0 + y, np.zeros(n), np.full(n, 2, np.uint8), np.ones(n, np.uint8), np.ones(n, np.uint8))


def _las(path, cloud, epsg=32631):
    write_las(cloud, path, epsg=epsg)
    return str(path)


def test_planner_refuses_mixed_crs_copies_and_names(tmp_path):
    a = _las(tmp_path / "a.las", _cloud(0, 0, 100, 100))
    b = _las(tmp_path / "b.las", _cloud(100, 0, 200, 100, seed=1))
    c = _las(tmp_path / "c.las", _cloud(0, 100, 100, 200, seed=2), epsg=32632)
    index = tile_set.plan([dict(id="a", path=a), dict(id="b", path=b)])
    assert [t["id"] for t in index["tiles"]] == ["a", "b"] and index["tiles"][0]["neighbours"] == ["b"]
    msg = _raises(lambda: tile_set.plan([dict(id="a", path=a), dict(id="b", path=b), dict(id="c", path=c)]),
                  "different CRSs", "EPSG:32631", "EPSG:32632", "a.las", "c.las")
    assert "b.las" in msg
    copy = tmp_path / "a_copy.las"
    copy.write_bytes(Path(a).read_bytes())
    _raises(lambda: tile_set.plan([dict(id="a", path=a), dict(id="a_copy", path=str(copy))]),
            "the same tile given twice", "a.las", "a_copy.las")
    _raises(lambda: tile_set.plan([dict(id="x", path=a), dict(id="X", path=b)]), "same name")


def test_planner_command_writes_nothing_on_a_refusal(tmp_path):
    a = _las(tmp_path / "a.las", _cloud(0, 0, 100, 100))
    c = _las(tmp_path / "c.las", _cloud(100, 0, 200, 100), epsg=32632)
    listing = tmp_path / "tiles.json"
    listing.write_text(json.dumps([dict(id="a", path=a), dict(id="c", path=c)]))
    out = tmp_path / "index.json"
    assert tile_set.main(["--tiles", str(listing), "--out", str(out)]) == 2 and not out.exists()


# ----------------------------------------------------------------------------- reader of a tile set
def test_set_reader_gives_every_point_once_and_the_same_points_cached_or_not(tmp_path):
    from footprints.cli import SetReader
    full = _cloud(0, 0, 200, 100, n=20000, seed=4)
    lx = full.x - X0
    west = _las(tmp_path / "w.las", full.subset(lx < 110))                    # 20 m overlap
    east = _las(tmp_path / "e.las", full.subset(lx >= 90))
    listing = tmp_path / "tiles.json"
    listing.write_text(json.dumps([dict(id="w", path=west), dict(id="e", path=east)]))
    tile_set.main(["--tiles", str(listing), "--out", str(tmp_path / "i.json")])
    index = json.loads((tmp_path / "i.json").read_text())
    w = index["tiles"][1]
    assert w["id"] == "w" and abs(w["core"][2] - (X0 + 100)) < 0.05 and w["claim"][2] == w["core"][2]
    everything = (X0 - 10, Y0 - 10, X0 + 210, Y0 + 110)
    big = SetReader(index, everything, None)(everything)
    assert len(big) == len(full), "each point once, although the tiles overlap"
    assert len(np.unique(np.column_stack([big.x, big.y]), axis=0)) == len(full)
    window = (X0 + 80, Y0 + 20, X0 + 130, Y0 + 70)
    cached = SetReader(index, everything, None)
    a = cached(window)
    b = SetReader(index, window, None)((X0 + 80, Y0 + 20, X0 + 130, Y0 + 70.0))
    small = SetReader(index, (X0, Y0, X0 + 1, Y0 + 1), None)(window)          # outside `keep`: read from the files
    for other in (b, small):
        assert np.array_equal(a.x, other.x) and np.array_equal(a.y, other.y) and np.array_equal(a.cls, other.cls)


# ----------------------------------------------------------------------------- assembly
AT = dict(pt_density=10., nodata_frac=0., nodata_radius=.2, bnd_support=1., reg_rms=.05, reg_max=.1, s95=.3,
          class67_frac=0., cand_frac=0., veg_contact_frac=0., wall_evidence_frac=1., edge_bracketed_frac=.5, n_planes=2,
          reg_status=0, reg_model="ortho", n_pts_roof=500, overhang_method="measured", mode="blind",
          split_method="none")


def B(x0, y0, x1, y1):
    return box(X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def _obj(gid, roof, flags=(), wall=None, child=0):
    from footprints.pipeline import _final_geometry_attrs
    from footprints.attributes import finalize_confidence
    b = dict(bid=f"{gid}_{child:02d}", group_id=gid, child=child, n_children=1, geom_roof=roof,
             geom_wall=wall if wall is not None else roof.buffer(-0.2, join_style="mitre"), flags=set(flags),
             attrs=dict(AT), edges=[])
    _final_geometry_attrs(b)
    finalize_confidence(b["attrs"], b["flags"])
    return b


def _bundle(path, objs, crs="EPSG:32631", rejected=None):
    from footprints.io_out import to_frames
    roof, wall = to_frames(objs, crs)
    roof.to_file(path, layer="roof_outline", driver="GPKG")
    wall.to_file(path, layer="wall_footprint", driver="GPKG")
    if rejected:
        gpd.GeoDataFrame({"id": [r[0] for r in rejected], "reason": "too_small", "hint": "", "n_pts": 5,
                          "area": 1.0, "area_out": np.nan}, geometry=[r[1] for r in rejected],
                         crs=crs).to_file(path, layer="rejected_groups", driver="GPKG")
    return Path(path)


def test_assembly_removes_a_fragment_and_cuts_a_partial_overlap(tmp_path):
    """Two tiles cluster the same roof differently: one exports it whole, the other a fragment
    of it. The assembly removes the fragment, cuts a partial overlap and keeps every layer."""
    import assemble_mosaic as M
    west = _bundle(tmp_path / "west.gpkg", [_obj("west_1", B(60, 0, 104, 20)), _obj("west_2", B(10, 40, 30, 60))],
                   rejected=[("west_x", B(1, 1, 2, 2))])
    east = _bundle(tmp_path / "east.gpkg", [_obj("east_1", B(101, 8, 103, 10)),
                                            _obj("east_2", B(100, 18, 130, 40), ("GLASS_SUSPECT",)),
                                            _obj("east_3", B(150, 0, 170, 20))])
    out = tmp_path / "mosaic.gpkg"
    st = M.write(out, [west, east])
    assert st["objects_in"] == 5 and st["objects_out"] == 4 and st["removed_contained"] == 1 and st["clipped"] == 1
    roof = gpd.read_file(out, layer="roof_outline")
    wall = gpd.read_file(out, layer="wall_footprint")
    assert list(roof["bid"]) == list(wall["bid"]) and roof["bid"].is_unique
    for g in (roof, wall):
        G = list(g.geometry)
        assert max(a.intersection(b).area for i, a in enumerate(G) for b in G[i + 1:]) < 0.05
    cl = roof[roof["bid"] == "east_2_00"].iloc[0]
    assert "OVERLAP_CLIPPED" in cl["qa_flags"] and cl["review"] == 1
    assert abs(cl["area_roof"] - cl.geometry.area) < 1e-6 and abs(cl.geometry.area - (660 - 8)) < 1e-6
    rej = gpd.read_file(out, layer="rejected_groups")
    assert sorted(rej["reason"]) == ["contained_in_larger", "too_small"]
    # the same result whatever the order of the tiles
    from _bundle import layer_difference
    back = tmp_path / "back.gpkg"
    M.write(back, [east, west])
    for lay in ("roof_outline", "wall_footprint", "rejected_groups"):
        assert layer_difference(out, back, lay) is None, lay


def test_assembly_refuses_mixed_crs_a_tile_twice_and_unknown_layers(tmp_path):
    import assemble_mosaic as M
    a = _bundle(tmp_path / "a.gpkg", [_obj("A", B(0, 0, 20, 10))])
    b = _bundle(tmp_path / "b.gpkg", [_obj("Bb", B(40, 0, 60, 10))], crs="EPSG:32632")
    out = tmp_path / "m.gpkg"
    _raises(lambda: M.main([str(out), str(a), str(b)]), "different CRSs", "EPSG:32631", "EPSG:32632")
    assert not out.exists()
    _raises(lambda: M.main([str(out), str(a), str(a)]), "same tile given twice")
    gpd.GeoDataFrame({"note": ["x"]}, geometry=[B(0, 0, 1, 1)], crs="EPSG:32631").to_file(a, layer="notes", driver="GPKG")
    _raises(lambda: M.main([str(out), str(a)]), "assemble before annotating", "unknown layer notes")
    assert not out.exists()


def test_assembly_writes_a_verified_delivery_of_the_set(tmp_path):
    import assemble_mosaic as M
    from footprints.io_out import verify_delivery
    t1 = _bundle(tmp_path / "t1.gpkg", [_obj("t1_1", B(0, 0, 20, 10))])
    t2 = _bundle(tmp_path / "t2.gpkg", [_obj("t2_1", B(40, 0, 60, 10), ("TILE_EDGE",))], rejected=[("g", B(80, 0, 81, 1))])
    (tmp_path / "t1_run.json").write_text(json.dumps(dict(n_points=10, errors=0, ground_supported=True)))
    (tmp_path / "t2_run.json").write_text(json.dumps(dict(n_points=20, errors=1, ground_supported=True)))
    listing = tmp_path / "list.txt"
    listing.write_text(f"{t2}\n{t1}\n", encoding="utf-8")
    out = tmp_path / "set"
    assert M.main([str(out), f"@{listing}", "--delivery", "S", "--formats", "gpkg,shp"]) == 0
    assert verify_delivery(out, "S")["ok"]
    rec = json.loads((out / "S_run.json").read_text())
    assert rec["n_buildings"] == 2 and rec["errors"] == 1 and rec["ground_supported"] is True
    assert [t["tile"] for t in rec["tiles"]] == ["t2", "t1"]
    assert len(gpd.read_file(out / "S.gpkg", layer="rejected_groups")) == 1
    assert (out / "S_wall_shp" / "S_wall.shp").is_file()


# ----------------------------------------------------------------------------- runner without pytest
if __name__ == "__main__":
    import inspect
    failed = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                fn(*([Path(tmp)] if inspect.signature(fn).parameters else []))
                print("ok  ", name)
            except BaseException as ex:               # noqa: BLE001 - report every test (refusals are SystemExit)
                failed += 1
                print("FAIL", name, type(ex).__name__, ex)
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
