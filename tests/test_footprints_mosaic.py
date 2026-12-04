"""The footprint tool on a set of tiles: the planner (cores, refusals, only near tiles compared,
places without points between tiles), the reader of a tile set, and the assembly of the tiles
(tools/footprint_tools/assemble_mosaic.py). Also what one file and a set share: a file shorter
than its header says, heights and coordinates in feet, and the notes of a worklist kept by a
new run.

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


# ----------------------------------------------------------------------------- only near tiles are compared
def _pairs_all(boxes, margin):
    """The pairs of the planner as it was before the spatial index: every tile against every other."""
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            p, q = boxes[i], boxes[j]
            ox = min(p[2], q[2]) - max(p[0], q[0])
            oy = min(p[3], q[3]) - max(p[1], q[1])
            if ox <= -2 * margin or oy <= -2 * margin:
                continue
            overlapping = ox > 0 and oy > 0
            if oy > 2 * max(ox, margin):
                axis = 0
            elif ox > 2 * max(oy, margin):
                axis = 1
            elif overlapping:
                axis = 0 if ox <= oy else 1
            else:
                continue
            lo, hi = (i, j) if p[axis] + p[axis + 2] < q[axis] + q[axis + 2] else (j, i)
            end, start = boxes[lo][axis + 2], boxes[hi][axis]
            out.append((axis, lo, hi, min(end, start), max(end, start), overlapping))
    return out


def _duplicates_all(tiles):
    """check_duplicates as it was: every tile against every other."""
    name = tile_set._name
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            p, q = a["bounds"], b["bounds"]
            ox = min(p[2], q[2]) - max(p[0], q[0])
            oy = min(p[3], q[3]) - max(p[1], q[1])
            if ox <= 0 or oy <= 0:
                continue
            area = lambda r: max(r[2] - r[0], 0.0) * max(r[3] - r[1], 0.0)    # noqa: E731
            smaller = min(area(p), area(q))
            if all(abs(u - v) < 1e-6 for u, v in zip(p, q)) and a["points"] == b["points"]:
                raise tile_set.SetError(f"{name(a)} and {name(b)} have the same extent and the same number of "
                                        "points: the same tile given twice. Give each tile once.")
            if smaller > 0 and ox * oy > 0.5 * smaller:
                raise tile_set.SetError(f"{name(a)} and {name(b)} hold the same ground (their overlap is "
                                        f"{100.0 * ox * oy / smaller:.0f} percent of the smaller tile): the same tile "
                                        "given twice, a copy, or a tile lying inside another. Give each part of the "
                                        "survey once.")


def _cores_all(tiles, margin=1.0):
    """check_cores as it was: every pair of cores and every pair of claims intersected."""
    name, eps, advice = tile_set._name, tile_set.AREA_EPS, tile_set.ADVICE
    ext = [box(*t["bounds"]) for t in tiles]
    cor = [box(*t["core"]) for t in tiles]

    def refuse(message, failed):
        raise tile_set.SetError(tile_set._explain(tiles, margin, failed) or message)

    for t in tiles:
        c = t["core"]
        if c[0] >= c[2] or c[1] >= c[3]:
            refuse(f"{name(t)} keeps no area of its own once the overlaps with its neighbours are "
                   f"split. {advice}", box(*t["bounds"]))
    data = shapely.union_all(ext)
    for i, a in enumerate(tiles):
        for j in range(i + 1, len(tiles)):
            both = cor[i].intersection(cor[j]).intersection(data)
            if both.area > eps:
                refuse(f"The tiles {name(a)} and {name(tiles[j])} overlap in a way that cannot be "
                       f"split into one rectangle per tile. {advice}", both)
    rest = data.difference(shapely.union_all(cor))
    if rest.area > eps:
        near = [name(t) for t, e in zip(tiles, ext) if e.intersection(rest).area > eps]
        refuse(f"Part of {', '.join(near)} would belong to no tile once the overlaps are split "
               f"(the tiles overlap irregularly). {advice}", rest)
    claim = [box(*t["claim"]) for t in tiles]
    for i, a in enumerate(tiles):
        for j in range(i + 1, len(tiles)):
            both = claim[i].intersection(ext[i]).intersection(claim[j]).intersection(ext[j])
            if both.area > eps:
                refuse(f"The points that {name(a)} and {name(tiles[j])} both hold would be read "
                       f"twice (the tiles overlap irregularly). {advice}", both)
    served = shapely.union_all([c.intersection(e.buffer(margin, join_style="mitre")) for c, e in zip(claim, ext)])
    lost = data.difference(served)
    if lost.area > eps:
        near = [name(t) for t, e in zip(tiles, ext) if e.intersection(lost).area > eps]
        refuse(f"Points of {', '.join(near)} would be read from no tile (the tiles overlap "
               f"irregularly). {advice}", lost)


def _outcome(fn):
    try:
        return ("ok", fn())
    except SystemExit as ex:
        return ("refused", str(ex))


def _random_layouts():
    """Regular and irregular sets of tiles: grids with and without overlap, header bounds a
    little short, tiles removed, rows shifted, ragged edges, copies, tiles inside others, blocks
    far away, and rectangles thrown at random."""
    rng = np.random.default_rng(20261203)
    for case in range(140):
        kind = case % 7
        nx, ny = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        w, h = float(rng.uniform(40, 200)), float(rng.uniform(40, 200))
        overlap = float(rng.choice([0.0, 0.0, 5.0, 20.0, 35.0]))
        jitter = float(rng.choice([0.0, 0.05, 0.4]))
        boxes = []
        for i in range(nx):
            for j in range(ny):
                shift = 0.5 * w if (kind == 3 and j % 2) else 0.0
                b = [i * w - overlap / 2 + shift + rng.uniform(0, jitter), j * h - overlap / 2 + rng.uniform(0, jitter),
                     (i + 1) * w + overlap / 2 + shift - rng.uniform(0, jitter),
                     (j + 1) * h + overlap / 2 - rng.uniform(0, jitter)]
                boxes.append([float(v) for v in b])
        if kind == 1 and len(boxes) > 2:                       # tiles missing from the grid
            keep = rng.random(len(boxes)) > 0.25
            boxes = [b for b, k in zip(boxes, keep) if k] or boxes[:1]
        if kind == 2:                                          # a second block: near, or far away
            d = float(rng.choice([1.5, 3.0, 12.0, 5000.0]))
            boxes += [[b[0] + nx * w + d, b[1], b[2] + nx * w + d, b[3]] for b in boxes[:3]]
        if kind == 4:                                          # ragged outer edges
            for b in boxes:
                if rng.random() < 0.3:
                    b[3] -= float(rng.uniform(5, 30))
        if kind == 5:                                          # a copy, or a tile inside another
            b = list(boxes[int(rng.integers(len(boxes)))])
            boxes.append(b if rng.random() < 0.5 else [b[0] + 5, b[1] + 5, b[2] - 5, b[3] - 5])
        if kind == 6:                                          # rectangles at random
            boxes = []
            for _ in range(int(rng.integers(2, 25))):
                x, y = rng.uniform(0, 600, 2)
                boxes.append([float(x), float(y), float(x + rng.uniform(20, 200)), float(y + rng.uniform(20, 200))])
        order = rng.permutation(len(boxes))
        yield case, [boxes[k] for k in order]


def test_the_planner_gives_what_the_all_pairs_planner_gave_on_random_layouts():
    """The checks look only at tiles near each other (a spatial index). On 140 layouts, accepted
    and refused, the pairs, the cores, the claims and the wording of every refusal are those of
    the planner that compared every tile with every other."""
    accepted = refused = 0
    for case, boxes in _random_layouts():
        for margin in (1.0, 0.25, 3.0):
            assert tile_set._pairs(boxes, margin) == _pairs_all(boxes, margin), (case, margin)
        tiles = _tiles(boxes)
        for k, t in enumerate(tiles):
            t["points"] = 100 + (k % 3)
        a = _outcome(lambda: tile_set.check_duplicates(tiles))
        b = _outcome(lambda: _duplicates_all(tiles))
        assert a == b, (case, a, b)
        cores, claims = tile_set.plan_cores(boxes)
        for t, c, r in zip(tiles, cores, claims):
            t["core"], t["claim"] = c, r
        a = _outcome(lambda: tile_set.check_cores(tiles))
        b = _outcome(lambda: _cores_all(tiles))
        assert a == b, (case, a, b)
        accepted += a[0] == "ok"
        refused += a[0] == "refused"
    assert accepted >= 25 and refused >= 25, (accepted, refused)


def test_a_thousand_tiles_are_planned_without_comparing_every_pair():
    """1,024 tiles (523,776 pairs): a few thousand pairs are looked at, and the checks take a
    moment where they took many seconds."""
    import time
    side = 32
    boxes = [[i * 100.0, j * 100.0, i * 100.0 + 100, j * 100.0 + 100] for i in range(side) for j in range(side)]
    assert len(tile_set.near_pairs(boxes, 2.0)) <= 4 * len(boxes)
    started = time.perf_counter()
    tiles = _tiles(boxes)
    tile_set.check_duplicates(tiles)
    cores, claims = tile_set.plan_cores(boxes)
    for t, c, r in zip(tiles, cores, claims):
        t.update(core=c, claim=r)
    tile_set.check_cores(tiles)
    assert tile_set.find_gaps(tiles) == []
    elapsed = time.perf_counter() - started
    print(f"SCALE 1,024 tiles checked in {elapsed:.2f} s")
    assert elapsed < 5.0, elapsed
    assert cores[0] == [-1.0, -1.0, 100.0, 100.0] and cores[-1] == [3100.0, 3100.0, 3201.0, 3201.0]


# ----------------------------------------------------------------------------- places without points between tiles
def test_tiles_that_leave_a_place_without_points_between_them_are_listed(tmp_path):
    def gaps(boxes):
        return [(g["low"], g["high"], g["across"], round(g["width"], 2), round(g["length"], 2))
                for g in tile_set.find_gaps(_tiles(boxes))]
    # a strip of 12 m cut out between two tiles
    assert gaps([(0, 0, 85, 300), (97, 0, 300, 300)]) == [("t0", "t1", "x", 12.0, 300.0)]
    # a tile missing in the middle of a 3 x 3 grid: seen from west to east and from south to north
    grid = [(i * 100, j * 100, i * 100 + 100, j * 100 + 100) for i in range(3) for j in range(3) if (i, j) != (1, 1)]
    assert gaps(grid) == [("t1", "t6", "x", 100.0, 100.0), ("t3", "t4", "y", 100.0, 100.0)]
    # nothing to say: a full grid, header bounds a little short, an overlap, an L-shaped survey,
    # rows shifted against each other, a gap of less than 2 m (one line between the two tiles)
    assert gaps(_grid(0.0)) == [] and gaps(_grid(20.0)) == [] and gaps(_grid(0.0, jitter=0.3)) == []
    assert gaps([(0, 0, 100, 100), (100, 0, 200, 100), (0, 100, 100, 200)]) == []
    assert gaps([(0, 0, 100, 100), (100, 0, 200, 100), (50, 100, 150, 200), (150, 100, 250, 200)]) == []
    assert gaps([(0, 0, 99, 100), (100.5, 0, 200, 100)]) == []
    # a tile between two others hides them from each other; a tile that covers part of the
    # stretch leaves the rest open
    assert gaps([(0, 0, 100, 100), (100, 0, 200, 100), (200, 0, 300, 100)]) == []
    assert gaps([(0, 0, 100, 100), (100, 0, 200, 60), (200, 0, 300, 100)]) == [("t0", "t2", "x", 100.0, 40.0)]
    # the planner writes them into the index and still accepts the set
    west = _las(tmp_path / "west.las", _cloud(0, 0, 85, 100))
    east = _las(tmp_path / "east.las", _cloud(97, 0, 200, 100, seed=1))
    index = tile_set.plan([dict(id="west", path=west), dict(id="east", path=east)])
    (gap,) = index["gaps"]
    assert (gap["low_file"], gap["high_file"], gap["across"]) == ("west.las", "east.las", "x")
    assert 11.5 < gap["width_m"] < 12.5 and gap["length_m"] > 95


# ----------------------------------------------------------------------------- a file shorter than its header says
def _cut(path, fraction=0.5, extra=0):
    """Cut an uncompressed LAS after `fraction` of its point records (the header is left as it
    is). Returns (declared, left)."""
    import laspy
    with laspy.open(path) as reader:
        h = reader.header
        declared, start, size = int(h.point_count), int(h.offset_to_point_data), int(h.point_format.size)
    left = int(declared * fraction)
    with open(path, "r+b") as stream:
        stream.truncate(start + size * left + extra)
    return declared, left


def _las_refused(fn, *words):
    from footprints.io_las import LasFileError
    try:
        fn()
    except LasFileError as ex:
        for w in words:
            assert w in str(ex), (w, str(ex))
        return str(ex)
    raise AssertionError("the file was read without complaint")


def test_a_las_file_shorter_than_its_header_says_is_refused_with_both_numbers(tmp_path):
    import footprints.io_las as io_las
    from footprints.io_las import read_las, las_check
    cloud = _cloud(0, 0, 100, 100, n=20000, seed=5)
    cloud.cls[:5000] = 6
    whole = _las(tmp_path / "whole.las", cloud)
    assert len(read_las(whole)) == 20000 and len(read_las(whole, bbox=(X0, Y0, X0 + 50, Y0 + 50))) < 20000
    cut = _las(tmp_path / "cut.las", cloud)
    assert _cut(cut) == (20000, 10000)
    half = (X0, Y0, X0 + 50, Y0 + 50)
    # before any point is read: the declared records do not fit in the file
    for call in (lambda: las_check(cut), lambda: read_las(cut), lambda: read_las(cut, bbox=half),
                 lambda: read_las(cut, classes=[6])):
        _las_refused(call, "cut.las", "20,000", "10,000", "incomplete")
    # the records read are counted too, before the box and the classes are applied (a
    # compressed file cannot be measured in advance): the same file without the size check
    original = io_las.check_storage
    io_las.check_storage = lambda hdr, path: None
    try:
        for call in (lambda: read_las(cut), lambda: read_las(cut, bbox=(X0, Y0, X0 + 1, Y0 + 1)),
                     lambda: read_las(cut, classes=[6]), lambda: read_las(cut, classes=[99])):
            _las_refused(call, "cut.las", "declares 20,000 points", "10,000 were read")
        ragged = _las(tmp_path / "ragged.las", cloud)
        _cut(ragged, 0.5, extra=7)                                  # not at the end of a record
        _las_refused(lambda: read_las(ragged), "ragged.las", "20,000")
    finally:
        io_las.check_storage = original
    # a compressed file that was cut
    laz = _las(tmp_path / "cut.laz", cloud)
    data = Path(laz).read_bytes()
    Path(laz).write_bytes(data[:len(data) // 2])
    _las_refused(lambda: read_las(laz), "cut.laz", "damaged or incomplete")
    # the planner of a set and the extraction refuse it, and write nothing
    _raises(lambda: tile_set.plan([dict(id="whole", path=whole), dict(id="cut", path=cut)]),
            "cut.las is incomplete", "20,000", "10,000")
    from footprints import cli
    out = tmp_path / "delivery"
    for bad in (cut, laz):
        try:
            cli.main(["extract", bad, "-o", str(out), "--name", "bad", "--formats", "gpkg", "--workers", "1"])
        except SystemExit as ex:
            assert ex.code == 2 and Path(bad).name in str(ex), (ex.code, str(ex))
        else:
            raise AssertionError("the extraction accepted a file that was cut")
        assert not out.exists() or not list(out.glob("*.gpkg")), "nothing is delivered"
    # the audit stops on such a file; a file without any building point is still skipped
    import coverage_audit
    bundle = _bundle(tmp_path / "bundle.gpkg", [_obj("A", B(0, 0, 20, 10))])
    ground = _las(tmp_path / "ground.las", _cloud(0, 0, 50, 50, seed=6))
    stats, _records = coverage_audit.audit_delivery("bundle", [bundle], [(ground, None)], "asprs")
    assert stats["n_roofs"] == 1
    _las_refused(lambda: coverage_audit.audit_delivery("bundle", [bundle], [(ground, None), (cut, None)], "asprs"),
                 "cut.las", "incomplete")


# ----------------------------------------------------------------------------- units: feet
FT_US, FT = 1200.0 / 3937.0, 0.3048
# The same projection in metres and in US survey feet: NAD83 / New York Long Island
# (EPSG:32118, metres) and NAD83 / New York Long Island (ftUS) (EPSG:2263).
E_M, E_FT = 32118, 2263
XM, YM = 300000.0, 60000.0


def _las_with_crs(path, cloud, horizontal=32631, vertical=None, z_factor=1.0, xy_factor=1.0):
    """A LAS file whose CRS is `horizontal` + `vertical` (EPSG codes; a compound CRS when
    `vertical` is given). The stored X and Y are the cloud's divided by `xy_factor`, the stored
    Z the cloud's divided by `z_factor` (the cloud is in metres)."""
    import laspy
    from pyproj import CRS
    from pyproj.crs import CompoundCRS
    c = PointCloud(cloud.x / xy_factor, cloud.y / xy_factor, cloud.z / z_factor, cloud.cls, cloud.return_number,
                   cloud.number_of_returns)
    write_las(c, path, epsg=None)
    las = laspy.read(path)
    crs = CRS.from_epsg(horizontal)
    if vertical:
        crs = CompoundCRS(f"{crs.name} + heights", [crs, CRS.from_epsg(vertical)])
    las.header.add_crs(crs)
    las.write(path)
    return str(path)


def test_z_in_feet_is_read_in_metres_and_an_unknown_unit_is_refused(tmp_path):
    from footprints import cli
    from footprints.io_las import (LasFileError, Vertical, crs_vertical, header_vertical, las_vertical,
                                   read_las)
    cloud = _cloud(0, 0, 100, 100, n=5000, seed=8)
    cloud.z[:] = np.linspace(100.0, 130.0, len(cloud))
    plain = _las(tmp_path / "plain.las", cloud)
    metre = _las_with_crs(tmp_path / "metre.las", cloud, vertical=5703)
    feet_us = _las_with_crs(tmp_path / "feet_us.las", cloud, vertical=6360, z_factor=FT_US)
    feet = _las_with_crs(tmp_path / "feet.las", cloud, vertical=8228, z_factor=FT)
    import laspy
    assert abs(float(np.asarray(laspy.read(feet_us).z).max()) - 130.0 / FT_US) < 0.01, "the file holds feet"
    v = las_vertical(plain)
    assert not v.declared and v.to_metre == 1.0
    v = las_vertical(metre)
    assert v.declared and v.metric and v.epsg == 5703 and v.unit == "metre"
    v = las_vertical(feet_us)
    assert v.declared and v.unit == "US survey foot" and abs(v.to_metre - FT_US) < 1e-15 and v.epsg == 6360
    assert abs(las_vertical(feet).to_metre - FT) < 1e-15
    for path in (plain, metre, feet_us, feet):
        z = read_las(path).z
        assert np.allclose(np.sort(z), np.sort(cloud.z), atol=0.002), path     # 0.001 ft steps in the file
    assert np.array_equal(read_las(plain).z, read_las(metre).z), "metres are not touched"
    raw = read_las(feet_us, z_to_metre=1.0).z
    assert abs(float(raw.max()) - 130.0 / FT_US) < 0.01, "a factor given is used instead of the header's"
    # the record of the run and the note
    used, rec = cli.resolve_vertical([feet_us], None)
    assert rec["converted"] and rec["unit"] == "US survey foot" and rec["vertical_epsg"] == 6360
    assert "converted to metres" in rec["note"] and "NAVD88 height (ftUS)" in rec["note"]
    used, rec = cli.resolve_vertical([plain], None)
    assert not rec["converted"] and not rec["declared"] and "taken to be in metres" in rec["note"]
    used, rec = cli.resolve_vertical([metre], None)
    assert not rec["converted"] and rec["declared"] and "in metres" in rec["note"]
    # one vertical datum, heights in metres in one file and in feet in two others: each file is
    # read with its own unit, and the record names the unit and the factor of each
    heights, rec = cli.resolve_vertical([metre, feet_us, feet], None)
    assert rec["mixed_units"] and rec["converted"] and rec["vertical_datum_epsg"] == 5103
    assert [(f["file"], f["unit"], f["vertical_epsg"]) for f in rec["files"]] == [
        ("metre.las", "metre", 5703), ("feet_us.las", "US survey foot", 6360), ("feet.las", "foot", 8228)]
    assert heights.factor(metre) == 1.0 and abs(heights.factor(feet_us) - FT_US) < 1e-15
    assert abs(heights.factor(feet) - FT) < 1e-15
    for words in ("do not have their heights in one unit", "metre.las: metre", "feet_us.las: US survey foot",
                  "converted to metres with its own unit"):
        assert words in rec["note"], (words, rec["note"])
    assert las_vertical(metre).same_datum(las_vertical(feet_us)) and las_vertical(metre).datum_code == 5103
    # a vertical CRS in some files only: accepted, with a warning that names the others
    heights, rec = cli.resolve_vertical([metre, plain], None)
    assert rec["without_vertical_crs"] == ["plain.las"] and not rec["mixed_units"]
    for words in ("These files name no vertical CRS: plain.las", "is read in the unit of X and Y, metre",
                  "taken to be on the vertical datum of the other files, North American Vertical Datum 1988",
                  "Check that this is so"):
        assert words in rec["warning"], (words, rec["warning"])
    heights, rec = cli.resolve_vertical([plain, feet_us], None)
    assert heights.factor(plain) == 1.0 and abs(heights.factor(feet_us) - FT_US) < 1e-15 and rec["mixed_units"]
    assert "warning" not in cli.resolve_vertical([plain], None)[1]
    # two vertical datums: refused with the files named, and the way out
    ngvd = _las_with_crs(tmp_path / "ngvd29.las", cloud, vertical=5702, z_factor=FT_US)
    _raises(lambda: cli.resolve_vertical([metre, ngvd, feet_us], None), "do not have the same vertical datum",
            "North American Vertical Datum 1988 (EPSG:5103): metre.las, feet_us.las",
            "National Geodetic Vertical Datum 1929 (EPSG:5102): ngvd29.las", "--crs-override",
            "'The CRS in the file is wrong'")
    assert not las_vertical(metre).same_datum(las_vertical(ngvd))
    # --crs-override: the header is declared wrong, Z is read as metres and the record says so
    used, rec = cli.resolve_vertical([feet_us], 32631, override=True)
    assert used.first.to_metre == 1.0 and "feet_us.las" in rec["header_not_used"] and "not used" in rec["note"]
    # a CRS of three axes: the unit of the third one
    from pyproj import CRS
    v = crs_vertical(CRS.from_epsg(32631).to_3d())
    assert v.declared and v.metric

    # GeoTIFF keys of a file without a WKT record, and units that cannot be determined
    class GeoKeyDirectoryVlr:
        def __init__(self, keys):
            self.geo_keys = [type("Key", (), dict(id=k, tiff_tag_location=0, value_offset=val))()
                             for k, val in keys.items()]

    class Header:
        def __init__(self, keys, crs=None):
            self.vlrs, self.evlrs, self._crs = [GeoKeyDirectoryVlr(keys)], [], crs

        def parse_crs(self):
            return self._crs

    utm = CRS.from_epsg(32631)
    assert abs(header_vertical(Header({3072: 32631, 4099: 9003}, utm), "k.las").to_metre - FT_US) < 1e-15
    v = header_vertical(Header({3072: 32631, 4096: 8228}, utm), "k.las")
    assert abs(v.to_metre - FT) < 1e-15 and v.epsg == 8228
    assert header_vertical(Header({3072: 32631, 4096: 5703, 4099: 9001}, utm), "k.las").metric
    assert not header_vertical(Header({3072: 32631}, utm), "k.las").declared
    assert not header_vertical(Header({3072: 32631, 4096: 32767}, utm), "k.las").declared
    for keys, words in (({3072: 32631, 4096: 6360, 4099: 9001}, ("two different units", "US survey foot")),
                        ({3072: 32631, 4099: 9102}, ("9102", "not a known unit of length")),
                        ({3072: 32631, 4096: 4326}, ("EPSG:4326", "cannot be determined"))):
        try:
            header_vertical(Header(keys, utm), "k.las")
        except LasFileError as ex:
            for w in words + ("k.las", "The CRS in the file is wrong"):
                assert w in str(ex), (w, str(ex))
        else:
            raise AssertionError(keys)
    odd = CRS.from_wkt('COMPOUNDCRS["odd",' + utm.to_wkt() + ',VERTCRS["odd heights",VDATUM["d"],CS[vertical,1],'
                       'AXIS["up",up,LENGTHUNIT["unknown",0]]]]')
    try:
        header_vertical(Header({}, odd), "odd.las")
    except LasFileError as ex:
        assert "odd.las" in str(ex) and "cannot be determined" in str(ex) and "odd heights" in str(ex)
    else:
        raise AssertionError("a unit of length 0 was accepted")
    assert Vertical().same(Vertical()) and not las_vertical(metre).same(las_vertical(feet_us))
    # a vertical CRS written with its geoid grid (WKT 1, as many files carry it): the unit, the
    # code and the datum are those of the CRS inside
    grid = CRS.from_wkt(
        'COMPD_CS["scene + NAVD88 height (ftUS)",' + utm.to_wkt("WKT1_GDAL") + ',VERT_CS["NAVD88 height (ftUS)",'
        'VERT_DATUM["North American Vertical Datum 1988",2005,EXTENSION["PROJ4_GRIDS","us_noaa_g2018u0.tif"],'
        'AUTHORITY["EPSG","5103"]],UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],'
        'AXIS["Gravity-related height",UP],AUTHORITY["EPSG","6360"]]]')
    v = crs_vertical(grid)
    assert v.declared and v.epsg == 6360 and v.datum == "North American Vertical Datum 1988"
    assert v.datum_code == 5103 and abs(v.to_metre - FT_US) < 1e-12 and v.same_datum(las_vertical(metre))


def test_tiles_are_read_each_with_its_own_unit_of_z_and_two_datums_are_refused(tmp_path):
    from footprints.cli import SetReader, resolve_vertical
    west = _cloud(0, 0, 100, 100, n=3000, seed=1)
    east = _cloud(100, 0, 200, 100, n=3000, seed=2)
    west.z[:] = 50.0
    east.z[:] = 50.0
    a = _las_with_crs(tmp_path / "a_metre.las", west, vertical=5703)
    b = _las_with_crs(tmp_path / "b_metre.las", east, vertical=5703)
    c = _las_with_crs(tmp_path / "b_feet.las", east, vertical=6360, z_factor=FT_US)
    d = _las(tmp_path / "b_plain.las", east)
    window = (X0 - 10, Y0 - 10, X0 + 210, Y0 + 110)
    index = tile_set.plan([dict(id="a", path=a), dict(id="b", path=b)])
    assert index["z_unit"]["unit"] == "metre" and not index["z_unit"]["converted"]
    assert not index["z_unit"]["mixed_units"] and "warning" not in index["z_unit"]
    # the same vertical datum, metres in one tile and feet in the other: accepted, each tile
    # read with its own unit, whichever tile is the one extracted
    index = tile_set.plan([dict(id="a", path=a), dict(id="c", path=c)])
    z = index["z_unit"]
    assert z["mixed_units"] and z["converted"] and z["vertical_datum_epsg"] == 5103
    assert [(f["file"], f["unit"], round(f["to_metre"], 6)) for f in z["files"]] == [
        ("a_metre.las", "metre", 1.0), ("b_feet.las", "US survey foot", 0.304801)]
    assert "the tiles do not have their heights in one unit" in z["note"]
    for tile in (a, c):
        heights, _rec = resolve_vertical([tile], None)
        got = SetReader(index, window, None, heights.first)(window)
        assert len(got) == 6000 and np.allclose(got.z, 50.0, atol=0.001), tile
    # a vertical CRS in one tile only: accepted, with a warning naming the other
    index = tile_set.plan([dict(id="a", path=a), dict(id="d", path=d)])
    z = index["z_unit"]
    assert z["without_vertical_crs"] == ["b_plain.las"]
    for words in ("These tiles name no vertical CRS: b_plain.las", "the unit of X and Y, metre",
                  "the vertical datum of the other tiles, North American Vertical Datum 1988 (EPSG:5103)"):
        assert words in z["warning"], (words, z["warning"])
    heights, _rec = resolve_vertical([d], None)
    got = SetReader(index, window, None, heights.first)(window)
    assert len(got) == 6000 and np.allclose(got.z, 50.0, atol=0.001)
    # two vertical datums: refused with the tiles named and the way out; nothing is written
    n = _las_with_crs(tmp_path / "b_ngvd29.las", east, vertical=5702, z_factor=FT_US)
    _raises(lambda: tile_set.plan([dict(id="a", path=a), dict(id="n", path=n)]),
            "The tiles do not have the same vertical datum",
            "North American Vertical Datum 1988 (EPSG:5103): a_metre.las",
            "National Geodetic Vertical Datum 1929 (EPSG:5102): b_ngvd29.las",
            "Heights cannot be brought from one vertical datum to another", "'The CRS in the file is wrong'")
    listing = tmp_path / "tiles.json"
    listing.write_text(json.dumps([dict(id="a", path=a), dict(id="n", path=n)]))
    assert tile_set.main(["--tiles", str(listing), "--out", str(tmp_path / "i.json")]) == 2
    assert not (tmp_path / "i.json").exists()
    # the way out: the CRS of the files declared wrong, and the set is planned
    index = tile_set.plan([dict(id="a", path=a), dict(id="n", path=n)], epsg=32631, override=True)
    assert not index["z_unit"]["mixed_units"] and index["z_unit"]["header_not_used"]
    # the reader of a set refuses a tile on another datum than the tile extracted
    index = tile_set.plan([dict(id="a", path=a), dict(id="c", path=c)])
    other = dict(index, tiles=[dict(t, path=(n if t["id"] == "c" else t["path"])) for t in index["tiles"]])
    heights, _rec = resolve_vertical([a], None)
    _raises(lambda: SetReader(other, window, None, heights.first)(window), "do not have the same vertical datum",
            "b_ngvd29.las", "National Geodetic Vertical Datum 1929")


def test_a_vertical_axis_pointing_down_is_read_as_heights(tmp_path):
    """GEO-10: a vertical CRS that measures depth (EPSG:6357 NAVD88 depth, EPSG:6358 in US
    survey feet, EPSG:5715 MSL depth) has Z growing downwards. Its heights are -Z times the
    unit: the reader gives the heights of the twin whose axis points up, alone, mixed with up
    files on one datum, and through the reader of a set; the record says which file points
    down. The GeoTIFF vertical CRS key says the direction too."""
    from footprints import cli
    from footprints.cli import SetReader, resolve_vertical
    from footprints.io_las import header_vertical, las_vertical, read_las
    from pyproj import CRS
    west = _cloud(0, 0, 100, 100, n=3000, seed=21)
    east = _cloud(100, 0, 200, 100, n=3000, seed=22)
    west.z[:] = np.linspace(40.0, 60.0, len(west))
    east.z[:] = np.linspace(40.0, 60.0, len(east))
    up = _las_with_crs(tmp_path / "a_up.las", west, vertical=5703)
    down = _las_with_crs(tmp_path / "a_down.las", west, vertical=6357, z_factor=-1.0)
    down_ft = _las_with_crs(tmp_path / "a_down_ft.las", west, vertical=6358, z_factor=-FT_US)
    east_down = _las_with_crs(tmp_path / "b_down.las", east, vertical=6357, z_factor=-1.0)
    import laspy
    assert float(np.asarray(laspy.read(down).z).max()) < -39.0, "the file holds depths"
    v = las_vertical(down)
    assert v.declared and v.down and v.axis == "down" and v.factor == -1.0 and v.epsg == 6357
    assert "axis pointing down" in v.label() and v.record()["axis"] == "down"
    v = las_vertical(down_ft)
    assert v.down and abs(v.factor + FT_US) < 1e-15 and v.unit == "US survey foot"
    assert not las_vertical(up).down and las_vertical(up).factor == 1.0
    assert las_vertical(up).same_datum(las_vertical(down)), "one datum, two directions"
    assert not las_vertical(up).same(las_vertical(down)), "a depth is not the same vertical CRS"
    reference = np.sort(read_las(up).z)
    for path in (down, down_ft):
        assert np.allclose(np.sort(read_las(path).z), reference, atol=0.002), path
    assert float(read_las(down, z_to_metre=1.0).z.max()) < 0, "a factor given is used as it is"
    # alone: the record and the note say the axis points down
    heights, rec = resolve_vertical([down], None)
    assert heights.factor(down) == -1.0 and rec["down"] and rec["axis"] == "down"
    assert rec["converted"] and rec["files_pointing_down"] == ["a_down.las"]
    assert "points down" in rec["note"] and "read as -Z" in rec["note"] and "pointing up" in rec["note"]
    units = cli.units_record("metre", 1.0, rec)
    assert units["z_axis"] == "down" and "read as -Z" in units["heights"]
    heights, rec = resolve_vertical([down_ft], None)
    assert "converted from US survey foot to metres" in rec["note"]
    # up and down on one datum: accepted, each file with its own direction
    heights, rec = resolve_vertical([up, down, down_ft], None)
    assert rec["mixed_units"] and rec["down"] and rec["axis"] is None
    assert heights.factor(up) == 1.0 and heights.factor(down) == -1.0
    assert abs(heights.factor(down_ft) + FT_US) < 1e-15
    assert sorted(rec["files_pointing_down"]) == ["a_down.las", "a_down_ft.las"]
    for words in ("do not have their heights in one unit and on one vertical axis direction",
                  "a_up.las: metre", "a_down.las: metre", "vertical axis pointing down (depth): heights are -Z",
                  "with its own unit and direction of the vertical axis", "pointing up"):
        assert words in rec["note"], (words, rec["note"])
    heights, rec = resolve_vertical([up, down], None)
    assert "do not have their heights on one vertical axis direction" in rec["note"]
    assert rec["unit"] == "metre" and rec["to_metre"] == 1.0 and rec["axis"] is None
    # a set of tiles, one pointing up and one pointing down: the reader gives heights
    window = (X0 - 10, Y0 - 10, X0 + 210, Y0 + 110)
    index = tile_set.plan([dict(id="a", path=up), dict(id="b", path=east_down)])
    z = index["z_unit"]
    assert z["mixed_units"] and z["down"] and z["files_pointing_down"] == ["b_down.las"]
    for tile in (up, east_down):
        heights, _rec = resolve_vertical([tile], None)
        got = SetReader(index, window, None, heights.first)(window)
        assert len(got) == 6000 and 39.99 < float(got.z.min()) and float(got.z.max()) < 60.01, tile

    # GeoTIFF keys: the vertical CRS key gives the direction, the unit key alone does not
    class GeoKeyDirectoryVlr:
        def __init__(self, keys):
            self.geo_keys = [type("Key", (), dict(id=k, tiff_tag_location=0, value_offset=val))()
                             for k, val in keys.items()]

    class Header:
        def __init__(self, keys, crs=None):
            self.vlrs, self.evlrs, self._crs = [GeoKeyDirectoryVlr(keys)], [], crs

        def parse_crs(self):
            return self._crs

    utm = CRS.from_epsg(32631)
    v = header_vertical(Header({3072: 32631, 4096: 5715, 4099: 9001}, utm), "k.las")
    assert v.down and v.factor == -1.0 and v.epsg == 5715
    assert not header_vertical(Header({3072: 32631, 4099: 9001}, utm), "k.las").down
    assert not header_vertical(Header({3072: 32631, 4096: 5714}, utm), "k.las").down


def test_coordinates_in_feet_are_read_and_planned_as_their_twin_in_metres(tmp_path):
    """X, Y and Z in US survey feet (a CRS in feet with no vertical CRS: Z is in the unit of X
    and Y): the reader gives metres, the planner of a set works in the unit of the tiles with its
    distances in metres, and the reader of a set gives the points of the twin in metres."""
    from footprints import cli
    from footprints.io_las import read_las
    rng = np.random.default_rng(11)
    n = 6000
    x, y = rng.uniform(0, 200, n), rng.uniform(0, 100, n)
    full = PointCloud(XM + x, YM + y, rng.uniform(20, 30, n), np.full(n, 2, np.uint8), np.ones(n, np.uint8),
                      np.ones(n, np.uint8))
    lx = full.x - XM
    parts = {"w": full.subset(lx < 110), "e": full.subset(lx >= 90)}            # 20 m of overlap
    metre = {k: _las_with_crs(tmp_path / f"{k}_m.las", pc, horizontal=E_M) for k, pc in parts.items()}
    feet = {k: _las_with_crs(tmp_path / f"{k}_ft.las", pc, horizontal=E_FT, xy_factor=FT_US, z_factor=FT_US)
            for k, pc in parts.items()}
    a, b = read_las(metre["w"]), read_las(feet["w"])
    assert len(a) == len(b) and np.allclose(a.x, b.x, atol=0.001) and np.allclose(a.y, b.y, atol=0.001)
    assert np.allclose(a.z, b.z, atol=0.001), "Z is in the unit of X and Y when the header names none"
    window = (XM + 20, YM + 20, XM + 60, YM + 60)
    assert len(read_las(feet["w"], bbox=window)) == len(read_las(metre["w"], bbox=window)) > 0, "the box is in metres"
    _wkt, rec = cli.resolve_crs([feet["w"]], None, None)
    assert rec["xy_unit"] == "US survey foot" and abs(rec["xy_to_metre"] - FT_US) < 1e-15
    used, z_rec = cli.resolve_vertical([feet["w"]], None, xy=(rec["xy_unit"], rec["xy_to_metre"]))
    assert not z_rec["declared"] and z_rec["converted"] and abs(used.first.to_metre - FT_US) < 1e-15
    assert "unit of X and Y" in z_rec["note"]
    # degrees are refused
    geographic = _las_with_crs(tmp_path / "geo.las", parts["w"], horizontal=4326)
    _raises(lambda: cli.resolve_crs([geographic], None, None), "not a projected CRS in metres or in feet", "degree")
    # the planner: the index of the feet set is the index of the metre set, in feet
    im = tile_set.plan([dict(id=k, path=p) for k, p in metre.items()])
    ift = tile_set.plan([dict(id=k, path=p) for k, p in feet.items()])
    assert im["xy_to_metre"] == 1.0 and abs(ift["xy_to_metre"] - FT_US) < 1e-15 and ift["xy_unit"] == "US survey foot"
    for tm, tf in zip(im["tiles"], ift["tiles"]):
        assert tm["id"] == tf["id"] and tm["neighbours"] == tf["neighbours"] and tm["points"] == tf["points"]
        for key in ("bounds", "core", "claim"):
            assert np.allclose(np.array(tf[key]) * FT_US, tm[key], atol=0.002), (key, tm[key], tf[key])
    assert im["point_reads"] == ift["point_reads"]
    # a gap is measured in metres in both
    gm = tile_set.find_gaps([dict(id="a", path="a.las", bounds=[0, 0, 85, 100]),
                             dict(id="b", path="b.las", bounds=[97, 0, 200, 100])], 1.0)
    gf = tile_set.find_gaps([dict(id="a", path="a.las", bounds=[0, 0, 85 / FT_US, 100 / FT_US]),
                             dict(id="b", path="b.las", bounds=[97 / FT_US, 0, 200 / FT_US, 100 / FT_US])],
                            1.0 / FT_US)
    assert len(gm) == len(gf) == 1 and abs(gf[0]["width"] * FT_US - gm[0]["width"]) < 1e-9
    # the reader of a set: every point once, in metres
    everything = (XM - 10, YM - 10, XM + 210, YM + 110)
    vm, _r = cli.resolve_vertical([metre["w"]], None)
    got_m = cli.SetReader(im, everything, None, vm.first)(everything)
    got_f = cli.SetReader(ift, everything, None, used.first, xy_to_metre=ift["xy_to_metre"])(everything)
    assert len(got_m) == len(got_f) == n
    from scipy.spatial import cKDTree
    distance, twin = cKDTree(np.column_stack([got_f.x, got_f.y])).query(np.column_stack([got_m.x, got_m.y]))
    assert distance.max() < 0.002 and len(np.unique(twin)) == n, "every point has its twin, 1 mm away at most"
    assert np.abs(got_m.z - got_f.z[twin]).max() < 0.002


def test_layers_in_feet_are_assembled_audited_and_queued_as_their_twin_in_metres(tmp_path):
    """The assembly, the audit and the worklist measure in metres. The same objects in a CRS in
    metres and in its twin in feet: the same objects are removed and cut, the geometry written
    is in the unit of its CRS, and every attribute (areas in square metres) is the same."""
    import assemble_mosaic as M
    import coverage_audit
    import finish
    from _bundle import scaled
    BM = lambda x0, y0, x1, y1: box(XM + x0, YM + y0, XM + x1, YM + y1)     # noqa: E731

    def objects():
        return ([_obj("west_1", BM(60, 0, 104, 20)), _obj("west_2", BM(10, 40, 30, 60), ("TILE_EDGE",))],
                [_obj("east_1", BM(101, 8, 103, 10)), _obj("east_2", BM(100, 18, 130, 40), ("GLASS_SUSPECT",)),
                 _obj("east_3", BM(150, 0, 170, 20))])

    def in_feet(objs):
        for o in objs:
            o["geom_roof"], o["geom_wall"] = scaled(o["geom_roof"], 1 / FT_US), scaled(o["geom_wall"], 1 / FT_US)
        return objs

    out = {}
    for unit, crs, convert in (("m", f"EPSG:{E_M}", lambda o: o), ("ft", f"EPSG:{E_FT}", in_feet)):
        folder = tmp_path / unit
        folder.mkdir()
        west, east = objects()
        k = 1.0 if unit == "m" else 1 / FT_US
        tiles = [_bundle(folder / "west.gpkg", convert(west), crs=crs,
                         rejected=[("west_x", scaled(BM(1, 1, 2, 2), k))]),
                 _bundle(folder / "east.gpkg", convert(east), crs=crs)]
        stats = M.deliver(folder / "set", "S", tiles)
        # a roof of building points without any output, 120 m further north: found by the audit
        rng = np.random.default_rng(3)
        n = 4000
        px, py = rng.uniform(40, 60, n), rng.uniform(120, 135, n)
        cloud = PointCloud(XM + px, YM + py, np.full(n, 10.0), np.full(n, 6, np.uint8), np.ones(n, np.uint8),
                           np.ones(n, np.uint8))
        points = _las_with_crs(folder / "points.las", cloud, horizontal=E_M if unit == "m" else E_FT,
                               xy_factor=1.0 if unit == "m" else FT_US, z_factor=1.0 if unit == "m" else FT_US)
        final = folder / "set" / "S_delivery.gpkg"
        assert finish.main(["--delivery", str(folder / "set" / "S.gpkg"), "--points", points, "--final", str(final),
                            "--audit"]) == 0
        out[unit] = (stats, final)
    (sm, fm), (sf, ff) = out["m"], out["ft"]
    for key in ("objects_in", "objects_out", "removed_contained", "clipped", "parts_added", "changed"):
        assert sm[key] == sf[key], (key, sm[key], sf[key])
    assert sm["removed_contained"] == 1 and sm["clipped"] == 1
    for layer in ("roof_outline", "wall_footprint", "rejected_groups", "review_queue"):
        gm, gf = gpd.read_file(fm, layer=layer), gpd.read_file(ff, layer=layer)
        assert gm.crs.to_epsg() == E_M and gf.crs.to_epsg() == E_FT, layer
        assert len(gm) == len(gf) > 0, layer
        key = "bid" if "bid" in gm else ("task_id" if "task_id" in gm else "id")
        assert list(gm[key]) == list(gf[key]), layer
        back = scaled(gf, FT_US)
        for a, b in zip(gm.geometry, back.geometry):
            assert a.symmetric_difference(b).area < 1e-6 * max(a.area, 1.0), layer
        for column in gm.columns:
            if column == "geometry":
                continue
            for a, b in zip(gm[column], gf[column]):
                if isinstance(a, float) and isinstance(b, float):
                    assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 * max(1.0, abs(a)), (layer, column, a, b)
                else:
                    assert a == b or (a is None and b is None), (layer, column, a, b)
    roof = gpd.read_file(ff, layer="roof_outline")
    cut = roof[roof["bid"] == "east_2_00"].iloc[0]
    assert abs(cut["area_roof"] - (660 - 8)) < 1e-6, "square metres, although the layer is in feet"
    assert abs(cut.geometry.area * FT_US ** 2 - cut["area_roof"]) < 1e-6
    rejected = gpd.read_file(ff, layer="rejected_groups")
    patch = rejected[rejected["reason"] == coverage_audit.AUDIT_REASON]
    assert len(patch) == 1 and 250 < patch.iloc[0]["area"] < 350, "the patch found by the audit, in 1 m cells"
    centre = scaled(patch.iloc[0].geometry, FT_US).centroid
    assert abs(centre.x - (XM + 50)) < 2 and abs(centre.y - (YM + 127.5)) < 2
    queue = gpd.read_file(ff, layer="review_queue")
    row = queue[queue["task_id"] == "bld:east_2_00"].iloc[0]
    assert abs(row["area"] - row.geometry.area * FT_US ** 2) < 1e-6 and row["area"] < 700


# ----------------------------------------------------------------------------- the reviewer's notes survive a new run
def _flagged_bundle(path, with_east=True, crs="EPSG:32631"):
    objs = [_obj("west_1", B(0, 0, 20, 10), ("TILE_EDGE",)), _obj("west_2", B(30, 0, 50, 10), ("TILE_EDGE",)),
            _obj("west_3", B(60, 0, 80, 10))]
    if with_east:
        objs.append(_obj("east_1", B(110, 0, 130, 10), ("TILE_EDGE",)))
    return _bundle(path, objs, crs=crs, rejected=[("west_x", B(1, 20, 2, 21))])


def _queue(path, layer="review_queue"):
    g = gpd.read_file(path, layer=layer)
    return {t: (s, "" if n is None else n) for t, s, n in zip(g["task_id"], g["status"], g["note"])}


def _annotate(path, task, status, note):
    """Write a status and a note into one task of the worklist, as a reviewer does in QGIS (the
    layer is written again with the two values changed; every other layer stays)."""
    g = gpd.read_file(path, layer="review_queue")
    rows = g.index[g["task_id"] == task]
    assert len(rows) == 1, task
    g.loc[rows, "status"], g.loc[rows, "note"] = status, note
    g.to_file(path, layer="review_queue", driver="GPKG", engine="pyogrio")
    assert _queue(path)[task] == (status, note)


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finish(*arguments):
    import finish
    return finish.main([str(a) for a in arguments])


NOTE = "Measured on site: 12.40 m, façade OK"


def test_a_delivery_built_elsewhere_takes_over_the_notes_of_the_delivery_it_replaces(tmp_path):
    """A set of tiles is finished in a work folder, where no earlier worklist is: finish.py
    --previous names the delivery in place. The same task keeps its status and its exact note; a
    task that no longer exists goes to review_queue_closed with its note; the earlier delivery is
    only read; an earlier delivery in another CRS is refused."""
    import review_queue
    bundle = _flagged_bundle(tmp_path / "set.gpkg")
    delivered = tmp_path / "out" / "set_delivery.gpkg"
    assert _finish("--delivery", bundle, "--points", "unused.las", "--final", delivered) == 0
    first = _queue(delivered)
    assert {"bld:west_1_00", "bld:west_2_00", "bld:east_1_00"} <= set(first), first
    assert all(state == ("open", "") for state in first.values())
    _annotate(delivered, "bld:west_1_00", "closed", NOTE)
    _annotate(delivered, "bld:east_1_00", "closed", "Demolished in 2025")
    before = _sha(delivered)
    # the identical job, finished in a work folder
    work = tmp_path / "work"
    work.mkdir()
    again = _flagged_bundle(work / "set.gpkg")
    final = work / "set_delivery.gpkg"
    assert _finish("--delivery", again, "--points", "unused.las", "--final", final, "--previous", delivered) == 0
    second = _queue(final)
    assert second["bld:west_1_00"] == ("closed", NOTE)
    assert second["bld:east_1_00"] == ("closed", "Demolished in 2025")
    assert set(second) == set(first) and second["bld:west_2_00"] == ("open", "")
    assert _sha(delivered) == before, "the earlier delivery is only read"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["set_delivery.gpkg"]
    # without --previous the notes are lost (what a set of tiles did before)
    lost = work / "lost_delivery.gpkg"
    assert _finish("--delivery", again, "--points", "unused.las", "--final", lost) == 0
    assert _queue(lost)["bld:west_1_00"] == ("open", "")
    # a changed job: the east tile is gone. Its task is retired with its note, the others stay
    changed_work = tmp_path / "work2"
    changed_work.mkdir()
    changed = _flagged_bundle(changed_work / "set.gpkg", with_east=False)
    final2 = changed_work / "set_delivery.gpkg"
    assert _finish("--delivery", changed, "--points", "unused.las", "--final", final2, "--previous", final) == 0
    third = _queue(final2)
    assert "bld:east_1_00" not in third
    assert third["bld:west_1_00"] == ("closed", NOTE) and third["bld:west_2_00"] == ("open", "")
    closed = gpd.read_file(final2, layer="review_queue_closed")
    row = closed[closed["task_id"] == "bld:east_1_00"].iloc[0]
    assert (row["status"], row["note"], row["closed_why"]) == ("closed", "Demolished in 2025", review_queue.GONE)
    # the object comes back: its task is in the queue again, with its note
    final3 = tmp_path / "work3" / "set_delivery.gpkg"
    assert _finish("--delivery", again, "--points", "unused.las", "--final", final3, "--previous", final2) == 0
    assert _queue(final3)["bld:east_1_00"] == ("closed", "Demolished in 2025")
    # an earlier delivery in another CRS: refused, nothing written
    other = tmp_path / "other"
    other.mkdir()
    b32 = _flagged_bundle(other / "set.gpkg", crs="EPSG:32632")
    _raises(lambda: _finish("--delivery", b32, "--points", "unused.las", "--final", other / "set_delivery.gpkg",
                            "--previous", delivered),
            "different CRSs", "earlier delivery", "EPSG:32631", "EPSG:32632")
    assert not (other / "set_delivery.gpkg").exists()
    # the planner of a set says so before any tile is extracted
    _raises(lambda: tile_set.check_previous(delivered, "EPSG:32632"), "set_delivery.gpkg", "another CRS",
            "EPSG:32631", "EPSG:32632", "could not be carried over")
    tile_set.check_previous(delivered, "EPSG:32631")
    tile_set.check_previous(tmp_path / "none.gpkg", "EPSG:32631")


def test_a_run_into_the_same_file_still_takes_over_its_notes(tmp_path):
    """One file: the final delivery is written where the earlier one is, and takes over its notes."""
    bundle = _flagged_bundle(tmp_path / "one.gpkg")
    final = tmp_path / "one_delivery.gpkg"
    assert _finish("--delivery", bundle, "--points", "unused.las", "--final", final) == 0
    _annotate(final, "bld:west_1_00", "closed", NOTE)
    assert _finish("--delivery", bundle, "--points", "unused.las", "--final", final) == 0
    assert _queue(final)["bld:west_1_00"] == ("closed", NOTE)


def test_a_note_is_not_carried_to_another_object_that_got_the_same_id(tmp_path):
    """The id of an object is its tile and the number of its group of points. When the points
    change, another object can get the id an earlier one had: the note written for the earlier
    object is not given to it. It is kept in review_queue_closed, with the reason."""
    import review_queue
    first = _bundle(tmp_path / "a.gpkg", [_obj("t_1", B(0, 0, 20, 10), ("TILE_EDGE",)),
                                          _obj("t_2", B(100, 0, 120, 10), ("TILE_EDGE",))])
    final = tmp_path / "t_delivery.gpkg"
    assert _finish("--delivery", first, "--points", "unused.las", "--final", final) == 0
    _annotate(final, "bld:t_1_00", "closed", NOTE)
    _annotate(final, "bld:t_2_00", "closed", "Second")
    # the object t_1 is gone and the object that was t_2 is t_1 now; t_2 is a new object nearby
    second = _bundle(tmp_path / "b.gpkg", [_obj("t_1", B(100, 0, 120, 10), ("TILE_EDGE",)),
                                           _obj("t_2", B(104, 2, 130, 9), ("TILE_EDGE",))])
    assert _finish("--delivery", second, "--points", "unused.las", "--final", final) == 0
    now = _queue(final)
    assert now["bld:t_1_00"] == ("open", ""), "the note of the object at 0-20 m is not given to the one at 100 m"
    assert now["bld:t_2_00"] == ("closed", "Second"), "same id, same place: carried"
    closed = gpd.read_file(final, layer="review_queue_closed")
    (row,) = [r for _, r in closed.iterrows() if r["note"] == NOTE]
    assert row["task_id"].startswith("bld:t_1_00@") and row["status"] == "closed"
    assert row["closed_why"] == review_queue.MOVED
    # a third run keeps both
    assert _finish("--delivery", second, "--points", "unused.las", "--final", final) == 0
    assert _queue(final)["bld:t_1_00"] == ("open", "")
    assert NOTE in set(gpd.read_file(final, layer="review_queue_closed")["note"])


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
