"""Checks of the Building footprints tool on point clouds in feet, in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on QGIS 4):

    python-qgis.bat tests/qgis_footprints_units_checks.py [WORKDIR]

The scene of tests/footprints_mosaic_scene.py (300 x 300 m, twelve buildings, cut into 2 x 2
tiles with 20 m of overlap) is written twice: in metres, in NAD83 / New York Long Island
(EPSG:32118), and as its twin in US survey feet, in NAD83 / New York Long Island (ftUS)
(EPSG:2263), the same projection in feet. The twin holds the same point records: the same
integers, with scales and offsets divided by the foot, so that its coordinates multiplied by
the foot are those of the scene in metres up to the last digits of a double.

The tool measures in metres. For one file and for the set of four tiles, the result on the twin
in feet, with its coordinates multiplied by the foot, must be the result in metres: the same
buildings with the same ids and flags, an IoU of at least 0.999 for every wall footprint and
roof outline, and every attribute equal within rounding (relative difference under 1e-6). The
layers of the twin are in its CRS, in feet; its attributes are in metres.

One thing is not a matter of units and is allowed for: a point lying exactly on a line the
tool cuts at (the edge of a window, the line between two tiles) can fall on the other side
when its coordinate changes in the last digit of a double, which a conversion does. The same
set in metres with its coordinates moved by one step of a double (6e-11 m) shows it too. A
building whose number of roof or facade points differs between the two runs (by two points at
most; two buildings at most) is listed on the TWIN line, and its attributes may differ by a
relative 1e-3; every other building is held to 1e-6.

Also checked: a file in metres whose heights are in feet (a vertical CRS in US survey feet)
gives the heights of the file in metres. A set of four tiles whose heights are in metres, in US
survey feet, in international feet (three vertical CRSs on one vertical datum) and, for the
fourth, without a vertical CRS, gives the result of the set in metres, with a warning naming
the tile without a vertical CRS. Tiles on two vertical datums, tiles in metres with tiles in
feet for X and Y, and a unit of Z that cannot be determined are refused, with the reason.

The largest differences measured are printed on lines starting with "TWIN". WORKDIR,
ALC_TOOLS_WORK and ALC_TOOLS_TESTS are as in qgis_footprints_mosaic_checks.py, whose helpers
are used here.
"""
import os
import sys
from pathlib import Path

# QGIS first (see qgis_footprints_rerun_checks.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qgis_footprints_mosaic_checks as q  # noqa: E402  (starts QGIS and registers the provider)

from qgis.core import QgsProcessingException, QgsVectorLayer  # noqa: E402

import json  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

WORK = q.WORK
TESTS = Path(__file__).resolve().parent
SCENE = TESTS / "footprints_mosaic_scene.py"
FOOT = 1200.0 / 3937.0                      # the US survey foot, in metres
METRES, FEET, HEIGHT_FEET = 32118, 2263, 6360
# vertical CRSs on the North American Vertical Datum 1988: heights in metres, in international
# feet; and one on another datum, the National Geodetic Vertical Datum 1929 (US survey feet)
HEIGHT_METRES, HEIGHT_INTERNATIONAL_FEET, HEIGHT_OTHER_DATUM = 5703, 8228, 5702
NAMES = ("sw", "se", "nw", "ne")
LAYERS = ("wall_footprint", "roof_outline")

_COMPARE = """
import json, sys
import numpy as np
import geopandas as gpd
import pyogrio
import shapely
a, b, factor = sys.argv[1], sys.argv[2], float(sys.argv[3])
out = dict(layers={}, attributes={}, attributes_touched={}, touched=[], other=[])
# buildings whose number of points differs: a point on a line the tool cuts at fell on the other side
touched = set()
ra, rb = gpd.read_file(a, layer="roof_outline"), gpd.read_file(b, layer="roof_outline")
if len(ra) == len(rb) and list(ra["bid"]) == list(rb["bid"]):
    for bid, r0, r1, w0, w1 in zip(ra["bid"], ra["n_pts_roof"], rb["n_pts_roof"], ra["n_pts_wall"], rb["n_pts_wall"]):
        if r0 != r1 or w0 != w1:
            touched.add(bid)
            out["touched"].append(dict(bid=bid, n_pts_roof=[int(r0), int(r1)], n_pts_wall=[int(w0), int(w1)]))
names_a = sorted(str(r[0]) for r in pyogrio.list_layers(a))
names_b = sorted(str(r[0]) for r in pyogrio.list_layers(b))
out["layer_names"] = [names_a, names_b]
for layer in names_a:
    if layer not in names_b:
        continue
    ga, gb = gpd.read_file(a, layer=layer), gpd.read_file(b, layer=layer)
    key = next((k for k in ("bid", "task_id", "id") if k in ga.columns), None)
    entry = dict(n=[len(ga), len(gb)], crs=[ga.crs.to_epsg(), gb.crs.to_epsg()], ids_same=False)
    out["layers"][layer] = entry
    if len(ga) != len(gb):
        continue
    entry["ids_same"] = key is None or list(ga[key]) == list(gb[key])
    moved = shapely.transform(np.asarray(gb.geometry.values, dtype=object), lambda c: c * factor)
    # a record without area (the box of a single point) has no IoU: the same place counts as 1
    ious = [(x.intersection(y).area / x.union(y).area) if x.union(y).area > 1e-9
            else (1.0 if x.hausdorff_distance(y) < 1e-6 else 0.0) for x, y in zip(ga.geometry, moved)]
    entry["min_iou"] = min(ious) if ious else 1.0
    entry["x_range_b"] = [float(gb.total_bounds[0]), float(gb.total_bounds[2])] if len(gb) else None
    if "qa_flags" in ga.columns:
        entry["flags_same"] = list(ga["qa_flags"].fillna("")) == list(gb["qa_flags"].fillna(""))
    names = [str(v) for v in ga[key]] if key else [""] * len(ga)
    for c in ga.columns:
        if c == "geometry":
            continue
        if c not in gb.columns:
            out["other"].append(f"{layer}.{c}: missing")
            continue
        for name, x, y in zip(names, ga[c], gb[c]):
            number = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            if number(x) and number(y):
                if np.isnan(x) and np.isnan(y):
                    continue
                if np.isnan(x) != np.isnan(y):
                    # A value that became empty, or the reverse: max() would
                    # drop a NaN difference without a word.
                    out["other"].append(f"{layer}.{c}: {x!r} != {y!r}")
                    continue
                d = abs(float(x) - float(y)) / max(1.0, abs(float(x)))
                into = out["attributes_touched" if any(t in name for t in touched) else "attributes"]
                into[f"{layer}.{c}"] = max(into.get(f"{layer}.{c}", 0.0), d)
            elif not (x == y or (x is None and y is None)):
                out["other"].append(f"{layer}.{c}: {x!r} != {y!r}")
print("COMPARED " + json.dumps(out))
"""

_UNKNOWN_HEIGHT_UNIT = """
import sys
import laspy
from pyproj import CRS
las = laspy.read(sys.argv[1])
horizontal = CRS.from_epsg(int(sys.argv[3]))
crs = CRS.from_wkt('COMPOUNDCRS["scene + heights of an unknown unit",' + horizontal.to_wkt()
                   + ',VERTCRS["heights of an unknown unit",VDATUM["a datum"],CS[vertical,1],'
                   'AXIS["up",up,LENGTHUNIT["unknown",0]]]]')
header = laspy.LasHeader(point_format=las.header.point_format.id, version=str(las.header.version))
header.scales, header.offsets = las.header.scales, las.header.offsets
header.add_crs(crs)
out = laspy.LasData(header)
out.points = laspy.ScaleAwarePointRecord(las.points.array.copy(), header.point_format, header.scales, header.offsets)
out.write(sys.argv[2])
"""


# A twin whose vertical axis points down (a depth CRS): the same point records with Z negated,
# the z scale and offset divided by the unit of Z, the offset negated, and a compound CRS whose
# vertical part is `vertical`. Read back, -Z times the unit is the height of the source.
_DEPTH_TWIN = """
import sys
import numpy as np
import laspy
from pyproj import CRS
from pyproj.crs import CompoundCRS
source, twin, epsg, vertical, unit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
src = laspy.read(source)
crs = CompoundCRS(f"{CRS.from_epsg(epsg).name} + {CRS.from_epsg(vertical).name}",
                  [CRS.from_epsg(epsg), CRS.from_epsg(vertical)])
hdr = laspy.LasHeader(point_format=src.header.point_format.id, version=str(src.header.version))
hdr.scales = np.array([src.header.scales[0], src.header.scales[1], src.header.scales[2] / unit])
hdr.offsets = np.array([src.header.offsets[0], src.header.offsets[1], -src.header.offsets[2] / unit])
hdr.add_crs(crs)
out = laspy.LasData(hdr)
array = src.points.array.copy()
array["Z"] = -array["Z"]
out.points = laspy.ScaleAwarePointRecord(array, hdr.point_format, hdr.scales, hdr.offsets)
out.write(twin)
back = laspy.read(twin)
assert np.allclose(-np.asarray(back.z) * unit, np.asarray(src.z), atol=1e-6, rtol=0)
print(back.header.parse_crs().axis_info[-1].direction, len(back.points))
"""
# vertical CRSs on NAVD88 whose axis points down: depths in metres, in US survey feet
DEPTH_METRES, DEPTH_FEET = 6357, 6358


def compare(metres, other, factor) -> dict:
    """Layer by layer, a delivery in metres against another whose coordinates are multiplied
    by ``factor`` first (read in the tools environment, which lets go of the files)."""
    out = q.tools_python(["-c", _COMPARE], metres, other, repr(factor))
    line = next(text for text in out.splitlines() if text.startswith("COMPARED "))
    return json.loads(line[len("COMPARED "):])


class UnitsChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q.tools_env.ensure(tuple(q.tools_env.BASE_PACKAGES) + tuple(q.config.PACKAGES),
                           "the packages of the tools", print, lambda: False)
        cls.metres = WORK / "scene_units_m"
        cls.feet = WORK / "scene_units_ft"
        files = ["full"] + [f"tile_{n}" for n in NAMES]
        if not (cls.metres / "tile_ne.las").is_file():
            q.tools_python([str(SCENE)], cls.metres, "--overlap", 20, "--origin", 300000, 60000,
                           "--epsg", METRES)
        for name in files:
            twin = cls.feet / f"{name}.las"
            if not twin.is_file():
                # the single file with a vertical CRS in feet, the tiles without any (Z is then
                # in the unit of X and Y)
                extra = ["--vertical", HEIGHT_FEET] if name == "full" else []
                q.tools_python([str(SCENE)], "--twin", cls.metres / f"{name}.las", twin, "--epsg", FEET, *extra)
        cls.height_feet = WORK / "scene_units_zft"
        for name in ("full", "tile_se"):
            twin = cls.height_feet / f"{name}.las"
            if not twin.is_file():
                q.tools_python([str(SCENE)], "--twin", cls.metres / f"{name}.las", twin, "--epsg", METRES,
                               "--vertical", HEIGHT_FEET, "--xy-unit", 1.0)
        # the four tiles in metres, their heights each in its own way
        cls.mixed = WORK / "scene_units_mixed"
        for name, vertical, unit in (("tile_sw", HEIGHT_METRES, 1.0), ("tile_se", HEIGHT_FEET, FOOT),
                                     ("tile_nw", None, 1.0), ("tile_ne", HEIGHT_INTERNATIONAL_FEET, 0.3048)):
            twin = cls.mixed / f"{name}.las"
            if not twin.is_file():
                extra = ["--vertical", vertical] if vertical else []
                q.tools_python([str(SCENE)], "--twin", cls.metres / f"{name}.las", twin, "--epsg", METRES,
                               "--xy-unit", 1.0, "--z-unit", repr(unit), *extra)
        cls.other_datum = WORK / "scene_units_other_datum" / "tile_se.las"
        if not cls.other_datum.is_file():
            q.tools_python([str(SCENE)], "--twin", cls.metres / "tile_se.las", cls.other_datum, "--epsg", METRES,
                           "--xy-unit", 1.0, "--z-unit", repr(FOOT), "--vertical", HEIGHT_OTHER_DATUM)
        # GEO-10: depths (a vertical axis pointing down) on NAVD88. The single file in metres
        # and in US survey feet; the four tiles, two pointing up (metres, international feet)
        # and two pointing down (metres, US survey feet); and the single file with its Z negated
        # but declared as heights pointing up (its buildings are then under the ground).
        cls.depth = WORK / "scene_units_depth"
        for name, source, vertical, unit in (
                ("metres/full.las", cls.metres / "full.las", DEPTH_METRES, 1.0),
                ("feet/full.las", cls.metres / "full.las", DEPTH_FEET, FOOT),
                ("negated_up/full.las", cls.metres / "full.las", HEIGHT_METRES, 1.0),
                ("tiles/tile_se.las", cls.metres / "tile_se.las", DEPTH_METRES, 1.0),
                ("tiles/tile_nw.las", cls.metres / "tile_nw.las", DEPTH_FEET, FOOT)):
            twin = cls.depth / name
            if not twin.is_file():
                twin.parent.mkdir(parents=True, exist_ok=True)
                q.tools_python(["-c", _DEPTH_TWIN], source, twin, METRES, vertical, repr(unit))
        cls.out = WORK / f"units_{int(time.time())}"
        cls.out.mkdir()
        cls._set_m = None
        cls.one_m, cls.one_m_feedback = q.run({"INPUT": str(cls.metres / "full.las"),
                                               "OUTPUT": str(cls.out / "one_m")})
        assert cls.one_m["BUILDINGS"] == 12, cls.one_m_feedback.text()

    @classmethod
    def set_in_metres(cls):
        """The four tiles in metres, extracted once."""
        if cls._set_m is None:
            cls._set_m = q.run({"INPUT": None, "OUTPUT": str(cls.out / "set_m"),
                                "TILES": [str(cls.metres / f"tile_{n}.las") for n in NAMES]})
        return cls._set_m

    def _same(self, label, metres, other, factor, crs):
        """The delivery ``other`` is the delivery ``metres`` once its coordinates are multiplied
        by ``factor``."""
        found = compare(metres, other, factor)
        self.assertEqual(found["layer_names"][0], found["layer_names"][1])
        self.assertTrue({"wall_footprint", "roof_outline", "review_queue"} <= set(found["layer_names"][0]))
        worst_iou = 1.0
        for layer, entry in found["layers"].items():
            self.assertEqual(entry["n"][0], entry["n"][1], f"{label} {layer}: number of objects")
            self.assertTrue(entry["ids_same"], f"{label} {layer}: ids")
            self.assertEqual(entry["crs"], [METRES, crs], f"{label} {layer}: CRS")
            self.assertGreaterEqual(entry["min_iou"], 0.999, f"{label} {layer}")
            if layer in LAYERS:
                self.assertEqual(entry["n"][0], 12, layer)
                self.assertTrue(entry["flags_same"], f"{label} {layer}: flags")
                worst_iou = min(worst_iou, entry["min_iou"])
        self.assertEqual(found["other"], [], f"{label}: values that differ")
        largest = max(found["attributes"].items(), key=lambda item: item[1], default=("none", 0.0))
        self.assertLess(largest[1], 1e-6, f"{label}: {largest[0]}")
        # buildings where a point on a line the tool cuts at fell on the other side
        touched = found["touched"]
        self.assertLessEqual(len(touched), 2, touched)
        for entry in touched:
            for counts in (entry["n_pts_roof"], entry["n_pts_wall"]):
                self.assertLessEqual(abs(counts[0] - counts[1]), 2, entry)
        largest_touched = max(found["attributes_touched"].items(), key=lambda item: item[1],
                              default=("none", 0.0))
        self.assertLess(largest_touched[1], 1e-3, f"{label}: {largest_touched[0]}")
        said = "; no building with another number of points" if not touched else (
            f"; {len(touched)} building(s) with another number of points: " + ", ".join(
                f"{e['bid']} (roof points {e['n_pts_roof'][0]} and {e['n_pts_roof'][1]}, facade points "
                f"{e['n_pts_wall'][0]} and {e['n_pts_wall'][1]})" for e in touched)
            + f", largest relative difference of their attributes {largest_touched[1]:.2e} "
              f"({largest_touched[0]})")
        print(f"TWIN {label}: 12 buildings in both, same ids and flags; minimum IoU {worst_iou:.9f}; "
              f"largest relative difference of an attribute {largest[1]:.2e} ({largest[0]}); "
              f"{len(found['attributes'])} numeric attributes compared{said}")
        return found

    # ------------------------------------------------------------------
    def test_10_one_file_in_feet_gives_the_result_of_its_twin_in_metres(self):
        result, feedback = q.run({"INPUT": str(self.feet / "full.las"), "OUTPUT": str(self.out / "one_ft")})
        self.assertEqual(result["BUILDINGS"], 12, feedback.text())
        found = self._same("one file, X Y and Z in US survey feet", self.one_m["GEOPACKAGE"],
                           result["GEOPACKAGE"], FOOT, FEET)
        # the layers are in the CRS of the file, in feet: 300 km east is 984,250 ft
        low, high = found["layers"]["wall_footprint"]["x_range_b"]
        self.assertTrue(984250 < low < high < 984250 + 1000, (low, high))
        wall = QgsVectorLayer(result["WALL"], "wall", "ogr")
        self.assertEqual(wall.crs().authid(), f"EPSG:{FEET}")
        feature = next(wall.getFeatures())
        self.assertAlmostEqual(feature["area_wall"], feature.geometry().area() * FOOT ** 2, places=3,
                               msg="areas are in square metres")
        self.assertTrue(5.0 < feature["height_70p"] < 14.0, "heights are in metres")
        warnings = "\n".join(feedback.warnings)
        for words in ("X and Y of the file are in US survey foot", "converted to metres for the extraction",
                      "The layers of the result are in the CRS of the file, in US survey foot",
                      "their attributes are in metres", "Z of the file is in US survey foot",
                      "NAVD88 height (ftUS)"):
            self.assertIn(words, warnings)
        record = json.loads((self.out / "one_ft" / "full_run.json").read_text(encoding="utf-8"))
        units = record["crs"]["units"]
        self.assertEqual(units["xy_unit"], "US survey foot")
        self.assertAlmostEqual(units["xy_to_metre"], FOOT, places=15)
        self.assertAlmostEqual(units["z_to_metre"], FOOT, places=15)
        self.assertIn("square metres", units["attributes"])
        self.assertTrue(record["crs"]["z_unit"]["converted"])
        self.assertEqual(record["crs"]["z_unit"]["vertical_epsg"], HEIGHT_FEET)
        self.assertFalse([w for w in self.one_m_feedback.warnings if "converted" in w],
                         "nothing is said for a file in metres")
        self.assertEqual(json.loads((self.out / "one_m" / "full_run.json").read_text(encoding="utf-8"))
                         ["crs"]["units"]["xy_to_metre"], 1.0)

    def test_11_tile_set_in_feet_gives_the_result_of_its_twin_in_metres(self):
        metres, feedback_m = self.set_in_metres()
        feet, feedback = q.run({"INPUT": None, "OUTPUT": str(self.out / "set_ft"),
                                "TILES": [str(self.feet / f"tile_{n}.las") for n in NAMES]})
        self.assertEqual((metres["BUILDINGS"], feet["BUILDINGS"]), (12, 12), feedback.text())
        self._same("2 x 2 tiles, X Y and Z in US survey feet", metres["GEOPACKAGE"], feet["GEOPACKAGE"],
                   FOOT, FEET)
        # the set in metres is the single file in metres, as before
        single = compare(self.one_m["GEOPACKAGE"], metres["GEOPACKAGE"], 1.0)
        for layer in LAYERS:
            self.assertEqual(single["layers"][layer]["n"], [12, 12])
        index = json.loads((self.out / "set_ft" / "tile_sw_mosaic_tiles" / "tile_set.json")
                           .read_text(encoding="utf-8"))
        self.assertAlmostEqual(index["xy_to_metre"], FOOT, places=15)
        self.assertEqual(index["xy_unit"], "US survey foot")
        core = index["tiles"][0]["core"]
        self.assertAlmostEqual((core[2] - core[0]) * FOOT, 151.0, delta=0.5)      # 150 m and the 1 m margin
        text = feedback.text()
        self.assertIn("151 x 151 m", text, "the log gives the cores in metres")
        self.assertIn("X and Y of the tiles are in US survey foot", "\n".join(feedback.warnings))
        self.assertIn("Z is taken to be in the unit of X and Y", text)
        self.assertEqual(feedback_m.text().count("converted to metres"), 0)

    def test_12_heights_in_feet_of_a_file_in_metres_are_given_in_metres(self):
        result, feedback = q.run({"INPUT": str(self.height_feet / "full.las"),
                                  "OUTPUT": str(self.out / "one_zft")})
        self.assertEqual(result["BUILDINGS"], 12, feedback.text())
        self._same("one file in metres, Z in US survey feet", self.one_m["GEOPACKAGE"],
                   result["GEOPACKAGE"], 1.0, METRES)
        warnings = "\n".join(feedback.warnings)
        self.assertIn("Z of the file is in US survey foot (NAVD88 height (ftUS)): it was converted to metres",
                      warnings)
        self.assertNotIn("X and Y of the file", warnings)

    def test_14_tiles_with_heights_in_several_units_give_the_result_of_the_set_in_metres(self):
        """One vertical datum; heights in metres (tile_sw), in US survey feet (tile_se) and in
        international feet (tile_ne), and a tile without a vertical CRS (tile_nw, in metres as
        its X and Y). Each tile is read with its own unit: the result is that of the four tiles
        in metres. The tile without a vertical CRS is named in a warning."""
        metres, _feedback = self.set_in_metres()
        folder = self.out / "set_mixed"
        result, feedback = q.run({"INPUT": None, "OUTPUT": str(folder),
                                  "TILES": [str(self.mixed / f"tile_{n}.las") for n in NAMES]})
        self.assertEqual(result["BUILDINGS"], 12, feedback.text())
        self._same("2 x 2 tiles in metres, heights in metres, US survey feet, international feet and "
                   "undeclared", metres["GEOPACKAGE"], result["GEOPACKAGE"], 1.0, METRES)
        missing = [w for w in feedback.warnings if "name no vertical CRS" in w]
        self.assertEqual(len(missing), 1, feedback.warnings)
        for words in ("These tiles name no vertical CRS: tile_nw.las",
                      "The Z of tile_nw.las is read in the unit of X and Y, metre",
                      "taken to be on the vertical datum of the other tiles, North American Vertical Datum "
                      "1988 (EPSG:5103)", "Check that this is so"):
            self.assertIn(words, missing[0])
        several = [w for w in feedback.warnings if "not in one unit" in w]
        self.assertEqual(len(several), 1, feedback.warnings)
        for words in ("tile_nw.las, tile_sw.las: metre", "tile_se.las: US survey foot, 1 US survey foot = "
                      "0.30480060960121924 m", "tile_ne.las: foot, 1 foot = 0.3048 m",
                      "converted to metres with its own unit"):
            self.assertIn(words, several[0])
        self.assertTrue([line for line in feedback.infos if line.startswith("Heights of the tiles: ")])
        record = json.loads((folder / "tile_sw_mosaic_run.json").read_text(encoding="utf-8"))
        heights = record["heights_of_the_tiles"]
        self.assertTrue(heights["mixed_units"])
        self.assertEqual(heights["without_vertical_crs"], ["tile_nw.las"])
        self.assertEqual(heights["vertical_datum_epsg"], 5103)
        self.assertEqual({f["file"]: (f["unit"], round(f["to_metre"], 7), f["vertical_epsg"])
                          for f in heights["files"]},
                         {"tile_sw.las": ("metre", 1.0, HEIGHT_METRES),
                          "tile_se.las": ("US survey foot", 0.3048006, HEIGHT_FEET),
                          "tile_nw.las": ("metre", 1.0, None),
                          "tile_ne.las": ("foot", 0.3048, HEIGHT_INTERNATIONAL_FEET)})
        # the record of each tile's own run names its unit
        own = json.loads((folder / "tile_sw_mosaic_tiles" / "tile_se_run.json").read_text(encoding="utf-8"))
        self.assertEqual(own["crs"]["z_unit"]["unit"], "US survey foot")
        self.assertTrue(own["crs"]["z_unit"]["converted"])

    def test_15_depth_axis_gives_the_footprints_of_its_twin_with_heights_up(self):
        """GEO-10: the scene as depths (its vertical CRS, NAVD88 depth, has its axis pointing
        down; every Z is the height negated), in metres and in US survey feet. The tool reads
        -Z as the height: the same twelve buildings as the file whose heights point up, same
        geometry, same heights (relative difference under 1e-6), and a warning that says the
        axis points down."""
        numbers = {}
        # the twins have the name of the file they are made from (full.las): the ids of the
        # review tasks are made from it
        for label, name, unit in (("metres", "metres", "metre"),
                                  ("US survey feet", "feet", "US survey foot")):
            folder = self.out / f"depth_{name}"
            result, feedback = q.run({"INPUT": str(self.depth / name / "full.las"), "OUTPUT": str(folder)})
            self.assertEqual(result["BUILDINGS"], 12, feedback.text())
            self._same(f"one file, depths in {label}", self.one_m["GEOPACKAGE"], result["GEOPACKAGE"],
                       1.0, METRES)
            said = [w for w in feedback.warnings if "points down" in w]
            self.assertEqual(len(said), 1, feedback.warnings)
            for words in ("NAVD88 depth", "Z is a depth, so the heights were read as -Z",
                          "pointing up"):
                self.assertIn(words, said[0])
            if unit != "metre":
                self.assertIn(f"converted from {unit} to metres", said[0])
            record = json.loads((folder / "full_run.json").read_text(encoding="utf-8"))
            z_unit = record["crs"]["z_unit"]
            self.assertEqual((z_unit["axis"], z_unit["down"], z_unit["unit"]), ("down", True, unit))
            self.assertEqual(record["crs"]["units"]["z_axis"], "down")
            wall = QgsVectorLayer(result["WALL"], "wall", "ogr")
            heights = sorted(round(float(f["height_70p"]), 3) for f in wall.getFeatures())
            del wall
            numbers[label] = heights
        reference = QgsVectorLayer(self.one_m["WALL"], "wall", "ogr")
        heights_up = sorted(round(float(f["height_70p"]), 3) for f in reference.getFeatures())
        del reference
        for label, heights in numbers.items():
            self.assertEqual(heights, heights_up, label)
        self.assertTrue(all(5.0 < h < 14.0 for h in heights_up), heights_up)
        print(f"TWIN depth: wall height_70p of the 12 buildings, up {heights_up}; depth in metres and in "
              "US survey feet: the same", flush=True)

    def test_16_tiles_pointing_up_and_down_on_one_datum_give_the_set_in_metres(self):
        """GEO-10: four tiles on NAVD88, two whose vertical axis points up (metres, international
        feet) and two that hold depths (metres, US survey feet). Each tile is read with its own
        unit and direction: the result is that of the four tiles in metres."""
        metres, _feedback = self.set_in_metres()
        folder = self.out / "set_up_down"
        tiles = [str(self.mixed / "tile_sw.las"), str(self.depth / "tiles" / "tile_se.las"),
                 str(self.depth / "tiles" / "tile_nw.las"), str(self.mixed / "tile_ne.las")]
        result, feedback = q.run({"INPUT": None, "OUTPUT": str(folder), "TILES": tiles})
        self.assertEqual(result["BUILDINGS"], 12, feedback.text())
        self._same("2 x 2 tiles on NAVD88, two pointing up and two pointing down", metres["GEOPACKAGE"],
                   result["GEOPACKAGE"], 1.0, METRES)
        several = [w for w in feedback.warnings if "do not point the same way" in w]
        self.assertEqual(len(several), 1, feedback.warnings)
        for words in ("tile_se.las: metre, NAVD88 depth, vertical axis pointing down (depth): heights are -Z",
                      "tile_nw.las: US survey foot", "tile_sw.las: metre, NAVD88 height",
                      "and the direction of its vertical axis", "pointing up"):
            self.assertIn(words, several[0])
        record = json.loads((folder / "tile_sw_mosaic_run.json").read_text(encoding="utf-8"))
        heights = record["heights_of_the_tiles"]
        self.assertTrue(heights["mixed_units"] and heights["down"])
        self.assertEqual(sorted(heights["files_pointing_down"]), ["tile_nw.las", "tile_se.las"])
        self.assertEqual({f["file"]: f["axis"] for f in heights["files"]},
                         {"tile_sw.las": "up", "tile_se.las": "down", "tile_nw.las": "down",
                          "tile_ne.las": "up"})

    def test_17_no_building_message_says_what_the_file_has(self):
        """GEO-10 diagnostic: a file whose Z holds depths but whose CRS says heights pointing up
        has its building points under the ground, and gives no building. The warning
        gives the number of building points it read and never says there are none; a file
        without any building point says that it has none."""
        folder = self.out / "negated_up"
        result, feedback = q.run({"INPUT": str(self.depth / "negated_up" / "full.las"), "OUTPUT": str(folder)})
        self.assertEqual(result["BUILDINGS"], 0)
        said = [w for w in feedback.warnings if w.startswith("No building was extracted")]
        self.assertEqual(len(said), 1, feedback.warnings)
        record = json.loads((folder / "full_run.json").read_text(encoding="utf-8"))
        count = int(record["n_building_points"])
        self.assertGreater(count, 1000)
        for words in (f"the file has {count:,} points in class 6", "none of them formed a building",
                      "a wrong vertical CRS puts the roofs under the ground"):
            self.assertIn(words, said[0])
        self.assertNotIn("no building points", said[0])
        self.assertNotIn("has no point", said[0])
        algorithm = q.module("processing.footprints_algorithm").BuildingFootprintsAlgorithm
        text = algorithm.no_building_text({"n_building_points": 0})
        self.assertIn("the file has no point in class 6", text)
        text = algorithm.no_building_text({"tiles": [{"n_building_points_read": 0},
                                                     {"n_building_points_read": 12}]}, 2)
        self.assertIn("the tiles have points in class 6", text)
        self.assertIn("The 2 group(s) of building points", text)
        text = algorithm.no_building_text({"note": "no points: x"})
        self.assertNotIn("no point in class", text)
        print(f"NO BUILDING: {said[0]}", flush=True)

    def test_13_what_cannot_be_converted_is_refused_with_the_reason(self):
        # tiles on two vertical datums
        folder = self.out / "two_datums"
        tiles = [str(self.mixed / "tile_sw.las"), str(self.other_datum),
                 str(self.metres / "tile_nw.las"), str(self.mixed / "tile_ne.las")]
        with self.assertRaises(QgsProcessingException) as caught:
            q.run({"INPUT": None, "TILES": tiles, "OUTPUT": str(folder)})
        message = str(caught.exception)
        for words in ("The tiles do not have the same vertical datum",
                      "North American Vertical Datum 1988 (EPSG:5103): tile_ne.las, tile_sw.las",
                      "National Geodetic Vertical Datum 1929 (EPSG:5102): tile_se.las",
                      "Heights cannot be brought from one vertical datum to another",
                      "'The CRS in the file is wrong' with the CRS", "Nothing was written"):
            self.assertIn(words, message)
        self.assertNotIn("tile_nw.las", message, "a tile without a vertical CRS is not what is refused")
        self.assertEqual([p.name for p in folder.iterdir()], [], "nothing is written")
        # tiles in metres and tiles in feet
        folder = self.out / "mixed_xy"
        tiles = [str(self.metres / "tile_sw.las"), str(self.feet / "tile_se.las")]
        with self.assertRaises(QgsProcessingException) as caught:
            q.run({"INPUT": None, "TILES": tiles, "OUTPUT": str(folder)})
        for words in ("different CRSs", "EPSG:32118", "EPSG:2263", "Nothing was written"):
            self.assertIn(words, str(caught.exception))
        # a unit of Z that is declared and cannot be determined
        odd = WORK / "scene_units_odd" / "tile_sw.las"
        if not odd.is_file():
            odd.parent.mkdir(exist_ok=True)
            q.tools_python(["-c", _UNKNOWN_HEIGHT_UNIT], self.metres / "tile_sw.las", odd, METRES)
        folder = self.out / "odd"
        with self.assertRaises(QgsProcessingException) as caught:
            q.run({"INPUT": str(odd), "OUTPUT": str(folder)})
        message = str(caught.exception)
        for words in ("refused the input", "tile_sw.las", "heights of an unknown unit",
                      "cannot be determined", "the unit of Z must be known",
                      "'The CRS in the file is wrong' with the CRS"):
            self.assertIn(words, message)
        self.assertEqual([p.name for p in folder.iterdir() if p.suffix == ".gpkg"], [])
        # the same file with its CRS declared wrong: Z is read as metres, and the result says so
        result, feedback = q.run({"INPUT": str(odd), "OUTPUT": str(folder), "CRS": f"EPSG:{METRES}",
                                  "CRS_OVERRIDE": True})
        self.assertGreater(result["BUILDINGS"], 0)
        self.assertTrue([w for w in feedback.warnings if "its vertical CRS was not used" in w
                         and "Z was read as metres" in w], feedback.warnings)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(UnitsChecks)
    _ONLY = [prefix.strip() for prefix in os.environ.get("ALC_TOOLS_TESTS", "").split(",")
             if prefix.strip()]
    if _ONLY:
        suite = unittest.TestSuite(test for test in suite
                                   if test._testMethodName.startswith(tuple(_ONLY)))
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave QGIS as QGIS itself does before ending the process: without
    # exitQgis(), QGIS 4 offscreen crashes in os._exit (also with 1.4.2),
    # and the crash would hide behind exit code 0.
    from qgis.core import QgsApplication as _Application
    if _Application.instance() is not None:
        _Application.exitQgis()
    os._exit(code)
