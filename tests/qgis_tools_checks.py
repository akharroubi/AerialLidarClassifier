"""Checks of the 1.3.5 tools in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_tools_checks.py [WORKDIR]

The checks write a small classified scene (t.las: a 24 x 8 m roof at 6 m
on 40 x 40 m of ground, ASPRS class codes, EPSG:32631) into WORKDIR, a new
temporary folder when none is given (ALC_TOOLS_WORK names one too). The
tools environment is the plugin's own: its first use creates it and adds
the packages of the two tools, which needs internet access once.

ALC_TOOLS_TESTS (optional) runs only the checks whose names start with one
of its comma-separated prefixes, for example "test_41,test_43". A selection
that matches no check is an error (exit code 2), never a passed run.

The 3D buildings checks run roofer in its Windows work folder (under
%LOCALAPPDATA%, else ProgramData); a run that sets LOCALAPPDATA, ProgramData
and ALLUSERSPROFILE to other folders moves those work folders there. One
check (test_59) runs the tool inside the QGIS GUI executable (qgis-bin.exe,
or qgis-ltr-bin.exe on QGIS 3), which is not long path aware, with a
profile in WORKDIR: a QGIS window opens for a minute or two.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsFeature,
    QgsField, QgsGeometry, QgsProcessingContext, QgsProcessingException,
    QgsProcessingFeedback, QgsProcessingFeatureSourceDefinition, QgsProject, QgsRectangle,
    QgsVectorFileWriter, QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

import qgis_layers  # noqa: E402

from qgis.PyQt.QtCore import QVariant  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The plugin has a sub-package named "processing": started from the plugin
# folder, Python would import it instead of QGIS's Processing plugin.
sys.path[:] = [entry for entry in sys.path
               if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, str(ROOT.parent))
import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


provider_module = module("processing.provider")
PROVIDER = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(PROVIDER)
tools_env = module("utils.tools_env")
config = module("core.footprints_config")
ROOFER_VERSION = module("core.roofer_config").VERSION

_WORK = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ALC_TOOLS_WORK", "")
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_tools_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
SOURCE = WORK / "t.las"
X0, Y0 = 500000.0, 5600000.0

_SCENE = """
import sys
import numpy as np
from footprints.io_las import PointCloud, write_las

x0, y0 = 500000.0, 5600000.0
roof = (x0 + 8, y0 + 16, x0 + 32, y0 + 24)


def grid(a, b, c, d, step, z):
    X, Y = np.meshgrid(np.arange(a + step / 2, c, step), np.arange(b + step / 2, d, step))
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))])


g = grid(x0, y0, x0 + 40, y0 + 40, 0.5, 0.0)
g = g[~((g[:, 0] > roof[0]) & (g[:, 0] < roof[2]) & (g[:, 1] > roof[1]) & (g[:, 1] < roof[3]))]
r = grid(*roof, 0.25, 6.0)
xyz = np.vstack([g, r])
cls = np.r_[np.full(len(g), 2, np.uint8), np.full(len(r), 6, np.uint8)]
n = len(xyz)
write_las(PointCloud(xyz[:, 0], xyz[:, 1], xyz[:, 2], cls, np.ones(n, np.uint8),
                     np.ones(n, np.uint8)), sys.argv[1], epsg=32631)
"""


def write_scene(path):
    """The test scene, written in the tools environment (its first use
    installs the packages of both tools)."""
    proc = module("utils.proc")
    tool_process = module("utils.tool_process")
    tools_env.ensure(tuple(tools_env.BASE_PACKAGES) + tuple(config.PACKAGES),
                     "the packages of the tools", print, lambda: False)
    done = proc.run([tools_env.tools_python(), "-c", _SCENE, str(path)], timeout=600,
                    env=tool_process.tool_environment(ROOT / "tools"))
    if done.returncode != 0 or not Path(path).is_file():
        raise RuntimeError(f"the test scene could not be written: {done.stderr or done.stdout}")


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.infos, self.warnings, self.errors, self.console = [], [], [], []

    def pushInfo(self, text):  # noqa: N802
        self.infos.append(str(text))

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(str(text))

    def reportError(self, text, fatalError=False):  # noqa: N802,N803
        self.errors.append(str(text))

    def pushConsoleInfo(self, text):  # noqa: N802
        self.console.append(str(text))

    def text(self):
        return "\n".join(self.infos + self.warnings + self.errors + self.console)


def read_classes(path):
    """Classification of every point, read in the tools environment (QGIS's
    own Python has no laspy)."""
    proc = module("utils.proc")
    code = ("import laspy, json, sys, numpy as np\n"
            "las = laspy.read(sys.argv[1])\n"
            "c = np.asarray(las.classification)\n"
            "print(json.dumps({'n': int(c.size), 'x': np.asarray(las.x).round(3).tolist(),"
            " 'y': np.asarray(las.y).round(3).tolist(), 'c': c.tolist()}))\n")
    result = proc.run([tools_env.tools_python(), "-c", code, str(path)], timeout=300,
                      env=module("utils.tool_process").tool_environment())
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


def polygon_layer(path, rings, crs="EPSG:32631", classes=None, name="polygons"):
    """A GeoPackage polygon layer; ``classes`` fills an integer field 'code'."""
    layer = QgsVectorLayer(f"Polygon?crs={crs}", name, "memory")
    data = layer.dataProvider()
    data.addAttributes([QgsField("code", QVariant.Int)])
    layer.updateFields()
    features = []
    for position, wkt in enumerate(rings):
        feature = QgsFeature(layer.fields())
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        value = classes[position] if classes else None
        feature.setAttributes([value])
        features.append(feature)
    data.addFeatures(features)
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GPKG"
    options.layerName = name
    error = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, str(path), QgsProject.instance().transformContext(), options)
    if error[0] != QgsVectorFileWriter.WriterError.NoError:
        raise RuntimeError(str(error))
    loaded = QgsVectorLayer(f"{path}|layername={name}", name, "ogr")
    if not loaded.isValid():
        raise RuntimeError(f"layer not written: {path}")
    return loaded


def box_wkt(x0, y0, x1, y1):
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


class CancelOn(Feedback):
    """Presses Cancel when a message holds ``marker`` (or, with a number, when
    the progress reaches it): the stop lands inside that step."""

    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    def _look(self, text):
        if isinstance(self.marker, str) and self.marker in str(text):
            self.cancel()

    def pushInfo(self, text):  # noqa: N802
        super().pushInfo(text)
        self._look(text)

    def pushConsoleInfo(self, text):  # noqa: N802
        super().pushConsoleInfo(text)
        self._look(text)

    def setProgress(self, value):  # noqa: N802
        super().setProgress(value)
        if not isinstance(self.marker, str) and value >= self.marker:
            self.cancel()


DELIVERY = ["t_buildings.city.json", "t_buildings.gpkg", "t_buildings_run.json"]


def work_folders():
    """Work folders of roofer present now, in every place the tool may use."""
    algorithm = module("processing.buildings3d_algorithm")
    found = set()
    for root in getattr(algorithm, "work_roots", list)():
        if root.is_dir():
            found |= {str(entry) for entry in root.iterdir()}
    return found


def subprocess_run(cmd):
    """Run a Windows command of a check; its failure fails the check."""
    import subprocess
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0:
        said = (done.stdout + done.stderr).decode("utf-8", errors="replace")
        raise RuntimeError(f"{cmd}: {said}")
    return done


def gui_executable():
    """The QGIS GUI program next to this Python (qgis-ltr-bin.exe for QGIS 3
    LTR, qgis-bin.exe otherwise), or None."""
    folder = Path(sys.executable).resolve().parent
    from qgis.core import Qgis
    names = ["qgis-ltr-bin.exe", "qgis-bin.exe"]
    if Qgis.QGIS_VERSION_INT >= 40000:
        names.reverse()
    for name in names:
        if (folder / name).is_file():
            return folder / name
    return None


def strip_crs(source, target):
    """A copy of ``source`` with no CRS at all (its projection records removed)."""
    proc = module("utils.proc")
    code = ("import laspy, sys\n"
            "las = laspy.read(sys.argv[1])\n"
            "las.header.vlrs.clear()\n"
            "las.write(sys.argv[2])\n"
            "assert laspy.read(sys.argv[2]).header.parse_crs() is None\n")
    done = proc.run([tools_env.tools_python(), "-c", code, str(source), str(target)],
                    timeout=300, env=module("utils.tool_process").tool_environment())
    if done.returncode != 0:
        raise RuntimeError(done.stderr or done.stdout)


# Twin fixtures of one scene, for the units of the 3D buildings tool: a gable
# roof (eaves at 106 m, ridge at 108 m) on ground at 100 m. The files in feet
# hold the same integer point records as the file in metres: only their
# scale factors, offsets and CRS differ, so the metric copy the tool makes
# of them is the metric file itself and the models must be the same. The
# two "survey" files are rounded to hundredths of a foot, as delivered data.
_UNIT_SCENES = """
import struct
import sys
import numpy as np
import laspy
from pyproj import CRS
from pyproj.crs import CompoundCRS

out = sys.argv[1]
FT = 1200.0 / 3937.0
x0, y0 = 500000.0, 5600000.0
roof = (x0 + 8, y0 + 16, x0 + 32, y0 + 24)


def grid(a, b, c, d, step, z):
    X, Y = np.meshgrid(np.arange(a + step / 2, c, step), np.arange(b + step / 2, d, step))
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))])


g = grid(x0, y0, x0 + 40, y0 + 40, 0.5, 100.0)
g = g[~((g[:, 0] > roof[0]) & (g[:, 0] < roof[2]) & (g[:, 1] > roof[1]) & (g[:, 1] < roof[3]))]
r = grid(*roof, 0.25, 0.0)
r[:, 2] = 108.0 - 2.0 * np.abs(r[:, 1] - (roof[1] + roof[3]) / 2) / 4.0
xyz = np.vstack([g, r])
cls = np.r_[np.full(len(g), 2, np.uint8), np.full(len(r), 6, np.uint8)]


def write(name, fx, fz, crs=None, exact=True, keys=None, sign=1):
    # sign -1: a vertical axis pointing down (a depth): the same integers, negated
    old = keys is not None
    header = laspy.LasHeader(point_format=1 if old else 6, version="1.2" if old else "1.4")
    if exact:
        header.scales = np.array([0.001 / fx, 0.001 / fx, 0.001 / fz])
        header.offsets = np.array([x0 / fx, y0 / fx, 0.0])
    else:
        header.scales = np.array([0.001 if fx == 1 else 0.01, 0.001 if fx == 1 else 0.01,
                                  0.001 if fz == 1 else 0.01])
        header.offsets = np.array([np.floor(x0 / fx), np.floor(y0 / fx), 0.0])
    if crs is not None:
        header.add_crs(crs)
    if keys is not None:
        data = struct.pack("<4H", 1, 1, 0, len(keys))
        for key, value in keys:
            data += struct.pack("<4H", key, 0, 1, value)
        header.vlrs.append(laspy.VLR(user_id="LASF_Projection", record_id=34735,
                                     description="GeoTIFF keys", record_data=data))
    las = laspy.LasData(header)
    if exact:
        las.X = np.rint((xyz[:, 0] - x0) / 0.001).astype(np.int32)
        las.Y = np.rint((xyz[:, 1] - y0) / 0.001).astype(np.int32)
        las.Z = sign * np.rint(xyz[:, 2] / 0.001).astype(np.int32)
    else:
        las.x, las.y, las.z = xyz[:, 0] / fx, xyz[:, 1] / fx, xyz[:, 2] / fz
    las.classification = cls
    las.return_number = np.ones(len(xyz), np.uint8)
    las.number_of_returns = np.ones(len(xyz), np.uint8)
    las.write(out + "/" + name)


utm, plane = CRS.from_epsg(26918), CRS.from_epsg(2263)
metre = CompoundCRS("NAD83 / UTM zone 18N + NAVD88 height", [utm, CRS.from_epsg(5703)])
z_feet = CompoundCRS("NAD83 / UTM zone 18N + NAVD88 height (ftUS)", [utm, CRS.from_epsg(6360)])
feet = CompoundCRS("NAD83 / New York Long Island (ftUS) + NAVD88 height (ftUS)",
                   [plane, CRS.from_epsg(6360)])
write("a_metre.las", 1.0, 1.0, metre)
write("b_z_feet.las", 1.0, FT, z_feet)
write("c_feet.las", FT, FT, feet)
write("d_feet_no_vertical.las", FT, FT, plane)
write("g_xy_feet.las", FT, 1.0, CompoundCRS(
    "NAD83 / New York Long Island (ftUS) + NAVD88 height", [plane, CRS.from_epsg(5703)]))
write("e_keys_z_feet.las", 1.0, FT, keys=[(1024, 1), (3072, 26918), (4099, 9003)])
write("f_unknown_unit.las", 1.0, FT, keys=[(1024, 1), (3072, 26918), (4099, 9999)])
write("h_keys_z_clarke.las", 1.0, 0.3047972654, keys=[(1024, 1), (3072, 26918), (4099, 9005)])
write("b_z_feet_survey.laz", 1.0, FT, z_feet, exact=False)
write("c_feet_survey.laz", FT, FT, feet, exact=False)
# Depths (a vertical axis pointing down, on NAVD88): EPSG:6357 in metres, EPSG:6358 in US
# survey feet, and the vertical CRS named by its GeoTIFF key alone (LAS 1.2).
write("i_depth.las", 1.0, 1.0, CompoundCRS("NAD83 / UTM zone 18N + NAVD88 depth",
                                           [utm, CRS.from_epsg(6357)]), sign=-1)
write("j_depth_feet.laz", 1.0, FT, CompoundCRS("NAD83 / UTM zone 18N + NAVD88 depth (ftUS)",
                                               [utm, CRS.from_epsg(6358)]), sign=-1)
write("k_keys_depth.las", 1.0, 1.0, keys=[(1024, 1), (3072, 26918), (4096, 6357)], sign=-1)
"""

# What pyproj says of the units of a list of CRS, in three spellings of WKT.
_UNIT_PROBE = """
import json
from pyproj import CRS

cases = []
for definition in ("EPSG:26918+5703", "EPSG:26918+6360", "EPSG:2263+6360", "EPSG:2263+5703",
                   "EPSG:2263+8228", "EPSG:2263", "EPSG:32631", "EPSG:7415", "EPSG:6360",
                   "EPSG:8228", "EPSG:5703", "3D:2263"):
    crs = CRS.from_epsg(2263).to_3d() if definition == "3D:2263" else \\
        CRS.from_user_input(definition)
    horizontal = vertical = None
    for part in (crs.sub_crs_list if crs.is_compound else [crs]):
        axes = part.axis_info
        if part.is_vertical:
            vertical = axes[0].unit_conversion_factor
        elif part.is_projected:
            horizontal = axes[0].unit_conversion_factor
            if len(axes) == 3:
                vertical = axes[2].unit_conversion_factor
    texts = {}
    for version in ("WKT2_2019", "WKT1_GDAL", "WKT1_ESRI"):
        try:
            texts[version] = crs.to_wkt(version)
        except Exception:
            continue
    cases.append({"definition": definition, "horizontal": horizontal, "vertical": vertical,
                  "wkt": texts})
from pyproj.database import get_units_map

linear = {unit.code: unit.conv_factor
          for unit in get_units_map(auth_name="EPSG", category="linear").values()}
angular = [unit.code for unit in get_units_map(auth_name="EPSG", category="angular").values()]
print(json.dumps({"cases": cases, "linear": linear, "angular": angular}))
"""

# Reads a point cloud and its metric copy and compares them point by point.
_TWIN_PROBE = """
import json
import sys
import numpy as np
import laspy

original, twin = laspy.read(sys.argv[1]), laspy.read(sys.argv[2])
fx, fz = float(sys.argv[3]), float(sys.argv[4])
same_records = bool(np.array_equal(original.X, twin.X) and np.array_equal(original.Y, twin.Y)
                    and np.array_equal(original.Z, twin.Z)
                    and np.array_equal(original.classification, twin.classification))
worst = max(float(np.abs(np.asarray(twin.x) - np.asarray(original.x) * fx).max()),
            float(np.abs(np.asarray(twin.y) - np.asarray(original.y) * fx).max()),
            float(np.abs(np.asarray(twin.z) - np.asarray(original.z) * fz).max()))
# fz < 0 (a depth): the smallest and largest z change places
ends = (np.asarray(original.header.mins) * np.array([fx, fx, fz]),
        np.asarray(original.header.maxs) * np.array([fx, fx, fz]))
extent = max(float(np.abs(np.asarray(twin.header.mins) - np.minimum(*ends)).max()),
             float(np.abs(np.asarray(twin.header.maxs) - np.maximum(*ends)).max()))
print(json.dumps({"points": int(len(twin.points)), "same_records": same_records,
                  "worst": worst, "extent": extent, "crs": str(twin.header.parse_crs()),
                  "original_crs": original.header.parse_crs() is not None}))
"""


def newell(ring):
    """Normal of a ring of (x, y, z) points (Newell; closed or not), right-hand rule
    in the coordinates given."""
    normal = [0.0, 0.0, 0.0]
    count = len(ring)
    for index in range(count):
        (x0, y0, z0), (x1, y1, z1) = ring[index], ring[(index + 1) % count]
        normal[0] += (y0 - y1) * (z0 + z1)
        normal[1] += (z0 - z1) * (x0 + x1)
        normal[2] += (x0 - x1) * (y0 + y1)
    return normal


def shell_volumes(city):
    """Signed volume of every shell of every Solid of a CityJSON object, from the
    coordinates it delivers (its vertices through its transform), around the centre of
    its vertices: positive when the faces are oriented outwards (right-hand rule)."""
    scale, translate = city["transform"]["scale"], city["transform"]["translate"]
    points = [[v[axis] * scale[axis] + translate[axis] for axis in range(3)]
              for v in city["vertices"]]
    centre = [sum(p[axis] for p in points) / len(points) for axis in range(3)]
    points = [[p[axis] - centre[axis] for axis in range(3)] for p in points]
    found = []
    for identifier, city_object in city["CityObjects"].items():
        for geometry in city_object.get("geometry") or []:
            if geometry.get("type") != "Solid":
                continue
            for shell in geometry["boundaries"]:
                volume = 0.0
                for surface in shell:
                    for ring in surface:           # holes are oriented the other way
                        a = points[ring[0]]
                        for b, c in zip(ring[1:-1], ring[2:]):
                            b, c = points[b], points[c]
                            volume += (a[0] * (b[1] * c[2] - b[2] * c[1])
                                       - a[1] * (b[0] * c[2] - b[2] * c[0])
                                       + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
                found.append((identifier, geometry.get("lod"), volume))
    return found


def reversed_rings(boundaries):
    """Every ring of a CityJSON boundary walked the other way from its first vertex."""
    if boundaries and all(isinstance(value, int) for value in boundaries):
        return boundaries[:1] + boundaries[:0:-1]
    return [reversed_rings(item) for item in boundaries]


def tools_script(code, *arguments):
    """Run ``code`` in the tools environment; returns what it printed."""
    proc = module("utils.proc")
    done = proc.run([tools_env.tools_python(), "-c", code, *[str(a) for a in arguments]],
                    timeout=600, env=module("utils.tool_process").tool_environment())
    if done.returncode != 0:
        raise RuntimeError(done.stderr or done.stdout)
    return done.stdout


def identified_layer(rings, identifiers, crs="EPSG:32631", field="bid"):
    """A polygon layer in memory with a text field holding ``identifiers``."""
    layer = QgsVectorLayer(f"Polygon?crs={crs}&field={field}:string(80)", "footprints", "memory")
    features = []
    for wkt, identifier in zip(rings, identifiers):
        feature = QgsFeature(layer.fields())
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttributes([identifier])
        features.append(feature)
    layer.dataProvider().addFeatures(features)
    layer.updateExtents()
    if layer.featureCount() != len(rings):
        raise RuntimeError("the footprint layer was not built")
    return layer


def tree_hashes(folder):
    """{relative path: SHA-256} of every file under ``folder``."""
    import hashlib
    folder = Path(folder)
    return {str(path.relative_to(folder)).replace("\\", "/"):
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def stand_in_feature(identifier, children=None, part="BuildingPart", walls=True,
                     corner=(0, 0), outline=True):
    """One CityJSON feature as roofer writes it: a building ``identifier``
    with a block 4 x 4 x 3 m as its part. ``children`` names other objects as
    its parts instead; ``part`` is the type of the part; without ``walls``
    the sides of the block are not typed as walls; without ``outline`` the
    building has no 2D outline (level of detail 0)."""
    x, y = corner[0] * 1000, corner[1] * 1000
    vertices = [[x, y, 0], [x + 4000, y, 0], [x + 4000, y + 4000, 0], [x, y + 4000, 0],
                [x, y, 3000], [x + 4000, y, 3000], [x + 4000, y + 4000, 3000],
                [x, y + 4000, 3000]]
    building = {"type": "Building",
                "attributes": {"bid": identifier, "rf_success": True, "rf_h_ground": 0.0,
                               "rf_h_roof_70p": 3.0, "rf_h_roof_max": 3.0,
                               "rf_roof_type": "horizontal", "rf_extrusion_mode": "standard",
                               "rf_volume_lod22": 48.0, "rf_rmse_lod22": 0.01},
                "geometry": [{"type": "MultiSurface", "lod": "0",
                              "boundaries": [[[0, 1, 2, 3]]]}] if outline else []}
    objects = {identifier: building}
    if children is None:
        name = f"{identifier}-0"
        building["children"] = [name]
        side = {"type": "WallSurface"} if walls else {"type": "RoofSurface"}
        objects[name] = {
            "type": part, "parents": [identifier],
            "geometry": [{"type": "Solid", "lod": "2.2", "boundaries": [[
                [[0, 3, 2, 1]], [[0, 1, 5, 4]], [[1, 2, 6, 5]], [[2, 3, 7, 6]], [[3, 0, 4, 7]],
                [[4, 5, 6, 7]]]],
                "semantics": {"surfaces": [{"type": "GroundSurface"}, side,
                                           {"type": "RoofSurface"}],
                              "values": [[0, 1, 1, 1, 1, 2]]}}]}
    else:
        building["children"] = list(children)
    return {"type": "CityJSONFeature", "id": identifier, "CityObjects": objects,
            "vertices": vertices}


def stand_in_roofer(folder, features=None):
    """A program that answers ``--version`` like roofer and, as a run, writes
    ``features`` (see stand_in_feature) as its output: what the tool does
    with an output roofer should never write can then be seen through a real
    run. Without ``features`` it writes nothing."""
    home = Path(folder) / "bin"
    home.mkdir(parents=True, exist_ok=True)
    payload = home / "payload.jsonl"
    if features is not None:
        header = {"type": "CityJSON", "version": "2.0", "CityObjects": {}, "vertices": [],
                  "metadata": {"identifier": "0"},
                  "transform": {"scale": [0.001, 0.001, 0.001],
                                "translate": [X0 + 8, Y0 + 16, 0.0]}}
        payload.write_text("\n".join(json.dumps(line) for line in [header] + list(features))
                           + "\n", encoding="utf-8")
    if sys.platform == "win32":
        program = home / "roofer.bat"
        program.write_text(
            "@echo off\r\n"
            "if \"%~1\"==\"--version\" (\r\n"
            f"  echo roofer {ROOFER_VERSION} stand-in\r\n  exit /b 0\r\n)\r\n"
            ":next\r\n"
            "if \"%~2\"==\"\" goto last\r\n"
            "shift /1\r\n"
            "goto next\r\n"
            ":last\r\n"
            "if exist \"%~dp0payload.jsonl\" copy /y \"%~dp0payload.jsonl\" "
            "\"%~1\\000000_000000.city.jsonl\" >nul\r\n"
            "echo stand-in: run ended\r\nexit /b 0\r\n", encoding="ascii")
    else:
        program = home / "roofer"
        program.write_text(
            "#!/bin/sh\n"
            "if [ \"$1\" = \"--version\" ]; then "
            f"echo 'roofer {ROOFER_VERSION} stand-in'; exit 0; fi\n"
            "for last; do :; done\n"
            "here=$(dirname \"$0\")\n"
            "if [ -f \"$here/payload.jsonl\" ]; then cp \"$here/payload.jsonl\" "
            "\"$last/000000_000000.city.jsonl\"; fi\n"
            "echo 'stand-in: run ended'\nexit 0\n", encoding="ascii")
        program.chmod(0o755)
    return program


def run(algorithm, parameters, feedback=None, context=None):
    feedback = feedback or Feedback()
    if context is None:
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
    return processing.run(algorithm, parameters, context=context, feedback=feedback), feedback


class ToolChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SOURCE.is_file():
            write_scene(SOURCE)
        cls.out = WORK / f"run_{int(time.time())}"
        cls.out.mkdir()
        cls.before = SOURCE.read_bytes()
        cls.roof = (X0 + 8, Y0 + 16, X0 + 32, Y0 + 24)

    def tearDown(self):
        self.assertEqual(SOURCE.read_bytes(), self.before, "the input file changed")

    # ---- provider -----------------------------------------------------
    def test_01_provider_lists_the_algorithms(self):
        names = {algorithm.name() for algorithm in PROVIDER.algorithms()}
        self.assertTrue({"classify_point_cloud", "classify_lidar", "classfrompolygons",
                         "buildingfootprints", "buildings3d"} <= names, names)
        # ids of the earlier releases are unchanged (saved models, scripts)
        registry = QgsApplication.processingRegistry()
        for old in ("aeriallidar:classify_point_cloud", "aeriallidar:classify_lidar"):
            self.assertIsNotNone(registry.algorithmById(old), old)

    # ---- class from polygons -------------------------------------------
    def test_10_points_inside_take_the_class(self):
        lake = polygon_layer(self.out / "lake.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        output = self.out / "water.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        data = read_classes(output)
        original = read_classes(SOURCE)
        self.assertEqual(data["n"], original["n"])
        self.assertEqual(data["x"], original["x"])
        inside = [X0 + 2 <= x <= X0 + 12 and Y0 + 2 <= y <= Y0 + 9
                  for x, y in zip(data["x"], data["y"])]
        self.assertGreater(sum(inside), 0)
        for flag, new, old in zip(inside, data["c"], original["c"]):
            self.assertEqual(new, 9 if flag else old)
        self.assertEqual(result["CHANGED"], sum(inside))
        self.assertEqual(result["POINTS"], original["n"])
        self.assertTrue(any("EPSG:32631" in line for line in feedback.infos), feedback.text())
        self.assertEqual(feedback.warnings, [])
        type(self).reference = data["c"]

    def test_11_polygons_in_another_crs_are_reprojected(self):
        transform = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:32631"),
                                           QgsCoordinateReferenceSystem("EPSG:4326"),
                                           QgsProject.instance())
        geometry = QgsGeometry.fromWkt(box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9))
        geometry.transform(transform)
        lake = polygon_layer(self.out / "lake_wgs84.gpkg", [geometry.asWkt(12)], crs="EPSG:4326")
        output = self.out / "water_wgs84.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        self.assertTrue(any("reprojected" in line for line in feedback.infos), feedback.text())
        data = read_classes(output)
        # A box edge reprojected twice may move by a fraction of a millimetre:
        # allow the points lying on an edge to differ, nothing else.
        different = sum(1 for a, b in zip(data["c"], self.reference) if a != b)
        self.assertLessEqual(different, 80, different)
        self.assertGreater(result["CHANGED"], 0)

    def test_12_class_field_null_and_overlap(self):
        layer = polygon_layer(
            self.out / "cover.gpkg",
            [box_wkt(X0, Y0, X0 + 6, Y0 + 6), box_wkt(X0 + 4, Y0 + 4, X0 + 10, Y0 + 10),
             box_wkt(X0 + 30, Y0, X0 + 40, Y0 + 6)],
            classes=[9, 5, None])
        output = self.out / "cover.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": layer, "CLASS_FIELD": "code",
            "OUTPUT": str(output), "LOAD_AS_LAYER": False})
        data = read_classes(output)
        original = read_classes(SOURCE)
        for x, y, new, old in zip(data["x"], data["y"], data["c"], original["c"]):
            in_first = X0 <= x <= X0 + 6 and Y0 <= y <= Y0 + 6
            in_second = X0 + 4 <= x <= X0 + 10 and Y0 + 4 <= y <= Y0 + 10
            self.assertEqual(new, 9 if in_first else 5 if in_second else old)
        text = " ".join(feedback.warnings)
        self.assertIn("empty value", text)
        self.assertIn("overlap", text)

    def test_13_selected_features_and_source_classes(self):
        layer = polygon_layer(self.out / "two.gpkg", [box_wkt(X0, Y0, X0 + 40, Y0 + 40),
                                                      box_wkt(X0, Y0, X0 + 5, Y0 + 5)])
        QgsProject.instance().addMapLayer(layer)
        try:
            layer.selectByIds([feature.id() for feature in layer.getFeatures()][:1])
            output = self.out / "ground_only.laz"
            result, _ = run("aeriallidar:classfrompolygons", {
                "INPUT": str(SOURCE),
                "POLYGONS": QgsProcessingFeatureSourceDefinition(layer.id(), True),
                "TARGET_CLASS": 9, "SOURCE_CLASSES": "2", "OUTPUT": str(output),
                "LOAD_AS_LAYER": False})
            data = read_classes(output)
            original = read_classes(SOURCE)
            self.assertTrue(all(new == (9 if old == 2 else old)
                                for new, old in zip(data["c"], original["c"])))
            self.assertEqual(result["CHANGED"], original["c"].count(2))
        finally:
            QgsProject.instance().removeMapLayer(layer.id())

    def test_14_refusals_write_nothing(self):
        lake = polygon_layer(self.out / "lake2.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        copy = self.out / "copy.las"
        shutil.copyfile(SOURCE, copy)
        content = copy.read_bytes()
        cases = [
            ({"INPUT": str(copy), "OUTPUT": str(copy)}, "never overwritten"),
            ({"INPUT": str(SOURCE), "OUTPUT": str(self.out / "r1.laz"), "CRS": "EPSG:32633"},
             "CRS parameter says"),
            ({"INPUT": str(SOURCE), "OUTPUT": str(self.out / "r2.laz"), "SOURCE_CLASSES": "2,x"},
             "not a class"),
            ({"INPUT": str(SOURCE), "OUTPUT": str(self.out / "r3.laz"), "MODE": 1,
              "CLASS_FIELD": "code"}, "cannot be used"),
        ]
        for extra, message in cases:
            parameters = {"POLYGONS": lake, "TARGET_CLASS": 9, "LOAD_AS_LAYER": False}
            parameters.update(extra)
            with self.assertRaises(QgsProcessingException) as caught:
                run("aeriallidar:classfrompolygons", parameters)
            self.assertIn(message, str(caught.exception))
            if extra["OUTPUT"] != str(copy):
                self.assertFalse(Path(extra["OUTPUT"]).exists(), message)
        self.assertEqual(copy.read_bytes(), content)

    def test_15_layer_input_and_no_overlap_warning(self):
        far = polygon_layer(self.out / "far.gpkg", [box_wkt(X0 + 900, Y0, X0 + 950, Y0 + 50)])
        output = self.out / "far.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": far, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        self.assertEqual(result["CHANGED"], 0)
        text = " ".join(feedback.warnings)
        self.assertIn("No polygon overlaps", text)
        self.assertIn("No point changed class", text)
        self.assertEqual(read_classes(output)["c"], read_classes(SOURCE)["c"])

    def test_16_las14_file_with_extra_fields_is_accepted(self):
        """QGIS cannot open some LAS 1.4 files with extra fields as layers;
        the tools take the file itself, so they must still run on it."""
        proc = module("utils.proc")
        extra = self.out / "extra.laz"
        code = ("import laspy, sys, numpy as np\n"
                "las = laspy.read(sys.argv[1])\n"
                "las = laspy.convert(las, point_format_id=8, file_version='1.4')\n"
                "las.add_extra_dim(laspy.ExtraBytesParams(name='confidence', type=np.float32))\n"
                "las.confidence = np.linspace(0, 1, len(las.points)).astype(np.float32)\n"
                "las.write(sys.argv[2])\n")
        done = proc.run([tools_env.tools_python(), "-c", code, str(SOURCE), str(extra)],
                        timeout=300, env=module("utils.tool_process").tool_environment())
        self.assertEqual(done.returncode, 0, done.stderr)
        lake = polygon_layer(self.out / "lake3.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        output = self.out / "extra_water.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(extra), "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        self.assertGreater(result["CHANGED"], 0, feedback.text())
        self.assertEqual(read_classes(output)["c"], self.reference)

    def test_16b_crs_stored_only_after_the_points_is_kept(self):
        """LAS 1.4 can store its CRS only as an extended record (EVLR) after the
        points; 1.3.5 dropped those records and the output had no CRS."""
        proc = module("utils.proc")
        tool_env = module("utils.tool_process").tool_environment()
        evlr_source = self.out / "crs_in_evlr.las"
        make = ("import laspy, sys, numpy as np\n"
                "from laspy.vlrs.known import WktCoordinateSystemVlr\n"
                "from laspy.vlrs.vlrlist import VLRList\n"
                "las = laspy.read(sys.argv[1])\n"
                "wkt = las.header.parse_crs().to_wkt()\n"
                "las = laspy.convert(las, point_format_id=6, file_version='1.4')\n"
                "kept = [v for v in las.header.vlrs if v.user_id.strip(chr(0)) != 'LASF_Projection']\n"
                "las.header.vlrs.clear(); las.header.vlrs.extend(kept)\n"
                "las.header.global_encoding.wkt = True\n"
                "las.header.evlrs = VLRList([WktCoordinateSystemVlr(wkt), laspy.VLR(\n"
                "    user_id='mine', record_id=42, description='big', record_data=bytes(range(256)) * 344)])\n"
                "las.write(sys.argv[2])\n"
                "check = laspy.read(sys.argv[2]).header\n"
                "assert not [v for v in check.vlrs if v.user_id.strip(chr(0)) == 'LASF_Projection']\n"
                "assert check.parse_crs().to_epsg() == 32631\n")
        done = proc.run([tools_env.tools_python(), "-c", make, str(SOURCE), str(evlr_source)],
                        timeout=300, env=tool_env)
        self.assertEqual(done.returncode, 0, done.stderr)
        describe = ("import laspy, sys, json, hashlib\n"
                    "h = laspy.read(sys.argv[1]).header\n"
                    "crs = h.parse_crs()\n"
                    "print(json.dumps({'evlrs': [[v.user_id.strip(chr(0)), v.record_id,\n"
                    "    hashlib.sha256(v.record_data_bytes()).hexdigest()] for v in h.evlrs or []],\n"
                    "    'epsg': crs.to_epsg() if crs else None, 'points': h.point_count}))\n")

        def records(path):
            out = proc.run([tools_env.tools_python(), "-c", describe, str(path)], timeout=300,
                           env=tool_env)
            self.assertEqual(out.returncode, 0, out.stderr)
            return json.loads(out.stdout.strip().splitlines()[-1])
        before = records(evlr_source)
        self.assertEqual(before["epsg"], 32631)
        self.assertEqual([record[:2] for record in before["evlrs"]],
                         [["LASF_Projection", 2112], ["mine", 42]])
        lake = polygon_layer(self.out / "lake_evlr.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        for suffix in (".las", ".laz"):
            output = self.out / f"evlr_water{suffix}"
            result, feedback = run("aeriallidar:classfrompolygons", {
                "INPUT": str(evlr_source), "POLYGONS": lake, "TARGET_CLASS": 9,
                "OUTPUT": str(output), "LOAD_AS_LAYER": False})
            self.assertGreater(result["CHANGED"], 0, feedback.text())
            after = records(output)
            self.assertEqual(after, before, suffix)
            self.assertEqual(read_classes(output)["c"], self.reference, suffix)
        from qgis.core import QgsPointCloudLayer
        layer = QgsPointCloudLayer(str(self.out / "evlr_water.las"), "evlr", "pdal")
        self.assertTrue(layer.isValid())
        self.assertEqual(layer.crs().authid(), "EPSG:32631")
        qgis_layers.settle(layer)

    def test_17_result_is_registered_for_loading_without_warning(self):
        """The loading step must not need laspy inside QGIS's own Python."""
        lake = polygon_layer(self.out / "lake4.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)])
        for source in (SOURCE, self.out / "extra.laz"):
            if not Path(source).is_file():
                continue
            context = QgsProcessingContext()
            context.setProject(QgsProject.instance())
            output = self.out / f"load_{Path(source).stem}.laz"
            _result, feedback = run("aeriallidar:classfrompolygons", {
                "INPUT": str(source), "POLYGONS": lake, "TARGET_CLASS": 9,
                "OUTPUT": str(output), "LOAD_AS_LAYER": True}, context=context)
            self.assertEqual(feedback.warnings, [], feedback.text())
            self.assertNotIn("laspy", feedback.text())
            registered = [str(key) for key in context.layersToLoadOnCompletion()]
            self.assertEqual(len(registered), 1, registered)
            self.assertIn(output.stem, registered[0])

    def test_18_curved_polygons_are_used(self):
        layer = QgsVectorLayer("CurvePolygon?crs=EPSG:32631", "curved", "memory")
        feature = QgsFeature(layer.fields())
        feature.setGeometry(QgsGeometry.fromWkt(
            f"CURVEPOLYGON(CIRCULARSTRING({X0 + 2} {Y0 + 6}, {X0 + 7} {Y0 + 11}, "
            f"{X0 + 12} {Y0 + 6}, {X0 + 7} {Y0 + 1}, {X0 + 2} {Y0 + 6}))"))
        layer.dataProvider().addFeatures([feature])
        output = self.out / "curved.laz"
        result, feedback = run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": layer, "TARGET_CLASS": 9, "OUTPUT": str(output),
            "LOAD_AS_LAYER": False})
        data = read_classes(output)
        inside = sum(1 for x, y in zip(data["x"], data["y"])
                     if (x - X0 - 7) ** 2 + (y - Y0 - 6) ** 2 <= 25.0)
        self.assertGreater(result["CHANGED"], 0, feedback.text())
        self.assertLessEqual(abs(result["CHANGED"] - inside), 6)

    def test_19_core_extent_is_brought_into_the_cloud_crs(self):
        """A core extent given in another CRS (the project's) selects the
        same buildings as the same extent in the CRS of the point cloud."""
        folder = self.out / "footprints_core"
        native = QgsRectangle(X0 - 5, Y0 - 5, X0 + 45, Y0 + 45)
        transform = QgsCoordinateTransform(QgsCoordinateReferenceSystem("EPSG:32631"),
                                           QgsCoordinateReferenceSystem("EPSG:3857"),
                                           QgsProject.instance())
        web = transform.transformBoundingBox(native)
        extent = (f"{web.xMinimum()},{web.xMaximum()},{web.yMinimum()},{web.yMaximum()} "
                  "[EPSG:3857]")
        result, feedback = run("aeriallidar:buildingfootprints", {
            "INPUT": str(SOURCE), "CLASSIFICATION": 1, "OUTPUT": str(folder),
            "CORE": extent, "AUDIT": False, "LOAD_AS_LAYER": False})
        self.assertEqual(result["BUILDINGS"], 1, feedback.text())
        command = " ".join(feedback.console + feedback.infos)
        record = json.loads((folder / "t_run.json").read_text(encoding="utf-8"))
        core = record.get("core")
        self.assertIsNotNone(core, command[:300])
        self.assertLess(abs(core[0] - native.xMinimum()), 60.0, core)
        self.assertLess(abs(core[1] - native.yMinimum()), 60.0, core)
        # Only the delivery and the verified files of the extraction stay in the folder.
        names = sorted(p.name for p in folder.iterdir())
        self.assertNotIn("t_audited.gpkg", names)
        self.assertNotIn("t_scored.gpkg", names)
        self.assertFalse(any(name.endswith("_shp") for name in names), names)
        self.assertIn("t_delivery.gpkg", names)

    # ---- building footprints -------------------------------------------
    def test_20_footprints_of_a_classified_file(self):
        folder = self.out / "footprints"
        result, feedback = run("aeriallidar:buildingfootprints", {
            "INPUT": str(SOURCE), "CLASSIFICATION": 0, "OUTPUT": str(folder),
            "LOAD_AS_LAYER": False})
        self.assertEqual(result["BUILDINGS"], 1, feedback.text())
        delivery = Path(result["GEOPACKAGE"])
        self.assertTrue(delivery.is_file())
        wall = QgsVectorLayer(result["WALL"], "wall", "ogr")
        roof = QgsVectorLayer(result["ROOF"], "roof", "ogr")
        self.assertTrue(wall.isValid() and roof.isValid())
        self.assertEqual(wall.crs().authid(), "EPSG:32631")
        self.assertEqual(wall.featureCount(), 1)
        footprint = next(wall.getFeatures()).geometry()
        truth = QgsGeometry.fromRect(QgsRectangle(*self.roof))
        iou = footprint.intersection(truth).area() / footprint.combine(truth).area()
        self.assertGreater(iou, 0.85, iou)
        layers = {entry.split("!!::!!")[1] for entry in wall.dataProvider().subLayers()} or set()
        probe = QgsVectorLayer(str(delivery), "probe", "ogr")
        layers = {entry.split("!!::!!")[1] for entry in probe.dataProvider().subLayers()}
        self.assertTrue({"wall_footprint", "roof_outline", "review_queue"} <= layers, layers)
        for field in ("review", "review_why", "review_hint", "qa_flags"):
            self.assertGreaterEqual(wall.fields().lookupField(field), 0, field)
        text = feedback.text()
        self.assertIn("classes present", text)
        self.assertIn("verified", text)
        self.assertIn("not verified", text)
        record = json.loads((folder / "t_run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(record["provenance"]["code_sha256"]), 64)
        self.assertIn("footprints_version", record["provenance"])
        self.assertTrue(json.loads((folder / "t_verification.json").read_text())["ok"])

    def test_22_contradicting_crs_is_refused_and_writes_nothing(self):
        folder = self.out / "footprints_refused"
        with self.assertRaises(QgsProcessingException) as caught:
            run("aeriallidar:buildingfootprints", {
                "INPUT": str(SOURCE), "CLASSIFICATION": 1, "OUTPUT": str(folder),
                "CRS": "EPSG:32633", "LOAD_AS_LAYER": False})
        self.assertIn("refused the input", str(caught.exception))
        self.assertEqual([p.name for p in folder.iterdir() if p.suffix == ".gpkg"], [])

    def test_23_cancel_stops_the_extraction(self):
        from qgis.PyQt.QtCore import QTimer
        folder = self.out / "footprints_cancel"
        feedback = Feedback()
        started = time.monotonic()
        import threading
        threading.Timer(4.0, feedback.cancel).start()
        with self.assertRaises(QgsProcessingException) as caught:
            run("aeriallidar:buildingfootprints", {
                "INPUT": str(SOURCE), "CLASSIFICATION": 1, "OUTPUT": str(folder),
                "LOAD_AS_LAYER": False}, feedback)
        elapsed = time.monotonic() - started
        # Any error but the cancel fails the check: it is never taken for an
        # extraction that ended before the cancel (that one raises nothing).
        self.assertIn("Cancelled", str(caught.exception),
                      f"the run ended with another error after {elapsed:.1f} s")
        self.assertLess(elapsed, 12.0)
        self.assertFalse((folder / "t_delivery.gpkg").exists())
        del QTimer

    def test_24_unclassified_detection_and_workers(self):
        algorithm = module("processing.footprints_algorithm")
        self.assertTrue(algorithm.is_unclassified({"1": 10}))
        self.assertTrue(algorithm.is_unclassified({"0": 4, "1": 10}))
        self.assertFalse(algorithm.is_unclassified({"1": 10, "2": 3}))
        self.assertFalse(algorithm.is_unclassified({}))
        self.assertEqual(algorithm.default_workers(64e9, 16), 8)
        self.assertEqual(algorithm.default_workers(12e9, 16), 2)
        self.assertEqual(algorithm.default_workers(3e9, 16), 1)
        self.assertEqual(algorithm.default_workers(64e9, 2), 1)
        self.assertEqual(algorithm.default_workers(None, 16), 2)
        polygons = module("processing.polygon_class_algorithm")
        self.assertIsNone(polygons.parse_class_list(""))
        self.assertEqual(polygons.parse_class_list("2"), [2])
        self.assertEqual(polygons.parse_class_list("1, 2;8-10 31"), [1, 2, 8, 9, 10, 31])
        for bad in ("a", "2,x", "300", "9-3", "1-"):
            with self.assertRaises(ValueError):
                polygons.parse_class_list(bad)
        self.assertEqual(polygons.feature_class(9), 9)
        self.assertEqual(polygons.feature_class(9.0), 9)
        self.assertEqual(polygons.feature_class(" 6 "), 6)
        self.assertIsNone(polygons.feature_class(None))
        self.assertIsNone(polygons.feature_class("  "))
        for bad in (9.5, "water", 256, -1, True):
            with self.assertRaises(ValueError):
                polygons.feature_class(bad)

    # ---- panels ----------------------------------------------------------
    # ---- 3D buildings ----------------------------------------------------
    def test_40_roofer_is_pinned_checked_and_unpacked_safely(self):
        """The program is one published version per system; a file that is not
        the published one, or an archive with a path leaving its folder, installs
        nothing."""
        import zipfile
        from unittest.mock import patch
        roofer_config = module("core.roofer_config")
        program = module("utils.roofer_program")
        self.assertEqual(program.platform_key("win32", "AMD64"), ("windows", "x86_64"))
        self.assertEqual(program.platform_key("darwin", "arm64"), ("macos", "arm64"))
        self.assertEqual(program.platform_key("linux", "aarch64"), ("linux", "arm64"))
        for key, (name, size, digest) in roofer_config.ASSETS.items():
            self.assertIn(roofer_config.VERSION, name)
            self.assertEqual(len(digest), 64)
            self.assertGreater(size, 5_000_000)
        with self.assertRaisesRegex(program.RooferUnavailable, "not published for this computer"):
            program.asset("linux", "aarch64")
        with self.assertRaisesRegex(program.RooferUnavailable, "not published for this computer"):
            program.asset("darwin", "x86_64")
        scratch = self.out / "roofer_unit"
        scratch.mkdir()
        evil = scratch / "evil.zip"
        with zipfile.ZipFile(evil, "w") as archive:
            archive.writestr("bin/roofer.exe", b"x")
            archive.writestr("../outside.txt", b"x")
        with self.assertRaisesRegex(program.RooferUnavailable, "unsafe path"):
            program.unpack(evil, scratch / "unpacked")
        self.assertFalse((scratch / "outside.txt").exists())
        # A download that is not the published file: refused, nothing left behind.
        root = scratch / "root"

        def fake_download(url, target, report, cancelled):
            self.assertTrue(url.startswith(roofer_config.RELEASE_URL))
            Path(target).write_bytes(b"not the release")

        with patch.object(program, "root_dir", return_value=root):
            self.assertFalse(program.is_installed())
            with self.assertRaisesRegex(program.RooferUnavailable, "not the published one"):
                program.ensure(download=fake_download)
            self.assertFalse(program.is_installed())
            self.assertEqual([entry.name for entry in root.iterdir()], [])

    def test_40b_roofer_setup_stops_on_cancel(self):
        """A setup that waits for another one, or that is cancelled when it
        starts, stops at once and downloads nothing."""
        import threading
        from unittest.mock import patch
        program = module("utils.roofer_program")
        root = self.out / "roofer_cancel"
        root.mkdir()
        with patch.object(program, "root_dir", return_value=root):
            self.assertFalse(program.is_installed())
            owned, release = threading.Event(), threading.Event()

            def busy(url, target, report, cancelled):
                owned.set()
                release.wait(20)
                raise program.RooferUnavailable("the first setup was stopped")

            def first():
                try:
                    program.ensure(download=busy)
                except program.RooferUnavailable:
                    pass

            holder = threading.Thread(target=first)
            holder.start()
            self.assertTrue(owned.wait(10))
            calls = []
            try:
                # Cancelled before it starts, while the other setup holds the lock.
                started = time.monotonic()
                with self.assertRaisesRegex(program.RooferUnavailable, "Cancelled"):
                    program.ensure(cancelled=lambda: True,
                                   download=lambda *a: calls.append("waiter"))
                self.assertLess(time.monotonic() - started, 2.0)
                # Cancelled while it waits.
                started = time.monotonic()
                with self.assertRaisesRegex(program.RooferUnavailable, "Cancelled"):
                    program.ensure(cancelled=lambda: time.monotonic() - started > 0.5,
                                   download=lambda *a: calls.append("late waiter"))
                self.assertLess(time.monotonic() - started, 2.5)
            finally:
                release.set()
                holder.join(30)
            # Cancelled with the lock free: the download is not started.
            with self.assertRaisesRegex(program.RooferUnavailable, "Cancelled"):
                program.ensure(cancelled=lambda: True, download=lambda *a: calls.append("free"))
            self.assertEqual(calls, [])
            # Cancelled during the download: nothing is installed, nothing is left.
            state = {"cancel": False}

            def cancelled_meanwhile(url, target, report, cancelled):
                Path(target).write_bytes(b"partial")
                state["cancel"] = True

            with self.assertRaisesRegex(program.RooferUnavailable, "not installed"):
                program.ensure(cancelled=lambda: state["cancel"], download=cancelled_meanwhile)
            self.assertFalse(program.is_installed())
            self.assertEqual([entry.name for entry in root.iterdir()], [])
        # Through the tool: a run cancelled before it starts downloads nothing.
        feedback = Feedback()
        feedback.cancel()
        with patch.object(program, "root_dir", return_value=root), \
                patch.object(program, "_download",
                             side_effect=lambda *a: calls.append("tool")):
            with self.assertRaisesRegex(QgsProcessingException, "Cancelled"):
                self._buildings3d(SOURCE, self.out / "buildings3d_cancelled_setup", feedback)
        self.assertEqual(calls, [])

    def test_41_buildings3d_models_a_roof(self):
        """A flat roof 6 m above flat ground and its outline: one 3D model of the
        right height, in CityJSON and GeoPackage; a footprint elsewhere is counted."""
        footprints = polygon_layer(
            self.out / "roofs.gpkg",
            [box_wkt(*self.roof), box_wkt(X0 + 900, Y0, X0 + 920, Y0 + 20)], name="roofs")
        folder = self.out / "buildings3d"
        stray = Path.cwd() / "roofer.log.json"      # roofer logs into its working folder
        if stray.exists():
            stray.unlink()
        result, feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
            "LOAD_AS_LAYER": False})
        text = feedback.text()
        self.assertFalse(stray.exists(), "roofer left a log file in the current folder")
        self.assertEqual(result["MODELLED"], 1, text)
        self.assertEqual(result["NOT_MODELLED"], 0, text)
        self.assertIn("1 footprint(s) lie outside the point cloud", text)
        self.assertIn(f"roofer {ROOFER_VERSION}", text)
        city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
        self.assertEqual(city["type"], "CityJSON")
        self.assertEqual(city["version"], "2.0")
        kinds = sorted({city_object["type"] for city_object in city["CityObjects"].values()})
        self.assertEqual(kinds, ["Building", "BuildingPart"])
        buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        surfaces = QgsVectorLayer(result["SURFACES"], "surfaces", "ogr")
        self.assertTrue(buildings.isValid() and surfaces.isValid())
        self.assertEqual(buildings.crs().authid(), "EPSG:32631")
        self.assertEqual(buildings.featureCount(), 1)
        feature = next(buildings.getFeatures())
        self.assertEqual(feature["modelled"], 1)
        self.assertAlmostEqual(float(feature["height"]), 6.0, delta=0.3)
        self.assertEqual(feature["roof_type"], "horizontal")
        truth = QgsGeometry.fromRect(QgsRectangle(*self.roof))
        outline = feature.geometry()
        self.assertGreater(outline.intersection(truth).area() / outline.combine(truth).area(), 0.9)
        for field in ("review", "review_why", "review_hint", "rmse", "volume", "nodata_frac"):
            self.assertGreaterEqual(buildings.fields().lookupField(field), 0, field)
        types = {f["type"] for f in surfaces.getFeatures()}
        self.assertTrue({"RoofSurface", "WallSurface"} <= types, types)
        roof = [f for f in surfaces.getFeatures() if f["type"] == "RoofSurface"]
        self.assertAlmostEqual(sum(float(f["area"]) for f in roof), 24.0 * 8.0, delta=12.0)
        self.assertAlmostEqual(float(roof[0]["z_max"]), 6.0, delta=0.3)
        record = json.loads((folder / "t_buildings_run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["modelled"], 1)
        self.assertIn(f"roofer {ROOFER_VERSION}", record["roofer"])
        # Nothing but the three files of the delivery is left in the folder.
        self.assertEqual(sorted(entry.name for entry in folder.iterdir()),
                         ["t_buildings.city.json", "t_buildings.gpkg", "t_buildings_run.json"])
        # While the result is open (its layers in QGIS), Windows cannot replace
        # it: the tool says so before running anything.
        if sys.platform == "win32":
            with self.assertRaisesRegex(QgsProcessingException, "is in use"):
                run("aeriallidar:buildings3d", {
                    "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
                    "LOAD_AS_LAYER": False})
        del feature, roof, buildings, surfaces
        # A second run replaces its own files.
        again, _feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "OUTPUT": str(folder), "LOD": 3,
            "LOAD_AS_LAYER": False})
        self.assertEqual(again["MODELLED"], 1)
        city = json.loads(Path(again["CITYJSON"]).read_text(encoding="utf-8"))
        lods = {str(geometry.get("lod")) for city_object in city["CityObjects"].values()
                for geometry in city_object.get("geometry") or []}
        self.assertTrue({"1.2", "1.3", "2.2"} <= lods, lods)

    def test_42_buildings3d_refusals_write_nothing(self):
        footprints = polygon_layer(self.out / "roof_only.gpkg", [box_wkt(*self.roof)], name="roof")
        # 1. Footprints that do not lie on the point cloud.
        far = polygon_layer(self.out / "far_roofs.gpkg",
                            [box_wkt(X0 + 900, Y0, X0 + 920, Y0 + 20)], name="far")
        folder = self.out / "buildings3d_far"
        with self.assertRaisesRegex(QgsProcessingException, "No footprint lies on the point cloud"):
            run("aeriallidar:buildings3d", {"INPUT": str(SOURCE), "FOOTPRINTS": far,
                                            "OUTPUT": str(folder), "LOAD_AS_LAYER": False})
        self.assertEqual(list(folder.iterdir()), [])
        # 2. A file without building points.
        everything = polygon_layer(self.out / "all.gpkg",
                                   [box_wkt(X0 - 5, Y0 - 5, X0 + 45, Y0 + 45)], name="all")
        no_buildings = self.out / "no_buildings.laz"
        run("aeriallidar:classfrompolygons", {
            "INPUT": str(SOURCE), "POLYGONS": everything, "TARGET_CLASS": 1,
            "SOURCE_CLASSES": "6", "OUTPUT": str(no_buildings), "LOAD_AS_LAYER": False})
        folder = self.out / "buildings3d_none"
        with self.assertRaisesRegex(QgsProcessingException, "no point in class 6"):
            run("aeriallidar:buildings3d", {"INPUT": str(no_buildings), "FOOTPRINTS": footprints,
                                            "OUTPUT": str(folder), "LOAD_AS_LAYER": False})
        self.assertEqual(list(folder.iterdir()), [])
        # 3. A result file in the folder that this tool did not write.
        folder = self.out / "buildings3d_foreign"
        folder.mkdir()
        (folder / "t_buildings.gpkg").write_bytes(b"mine")
        with self.assertRaisesRegex(QgsProcessingException, "this tool did not"):
            run("aeriallidar:buildings3d", {"INPUT": str(SOURCE), "FOOTPRINTS": footprints,
                                            "OUTPUT": str(folder), "LOAD_AS_LAYER": False})
        self.assertEqual((folder / "t_buildings.gpkg").read_bytes(), b"mine")
        # 4. A roofer program that does not exist.
        with self.assertRaisesRegex(QgsProcessingException, "is not a file"):
            run("aeriallidar:buildings3d", {
                "INPUT": str(SOURCE), "FOOTPRINTS": footprints, "ROOFER": str(self.out / "none.exe"),
                "OUTPUT": str(self.out / "buildings3d_custom"), "LOAD_AS_LAYER": False})
        # 5. The command line always names every level of detail and the pinned classes.
        algorithm = module("processing.buildings3d_algorithm")
        command = algorithm.roofer_command(
            "roofer", "cloud.laz", "fp.gpkg", "out", ("2.2",), 4,
            {"complexity": 0.888, "plane_epsilon": 0.3, "plane_min_points": 15,
             "density_cap": 20.0, "clip_terrain": True, "srs": ""})
        for expected in ("--no-lod12", "--no-lod13", "--lod22", "--bld-class", "--grnd-class",
                         "--no-tiling", "--clip-terrain"):
            self.assertIn(expected, command)
        self.assertNotIn("--srs", command)
        self.assertEqual(command[-3:], ["cloud.laz", "fp.gpkg", "out"])
        # Since roofer 1.1 the plane detection values go in the configuration
        # file (their command-line names are deprecated); a roofer older than
        # 1.1 given in the parameters gets them on the command line.
        options = {"complexity": 0.888, "plane_epsilon": 0.3, "plane_min_points": 15,
                   "density_cap": 20.0, "clip_terrain": True, "srs": "",
                   "config": "run/roofer.toml", "legacy": False}
        command = algorithm.roofer_command("roofer", "cloud.laz", "fp.gpkg", "out", ("2.2",), 4,
                                           options)
        self.assertEqual(command[1:3], ["--config", "run/roofer.toml"])
        self.assertFalse([word for word in command if word.startswith("--plane-detect")],
                         command)
        self.assertEqual(algorithm.roofer_config_text(options),
                         "[reconstruction.plane-detector]\nplane-epsilon = 0.3\n"
                         "min-plane-points = 15\n")
        command = algorithm.roofer_command("roofer", "cloud.laz", "fp.gpkg", "out", ("2.2",), 4,
                                           dict(options, legacy=True))
        self.assertNotIn("--config", command)
        self.assertEqual(command[command.index("--plane-detect-epsilon") + 1], "0.3")
        self.assertEqual(command[command.index("--plane-detect-min-points") + 1], "15")
        self.assertTrue(algorithm.legacy_options("roofer 1.0.0 (0abc)"))
        self.assertFalse(algorithm.legacy_options(f"roofer {ROOFER_VERSION} (4c7e)"))
        self.assertFalse(algorithm.legacy_options("roofer (unknown version)"))
        self.assertEqual(algorithm.default_jobs(36), 8)
        self.assertEqual(algorithm.default_jobs(1), 2)

    def _buildings3d(self, source, folder, feedback=None, footprints=None, **extra):
        footprints = footprints or polygon_layer(
            self.out / f"fp_{abs(hash(str(folder))) % 10 ** 8}.gpkg", [box_wkt(*self.roof)],
            name="roof")
        parameters = {"INPUT": str(source), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
                      "LOAD_AS_LAYER": False}
        parameters.update(extra)
        return run("aeriallidar:buildings3d", parameters, feedback)

    def _assert_one_roof(self, result, feedback, folder, stem="t"):
        self.assertEqual(result["MODELLED"], 1, feedback.text()[-3000:])
        buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        self.assertTrue(buildings.isValid())
        feature = next(buildings.getFeatures())
        self.assertAlmostEqual(float(feature["height"]), 6.0, delta=0.3)
        self.assertEqual(Path(result["CITYJSON"]).parent, Path(folder))
        self.assertEqual(Path(result["GEOPACKAGE"]).parent, Path(folder))
        record = json.loads((Path(folder) / f"{stem}_buildings_run.json").read_text(
            encoding="utf-8"))
        self.assertEqual(Path(record["cityjson"]).parent, Path(folder))
        del feature, buildings

    def test_43_crs_parameter_without_authority_code_is_refused_at_once(self):
        """roofer takes --srs only as an authority code: a CRS without
        one is refused at the parameter check, before any setup, while a
        point cloud without CRS and an EPSG code still gives a model."""
        from qgis.core import QgsCoordinateReferenceSystem as Crs
        algorithm = module("processing.buildings3d_algorithm")
        custom = Crs.fromProj("+proj=tmerc +lat_0=0 +lon_0=3.00001 +k=0.9996 +x_0=500000 "
                              "+y_0=0 +ellps=GRS80 +units=m +no_defs")
        self.assertTrue(custom.isValid())
        self.assertEqual(custom.authid(), "")
        no_crs = self.out / "no_crs.las"
        if not no_crs.exists():
            strip_crs(SOURCE, no_crs)
        folder = self.out / "buildings3d_custom_crs"
        feedback = Feedback()
        with self.assertRaises(QgsProcessingException) as caught:
            self._buildings3d(no_crs, folder, feedback, CRS=custom)
        self.assertIn("authority code", str(caught.exception))
        # Refused before roofer was even looked for, and nothing was written.
        self.assertFalse(any("Reconstruction program" in line for line in feedback.infos),
                         feedback.text())
        self.assertFalse(folder.exists() and any(folder.iterdir()))
        context = QgsProcessingContext()
        instance = algorithm.Buildings3DAlgorithm()
        instance.initAlgorithm()
        footprints = polygon_layer(self.out / "fp_crs.gpkg", [box_wkt(*self.roof)], name="roof")
        ok, message = instance.checkParameterValues(
            {"INPUT": str(no_crs), "FOOTPRINTS": footprints, "OUTPUT": str(folder),
             "CRS": custom}, context)
        self.assertFalse(ok)
        self.assertIn("authority code", message)
        self.assertEqual(algorithm.roofer_srs(Crs("EPSG:32631")), "EPSG:32631")
        self.assertEqual(algorithm.roofer_srs(custom), "")
        self.assertEqual(algorithm.roofer_srs(Crs()), "")
        self.assertEqual(algorithm.declared_crs_problem(Crs()), "")
        self.assertEqual(algorithm.declared_crs_problem(Crs("EPSG:32631")), "")
        # The same file with the CRS given by its code is modelled.
        folder = self.out / "buildings3d_epsg_param"
        result, feedback = self._buildings3d(no_crs, folder, footprints=footprints,
                                             CRS="EPSG:32631")
        self._assert_one_roof(result, feedback, folder, "no_crs")
        self.assertTrue(any("from the CRS parameter" in line for line in feedback.infos))

    def test_44_paths_with_accents_and_cjk_are_modelled(self):
        """On Windows roofer cannot open a path outside ASCII; it then works in
        a short work folder and the finished files are moved in."""
        before = work_folders()
        odd = self.out / "Donn\u00e9es \u00e9t\u00e9 \u5efa\u7269"
        odd.mkdir(exist_ok=True)
        source = odd / "B\u00e2timent \u4e00.las"
        shutil.copyfile(SOURCE, source)
        footprints = polygon_layer(odd / "emprises \u00e9.gpkg", [box_wkt(*self.roof)],
                                   name="roof")
        cases = [
            (source, odd / "R\u00e9sultats \u4e00", {}),
            (SOURCE, self.out / "\u7d50\u679c \u00fc", {"KEEP_RAW": True}),
            (source, self.out / "ascii_result_of_odd_input", {}),
        ]
        for case_source, folder, extra in cases:
            result, feedback = self._buildings3d(case_source, folder, footprints=footprints,
                                                 **extra)
            stem = Path(case_source).stem
            self._assert_one_roof(result, feedback, folder, stem)
            names = sorted(entry.name for entry in folder.iterdir())
            expected = sorted([stem + name[1:] for name in DELIVERY]
                              + ([f"{stem}_roofer_raw"] if extra else []))
            self.assertEqual(names, expected, ascii(names))
            if extra:
                kept = folder / f"{stem}_roofer_raw"
                self.assertTrue(list((kept / "out").glob("*.city.jsonl")))
                self.assertTrue((kept / "footprints.gpkg").is_file())
            if sys.platform == "win32":
                self.assertTrue(any("works in" in line for line in feedback.infos),
                                feedback.text())
            self.assertEqual(work_folders(), before, "a work folder of roofer was left")
        self.assertEqual(source.read_bytes(), self.before)

    def test_45_long_output_folder_is_modelled(self):
        """Paths past 259 characters fail inside roofer on Windows, sometimes
        without any message: a long output folder must still work."""
        before = work_folders()
        folder = self.out / "long"
        while len(str(folder)) < 225:
            folder = folder / ("d" * min(60, 225 - len(str(folder)) - 1 or 1))
        self.assertGreaterEqual(len(str(folder)), 220)
        result, feedback = self._buildings3d(SOURCE, folder)
        self._assert_one_roof(result, feedback, folder)
        self.assertEqual(sorted(entry.name for entry in folder.iterdir()), DELIVERY)
        if sys.platform == "win32":
            self.assertTrue(any("characters long" in line for line in feedback.infos),
                            feedback.text())
        self.assertEqual(work_folders(), before)

    def _assert_cancelled_cleanly(self, feedback, folder, before):
        self.assertTrue(feedback.isCanceled())
        names = sorted(entry.name for entry in Path(folder).iterdir()) \
            if Path(folder).exists() else []
        self.assertEqual(names, [], f"left in the output folder: {ascii(names)}")
        self.assertEqual(work_folders(), before, "a work folder of roofer was left")

    def test_46_cancel_during_roofer_leaves_nothing(self):
        before = work_folders()
        for label, folder in (("plain", self.out / "cancel_roofer"),
                              ("work folder", self.out / "cancel_roofer_\u00e9")):
            feedback = CancelOn("roofer: ")
            with self.assertRaises(QgsProcessingException) as caught:
                self._buildings3d(SOURCE, folder, feedback)
            self.assertIn("Cancelled", str(caught.exception), label)
            self._assert_cancelled_cleanly(feedback, folder, before)

    def test_47_cancel_during_the_result_writing_leaves_nothing(self):
        """A Cancel ends the step that writes the result at once (its own
        cleanup does not run): no hidden temporary file, no raw folder."""
        before = work_folders()
        for label, folder, marker in (
                ("finish step", self.out / "cancel_finish", "Merging"),
                ("finish step, work folder", self.out / "cancel_finish_\u00e9", "Merging"),
                ("moving the files", self.out / "cancel_deliver", 92),
                ("moving the files, work folder", self.out / "cancel_deliver_\u00e9", 92)):
            feedback = CancelOn(marker)
            with self.assertRaises(QgsProcessingException) as caught:
                self._buildings3d(SOURCE, folder, feedback)
            self.assertIn("Cancelled", str(caught.exception), label)
            self._assert_cancelled_cleanly(feedback, folder, before)

    def test_48_roofer_without_output_says_what_roofer_said(self):
        """roofer may end with code 0 and write nothing: the error gives its own
        last messages, not advice about footprints and CRS."""
        fake = self.out / "fake_roofer" / "bin"
        fake.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            program = fake / "roofer.bat"
            program.write_text(
                "@echo off\r\n"
                "if \"%~1\"==\"--version\" (\r\n"
                f"  echo roofer {ROOFER_VERSION} stand-in\r\n  exit /b 0\r\n)\r\n"
                "echo stand-in: no building written in this run\r\nexit /b 0\r\n",
                encoding="ascii")
        else:
            program = fake / "roofer"
            program.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"--version\" ]; then "
                f"echo 'roofer {ROOFER_VERSION} stand-in'; exit 0; fi\n"
                "echo 'stand-in: no building written in this run'\nexit 0\n",
                encoding="ascii")
            program.chmod(0o755)
        folder = self.out / "buildings3d_empty"
        with self.assertRaises(QgsProcessingException) as caught:
            self._buildings3d(SOURCE, folder, ROOFER=str(program))
        message = str(caught.exception)
        self.assertIn("no building written in this run", message)
        self.assertNotIn("coordinate reference system", message)
        self.assertEqual(list(folder.iterdir()), [])

    def test_48b_roofer_under_a_profile_with_accents(self):
        """roofer lives in the user's home: under an account name with an accent
        its PROJ data path is not ASCII, PROJ cannot open proj.db and every
        --srs is refused. The data files are then given to it by an ASCII path."""
        program_module = module("utils.roofer_program")
        if not program_module.is_installed():
            self.skipTest("roofer is not installed")
        home = self.out / "Frédéric 一" / "roofer"
        if not home.exists():
            shutil.copytree(program_module.install_dir(), home)
        program = program_module.executable(home)
        no_crs = self.out / "no_crs.las"
        if not no_crs.exists():
            strip_crs(SOURCE, no_crs)
        folder = self.out / "buildings3d_accented_home"
        result, feedback = self._buildings3d(no_crs, folder, ROOFER=str(program),
                                             CRS="EPSG:32631")
        self._assert_one_roof(result, feedback, folder, "no_crs")
        if sys.platform == "win32":
            self.assertTrue(any("data files" in line for line in feedback.infos),
                            feedback.text())

    def test_49_work_folder_helpers(self):
        """The pieces of the work folder, on their own: which paths need it,
        where it goes, the hard link, the copy that a Cancel stops."""
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        reasons = algorithm.work_folder_reasons
        short = Path("C:/data/tile.las")
        self.assertEqual(reasons(short, Path("C:/out"), "tile", platform="win32"), [])
        self.assertEqual(reasons(Path("/d\u00e9/t.las"), Path("/r\u00e9"), "t",
                                 platform="linux"), [])
        self.assertIn("point cloud", reasons(Path("C:/Donn\u00e9es/t.las"), Path("C:/out"), "t",
                                             platform="win32")[0])
        self.assertIn("output folder", reasons(short, Path("C:/\u7d50\u679c"), "tile",
                                               platform="win32")[0])
        self.assertIn("output folder", reasons(short, Path("C:/out"), "B\u00e2timent",
                                               platform="win32")[0])
        self.assertIn("characters long", reasons(short, Path("C:/" + "d" * 210), "tile",
                                                 platform="win32")[0])
        self.assertEqual(reasons(short, Path("C:/" + "d" * 180), "tile", platform="win32"), [])
        self.assertIn("data files", reasons(short, Path("C:/out"), "tile",
                                            share=Path("C:/Users/Fr\u00e9d\u00e9ric/share"),
                                            platform="win32")[0])
        # Per user account, best first: %LOCALAPPDATA% when its path is ASCII
        # and short, then a folder of the account in ProgramData; never the
        # Public folder, which every interactive user may change.
        local = "C:\\Users\\ann\\AppData\\Local"
        roots = algorithm.work_roots({"LOCALAPPDATA": local, "ProgramData": "C:\\ProgramData",
                                      "ALLUSERSPROFILE": "C:\\ProgramData",
                                      "PUBLIC": "C:\\Users\\Public"}, key="1a2b3c4d")
        self.assertEqual(roots[0], Path(local) / "LiDAR AI Classifier work")
        # Never inside the licence folder (its presence means "licence moved").
        self.assertNotIn("LiDAR AI Classifier", [part for part in roots[0].parts[:-1]])
        self.assertEqual(roots[1], Path("C:/ProgramData/LiDAR AI Classifier work 1a2b3c4d"))
        self.assertEqual(len([root for root in roots if "ProgramData" in str(root)]), 1)
        self.assertFalse([root for root in roots if "Public" in str(root)])
        self.assertTrue(all(str(root).isascii() for root in roots))
        accented = "C:\\Users\\Fr\u00e9d\u00e9ric\\AppData\\Local"
        roots = algorithm.work_roots({"LOCALAPPDATA": accented,
                                      "ProgramData": "C:\\ProgramData"}, key="1a2b3c4d")
        self.assertEqual(roots[0], Path("C:/ProgramData/LiDAR AI Classifier work 1a2b3c4d"))
        self.assertNotEqual(algorithm.work_roots({}, key="1a2b3c4d")[-1],
                            algorithm.work_roots({}, key="9f8e7d6c")[-1])
        # The work folder: a hard link on the same disk, a copy otherwise; the
        # data files of roofer likewise.
        scratch = self.out / "work_unit"
        odd = scratch / "Donn\u00e9es"
        odd.mkdir(parents=True, exist_ok=True)
        source = odd / "B\u00e2timent.las"
        shutil.copyfile(SOURCE, source)
        share = scratch / "Fr\u00e9d\u00e9ric" / "share"
        (share / "proj").mkdir(parents=True, exist_ok=True)
        (share / "proj" / "proj.db").write_bytes(b"db")
        instance = algorithm.Buildings3DAlgorithm()
        root = scratch / "root"
        with patch.object(algorithm, "work_roots", return_value=[root]):
            feedback = Feedback()
            folder, cloud, data = instance._work_folder(source, share, feedback)
            self.assertTrue(str(cloud).isascii() and str(data).isascii())
            self.assertEqual(os.stat(cloud).st_nlink, 2)
            self.assertEqual((data / "proj" / "proj.db").read_bytes(), b"db")
            self.assertTrue(any("hard link" in line for line in feedback.infos))
            self.assertTrue(algorithm.remove_tree(folder))
            self.assertEqual(os.stat(source).st_nlink, 1)
            with patch.object(algorithm.os, "link", side_effect=OSError("other disk")):
                feedback = Feedback()
                folder, cloud, _data = instance._work_folder(source, None, feedback)
                self.assertEqual(cloud.read_bytes(), source.read_bytes())
                self.assertEqual(os.stat(cloud).st_nlink, 1)
                self.assertTrue(any("copied" in line for line in feedback.infos))
                self.assertTrue(algorithm.remove_tree(folder))
                # Not enough room for the copy: said with the numbers, nothing left.
                with patch.object(algorithm.shutil, "disk_usage",
                                  return_value=shutil._ntuple_diskusage(1, 1, 1000)):
                    with self.assertRaisesRegex(QgsProcessingException, "GB free"):
                        instance._work_folder(source, None, Feedback())
                # Nothing left: the empty work root is removed with the folder.
                self.assertFalse(root.exists() and list(root.iterdir()))
        # Delivery: across disks the files are copied under hidden names, and a
        # Cancel during the copy leaves neither a temporary file nor a change.
        staging = scratch / "staging"
        target = scratch / "target"
        staging.mkdir()
        target.mkdir()
        for name in ("a.json", "b.gpkg"):
            (staging / name).write_bytes(b"new " + name.encode())
        (target / "a.json").write_bytes(b"old")
        real_replace = os.replace

        def across_disks(first, second):
            if Path(first).parent == staging:
                raise OSError(17, "not the same device")
            return real_replace(first, second)

        calls = {"n": 0}

        def cancel_on_second_file():
            calls["n"] += 1
            return calls["n"] > 2

        files = [(staging / "a.json", "a.json"), (staging / "b.gpkg", "b.gpkg")]
        with patch.object(algorithm.os, "replace", side_effect=across_disks):
            with self.assertRaisesRegex(QgsProcessingException, "Cancelled"):
                algorithm.deliver(files, target, cancel_on_second_file)
            self.assertEqual(sorted(p.name for p in target.iterdir()), ["a.json"])
            self.assertEqual((target / "a.json").read_bytes(), b"old")
            algorithm.deliver(files, target, lambda: False)
        self.assertEqual(sorted(p.name for p in target.iterdir()), ["a.json", "b.gpkg"])
        self.assertEqual((target / "a.json").read_bytes(), b"new a.json")
        with self.assertRaisesRegex(QgsProcessingException, "was not written"):
            algorithm.deliver([(staging / "missing.json", "missing.json")], target,
                              lambda: False)
        # A file that cannot be moved in is said in words, not as a traceback.
        (staging / "a.json").write_bytes(b"newer")
        with patch.object(algorithm, "copy_file",
                          side_effect=FileNotFoundError(2, "No such file or directory",
                                                        str(target / ".b3dx.0"))):
            with patch.object(algorithm.os, "replace", side_effect=across_disks):
                with self.assertRaisesRegex(QgsProcessingException,
                                            "could not be moved into the output folder"):
                    algorithm.deliver([(staging / "a.json", "a.json")], target, lambda: False)
        self.assertEqual((target / "a.json").read_bytes(), b"new a.json")
        shutil.rmtree(scratch, ignore_errors=True)

    # ---- 3D buildings: paths QGIS opens on Windows (review 2, #8) --------
    def test_50_paths_qgis_opens_stay_within_the_windows_limit(self):
        """QGIS on Windows is not long path aware: every path of a run in the
        output folder fits in 259 characters, or the run is refused before
        anything is written, with what to change."""
        algorithm = module("processing.buildings3d_algorithm")
        stem = "LHD_FXX_0897_6267_PTS_C_LAMB93_IGN69"
        self.assertEqual(len(stem), 36)

        def folder(length):
            text = "C:\\" + "d" * (length - 3)
            self.assertEqual(len(text), length)
            return text

        # The case of the review: a 160-character folder and a 36-character
        # name fit; so does a long folder with a short name.
        for length, name, keep in ((160, stem, False), (160, stem, True), (225, "t", False)):
            self.assertEqual(algorithm.output_path_problem(folder(length), name, keep,
                                                           platform="win32"), "")
            longest = max(len(path) for path in algorithm.output_paths(folder(length), name,
                                                                       keep))
            self.assertLessEqual(longest, 259, (length, name, keep))
        # Staged files have short fixed names: the longest the finish step
        # writes is the journal of the GeoPackage being written.
        self.assertEqual(Path(algorithm.STAGED_NAMES["geopackage"]).stem + ".part.gpkg-journal",
                         algorithm.LONGEST_STAGED_NAME)
        # Too long: refused, with the room left for the folder.
        problem = algorithm.output_path_problem(folder(230), stem, False, platform="win32")
        self.assertIn("259 characters", problem)
        self.assertIn("at most 199 characters", problem)
        self.assertIn("Nothing was written", problem)
        self.assertEqual(algorithm.output_path_problem(folder(199), stem, False,
                                                       platform="win32"), "")
        self.assertIn("do not keep the raw output",
                      algorithm.output_path_problem(folder(199), stem, True, platform="win32"))
        self.assertIn("259 characters",
                      algorithm.output_path_problem(folder(200), stem, False, platform="win32"))
        self.assertEqual(algorithm.output_path_problem(folder(400), stem, True,
                                                       platform="linux"), "")
        self.assertIn("262 characters long",
                      algorithm.source_path_problem(folder(256) + "\\t.las", platform="win32"))
        self.assertEqual(algorithm.source_path_problem(folder(250) + "\\t.las",
                                                       platform="win32"), "")
        # A run that would be refused writes nothing, not even its folder.
        if sys.platform == "win32":
            target = self.out / "too_long"
            while len(str(target)) < 236:
                target = target / ("d" * min(60, 236 - len(str(target)) - 1 or 1))
            with self.assertRaisesRegex(QgsProcessingException, "259 characters"):
                self._buildings3d(SOURCE, target, KEEP_RAW=True)
            self.assertFalse(target.exists())
        # A folder left with paths past the limit is still removed.
        deep = self.out / "deep_leftover"
        if sys.platform == "win32":
            long_file = algorithm.extended_path(deep) + "\\" + "\\".join(["e" * 60] * 5)
            os.makedirs(long_file)
            with open(long_file + "\\f.txt", "w") as stream:
                stream.write("x")
            self.assertTrue(algorithm.remove_tree(deep))
            self.assertFalse(os.path.lexists(algorithm.extended_path(deep)))

    # ---- 3D buildings: the work folder is private (review 2, #9) ---------
    def _security(self, path):
        algorithm = module("processing.buildings3d_algorithm")
        text = algorithm.security_text(path)
        rules = text.split("D:", 1)[1]
        import re
        return rules, set(re.findall(r";;;([^)]+)\)", rules))

    def test_51_work_folder_is_private_to_the_user_account(self):
        """The work folder holds a copy or link of the point cloud, the
        footprints and the result: no other account may list, read or add
        files in it, and a folder above it created by another account is
        refused."""
        if sys.platform != "win32":
            self.skipTest("Windows access rules")
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        me = algorithm.current_user_sid()
        scratch = self.out / "private_unit"
        odd = scratch / "Donn\u00e9es"
        odd.mkdir(parents=True, exist_ok=True)
        source = odd / "B\u00e2timent.las"
        shutil.copyfile(SOURCE, source)
        shared = scratch / "shared"
        shared.mkdir()
        # A parent folder whose rules let every user in, as ProgramData does.
        subprocess_run(["icacls", str(shared), "/grant", "*S-1-5-32-545:(OI)(CI)(M)"])
        root = shared / "LiDAR AI Classifier" / "work"
        instance = algorithm.Buildings3DAlgorithm()
        with patch.object(algorithm, "work_roots", return_value=[root]):
            folder, cloud, _data = instance._work_folder(source, None, Feedback())
            try:
                for path in (root, folder):
                    rules, sids = self._security(path)
                    self.assertTrue(rules.startswith("P"), f"{path}: {rules}")   # protected
                    self.assertEqual(sids, {me, "SY", "BA"}, f"{path}: {rules}")
                # What roofer writes there inherits the same rules.
                (folder / "out").mkdir()
                (folder / "out" / "x.txt").write_text("x")
                self.assertEqual(self._security(folder / "out" / "x.txt")[1], {me, "SY", "BA"})
                self.assertTrue((folder / algorithm.LOCK_NAME).is_file())
            finally:
                self.assertTrue(algorithm.remove_tree(folder))
        # A root that another account created first is refused, and the next
        # root is used.
        foreign = scratch / "foreign" / "LiDAR AI Classifier work 1a2b3c4d"
        foreign.mkdir(parents=True)
        second = scratch / "second" / "LiDAR AI Classifier work 1a2b3c4d"
        real_owner = algorithm.owner_sid

        def owner(path):
            return "S-1-5-21-1-2-3-4242" if "foreign" in str(path) else real_owner(path)

        feedback = Feedback()
        with patch.object(algorithm, "owner_sid", side_effect=owner), \
                patch.object(algorithm, "work_roots", return_value=[foreign, second]):
            self.assertIn("another user account", algorithm.prepare_work_root(foreign))
            folder, _cloud, _data = instance._work_folder(source, None, feedback)
            self.assertEqual(folder.parent, second)
            self.assertTrue(algorithm.remove_tree(folder))
            self.assertEqual(list(foreign.iterdir()), [])
            with patch.object(algorithm, "work_roots", return_value=[foreign]):
                with self.assertRaisesRegex(QgsProcessingException, "another user account"):
                    instance._work_folder(source, None, Feedback())
        # A root that is a junction to somewhere else is refused too.
        elsewhere = scratch / "elsewhere"
        elsewhere.mkdir()
        junction = scratch / "junction"
        subprocess_run(["cmd", "/c", "mklink", "/J", str(junction), str(elsewhere)])
        self.assertIn("not a plain folder", algorithm.prepare_work_root(junction))
        # Only the files roofer writes for a run are read back.
        results = scratch / "results"
        (results / "sub").mkdir(parents=True)
        for name in ("500008_5600016.city.jsonl", "-00012_-00034.city.jsonl",
                     "extra.city.jsonl", "sub/000001_000002.city.jsonl", "x.txt"):
            (results / name).write_text("{}")
        self.assertEqual([path.name for path in algorithm.roofer_outputs(results)],
                         ["-00012_-00034.city.jsonl", "500008_5600016.city.jsonl"])
        os.rmdir(junction)
        shutil.rmtree(scratch, ignore_errors=True)

    # ---- 3D buildings: work folders left by a stopped QGIS (review 2, #10) --
    def test_52_stale_work_folders_are_removed_and_said(self):
        """A work folder of a run that QGIS could not end (QGIS closed or
        killed) is removed at the start of the next run, which says so with
        the size; a folder that a running process uses is kept."""
        import subprocess
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        root = self.out / "stale_unit" / "LiDAR AI Classifier" / "work"
        self.assertEqual(algorithm.prepare_work_root(root), "")

        def folder(name, lock=None, age=0.0, size=0):
            path = root / name
            algorithm.make_private_folder(path)
            if size:
                (path / "cloud.laz").write_bytes(b"\0" * size)
            if lock is not None:
                (path / algorithm.LOCK_NAME).write_text(json.dumps(lock), encoding="utf-8")
            if age:
                moment = time.time() - age
                for item in [path] + list(path.iterdir()):
                    os.utime(item, (moment, moment))
            return path

        ended = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                               capture_output=True, text=True, check=True)
        dead_pid = int(ended.stdout.strip().splitlines()[-1])
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        try:
            running, started = algorithm.process_state(sleeper.pid)
            self.assertTrue(running)
            _me, my_start = algorithm.process_state(os.getpid())
            stale = [
                folder("aaaaaaa1", {"pid": dead_pid, "process_started": 1, "started": 0},
                       size=3_000_000),
                # The same process number, given to another program since.
                folder("aaaaaaa2", {"pid": sleeper.pid, "process_started": (started or 0) + 1,
                                    "started": 0}),
                folder("aaaaaaa3", age=2 * 86400),
            ]
            kept = [
                folder("bbbbbbb1", {"pid": sleeper.pid, "process_started": started,
                                    "started": 0}),
                folder("bbbbbbb2", {"pid": os.getpid(), "process_started": my_start,
                                    "started": 0}),
                folder("bbbbbbb3", age=600),
            ]
            other = root / "not-a-run"
            other.mkdir()
            with patch.object(algorithm, "work_roots", return_value=[root]), \
                    patch.object(algorithm, "legacy_work_roots", return_value=[]):
                self.assertEqual(sorted(algorithm.stale_work_folders()), sorted(stale))
                # Another account's folder in a shared root is not this run's to remove.
                real_owner = algorithm.owner_sid
                with patch.object(algorithm, "owner_sid",
                                  side_effect=lambda p: "S-1-5-21-9-9-9-9" if "aaaaaaa1" in
                                  str(p) else real_owner(p)):
                    self.assertNotIn(root / "aaaaaaa1", algorithm.stale_work_folders())
                feedback = Feedback()
                algorithm.Buildings3DAlgorithm._remove_stale_work_folders(feedback)
            text = feedback.text()
            self.assertIn("Removed 3 work folder(s)", text)
            self.assertIn("3 MB freed", text)
            self.assertIn("did not end", text)
            for path in stale:
                self.assertFalse(path.exists(), path)
            for path in kept + [other]:
                self.assertTrue(path.exists(), path)
        finally:
            sleeper.kill()
            sleeper.wait()
        # In a real run: a stale folder in the first work root is removed and said.
        first = algorithm.work_roots()[0]
        self.assertEqual(algorithm.prepare_work_root(first), "")
        leftover = first / "ccccccc1"
        algorithm.make_private_folder(leftover)
        (leftover / "cloud.laz").write_bytes(b"\0" * 2_000_000)
        (leftover / algorithm.LOCK_NAME).write_text(json.dumps({"pid": dead_pid}),
                                                    encoding="utf-8")
        result, feedback = self._buildings3d(SOURCE, self.out / "after_stale")
        self.assertEqual(result["MODELLED"], 1)
        self.assertFalse(leftover.exists())
        self.assertTrue(any("Removed 1 work folder(s)" in line and "2 MB freed" in line
                            for line in feedback.infos), feedback.text())
        for path in kept:
            algorithm.remove_tree(path)

    # ---- 3D buildings: a read-only point cloud (review 2, #11) -----------
    def test_53_read_only_point_cloud_link_is_removed(self):
        """The hard link to a read-only point cloud is removed at the end of
        the run, the point cloud stays read-only, and a folder that cannot be
        removed is said with its real reason."""
        if sys.platform != "win32":
            self.skipTest("read-only attribute of Windows")
        import stat as stat_module
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        scratch = self.out / "read_only_unit"
        odd = scratch / "Fr\u00e9d\u00e9ric"
        odd.mkdir(parents=True, exist_ok=True)
        source = odd / "tile.las"
        shutil.copyfile(SOURCE, source)
        os.chmod(source, stat_module.S_IREAD)
        instance = algorithm.Buildings3DAlgorithm()
        root = scratch / "root"

        def read_only(path):
            return bool(os.stat(path).st_file_attributes & stat_module.FILE_ATTRIBUTE_READONLY)

        try:
            for label, ignore in (("delete without touching the attribute", None),
                                  ("clear, delete and restore", False)):
                with patch.object(algorithm, "work_roots", return_value=[root]):
                    folder, cloud, _data = instance._work_folder(source, None, Feedback())
                self.assertEqual(os.stat(source).st_nlink, 2, label)
                self.assertTrue(read_only(cloud), label)
                started = time.monotonic()
                if ignore is None:
                    gone = algorithm.remove_tree(folder)
                else:
                    with patch.object(algorithm, "_delete_ignoring_read_only",
                                      return_value=ignore):
                        gone = algorithm.remove_tree(folder)
                self.assertTrue(gone, label)
                self.assertLess(time.monotonic() - started, 2.0, label)
                self.assertEqual(os.stat(source).st_nlink, 1, label)
                self.assertTrue(read_only(source), f"{label}: the point cloud lost read-only")
                self.assertEqual(source.read_bytes(), self.before)
            # The warning names what really stopped the removal.
            held = scratch / "held"
            held.mkdir()
            stream = open(held / "x.bin", "wb")
            try:
                self.assertEqual(algorithm.remove_tree_reason(held, attempts=1),
                                 "a program still holds a file in it")
            finally:
                stream.close()
            self.assertTrue(algorithm.remove_tree(held))
            locked = scratch / "locked"
            locked.mkdir()
            (locked / "cloud.las").write_bytes(b"x")
            os.chmod(locked / "cloud.las", stat_module.S_IREAD)
            refusal = PermissionError(13, "Access is denied", str(locked / "cloud.las"), 5)
            with patch.object(algorithm, "unlink_read_only", side_effect=refusal):
                reason = algorithm.remove_tree_reason(locked, attempts=1)
            self.assertEqual(reason, "Access is denied: cloud.las")
            self.assertTrue(algorithm.remove_tree(locked))
        finally:
            os.chmod(source, stat_module.S_IWRITE)
            shutil.rmtree(scratch, ignore_errors=True)

    # ---- 3D buildings: identifiers, delivery, units (final review) --------
    def _city_checked(self, path):
        """The CityJSON file at ``path``, after checking that every building
        and its parts name each other. Returns (objects, {building: counts of
        its surfaces by type})."""
        city = json.loads(Path(path).read_text(encoding="utf-8"))
        objects = city["CityObjects"]
        counts = {}
        owners = {}
        for identifier, city_object in objects.items():
            if city_object["type"] != "Building":
                self.assertEqual(city_object["type"], "BuildingPart", identifier)
                self.assertEqual(len(city_object["parents"]), 1, identifier)
                self.assertEqual(objects[city_object["parents"][0]]["type"], "Building")
                self.assertIn(identifier, objects[city_object["parents"][0]]["children"])
                continue
            counts[identifier] = {}
            for child in city_object.get("children") or []:
                self.assertEqual(objects[child]["type"], "BuildingPart", (identifier, child))
                self.assertEqual(objects[child]["parents"], [identifier])
                self.assertNotIn(child, owners, "one part for two buildings")
                owners[child] = identifier
                geometry = max(objects[child]["geometry"], key=lambda g: float(g["lod"]))
                kinds = geometry["semantics"]["surfaces"]
                for value in geometry["semantics"]["values"][0]:
                    kind = kinds[value]["type"]
                    counts[identifier][kind] = counts[identifier].get(kind, 0) + 1
        return objects, counts

    def test_54_identifiers_like_part_names_stay_apart(self):
        """roofer names the parts of a building 'name-0', 'name-1'...: a
        footprint whose own identifier is 'block-0' must not be taken for the
        part of the building 'block' (final review, GEO-01)."""
        x0, y0, x1, y1 = self.roof
        third = (x1 - x0) / 3
        names = ["block", "block-0", "Bât 3 一"]
        layer = identified_layer(
            [box_wkt(x0 + n * third, y0, x0 + (n + 1) * third, y1) for n in range(3)], names)
        folder = self.out / "buildings3d_identifiers"
        result, feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": layer, "ID_FIELD": "bid", "OUTPUT": str(folder),
            "LOAD_AS_LAYER": False, "KEEP_RAW": True})
        self.assertEqual(result["MODELLED"], 3, feedback.text()[-3000:])
        objects, counts = self._city_checked(result["CITYJSON"])
        self.assertEqual(sorted(counts), sorted(names))
        self.assertEqual(len(objects), 6, sorted(objects))
        for name in names:
            self.assertEqual(objects[name]["attributes"]["bid"], name)
            self.assertNotIn("footprint_id", objects[name]["attributes"])
            self.assertEqual(len(objects[name]["children"]), 1, name)
            self.assertGreaterEqual(counts[name].get("RoofSurface", 0), 1, name)
            self.assertGreaterEqual(counts[name].get("WallSurface", 0), 4, name)
        # The parts keep roofer's way of naming them; the one whose name is
        # taken by a building gets an ending.
        self.assertEqual(objects["block"]["children"], ["block-0_part"])
        self.assertEqual(objects["block-0"]["children"], ["block-0-0"])
        self.assertEqual(objects[names[2]]["children"], [names[2] + "-0"])
        buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        surfaces = QgsVectorLayer(result["SURFACES"], "surfaces", "ogr")
        rows = {f["id"]: (f["modelled"], f["parts"]) for f in buildings.getFeatures()}
        self.assertEqual(rows, {name: (1, 1) for name in names})
        written = {}
        for feature in surfaces.getFeatures():
            self.assertEqual(objects[feature["part"]]["parents"], [feature["building"]])
            kinds = written.setdefault(feature["building"], {})
            kinds[feature["type"]] = kinds.get(feature["type"], 0) + 1
        self.assertEqual(written, counts)
        del buildings, surfaces
        # What roofer was given: numbers of the tool, with the user's identifier
        # next to them (kept with the raw output).
        given = QgsVectorLayer(f"{folder / 't_roofer_raw' / 'footprints.gpkg'}|layername=footprints",
                               "given", "ogr")
        self.assertTrue(given.isValid())
        pairs = sorted((f["bid"], f["footprint_id"]) for f in given.getFeatures())
        self.assertEqual(pairs, [("f0000001", names[0]), ("f0000002", names[1]),
                                 ("f0000003", names[2])])
        del given
        # Valid identifiers give the result of before: the part of 'annex' is 'annex-0'.
        plain = identified_layer(
            [box_wkt(x0 + n * third, y0, x0 + (n + 1) * third, y1) for n in range(2)],
            ["block", "annex"])
        result, _feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": plain, "ID_FIELD": "bid",
            "OUTPUT": str(self.out / "buildings3d_identifiers_plain"), "LOAD_AS_LAYER": False})
        objects, _counts = self._city_checked(result["CITYJSON"])
        self.assertEqual(sorted(objects), ["annex", "annex-0", "block", "block-0"])

    def test_55_output_roofer_should_never_write_is_refused(self):
        """An identifier written twice, a building whose part is another
        building, a part that is not a part: each stops the run with the
        reason and delivers nothing (final review, GEO-01). Seen through real
        runs, with a stand-in for roofer that writes such an output."""
        x0, y0, _x1, _y1 = self.roof
        one = identified_layer([box_wkt(x0, y0, x0 + 4, y0 + 4)], ["block"])
        two = identified_layer([box_wkt(x0, y0, x0 + 4, y0 + 4),
                                box_wkt(x0 + 6, y0, x0 + 10, y0 + 4)], ["block", "annex"])
        cases = [
            ("twice", one, [stand_in_feature("f0000001"), stand_in_feature("f0000001")],
             "identifier 'f0000001' for two objects"),
            ("child", two, [stand_in_feature("f0000001", children=["f0000002"]),
                            stand_in_feature("f0000002", corner=(6, 0))],
             "building 'block' names 'annex' as its part, and that object is a Building"),
            ("part type", one, [stand_in_feature("f0000001", part="Building")],
             "is a Building"),
        ]
        before = work_folders()
        for label, layer, features, expected in cases:
            program = stand_in_roofer(self.out / f"stand_in_{label.replace(' ', '_')}", features)
            folder = self.out / f"buildings3d_refused_{label.replace(' ', '_')}"
            with self.assertRaises(QgsProcessingException, msg=label) as caught:
                run("aeriallidar:buildings3d", {
                    "INPUT": str(SOURCE), "FOOTPRINTS": layer, "ID_FIELD": "bid",
                    "OUTPUT": str(folder), "ROOFER": str(program), "LOAD_AS_LAYER": False})
            message = str(caught.exception)
            self.assertIn(expected, message, label)
            self.assertIn("nothing was delivered", message.lower(), label)
            self.assertEqual([entry.name for entry in folder.iterdir()], [], label)
        self.assertEqual(work_folders(), before)
        # The same stand-in with a sound output is delivered: the refusals
        # above come from the output, not from the stand-in.
        program = stand_in_roofer(self.out / "stand_in_sound",
                                  [stand_in_feature("f0000001"),
                                   stand_in_feature("f0000002", corner=(6, 0))])
        folder = self.out / "buildings3d_stand_in_sound"
        result, feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": two, "ID_FIELD": "bid", "OUTPUT": str(folder),
            "ROOFER": str(program), "LOAD_AS_LAYER": False})
        self.assertEqual(result["MODELLED"], 2, feedback.text()[-2000:])
        objects, counts = self._city_checked(result["CITYJSON"])
        self.assertEqual(sorted(objects), ["annex", "annex-0", "block", "block-0"])
        self.assertEqual(counts["block"], {"GroundSurface": 1, "WallSurface": 4,
                                           "RoofSurface": 1})

    def test_55b_an_odd_building_is_delivered_with_its_flag(self):
        """A model without a wall surface and a building roofer returned
        without an outline, among normal ones: the run succeeds, the normal
        buildings are those of a run without the odd ones, the odd ones are
        delivered with their flag, a warning names them and the counts are
        the same in the layers, the CityJSON file, the run record and the
        summary. One odd building never costs the whole tile."""
        x0, y0, _x1, _y1 = self.roof
        names = ["first", "second", "open", "bare"]
        boxes = [box_wkt(x0 + 6 * n, y0, x0 + 6 * n + 4, y0 + 4) for n in range(4)]
        normal = [stand_in_feature("f0000001"), stand_in_feature("f0000002", corner=(6, 0))]
        odd = [stand_in_feature("f0000003", walls=False, corner=(12, 0)),
               stand_in_feature("f0000004", outline=False, corner=(18, 0))]

        def delivered(label, count, features):
            program = stand_in_roofer(self.out / f"stand_in_odd_{label}", features)
            folder = self.out / f"buildings3d_odd_{label}"
            result, feedback = run("aeriallidar:buildings3d", {
                "INPUT": str(SOURCE), "FOOTPRINTS": identified_layer(boxes[:count],
                                                                     names[:count]),
                "ID_FIELD": "bid", "OUTPUT": str(folder), "ROOFER": str(program),
                "LOAD_AS_LAYER": False})
            rows = {}
            for key in ("BUILDINGS", "SURFACES"):
                layer = QgsVectorLayer(result[key], key, "ogr")
                self.assertTrue(layer.isValid(), key)
                fields = [field.name() for field in layer.fields()]
                rows[key] = [dict(zip(fields, (str(value) for value in feature.attributes())),
                                  wkb=feature.geometry().asWkb().data().hex(),
                                  area=feature.geometry().area(),
                                  box=feature.geometry().boundingBox().toString(2))
                             for feature in layer.getFeatures()]
                del layer
            city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
            record = json.loads((folder / "t_buildings_run.json").read_text(encoding="utf-8"))
            return result, feedback, rows, city, record

        result, feedback, rows, city, record = delivered("with", 4, normal + odd)
        plain_result, plain_feedback, plain_rows, plain_city, plain_record = delivered(
            "without", 2, normal)
        # The run succeeded, and says what it found.
        self.assertEqual((result["MODELLED"], result["NOT_MODELLED"], result["TO_REVIEW"]),
                         (4, 0, 2), feedback.text()[-2000:])
        incomplete = [line for line in feedback.warnings if "without a roof surface" in line]
        bare = [line for line in feedback.warnings if "without an outline" in line]
        self.assertEqual(len(incomplete), 1, feedback.warnings)
        self.assertIn("flagged INCOMPLETE_MODEL", incomplete[0])
        self.assertTrue(any("2 building(s) are flagged for review (INCOMPLETE_MODEL: 1, "
                            "NO_OUTLINE: 1)" in line for line in feedback.warnings),
                        feedback.warnings)
        self.assertIn("1 building(s) have a 3D model without a roof surface or without a wall "
                      "surface ('open')", incomplete[0])
        self.assertEqual(len(bare), 1, feedback.warnings)
        self.assertIn("1 building(s) came back from roofer without an outline ('bare')", bare[0])
        self.assertIn("flagged NO_OUTLINE", bare[0])
        self.assertTrue(any("Buildings: 4; with a 3D model: 4 (of which 1 incomplete)" in line
                            for line in feedback.infos), feedback.infos[-6:])
        # The odd ones are in the layers, with their flag.
        by_id = {row["id"]: row for row in rows["BUILDINGS"]}
        self.assertEqual(sorted(by_id), sorted(names))
        self.assertEqual((by_id["open"]["modelled"], by_id["open"]["review"],
                          by_id["open"]["review_why"]), ("1", "1", "INCOMPLETE_MODEL"))
        self.assertIn("no roof surface or no wall surface", by_id["open"]["review_hint"])
        self.assertEqual((by_id["bare"]["modelled"], by_id["bare"]["review"],
                          by_id["bare"]["review_why"]), ("1", "1", "NO_OUTLINE"))
        # The building without outline is shown with the footprint given for it.
        self.assertAlmostEqual(by_id["bare"]["area"], 16.0, delta=1e-6)
        given = QgsGeometry.fromWkt(boxes[3])
        self.assertEqual(by_id["bare"]["box"], given.boundingBox().toString(2))
        kinds = {}
        for row in rows["SURFACES"]:
            kinds.setdefault(row["building"], {}).setdefault(row["type"], 0)
            kinds[row["building"]][row["type"]] += 1
        self.assertEqual(kinds["open"], {"GroundSurface": 1, "RoofSurface": 5})
        self.assertEqual(kinds["bare"], {"GroundSurface": 1, "WallSurface": 4,
                                         "RoofSurface": 1})
        # The counts agree: layers, CityJSON file, run record, summary.
        objects, counts = self._city_checked(result["CITYJSON"])
        self.assertEqual(counts, kinds)
        with_model = [name for name in counts if counts[name]]
        self.assertEqual(len(with_model), 4)
        self.assertEqual(objects["bare"]["geometry"], [])
        self.assertEqual((record["buildings"], record["modelled"], record["not_modelled"],
                          record["review"]), (4, 4, 0, 2))
        self.assertEqual((record["incomplete_models"], record["incomplete_identifiers"]),
                         (1, ["open"]))
        self.assertEqual((record["without_outline"], record["without_outline_identifiers"]),
                         (1, ["bare"]))
        self.assertEqual(record["reasons"], {"INCOMPLETE_MODEL": 1, "NO_OUTLINE": 1})
        self.assertEqual(sum(int(row["modelled"]) for row in rows["BUILDINGS"]), 4)
        self.assertEqual(sum(int(row["review"]) for row in rows["BUILDINGS"]), 2)
        # The normal buildings are those of the run without the odd ones.
        self.assertEqual((plain_result["MODELLED"], plain_result["TO_REVIEW"]), (2, 0))
        self.assertEqual([line for line in plain_feedback.warnings
                          if "Using the roofer given in the parameters" not in line], [])
        self.assertEqual((plain_record["incomplete_models"], plain_record["without_outline"]),
                         (0, 0))
        for key in ("BUILDINGS", "SURFACES"):
            owner = "id" if key == "BUILDINGS" else "building"
            kept = [row for row in rows[key] if row[owner] in names[:2]]
            self.assertEqual(kept, plain_rows[key], key)
            self.assertGreater(len(kept), 1)
        for name in ("first", "first-0", "second", "second-0"):
            self.assertEqual(city["CityObjects"][name], plain_city["CityObjects"][name], name)
        # Without the footprints (the step used on its own), the building
        # without outline keeps its row, with no geometry: never dropped.
        proc = module("utils.proc")
        alone = self.out / "finish_alone"
        alone.mkdir()
        payload = self.out / "stand_in_odd_with" / "bin" / "payload.jsonl"
        job = alone / "job.json"
        job.write_text(json.dumps({"inputs": [str(payload)], "raw": str(payload.parent),
                                   "out_dir": str(alone), "name": "alone",
                                   "crs_wkt": None, "epsg": 32631}), encoding="utf-8")
        done = proc.run([tools_env.tools_python(), str(ROOT / "tools" / "buildings3d.py"),
                         "finish", str(job)], timeout=600,
                        env=module("utils.tool_process").tool_environment())
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        layer = QgsVectorLayer(f"{alone / 'alone_buildings.gpkg'}|layername=buildings",
                               "alone", "ogr")
        found = {feature["id"]: (feature["review_why"], feature.hasGeometry())
                 for feature in layer.getFeatures()}
        del layer
        self.assertEqual(found, {"f0000001": ("", True), "f0000002": ("", True),
                                 "f0000003": ("INCOMPLETE_MODEL", True),
                                 "f0000004": ("NO_OUTLINE", False)})

    def test_55c_buildings_without_model_say_why_and_have_no_volume(self):
        """roofer 1.1 returns some buildings without a solid although it went
        through the detailed reconstruction (mode standard, a roof type, a
        volume of 0 and an RMSE): they are delivered without a model, as a
        reconstruction error, with no volume and no RMSE. A building it
        skipped keeps roofer's reason (no planes)."""
        x0, y0, _x1, _y1 = self.roof
        names = ["sound", "empty", "flat"]
        boxes = [box_wkt(x0 + 6 * n, y0, x0 + 6 * n + 4, y0 + 4) for n in range(3)]
        empty = stand_in_feature("f0000002", children=[], corner=(6, 0))
        empty["CityObjects"]["f0000002"]["attributes"].update(
            {"rf_roof_type": "slanted", "rf_volume_lod22": 0.0, "rf_rmse_lod22": 0.0})
        flat = stand_in_feature("f0000003", children=[], corner=(12, 0))
        flat["CityObjects"]["f0000003"]["attributes"].update(
            {"rf_roof_type": "no planes", "rf_extrusion_mode": "skip",
             "rf_pointcloud_unusable": True, "rf_volume_lod22": None, "rf_rmse_lod22": None})
        program = stand_in_roofer(self.out / "stand_in_without_model",
                                  [stand_in_feature("f0000001"), empty, flat])
        folder = self.out / "buildings3d_without_model"
        result, feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": identified_layer(boxes, names),
            "ID_FIELD": "bid", "OUTPUT": str(folder), "ROOFER": str(program),
            "LOAD_AS_LAYER": False})
        self.assertEqual((result["MODELLED"], result["NOT_MODELLED"], result["TO_REVIEW"]),
                         (1, 2, 2), feedback.text()[-2000:])
        layer = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        found = {feature["id"]: (feature["modelled"], feature["roof_type"],
                                 feature["review_why"], feature["volume"], feature["rmse"])
                 for feature in layer.getFeatures()}
        del layer
        self.assertEqual(found["sound"], (1, "horizontal", "", 48.0, 0.01))
        for name, reason in (("empty", "reconstruction error"), ("flat", "no planes")):
            modelled, roof_type, why, volume, rmse = found[name]
            self.assertEqual((modelled, roof_type, why), (0, reason, "NOT_MODELLED"), name)
            for value in (volume, rmse):
                self.assertTrue(value is None or str(value) == "NULL", (name, volume, rmse))
        record = json.loads((folder / "t_buildings_run.json").read_text(encoding="utf-8"))
        self.assertEqual((record["modelled"], record["not_modelled"]), (1, 2))
        self.assertEqual(record["roof_types"].get("reconstruction error"), 1, record["roof_types"])

    def test_55d_footprints_carry_the_roof_elevation_of_a_block(self):
        """The footprints step gives each outline the roof elevation of the
        LoD 1.1 block roofer builds when it finds no roof plane: about 6 m on
        the roof of the scene, none on bare ground (no building point). The
        field does not reach the delivery."""
        proc = module("utils.proc")
        buildings3d = module("tools.buildings3d")
        roofer_config = module("core.roofer_config")
        self.assertEqual(buildings3d.ROOF_FALLBACK_FIELD, roofer_config.ROOF_FALLBACK_FIELD)
        x0, y0, _x1, _y1 = self.roof
        boxes = [box_wkt(*self.roof), box_wkt(x0, y0 - 14, x0 + 8, y0 - 6)]
        folder = self.out / "footprints_fallback"
        folder.mkdir()
        target = folder / "footprints.gpkg"
        job = folder / "job.json"
        job.write_text(json.dumps({
            "items": [{"wkb": QgsGeometry.fromWkt(wkt).asWkb().data().hex(), "id": name}
                      for wkt, name in zip(boxes, ("roof", "ground"))],
            "bounds": [X0 - 100, Y0 - 100, X0 + 100, Y0 + 100], "crs_wkt": None,
            "epsg": None, "xy_factor": 1.0, "out": str(target), "cloud": str(SOURCE),
            "building_class": roofer_config.BUILDING_CLASS,
            "ground_class": roofer_config.GROUND_CLASS}), encoding="utf-8")
        done = proc.run([tools_env.tools_python(), str(ROOT / "tools" / "buildings3d.py"),
                         "footprints", str(job)], timeout=600,
                        env=module("utils.tool_process").tool_environment())
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn('"fallback_heights": 1', done.stdout)
        layer = QgsVectorLayer(f"{target}|layername=footprints", "footprints", "ogr")
        self.assertTrue(layer.isValid())
        found = {feature["footprint_id"]: feature[roofer_config.ROOF_FALLBACK_FIELD]
                 for feature in layer.getFeatures()}
        del layer
        self.assertAlmostEqual(float(found["roof"]), 6.0, delta=0.3)
        self.assertTrue(found["ground"] is None or str(found["ground"]) == "NULL", found)
        # roofer copies the fields of the footprints into its output: the
        # finish step leaves this one out of the delivery.
        feature = stand_in_feature("f0000001")
        feature["CityObjects"]["f0000001"]["attributes"][roofer_config.ROOF_FALLBACK_FIELD] = 6.0
        program = stand_in_roofer(self.out / "stand_in_fallback_field", [feature])
        result, feedback = run("aeriallidar:buildings3d", {
            "INPUT": str(SOURCE), "FOOTPRINTS": identified_layer(boxes[:1], ["roof"]),
            "ID_FIELD": "bid", "OUTPUT": str(self.out / "buildings3d_fallback_field"),
            "ROOFER": str(program), "LOAD_AS_LAYER": False})
        self.assertTrue(any("read for 1 of 1 footprints" in line for line in feedback.infos),
                        feedback.infos[-8:])
        city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
        self.assertNotIn(roofer_config.ROOF_FALLBACK_FIELD,
                         city["CityObjects"]["roof"]["attributes"])

    def test_56_kept_raw_output_survives_a_run_that_does_not_end(self):
        """With 'Keep the raw output of roofer', a rerun that is cancelled or
        fails leaves the raw output of the earlier run, and its result, as
        they were; a rerun that succeeds replaces both (final review, GEO-03)."""
        before = work_folders()
        footprints = polygon_layer(self.out / "fp_keep.gpkg", [box_wkt(*self.roof)], name="roof")
        failing = stand_in_roofer(self.out / "stand_in_silent")
        for label, folder in (("output folder", self.out / "keep_raw"),
                              ("work folder", self.out / "keep_raw_é")):
            result, feedback = self._buildings3d(SOURCE, folder, footprints=footprints,
                                                 KEEP_RAW=True)
            self.assertEqual(result["MODELLED"], 1, label)
            raw = folder / "t_roofer_raw"
            first = tree_hashes(folder)
            self.assertTrue([name for name in first if name.endswith(".city.jsonl")], first)
            self.assertIn("t_roofer_raw/footprints.gpkg", first)
            for step, marker in (("roofer", "roofer: "), ("writing", "Merging"), ("moving", 92)):
                cancel = CancelOn(marker)
                with self.assertRaisesRegex(QgsProcessingException, "Cancelled"):
                    self._buildings3d(SOURCE, folder, cancel, footprints=footprints,
                                      KEEP_RAW=True)
                self.assertEqual(tree_hashes(folder), first, f"{label}, cancel during {step}")
            with self.assertRaisesRegex(QgsProcessingException, "wrote no building model"):
                self._buildings3d(SOURCE, folder, footprints=footprints, KEEP_RAW=True,
                                  ROOFER=str(failing))
            self.assertEqual(tree_hashes(folder), first, f"{label}, failed run")
            self.assertEqual(sorted(entry.name for entry in folder.iterdir()),
                             sorted(DELIVERY + ["t_roofer_raw"]), label)
            # A rerun that succeeds replaces the result and the raw output together.
            result, feedback = self._buildings3d(SOURCE, folder, footprints=footprints,
                                                 KEEP_RAW=True, LOD=3)
            self.assertEqual(result["MODELLED"], 1, label)
            second = tree_hashes(folder)
            kept = [name for name in second if name.endswith(".city.jsonl")]
            self.assertEqual(len(kept), 1, second)
            self.assertNotEqual(second[kept[0]], first[kept[0]], label)
            self.assertIn('"lod":"1.2"', (folder / kept[0]).read_text(encoding="utf-8"))
            self.assertNotEqual(second["t_buildings.city.json"], first["t_buildings.city.json"])
            self.assertEqual(sorted(entry.name for entry in folder.iterdir()),
                             sorted(DELIVERY + ["t_roofer_raw"]), label)
            # A run that keeps none removes the one of the earlier run with its result.
            result, feedback = self._buildings3d(SOURCE, folder, footprints=footprints)
            self.assertEqual(sorted(entry.name for entry in folder.iterdir()), DELIVERY, label)
            self.assertFalse(raw.exists())
            self.assertEqual(work_folders(), before, label)

    def test_57_delivery_is_all_or_nothing(self):
        """A file of the earlier result that gets locked after the checks, in
        the middle of the delivery, leaves the whole earlier result in place:
        never files of two runs (final review, GEO-04)."""
        from unittest.mock import patch
        algorithm = module("processing.buildings3d_algorithm")
        scratch = self.out / "deliver_unit"
        published, staged = scratch / "published", scratch / "new"
        names = ["site_buildings.city.json", "site_buildings.gpkg", "site_buildings_run.json"]

        def lay_out():
            shutil.rmtree(scratch, ignore_errors=True)
            published.mkdir(parents=True)
            (staged / "raw" / "out").mkdir(parents=True)
            (published / "site_roofer_raw" / "out").mkdir(parents=True)
            for name in names:
                (published / name).write_text("run A")
                (staged / name).write_text("run B")
            (published / "site_roofer_raw" / "out" / "1_1.city.jsonl").write_text("raw A")
            (staged / "raw" / "out" / "1_1.city.jsonl").write_text("raw B")
            return ([(staged / name, name) for name in names]
                    + [(staged / "raw", "site_roofer_raw")])

        def contents():
            return {name: text for name, text in (
                (str(path.relative_to(published)).replace("\\", "/"), path.read_text())
                for path in sorted(published.rglob("*")) if path.is_file())}

        earlier = {**{name: "run A" for name in names},
                   "site_roofer_raw/out/1_1.city.jsonl": "raw A"}
        newer = {**{name: "run B" for name in names},
                 "site_roofer_raw/out/1_1.city.jsonl": "raw B"}
        # 1. The GeoPackage of the earlier result is opened by a program after
        #    the checks, before the files take their names (Windows refuses to
        #    rename an open file).
        if sys.platform == "win32":
            files = lay_out()[:3]
            held = []

            def lock_late():
                if not held:
                    held.append((published / names[1]).open("rb"))
                return False

            try:
                with self.assertRaises(QgsProcessingException) as caught:
                    algorithm.deliver(files, published, lock_late)
            finally:
                for handle in held:
                    handle.close()
            self.assertEqual(contents(), earlier, "files of two runs in the output folder")
            self.assertIn("site_buildings.gpkg is in use", str(caught.exception))
            self.assertIn("Nothing was changed", str(caught.exception))
            self.assertEqual(sorted(entry.name for entry in published.iterdir()),
                             sorted(names + ["site_roofer_raw"]))
        # 2. Any failure while the new files take their names puts every
        #    earlier file back, the kept raw output included.
        files = lay_out()
        real_replace = os.replace

        def fail_on_the_record(first, second):
            if Path(second).name == names[2] and Path(first).name.startswith(".b3d") \
                    and ".o" not in Path(first).name:
                raise OSError(28, "No space left on device", str(second))
            return real_replace(first, second)

        with patch.object(algorithm.os, "replace", side_effect=fail_on_the_record):
            with self.assertRaisesRegex(QgsProcessingException,
                                        "could not be moved into the output folder") as caught:
                algorithm.deliver(files, published, lambda: False)
        self.assertIn("Nothing was changed", str(caught.exception))
        self.assertEqual(contents(), earlier)
        self.assertEqual(sorted(entry.name for entry in published.iterdir()),
                         sorted(names + ["site_roofer_raw"]))
        # 3. Without a failure the whole result is the new one, and a kept raw
        #    output that the new run does not write goes with the earlier one.
        files = lay_out()
        self.assertEqual(algorithm.deliver(files, published, lambda: False), [])
        self.assertEqual(contents(), newer)
        files = lay_out()[:3]
        self.assertEqual(algorithm.deliver(files, published, lambda: False,
                                           retire=("site_roofer_raw",)), [])
        self.assertEqual(contents(), {name: "run B" for name in names})
        self.assertEqual(sorted(entry.name for entry in published.iterdir()), sorted(names))
        shutil.rmtree(scratch, ignore_errors=True)
        if sys.platform != "win32":
            return
        # 4. The same through a real run: the GeoPackage of the first run is
        #    opened by a program while the second run delivers.
        footprints = polygon_layer(self.out / "fp_lock.gpkg", [box_wkt(*self.roof)], name="roof")
        folder = self.out / "late_lock"
        self._buildings3d(SOURCE, folder, footprints=footprints, KEEP_RAW=True)
        first = tree_hashes(folder)

        class LateLock(Feedback):
            """Opens the earlier GeoPackage at the first look at Cancel after
            the result is written (progress 92): inside the delivery."""
            armed, handle = False, None

            def setProgress(self, value):  # noqa: N802
                super().setProgress(value)
                self.armed = self.armed or value >= 92

            def isCanceled(self):  # noqa: N802
                if self.armed and self.handle is None:
                    self.handle = (folder / "t_buildings.gpkg").open("rb")
                return super().isCanceled()

        feedback = LateLock()
        try:
            with self.assertRaises(QgsProcessingException) as caught:
                self._buildings3d(SOURCE, folder, feedback, footprints=footprints,
                                  KEEP_RAW=True, LOD=3)
            self.assertIsNotNone(feedback.handle, "the lock was never taken")
        finally:
            if feedback.handle is not None:
                feedback.handle.close()
        self.assertEqual(tree_hashes(folder), first, "files of two runs in the output folder")
        self.assertIn("t_buildings.gpkg is in use", str(caught.exception))
        self.assertEqual(sorted(entry.name for entry in folder.iterdir()),
                         sorted(DELIVERY + ["t_roofer_raw"]))
        result, feedback = self._buildings3d(SOURCE, folder, footprints=footprints,
                                             KEEP_RAW=True, LOD=3)
        self.assertEqual(result["MODELLED"], 1)
        self.assertNotEqual(tree_hashes(folder)["t_buildings.city.json"],
                            first["t_buildings.city.json"])
        self.assertEqual(feedback.warnings, [])

    def test_58a_units_are_read_as_pyproj_reads_them(self):
        """The units the tool reads from a CRS are those pyproj gives, for
        WKT 2, WKT 1 and the Esri spelling, with a vertical CRS, without one
        and with a third axis (final review, GEO-07)."""
        algorithm = module("processing.buildings3d_algorithm")
        from qgis.core import QgsCoordinateReferenceSystem as Crs
        probe = json.loads(tools_script(_UNIT_PROBE).strip().splitlines()[-1])
        cases = probe["cases"]
        self.assertGreaterEqual(len(cases), 12)
        checked = 0
        for case in cases:
            for version, text in case["wkt"].items():
                label = f"{case['definition']} {version}"
                vertical = algorithm.wkt_vertical_unit(text)
                if case["vertical"] is None:
                    self.assertIsNone(vertical, label)
                else:
                    self.assertIsNotNone(vertical, label)
                    self.assertAlmostEqual(algorithm.unit_metres(vertical), case["vertical"],
                                           delta=1e-12, msg=label)
                horizontal = algorithm.wkt_horizontal_unit(text)
                if case["horizontal"] is not None:
                    self.assertAlmostEqual(algorithm.unit_metres(horizontal),
                                           case["horizontal"], delta=1e-12, msg=label)
                # The same through the header records, as PROJ in QGIS reads them.
                declared = algorithm.declared_vertical_unit(text, {})
                if case["vertical"] is None:
                    self.assertIsNone(declared, label)
                else:
                    self.assertAlmostEqual(algorithm.unit_metres(declared), case["vertical"],
                                           delta=1e-12, msg=label)
                checked += 1
        self.assertGreaterEqual(checked, 30)
        # GeoTIFF keys of LAS 1.0 to 1.3: the vertical unit key, then the
        # vertical CRS key; a unit with no known length is said, not guessed.
        foot = 1200.0 / 3937.0
        self.assertEqual(algorithm.unit_metres(algorithm.declared_vertical_unit(
            None, {3072: 26918, 4099: 9003})), foot)
        self.assertEqual(algorithm.unit_metres(algorithm.declared_vertical_unit(
            None, {3072: 26918, 4096: 6360})), foot)
        self.assertEqual(algorithm.unit_metres(algorithm.declared_vertical_unit(
            None, {3072: 26918, 4096: 5703})), 1.0)
        self.assertIsNone(algorithm.declared_vertical_unit(None, {3072: 26918}))
        unknown = algorithm.declared_vertical_unit(None, {3072: 26918, 4099: 9999})
        self.assertIsNone(algorithm.unit_metres(unknown))
        self.assertIn("not known", algorithm.vertical_unit_problem(unknown))
        self.assertEqual(algorithm.vertical_unit_problem(None), "")
        # The vertical unit key may name any unit of length of PROJ's own
        # database, read here from the proj.db of this QGIS: each has the
        # length pyproj gives it. A code that is not a unit of length (an
        # angle) or that is not there has no length, and is refused.
        from unittest.mock import patch
        database = algorithm.proj_database()
        self.assertIsNotNone(database)
        self.assertEqual(database.name, "proj.db")
        self.assertGreaterEqual(len(probe["linear"]), 40)
        for code, metres in probe["linear"].items():
            name, size = algorithm.length_unit_of_code(int(code))
            self.assertIsNotNone(size, f"EPSG:{code} {name}")
            self.assertAlmostEqual(size, metres, delta=1e-12 * metres, msg=f"EPSG:{code}")
        self.assertEqual(algorithm.length_unit_of_code(9005), ("Clarke's foot", 0.3047972654))
        self.assertEqual(algorithm.length_unit_of_code(9036), ("kilometre", 1000.0))
        self.assertEqual(algorithm.unit_metres(algorithm.declared_vertical_unit(
            None, {3072: 26918, 4099: 9036})), 1000.0)
        self.assertGreaterEqual(len(probe["angular"]), 10)
        for code in probe["angular"]:
            name, size = algorithm.length_unit_of_code(int(code))
            self.assertIsNone(size, f"EPSG:{code} {name}")
            self.assertIn("not of length", name)
        degree = algorithm.declared_vertical_unit(None, {3072: 26918, 4099: 9102})
        problem = algorithm.vertical_unit_problem(degree)
        self.assertIn("degree (EPSG:9102, a unit of angle, not of length)", problem)
        self.assertIn("is not known to this tool", problem)
        # Without the database, the metre, the foot and the US survey foot.
        with patch.object(algorithm, "proj_database", return_value=None), \
                patch.dict(algorithm._PROJ_UNITS, clear=True):
            self.assertEqual(algorithm.length_unit_of_code(9003), ("US survey foot", foot))
            self.assertEqual(algorithm.length_unit_of_code(9001), ("metre", 1.0))
            self.assertEqual(algorithm.length_unit_of_code(9005), ("unit EPSG:9005", None))
        # A point cloud without CRS records: the CRS parameter speaks.
        self.assertIsNone(algorithm.declared_vertical_unit(None, {}, Crs("EPSG:32631")))
        units = algorithm.cloud_units(Crs("EPSG:32631"), None)
        self.assertTrue(units["metric"])
        self.assertIn("taken as metres", units["vertical_from"])
        units = algorithm.cloud_units(Crs("EPSG:2263"), None)
        self.assertEqual((units["fx"], units["fz"]), (foot, foot))
        self.assertIn("taken as the unit of the horizontal coordinates", units["vertical_from"])
        units = algorithm.cloud_units(Crs("EPSG:2263"), ("metre", 1.0, "vertical CRS 'x'"))
        self.assertEqual((units["fx"], units["fz"], units["metric"]), (foot, 1.0, False))
        self.assertEqual(algorithm.reference_system_url(Crs("EPSG:2263")),
                         "https://www.opengis.net/def/crs/EPSG/0/2263")

    def _unit_scenes(self):
        folder = self.out / "unit_scenes"
        if not all((folder / name).is_file() for name in (
                "c_feet_survey.laz", "g_xy_feet.las", "h_keys_z_clarke.las", "i_depth.las",
                "j_depth_feet.laz", "k_keys_depth.las")):
            folder.mkdir(exist_ok=True)
            tools_script(_UNIT_SCENES, folder)
        return folder

    def _unit_run(self, source, crs, fx, folder, **extra):
        x0, y0, x1, y1 = (value / fx for value in (X0 + 8, Y0 + 16, X0 + 32, Y0 + 24))
        layer = identified_layer([box_wkt(x0, y0, x1, y1)], ["gable"], crs=crs)
        return run("aeriallidar:buildings3d", {
            "INPUT": str(source), "FOOTPRINTS": layer, "ID_FIELD": "bid", "OUTPUT": str(folder),
            "LOAD_AS_LAYER": False, **extra})

    @staticmethod
    def _unit_result(result, fx=1.0, fz=1.0):
        """What a run delivered, with its positions and elevations in metres."""
        buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
        surfaces = QgsVectorLayer(result["SURFACES"], "surfaces", "ogr")
        row = next(buildings.getFeatures())
        measures = {name: row[name] for name in (
            "modelled", "parts", "roof_type", "lod", "roof_planes", "height", "height_max",
            "volume", "area", "rmse", "pt_density", "nodata_frac", "review", "mode")}
        elevations = {name: (None if row[name] is None or str(row[name]) == "NULL"
                             else float(row[name]) * fz)
                      for name in ("h_ground", "h_roof_min", "h_roof_50p", "h_roof_70p",
                                   "h_roof_max", "h_ridge")}
        outline = [(v.x() * fx, v.y() * fx) for v in row.geometry().vertices()]
        faces = []
        for feature in surfaces.getFeatures():
            faces.append({
                "type": feature["type"], "slope": feature["slope"], "aspect": feature["aspect"],
                "area": feature["area"], "z_min": float(feature["z_min"]) * fz,
                "z_max": float(feature["z_max"]) * fz,
                "xyz": [(v.x() * fx, v.y() * fx, v.z() * fz)
                        for v in feature.geometry().vertices()],
                # each ring as written (closed), in the coordinates of the file
                "rings": [[(v.x(), v.y(), v.z()) for v in ring.vertices()]
                          for part in feature.geometry().constParts()
                          for ring in [part.exteriorRing()] + [
                              part.interiorRing(i) for i in range(part.numInteriorRings())]]})
        city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
        crs = (buildings.crs().description(), surfaces.crs().description())
        del row, buildings, surfaces
        return {"measures": measures, "elevations": elevations, "outline": outline,
                "faces": faces, "city": city, "crs": crs}

    def test_58b_point_cloud_in_feet_gives_the_model_of_its_metric_twin(self):
        """One scene in metres, with heights in US survey feet, and with all
        coordinates in US survey feet: the three models are the same building
        (within 1 mm once brought back to metres), a ridge 8 m above the
        ground is 8 m high and never 26, and each result is delivered in the
        units and the CRS of its file (final review, GEO-07)."""
        algorithm = module("processing.buildings3d_algorithm")
        scenes = self._unit_scenes()
        foot = 1200.0 / 3937.0
        before = work_folders()
        hashes = tree_hashes(scenes)
        result, feedback = self._unit_run(scenes / "a_metre.las", "EPSG:26918", 1.0,
                                          self.out / "units_a")
        self.assertEqual(result["MODELLED"], 1, feedback.text()[-2000:])
        reference = self._unit_result(result)
        self.assertEqual(reference["measures"]["roof_type"], "slanted")
        self.assertAlmostEqual(float(reference["measures"]["height_max"]), 8.0, delta=0.3)
        self.assertAlmostEqual(reference["elevations"]["h_ground"], 100.0, delta=0.05)
        metric_log = list(feedback.infos)
        reference_record = json.loads(
            (self.out / "units_a" / "a_metre_buildings_run.json").read_text(encoding="utf-8"))
        roofs = [face for face in reference["faces"] if face["type"] == "RoofSurface"]
        self.assertEqual(len(roofs), 2)
        for face in roofs:      # 2 m of rise over 4 m: 26.57 degrees
            self.assertAlmostEqual(float(face["slope"]), 26.57, delta=0.5)
        worst = {}
        cases = [
            ("b", "b_z_feet.las", "EPSG:26918", 1.0, foot, True, "NAVD88 height (ftUS)"),
            ("c", "c_feet.las", "EPSG:2263", foot, foot, True, "New York Long Island (ftUS)"),
            ("d", "d_feet_no_vertical.las", "EPSG:2263", foot, foot, True,
             "New York Long Island (ftUS)"),
            ("e", "e_keys_z_feet.las", "EPSG:26918", 1.0, foot, True, "UTM zone 18N"),
            # Heights in Clarke's feet, a unit named by its EPSG code alone.
            ("h", "h_keys_z_clarke.las", "EPSG:26918", 1.0, 0.3047972654, True, "UTM zone 18N"),
            ("g", "g_xy_feet.las", "EPSG:2263", foot, 1.0, True, "New York Long Island (ftUS)"),
            ("b survey", "b_z_feet_survey.laz", "EPSG:26918", 1.0, foot, False,
             "NAVD88 height (ftUS)"),
            ("c survey", "c_feet_survey.laz", "EPSG:2263", foot, foot, False,
             "New York Long Island (ftUS)"),
        ]
        for label, name, crs, fx, fz, exact, crs_name in cases:
            folder = self.out / f"units_{label.replace(' ', '_')}"
            keep = label in ("c", "b survey")       # also with the raw output kept
            result, feedback = self._unit_run(scenes / name, crs, fx, folder, KEEP_RAW=keep)
            text = feedback.text()
            self.assertEqual(result["MODELLED"], 1, f"{label}: {text[-2000:]}")
            got = self._unit_result(result, fx, fz)
            # The same building: a ridge 8 m above the ground, in metres.
            self.assertAlmostEqual(float(got["measures"]["height_max"]), 8.0, delta=0.3,
                                   msg=label)
            self.assertLess(float(got["measures"]["height_max"]), 9.0, label)
            self.assertEqual([face["type"] for face in got["faces"]],
                             [face["type"] for face in reference["faces"]], label)
            limit = 0.001 if exact else 0.02
            distance = 0.0
            for face, expected in zip(got["faces"], reference["faces"]):
                self.assertEqual(len(face["xyz"]), len(expected["xyz"]), label)
                for point, wanted in zip(face["xyz"], expected["xyz"]):
                    distance = max(distance, *(abs(a - b) for a, b in zip(point, wanted)))
                for key in ("z_min", "z_max"):
                    self.assertAlmostEqual(face[key], expected[key], delta=limit + 0.0002,
                                           msg=f"{label} {key}")
                for key, delta in (("slope", 0.01), ("aspect", 0.1), ("area", 0.01)):
                    if expected[key] is None or str(expected[key]) == "NULL":
                        self.assertTrue(face[key] is None or str(face[key]) == "NULL", label)
                    elif exact:
                        self.assertEqual(face[key], expected[key], f"{label} {key}")
                    else:
                        self.assertAlmostEqual(float(face[key]), float(expected[key]),
                                               delta=delta * 20, msg=f"{label} {key}")
            for point, wanted in zip(got["outline"], reference["outline"]):
                distance = max(distance, *(abs(a - b) for a, b in zip(point, wanted)))
            self.assertLess(distance, limit, label)
            worst[label] = distance
            for key, value in reference["measures"].items():
                if exact or key in ("modelled", "parts", "roof_type", "lod", "roof_planes",
                                    "review", "mode"):
                    self.assertEqual(got["measures"][key], value, f"{label} {key}")
                elif key != "rmse":
                    self.assertAlmostEqual(float(got["measures"][key]), float(value),
                                           delta=0.005 * max(1.0, abs(float(value))),
                                           msg=f"{label} {key}")
            for key, value in reference["elevations"].items():
                if value is None:
                    self.assertIsNone(got["elevations"][key], f"{label} {key}")
                else:
                    self.assertAlmostEqual(got["elevations"][key], value, delta=limit,
                                           msg=f"{label} {key}")
            # Delivered in the units of the file: the elevations as they are
            # written are those of the file (328 ft for 100 m), not metres.
            buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
            row = next(buildings.getFeatures())
            self.assertAlmostEqual(float(row["h_ground"]), 100.0 / fz, delta=0.05, msg=label)
            del row, buildings
            self.assertIn(crs_name, got["crs"][0], label)
            self.assertEqual(got["crs"][0], got["crs"][1], label)
            # CityJSON: the integer vertices of the metric model, its transform
            # divided by the length of the units, elevations in the file's unit.
            city, wanted = got["city"], reference["city"]
            if exact:
                self.assertEqual(city["vertices"], wanted["vertices"], label)
            # roofer 1.1 writes a scale of 0.0001 (1.0.0 wrote 0.001).
            self.assertEqual(wanted["transform"]["scale"], [0.0001] * 3, label)
            for axis, length in enumerate((fx, fx, fz)):
                self.assertAlmostEqual(city["transform"]["scale"][axis] * length,
                                       wanted["transform"]["scale"][axis],
                                       delta=1e-16, msg=label)
                self.assertAlmostEqual(city["transform"]["translate"][axis] * length,
                                       wanted["transform"]["translate"][axis], delta=limit,
                                       msg=label)
                for end in (axis, axis + 3):
                    self.assertAlmostEqual(
                        city["metadata"]["geographicalExtent"][end] * length,
                        wanted["metadata"]["geographicalExtent"][end], delta=limit + 0.001,
                        msg=label)
            attributes = city["CityObjects"]["gable"]["attributes"]
            expected = wanted["CityObjects"]["gable"]["attributes"]
            self.assertAlmostEqual(attributes["rf_h_ground"] * fz, expected["rf_h_ground"],
                                   delta=limit, msg=label)
            self.assertAlmostEqual(attributes["rf_h_roof_max"] * fz, expected["rf_h_roof_max"],
                                   delta=limit, msg=label)
            self.assertAlmostEqual(attributes["rf_volume_lod22"], expected["rf_volume_lod22"],
                                   delta=0 if exact else 5.0, msg=label)
            extent = city["CityObjects"]["gable"]["geographicalExtent"]
            self.assertAlmostEqual(extent[2] * fz, 100.0, delta=0.05, msg=label)
            if crs == "EPSG:2263" and "vertical" in name:
                self.assertEqual(city["metadata"]["referenceSystem"],
                                 "https://www.opengis.net/def/crs/EPSG/0/2263")
            # Said in the log and in the run record.
            self.assertIn("Clarke's foot of 0.3047972654 m" if label == "h" else
                          "US survey foot of 0.3048006096 m", text, label)
            self.assertIn("computed on a metric copy of the inputs and delivered in the units "
                          "of the file", text, label)
            if label == "d":
                self.assertIn("taken as the unit of the horizontal coordinates", text)
            record = json.loads(next(folder.glob("*_buildings_run.json")).read_text(
                encoding="utf-8"))
            self.assertEqual(record["units"]["horizontal"]["metres"], fx, label)
            self.assertEqual(record["units"]["vertical"]["metres"], fz, label)
            self.assertEqual(record["units"]["vertical"]["declared"], label != "d", label)
            self.assertIn("metric copy", record["units"]["computed_in"], label)
            for key in ("height_max_m", "height_median_m", "volume_m3", "roof_area_m2"):
                self.assertAlmostEqual(record[key], reference_record[key],
                                       delta=0 if exact else 0.005 * reference_record[key],
                                       msg=f"{label} {key}")
            self.assertEqual(len(list(folder.iterdir())), 4 if keep else 3, label)
            if keep:
                self.assertIn("its coordinates are in metres and it carries no CRS", text)
                self.assertTrue(list(folder.glob("*_roofer_raw/out/*.city.jsonl")), label)
            self.assertEqual(work_folders(), before, f"{label}: a work folder was left")
        print("units: largest distance to the metric model, in metres:",
              {label: f"{value:.2e}" for label, value in worst.items()}, flush=True)
        # Nothing of the inputs changed.
        self.assertEqual(tree_hashes(scenes), hashes)
        # The file in metres is read as it is, and the run says its units too.
        self.assertTrue(any("horizontal unit: metre; unit of the heights: metre" in line
                            for line in metric_log), metric_log)
        self.assertFalse(any("metric copy" in line for line in metric_log))
        self.assertEqual(reference_record["units"]["vertical"],
                         {"name": "metre", "metres": 1.0, "declared": True,
                          "source": reference_record["units"]["vertical"]["source"]})
        self.assertEqual(reference_record["units"]["computed_in"], "metres")
        # A unit that is declared but has no known length: refused when the
        # parameters are checked and by the run, before anything is written.
        folder = self.out / "units_unknown"
        with self.assertRaisesRegex(QgsProcessingException, "is not known to this tool"):
            self._unit_run(scenes / "f_unknown_unit.las", "EPSG:26918", 1.0, folder)
        self.assertFalse(folder.exists())
        instance = algorithm.Buildings3DAlgorithm()
        instance.initAlgorithm()
        layer = identified_layer([box_wkt(X0 + 8, Y0 + 16, X0 + 32, Y0 + 24)], ["gable"],
                                 crs="EPSG:26918")
        ok, message = instance.checkParameterValues(
            {"INPUT": str(scenes / "f_unknown_unit.las"), "FOOTPRINTS": layer,
             "OUTPUT": str(folder)}, QgsProcessingContext())
        self.assertFalse(ok)
        self.assertIn("unit EPSG:9999", message)
        ok, message = instance.checkParameterValues(
            {"INPUT": str(scenes / "c_feet.las"), "FOOTPRINTS": layer, "OUTPUT": str(folder)},
            QgsProcessingContext())
        self.assertTrue(ok, message)

    def test_58c_metric_copy_changes_the_header_alone(self):
        """The metric copy of a point cloud in feet holds the same point
        records; read with laspy, every coordinate is the original times the
        length of its unit, in LAS and in LAZ, and the copy has no CRS."""
        algorithm = module("processing.buildings3d_algorithm")
        scenes = self._unit_scenes()
        foot = 1200.0 / 3937.0
        scratch = self.out / "unit_twins"
        scratch.mkdir(exist_ok=True)
        for name, fx, fz in (("c_feet.las", foot, foot), ("c_feet_survey.laz", foot, foot),
                             ("b_z_feet.las", 1.0, foot), ("b_z_feet_survey.laz", 1.0, foot),
                             ("g_xy_feet.las", foot, 1.0),
                             ("e_keys_z_feet.las", 1.0, foot),
                             ("h_keys_z_clarke.las", 1.0, 0.3047972654),
                             # depths: the z factor is negative, the copy reads heights
                             ("i_depth.las", 1.0, -1.0), ("j_depth_feet.laz", 1.0, -foot),
                             ("k_keys_depth.las", 1.0, -1.0)):
            twin = scratch / name
            shutil.copyfile(scenes / name, twin)
            algorithm.patch_las_units(twin, fx, fz)
            self.assertEqual(twin.stat().st_size, (scenes / name).stat().st_size)
            seen = json.loads(tools_script(_TWIN_PROBE, scenes / name, twin, repr(fx),
                                           repr(fz)).strip().splitlines()[-1])
            self.assertTrue(seen["same_records"], name)
            self.assertGreater(seen["points"], 8000, name)
            self.assertLess(seen["worst"], 1e-8, f"{name}: {seen}")
            self.assertLess(seen["extent"], 1e-8, f"{name}: {seen}")
            self.assertEqual(seen["crs"], "None", name)
            self.assertEqual(algorithm.las_crs_records(twin), (None, {}), name)
            if not name.startswith("e_"):
                self.assertTrue(seen["original_crs"], name)
            print(f"metric copy of {name}: largest difference {seen['worst']:.2e} m",
                  flush=True)

    def test_58d_depth_axis_gives_the_model_of_its_twin_with_heights_up(self):
        """GEO-10: a point cloud whose vertical CRS measures depth (its axis
        points down: NAVD88 depth in metres, in US survey feet, and named by
        its GeoTIFF key alone) holds the same building as the file whose
        heights point up, with every Z negated. Each gives the same model: the
        same measures, the same geometry once its z is turned back into a
        height, an 8 m ridge and never a building under the ground. The
        delivery keeps the convention of the file: its elevations are depths,
        the integer vertices of the CityJSON are those of the model with z
        negated under a positive scale."""
        algorithm = module("processing.buildings3d_algorithm")
        scenes = self._unit_scenes()
        foot = 1200.0 / 3937.0
        before = work_folders()
        hashes = tree_hashes(scenes)
        # The axis direction as read from the records of each file.
        for name, metres in (("i_depth.las", 1.0), ("j_depth_feet.laz", foot),
                             ("k_keys_depth.las", 1.0)):
            unit = algorithm.declared_vertical_unit(*algorithm.las_crs_records(scenes / name))
            self.assertTrue(algorithm.vertical_points_down(unit), f"{name}: {unit}")
            self.assertEqual(algorithm.unit_metres(unit), metres, name)
        self.assertFalse(algorithm.vertical_points_down(algorithm.declared_vertical_unit(
            *algorithm.las_crs_records(scenes / "a_metre.las"))))
        result, feedback = self._unit_run(scenes / "a_metre.las", "EPSG:26918", 1.0,
                                          self.out / "depth_ref")
        self.assertEqual(result["MODELLED"], 1, feedback.text()[-2000:])
        reference = self._unit_result(result)
        record_up = json.loads((self.out / "depth_ref" / "a_metre_buildings_run.json")
                               .read_text(encoding="utf-8"))
        numbers = {}
        for label, name, fz, exact in (("depth m", "i_depth.las", 1.0, True),
                                       ("depth ftUS laz", "j_depth_feet.laz", foot, True),
                                       ("depth key", "k_keys_depth.las", 1.0, True)):
            folder = self.out / f"depth_{label.replace(' ', '_')}"
            result, feedback = self._unit_run(scenes / name, "EPSG:26918", 1.0, folder)
            text = feedback.text()
            self.assertEqual(result["MODELLED"], 1, f"{label}: {text[-2000:]}")
            self.assertTrue([w for w in feedback.warnings if "axis points down" in w
                             and "delivered in the units and the vertical direction" in w],
                            f"{label}: {feedback.warnings}")
            # z of the file times -fz: a height in metres, pointing up
            got = self._unit_result(result, 1.0, -fz)
            for key, value in reference["measures"].items():
                self.assertEqual(got["measures"][key], value, f"{label} {key}")
            self.assertAlmostEqual(float(got["measures"]["height_max"]), 8.0, delta=0.3)
            for key, value in reference["elevations"].items():
                if value is None:
                    self.assertIsNone(got["elevations"][key], f"{label} {key}")
                else:
                    self.assertAlmostEqual(got["elevations"][key], value, delta=1e-6,
                                           msg=f"{label} {key}")
            distance = 0.0
            self.assertEqual([f["type"] for f in got["faces"]],
                             [f["type"] for f in reference["faces"]], label)
            for face, expected in zip(got["faces"], reference["faces"]):
                # z negated mirrors the surface: each ring is written walked the other way
                # from the same first vertex, so its normal in the coordinates of the file
                # still points out of the building
                self.assertEqual(len(face["rings"]), len(expected["rings"]), label)
                for ring, wanted in zip(face["rings"], expected["rings"]):
                    self.assertEqual(len(ring), len(wanted), label)
                    heights = [(x, y, z * -fz) for x, y, z in ring]
                    for point, target in zip(heights, list(reversed(wanted))):
                        distance = max(distance, *(abs(a - b) for a, b in zip(point, target)))
                    n_up, n_file = newell(wanted), newell(ring)
                    outward = n_file[0] * n_up[0] + n_file[1] * n_up[1] - n_file[2] * n_up[2]
                    self.assertGreater(outward, 0, f"{label} {face['type']}: normal {n_file} "
                                                   f"against {n_up} in the up twin")
                # the lowest depth is the highest point
                self.assertAlmostEqual(face["z_min"], expected["z_max"], delta=0.0012, msg=label)
                self.assertAlmostEqual(face["z_max"], expected["z_min"], delta=0.0012, msg=label)
                # slope, aspect and area are the physical ones: those of the up twin
                for key in ("slope", "aspect", "area"):
                    self.assertEqual(face[key], expected[key], f"{label} {key}")
            for point, wanted in zip(got["outline"], reference["outline"]):
                distance = max(distance, *(abs(a - b) for a, b in zip(point, wanted)))
            self.assertLess(distance, 1e-6, label)
            # The CityJSON file alone says that its Z is a depth, and stays valid
            # against the CityJSON 2.0.2 metadata schema: referenceSystem is one
            # .../def/crs/ address, the vertical system and its direction are in
            # two added members whose names start with "+".
            city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
            vertical = 6358 if "ftUS" in label else 6357
            metadata = city["metadata"]
            self.assertRegex(metadata.get("referenceSystem", ""),
                             r"^(http|https)://www.opengis.net/def/crs/", label)
            self.assertEqual(metadata["referenceSystem"],
                             "https://www.opengis.net/def/crs/EPSG/0/26918", label)
            self.assertEqual(metadata.get("+verticalReferenceSystem"),
                             f"https://www.opengis.net/def/crs/EPSG/0/{vertical}", label)
            self.assertEqual(metadata.get("+verticalAxis"), "down", label)
            schema_members = {"identifier", "pointOfContact", "referenceDate", "title",
                              "geographicalExtent", "referenceSystem"}
            self.assertEqual([key for key in metadata
                              if key not in schema_members and not key.startswith("+")], [],
                             label)
            # The GeoPackage keeps the vertical part of the CRS and its direction,
            # also for the file that names it by its GeoTIFF key alone.
            surfaces = QgsVectorLayer(result["SURFACES"], "surfaces", "ogr")
            self.assertTrue(surfaces.isValid(), label)
            from pyproj import CRS as ProjCRS
            stored = ProjCRS.from_wkt(surfaces.crs().toWkt(
                QgsCoordinateReferenceSystem.WKT2_2019))
            directions = [axis.direction.lower() for part in (stored.sub_crs_list or [stored])
                          for axis in part.axis_info]
            self.assertIn("down", directions, f"{label}: {stored.name}")
            self.assertEqual([part.to_epsg() for part in stored.sub_crs_list],
                             [26918, vertical], label)
            del surfaces
            # As delivered: depths, like the Z of the file (100 m of height is -100 m).
            buildings = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
            row = next(buildings.getFeatures())
            self.assertAlmostEqual(float(row["h_ground"]), -100.0 / fz, delta=0.05, msg=label)
            self.assertLess(float(row["h_roof_max"]), float(row["h_ground"]), label)
            delivered = (float(row["h_ground"]), float(row["h_roof_max"]), float(row["height"]))
            del row, buildings
            city, wanted = got["city"], reference["city"]
            self.assertEqual([[x, y, -z] for x, y, z in city["vertices"]], wanted["vertices"], label)
            # every ring of every surface geometry (every level of detail, the outline
            # too) walked the other way, and every closed shell has a positive signed
            # volume from the coordinates delivered, as in the up twin
            for identifier, city_object in wanted["CityObjects"].items():
                for geometry, mine in zip(city_object.get("geometry") or [],
                                          city["CityObjects"][identifier].get("geometry") or []):
                    self.assertEqual(mine["boundaries"], reversed_rings(geometry["boundaries"]),
                                     f"{label} {identifier} LoD {geometry.get('lod')}")
            shells_up, shells = shell_volumes(wanted), shell_volumes(city)
            self.assertTrue(shells_up, label)
            self.assertEqual(len(shells), len(shells_up), label)
            for (identifier, lod, volume), (_i, _l, volume_up) in zip(shells, shells_up):
                self.assertGreater(volume_up, 0, f"up twin {identifier} LoD {lod}")
                self.assertGreater(volume, 0, f"{label} {identifier} LoD {lod}")
                # in the unit of the file: cubic metres divided by fz (z only)
                self.assertAlmostEqual(volume * fz, volume_up, delta=1e-6 * volume_up,
                                       msg=f"{label} {identifier}")
            numbers.setdefault("signed shell volumes, up twin", [round(v, 3) for _i, _l, v in shells_up])
            self.assertGreater(city["transform"]["scale"][2], 0, label)
            self.assertAlmostEqual(city["transform"]["scale"][2] * fz,
                                   wanted["transform"]["scale"][2], delta=1e-16, msg=label)
            self.assertAlmostEqual(city["transform"]["translate"][2] * -fz,
                                   wanted["transform"]["translate"][2], delta=1e-9, msg=label)
            extent, extent_up = (city["metadata"]["geographicalExtent"],
                                 wanted["metadata"]["geographicalExtent"])
            self.assertAlmostEqual(extent[2] * -fz, extent_up[5], delta=0.002, msg=label)
            self.assertAlmostEqual(extent[5] * -fz, extent_up[2], delta=0.002, msg=label)
            attributes = city["CityObjects"]["gable"]["attributes"]
            expected = wanted["CityObjects"]["gable"]["attributes"]
            self.assertAlmostEqual(attributes["rf_h_ground"] * -fz, expected["rf_h_ground"],
                                   delta=1e-6, msg=label)
            self.assertEqual(attributes["rf_volume_lod22"], expected["rf_volume_lod22"], label)
            box = city["CityObjects"]["gable"]["geographicalExtent"]
            self.assertLess(box[2], box[5], label)
            self.assertAlmostEqual(box[5] * -fz, 100.0, delta=0.05, msg=label)
            record = json.loads(next(folder.glob("*_buildings_run.json")).read_text(
                encoding="utf-8"))
            self.assertIn("-Z", record["units"]["computed_in"], label)
            self.assertTrue(record["units"]["vertical_axis"].startswith("down"), label)
            for key in ("height_max_m", "height_median_m", "volume_m3", "roof_area_m2"):
                self.assertEqual(record[key], record_up[key], f"{label} {key}")
            self.assertEqual(work_folders(), before, f"{label}: a work folder was left")
            numbers[label] = {"h_ground": delivered[0], "h_roof_max": delivered[1],
                              "height": delivered[2], "largest_distance_m": distance,
                              "shell_volumes": [round(v, 3) for _i, _l, v in shells]}
        print("depth twins of the 3D model:", numbers, "height of the up file:",
              reference["measures"]["height"], flush=True)
        self.assertEqual(tree_hashes(scenes), hashes)

    # ---- GEO-11: a simple block is labelled with the level it has ---------
    def test_60_simple_block_is_labelled_lod_1_1_in_both_files(self):
        """roofer labels the block it builds for a building whose roof it
        cannot model (rf_extrusion_mode lod11_fallback) with the level asked
        for. Delivered, that building says LoD 1.1 in the CityJSON file and
        in the GeoPackage (field lod, and the surfaces), the level asked for
        stays in lod_requested, it is flagged SIMPLE_EXTRUSION, and a warning
        says so. A normal building keeps the level asked for. When several
        levels are asked for, the block roofer writes for each is kept
        once."""
        x0, y0, _x1, _y1 = self.roof
        names = ["detailed", "block", "forced"]
        boxes = [box_wkt(x0 + 6 * n, y0, x0 + 6 * n + 4, y0 + 4) for n in range(3)]

        def features(levels):
            made = [stand_in_feature("f0000001"), stand_in_feature("f0000002", corner=(6, 0)),
                    stand_in_feature("f0000003", corner=(12, 0))]
            for feature, forced in ((made[1], False), (made[2], True)):
                identifier = feature["id"]
                feature["CityObjects"][identifier]["attributes"].update(
                    {"rf_extrusion_mode": "lod11_fallback", "rf_roof_type": "no planes",
                     "rf_force_lod11": forced})
                part = feature["CityObjects"][f"{identifier}-0"]
                solid = part["geometry"][0]
                part["geometry"] = [dict(solid, lod=level) for level in levels]
            made[0]["CityObjects"]["f0000001-0"]["geometry"] = [
                dict(made[0]["CityObjects"]["f0000001-0"]["geometry"][0], lod=level)
                for level in levels]
            return made

        for label, lod, levels, asked in (("one", 0, ("2.2",), "2.2"),
                                          ("all", 3, ("1.2", "1.3", "2.2"), "1.2 + 1.3 + 2.2")):
            program = stand_in_roofer(self.out / f"stand_in_block_{label}", features(levels))
            folder = self.out / f"buildings3d_block_{label}"
            result, feedback = run("aeriallidar:buildings3d", {
                "INPUT": str(SOURCE), "FOOTPRINTS": identified_layer(boxes, names),
                "ID_FIELD": "bid", "OUTPUT": str(folder), "ROOFER": str(program), "LOD": lod,
                "LOAD_AS_LAYER": False})
            self.assertEqual((result["MODELLED"], result["TO_REVIEW"]), (3, 2),
                             feedback.text()[-2000:])
            layer = QgsVectorLayer(result["BUILDINGS"], "buildings", "ogr")
            rows = {f["id"]: (f["lod"], f["lod_requested"], f["mode"], f["review_why"])
                    for f in layer.getFeatures()}
            del layer
            top = max(levels, key=float)
            self.assertEqual(rows["detailed"], (top, asked, "standard", ""), label)
            for name in ("block", "forced"):
                self.assertEqual(rows[name][:3], ("1.1", asked, "lod11_fallback"), label)
                self.assertIn("SIMPLE_EXTRUSION", rows[name][3], label)
            surfaces = QgsVectorLayer(result["SURFACES"], "surfaces", "ogr")
            levels_of = {}
            for feature in surfaces.getFeatures():
                levels_of.setdefault(feature["building"], set()).add(feature["lod"])
            del surfaces
            self.assertEqual(levels_of, {"detailed": {top}, "block": {"1.1"},
                                         "forced": {"1.1"}}, label)
            city = json.loads(Path(result["CITYJSON"]).read_text(encoding="utf-8"))
            for name in ("block", "forced"):
                geometry = city["CityObjects"][f"{name}-0"]["geometry"]
                self.assertEqual([(g["type"], g["lod"]) for g in geometry], [("Solid", "1.1")],
                                 f"{label} {name}")
            self.assertEqual([g["lod"] for g in city["CityObjects"]["detailed-0"]["geometry"]],
                             list(levels), label)
            said = [w for w in feedback.warnings if "simple block" in w]
            self.assertEqual(len(said), 1, feedback.warnings)
            self.assertIn("2 building(s) are delivered as a simple block", said[0])
            self.assertIn("1.1", said[0])
            record = json.loads(next(folder.glob("*_buildings_run.json")).read_text(
                encoding="utf-8"))
            self.assertEqual(record["simple_blocks"], 2, label)
            print(f"LoD of the simple blocks ({label}): GeoPackage {rows['block'][0]} "
                  f"(asked {rows['block'][1]}), CityJSON "
                  f"{city['CityObjects']['block-0']['geometry'][0]['lod']}", flush=True)

    # ---- GEO-02: a file cut short, on the three tools ---------------------
    def test_61_cut_file_is_named_on_every_tool_and_nothing_is_written(self):
        """A LAS file whose last points were cut off (a copy that did not end)
        is refused by Building footprints, 3D buildings and Class from
        polygons with a message that names the file and gives both point
        counts, never a traceback, and nothing is written."""
        cut = self.out / "cut_tile.las"
        data = SOURCE.read_bytes()
        cut.write_bytes(data[: len(data) - 2000 * 30])
        proc = module("utils.proc")
        counts = json.loads(proc.run(
            [tools_env.tools_python(), "-c",
             "import json, sys, os, laspy\n"
             "h = laspy.open(sys.argv[1]).header\n"
             "room = (os.path.getsize(sys.argv[1]) - h.offset_to_point_data) // h.point_format.size\n"
             "print(json.dumps([int(h.point_count), int(room)]))", str(cut)],
            timeout=300, env=module("utils.tool_process").tool_environment()).stdout.strip()
            .splitlines()[-1])
        declared, present = counts
        self.assertLess(present, declared)
        polygons = self.out / "cut_polygons.gpkg"
        polygon_layer(polygons, [box_wkt(*self.roof)])
        routes = [
            ("footprints", "aeriallidar:buildingfootprints",
             {"OUTPUT": str(self.out / "cut_footprints"), "WORKERS": 1}, "cut_footprints"),
            ("3D", "aeriallidar:buildings3d",
             {"OUTPUT": str(self.out / "cut_3d"), "LOAD_AS_LAYER": False,
              "FOOTPRINTS": str(polygons)}, "cut_3d"),
            ("polygons", "aeriallidar:classfrompolygons",
             {"OUTPUT": str(self.out / "cut_polygons.las"), "POLYGONS": str(polygons),
              "TARGET_CLASS": 9}, "cut_polygons.las"),
        ]
        said = {}
        for label, algorithm_id, parameters, target in routes:
            with self.assertRaises(QgsProcessingException, msg=label) as caught:
                run(algorithm_id, dict(parameters, INPUT=str(cut)))
            message = str(caught.exception)
            self.assertIn("cut_tile.las", message, f"{label}: {message}")
            self.assertIn(f"{declared:,}", message, f"{label}: {message}")
            self.assertIn(f"{present:,}", message, f"{label}: {message}")
            self.assertNotIn("Traceback", message, label)
            written = self.out / target
            left = ([p for p in written.rglob("*") if p.is_file()] if written.is_dir()
                    else [written] if written.exists() else [])
            self.assertEqual(left, [], f"{label}: {left}")
            said[label] = message.splitlines()[0][:160]
        print("cut file, messages:", said, flush=True)

    # ---- 3D buildings inside the QGIS GUI executable (review 2, #8) -------
    def test_59_runs_inside_the_qgis_gui_executable(self):
        """qgis-bin.exe (qgis-ltr-bin.exe on QGIS 3) has no long path support,
        unlike python.exe that runs these checks: the cases of the review run
        inside it. A 160-character output folder with a 36-character tile
        name, the same keeping roofer's raw output, the same with a point
        cloud under a folder with an accent, a 225-character folder, and a
        236-character folder that is refused before anything is written."""
        if sys.platform != "win32":
            self.skipTest("Windows path limit")
        algorithm = module("processing.buildings3d_algorithm")
        executable = gui_executable()
        if executable is None:
            self.skipTest("no QGIS GUI executable next to this Python")
        stem = "LHD_FXX_0897_6267_PTS_C_LAMB93_IGN69"
        base = self.out / "gui"
        base.mkdir(exist_ok=True)
        tile = base / f"{stem}.las"
        shutil.copyfile(SOURCE, tile)
        accented = base / "Donn\u00e9es"
        accented.mkdir(exist_ok=True)
        accented_tile = accented / f"{stem}.las"
        shutil.copyfile(SOURCE, accented_tile)
        footprints = base / "roofs.gpkg"
        polygon_layer(footprints, [box_wkt(*self.roof)], name="roofs")

        def folder(label, length):
            path = base / label
            while len(str(path)) < length:
                left = length - len(str(path)) - 1            # after the separator
                # Never one character over: a folder needs its separator and a name.
                path = path / ("d" * (min(50, left) - (left - min(50, left) == 1)))
            self.assertEqual(len(str(path)), length)
            return path

        cases = [
            {"label": "160+36", "source": str(tile), "output": str(folder("a", 160)),
             "keep_raw": False, "expect": [f"{stem}{name[1:]}" for name in DELIVERY]},
            {"label": "160+36 keep raw", "source": str(tile), "output": str(folder("b", 160)),
             "keep_raw": True,
             "expect": [f"{stem}{name[1:]}" for name in DELIVERY] + [f"{stem}_roofer_raw"]},
            {"label": "160+36 accented source", "source": str(accented_tile),
             "output": str(folder("c", 160)), "keep_raw": False,
             "expect": [f"{stem}{name[1:]}" for name in DELIVERY]},
            {"label": "225+1", "source": str(SOURCE), "output": str(folder("e", 225)),
             "keep_raw": False, "expect": DELIVERY},
            {"label": "236+36 refused", "source": str(tile), "output": str(folder("f", 236)),
             "keep_raw": False, "expect": None},
        ]
        job = base / "job.json"
        report = base / "report.json"
        if report.exists():
            report.unlink()
        job.write_text(json.dumps({"plugin_root": str(ROOT), "footprints": str(footprints),
                                   "report": str(report), "cases": cases}), encoding="utf-8")
        environment = dict(os.environ, ALC_GUI_CHECK_JOB=str(job),
                           QGIS_CUSTOM_CONFIG_PATH=str(base / "profile"))
        environment.pop("QT_QPA_PLATFORM", None)     # the GUI executable crashes offscreen
        # The release run turns Python's crash reports on for its suites
        # (PYTHONFAULTHANDLER); the GUI executable, started without any
        # plugin, does not start with it and writes no report.
        environment.pop("PYTHONFAULTHANDLER", None)
        import subprocess
        script = Path(__file__).resolve().parent / "qgis_gui_buildings3d_check.py"
        try:
            subprocess.run([str(executable), "--profiles-path", str(base / "profile"),
                            "--nologo", "--noplugins", "--skipbadlayers", "--code", str(script)],
                           env=environment, timeout=1200, check=False)
        except subprocess.TimeoutExpired:
            self.fail("the QGIS GUI executable did not finish the cases in 20 minutes")
        self.assertTrue(report.is_file(), "the QGIS GUI executable wrote no report")
        outcome = json.loads(report.read_text(encoding="utf-8"))
        self.assertNotIn("fatal", outcome, outcome.get("fatal"))
        self.assertEqual(Path(outcome["executable"]).name.lower(), executable.name.lower(),
                         outcome["executable"])
        self.assertEqual(len(outcome["cases"]), len(cases))
        for case, done in zip(cases, outcome["cases"]):
            messages = "\n".join(done["messages"])
            if case["expect"] is None:
                self.assertFalse(done["ok"], case["label"])
                self.assertIn("259 characters", done["error"], case["label"])
                self.assertNotIn("Traceback", done["error"], case["label"])
                self.assertFalse(Path(case["output"]).exists(), case["label"])
                continue
            self.assertTrue(done["ok"], f"{case['label']}: {done.get('error')}\n{messages}")
            self.assertEqual(done["modelled"], 1, case["label"])
            self.assertEqual(sorted(done["listing"]), sorted(case["expect"]),
                             f"{case['label']}: {done['listing']}")
            self.assertEqual(done["deep"], [], f"{case['label']}: paths past 259 characters")
            self.assertEqual(done["work_after"], done["work_before"],
                             f"{case['label']}: a work folder was left")
            self.assertFalse([line for line in done["warnings"] if "could not be removed" in line],
                             case["label"])
        self.assertTrue(any("works in" in line for line in outcome["cases"][2]["messages"]))
        del algorithm

    def test_62_paths_relative_to_the_start_folder(self):
        """As qgis_process and scripts give them: the programs of the tools
        run in other folders, and every result lands where it was asked."""
        start = self.out / "start"
        start.mkdir()
        shutil.copyfile(SOURCE, start / "t.las")
        lake = polygon_layer(self.out / "lake_start.gpkg", [box_wkt(X0 + 2, Y0 + 2, X0 + 12, Y0 + 9)], name="lake")
        roofs = polygon_layer(self.out / "roofs_start.gpkg", [box_wkt(*self.roof)], name="roofs")
        before = os.getcwd()
        os.chdir(start)
        try:
            water, _ = run("aeriallidar:classfrompolygons", {
                "INPUT": "t.las", "POLYGONS": lake, "TARGET_CLASS": 9, "OUTPUT": "water.laz", "LOAD_AS_LAYER": False})
            prints, _ = run("aeriallidar:buildingfootprints", {
                "INPUT": "t.las", "CLASSIFICATION": 0, "OUTPUT": "prints", "LOAD_AS_LAYER": False})
            model, _ = run("aeriallidar:buildings3d", {
                "INPUT": "t.las", "FOOTPRINTS": roofs, "OUTPUT": "model", "LOAD_AS_LAYER": False})
            names = {}
            for name in ("treesegmentation", "woodleafseparation"):
                algorithm = QgsApplication.processingRegistry().createAlgorithmById(f"aeriallidar:{name}")
                names[name] = algorithm._output({"OUTPUT": "plot.laz"}, QgsProcessingContext())
        finally:
            os.chdir(before)
        self.assertGreater(water["CHANGED"], 0)
        self.assertEqual((prints["BUILDINGS"], model["MODELLED"]), (1, 1))
        for result, folder in ((prints["GEOPACKAGE"], "prints"), (model["CITYJSON"], "model")):
            self.assertEqual(os.path.normcase(Path(result).parent), os.path.normcase(start / folder))
        for path in names.values():
            self.assertEqual(os.path.normcase(path), os.path.normcase(start / "plot.laz"))
        self.assertEqual(sorted(path.name for path in start.iterdir()), ["model", "prints", "t.las", "water.laz"])

    def test_30_tool_panels_build_from_the_algorithms(self):
        from qgis.gui import QgsMapCanvas, QgsMessageBar
        from qgis.PyQt.QtCore import QCoreApplication, QEvent
        from qgis.PyQt.QtWidgets import QMainWindow
        panel_module = module("gui.tool_panel")
        icons = module("gui.icons")

        class Interface:
            def __init__(self):
                self.window = QMainWindow()
                self.canvas = QgsMapCanvas()
                self.bar = QgsMessageBar()

            def mainWindow(self):  # noqa: N802
                return self.window

            def mapCanvas(self):  # noqa: N802
                return self.canvas

            def messageBar(self):  # noqa: N802
                return self.bar

            def browserModel(self):  # noqa: N802
                return None

        iface = Interface()
        for algorithm_id, icon in (("aeriallidar:classfrompolygons", "polygon_class"),
                                   ("aeriallidar:buildingfootprints", "footprints"),
                                   ("aeriallidar:buildings3d", "buildings3d")):
            dock = panel_module.ToolDock(iface, algorithm_id, "Title", "Summary",
                                         icons.tool_icon(icon), iface.window)
            names = [d.name() for d in dock.algorithm.parameterDefinitions()]
            self.assertEqual(sorted(dock.parameter_names()), sorted(names))
            self.assertEqual(list(dock.inputs), ["INPUT"])
            dock.set_value("INPUT", str(SOURCE))
            self.assertEqual(dock.parameter_values()["INPUT"], str(SOURCE))
            self.assertEqual(Path(dock.parameter_values()["OUTPUT"]).parent, SOURCE.parent)
            dock.set_value("INPUT", "")
            dock.set_value("OUTPUT", "")
            values = dock.parameter_values()
            self.assertEqual(sorted(values), sorted(names))
            values["INPUT"] = str(SOURCE)
            values["OUTPUT"] = None
            notes = dock._propose_outputs(values)
            self.assertEqual(len(notes), 1)
            first = values["OUTPUT"]
            self.assertEqual(Path(first).parent, SOURCE.parent)
            self.assertNotEqual(Path(first), SOURCE)
            # Another input: the proposed name follows it (a name the panel
            # proposed is not kept as if the user had chosen it).
            other = self.out / "other_tile.las"
            shutil.copyfile(SOURCE, other)
            values["INPUT"] = str(other)
            dock._propose_outputs(values)
            self.assertIn("other_tile", Path(values["OUTPUT"]).name)
            self.assertEqual(Path(values["OUTPUT"]).parent, other.parent)
            # A name the user typed is kept.
            values["OUTPUT"] = str(self.out / "mine.laz")
            values["INPUT"] = str(SOURCE)
            self.assertEqual(dock._propose_outputs(values), [])
            self.assertEqual(values["OUTPUT"], str(self.out / "mine.laz"))
            # Without its beginning: beside the point cloud, said and shown in the form,
            # not in the folder QGIS was started in; beside another input when that is chosen.
            dock.set_value("INPUT", str(SOURCE))
            elsewhere = self.out / "elsewhere"
            elsewhere.mkdir(exist_ok=True)
            shutil.copyfile(SOURCE, elsewhere / "second.las")
            for typed in (os.path.join("results", "mine.laz"), os.path.join("..", "mine.laz")):
                dock.set_value("OUTPUT", typed)
                values = dock.parameter_values()
                notes = dock._propose_outputs(values)
                complete = os.path.normpath(os.path.join(str(SOURCE.parent), typed))
                self.assertEqual((values["OUTPUT"], dock.parameter_values()["OUTPUT"]), (complete, complete))
                self.assertEqual(notes, [f"Output '{typed}': using {complete}, next to the point cloud"])
                self.assertEqual(dock._propose_outputs(dock.parameter_values()), [])
                dock.set_value("INPUT", str(elsewhere / "second.las"))
                self.assertEqual(dock.parameter_values()["OUTPUT"], os.path.normpath(os.path.join(str(elsewhere), typed)))
                dock.set_value("INPUT", str(SOURCE))
                self.assertEqual(dock.parameter_values()["OUTPUT"], complete)
            # A drive that was typed is kept, also without the backslash after it.
            for typed in ("Q:results\\mine.laz", "Q:mine.laz"):
                dock.set_value("OUTPUT", typed)
                values = dock.parameter_values()
                complete = typed.replace("Q:", "Q:\\")
                self.assertEqual((dock._propose_outputs(values), values["OUTPUT"]), ([], complete))
                dock.set_value("INPUT", str(elsewhere / "second.las"))
                self.assertEqual(dock.parameter_values()["OUTPUT"], complete)
                dock.set_value("INPUT", str(SOURCE))
            # A file to write needs a name: a folder or a drive alone is refused before
            # anything runs (the tools would write <that folder>.laz, over one that exists).
            folder = panel_module.QgsProcessingParameterFolderDestination
            holder = self.out / "holder"
            (holder / "site").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE, holder / "site" / "scan.las")
            (holder / "site.laz").write_bytes(b"a file of the user")
            if not isinstance(dock.algorithm.parameterDefinition("OUTPUT"), folder):
                dock.set_value("INPUT", str(holder / "site" / "scan.las"))
                for typed in ("Q:", "../", "..", ".", "results/", str(holder / "site") + os.sep, str(holder / "site"),
                              f'"{holder / "site"}"'):
                    dock.set_value("OUTPUT", typed)
                    dock._run()
                    self.assertIsNone(dock._task)
                    self.assertIn("is a folder (", dock.status.text())
                    self.assertIn("add the name of the file to write", dock.status.text())
                self.assertEqual((holder / "site.laz").read_bytes(), b"a file of the user")
                self.assertEqual(sorted(path.name for path in holder.rglob("*")), ["scan.las", "site", "site.laz"])
                dock.set_value("INPUT", str(SOURCE))
            else:
                dock.set_value("OUTPUT", "Q:")
                values = dock.parameter_values()
                self.assertEqual((dock._propose_outputs(values), values["OUTPUT"]), ([], "Q:\\"))
            # A bare name is completed by QGIS (the output folder of the Processing options).
            dock.set_value("OUTPUT", "mine.laz")
            values = dock.parameter_values()
            self.assertTrue(os.path.isabs(values["OUTPUT"]), values["OUTPUT"])
            self.assertEqual((dock._propose_outputs(values), Path(values["OUTPUT"]).name), ([], "mine.laz"))
            # Spaces and quotation marks around a complete path are no part of it.
            for around in ("  {} ", '"{}"', ' "{}" '):
                dock.set_value("OUTPUT", around.format(self.out / "mine.laz"))
                values = dock.parameter_values()
                self.assertEqual((dock._propose_outputs(values), values["OUTPUT"]), ([], str(self.out / "mine.laz")))
                self.assertEqual(dock.parameter_values()["OUTPUT"], str(self.out / "mine.laz"))
            dock.shutdown()
            dock.deleteLater()
            # Now, while the window is there: in QGIS it outlives the panels, and QGIS 4.4
            # crashes when Python deletes a window in the middle of its last panel.
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        for name in ("airborne", "mobile_mapping", "railway", "power_lines", "footprints",
                     "polygon_class", "buildings3d", "lock"):
            self.assertFalse(icons.tool_icon(name).isNull(), name)
        self.assertFalse(icons.tool_icon("railway", locked=True).pixmap(24, 24).isNull())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ToolChecks)
    _ONLY = [prefix.strip() for prefix in os.environ.get("ALC_TOOLS_TESTS", "").split(",")
             if prefix.strip()]
    if _ONLY:
        suite = unittest.TestSuite(test for test in suite
                                   if test._testMethodName.startswith(tuple(_ONLY)))
    if suite.countTestCases() == 0:
        # A selection that matches nothing must not look like a passed run.
        print(f"ALC_TOOLS_TESTS={os.environ.get('ALC_TOOLS_TESTS', '')!r} selects no check: "
              "nothing was run.", file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    code = 0 if outcome.wasSuccessful() and outcome.testsRun > 0 else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave QGIS as QGIS itself does before ending the process: without
    # exitQgis(), QGIS 4 offscreen crashes in os._exit (also with 1.4.2),
    # and the crash would hide behind exit code 0.
    from qgis.core import QgsApplication as _Application
    if _Application.instance() is not None:
        _Application.exitQgis()
    os._exit(code)
