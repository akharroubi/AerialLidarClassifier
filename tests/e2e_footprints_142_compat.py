"""Building footprints: what was written for 1.4.2 runs unchanged on this version.

    python tests/e2e_footprints_142_compat.py --old-run DIR --new-run DIR
        --qgis-process LAUNCHER --python-qgis LAUNCHER [--report FILE]

Two prepared run folders, each with a QGIS profile (``cfg``, the plugin
installed and enabled: 1.4.2 in the old one, this version in the new one), a
plugin folder (``cache``, with the tools environment) and folders for the
system paths of the run (``tmp``, ``lad``, ``ad``, ``pd``, ``licence``, ``out``).
Nothing of this computer's own QGIS or plugin folder is used.

1. With 1.4.2 itself, a model is built as the Graphical Modeler builds it: the
   Building footprints algorithm with a value for every parameter 1.4.2 has
   (the point cloud from an input of the model, the output folder an output of
   the model), saved as a .model3 file.
2. Each version runs, through qgis_process, the saved model and a direct call
   of ``aeriallidar:buildingfootprints`` with the parameters of 1.4.2 only, on
   the same classified test scene.
3. The new version must return the same outputs, write the same files and
   deliver the same layers with the same number of objects as 1.4.2.

Exit status 0 when every comparison holds.
"""
import argparse
import json
import os
import sqlite3
import subprocess  # nosec B404 - developer tool, not shipped in the plugin ZIP
import sys
import time
from pathlib import Path

ALGORITHM = "aeriallidar:buildingfootprints"
NAME = "Aerial_LiDAR_Classifier"
# The parameters of 1.4.2 given in the direct call (qgis_process syntax).
DIRECT = {"CLASSIFICATION": "1", "SHAPEFILES": "true", "AUDIT": "true", "LOAD_AS_LAYER": "false"}

SCENE = r"""
import sys
import numpy as np
from footprints.io_las import PointCloud, write_las

x0, y0 = 500000.0, 5600000.0
roofs = [(x0 + 8, y0 + 16, x0 + 32, y0 + 24, 6.0), (x0 + 50, y0 + 8, x0 + 62, y0 + 30, 9.0)]


def grid(a, b, c, d, step, z):
    X, Y = np.meshgrid(np.arange(a + step / 2, c, step), np.arange(b + step / 2, d, step))
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))])


g = grid(x0, y0, x0 + 70, y0 + 40, 0.5, 0.0)
for a, b, c, d, _z in roofs:
    g = g[~((g[:, 0] > a) & (g[:, 0] < c) & (g[:, 1] > b) & (g[:, 1] < d))]
r = np.vstack([grid(a, b, c, d, 0.25, z) for a, b, c, d, z in roofs])
xyz = np.vstack([g, r])
cls = np.r_[np.full(len(g), 2, np.uint8), np.full(len(r), 6, np.uint8)]
n = len(xyz)
write_las(PointCloud(xyz[:, 0], xyz[:, 1], xyz[:, 2], cls, np.ones(n, np.uint8),
                     np.ones(n, np.uint8)), sys.argv[1], epsg=32631)
"""

MAKE_MODEL = r"""
import json, os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (QgsApplication, QgsProcessingModelAlgorithm,
                       QgsProcessingModelChildAlgorithm, QgsProcessingModelChildParameterSource,
                       QgsProcessingModelOutput, QgsProcessingModelParameter,
                       QgsProcessingParameterFile)
app = QgsApplication([], False)
app.initQgis()
plugins, target, report = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
sys.path.insert(1, plugins)
from processing.core.Processing import Processing
Processing.initialize()
import importlib
provider_module = importlib.import_module("Aerial_LiDAR_Classifier.processing.provider")
provider = provider_module.AerialLidarProvider()
QgsApplication.processingRegistry().addProvider(provider)
algorithm = QgsApplication.processingRegistry().algorithmById("aeriallidar:buildingfootprints")
model = QgsProcessingModelAlgorithm("Footprints written with 1.4.2", "compatibility")
model.addModelParameter(QgsProcessingParameterFile("pointcloud", "Point cloud", optional=False),
                        QgsProcessingModelParameter("pointcloud"))
child = QgsProcessingModelChildAlgorithm("aeriallidar:buildingfootprints")
child.generateChildId(model)
child.setDescription("Building footprints")
given = {"CLASSIFICATION": 1, "SHAPEFILES": True, "AUDIT": True, "LOAD_AS_LAYER": False}
values = {}
for definition in algorithm.parameterDefinitions():
    name = definition.name()
    if name == "INPUT":
        child.addParameterSources(name, [
            QgsProcessingModelChildParameterSource.fromModelParameter("pointcloud")])
    elif definition.isDestination():
        continue
    else:
        value = given.get(name, definition.defaultValue())
        values[name] = value
        child.addParameterSources(
            name, [QgsProcessingModelChildParameterSource.fromStaticValue(value)])
output = QgsProcessingModelOutput("footprints", "Footprints")
output.setChildId(child.childId())
output.setChildOutputName("OUTPUT")
child.setModelOutputs({"footprints": output})
model.addChildAlgorithm(child)
model.updateDestinationParameters()
assert model.toFile(target), "the model could not be saved"
Path(report).write_text(json.dumps({
    "parameters": [p.name() for p in model.parameterDefinitions()],
    "child_values": {k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v))
                     for k, v in values.items()},
    "algorithm_parameters": [p.name() for p in algorithm.parameterDefinitions()]}, indent=1),
    encoding="utf-8")
app.exitQgis()
"""


def environment(run: Path) -> dict:
    env = dict(os.environ)
    for key in ("PYQGIS_STARTUP", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update({
        "QGIS_CUSTOM_CONFIG_PATH": str(run / "cfg"), "TEMP": str(run / "tmp"),
        "TMP": str(run / "tmp"), "LOCALAPPDATA": str(run / "lad"), "APPDATA": str(run / "ad"),
        "ProgramData": str(run / "pd"), "ALLUSERSPROFILE": str(run / "pd"),
        "AERIAL_LIDAR_CLASSIFIER_CACHE_DIR": str(run / "cache"),
        "ALC_LICENCE_STATE": str(run / "licence" / "licence.json"),
        "PYTHONDONTWRITEBYTECODE": "1", "QT_QPA_PLATFORM": "offscreen"})
    return env


def call(command, run: Path, log: Path, timeout=3600) -> int:
    if str(command[0]).lower().endswith(".bat"):
        command = ["cmd", "/c", *map(str, command)]
    with open(log, "w", encoding="utf-8", errors="replace") as stream:
        stream.write("command: " + " ".join(map(str, command)) + "\n")
        stream.flush()
        return subprocess.run(command, env=environment(run), stdout=stream,  # nosec B603
                              stderr=subprocess.STDOUT, cwd=str(run / "tmp"), check=False,
                              timeout=timeout).returncode


def results_of(log: Path) -> dict:
    """The "results" of the JSON qgis_process prints (the last JSON object of the log)."""
    text = log.read_text(encoding="utf-8", errors="replace")
    start = text.find("{")
    while start != -1:
        try:
            value = json.loads(text[start:])
            return value.get("results") or {}
        except ValueError:
            start = text.find("{", start + 1)
    return {}


def listing(folder: Path) -> list:
    skip = (".copc.laz", ".lock")
    return sorted(str(path.relative_to(folder)).replace("\\", "/")
                  for path in folder.rglob("*")
                  if path.is_file() and not path.name.endswith(skip))


def layers_of(geopackage: Path) -> dict:
    """{layer: number of objects} of a GeoPackage."""
    with sqlite3.connect(str(geopackage)) as connection:
        names = [name for (name,) in connection.execute("SELECT table_name FROM gpkg_contents")]
        return {name: connection.execute(
            f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]  # nosec B608 - names of the file
            for name in names}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old-run", required=True, type=Path)
    parser.add_argument("--new-run", required=True, type=Path)
    parser.add_argument("--qgis-process", required=True)
    parser.add_argument("--python-qgis", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    old, new = args.old_run.resolve(), args.new_run.resolve()
    work = old / "out" / "compat"
    work.mkdir(parents=True, exist_ok=False)
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": [], "runs": {}}

    def check(label, ok, detail=""):
        report["checks"].append({"check": label, "ok": bool(ok), "detail": detail})
        print(("PASS  " if ok else "FAIL  ") + label + (f": {detail}" if detail and not ok else ""),
              flush=True)

    # The scene, written with the footprint package of the tools environment.
    tools_python = old / "cache" / "tools_py3.12" / "Scripts" / "python.exe"
    scene = work / "t.las"
    plugin_new = new / "cfg" / "profiles" / "default" / "python" / "plugins" / NAME
    env = environment(old)
    env["PYTHONPATH"] = str(plugin_new / "tools")
    done = subprocess.run([str(tools_python), "-B", "-c", SCENE, str(scene)], env=env,  # nosec B603
                          capture_output=True, text=True, check=False, timeout=600)
    check("test scene written", done.returncode == 0 and scene.is_file(), done.stderr[-800:])
    if not scene.is_file():
        return 1

    # The model, built and saved by 1.4.2.
    model = work / "footprints_142.model3"
    made = work / "model_142.json"
    script = work / "make_model.py"
    script.write_text(MAKE_MODEL, encoding="utf-8")
    code = call([args.python_qgis, str(script),
                 str(old / "cfg" / "profiles" / "default" / "python" / "plugins"), str(model),
                 str(made)], old, work / "make_model.log", timeout=600)
    check("model saved by 1.4.2", code == 0 and model.is_file(),
          (work / "make_model.log").read_text(encoding="utf-8", errors="replace")[-800:])
    if not model.is_file():
        return 1
    info = json.loads(made.read_text(encoding="utf-8"))
    output_parameter = next(name for name in info["parameters"] if name != "pointcloud")
    report["model"] = info
    model_text = model.read_text(encoding="utf-8")

    outcomes = {}
    for label, run in (("1.4.2", old), ("new", new)):
        call([args.qgis_process, "plugins", "enable", NAME], run, run / "out" / "enable.log",
             timeout=600)
        for mode in ("direct", "model"):
            folder = work / f"{mode}_{label}"
            log = work / f"{mode}_{label}.log"
            if mode == "direct":
                command = [args.qgis_process, "--json", "run", ALGORITHM, "--",
                           f"INPUT={scene}", f"OUTPUT={folder}",
                           *[f"{key}={value}" for key, value in DIRECT.items()]]
            else:
                command = [args.qgis_process, "--json", "run", str(model), "--",
                           f"pointcloud={scene}", f"{output_parameter}={folder}"]
            started = time.monotonic()
            code = call(command, run, log)
            results = results_of(log)
            outcomes[(mode, label)] = {
                "code": code, "results": sorted(results), "files": listing(folder),
                "layers": layers_of(folder / "t_delivery.gpkg")
                if (folder / "t_delivery.gpkg").is_file() else {},
                "seconds": round(time.monotonic() - started, 1)}
            report["runs"][f"{mode} {label}"] = outcomes[(mode, label)]
            check(f"{mode} run with {label} exits 0", code == 0, log.name)
    check("the model file was not changed by the runs", model.read_text(encoding="utf-8")
          == model_text)
    for mode in ("direct", "model"):
        before, after = outcomes[(mode, "1.4.2")], outcomes[(mode, "new")]
        check(f"{mode}: same outputs returned", before["results"] == after["results"],
              f"{before['results']} vs {after['results']}")
        check(f"{mode}: same files written", before["files"] == after["files"],
              f"{before['files']} vs {after['files']}")
        check(f"{mode}: same layers and objects delivered",
              before["layers"] == after["layers"] and bool(after["layers"]),
              f"{before['layers']} vs {after['layers']}")
        check(f"{mode}: the Shapefiles asked for are written",
              any(name.endswith(".shp") for name in after["files"]), str(after["files"]))
    failed = [entry for entry in report["checks"] if not entry["ok"]]
    report["verdict"] = "PASSED" if not failed else f"FAILED ({len(failed)})"
    target = args.report or (work / "report.json")
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(report["verdict"], "report:", target)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
