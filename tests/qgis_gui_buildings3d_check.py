"""Cases of the 3D buildings tool run inside the QGIS GUI executable.

Not a test on its own: tests/qgis_tools_checks.py (test_59) starts the GUI
executable with this file (``qgis-bin.exe --code this_file``), because
QGIS's GUI program, unlike the python.exe that runs the other checks, is
not long path aware: a path longer than 259 characters cannot be opened in
it, whatever the registry says.

ALC_GUI_CHECK_JOB names a JSON file: ``plugin_root``, ``footprints`` (a
GeoPackage with the layer ``roofs``), ``report`` (the JSON file this script
writes) and ``cases`` ({label, source, output, keep_raw}). For each case
the report gives whether the run succeeded, its error, its messages, the
names in the output folder, the paths in it longer than 259 characters,
and the work folders present before and after. QGIS quits at the end.
"""
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

from qgis.core import (
    QgsApplication, QgsProcessingContext, QgsProcessingFeedback, QgsProject, QgsVectorLayer,
)
from qgis.PyQt.QtCore import QTimer

LIMIT = 259


class _Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.lines, self.warnings = [], []

    def pushInfo(self, text):  # noqa: N802
        self.lines.append(str(text))

    def pushWarning(self, text):  # noqa: N802
        self.lines.append(str(text))
        self.warnings.append(str(text))

    def reportError(self, text, fatalError=False):  # noqa: N802,N803
        self.lines.append(str(text))


def _listing(folder):
    """(names in ``folder``, paths under it longer than the limit), read
    with the form of paths Windows opens at any length."""
    text = os.path.abspath(folder)
    extended = "\\\\?\\" + text
    if not os.path.isdir(extended):
        return [], []
    deep = []
    for base, folders, files in os.walk(extended):
        for name in folders + files:
            path = os.path.join(base, name)[4:]
            if len(path) > LIMIT:
                deep.append(path)
    return sorted(os.listdir(extended)), deep


def _work_folders(algorithm):
    found = []
    for root in algorithm.work_roots():
        if root.is_dir():
            found += sorted(str(entry) for entry in root.iterdir())
    return found


def _run(job, report):
    root = Path(job["plugin_root"])
    sys.path.insert(0, os.path.join(QgsApplication.prefixPath(), "python", "plugins"))
    sys.path.insert(1, str(root.parent))
    import processing
    from processing.core.Processing import Processing
    Processing.initialize()
    provider = importlib.import_module(root.name + ".processing.provider").AerialLidarProvider()
    QgsApplication.processingRegistry().addProvider(provider)
    algorithm = importlib.import_module(root.name + ".processing.buildings3d_algorithm")
    footprints = QgsVectorLayer(f"{job['footprints']}|layername=roofs", "roofs", "ogr")
    if not footprints.isValid():
        raise RuntimeError(f"footprints not readable: {job['footprints']}")
    for case in job["cases"]:
        feedback = _Feedback()
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        entry = {"label": case["label"], "work_before": _work_folders(algorithm)}
        try:
            result = processing.run("aeriallidar:buildings3d", {
                "INPUT": case["source"], "FOOTPRINTS": footprints, "OUTPUT": case["output"],
                "KEEP_RAW": bool(case.get("keep_raw")), "LOAD_AS_LAYER": False},
                context=context, feedback=feedback)
            entry.update(ok=True, modelled=int(result["MODELLED"]))
        except Exception as exc:
            entry.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        entry["listing"], entry["deep"] = _listing(case["output"])
        entry["work_after"] = _work_folders(algorithm)
        entry["messages"] = feedback.lines[-60:]
        entry["warnings"] = feedback.warnings
        report["cases"].append(entry)


def main():
    from qgis.PyQt.QtCore import QCoreApplication
    report = {"executable": QCoreApplication.applicationFilePath(), "python": sys.executable,
              "cases": []}
    target = None
    try:
        job = json.loads(Path(os.environ["ALC_GUI_CHECK_JOB"]).read_text(encoding="utf-8"))
        target = Path(job["report"])
        _run(job, report)
    except Exception:
        report["fatal"] = traceback.format_exc()
    finally:
        if target is not None:
            target.write_text(json.dumps(report, indent=1), encoding="utf-8")
        QTimer.singleShot(200, QgsApplication.instance().quit)


main()
