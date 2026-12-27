"""Checks of the Building footprints tool run again into the same folder, in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on QGIS 4):

    python-qgis.bat tests/qgis_footprints_rerun_checks.py [WORKDIR]

What is checked, for one file and for a set of tiles:

  * the status and the note a reviewer saved in the worklist (edited in a QGIS of its own, as a
    reviewer does) are kept by an identical run, and by a changed run for the tasks that still
    exist; the tasks that no longer exist go to review_queue_closed with their note;
  * the Shapefile copies of an earlier run are removed when the new run does not write them; a
    copy that was changed since is kept and named;
  * a LAS / LAZ file that holds fewer points than its header declares is refused, with the
    file and both numbers;
  * tiles that leave a place without points between them give a warning naming them;
  * a second run into an output folder is refused while a first one is under way, from another
    QGIS process too, and the first run is not disturbed; a lock left by a run that was killed
    is recognised and replaced.

The scene is the small one of tests/footprints_mosaic_scene.py (120 x 120 m, a west and an east
tile). WORKDIR, ALC_TOOLS_WORK and ALC_TOOLS_TESTS are as in qgis_footprints_mosaic_checks.py,
whose helpers are used here.
"""
import os
import sys
from pathlib import Path

# QGIS first: on Windows, a module that brings its own copy of a library QGIS uses (sqlite3,
# ssl) must not be imported before qgis.core, or qgis.core does not load.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qgis_footprints_mosaic_checks as q  # noqa: E402  (starts QGIS and registers the provider)

from qgis.core import QgsProcessingContext, QgsProcessingException  # noqa: E402

import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import sqlite3  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from contextlib import closing  # noqa: E402
from unittest import mock  # noqa: E402

ROOT = q.ROOT
WORK = q.WORK
TESTS = Path(__file__).resolve().parent
NOTE_WEST = "Measured on site: 12.40 m, façade OK"
NOTE_EAST = "Demolished in 2025; see file 7/b"

_EDIT = """
import json, sys
from qgis.core import QgsApplication, QgsVectorLayer
app = QgsApplication([], False)
app.initQgis()
edits = json.loads(sys.argv[2])
layer = QgsVectorLayer(sys.argv[1] + "|layername=review_queue", "review", "ogr")
assert layer.isValid(), sys.argv[1]
status, note = layer.fields().lookupField("status"), layer.fields().lookupField("note")
assert layer.startEditing()
done = 0
for feature in layer.getFeatures():
    if feature["task_id"] in edits:
        new_status, new_note = edits[feature["task_id"]]
        assert layer.changeAttributeValue(feature.id(), status, new_status)
        assert layer.changeAttributeValue(feature.id(), note, new_note)
        done += 1
assert layer.commitChanges(), layer.commitErrors()
print("EDITED", done)
del layer
app.exitQgis()
"""

_TASKS = """
import json, sys
import geopandas as gpd
import pyogrio
delivery, truth = sys.argv[1], gpd.read_file(sys.argv[2], layer="buildings")
out = []
for layer in ("review_queue", "review_queue_closed"):
    if layer not in [r[0] for r in pyogrio.list_layers(delivery)]:
        continue
    g = gpd.read_file(delivery, layer=layer)
    for _, r in g.iterrows():
        hit = [n for n, o in zip(truth["name"], truth.geometry) if r.geometry is not None and r.geometry.intersects(o)]
        out.append(dict(layer=layer, task_id=r["task_id"], kind=r["kind"], why=r["why"], status=r["status"],
                        note=r["note"] or "", closed_why=(r.get("closed_why") or ""), buildings=hit))
print("TASKS " + json.dumps(out))
"""

_WITHOUT_CRS = """
import sys
import laspy
las = laspy.read(sys.argv[1])
for place in reversed(range(len(las.header.vlrs))):
    if las.header.vlrs[place].user_id.strip() == "LASF_Projection":
        las.header.vlrs.pop(place)
las.header.global_encoding.wkt = False
las.write(sys.argv[2])
"""

_ONE_DELIVERY = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from _bundle import safe_bundle
try:
    with safe_bundle(Path(sys.argv[2]), []) as temporary:
        temporary.write_bytes(b"new")
    print("REPLACED")
except SystemExit as refusal:
    print(refusal)
"""

_SECOND_RUN = """
import sys
sys.path.insert(0, sys.argv[2])
sys.argv[1:] = [sys.argv[1]] + sys.argv[3:]
import qgis_footprints_mosaic_checks as q
out, tiles = sys.argv[2], sys.argv[3:]
try:
    result, feedback = q.run({"INPUT": None, "TILES": tiles, "OUTPUT": out, "AUDIT": False, "WORKERS": 1})
    print("SECOND finished", result["BUILDINGS"], flush=True)
except Exception as exc:
    print("SECOND refused " + type(exc).__name__ + " " + str(exc).replace(chr(10), " "), flush=True)
sys.stdout.flush()
import os
os._exit(0)
"""


def child(arguments, timeout=900):
    """Run a program and return what it printed; a failure raises with its output."""
    proc = q.module("utils.proc")
    done = proc.run([str(a) for a in arguments], timeout=timeout, env=dict(os.environ))
    if done.returncode != 0:
        raise RuntimeError(f"exit code {done.returncode}\n{done.stdout}\n{done.stderr}")
    return done.stdout


def edit_in_qgis(delivery, edits) -> None:
    """Save a status and a note in tasks of the worklist, in a QGIS of its own that ends
    afterwards (a QGIS that read the file would keep it open for a while)."""
    out = child([sys.executable, "-c", _EDIT, delivery, json.dumps(edits)])
    assert f"EDITED {len(edits)}" in out, out


def tasks(delivery, truth) -> list:
    """The tasks of a delivery (review_queue and review_queue_closed), each with the buildings
    of the scene its geometry meets; read in the tools environment, which lets go of the file."""
    out = q.tools_python(["-c", _TASKS], delivery, truth)
    line = next(text for text in out.splitlines() if text.startswith("TASKS "))
    return json.loads(line[len("TASKS "):])


def task_of(found, building, layer="review_queue") -> dict:
    hits = [t for t in found if t["layer"] == layer and t["kind"] == "building" and t["buildings"] == [building]]
    assert len(hits) == 1, (building, layer, found)
    return hits[0]


def state(delivery, layer="review_queue") -> dict:
    """{task id: (status, note)}, read without QGIS (no file is left open)."""
    with closing(sqlite3.connect(Path(delivery).resolve().as_uri() + "?mode=ro", uri=True)) as database:
        if not database.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (layer,)).fetchone():
            return {}
        if layer == "review_queue":
            rows = database.execute("SELECT task_id, status, note FROM review_queue").fetchall()
        else:
            rows = database.execute("SELECT task_id, status, note FROM review_queue_closed").fetchall()
    return {task: (status, note or "") for task, status, note in rows}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cut(source, target, fraction=0.5) -> tuple:
    """A copy of an uncompressed LAS that ends after ``fraction`` of its point records, with
    its header as it was. Returns (points declared, points left)."""
    data = Path(source).read_bytes()
    start = int.from_bytes(data[96:100], "little")          # offset to the point data
    size = int.from_bytes(data[105:107], "little")          # length of a point record
    declared = int.from_bytes(data[247:255], "little") or int.from_bytes(data[107:111], "little")
    left = int(declared * fraction)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_bytes(data[:start + size * left])
    return declared, left


class RerunChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q.tools_env.ensure(tuple(q.tools_env.BASE_PACKAGES) + tuple(q.config.PACKAGES),
                           "the packages of the tools", print, lambda: False)
        cls.scene = WORK / "scene_small"
        if not (cls.scene / "gap" / "tile_e.las").is_file():
            q.tools_python([str(TESTS / "footprints_mosaic_scene.py")], cls.scene, "--small")
        cls.truth = cls.scene / "truth.gpkg"
        cls.west, cls.east = str(cls.scene / "tile_w.las"), str(cls.scene / "tile_e.las")
        cls.out = WORK / f"rerun_{int(time.time())}"
        cls.out.mkdir()
        cls.inputs = {p: sha(p) for p in cls.scene.rglob("*.las")}

    def tearDown(self):
        for path, digest in self.inputs.items():
            self.assertEqual(sha(path), digest, f"{path} changed")

    # ------------------------------------------------------------------
    def test_10_set_run_again_keeps_the_notes_and_retires_what_is_no_longer_written(self):
        """A set of two tiles, with Shapefile copies. Two tasks are closed with a note, in QGIS.
        The identical job without the Shapefile copies: the same task ids, the two tasks still
        closed with their exact notes, and the Shapefile copies of the first run gone. Then the
        job with an east tile that lost a building: its task is in review_queue_closed with its
        note, the other one is still closed in the worklist."""
        folder = self.out / "set"
        parameters = {"INPUT": None, "TILES": [self.west, self.east], "OUTPUT": str(folder),
                      "WORKERS": 1}
        first, feedback = q.run(dict(parameters, SHAPEFILES=True))
        self.assertEqual(first["BUILDINGS"], 5, feedback.text())
        delivery = Path(first["GEOPACKAGE"])
        self.assertEqual(delivery.name, "tile_w_mosaic_delivery.gpkg")
        for kind in ("wall", "roof"):
            self.assertTrue((folder / f"tile_w_mosaic_{kind}_shp" / f"tile_w_mosaic_{kind}.shp").is_file())
        found = tasks(delivery, self.truth)
        west, east = task_of(found, "west_edge"), task_of(found, "east_edge")
        self.assertIn("TILE_EDGE", west["why"])
        self.assertTrue(all(t["status"] == "open" and t["note"] == "" for t in found), found)
        ids = sorted(t["task_id"] for t in found)
        edit_in_qgis(delivery, {west["task_id"]: ["closed", NOTE_WEST], east["task_id"]: ["closed", NOTE_EAST]})
        self.assertEqual(state(delivery)[west["task_id"]], ("closed", NOTE_WEST), "saved by QGIS")

        # ---- the identical job, without the Shapefile copies
        second, feedback = q.run(parameters)
        self.assertEqual(Path(second["GEOPACKAGE"]), delivery)
        self.assertEqual(second["BUILDINGS"], 5, feedback.text())
        now = state(delivery)
        self.assertEqual(sorted(now), ids, "the same tasks")
        self.assertEqual(now[west["task_id"]], ("closed", NOTE_WEST))
        self.assertEqual(now[east["task_id"]], ("closed", NOTE_EAST))
        self.assertEqual({t: s for t, s in now.items() if s != ("open", "")},
                         {west["task_id"]: ("closed", NOTE_WEST), east["task_id"]: ("closed", NOTE_EAST)})
        self.assertEqual(state(delivery, "review_queue_closed"), {})
        self.assertFalse(list(folder.glob("*_shp")), "the Shapefile copies of the first run are gone")
        self.assertFalse(list(folder.glob("*.partial")) + list(folder.glob(".footprints_run.lock")))
        text = feedback.text()
        self.assertIn("Removed, written by the earlier run of this name and not by this one", text)
        self.assertIn("tile_w_mosaic_wall.shp", text)
        record = json.loads((folder / "tile_w_mosaic_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(record["ok"])
        self.assertFalse([name for name in record["files"] if "_shp" in name])

        # ---- a changed job: the east tile without the building at its east end
        changed = str(self.scene / "changed" / "tile_e.las")
        third, feedback = q.run(dict(parameters, TILES=[self.west, changed]))
        self.assertEqual(third["BUILDINGS"], 4, feedback.text())
        now = state(delivery)
        self.assertEqual(now[west["task_id"]], ("closed", NOTE_WEST), "a task that still exists")
        self.assertNotIn(east["task_id"], now)
        after = tasks(delivery, self.truth)
        retired = [t for t in after if t["layer"] == "review_queue_closed" and t["task_id"] == east["task_id"]]
        self.assertEqual(len(retired), 1, after)
        self.assertEqual((retired[0]["status"], retired[0]["note"]), ("closed", NOTE_EAST))
        self.assertEqual(retired[0]["closed_why"], "object no longer in bundle")
        self.assertEqual(task_of(after, "west_edge")["task_id"], west["task_id"])

    def test_11_one_file_run_again_keeps_the_notes_and_retires_what_is_no_longer_written(self):
        """The same for one file. A Shapefile copy that was changed since the first run is
        kept and named in a warning."""
        folder = self.out / "one"
        parameters = {"INPUT": self.west, "OUTPUT": str(folder), "WORKERS": 1}
        first, feedback = q.run(dict(parameters, SHAPEFILES=True))
        delivery = Path(first["GEOPACKAGE"])
        self.assertEqual(delivery.name, "tile_w_delivery.gpkg")
        self.assertEqual(first["BUILDINGS"], 3, feedback.text())
        found = tasks(delivery, self.truth)
        west = task_of(found, "west_edge")
        edit_in_qgis(delivery, {west["task_id"]: ["closed", NOTE_WEST]})
        wall, roof = folder / "tile_w_wall_shp", folder / "tile_w_roof_shp"
        self.assertTrue((wall / "tile_w_wall.shp").is_file() and (roof / "tile_w_roof.dbf").is_file())
        mine = wall / "my_notes.txt"                      # a file of the user in a folder of the tool
        mine.write_text("kept", encoding="utf-8")
        edited = roof / "tile_w_roof.cpg"                 # a copy the user changed
        edited.write_text("UTF-8\n", encoding="ascii")
        other = folder / "tile_w_other.txt"               # a file of the user with the name of the run
        other.write_text("kept", encoding="utf-8")

        second, feedback = q.run(parameters)
        self.assertEqual(Path(second["GEOPACKAGE"]), delivery)
        now = state(delivery)
        self.assertEqual(sorted(now), sorted(t["task_id"] for t in found))
        self.assertEqual(now[west["task_id"]], ("closed", NOTE_WEST))
        self.assertEqual([p.name for p in wall.iterdir()], ["my_notes.txt"], "only the user's file is left")
        self.assertEqual([p.name for p in roof.iterdir()], ["tile_w_roof.cpg"], "the changed copy is kept")
        self.assertTrue(other.is_file())
        self.assertTrue(any("Removed, written by the earlier run" in line and "tile_w_wall.shp" in line
                            for line in feedback.infos), feedback.infos)
        self.assertTrue(any("tile_w_roof.cpg" in line and "changed since" in line
                            for line in feedback.warnings), feedback.warnings)
        record = json.loads((folder / "tile_w_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(record["ok"])
        self.assertFalse([name for name in record["files"] if "_shp" in name])
        self.assertFalse(list(folder.glob(".footprints_run.lock")))

    def test_12_file_shorter_than_its_header_says_is_refused(self):
        """Half of the points of the west tile, the header as it was: one file, a tile of a
        set, and a LAZ that was cut. Each is refused with the file named, and nothing is
        delivered."""
        short = WORK / "cut" / "tile_w.las"
        declared, left = cut(self.west, short)
        self.assertEqual(left * 2, declared - declared % 2)
        folder = self.out / "cut_one"
        for audit in (True, False):
            with self.assertRaises(QgsProcessingException) as caught:
                q.run({"INPUT": str(short), "OUTPUT": str(folder), "WORKERS": 1, "AUDIT": audit})
            message = str(caught.exception)
            for words in ("refused the input", "tile_w.las is incomplete", f"declares {declared:,} points",
                          f"room for {left:,} only", "get a complete copy"):
                self.assertIn(words, message)
            self.assertNotIn("Traceback", message)
            self.assertEqual([p.name for p in folder.iterdir() if p.suffix in (".gpkg", ".json")], [])
        folder = self.out / "cut_set"
        with self.assertRaises(QgsProcessingException) as caught:
            q.run({"INPUT": None, "TILES": [str(short), self.east], "OUTPUT": str(folder), "WORKERS": 1})
        message = str(caught.exception)
        for words in ("The tiles cannot be extracted together", "tile_w.las is incomplete",
                      f"{declared:,}", f"{left:,}", "Nothing was written"):
            self.assertIn(words, message)
        self.assertEqual([p.name for p in folder.iterdir()], [], "nothing is written")
        # a compressed file cut in the middle
        laz = WORK / "cut" / "tile_e.laz"
        q.tools_python(["-c", "import laspy, sys\nlaspy.read(sys.argv[1]).write(sys.argv[2])\n"], self.east, laz)
        data = laz.read_bytes()
        laz.write_bytes(data[:len(data) // 2])
        folder = self.out / "cut_laz"
        with self.assertRaises(QgsProcessingException) as caught:
            q.run({"INPUT": str(laz), "OUTPUT": str(folder), "WORKERS": 1})
        message = str(caught.exception)
        for words in ("tile_e.laz", "damaged or incomplete", "get a complete copy"):
            self.assertIn(words, message)
        self.assertEqual([p.name for p in folder.iterdir() if p.suffix == ".gpkg"], [])

    def test_13_tiles_that_leave_a_place_without_points_between_them_give_a_warning(self):
        """A strip of 8 m cut out between the two tiles, through a building: the set is
        extracted, a warning names the two tiles, and the two halves of the building are
        flagged TILE_EDGE."""
        folder = self.out / "gap"
        tiles = [str(self.scene / "gap" / "tile_w.las"), str(self.scene / "gap" / "tile_e.las")]
        result, feedback = q.run({"INPUT": None, "TILES": tiles, "OUTPUT": str(folder), "WORKERS": 1,
                                  "AUDIT": False})
        warning = [line for line in feedback.warnings if "without points between them" in line]
        self.assertEqual(len(warning), 1, feedback.warnings)
        for words in ("The tiles leave 1 place(s) without points between them",
                      "tile_w.las and tile_e.las", "8.0 m apart from west to east", "TILE_EDGE",
                      "add the missing tiles and run again"):
            self.assertIn(words, warning[0])
        self.assertEqual(result["BUILDINGS"], 6, "the building on the seam comes out in two halves")
        halves = [attributes for geometry, attributes in q.features(result["GEOPACKAGE"])
                  if 500048 < geometry.centroid().asPoint().x() < 500072]
        self.assertEqual(len(halves), 2)
        for attributes in halves:
            self.assertIn("TILE_EDGE", attributes["qa_flags"])
        record = json.loads((folder / "tile_w_mosaic_run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(record["places_without_points_between_tiles"]), 1)
        # the two tiles of the scene, side by side: no such warning
        _result, feedback = q.run({"INPUT": None, "TILES": [self.west, self.east], "WORKERS": 1,
                                   "OUTPUT": str(self.out / "no_gap"), "AUDIT": False})
        self.assertFalse([line for line in feedback.warnings if "without points" in line])

    def test_14_second_run_into_the_same_folder_is_refused_and_the_first_one_goes_on(self):
        """A run of the two tiles is held when it starts the extraction of its first tile. A
        second QGIS then runs the same job into the same folder: it is refused, with the reason
        and what to do, and nothing of the first run is touched. The first run then finishes.
        Before that, a lock file left by a process that has ended is found and replaced."""
        folder = self.out / "two_runs"
        folder.mkdir()
        gone = q.module("utils.proc").run([sys.executable, "-c", "import os; print(os.getpid())"],
                                          timeout=120, env=dict(os.environ))
        (folder / ".footprints_run.lock").write_text(json.dumps(dict(
            tool="Building footprints", pid=int(gone.stdout.strip()), process_started=1.0,
            host=socket.gethostname(), token="0" * 32, since="2026-01-01 00:00:00")), encoding="utf-8")
        seen = {}

        def second_run():
            work = sorted(p.name for p in folder.glob("*.partial"))
            seen["out"] = child([sys.executable, "-c", _SECOND_RUN, WORK, TESTS, folder, self.west, self.east])
            seen["work_before"], seen["work_after"] = work, sorted(p.name for p in folder.glob("*.partial"))
            seen["index"] = [p.name for p in folder.glob("*_tiles*.partial/tile_set.json")]

        feedback = q.Feedback(on_text=("Tile 1 of 2: extracting", second_run))
        result, feedback = q.run({"INPUT": None, "TILES": [self.west, self.east], "OUTPUT": str(folder),
                                  "AUDIT": False, "WORKERS": 1}, feedback)
        self.assertIn("SECOND refused", seen.get("out", ""), seen)
        for words in ("Another run of Building footprints is writing into this output folder",
                      f"process {os.getpid()} on this computer", "Wait for it to finish",
                      "choose another output folder", "Nothing was written"):
            self.assertIn(words, seen["out"])
        self.assertEqual(len(seen["work_before"]), 2, seen)
        self.assertEqual(seen["work_after"], seen["work_before"], "the second run removed nothing")
        self.assertEqual(seen["index"], ["tile_set.json"])
        self.assertEqual(result["BUILDINGS"], 5, feedback.text())
        self.assertIn("A lock file left in the output folder by a run that ended without finishing "
                      "was removed.", feedback.infos)
        self.assertFalse(list(folder.glob("*.partial")) + list(folder.glob(".footprints_run.lock*")))
        # once the first run has ended, the folder is free again
        again, _feedback = q.run({"INPUT": None, "TILES": [self.west, self.east], "OUTPUT": str(folder),
                                  "AUDIT": False, "WORKERS": 1})
        self.assertEqual(again["BUILDINGS"], 5)

    def test_15_lock_of_an_output_folder(self):
        """The lock itself: held once; released; left by a process that has ended, or by a
        process id that now belongs to another process: replaced; of another computer, or
        unreadable and fresh: taken to be held."""
        algorithm = q.module("processing.footprints_algorithm")
        folder = self.out / "lock"
        folder.mkdir()
        path = folder / algorithm.LOCK_NAME
        first = algorithm.OutputLock(folder).acquire()
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((record["pid"], record["host"], record["token"]),
                         (os.getpid(), socket.gethostname(), first.token))
        running, started = algorithm.process_state(os.getpid())
        self.assertTrue(running)
        self.assertTrue(first.mine())
        with self.assertRaises(algorithm.OutputBusy) as caught:
            algorithm.OutputLock(folder).acquire()
        message = str(algorithm.busy_refusal(caught.exception))
        self.assertIn(f"process {os.getpid()} on this computer", message)
        if started is not None:
            self.assertNotIn("delete the file", message, "a run that is alive is not to be removed")
        first.release()
        self.assertFalse(path.exists())
        # a process id that now belongs to a process started at another time
        if started is not None:
            path.write_text(json.dumps(dict(record, process_started=started - 3600.0, token="a" * 32)),
                            encoding="utf-8")
            taken = algorithm.OutputLock(folder).acquire()
            self.assertTrue(taken.replaced_stale and taken.mine())
            taken.release()
        # a process that has ended
        gone = q.module("utils.proc").run([sys.executable, "-c", "import os; print(os.getpid())"],
                                          timeout=120, env=dict(os.environ))
        self.assertEqual(algorithm.process_state(int(gone.stdout.strip()))[0], False)
        path.write_text(json.dumps(dict(record, pid=int(gone.stdout.strip()), token="b" * 32)), encoding="utf-8")
        taken = algorithm.OutputLock(folder).acquire()
        self.assertTrue(taken.replaced_stale)
        self.assertFalse(list(folder.glob("*.stale")))
        taken.release()
        # another computer: cannot be checked, taken to be held, and the message says what to do
        path.write_text(json.dumps(dict(record, host="another-computer", token="c" * 32)), encoding="utf-8")
        with self.assertRaises(algorithm.OutputBusy) as caught:
            algorithm.OutputLock(folder).acquire()
        message = str(algorithm.busy_refusal(caught.exception))
        for words in ("on the computer another-computer", "If you are sure that no run is under way",
                      f"delete the file {algorithm.LOCK_NAME}"):
            self.assertIn(words, message)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["token"], "c" * 32, "left as it was")
        # unreadable and fresh: a run may be writing it
        path.write_text("", encoding="utf-8")
        with self.assertRaises(algorithm.OutputBusy):
            algorithm.OutputLock(folder).acquire()
        path.unlink()
        # a release does not remove the lock of another run
        mine = algorithm.OutputLock(folder).acquire()
        path.write_text(json.dumps(dict(record, token="d" * 32)), encoding="utf-8")
        self.assertFalse(mine.mine())
        mine.release()
        self.assertTrue(path.exists())
        path.unlink()
        # what an earlier run wrote and a new one does not
        (folder / "n_wall_shp").mkdir()
        kept, changed, gone_file = (folder / "n_wall_shp" / name for name in ("a.shp", "b.dbf", "c.prj"))
        kept.write_bytes(b"1")
        changed.write_bytes(b"2")
        earlier = {"n_wall_shp/a.shp": sha(kept), "n_wall_shp/b.dbf": "0" * 64, "n_wall_shp/c.prj": "0" * 64,
                   "n.gpkg": "0" * 64}
        (folder / "n.gpkg").write_bytes(b"3")
        remove, differ = algorithm.outputs_to_retire(folder, earlier, {"n.gpkg": "1" * 64})
        self.assertEqual((remove, differ), ([kept], [changed]))
        (folder / "n_verification.json").write_text(json.dumps(dict(ok=True, files={
            "n.gpkg": {"sha256": "x"}, "n_wall_shp/a.shp": {"sha256": "y"}, "field_dictionary.json": {"sha256": "z"},
            "nn_other.gpkg": {"sha256": "w"}})), encoding="utf-8")
        self.assertEqual(sorted(algorithm.recorded_outputs(folder, "n")), ["n.gpkg", "n_wall_shp/a.shp"])
        self.assertEqual(algorithm.recorded_outputs(folder, "none"), {})

    def test_buildings_are_counted_on_a_network_drive_and_an_unreadable_file_is_said(self):
        """The numbers of buildings to review and of outlines cut at the borders of the tiles,
        from a delivery whose path names a server; and None, never 0, when it cannot be read."""
        algorithm = q.module("processing.footprints_algorithm")
        counted = algorithm.BuildingFootprintsAlgorithm
        delivery = self.out / "count" / "tile_delivery.gpkg"
        delivery.parent.mkdir()
        with closing(sqlite3.connect(str(delivery))) as database:
            database.execute("CREATE TABLE wall_footprint (review INTEGER, qa_flags TEXT)")
            database.executemany("INSERT INTO wall_footprint VALUES (?, ?)", [
                (1, "SEAM_INCOMPLETE;LOW"), (1, "TILE_EDGE"), (0, None)])
            database.commit()

        def numbers(path):
            return (algorithm.count_rows(path, algorithm._COUNT_REVIEW),
                    counted._count_flag(path, "SEAM_INCOMPLETE"), counted._count_flag(path, "TILE_EDGE"))

        connect = sqlite3.connect

        def no_server_name(database, *args, **kwargs):          # (what SQLite answers on a network drive)
            if kwargs.get("uri"):
                raise sqlite3.OperationalError("invalid uri authority: server")
            return connect(database, *args, **kwargs)

        with mock.patch.object(sqlite3, "connect", no_server_name):
            self.assertEqual(numbers(delivery), (2, 1, 1))
        shared = Path(f"//127.0.0.1/{delivery.drive[:1]}$") / delivery.relative_to(delivery.anchor)
        if sys.platform == "win32" and os.path.exists(shared):  # for real, by the network name of this computer
            self.assertEqual(numbers(shared), (2, 1, 1))
        self.assertEqual(numbers(self.out / "count" / "missing.gpkg"), (None, None, None))
        self.assertFalse((self.out / "count" / "missing.gpkg").exists())
        junk = self.out / "count" / "junk.gpkg"
        junk.write_bytes(b"not a GeoPackage at all" * 100)
        self.assertEqual(numbers(junk), (None, None, None))
        # A delivery without buildings has no such layer: that is 0, not unknown.
        empty = self.out / "count" / "empty.gpkg"
        with closing(sqlite3.connect(str(empty))) as database:
            database.execute("CREATE TABLE review_queue (task_id TEXT)")
            database.commit()
        self.assertEqual(numbers(empty), (0, 0, 0))
        # The report of a run says it, and gives no number.
        feedback, told = q.Feedback(), counted()
        told.initAlgorithm()
        with mock.patch.object(algorithm, "_layer_names", lambda _path: []):
            outputs = told._report(junk, "tile", {"n_buildings": 3}, junk.parent, {"LOAD_AS_LAYER": False},
                                   QgsProcessingContext(), feedback)
        self.assertIsNone(outputs["TO_REVIEW"])
        self.assertFalse([line for line in feedback.infos if "flagged for review" in line], feedback.infos)
        self.assertTrue([line for line in feedback.warnings if "could not be read from junk.gpkg" in line],
                        feedback.warnings)

    def test_the_record_of_a_folder_removes_nothing_outside_it(self):
        """A folder somebody else made: its record names files that lie elsewhere."""
        algorithm = q.module("processing.footprints_algorithm")
        top = Path(tempfile.mkdtemp(prefix="alc_record_"))
        folder = top / "results"
        (folder / "n_shp").mkdir(parents=True)
        elsewhere, own = top / "raw.laz", folder / "n_shp" / "a.shp"
        for path in (elsewhere, own):
            path.write_bytes(b"points")
        same = hashlib.sha256(b"points").hexdigest()
        names = ["n_x/../../raw.laz", "n_shp/../../raw.laz", "n_x\\..\\..\\raw.laz", "n_shp/a.shp", str(elsewhere),
                 "n_shp//../../raw.laz", "./n_shp/../../raw.laz"]
        (folder / "n_verification.json").write_text(json.dumps(
            {"ok": True, "files": {name: {"sha256": same} for name in names}}), encoding="utf-8")
        self.assertEqual(list(algorithm.recorded_outputs(folder, "n")), ["n_shp/a.shp"])
        # And when such a name gets through all the same.
        remove, differ = algorithm.outputs_to_retire(folder, dict.fromkeys(names, same), {})
        self.assertEqual((remove, differ), ([own], []))
        shutil.rmtree(top, ignore_errors=True)

    def test_a_missing_crs_is_said_before_the_classification_which_gets_its_units(self):
        """A classification can take hours. What the header lacks is asked for before it, and
        the classifier is told the unit of the CRS that is given for a file without one."""
        algorithm, common = q.module("processing.footprints_algorithm"), q.module("processing.tool_common")
        kind = algorithm.BuildingFootprintsAlgorithm
        plain, asked = self.out / "no_crs.las", []
        q.tools_python(["-c", _WITHOUT_CRS], self.west, plain)
        self.assertEqual([common.las_info(path, q.Feedback())["crs_record"] for path in (self.west, plain)],
                         [True, False])

        def classify(tool, source_path, output_folder, context, feedback, suffix="_classified", units=0):
            asked.append(units)
            tool._classified.append(Path(output_folder) / "classified" / "no_crs_classified.las")
            raise QgsProcessingException("stopped by the test")

        def refusal(source, planned=None, **settings):
            planned = planned or kind._plan
            with mock.patch.object(kind, "_classify_first", classify), \
                    mock.patch.object(kind, "_plan", planned), \
                    self.assertRaises(QgsProcessingException) as caught:
                q.run(dict({"INPUT": str(source), "OUTPUT": str(self.out / "crs_first")}, **settings))
            return str(caught.exception)

        for mode in (0, 1, 2):                          # automatic, the classes of the file, classify first
            text = refusal(plain, CLASSIFICATION=mode)
            self.assertIn("'CRS (only if the file has none)'", text)
            self.assertNotIn("--epsg", text)
        self.assertEqual(asked, [])
        text = refusal(plain, CLASSIFICATION=2, CRS=f"EPSG:{q.METRES}" if hasattr(q, "METRES") else "EPSG:25832")
        self.assertEqual(asked, [1])                    # metres
        self.assertIn("is kept", text)
        self.assertIn("no_crs_classified.las", text)
        refusal(plain, planned=lambda *a, **k: {}, CLASSIFICATION=2, CRS="EPSG:2263")
        refusal(plain, planned=lambda *a, **k: {}, CLASSIFICATION=2, CRS="EPSG:2222")
        self.assertEqual(asked, [1, 3, 2])              # US survey feet, international feet
        refusal(self.west, CLASSIFICATION=2)
        self.assertEqual(asked, [1, 3, 2, 0])           # as the file says
        text = refusal(self.west, CLASSIFICATION=2, CRS="EPSG:2154")
        self.assertEqual(len(asked), 4)                 # another CRS than that of the file: said first
        self.assertNotIn("--epsg", text)
        self.assertIn("'CRS (only if the file has none)'", text)

    def test_a_crs_a_classifier_cannot_be_told_is_refused(self):
        """A classifier takes one unit for X, Y and Z."""
        from qgis.core import QgsCoordinateReferenceSystem as Crs
        common = q.module("processing.tool_common")
        none, some = {"crs_record": False}, {"crs_record": True}
        feet = Crs("EPSG:2263")
        self.assertEqual([common.classifier_units("a.las", none, feet), common.classifier_units("a.las", some, feet),
                          common.classifier_units("a.las", some, feet, wrong=True),
                          common.classifier_units("a.las", none, Crs())], [3, 0, 3, 0])
        try:
            from qgis.core import Qgis
            text = feet.toWkt(Qgis.CrsWktVariant.Wkt1Gdal)
        except AttributeError:
            text = feet.toWkt(Crs.WKT1_GDAL)
        mixed = Crs.fromWkt(
            f'COMPD_CS["feet and metres",{text},VERT_CS["NAVD88 height",VERT_DATUM["North American Vertical '
            'Datum 1988",2005],UNIT["metre",1],AXIS["Gravity-related height",UP]]]')
        self.assertTrue(mixed.isValid())
        for crs, said in ((mixed, "Assign projection"), (Crs("EPSG:4326"), "Reproject")):
            with self.assertRaises(QgsProcessingException) as caught:
                common.classifier_units("a.las", none, crs)
            self.assertIn(said, str(caught.exception))
            self.assertIn("Nothing was classified", str(caught.exception))

    def test_a_stop_after_a_classification_names_the_classified_files(self):
        algorithm = q.module("processing.footprints_algorithm")
        kind = algorithm.BuildingFootprintsAlgorithm
        folder = self.out / "stopped" / "classified"
        for number in (0, 1, 8):
            def stop(tool, *_arguments, number=number):
                tool._classified += [folder / f"tile_{i}_classified.laz" for i in range(number)]
                raise QgsProcessingException("Cancelled before a step.")
            with mock.patch.object(kind, "_process_one", stop), \
                    self.assertRaises(QgsProcessingException) as caught:
                q.run({"INPUT": self.west, "OUTPUT": str(folder.parent)})
            text = str(caught.exception)
            self.assertIn("Cancelled before a step.", text)
            self.assertEqual("without classifying" in text, number > 0, text)
            self.assertEqual("tile_0_classified.laz" in text, number > 0)
            self.assertEqual("and 2 more" in text, number == 8)

    def test_a_delivery_changed_by_hand_is_kept_before_it_is_replaced(self):
        """Status and notes are carried over to the new delivery; outlines corrected by hand and
        added layers are not."""
        algorithm = q.module("processing.footprints_algorithm")
        folder = self.out / "corrected"
        folder.mkdir()
        delivery, record = folder / "roofs_delivery.gpkg", folder / "roofs_run.json"
        keep = algorithm.keep_changed_delivery
        self.assertIsNone(keep(folder, "roofs"))                    # nothing there yet
        delivery.write_bytes(b"as the tool wrote it")
        record.write_text(json.dumps({"n_buildings": 3}), encoding="utf-8")
        algorithm.record_delivery(delivery, record)
        self.assertEqual(json.loads(record.read_text(encoding="utf-8"))["n_buildings"], 3)
        self.assertIsNone(keep(folder, "roofs"))                    # as it was written
        delivery.write_bytes(b"an outline was corrected")
        copy = keep(folder, "roofs")
        self.assertEqual((copy.read_bytes(), delivery.read_bytes()), (b"an outline was corrected",) * 2)
        self.assertEqual(keep(folder, "roofs"), copy)               # the same change is kept once
        record.write_text(json.dumps({"n_buildings": 3}), encoding="utf-8")
        self.assertEqual(keep(folder, "roofs"), copy)               # a record of an older version
        said = []
        feedback = mock.Mock(pushWarning=said.append)
        algorithm.BuildingFootprintsAlgorithm._keep_changed(folder, "roofs", feedback)
        self.assertIn(copy.name, said[0])
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         sorted([delivery.name, record.name, copy.name]))

    def test_a_delivery_that_is_being_edited_is_not_replaced(self):
        """QGIS keeps the edits of a layer in <name>-wal next to the GeoPackage. Windows refuses
        to replace the open file; Linux and macOS would do it, and the edits would be lost."""
        from qgis.core import QgsVectorLayer
        algorithm = q.module("processing.footprints_algorithm")
        buildings = q.module("processing.buildings3d_algorithm")
        folder = self.out / "edited"
        folder.mkdir()
        delivery = folder / "roofs.gpkg"
        shutil.copyfile(self.truth, delivery)
        side = Path(f"{delivery}-wal")
        layer = QgsVectorLayer(str(delivery), "edited", "ogr")
        self.assertTrue(layer.isValid())
        self.assertFalse(side.exists())
        self.assertTrue(layer.startEditing())
        self.assertTrue(side.exists(), "QGIS no longer keeps the edits next to the file")
        layer.rollBack()
        del layer
        delivery, side = folder / "other.gpkg", folder / "other.gpkg-wal"
        delivery.write_bytes(b"old")
        tools = str(ROOT / "tools" / "footprint_tools")
        side.write_bytes(b"")
        with self.assertRaises(algorithm.FilesInUse):
            algorithm.check_replaceable([delivery])
        self.assertFalse(buildings.replaceable(delivery))
        self.assertIn("REFUSED: other.gpkg is being edited", q.tools_python(["-c", _ONE_DELIVERY], tools, delivery))
        self.assertEqual(delivery.read_bytes(), b"old")
        side.unlink()
        algorithm.check_replaceable([delivery])
        self.assertTrue(buildings.replaceable(delivery))
        self.assertIn("REPLACED", q.tools_python(["-c", _ONE_DELIVERY], tools, delivery))
        self.assertEqual(delivery.read_bytes(), b"new")

    def test_the_engine_never_works_in_a_folder_of_the_user(self):
        """Python programs, and the worker processes they start, look for
        modules in their working folder."""
        from unittest.mock import patch
        algorithm, process = q.module("processing.footprints_algorithm"), q.module("utils.tool_process")
        seen = []

        def run_tool(cmd, on_line, cancelled, env=None, cwd=None, warn=None):
            seen.append((cwd, os.path.isdir(cwd), os.listdir(cwd)))
            return 0

        class Feedback:
            isCanceled = staticmethod(lambda: False)  # noqa: N815
            pushConsoleInfo = pushWarning = staticmethod(lambda text: None)  # noqa: N815
        with patch.object(process, "run_tool", run_tool):
            self.assertEqual(algorithm.BuildingFootprintsAlgorithm()._run(["python"], Feedback()), 0)
        (where, there, inside), = seen
        self.assertTrue(there)
        self.assertEqual(inside, [])
        self.assertFalse(os.path.exists(where))
        text = (ROOT / "processing" / "footprints_algorithm.py").read_text(encoding="utf-8")
        self.assertNotIn('"-m"', text)
        self.assertNotIn("self._run(cmd, feedback, output_folder", text)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RerunChecks)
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
