"""Checks of the Building footprints tool on a set of tiles, in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on QGIS 4):

    python-qgis.bat tests/qgis_footprints_mosaic_checks.py [WORKDIR]

The checks write a classified 300 x 300 m scene cut into 2 x 2 tiles
(tests/footprints_mosaic_scene.py), once without overlap and once with 20 m of
overlap between the tiles, into WORKDIR (a new temporary folder when none is
given; ALC_TOOLS_WORK names one too). The reference is a single run of the
tool on the merged cloud. The tools environment is the plugin's own (its
first use adds the packages of the tool, which needs internet access once).

ALC_TOOLS_TESTS (optional) runs only the checks whose names start with one
of its comma-separated prefixes. The minimum IoU of every comparison is
printed on a line starting with "IOU".
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import (  # noqa: E402
    QgsApplication, QgsFeatureRequest, QgsProcessingContext, QgsProcessingException,
    QgsProcessingFeedback, QgsProject, QgsVectorLayer,
)

app = QgsApplication([], True)
app.initQgis()

import importlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

import qgis_layers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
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

_WORK = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ALC_TOOLS_WORK", "")
if not _WORK:
    import tempfile
    _WORK = tempfile.mkdtemp(prefix="alc_mosaic_checks_")
WORK = Path(_WORK).resolve()
WORK.mkdir(parents=True, exist_ok=True)
ALG = "aeriallidar:buildingfootprints"
NAMES = ("sw", "se", "nw", "ne")
OUTER = (500000.0, 5600000.0, 500300.0, 5600300.0)       # the data of the set end here


def tools_python(code_or_script, *args, timeout=900):
    proc = module("utils.proc")
    tool_process = module("utils.tool_process")
    done = proc.run([tools_env.tools_python(), *code_or_script, *[str(a) for a in args]],
                    timeout=timeout, env=tool_process.tool_environment(ROOT / "tools"))
    if done.returncode != 0:
        raise RuntimeError(done.stderr or done.stdout)
    return done.stdout


def make_scenes():
    tools_env.ensure(tuple(tools_env.BASE_PACKAGES) + tuple(config.PACKAGES),
                     "the packages of the tools", print, lambda: False)
    scenes = {}
    for overlap in (0, 20):
        folder = WORK / f"scene_{overlap}"
        if not (folder / "tile_ne.las").is_file():
            tools_python([str(ROOT / "tests" / "footprints_mosaic_scene.py")], folder,
                         "--overlap", overlap)
        scenes[overlap] = folder
    return scenes


class Feedback(QgsProcessingFeedback):
    """Keeps every message. ``cancel_on``: Cancel when a message holds this text.
    ``on_text``: (text, action), the action is called once when a message holds the text."""

    def __init__(self, cancel_on=None, on_text=None):
        super().__init__()
        self.infos, self.warnings, self.errors, self.console = [], [], [], []
        self.cancel_on = cancel_on
        self.on_text = on_text

    def _look(self, text):
        if self.cancel_on and self.cancel_on in str(text):
            self.cancel()
        if self.on_text and self.on_text[0] in str(text):
            action, self.on_text = self.on_text[1], None
            action()

    def pushInfo(self, text):  # noqa: N802
        self.infos.append(str(text))
        self._look(text)

    def pushWarning(self, text):  # noqa: N802
        self.warnings.append(str(text))

    def reportError(self, text, fatalError=False):  # noqa: N802,N803
        self.errors.append(str(text))

    def pushConsoleInfo(self, text):  # noqa: N802
        self.console.append(str(text))
        self._look(text)

    def text(self):
        return "\n".join(self.infos + self.warnings + self.errors + self.console)


def run(parameters, feedback=None):
    feedback = feedback or Feedback()
    context = QgsProcessingContext()
    context.setProject(QgsProject.instance())
    base = {"CLASSIFICATION": 1, "AUDIT": True, "LOAD_AS_LAYER": False}
    base.update(parameters)
    return processing.run(ALG, base, context=context, feedback=feedback), feedback


def layer_names(geopackage) -> set:
    probe = QgsVectorLayer(str(geopackage), "probe", "ogr")
    provider = probe.dataProvider()
    return {entry.split("!!::!!")[1] for entry in provider.subLayers()}


def features(geopackage, layer="wall_footprint"):
    """(geometry, attributes) of every feature; [] when the layer is not written (empty)."""
    if layer not in layer_names(geopackage):
        return []
    data = QgsVectorLayer(f"{geopackage}|layername={layer}", layer, "ogr")
    assert data.isValid(), (geopackage, layer)
    names = data.fields().names()
    out = []
    for feature in data.getFeatures(QgsFeatureRequest()):
        out.append((feature.geometry(), dict(zip(names, feature.attributes()))))
    return out


def snapshot(folder) -> dict:
    """Relative path -> SHA-256 of every file below ``folder``."""
    import hashlib
    folder = Path(folder)
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def lock(geopackage) -> list:
    """Load the layers of a delivery into the project and read them, as the dock leaves them
    after a run: QGIS then holds the file open."""
    layers = []
    for name in ("wall_footprint", "roof_outline", "review_queue"):
        layer = QgsVectorLayer(f"{geopackage}|layername={name}", f"locked {name}", "ogr")
        if layer.isValid():
            sum(1 for _feature in layer.getFeatures())
            QgsProject.instance().addMapLayer(layer)
            layers.append(layer.id())
    assert layers, geopackage
    return layers


def renameable(path) -> bool:
    """True when no program holds ``path`` open (Windows refuses to rename it otherwise)."""
    probe = Path(f"{path}.rename_check")
    try:
        os.replace(path, probe)
    except PermissionError:
        return False
    os.replace(probe, path)
    return True


def unlock(layer_ids):
    qgis_layers.settle()
    QgsProject.instance().removeMapLayers(list(layer_ids))
    for _ in range(5):
        app.processEvents()


def iou(a, b):
    union = a.combine(b).area()
    return a.intersection(b).area() / union if union else 0.0


def truth(scene):
    return {attributes["name"]: geometry
            for geometry, attributes in features(scene / "truth.gpkg", "buildings")}


class MosaicChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = make_scenes()
        cls.out = WORK / f"run_{int(time.time())}"
        cls.out.mkdir()
        cls.truth = truth(cls.scenes[0])
        cls.tiles = {overlap: [str(folder / f"tile_{n}.las") for n in NAMES]
                     for overlap, folder in cls.scenes.items()}
        cls.before = {path: Path(path).read_bytes() for paths in cls.tiles.values() for path in paths}
        # The reference: one run on the merged cloud.
        result, feedback = run({"INPUT": str(cls.scenes[0] / "full.las"),
                                "OUTPUT": str(cls.out / "reference")})
        cls.reference = Path(result["GEOPACKAGE"])
        cls.reference_count = result["BUILDINGS"]
        assert cls.reference_count == len(cls.truth), feedback.text()

    def tearDown(self):
        for path, data in self.before.items():
            self.assertEqual(Path(path).read_bytes(), data, f"{path} changed")

    # ------------------------------------------------------------------
    def _check_set(self, result, feedback, label):
        """One delivery, every building once, outlines as in the single run on the merged cloud,
        TILE_EDGE only at the outer edge, no OVERLAP_CLIPPED or SEAM_INCOMPLETE."""
        text = feedback.text()
        delivery = Path(result["GEOPACKAGE"])
        folder = delivery.parent
        self.assertTrue(delivery.name.endswith("_mosaic_delivery.gpkg"), delivery)
        self.assertEqual(sorted(p.name for p in folder.glob("*_delivery.gpkg")), [delivery.name])
        self.assertFalse(list(folder.glob("*.partial")), "no work folder is left")
        records = folder / delivery.name.replace("_delivery.gpkg", "_tiles")
        self.assertTrue((records / "tile_set.json").is_file())
        self.assertEqual(sorted(p.name for p in records.glob("*_run.json")),
                         sorted(f"tile_{n}_run.json" for n in NAMES))
        self.assertEqual(result["BUILDINGS"], self.reference_count, text)
        layers = layer_names(delivery)
        self.assertTrue({"wall_footprint", "roof_outline", "review_queue"} <= layers, layers)
        worst = {}
        for layer in ("wall_footprint", "roof_outline"):
            got = features(delivery, layer)
            ref = features(self.reference, layer)
            self.assertEqual(len(got), len(ref), layer)
            geometries = [g for g, _a in got]
            overlap = max(geometries[i].intersection(geometries[j]).area()
                          for i in range(len(geometries)) for j in range(i + 1, len(geometries)))
            self.assertLess(overlap, 0.05, f"{layer}: two objects overlap ({overlap:.3f} m2)")
            worst[layer] = 1.0
            for name, outline in self.truth.items():
                mine = [g for g, _a in got if g.intersects(outline)]
                theirs = [g for g, _a in ref if g.intersects(outline)]
                self.assertEqual(len(mine), 1, f"{label} {layer} {name}: {len(mine)} objects")
                self.assertEqual(len(theirs), 1, f"reference {layer} {name}")
                value = iou(mine[0], theirs[0])
                worst[layer] = min(worst[layer], value)
                self.assertGreaterEqual(value, 0.98, f"{label} {layer} {name}: IoU {value:.4f}")
        print(f"IOU {label}: minimum IoU against the single run, wall footprint "
              f"{worst['wall_footprint']:.4f}, roof outline {worst['roof_outline']:.4f}")
        for geometry, attributes in features(delivery):
            flags = set(str(attributes.get("qa_flags") or "").split(";"))
            self.assertFalse(flags & {"OVERLAP_CLIPPED", "SEAM_INCOMPLETE"}, (label, flags))
            near_outer = geometry.boundingBox()
            at_edge = (near_outer.xMinimum() - OUTER[0] < 2 or near_outer.yMinimum() - OUTER[1] < 2
                       or OUTER[2] - near_outer.xMaximum() < 2 or OUTER[3] - near_outer.yMaximum() < 2)
            self.assertEqual("TILE_EDGE" in flags, at_edge, (label, attributes.get("bid"), flags))
        queue = features(delivery, "review_queue")
        self.assertGreater(len(queue), 0, "one worklist for the set")
        record = json.loads((folder / delivery.name.replace("_delivery.gpkg", "_run.json"))
                            .read_text(encoding="utf-8"))
        self.assertEqual(len(record["tiles"]), 4)
        self.assertEqual(record["assembly"]["objects_out"], self.reference_count)
        self.assertIn("points are read in all", text)
        self.assertIn("One run keeps at most", text)
        self.assertNotIn("holds at most the points of", text)
        return worst

    def test_10_set_without_overlap(self):
        """'Automatic' classification: the classes of every tile are read; all four have
        buildings, so none is classified again."""
        result, feedback = run({"INPUT": None, "TILES": self.tiles[0], "CLASSIFICATION": 0,
                                "OUTPUT": str(self.out / "set_0")})
        for name in NAMES:
            self.assertIn(f"tile_{name}.las: ", feedback.text())
        self.assertNotIn("classified first", feedback.text())
        self._check_set(result, feedback, "no overlap")

    def test_11_set_with_20_m_overlap(self):
        """The first tile in 'Point cloud', the others (and the first again) in the tiles."""
        tiles = self.tiles[20]
        result, feedback = run({"INPUT": tiles[0], "TILES": tiles[1:] + [tiles[0]],
                                "OUTPUT": str(self.out / "set_20")})
        self.assertIn("is given twice: it is used once", feedback.text())
        self._check_set(result, feedback, "20 m overlap")

    def test_12_one_tile_gives_the_single_file_result(self):
        tile = self.tiles[0][0]
        one, _f1 = run({"INPUT": tile, "OUTPUT": str(self.out / "one_input"), "WORKERS": 1})
        two, _f2 = run({"INPUT": None, "TILES": [tile], "OUTPUT": str(self.out / "one_tiles"),
                        "WORKERS": 1})
        three, _f3 = run({"INPUT": tile, "TILES": [tile], "OUTPUT": str(self.out / "one_twice"),
                          "WORKERS": 1})
        for other in (two, three):
            self.assertEqual(Path(other["GEOPACKAGE"]).name, Path(one["GEOPACKAGE"]).name)
            self.assertEqual(layer_names(one["GEOPACKAGE"]), layer_names(other["GEOPACKAGE"]))
            self.assertGreater(len(features(one["GEOPACKAGE"])), 0)
            for layer in ("wall_footprint", "roof_outline", "rejected_groups", "review_queue"):
                a = features(one["GEOPACKAGE"], layer)
                b = features(other["GEOPACKAGE"], layer)
                self.assertEqual(len(a), len(b), layer)
                for (ga, aa), (gb, ab) in zip(a, b):
                    self.assertEqual(ga.asWkb(), gb.asWkb(), layer)
                    self.assertEqual(aa, ab, layer)
            self.assertFalse(list(Path(other["OUTPUT"]).glob("*_tiles")), "no set records")

    def test_13_mixed_crs_is_refused(self):
        other = WORK / "crs" / "tile_ne_32632.las"
        if not other.is_file():
            other.parent.mkdir(exist_ok=True)
            tools_python(["-c", "import laspy, sys\nfrom pyproj import CRS\n"
                          "las = laspy.read(sys.argv[1])\n"
                          "las.header.vlrs.clear()\n"
                          "las.header.add_crs(CRS.from_epsg(32632))\n"
                          "las.write(sys.argv[2])\n"], self.tiles[0][3], other)
        folder = self.out / "mixed_crs"
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": None, "TILES": self.tiles[0][:3] + [str(other)], "OUTPUT": str(folder)})
        message = str(caught.exception)
        for word in ("different CRSs", "EPSG:32631", "EPSG:32632", "tile_ne_32632.las",
                     "tile_sw.las", "Nothing was written"):
            self.assertIn(word, message)
        self.assertEqual([p.name for p in folder.iterdir()], [], "nothing is written")

    def test_14_duplicated_tile_is_refused(self):
        copy = WORK / "dup" / "tile_sw_copy.las"
        copy.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.tiles[0][0], copy)
        folder = self.out / "duplicate"
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": None, "TILES": self.tiles[0] + [str(copy)], "OUTPUT": str(folder)})
        self.assertIn("the same tile given twice", str(caught.exception))
        self.assertIn("tile_sw_copy.las", str(caught.exception))
        self.assertEqual([p.name for p in folder.iterdir()], [])
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": None, "TILES": self.tiles[0], "CORE": "500000,500100,5600000,5600100",
                 "OUTPUT": str(folder)})
        self.assertIn("leave 'Core extent' empty", str(caught.exception))

    def test_15_cancel_and_failure_leave_the_earlier_delivery(self):
        folder = self.out / "set_cancel"
        result, _feedback = run({"INPUT": None, "TILES": self.tiles[0], "OUTPUT": str(folder),
                                 "AUDIT": False})
        delivery = Path(result["GEOPACKAGE"])
        self.assertEqual(delivery.name, "tile_sw_mosaic_delivery.gpkg", "the first tile names the set")
        before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
        records = {p.name: p.read_bytes() for p in (folder / "tile_sw_mosaic_tiles").iterdir()
                   if p.is_file()}
        # 1. Cancel while the second tile is extracted.
        feedback = Feedback(cancel_on="Tile 2 of 4: extracting")
        started = time.monotonic()
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": None, "TILES": self.tiles[0], "OUTPUT": str(folder)}, feedback)
        self.assertIn("Cancelled", str(caught.exception))
        self.assertLess(time.monotonic() - started, 60)
        # 2. A tile that fails (its extraction parameters cannot be read).
        bad = WORK / "bad_params.json"
        bad.write_text("{ not json", encoding="utf-8")
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": None, "TILES": self.tiles[0], "OUTPUT": str(folder),
                 "PARAMS": str(bad)})
        message = str(caught.exception)
        self.assertIn("The extraction of the tile", message)
        self.assertIn("tile_ne.las", message)
        for name, data in before.items():
            self.assertEqual((folder / name).read_bytes(), data, f"{name} changed")
        self.assertEqual({p.name for p in folder.iterdir() if p.is_file()}, set(before))
        self.assertEqual({p.name: p.read_bytes() for p in (folder / "tile_sw_mosaic_tiles").iterdir()
                          if p.is_file()}, records)
        self.assertTrue(delivery.is_file())
        # The work folders carry the token of their run: tile_sw_mosaic_tiles.<token>.partial.
        kept = list(folder.glob("tile_sw_mosaic_tiles.*.partial"))
        self.assertEqual(len(kept), 1, "the records of the failed run are kept for the diagnosis")
        self.assertIn(kept[0].name, message, "the message names the folder that holds them")
        self.assertTrue((kept[0] / "tile_set.json").is_file())
        # The next run into the folder removes them (it holds the lock of the folder).
        again, _feedback = run({"INPUT": None, "TILES": self.tiles[0], "OUTPUT": str(folder),
                                "AUDIT": False})
        self.assertEqual(again["BUILDINGS"], self.reference_count)
        self.assertFalse(list(folder.glob("*.partial")), "no work folder is left")
        self.assertFalse((folder / ".footprints_run.lock").exists())

    # ------------------------------------------------------------------
    def _assert_untouched(self, folder, before):
        self.assertEqual(snapshot(folder), before, "the earlier delivery is exactly as it was")
        self.assertFalse(list(Path(folder).glob("*.partial")), "no work folder is left")

    @unittest.skipUnless(sys.platform == "win32", "files held open block a rename on Windows only")
    def test_16_set_run_again_while_its_delivery_is_loaded(self):
        """The delivery of a set loaded as layers (as the dock leaves it) and the set run again
        into the same folder: a clear refusal naming the file and what to do, and the earlier
        delivery exactly as it was; also when the layers are loaded while the run is under
        way (the refusal then comes when the result is moved into place, which puts back
        every file it had moved). Once the layers are removed, the run goes through."""
        folder = self.out / "set_locked"
        parameters = {"INPUT": None, "TILES": self.tiles[0], "OUTPUT": str(folder),
                      "AUDIT": False}
        result, _feedback = run(parameters)
        delivery = Path(result["GEOPACKAGE"])
        before = snapshot(folder)
        self.assertTrue(renameable(delivery), "the run itself leaves no file of its delivery open")
        # 1. Loaded before the run: refused at once.
        layers = lock(delivery)
        started = time.monotonic()
        with self.assertRaises(QgsProcessingException) as caught:
            run(parameters)
        message = str(caught.exception)
        for words in ("tile_sw_mosaic_delivery.gpkg in the output folder cannot be replaced",
                      "it is in use", "Remove those layers from the project",
                      "choose another output folder", "Nothing was written"):
            self.assertIn(words, message)
        for words in ("Traceback", "PermissionError", "WinError"):
            self.assertNotIn(words, message)
        self.assertLess(time.monotonic() - started, 30, "refused before the extraction")
        self._assert_untouched(folder, before)
        unlock(layers)
        # 2. Loaded while the run is under way, before the result is moved into place.
        held = []
        feedback = Feedback(on_text=("Audit and review worklist of the whole set",
                                     lambda: held.extend(lock(delivery))))
        with self.assertRaises(QgsProcessingException) as caught:
            run(parameters, feedback)
        message = str(caught.exception)
        self.assertTrue(held, f"the layers were loaded during the run: {message}")
        for words in ("The new delivery could not replace tile_sw_mosaic_delivery.gpkg",
                      "it is in use", "Remove those layers from the project",
                      "Nothing new was delivered", "untouched"):
            self.assertIn(words, message)
        for words in ("Traceback", "PermissionError", "records of this run are kept"):
            self.assertNotIn(words, message)
        self.assertNotIn("records of this run are kept", feedback.text())
        self._assert_untouched(folder, before)
        unlock(held)
        # 3. The layers removed: the run goes through and replaces the delivery.
        again, _feedback = run(parameters)
        self.assertEqual(Path(again["GEOPACKAGE"]), delivery)
        self.assertFalse(list(folder.glob("*.partial")))
        self.assertEqual(again["BUILDINGS"], self.reference_count)

    @unittest.skipUnless(sys.platform == "win32", "files held open block a rename on Windows only")
    def test_17_single_file_run_again_while_its_delivery_is_loaded(self):
        """The same for one file: refused before anything runs, with the same advice; a
        delivery loaded during the run gives the same advice, not the trace of the step."""
        folder = self.out / "one_locked"
        parameters = {"INPUT": self.tiles[0][0], "OUTPUT": str(folder), "AUDIT": False}
        result, _feedback = run(parameters)
        delivery = Path(result["GEOPACKAGE"])
        self.assertEqual(delivery.name, "tile_sw_delivery.gpkg")
        self.assertTrue(renameable(delivery), "the run itself leaves no file of its delivery open")
        before = snapshot(folder)
        layers = lock(delivery)
        with self.assertRaises(QgsProcessingException) as caught:
            run(parameters)
        message = str(caught.exception)
        for words in ("tile_sw_delivery.gpkg in the output folder cannot be replaced",
                      "it is in use", "Remove those layers from the project",
                      "choose another output folder", "Nothing was written"):
            self.assertIn(words, message)
        self.assertNotIn("Traceback", message)
        self.assertEqual(snapshot(folder), before)
        unlock(layers)
        held = []
        feedback = Feedback(on_text=("Extracting buildings from",
                                     lambda: held.extend(lock(delivery))))
        with self.assertRaises(QgsProcessingException) as caught:
            run(parameters, feedback)
        message = str(caught.exception)
        self.assertTrue(held)
        for words in ("The audit and worklist step could not replace tile_sw_delivery.gpkg",
                      "it is in use", "Remove those layers from the project"):
            self.assertIn(words, message)
        for words in ("Traceback", "PermissionError"):
            self.assertNotIn(words, message)
        unlock(held)
        again, _feedback = run(parameters)
        self.assertEqual(Path(again["GEOPACKAGE"]), delivery)
        self.assertEqual(sorted(again), sorted(result), "the same outputs as before")

    def test_18_cancel_at_every_stage_leaves_no_work_folder(self):
        """Cancel during the extraction of each tile, the assembly and the audit: the message
        names the step, no work folder is left, and the earlier delivery is as it was."""
        folder = self.out / "set_cancel_stages"
        parameters = {"INPUT": None, "TILES": self.tiles[0], "OUTPUT": str(folder),
                      "AUDIT": True}
        run(parameters)
        before = snapshot(folder)
        stages = [(f"[tile_{n}]", f"the extraction of the tile tile_{n}.las")
                  for n in sorted(NAMES)]
        stages += [("Assembling the 4 tiles", "the assembly of the tiles"),
                   ('"n_roofs"', "the audit and worklist step"),
                   ("rejected_groups now holds", "the audit and worklist step")]
        for trigger, step in stages:
            feedback = Feedback(cancel_on=trigger)
            with self.assertRaises(QgsProcessingException, msg=trigger) as caught:
                run(parameters, feedback)
            message = str(caught.exception)
            self.assertTrue(feedback.isCanceled(), trigger)
            self.assertFalse(list(folder.glob("*.partial")), f"{trigger}: no work folder is left")
            self.assertEqual(snapshot(folder), before, trigger)
            self.assertIn(f"Cancelled: {step} was stopped", message, trigger)
            self.assertIn("Nothing new was delivered", message, trigger)
            print(f"CANCEL {trigger}: {message.splitlines()[0]}")

    def test_19_tiles_of_the_same_file_name_classified_first(self):
        """Two tiles with the same file name in different folders, classified first: each one
        gets its own classified file (named after its tile id), and the set is extracted. A
        classified file that would overwrite a tile given is refused before any tile is
        classified. The Airborne classifier is replaced by a copy of the file to the path it
        writes (workers/classifier_task._resolve_output_path), so that no model is needed."""
        algorithm_module = module("processing.footprints_algorithm")
        resolve = module("workers.classifier_task")._resolve_output_path
        algorithm_class = algorithm_module.BuildingFootprintsAlgorithm
        original = algorithm_class._classify_first
        calls = []

        def stand_in(self, source_path, output_folder, context, feedback, suffix="_classified",
                     units=0):
            target = resolve(Path(source_path), Path(output_folder) / "classified", suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            calls.append((Path(source_path), target))
            shutil.copyfile(source_path, target)
            return target

        other = WORK / "same_name" / "tile_sw.las"            # the data of tile_se, named tile_sw
        other.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.tiles[0][1], other)
        tiles = [self.tiles[0][0], str(other), self.tiles[0][2], self.tiles[0][3]]
        algorithm_class._classify_first = stand_in
        try:
            folder = self.out / "same_name"
            result, feedback = run({"INPUT": None, "TILES": tiles, "CLASSIFICATION": 2,
                                    "OUTPUT": str(folder), "AUDIT": False})
            classified = sorted(target.name for _source, target in calls)
            self.assertEqual(classified, ["tile_ne_classified.las", "tile_nw_classified.las",
                                          "tile_sw_2_classified.las", "tile_sw_classified.las"])
            for source, target in calls:
                self.assertEqual(target.read_bytes(), source.read_bytes(), target.name)
            self.assertEqual(len({target for _source, target in calls}), 4)
            self.assertEqual(result["BUILDINGS"], self.reference_count, feedback.text())
            # A classified file that would be a tile given: refused before any classification.
            calls.clear()
            folder = self.out / "classified_is_a_tile"
            (folder / "classified").mkdir(parents=True)
            taken = folder / "classified" / "tile_sw_classified.las"
            shutil.copyfile(self.tiles[0][1], taken)
            data = taken.read_bytes()
            with self.assertRaises(QgsProcessingException) as caught:
                run({"INPUT": None, "CLASSIFICATION": 2, "OUTPUT": str(folder), "AUDIT": False,
                     "TILES": [self.tiles[0][0], str(taken), self.tiles[0][2], self.tiles[0][3]]})
            message = str(caught.exception)
            for words in ("Classifying tile_sw.las would overwrite", "tile_sw_classified.las",
                          "one of the tiles given", "Nothing was classified"):
                self.assertIn(words, message)
            self.assertEqual(calls, [], "nothing is classified")
            self.assertEqual(taken.read_bytes(), data)
            self.assertFalse(list(folder.glob("*.partial")))
        finally:
            algorithm_class._classify_first = original

    def test_21_overlapping_tiles_ending_at_different_places_are_refused(self):
        """The 20 m overlap set with tile_se cut 20 m short of the east edge: tile_se and
        tile_ne overlap but end at different places along their east edge. The refusal names
        the two tiles, the edge and what works; nothing is written."""
        short = WORK / "uneven" / "tile_se_short.las"
        if not short.is_file():
            short.parent.mkdir(exist_ok=True)
            tools_python(["-c", "import laspy, sys\n"
                          "las = laspy.read(sys.argv[1])\n"
                          "las.points = las.points[las.x < float(sys.argv[3])]\n"
                          "las.update_header()\n"
                          "las.write(sys.argv[2])\n"], self.tiles[20][1], short, OUTER[0] + 280)
        folder = self.out / "uneven"
        tiles = [self.tiles[20][0], str(short), self.tiles[20][2], self.tiles[20][3]]
        with self.assertRaises(QgsProcessingException) as caught:
            run({"INPUT": None, "TILES": tiles, "OUTPUT": str(folder)})
        message = str(caught.exception)
        for words in ("tile_ne.las and tile_se_short.las overlap",
                      "different places along their east edge", "where only tile_ne.las has data",
                      "would belong to no tile",
                      "end at the same line along the edges that cross their overlap",
                      "do not overlap (cut edge to edge", "Nothing was written"):
            self.assertIn(words, message)
        self.assertNotIn("regular grid", message)
        self.assertEqual([p.name for p in folder.iterdir()], [], "nothing is written")

    def test_20_parameters_and_their_check(self):
        algorithm = QgsApplication.processingRegistry().createAlgorithmById(ALG)
        tiles = algorithm.parameterDefinition("TILES")
        self.assertIsNotNone(tiles)
        self.assertTrue(tiles.checkValueIsAcceptable(None), "the tiles are optional")
        self.assertTrue(algorithm.parameterDefinition("INPUT").checkValueIsAcceptable(None),
                        "'Point cloud' may be empty when tiles are given")
        names = [d.name() for d in algorithm.parameterDefinitions()]
        self.assertEqual(names[:3], ["INPUT", "TILES", "CLASSIFICATION"])
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        ok, message = algorithm.checkParameterValues({"OUTPUT": str(self.out / "x")}, context)
        self.assertFalse(ok)
        self.assertIn("Choose a point cloud", message)
        ok, _message = algorithm.checkParameterValues(
            {"TILES": self.tiles[0], "OUTPUT": str(self.out / "x")}, context)
        self.assertTrue(ok)
        ids = module("processing.footprints_algorithm").tile_ids(
            ["C:/a/t.las", "C:/b/t.laz", "C:/a/u.copc.laz"])
        self.assertEqual(ids, ["t", "t_2", "u"])
        help_text = algorithm.shortHelpString()
        for words in ("The same file given twice is used once; a copy of a tile, or a tile "
                      "lying mostly inside another, is refused.",
                      "Tiles that overlap must end at the same line along the edges that cross "
                      "their overlap",
                      "tiles cut edge to edge, without overlap, may have any outer edge",
                      "Remove the layers of the earlier result of the same name from the "
                      "project first"):
            self.assertIn(words, help_text)
        self.assertNotIn("a tile given twice is refused", help_text)

    def test_30_dock_with_several_tiles(self):
        from qgis.core import QgsPointCloudLayer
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
        dock = panel_module.ToolDock(iface, ALG, "Building footprints", "Summary",
                                     icons.tool_icon("footprints"), iface.window)
        self.assertEqual(list(dock.tile_lists), ["TILES"])
        tiles = dock.tile_lists["TILES"]
        # Nothing chosen: the form says what is missing.
        dock._run()
        self.assertIn("Choose a point cloud", dock.status.text())
        # Two tiles loaded as layers ("Add layers" offers them), two files.
        for path in self.tiles[0][:2]:
            layer = QgsPointCloudLayer(path, Path(path).stem, "pdal")
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
        loaded = tiles._loaded()
        tiles.add_paths(file for _name, file in loaded)
        tiles.add_paths(self.tiles[0])
        tiles.add_paths(self.tiles[0][:1])                       # listed once
        self.assertEqual(len(tiles.paths()), 4)
        self.assertEqual(tiles.count.text(), "4 tiles")
        values = dock.parameter_values()
        self.assertEqual(values["INPUT"], "")
        self.assertEqual(sorted(values["TILES"]), sorted(self.tiles[0]))
        output = Path(values["OUTPUT"])
        self.assertEqual(output.parent, Path(self.tiles[0][0]).parent, "next to the first tile")
        target = self.out / "dock"
        dock.set_value("OUTPUT", str(target))
        dock.set_value("CLASSIFICATION", 1)
        dock._run()
        self.assertEqual(dock.status.text(), "Running...")
        deadline = time.monotonic() + 900
        while dock._task is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.05)
        for _ in range(20):
            app.processEvents()
        status = dock.status.text()
        self.assertTrue(status.startswith("Finished"), status + "\n" + dock.log.toPlainText()[-2000:])
        self.assertIn(f"Buildings: {self.reference_count:,}", status)
        name = Path(values["TILES"][0]).stem + "_mosaic"
        names = sorted(layer.name() for layer in QgsProject.instance().mapLayers().values())
        for title in ("wall footprint", "roof outline", "review worklist"):
            self.assertIn(f"{name}: {title}", names)
        self.assertTrue((target / f"{name}_delivery.gpkg").is_file())
        tiles.set_paths([])
        self.assertEqual(dock.parameter_values()["TILES"], None)
        dock.shutdown()
        dock.deleteLater()
        # Now, while the window is there: in QGIS it outlives the panels, and QGIS 4.4
        # crashes when Python deletes a window in the middle of its last panel.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MosaicChecks)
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
